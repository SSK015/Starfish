#pragma once
#include "mm/cache/concurrent_cache.hpp"
#include "mm/evacuator/evict_retry_lock.hpp"

namespace starfish::cache {

inline EntryState ConcurrentArrayCache::try_mark(
    ::starfish::allocator::BlockHead *block,
    profile::DualFrequencyHistogramSnapshot *frequency_histogram,
    bool update_ema_this_pass) {
  if (six_dirty_routing_enabled() &&
      ::starfish::allocator::block_to_region(block)
              ->pending_allocation_publications.load(
                  std::memory_order_acquire) != 0)
    return LOCAL;
  if (::starfish::allocator::block_to_region(block)
          ->profile_pending_resident()) {
    resident_region_pending_mark_bypasses.fetch_add(1,
                                                    std::memory_order_relaxed);
    return LOCAL;
  }
  uint32_t retry_count = 0;
  bool frequency_updated = false;
retry:
  if (++retry_count > 4096) {
    // Bound retries so one hot/churning object cannot stall an entire mark worker.
    return LOCAL;
  }
  if ((retry_count & 63u) == 0) {
    uthread::yield();
  }
  far_obj_t obj = block->obj_meta_data.load();
  if (obj.is_null()) {
    // this object is deallocated by user
    // mark it as garbage
    return FREE;
  }
  auto entry = &get_entry_of(obj);
  auto old_state = entry->load_state();
  if (::starfish::get_config().exclusive_cache && old_state.invalid)
      [[unlikely]] {
    auto spin_start = get_cycles();
    profile::count_excl_move_lock_spin();
    profile::count_excl_move_lock_spin_cycles(get_cycles() - spin_start);
    goto retry;
  }
  if (old_state.state == FREE || entry->local_addr() != block->get_object_ptr())
      [[unlikely]] {
    // The block no longer belongs to this entry (or was freed).
    // Retrying can livelock under concurrent migration/reuse.
    return FREE;
  }
  if (old_state.state == PINNED) {
    return old_state.state;
  }
  const auto region_placement =
      ::starfish::allocator::block_to_region(block)->load_placement();
  const bool region_authoritative =
      region_resident_placement_enabled() &&
      region_placement !=
          ::starfish::allocator::RegionPlacement::Unclassified &&
      region_placement != ::starfish::allocator::RegionPlacement::Mixed;
  if (region_authoritative) {
    if (region_placement == ::starfish::allocator::RegionPlacement::Resident) {
      return old_state.state;
    }
  } else {
    if (resident_local_budget_bytes != 0 && entry->is_resident_local()) {
      if (try_demote_profiled_resident(*entry, obj.size)) {
        goto retry;
      }
      return old_state.state;
    }
    if (try_promote_profiled_resident(*entry, obj.size)) {
      return LOCAL;
    }
  }
  if (!frequency_updated) {
    const auto frequency_profile =
        update_frequency_profile_on_mark(*entry, update_ema_this_pass);
    if (frequency_histogram != nullptr && hybrid_profiling_enabled()) {
      frequency_histogram->window_histogram.add(
          frequency_profile.window_frequency);
      frequency_histogram->ema_histogram.add(frequency_profile.ema_frequency);
    }
    frequency_updated = true;
  }
  auto new_state = old_state;
  new_state.dec_hotness();
  if (new_state.can_evict()) {
    // mark this object
    new_state.state = MARKED;
    if (!entry->cas_state_weak(old_state, new_state)) [[unlikely]] {
      goto retry;
    }
    profile::count_mark(obj.size);
    return MARKED;
  } else {
    // not evictable, but its hotness is decreased
    if (!entry->cas_state_weak(old_state, new_state)) [[unlikely]] {
      goto retry;
    }
    profile::count_not_mark();
    return new_state.state;
  }
}

inline bool ec_split_direct_write_mr_eligible(void *local_addr,
                                              size_t object_bytes) {
  if (!ec_split::direct_write_enabled() ||
      !ec_split::direct_write_shape(object_bytes)) {
    return false;
  }
  const auto *control = rdma::ClientControl::get_default();
  if (control == nullptr) return false;
  return ec_split::address_range_within(
      local_addr, object_bytes, control->get_buffer(),
      ::starfish::get_config().client_buffer_size);
}

inline EntryState ConcurrentArrayCache::try_evict(
    ::starfish::allocator::BlockHead *block, EvictBufferSet &buffer_set,
    bool entry_lock_held, far_obj_t expected_obj) {
  profile::count_evac_try_evict();
  struct TryEvictCycleGuard {
    bool enabled;
    uint64_t start;
    ~TryEvictCycleGuard() {
      if (enabled) {
        profile::count_evac_try_evict_cycles((int64_t)(get_cycles() - start));
      }
    }
  } cycle_guard{profile::evac_fine_profile_runtime_enabled(), 0};
  if (cycle_guard.enabled) {
    cycle_guard.start = get_cycles();
  }
  uint32_t retry_count = 0;
retry:
  if (try_evict_detail::retry_limit_reached(++retry_count)) {
    // Keep progress under extreme contention; retry in next cycle. Recipe
    // protection owns invalid before entry; do not strand that move-lock.
    FarObjectEntry *locked_entry = nullptr;
    if (entry_lock_held) {
      ASSERT(!expected_obj.is_null());
      locked_entry = &get_entry_of(expected_obj);
    }
    return try_evict_detail::retry_limit_exit(locked_entry, entry_lock_held);
  }
  if ((retry_count & 63u) == 0) {
    profile::evict_breakdown::Scope yield_scope(
        buffer_set.breakdown,
        profile::evict_breakdown::Stage::BackpressureYield);
    uthread::yield();
  }
  far_obj_t obj = block->obj_meta_data.load();
  if (obj.is_null()) {
    if (entry_lock_held)
      ERROR("recipe protection lost its block identity under move lock");
    // this object is deallocated by user
    profile::count_evac_try_evict_free_or_mismatch();
    return FREE;
  }
  if (entry_lock_held && obj != expected_obj)
    ERROR("recipe protection block was reused under move lock");
  auto entry = &get_entry_of(obj);
  auto old_state = entry->load_state();
  // Targeted recipe protection may arrive with the entry move lock already
  // held. In that case the matching object identity and lock stay valid until
  // this call publishes EVICTING or explicitly releases the lock.
  if ((old_state.invalid && !entry_lock_held) ||
      (entry_lock_held && !old_state.invalid)) [[unlikely]] {
    return BUSY;
  }
  if (::starfish::allocator::block_to_region(block)
          ->profile_pending_resident()) {
    if (old_state.state == MARKED) {
      auto local_state = old_state;
      local_state.invalid = 0;
      local_state.state = LOCAL;
      if (!entry->cas_state_weak(old_state, local_state)) [[unlikely]] {
        goto retry;
      }
      resident_region_pending_unmarks.fetch_add(1, std::memory_order_relaxed);
      return LOCAL;
    }
    if (old_state.state == EVICTING) {
      resident_region_pending_evicting_seen.fetch_add(
          1, std::memory_order_relaxed);
    }
    return old_state.state;
  }
  if (old_state.state == PINNED) {
    if (entry_lock_held) {
      auto unlocked = old_state;
      unlocked.invalid = 0;
      (void)entry->cas_state_strong(old_state, unlocked);
    }
    profile::count_evac_try_evict_pinned();
    return PINNED;
  }
  if (old_state.state == FREE || entry->local_addr() != block->get_object_ptr())
      [[unlikely]] {
    if (entry_lock_held)
      ERROR("recipe protection entry lost its local block under move lock");
    profile::count_evac_try_evict_free_or_mismatch();
    return FREE;
  }
  auto new_state = old_state;
  switch (new_state.state) {
    case MARKED: {
      if (::starfish::get_config().exclusive_cache) {
        const auto &ft_config = ::starfish::get_config();
        // Acquire move-lock (invalid bit) to serialize remote_addr mutation and
        // to prevent "interrupt eviction" once remote allocation begins.
        auto lock_state = old_state;
        if (!entry_lock_held) {
          lock_state.invalid = 1;
          if (!entry->cas_state_weak(old_state, lock_state)) [[unlikely]] {
            goto retry;
          }
        }
        // Read the annotation under the SAME move lock as its publication.
        // Ordinary protected objects still cannot fall back to flat writes
        // on an EC staging failure; only an explicit annotation opts out.
        const bool recomputable = entry->is_recomputable();
        const bool ec_batch_candidate =
            ft_config.is_ec_batch_mode() && !recomputable;
        const bool recipe_protection =
            ec_batch_candidate && entry->has_recompute_recipe();
        const auto behavior_group =
            remote_behavior_group(*entry, reinterpret_cast<uintptr_t>(block));
        uint64_t remote_addr = entry->remote_addr();
        // Capture failed backing placement before invalidating a clean
        // backup below. A completed degraded source may already have had
        // its old address retired, but retains the closed READ-epoch bit.
        const bool repair_eligible =
            ft_config.ft_rmw_read_failure_fallback && ec_batch_candidate &&
            (remote_allocator.small_object_stripe_manager()
                 .data_address_needs_replacement(remote_addr) ||
             (::starfish::allocator::normal_read_recovery_active(block) &&
              remote_allocator.small_object_stripe_manager()
                  .recovery_replacement_enabled()));

        // Revalidate the clean backup while holding the same move-lock used
        // for every remote-address mutation.  A recovered object can still
        // carry a reservation for its former data segment; if that segment
        // is on the failed endpoint, discard only that slot and continue
        // through the ordinary EC/flat writeback path below.  Other dead
        // segments do not invalidate a small object's own data copy. For
        // split objects, the backup is the whole group, not just its anchor.
        if (ec_backup_policy::can_reuse_clean_backup(
                selective_backup_enabled(), lock_state.dirty,
                remote_addr != FarObjectEntry::RemoteAddrInvalid48,
                entry->has_remote_backup_reservation())) {
          if (!reuse_ec_recovery_endpoint_is_dead(remote_addr, obj.size) &&
              (!recipe_protection ||
               remote_allocator.small_object_stripe_manager().owns(
                   remote_addr))) {
            auto remote_state = lock_state;
            remote_state.invalid = 0;
            remote_state.state = REMOTE;
            update_remote_backup_reservation(*entry, false, obj.size);
            six_commit_evict(*entry, obj.size, false);
            // Finish all entry reads before REMOTE allows a vector move.
            record_backup_group_eviction(obj.size, false);
            record_logical_object_eviction(*entry, obj.size, false);
            if (::starfish::behavior_group_runtime::enabled() &&
                ec_batch_candidate) {
              protection_profiles_.note_eviction(
                  behavior_group, reinterpret_cast<uintptr_t>(entry),
                  obj.size, false, profile_region_for_entry(*entry));
            }
            auto expected = lock_state;
            ASSERT(entry->cas_state_strong(expected, remote_state));
            release_remote_backup_budget(obj.size);
            block->obj_meta_data.store(far_obj_t::null(),
                                       std::memory_order_relaxed);
            profile::count_remote_backup_reused(obj.size);
            profile::count_evac_try_evict_marked_clean();
            profile::count_obj_unmodifed();
            profile::count_clean_evict_bytes(obj.size);
            return FREE;
          }

          // The backup reservation belongs to this exact remote slot.
          // Release it once, then let the already-held move-lock carry
          // the object into normal writeback without reacquiring it or
          // changing the object to dirty merely because the endpoint died.
          update_remote_backup_reservation(*entry, false, obj.size);
          release_remote_backup_budget(obj.size);
          profile::count_remote_backup_invalidated(obj.size);
          entry->set_remote_invalid();
          remote_allocator.deallocate(remote_addr);
          remote_addr = FarObjectEntry::RemoteAddrInvalid48;
        }

        // A live recipe whose recomputable bit was cleared for input mutation
        // must use a fresh EC group. Retire any old flat backup reservation
        // before staging; its address is replaced only after the fresh group
        // has accepted the object.
        if (recipe_protection && entry->has_remote_backup_reservation()) {
          update_remote_backup_reservation(*entry, false, obj.size);
          release_remote_backup_budget(obj.size);
          profile::count_remote_backup_invalidated(obj.size);
        }

        // Recipe objects use the flat allocator, not an EC group.  If a
        // prior failed write left their remote slot on a dead endpoint,
        // invalidate and release that slot while the move-lock is still
        // held.  The following healthy flat allocation is then selected
        // by the allocator's endpoint-liveness filter; never post a new
        // WRITE to the stale address.
        if (recomputable &&
            remote_addr != FarObjectEntry::RemoteAddrInvalid48 &&
            reuse_ec_recovery_endpoint_is_dead(remote_addr, obj.size)) {
          if (entry->has_remote_backup_reservation()) {
            update_remote_backup_reservation(*entry, false, obj.size);
            release_remote_backup_budget(obj.size);
            profile::count_remote_backup_invalidated(obj.size);
          }
          entry->set_remote_invalid();
          remote_allocator.deallocate(remote_addr);
          remote_addr = FarObjectEntry::RemoteAddrInvalid48;
        }

        // Diagnostics only: count candidates that reach the writeback path.
        // Keep the clean-backup reuse fast path out of these write-gate
        // counters; it does not evaluate or stage an EC write.
        if (ft_config.is_ec_batch_mode() &&
            (!recomputable || recomputable_diag_enabled_)) {
          ec_candidate_checked_.fetch_add(1, std::memory_order_relaxed);
          if (ec_batch_candidate) {
            ec_candidate_true_.fetch_add(1, std::memory_order_relaxed);
          }
        }

        if (!ec_batch_candidate &&
            remote_addr == FarObjectEntry::RemoteAddrInvalid48) {
          auto alloc_start = get_cycles();
          remote_addr =
              recomputable
                  ? remote_allocator.allocate_flat(obj.size, behavior_group)
                  : allocate_remote(obj.size, behavior_group);
          profile::count_excl_remote_alloc_cycles(get_cycles() - alloc_start);
          profile::count_excl_remote_alloc(obj.size);
          entry->set_remote_addr(remote_addr);
          if (::starfish::simple_region_heat::grouping_enabled())
            entry->set_simple_heat_hot(::starfish::simple_region_heat::is_hot(
                ::starfish::simple_region_heat::fetch_class_hint(
                    behavior_group,
                    ::starfish::simple_region_heat::remote_grouping_enabled()
                        ? ::starfish::allocator::remote::remote_global_heap
                              .simple_class_for(remote_addr)
                        : behavior_group)));
        }

        // Publish the routing hint before a postable group can complete
        // and release this entry's write reference.
        if (ec_batch_candidate &&
            ::starfish::simple_region_heat::grouping_enabled()) {
          entry->set_simple_heat_hot(
              ::starfish::simple_region_heat::is_hot(behavior_group));
        }
        bool prefer_replica = false;
        const auto protection = ec_batch_candidate
            ? choose_eviction_ec(buffer_set, block, obj.size, behavior_group,
                                 *entry, prefer_replica, !recipe_protection)
            : std::nullopt;
        const bool uses_split = protection
            ? protection->object_layout ==
                  design2::behavior_group::ObjectLayout::Split
            : ec_batch_uses_split(obj.size);
        const bool use_direct = protection
            ? protection->use_batched_region_scan : true;
        const bool direct_source =
            ec_batch_candidate && !recipe_protection &&
            buffer_set.direct_builder &&
            (use_direct || ft_config.ft_incremental_update) &&
            !uses_split && obj.size <= 4096 &&
            ::starfish::allocator::try_borrow_ec_write_source(
                block, ft_config.ft_rmw_read_failure_fallback);
        const bool split_direct_eligible =
            ec_batch_candidate && !recipe_protection && uses_split &&
            ec_split_direct_write_mr_eligible(block->get_object_ptr(),
                                              obj.size);
        const bool split_direct_source =
            split_direct_eligible &&
            ::starfish::allocator::try_borrow_ec_write_source(block, true);
        if (split_direct_eligible && !split_direct_source) {
          auto unlocked = lock_state;
          unlocked.invalid = 0;
          ASSERT(entry->cas_state_strong(lock_state, unlocked));
          return BUSY;
        }
        if (ft_config.ft_rmw_read_failure_fallback && ec_batch_candidate &&
            !recipe_protection && buffer_set.direct_builder &&
            !uses_split &&
            obj.size <= 4096 && !direct_source) {
          // An active recovery owner/READ still pins this local source.
          // Retain MARKED and retry later; never admit an unowned source
          // to the phased zero-copy writer.
          auto unlocked = lock_state;
          unlocked.invalid = 0;
          ASSERT(entry->cas_state_strong(lock_state, unlocked));
          return BUSY;
        }
        const bool replica_wanted = prefer_replica && !recipe_protection;
        const bool replica_only_source =
            replica_wanted && !direct_source && !split_direct_source &&
            ::starfish::allocator::try_borrow_ec_write_source(block, true);
        const bool attempt_replication = replica_wanted &&
            (replica_only_source || direct_source || split_direct_source);
        if (attempt_replication)
          ::starfish::allocator::begin_temporary_replica_write(block);
        auto evict_state = lock_state;
        evict_state.invalid = 0;
        evict_state.begin_writeback(ec_batch_candidate);
        entry->set_client_idx(rdma::thread_info.thread_id);
        if (six_dirty_routing_enabled())
          entry->set_six_pending_evict(old_state.dirty);
        const bool recipe_flat_write =
            recomputable && entry->has_recompute_recipe();
        if (recipe_flat_write &&
            !::starfish::allocator::try_begin_recompute_flat_write(block)) {
          auto unlocked = lock_state;
          unlocked.invalid = 0;
          ASSERT(entry->cas_state_strong(lock_state, unlocked));
          return BUSY;
        }
        // Copy only the scalar preference while the move lock is held.
        // Losing the CAS can drop the hint, never a backing or reservation.
        // Do not alias staging_original_remote_addr: that owns a release.
        const uint64_t preferred_addr =
            direct_source && ft_config.ft_incremental_update &&
                    !ft_config.ft_incremental_one_sided &&
                    remote_addr == FarObjectEntry::RemoteAddrInvalid48
                ? entry->take_retired_ec_hint_locked(lock_state)
                : FarObjectEntry::RemoteAddrInvalid48;
        if (!entry->cas_state_strong(lock_state, evict_state)) [[unlikely]] {
          if (recipe_flat_write) {
            ::starfish::allocator::end_recompute_flat_write(block);
          }
          if (attempt_replication)
            ::starfish::allocator::end_temporary_replica_write(block);
          if (direct_source || split_direct_source || replica_only_source)
            ::starfish::allocator::release_ec_write_source(block);
          goto retry;
        }
        if (split_direct_source)
          ec_split_direct_write_borrowed_.fetch_add(1,
                                                    std::memory_order_relaxed);
        record_backup_group_eviction(obj.size, old_state.dirty);
        record_logical_object_eviction(*entry, obj.size, old_state.dirty);
        if (::starfish::behavior_group_runtime::enabled() && ec_batch_candidate) {
          protection_profiles_.note_eviction(
              behavior_group, 0, obj.size, old_state.dirty,
              profile_region_for_entry(*entry));
        }
        // The object is staged only after the EVICTING transition, so the
        // entry already owns its write reference before the group that
        // contains it can be posted.
        buffer_set.staging_original_remote_addr = remote_addr;
        buffer_set.staging_repair_eligible = repair_eligible;
        const bool ec_batch_grouped =
            ec_batch_candidate &&
            stage_ec_batch_object(buffer_set, block->get_object_ptr(), obj.size,
                                  entry, behavior_group, split_direct_source,
                                  recipe_protection, protection,
                                  attempt_replication, replica_only_source,
                                  direct_source, preferred_addr);
        // Diagnostics only: candidate true, but staging/grouping failed.
        if (ec_batch_candidate && !ec_batch_grouped) {
          ec_diag_stage_failed_.fetch_add(1, std::memory_order_relaxed);
          ERROR("ec_batch: candidate staging failed; refusing flat fallback");
        }
        if (ec_batch_grouped) {
          // The bytes are in the group's data slot and the entry's
          // remote_addr points at that segment; the six segment writes are
          // posted by flush_ec_batch_groups().  An address the entry was
          // re-homed away from (it already had a remote copy) is released
          // through the allocator, exactly as in the dirty branch below; a
          // candidate never allocates a flat slot before this point, so
          // remote_addr is either that old copy or unset.
          if (remote_addr != FarObjectEntry::RemoteAddrInvalid48 &&
              !buffer_set.last_stage_owns_old_remote) {
            remote_allocator.deallocate(remote_addr);
          }
        } else if (!ec_batch_candidate && ft_config.ft_small_object(obj.size) &&
                   buffer_set.sponge_buffers != nullptr &&
                   remote_allocator.small_object_stripe_manager().owns(
                       remote_addr)) {
          // EC (ft_method=sponge): the object lives in an EC stripe
          // slot, so the data shard and both parity shards have to be
          // updated as one three-segment commit RPC (see
          // post_sponge_commit_requests); the EVICTING state is only
          // released by the final ACK.
          const auto &stripe_manager =
              remote_allocator.small_object_stripe_manager();
          SmallObjectStripeManager::SlotLayout layout;
          if (!stripe_manager.get_slot_layout(remote_addr, &layout)) {
            ERROR("EC small-object eviction found no stripe slot layout");
          }
          rdma::SpongeCommitRecord record;
          if (!rdma::sponge_commit_record_from_layout(
                  record, layout, block->get_object_ptr(), obj.size,
                  reinterpret_cast<uint64_t>(block->get_object_ptr()), false,
                  ft_config)) {
            ERROR("EC small-object commit record build failed");
          }
          add_sponge_commit_request(
              buffer_set, ft_config.map_remote_addr(remote_addr).first, record);
        } else {
          if (remote_addr == FarObjectEntry::RemoteAddrInvalid48) {
            // ec_batch candidate whose grouping failed: keep the flat
            // write path alive by allocating after the transition.
            auto alloc_start = get_cycles();
            remote_addr =
                recomputable
                    ? remote_allocator.allocate_flat(obj.size, behavior_group)
                    : allocate_remote(obj.size, behavior_group);
            profile::count_excl_remote_alloc_cycles(get_cycles() - alloc_start);
            profile::count_excl_remote_alloc(obj.size);
            entry->set_remote_addr(remote_addr);
          }
          add_write_request(buffer_set, block->get_object_ptr(), remote_addr,
                            obj.size);
          if (recomputable) {
            ASSERT(!remote_allocator.small_object_stripe_manager().owns(
                remote_addr));
            if (recomputable_diag_enabled_) {
              recomputable_flat_writebacks_.fetch_add(
                  1, std::memory_order_relaxed);
              recomputable_flat_write_bytes_.fetch_add(
                  obj.size, std::memory_order_relaxed);
            }
          }
        }
        profile::count_obj_modifed();
        if (old_state.dirty) {
          profile::count_dirty_evict_bytes(obj.size);
        } else {
          profile::count_clean_evict_bytes(obj.size);
        }
        return EVICTING;
      }

      const auto &inclusive_ft_config = ::starfish::get_config();
      const auto behavior_group =
          remote_behavior_group(*entry, reinterpret_cast<uintptr_t>(block));
      const bool recomputable = entry->has_recompute_recipe();
      const bool recipe_rehome =
          recomputable && old_state.dirty &&
          entry->remote_addr() != FarObjectEntry::RemoteAddrInvalid48;
      // A non-zero ref count may still be an in-flight failed/successful
      // WRITE.  Do not return its remote slot while DMA can still address
      // it; let the final completion consume the reference first.
      if (recipe_rehome && old_state.ref_cnt != 0) return BUSY;
      const bool repair_split_backup =
          inclusive_ft_config.is_ec_batch_mode() &&
          (remote_allocator.is_temporary_replica_alias(entry->remote_addr()) ||
           ec_remote_is_split(entry->remote_addr(), obj.size)) &&
          reuse_ec_recovery_endpoint_is_dead(entry->remote_addr(), obj.size);
      if (old_state.dirty || repair_split_backup) {
        bool replica_wanted = false;
        const auto protection =
            inclusive_ft_config.is_ec_batch_mode() && !recomputable
                ? choose_eviction_ec(buffer_set, block, obj.size, behavior_group,
                                     *entry, replica_wanted)
                : std::nullopt;
        const bool uses_split = protection
            ? protection->object_layout ==
                  design2::behavior_group::ObjectLayout::Split
            : ec_batch_uses_split(obj.size);
        const bool split_direct_eligible =
            inclusive_ft_config.is_ec_batch_mode() && !recomputable &&
            uses_split &&
            ec_split_direct_write_mr_eligible(block->get_object_ptr(),
                                              obj.size);
        const bool split_direct_source =
            split_direct_eligible &&
            ::starfish::allocator::try_borrow_ec_write_source(block, true);
        if (split_direct_eligible && !split_direct_source) return BUSY;
        if (old_state.dirty)
          profile::count_evac_try_evict_marked_dirty();
        else
          profile::count_evac_try_evict_marked_clean();
        uint64_t remote_addr = entry->remote_addr();
        auto transition_state = old_state;
        if (recipe_rehome) {
          // Re-home all recipe dirty retries, not only the endpoint-dead
          // case: the failed WRITE may have partially modified a
          // healthy slot, so no old remote bytes are trusted.
          transition_state.invalid = 1;
          if (!entry->cas_state_weak(old_state, transition_state)) {
            if (split_direct_source)
              ::starfish::allocator::release_ec_write_source(block);
            goto retry;
          }
          if (entry->has_remote_backup_reservation()) {
            update_remote_backup_reservation(*entry, false, obj.size);
            release_remote_backup_budget(obj.size);
            profile::count_remote_backup_invalidated(obj.size);
          }
          entry->set_remote_invalid();
          remote_allocator.deallocate(remote_addr);
          remote_addr = FarObjectEntry::RemoteAddrInvalid48;
        }
        const bool replica_only_source =
            replica_wanted && !split_direct_source &&
            ::starfish::allocator::try_borrow_ec_write_source(block, true);
        const bool attempt_replication =
            replica_wanted && (replica_only_source || split_direct_source);
        if (attempt_replication)
          ::starfish::allocator::begin_temporary_replica_write(block);
        new_state = transition_state;
        new_state.begin_writeback(inclusive_ft_config.is_ec_batch_mode() &&
                                  !recomputable);
        entry->set_client_idx(rdma::thread_info.thread_id);
        if (inclusive_ft_config.is_ec_batch_mode() && !recomputable &&
            ::starfish::simple_region_heat::grouping_enabled()) {
          entry->set_simple_heat_hot(
              ::starfish::simple_region_heat::is_hot(behavior_group));
        }
        if (six_dirty_routing_enabled())
          entry->set_six_pending_evict(old_state.dirty);
        if (!entry->cas_state_weak(transition_state, new_state)) [[unlikely]] {
          if (attempt_replication)
            ::starfish::allocator::end_temporary_replica_write(block);
          if (split_direct_source || replica_only_source)
            ::starfish::allocator::release_ec_write_source(block);
          goto retry;
        }
        if (split_direct_source)
          ec_split_direct_write_borrowed_.fetch_add(1,
                                                    std::memory_order_relaxed);
        const auto &ft_config = ::starfish::get_config();
        // EC (ft_method=ec_batch): a dirty object is re-homed into a fresh
        // group slot instead of being rewritten in place, so the RS(4,2)
        // parity of the group it used to live in can never go stale.  The
        // entry's remote_addr is set to the new group's data segment.
        // Staging happens after the EVICTING transition, so the entry
        // already owns its write reference before the group is postable.
        const bool ec_batch_candidate =
            ft_config.is_ec_batch_mode() && !recomputable;
        if (::starfish::behavior_group_runtime::enabled() && ec_batch_candidate) {
          protection_profiles_.note_eviction(
              behavior_group, 0, obj.size, old_state.dirty,
              profile_region_for_entry(*entry));
        }
        // Diagnostics only: does this branch even evaluate the EC gate?
        if (ft_config.is_ec_batch_mode()) {
          ec_candidate_checked_.fetch_add(1, std::memory_order_relaxed);
          if (ec_batch_candidate) {
            ec_candidate_true_.fetch_add(1, std::memory_order_relaxed);
          }
        }
        buffer_set.staging_original_remote_addr = remote_addr;
        const bool ec_batch_grouped =
            ec_batch_candidate &&
            stage_ec_batch_object(buffer_set, block->get_object_ptr(), obj.size,
                                  entry, behavior_group, split_direct_source,
                                  false, protection, attempt_replication,
                                  replica_only_source);
        if (ec_batch_candidate && !ec_batch_grouped) {
          ec_diag_stage_failed_.fetch_add(1, std::memory_order_relaxed);
          ERROR("ec_batch: candidate staging failed; refusing flat fallback");
        }
        if (ec_batch_grouped) {
          // Nothing to buffer here: the six segment writes of the group
          // are posted by flush_ec_batch_groups().  The object now lives
          // in the new group's data segment instead of the address it
          // used before, so that address is released through the
          // allocator: a group segment is released per object (the group
          // goes back only once its last live object is gone), a plain
          // slot goes through mark_dead().  No allocator metadata is
          // touched here.
          if (remote_addr != FarObjectEntry::RemoteAddrInvalid48 &&
              !buffer_set.last_stage_owns_old_remote) {
            remote_allocator.deallocate(remote_addr);
          }
        } else if (!ec_batch_candidate && ft_config.ft_small_object(obj.size) &&
                   buffer_set.sponge_buffers != nullptr &&
                   remote_allocator.small_object_stripe_manager().owns(
                       remote_addr)) {
          // EC (ft_method=sponge): same three-segment commit as in the
          // strict-exclusive branch above; the EVICTING state is only
          // released by the data server's final ACK.
          const auto &stripe_manager =
              remote_allocator.small_object_stripe_manager();
          SmallObjectStripeManager::SlotLayout layout;
          if (!stripe_manager.get_slot_layout(remote_addr, &layout)) {
            ERROR("EC small-object eviction found no stripe slot layout");
          }
          rdma::SpongeCommitRecord record;
          if (!rdma::sponge_commit_record_from_layout(
                  record, layout, block->get_object_ptr(), obj.size,
                  reinterpret_cast<uint64_t>(block->get_object_ptr()), false,
                  ft_config)) {
            ERROR("EC small-object commit record build failed");
          }
          add_sponge_commit_request(
              buffer_set, ft_config.map_remote_addr(remote_addr).first, record);
        } else {
          if (remote_addr == FarObjectEntry::RemoteAddrInvalid48) {
            auto alloc_start = get_cycles();
            remote_addr =
                recomputable
                    ? remote_allocator.allocate_flat(obj.size, behavior_group)
                    : allocate_remote(obj.size, behavior_group);
            profile::count_excl_remote_alloc_cycles(get_cycles() - alloc_start);
            profile::count_excl_remote_alloc(obj.size);
            entry->set_remote_addr(remote_addr);
          }
          add_write_request(buffer_set, block->get_object_ptr(), remote_addr,
                            obj.size);
          if (recomputable) {
            ASSERT(!remote_allocator.small_object_stripe_manager().owns(
                remote_addr));
            if (recomputable_diag_enabled_) {
              recomputable_flat_writebacks_.fetch_add(
                  1, std::memory_order_relaxed);
              recomputable_flat_write_bytes_.fetch_add(
                  obj.size, std::memory_order_relaxed);
            }
          }
        }
        profile::count_obj_modifed();
        if (old_state.dirty)
          profile::count_dirty_evict_bytes(obj.size);
        else
          profile::count_clean_evict_bytes(obj.size);
        return EVICTING;
      } else {
        profile::count_evac_try_evict_marked_clean();
        assert(new_state.ref_cnt == 0);
        new_state.state = REMOTE;
        if (!entry->cas_state_weak(old_state, new_state)) [[unlikely]] {
          goto retry;
        }
        six_commit_evict(*entry, obj.size, false);
        block->obj_meta_data.store(far_obj_t::null(),
                                   std::memory_order_relaxed);
        profile::count_obj_unmodifed();
        profile::count_clean_evict_bytes(obj.size);
        return FREE;
      }
      return new_state.state;
    }
    default:
      // this object is touched after marked
      // should not evict
      profile::count_evac_touched_after_mark();
      switch (new_state.state) {
        case LOCAL:
          profile::count_evac_try_evict_state_local();
          break;
        case FETCHING:
          profile::count_evac_try_evict_state_fetching();
          break;
        case REMOTE:
          profile::count_evac_try_evict_state_remote();
          break;
        case BUSY:
          profile::count_evac_try_evict_state_busy();
          break;
        default:
          profile::count_evac_try_evict_state_other();
          break;
      }
      return new_state.state;
  }
}

}  // namespace starfish::cache
