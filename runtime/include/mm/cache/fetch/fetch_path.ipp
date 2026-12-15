#pragma once
#include "mm/cache/concurrent_cache.hpp"
#include "profiling/scope_diag.hpp"

namespace starfish::cache {

template <bool Demand>
inline bool ConcurrentArrayCache::post_fetch(far_obj_t obj,
                                             DereferenceScope &scope,
                                             bool sync_batch_eligible) {
  auto &entry = get_entry_of(obj);
  auto record_access = [&] {
    PostedRead<Demand>::accepted([&] {
      record_non_fast_path_access(entry, profile::ReferenceKind::Read);
    });
  };
retry:
  auto old_state = entry.load_state();
  if (old_state.invalid) [[unlikely]] {
    auto spin_start = get_cycles();
    profile::count_excl_move_lock_spin();
    profile::count_excl_move_lock_spin_cycles(get_cycles() - spin_start);
    goto retry;
  }
  auto new_state = PostedRead<Demand>::prepare(old_state);
  switch (new_state.state) {
    case LOCAL:
    case PINNED:
      if (!entry.cas_state_weak(old_state, new_state)) goto retry;
      record_access();
      return true;
    case FETCHING:
      if (!entry.cas_state_weak(old_state, new_state)) goto retry;
      record_access();
      return false;
    case MARKED:
    case EVICTING:
      if (old_state.invalid) [[unlikely]] {
        auto spin_start = get_cycles();
        profile::count_excl_move_lock_spin();
        profile::count_excl_move_lock_spin_cycles(get_cycles() - spin_start);
        goto retry;
      }
      new_state.state = LOCAL;
      if (!entry.cas_state_weak(old_state, new_state)) goto retry;
      record_access();
      return true;
    case REMOTE: {
      auto placement = prepare_remote_fetch_placement(
          entry, obj.size, scope, /*allow_backup=*/true, Demand);
      signal::disable_signal();
      auto allocation = this->allocate_local(
          obj.size, obj, scope, placement.requested_placement,
          placement.allocation_group_id,
          local_behavior_group(entry, placement.requested_placement),
          placement.hint != DemandRefetch::Hint::Ignore);
      if (placement.resident_only &&
          rollback_unfunded_fetch(allocation, entry, scope)) [[unlikely]]
        goto retry;
      void *local_ptr = allocation.get();
      new_state.state = FETCHING;
      // Every fetch publishes its address/client metadata under invalid,
      // including whole small objects. FETCHING alone must not expose the
      // old (or half-written) split local_addr fields to another waiter.
      // Allocation may yield, but precedes this claim; the publication
      // section below has no miss handler, fibre yield, or RDMA polling.
      auto claim_state = new_state;
      claim_state.invalid = true;
      if (!entry.cas_state_weak(old_state, claim_state)) {
        deallocate_local(local_ptr, entry);
        if (placement.backup_reserved) {
          release_remote_backup_budget(obj.size);
        }
        signal::enable_signal();
        goto retry;
      }
      assert(local_ptr);
      entry.set_local_addr(local_ptr);
      const auto actual_fetch_placement = finalize_remote_fetch_placement(
          entry, obj.size, local_ptr, placement);
      auto client_idx = rdma::thread_info.thread_id;
      entry.set_client_idx(client_idx);
      update_remote_backup_reservation(entry, placement.backup_reserved, obj.size);
      assert(entry.local_addr());
      record_backup_group_fetch(obj.size);
      record_logical_object_fetch(entry, obj.size, actual_fetch_placement);
      record_profiled_backup_decision(entry, obj.size,
                                      placement.backup_reserved);
      if (claim_state.invalid) {
        ASSERT(entry.cas_state_strong(claim_state, new_state));
      }
      entry.record_remote_demand(placement.hint);
      auto *diag_fibre = fibre_self();
      scope_diag::set_pending(diag_fibre, reinterpret_cast<uintptr_t>(&entry));
      {
        scope_diag::Guard diag_guard(diag_fibre, scope_diag::RDMA_POST);
        if (::starfish::behavior_group_runtime::enabled()) {
          protection_profiles_.note_read_request(
              current_behavior_group(entry),
              reinterpret_cast<uintptr_t>(&entry), obj.size, profile_region_for_entry(entry));
        }
        this->post_read_request_with_idx(obj, client_idx, sync_batch_eligible);
        scope_diag::posted(diag_fibre);
      }
      signal::enable_signal();
      record_access();
      return false;
    }
    case BUSY:
      goto retry;
    case FREE:
      return true;
    default:
      ERROR("invalid entry state when fetching");
  }
}

template <bool Mut>
inline bool ConcurrentArrayCache::fetch_lite_fast_path(EntryStateBits state) {
  return state.is_deref_fast_path<Mut>();
}

template <bool Mut, bool Profile>
inline bool ConcurrentArrayCache::post_fetch_lite(far_obj_t obj,
                                                  DereferenceScope &scope,
                                                  bool sync_batch_eligible) {
  auto &entry = get_entry_of(obj);
  auto old_state = entry.load_state(std::memory_order::relaxed);
  bool fast_path = fetch_lite_fast_path<Mut>(old_state);
  if constexpr (Mut) {
    if (entry.has_recompute_recipe()) fast_path = false;
  }
  if (fast_path) [[likely]] {
    assert(entry.local_addr() != nullptr);
    if constexpr (Profile) {
      record_local_fast_path_access(entry, Mut ? profile::ReferenceKind::Write
                                               : profile::ReferenceKind::Read);
    } else {
      record_local_fast_path_reference(
          entry,
          Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
    }
    return true;
  }
  const bool at_local = post_fetch_lite_slow_path<Mut, Profile>(
      entry, obj, scope, sync_batch_eligible);
  if constexpr (Mut) {
    if (at_local) (void)detach_recompute_recipe_if_local(obj);
  }
  return at_local;
}

template <bool Mut, bool Profile>
inline bool ConcurrentArrayCache::post_fetch_lite_slow_path(
    FarObjectEntry &entry, far_obj_t obj, DereferenceScope &scope,
    bool sync_batch_eligible) {
  auto old_state = entry.load_state(std::memory_order::relaxed);
retry:
  if constexpr (Mut) {
    if (entry.has_recompute_recipe()) {
      wait_ec_write_source(entry);
      wait_recompute_recipe_writeback(entry);
      old_state = entry.load_state(std::memory_order_acquire);
    }
  }
  if (old_state.invalid) [[unlikely]] {
    auto spin_start = get_cycles();
    profile::count_excl_move_lock_spin();
    old_state = entry.load_state(std::memory_order_acquire);
    profile::count_excl_move_lock_spin_cycles(get_cycles() - spin_start);
    goto retry;
  }
  if constexpr (Mut) {
    if (::starfish::get_config().is_ec_batch_mode() &&
        (old_state.state == LOCAL || old_state.state == MARKED ||
         old_state.state == EVICTING) &&
        entry.local_addr() != nullptr &&
        ::starfish::allocator::ec_write_source_borrowed(
            static_cast<::starfish::allocator::BlockHead *>(
                entry.local_addr()) -
            1)) {
      // Rescue as clean LOCAL before waiting, so completion keeps this
      // local copy. Only after every shard WRITE may it become writable.
      if (old_state.state == EVICTING) {
        auto rescued = old_state;
        rescued.state = LOCAL;
        rescued.inc_hotness();
        if (!entry.cas_state_weak(old_state, rescued)) goto retry;
      }
      wait_ec_write_source(entry);
      old_state = entry.load_state(std::memory_order_acquire);
      goto retry;
    }
    if (invalidate_retained_backup_for_write(entry, obj.size)) {
      if (::starfish::behavior_group_runtime::enabled()) {
        protection_profiles_.note_invalidation(
            current_behavior_group(entry), reinterpret_cast<uintptr_t>(&entry), entry.size_bytes(), profile_region_for_entry(entry));
      }
      old_state = entry.load_state(std::memory_order::relaxed);
      // The helper released the move lock before returning. A Resident
      // transition or another owner may now hold it; revalidate the
      // newly loaded state before changing hotness or admitting a write.
      goto retry;
    }
  }
  auto new_state = old_state;
  if constexpr (Mut) {
    new_state.dirty = true;
  }
  new_state.inc_hotness();
  switch (new_state.state) {
    case LOCAL:
      if (!entry.cas_state_weak(old_state, new_state)) goto retry;
      [[fallthrough]];
    case PINNED:
      if constexpr (Profile) {
        record_non_fast_path_access(entry, Mut ? profile::ReferenceKind::Write
                                               : profile::ReferenceKind::Read);
      } else {
        record_non_fast_path_reference(
            entry,
            Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
      }
      return true;
    case FETCHING:
      if (!entry.cas_state_weak(old_state, new_state)) {
        goto retry;
      }
      if constexpr (Profile) {
        record_non_fast_path_access(entry, Mut ? profile::ReferenceKind::Write
                                               : profile::ReferenceKind::Read);
      } else {
        record_non_fast_path_reference(
            entry,
            Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
      }
      return false;
    case MARKED:
    case EVICTING:
      if (old_state.invalid) [[unlikely]] {
        auto spin_start = get_cycles();
        profile::count_excl_move_lock_spin();
        old_state = entry.load_state(std::memory_order::relaxed);
        profile::count_excl_move_lock_spin_cycles(get_cycles() - spin_start);
        goto retry;
      }
      new_state.state = LOCAL;
      if (!entry.cas_state_weak(old_state, new_state)) {
        goto retry;
      }
      assert(entry.local_addr());
      if constexpr (Profile) {
        record_non_fast_path_access(entry, Mut ? profile::ReferenceKind::Write
                                               : profile::ReferenceKind::Read);
      } else {
        record_non_fast_path_reference(
            entry,
            Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
      }
      return true;
    case REMOTE: {
      // Both synchronous and asynchronous Lite accessors are demand.
      // Speculative prefetch uses post_fetch<false>, never this path.
      auto placement = prepare_remote_fetch_placement(
          entry, obj.size, scope, !Mut, /*demand=*/true);
      signal::disable_signal();
      auto allocation = this->allocate_local(
          obj.size, obj, scope, placement.requested_placement,
          placement.allocation_group_id,
          local_behavior_group(entry, placement.requested_placement),
          placement.hint != DemandRefetch::Hint::Ignore);
      if (placement.resident_only &&
          rollback_unfunded_fetch(allocation, entry, scope)) [[unlikely]] {
        old_state = entry.load_state(std::memory_order_acquire);
        goto retry;
      }
      void *local_ptr = allocation.get();
      new_state.state = FETCHING;
      // Match post_fetch() for every object size: publish FETCHING with its
      // address, posting client and placement hidden until all are ready.
      // Allocation has finished; do not yield or poll RDMA while invalid.
      auto claim_state = new_state;
      claim_state.invalid = true;
      if (!entry.cas_state_weak(old_state, claim_state)) {
        deallocate_local(local_ptr, entry);
        if (placement.backup_reserved) {
          release_remote_backup_budget(obj.size);
        }
        signal::enable_signal();
        goto retry;
      }
      assert(local_ptr != nullptr);
      entry.set_local_addr(local_ptr);
      const auto actual_fetch_placement = finalize_remote_fetch_placement(
          entry, obj.size, local_ptr, placement);
      assert(entry.local_addr());
      auto client_idx = rdma::thread_info.thread_id;
      entry.set_client_idx(client_idx);
      update_remote_backup_reservation(entry, placement.backup_reserved, obj.size);
      record_backup_group_fetch(obj.size);
      record_logical_object_fetch(entry, obj.size, actual_fetch_placement);
      if constexpr (!Mut) {
        record_profiled_backup_decision(entry, obj.size,
                                        placement.backup_reserved);
      }
      // Under allocation pressure, treat a synchronous Streaming write
      // like a new allocation. A subsequent hit earns full heat. Keep the
      // normal interval for reads and whenever the release target is met.
      if constexpr (Mut) {
        if (sync_batch_eligible &&
            actual_fetch_placement ==
                ::starfish::allocator::RegionPlacement::Streaming &&
            !::starfish::allocator::global_heap.mutator_release_ready())
          new_state.hotness = EntryStateBits::INITIAL_HOTNESS;
      }
      if (claim_state.invalid) {
        ASSERT(entry.cas_state_strong(claim_state, new_state));
      }
      entry.record_remote_demand(placement.hint);
      auto *diag_fibre = fibre_self();
      scope_diag::set_pending(diag_fibre, reinterpret_cast<uintptr_t>(&entry));
      {
        scope_diag::Guard diag_guard(diag_fibre, scope_diag::RDMA_POST);
        if (::starfish::behavior_group_runtime::enabled()) {
          protection_profiles_.note_read_request(
              current_behavior_group(entry),
              reinterpret_cast<uintptr_t>(&entry), obj.size, profile_region_for_entry(entry));
        }
        this->post_read_request_with_idx(obj, client_idx, sync_batch_eligible);
        scope_diag::posted(diag_fibre);
      }
      signal::enable_signal();
      if constexpr (Profile) {
        record_non_fast_path_access(entry, Mut ? profile::ReferenceKind::Write
                                               : profile::ReferenceKind::Read);
      } else {
        record_non_fast_path_reference(
            entry,
            Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
      }
      return false;
    }
    case BUSY:
      goto retry;
    case FREE:
      return true;
    default:
      ERROR("invalid entry state when fetching");
  }
}

inline bool ConcurrentArrayCache::check_fetch(FarObjectEntry *entry,
                                              fetch_ddl_t &ddl,
                                              DereferenceScope *scope) {
  const auto state = entry->load_state(std::memory_order_acquire);
  if (state.invalid || state.state == BUSY) return false;
  fetch_ddl_t now = __rdtsc();
  auto client_idx = entry->get_client_idx();
  auto *client = rdma::get_client(client_idx);
  size_t qp_idx = client->get_qp_idx();
  if (recompute_recipe_assist_wait(entry, qp_idx, client_idx, scope)) {
    return entry->is_local();
  }
  const uint64_t current_remote = entry->remote_addr();
  const size_t endpoint_idx = fetch_poll_endpoint(current_remote);
  // EC read-side recovery (ft_method=ec_batch): the poll below only reaps the
  // endpoint of the object's own segment, and that may be the endpoint that
  // is gone.  Re-post the entry once as a degraded read of its slot group and
  // reap every endpoint instead.  False - and nothing changes - unless
  // ec_batch runs and that endpoint is dead.
  if (ec_recovery_assist_wait(entry, qp_idx, client_idx, scope)) {
    return entry->is_local();
  }
  if (now >= ddl) [[unlikely]] {
    do {
      if (entry->is_local()) return true;
    } while (check_cq_idx_with_client_idx_endpoint(qp_idx, client_idx,
                                                   endpoint_idx));
    ddl = delay_fetch_ddl(ddl);
  }
  return false;
}

inline FarObjectEntry *ConcurrentArrayCache::fetch_wait_until_local(
    FarObjectEntry *entry, void *wait_local_addr, size_t qp_idx,
    size_t client_idx, size_t endpoint_idx, DereferenceScope *scope) {
  // Keep the allocator block as a fallback wait identity. Accessor moves transfer
  // FETCHING and the recipe binding to a new FarObjectEntry, while the
  // original waiter's entry pointer becomes FREE; resolving this metadata
  // only after the old entry becomes FREE avoids consulting a stale block
  // for ordinary stable-entry fetches while retaining moved-entry support.
  // Capture the local address before calling the miss handler: the handler
  // may itself move the accessor and clear the old entry's address.
  auto *wait_block =
      wait_local_addr != nullptr
          ? static_cast<::starfish::allocator::BlockHead *>(wait_local_addr) - 1
          : nullptr;
  auto resolve_wait_entry = [&]() -> FarObjectEntry * {
    if (wait_block == nullptr) return entry;
    const auto current_obj =
        wait_block->obj_meta_data.load(std::memory_order_acquire);
    return current_obj.is_null() ? entry : &get_entry_of(current_obj);
  };
  auto *diag_fibre = fibre_self();
  scope_diag::set_pending(diag_fibre, reinterpret_cast<uintptr_t>(entry));
  {
    scope_diag::Guard diag_guard(diag_fibre, scope_diag::RDMA_WAIT);
    while (true) {
      auto state = entry->load_state(std::memory_order_acquire);
      if (state.invalid || state.state == BUSY) continue;
      if (state.state == FREE) {
        entry = resolve_wait_entry();
        state = entry->load_state(std::memory_order_acquire);
        if (state.invalid || state.state == BUSY) continue;
      }
      if (state.state <= EVICTING) break;
      client_idx = entry->get_client_idx();
      if (auto *current_client = rdma::get_client(client_idx)) {
        qp_idx = current_client->get_qp_idx();
      }
      const auto current_remote = entry->remote_addr();
      endpoint_idx = fetch_poll_endpoint(current_remote);
      if (recompute_recipe_assist_wait(entry, qp_idx, client_idx, scope)) {
        continue;
      }
      // While the endpoint of this object's own segment is gone, the
      // degraded read of its slot group is what completes the fetch; the
      // assist reaps the CQEs of every endpoint itself (the four reads of
      // the group do not arrive on the dead one).
      if (ec_recovery_assist_wait(entry, qp_idx, client_idx, scope)) {
        continue;
      }
      check_cq_idx_with_client_idx_endpoint(qp_idx, client_idx, endpoint_idx);
    }
  }
  scope_diag::clear_pending(diag_fibre);
  return entry;
}

inline void *ConcurrentArrayCache::prepare_recipe_mutable_accessor(
    far_obj_t obj, void *local_addr, far_obj_t *resolved_owner,
    bool *detached) {
  if (detached != nullptr) *detached = false;
  if (local_addr == nullptr) {
    ERROR("mutable recipe accessor has no local buffer");
  }
  auto *block = static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;
  auto owner = block->obj_meta_data.load(std::memory_order_acquire);
  if (owner.is_null()) {
    ERROR("mutable recipe accessor lost its block owner");
  }
  obj = owner;
  auto *entry = &get_entry_of(obj);
  if (!entry->has_recompute_recipe()) {
    if (resolved_owner != nullptr) *resolved_owner = obj;
    return local_addr;
  }

  auto state = entry->load_state(std::memory_order_acquire);
  if (state.invalid || state.state == BUSY || state.state == FETCHING) {
    const size_t client_idx = entry->get_client_idx();
    auto *client = rdma::get_client(client_idx);
    const size_t qp_idx = client != nullptr ? client->get_qp_idx() : 0;
    const uint64_t remote_addr = entry->remote_addr();
    const size_t endpoint_idx = fetch_poll_endpoint(remote_addr);
    entry = fetch_wait_until_local(entry, local_addr, qp_idx, client_idx,
                                   endpoint_idx);
    local_addr = entry->local_addr();
    if (local_addr == nullptr) {
      ERROR("mutable recipe accessor completed without local bytes");
    }
    block =
        static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;
    owner = block->obj_meta_data.load(std::memory_order_acquire);
    if (owner.is_null()) {
      ERROR("mutable recipe accessor lost its owner after fetch");
    }
    obj = owner;
    entry = &get_entry_of(obj);
  }

  if (entry->has_recompute_recipe()) {
    if (detach_recompute_recipe_if_local(obj)) {
      if (detached != nullptr) *detached = true;
    } else if (entry->has_recompute_recipe()) {
      ERROR("mutable recipe accessor is not backed by local bytes");
    }
  }
  if (resolved_owner != nullptr) *resolved_owner = obj;
  return local_addr;
}

inline void *ConcurrentArrayCache::fetch_with_miss_handler(
    far_obj_t obj, const DataMissHandler &handler, DereferenceScope &scope) {
  bool work_suspended = profile::suspend_work();
  bool at_local = post_fetch<true>(obj, scope, true);
  auto entry = &get_entry_of(obj);
  if (!at_local) [[unlikely]] {
    fetch_ddl_t ddl = create_fetch_ddl();
    profile::resume_work(work_suspended);
    void *wait_local_addr = entry->local_addr();
    auto client_idx = entry->get_client_idx();
    auto *client = rdma::get_client(client_idx);
    size_t qp_idx = client->get_qp_idx();
    const uint64_t remote_addr = entry->remote_addr();
    const size_t endpoint_idx = fetch_poll_endpoint(remote_addr);
    handler(entry, ddl);
    entry = fetch_wait_until_local(entry, wait_local_addr, qp_idx, client_idx,
                                   endpoint_idx, &scope);
  }
  profile::resume_work(work_suspended);
  void *local_ptr = entry->local_addr();
  record_simple_local_access(local_ptr);
  return local_ptr;
}

template <bool Mut>
inline void *ConcurrentArrayCache::fetch_lite(far_obj_t obj,
                                              const DataMissHandler &handler,
                                              DereferenceScope &scope) {
  auto entry = &get_entry_of(obj);
  if constexpr (Mut) {
    if (entry->has_recompute_recipe()) {
      far_obj_t resolved_owner = obj;
      (void)materialize_recompute_recipe_for_write(obj, scope,
                                                   &resolved_owner);
      if (!resolved_owner.is_null()) obj = resolved_owner;
      entry = &get_entry_of(obj);
    }
  }
  auto state = entry->load_state(std::memory_order::relaxed);
  bool fast_path = fetch_lite_fast_path<Mut>(state);
  if constexpr (Mut) {
    if (entry->has_recompute_recipe()) fast_path = false;
  }
  if (fast_path) [[likely]] {
    entry->refresh_demand_hotness(state);
    record_local_fast_path_access(*entry, Mut ? profile::ReferenceKind::Write
                                              : profile::ReferenceKind::Read);
    void *local_ptr = entry->local_addr();
    record_simple_local_access(local_ptr);
    return local_ptr;
  }
  return fetch_lite_slow_path<Mut>(obj, handler, scope);
}

template <bool Mut>
inline void *ConcurrentArrayCache::fetch_lite_no_profile(
    far_obj_t obj, const DataMissHandler &handler, DereferenceScope &scope) {
  auto entry = &get_entry_of(obj);
  if constexpr (Mut) {
    if (entry->has_recompute_recipe()) {
      far_obj_t resolved_owner = obj;
      (void)materialize_recompute_recipe_for_write(obj, scope,
                                                   &resolved_owner);
      if (!resolved_owner.is_null()) obj = resolved_owner;
      entry = &get_entry_of(obj);
    }
  }
  auto state = entry->load_state(std::memory_order::relaxed);
  bool fast_path = fetch_lite_fast_path<Mut>(state);
  if constexpr (Mut) {
    if (entry->has_recompute_recipe()) fast_path = false;
  }
  if (fast_path) [[likely]] {
    entry->refresh_demand_hotness(state);
    record_local_fast_path_reference(
        *entry,
        Mut ? profile::ReferenceKind::Write : profile::ReferenceKind::Read);
    void *local_ptr = entry->local_addr();
    record_simple_local_access(local_ptr);
    return local_ptr;
  }
  bool work_suspended = profile::suspend_work();
  bool at_local =
      post_fetch_lite_slow_path<Mut, false>(*entry, obj, scope, true);

  if (!at_local) [[unlikely]] {
    fetch_ddl_t ddl = create_fetch_ddl();
    void *wait_local_addr = entry->local_addr();
    auto client_idx = entry->get_client_idx();
    auto *client = rdma::get_client(client_idx);
    size_t qp_idx = client->get_qp_idx();
    const uint64_t remote_addr = entry->remote_addr();
    const size_t endpoint_idx = fetch_poll_endpoint(remote_addr);

    handler(entry, ddl);
    entry = fetch_wait_until_local(entry, wait_local_addr, qp_idx, client_idx,
                                   endpoint_idx, &scope);
  }

  profile::resume_work(work_suspended);
  void *local_ptr = entry->local_addr();
  if constexpr (Mut) {
    auto *block = static_cast<::starfish::allocator::BlockHead *>(local_ptr) - 1;
    const auto owner = block->obj_meta_data.load(std::memory_order_acquire);
    if (!owner.is_null()) {
      (void)detach_recompute_recipe_if_local(owner);
    }
  }
  record_simple_local_access(local_ptr);
  return local_ptr;
}

template <bool Mut>
inline void *ConcurrentArrayCache::fetch_lite_slow_path(
    far_obj_t obj, const DataMissHandler &handler, DereferenceScope &scope) {
  bool work_suspended = profile::suspend_work();
  auto entry = &get_entry_of(obj);
  bool at_local =
      post_fetch_lite_slow_path<Mut, true>(*entry, obj, scope, true);

  if (!at_local) [[unlikely]] {
    fetch_ddl_t ddl = create_fetch_ddl();
    void *wait_local_addr = entry->local_addr();
    auto client_idx = entry->get_client_idx();
    auto *client = rdma::get_client(client_idx);
    size_t qp_idx = client->get_qp_idx();
    const uint64_t remote_addr = entry->remote_addr();
    const size_t endpoint_idx = fetch_poll_endpoint(remote_addr);

    handler(entry, ddl);
    entry = fetch_wait_until_local(entry, wait_local_addr, qp_idx, client_idx,
                                   endpoint_idx, &scope);
  }

  profile::resume_work(work_suspended);
  void *local_ptr = entry->local_addr();
  if constexpr (Mut) {
    auto *block = static_cast<::starfish::allocator::BlockHead *>(local_ptr) - 1;
    const auto owner = block->obj_meta_data.load(std::memory_order_acquire);
    if (!owner.is_null()) {
      (void)detach_recompute_recipe_if_local(owner);
    }
  }
  record_simple_local_access(local_ptr);
  return local_ptr;
}

inline bool ConcurrentArrayCache::materialize_recompute_recipe_for_write(
    far_obj_t obj, DereferenceScope &scope, far_obj_t *resolved_owner) {
  if (resolved_owner != nullptr) *resolved_owner = obj;
  if (obj.is_null() || !get_entry_of(obj).has_recompute_recipe()) return false;
  ON_MISS_BEGIN
  ON_MISS_END
  void *local_ptr = fetch_lite<false>(obj, __on_miss__, scope);
  auto *block = static_cast<::starfish::allocator::BlockHead *>(local_ptr) - 1;
  const auto owner = block->obj_meta_data.load(std::memory_order_acquire);
  if (resolved_owner != nullptr) *resolved_owner = owner;
  return !owner.is_null() && detach_recompute_recipe_if_local(owner);
}

template <bool Mut>
inline std::pair<bool, void *> ConcurrentArrayCache::async_fetch_lite(
    far_obj_t obj, DereferenceScope &scope) {
  if constexpr (Mut) {
    if (get_entry_of(obj).has_recompute_recipe()) {
      ON_MISS_BEGIN
      ON_MISS_END
      void *local_addr = fetch_lite<Mut>(obj, __on_miss__, scope);
      return {true, local_addr};
    }
  }
  bool at_local = post_fetch_lite<Mut, true>(obj, scope);
  return {at_local, get_entry_of(obj).local_addr()};
}

template <bool Mut>
inline std::pair<bool, void *>
ConcurrentArrayCache::async_fetch_lite_no_profile(far_obj_t obj,
                                                  DereferenceScope &scope) {
  if constexpr (Mut) {
    if (get_entry_of(obj).has_recompute_recipe()) {
      ON_MISS_BEGIN
      ON_MISS_END
      void *local_addr =
          fetch_lite_no_profile<Mut>(obj, __on_miss__, scope);
      return {true, local_addr};
    }
  }
  bool at_local = post_fetch_lite<Mut, false>(obj, scope);
  return {at_local, get_entry_of(obj).local_addr()};
}

}  // namespace starfish::cache
