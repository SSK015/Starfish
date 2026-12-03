#pragma once

#include "mm/cache/concurrent_cache.hpp"

namespace starfish::cache {

namespace {

struct RecomputeRecipeSnapshot {
  recompute::InputState *inputs = nullptr;
  uint64_t arg = 0;
  uint64_t remote = FarObjectEntry::RemoteAddrInvalid48;
};

// Snapshot the binding while holding the existing entry move lock, then keep
// the InputState alive across replay. Legacy EntryFn callbacks receive only
// immutable context and must not touch cache state. ScopedEntryFn callbacks
// run on this requesting fibre with the active scope, after the entry lock has
// been released and outside CQ completion handling, so they may read declared
// far inputs without recursively acquiring the output entry.
inline bool snapshot_recompute_recipe(FarObjectEntry *entry,
                                      RecomputeRecipeSnapshot *snapshot) {
  if (entry == nullptr || snapshot == nullptr) return false;
  auto current = entry->load_state(std::memory_order_acquire);
  for (;;) {
    if (current.state != FETCHING) return false;
    if (current.invalid) {
      // Another publisher owns the move lock. Wait for its state
      // publication instead of returning with invalid=1 still held.
      uthread::yield();
      current = entry->load_state(std::memory_order_acquire);
      continue;
    }
    auto locked = current;
    locked.invalid = 1;
    if (!entry->cas_state_weak(current, locked)) continue;

    const auto binding = entry->recompute_binding();
    if (binding.inputs == nullptr) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      (void)entry->cas_state_strong(locked, unlocked);
      return false;
    }
    binding.inputs->retain();
    snapshot->inputs = binding.inputs;
    snapshot->arg = binding.arg;
    snapshot->remote = entry->remote_addr();

    auto unlocked = locked;
    unlocked.invalid = 0;
    if (!entry->cas_state_strong(locked, unlocked)) {
      snapshot->inputs->release();
      snapshot->inputs = nullptr;
      // The move lock normally makes this CAS unconditional, but a
      // concurrent publisher may have already converged the fetch. Do
      // not strand invalid=1: re-read state and retry under new owner.
      current = entry->load_state(std::memory_order_acquire);
      continue;
    }
    return true;
  }
}

inline void release_recompute_snapshot(RecomputeRecipeSnapshot &snapshot) {
  if (snapshot.inputs != nullptr) snapshot.inputs->release();
  snapshot = {};
}

inline FarObjectEntry *current_recipe_entry(
    ::starfish::allocator::BlockHead *block) {
  if (block == nullptr) return nullptr;
  const auto obj = block->obj_meta_data.load(std::memory_order_acquire);
  return obj.is_null() ? nullptr : &ConcurrentArrayCache::get_entry_of(obj);
}

}  // namespace

inline bool ConcurrentArrayCache::has_lost_recipe_backing(
    FarObjectEntry &entry, size_t endpoint) const {
  auto state = entry.load_state(std::memory_order_acquire);
  if (state.state != REMOTE || state.invalid || !entry.has_recompute_recipe())
    return false;
  auto locked = state;
  locked.invalid = 1;
  if (!entry.cas_state_strong(state, locked)) return false;
  const auto remote = entry.remote_addr();
  const bool bound = entry.recompute_binding().inputs != nullptr;
  auto unlocked = locked;
  unlocked.invalid = 0;
  ASSERT(entry.cas_state_strong(locked, unlocked));
  return bound && remote != FarObjectEntry::RemoteAddrInvalid48 &&
         ::starfish::get_config().map_remote_addr(remote).first == endpoint &&
         ec_recovery_endpoint_is_dead(endpoint);
}

inline bool ConcurrentArrayCache::recompute_recipe_assist_wait(
    FarObjectEntry *entry, size_t qp_idx, size_t client_idx,
    DereferenceScope *scope) {
  (void)qp_idx;
  if (entry == nullptr || entry->is_local() ||
      entry->load_state(std::memory_order_acquire).state != FETCHING ||
      !entry->has_recompute_recipe()) {
    return false;
  }

  void *local_addr = entry->local_addr();
  if (local_addr == nullptr) return false;
  auto *block = static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;

  // The failed WC or known-dead prepost path closes this gate. If it is not
  // closed, the normal READ path still owns the fetch epoch.
  if (!::starfish::allocator::normal_read_recovery_active(block)) {
    return false;
  }

  // Pin before claiming the block owner. A fetch can be concurrently moved
  // or deallocated between the initial check and this assist.
  if (!pin_fetch_entry_for_recovery(entry)) return true;
  FarObjectEntry *pinned_entry = entry;
  const auto current_obj = block->obj_meta_data.load(std::memory_order_acquire);
  if (current_obj.is_null()) {
    unpin_fetch_entry_for_recovery(pinned_entry);
    return true;
  }
  pinned_entry = &get_entry_of(current_obj);
  const auto pinned_state = pinned_entry->load_state(std::memory_order_acquire);
  if (pinned_state.state != FETCHING || pinned_state.invalid ||
      pinned_entry->local_addr() != block->get_object_ptr() ||
      !pinned_entry->has_recompute_recipe()) {
    unpin_fetch_entry_for_recovery(pinned_entry);
    return true;
  }
  entry = pinned_entry;

  auto *client = rdma::get_client(client_idx);
  if (client == nullptr) {
    unpin_fetch_entry_for_recovery(entry);
    return false;
  }

  // Never rebuild over bytes that a prior ordinary READ may still write.
  if (block->pending_rdma_reads.load(std::memory_order_acquire) != 0) {
    if (!ec_recovery_drain_normal_reads_once(block)) {
      unpin_fetch_entry_for_recovery(entry);
      return true;
    }
  }

  // Reuse the allocator's single owner bit: bit 0 is ordinary-READ gate,
  // bit 1 is the one-winner recovery owner.
  if (!::starfish::allocator::try_claim_degraded_read(block)) {
    unpin_fetch_entry_for_recovery(entry);
    uthread::yield();
    return true;
  }

  RecomputeRecipeSnapshot snapshot;
  if (!snapshot_recompute_recipe(entry, &snapshot)) {
    release_degraded_read_owner(block);
    FarObjectEntry *owner = current_recipe_entry(block);
    unpin_fetch_entry_for_recovery(owner != nullptr ? owner : entry);
    return true;
  }

  // An asynchronous poll without a scope leaves scoped replay to its waiter.
  // Recheck FETCHING under the owner bit before retaining any recipe snapshot.
  if (scope == nullptr && snapshot.inputs->requires_scope()) {
    release_recompute_snapshot(snapshot);
    release_degraded_read_owner(block);
    FarObjectEntry *owner = current_recipe_entry(block);
    unpin_fetch_entry_for_recovery(owner != nullptr ? owner : entry);
    return false;
  }

  const auto stable_obj = block->obj_meta_data.load(std::memory_order_acquire);
  if (stable_obj.is_null()) {
    release_recompute_snapshot(snapshot);
    release_degraded_read_owner(block);
    unpin_fetch_entry_for_recovery(entry);
    return true;
  }
  const size_t bytes = stable_obj.size;
  // The entry lock has been released. The retained input snapshot and
  // block owner pin keep this particular restoration valid across a batch.
  if (const auto loss = snapshot.inputs->on_loss) {
    try {
      if (snapshot.remote != FarObjectEntry::RemoteAddrInvalid48) {
        const auto endpoint =
            ::starfish::get_config().map_remote_addr(snapshot.remote).first;
        if (ec_recovery_endpoint_is_dead(endpoint))
          loss(snapshot.inputs->context.get(), endpoint);
      } else {
        // Virtual evictions have no flat address; only report confirmed losses.
        for (size_t ep = 0; ep < ec_recovery_endpoint_count(); ++ep)
          if (ec_recovery_endpoint_is_dead(ep))
            loss(snapshot.inputs->context.get(), ep);
      }
    } catch (...) {
      // A failed optional preparation cannot suppress authoritative replay.
    }
  }
  bool rebuilt = false;
  try {
    rebuilt = snapshot.inputs->invoke(block->get_object_ptr(), bytes,
                                      snapshot.arg, scope);
  } catch (...) {
    rebuilt = false;
  }
  release_recompute_snapshot(snapshot);

  if (!rebuilt) {
    recomputable_failures_.fetch_add(1, std::memory_order_relaxed);
    release_degraded_read_owner(block);
    FarObjectEntry *owner = current_recipe_entry(block);
    unpin_fetch_entry_for_recovery(owner != nullptr ? owner : entry);
    ERROR("recompute recipe callback failed");
  }

  ibv_wc synthetic{};
  synthetic.status = IBV_WC_SUCCESS;
  synthetic.opcode = IBV_WC_RDMA_READ;
  synthetic.wr_id = reinterpret_cast<uint64_t>(block->get_object_ptr());
  synthetic.byte_len = static_cast<uint32_t>(bytes);
  handle_rdma_read_complete(synthetic, false, true);

  FarObjectEntry *owner = current_recipe_entry(block);
  const bool published =
      owner != nullptr &&
      owner->load_state(std::memory_order_acquire).state == LOCAL &&
      owner->local_addr() == block->get_object_ptr();
  if (!published) {
    recomputable_failures_.fetch_add(1, std::memory_order_relaxed);
    release_degraded_read_owner(block);
    if (owner != nullptr)
      unpin_fetch_entry_for_recovery(owner);
    else
      unpin_fetch_entry_for_recovery(entry);
    ERROR("recompute recipe publication failed");
  }

  recomputable_restored_.fetch_add(1, std::memory_order_relaxed);
  release_degraded_read_owner(block);
  unpin_fetch_entry_for_recovery(owner != nullptr ? owner : entry);
  return true;
}

inline bool ConcurrentArrayCache::begin_recompute_recipe_protection(
    far_obj_t obj) {
  const auto &config = ::starfish::get_config();
  if (obj.is_null() || !config.exclusive_cache ||
      !config.is_ec_batch_mode())
    return false;
  auto &entry = get_entry_of(obj);
  for (;;) {
    auto current = entry.load_state(std::memory_order_acquire);
    if (!entry.has_recompute_recipe()) return false;
    if (current.invalid || current.state == BUSY ||
        current.state == EVICTING || current.state == FETCHING) {
      if (current.state == EVICTING) (void)ec_batch_poll_all_cqs_once();
      uthread::yield();
      continue;
    }
    auto locked = current;
    locked.invalid = 1;
    if (!entry.cas_state_weak(current, locked)) continue;
    if (!entry.has_recompute_recipe()) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      ASSERT(entry.cas_state_strong(locked, unlocked));
      return false;
    }
    entry.mark_recompute_recipe_protection_locked();
    auto unlocked = locked;
    unlocked.invalid = 0;
    ASSERT(entry.cas_state_strong(locked, unlocked));
    return true;
  }
}

inline bool ConcurrentArrayCache::replay_recipe_output_for_input_mutation(
    far_obj_t obj, DereferenceScope &scope) {
  if (obj.is_null() || !::starfish::get_config().is_ec_batch_mode())
    return false;
  auto &entry = get_entry_of(obj);
  pin(obj);
  struct UnpinGuard {
    ConcurrentArrayCache *cache;
    far_obj_t object;
    ~UnpinGuard() { cache->unpin(object); }
  } unpin_guard{this, obj};

  void *local_addr = entry.local_addr();
  if (local_addr == nullptr) return false;
  RecomputeRecipeSnapshot snapshot;
  for (;;) {
    auto current = entry.load_state(std::memory_order_acquire);
    if (current.invalid || current.state == BUSY ||
        current.state == EVICTING || current.state == FETCHING) {
      uthread::yield();
      continue;
    }
    if (!entry.has_recompute_recipe() ||
        (current.state != LOCAL && current.state != PINNED &&
         current.state != MARKED) ||
        entry.local_addr() != local_addr)
      return false;
    auto locked = current;
    locked.invalid = 1;
    if (!entry.cas_state_weak(current, locked)) continue;
    if (!entry.has_recompute_recipe() || entry.local_addr() != local_addr) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      ASSERT(entry.cas_state_strong(locked, unlocked));
      return false;
    }
    const auto binding = entry.recompute_binding();
    if (binding.inputs == nullptr) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      ASSERT(entry.cas_state_strong(locked, unlocked));
      return false;
    }
    binding.inputs->retain();
    snapshot.inputs = binding.inputs;
    snapshot.arg = binding.arg;
    snapshot.remote = entry.remote_addr();
    auto unlocked = locked;
    unlocked.invalid = 0;
    ASSERT(entry.cas_state_strong(locked, unlocked));
    break;
  }
  struct SnapshotGuard {
    RecomputeRecipeSnapshot &snapshot;
    ~SnapshotGuard() { release_recompute_snapshot(snapshot); }
  } snapshot_guard{snapshot};

  std::vector<uint8_t> replayed(obj.size);
  if (!snapshot.inputs->invoke(replayed.data(), replayed.size(), snapshot.arg,
                               &scope))
    return false;

  for (;;) {
    auto current = entry.load_state(std::memory_order_acquire);
    if (current.invalid || current.state == BUSY ||
        current.state == EVICTING) {
      uthread::yield();
      continue;
    }
    if (!entry.has_recompute_recipe() ||
        entry.local_addr() != local_addr ||
        (current.state != LOCAL && current.state != PINNED &&
         current.state != MARKED))
      return false;
    auto locked = current;
    locked.invalid = 1;
    if (!entry.cas_state_weak(current, locked)) continue;
    if (!entry.has_recompute_recipe() || entry.local_addr() != local_addr ||
        entry.recompute_binding().inputs != snapshot.inputs) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      ASSERT(entry.cas_state_strong(locked, unlocked));
      return false;
    }
    const bool matches =
        std::memcmp(local_addr, replayed.data(), replayed.size()) == 0;
    auto unlocked = locked;
    unlocked.invalid = 0;
    ASSERT(entry.cas_state_strong(locked, unlocked));
    return matches;
  }
}

inline bool ConcurrentArrayCache::has_ec_recompute_recipe_backing(
    far_obj_t obj) const {
  if (obj.is_null() || !::starfish::get_config().is_ec_batch_mode())
    return false;
  const auto &entry = get_entry_of(obj);
  const auto state = entry.load_state(std::memory_order_acquire);
  if (state.state != REMOTE || state.invalid) return false;
  const auto remote = entry.remote_addr();
  return remote != FarObjectEntry::RemoteAddrInvalid48 &&
         remote_allocator.small_object_stripe_manager().owns(remote);
}

inline bool ConcurrentArrayCache::force_recompute_recipe_ec(far_obj_t obj) {
  if (obj.is_null() || !::starfish::get_config().is_ec_batch_mode())
    return false;
  auto &entry = get_entry_of(obj);
  if (!entry.has_recompute_recipe()) return false;
  auto state = entry.load_state(std::memory_order_acquire);
  if (state.state == REMOTE) return has_ec_recompute_recipe_backing(obj);
  if (state.invalid || state.state == BUSY || state.state == EVICTING ||
      state.state == FETCHING || state.state == PINNED ||
      state.ref_cnt != 0) {
    if (state.state == EVICTING) (void)ec_batch_poll_all_cqs_once();
    return false;
  }
  if (state.state != LOCAL && state.state != MARKED) return false;
  void *local_addr = entry.local_addr();
  if (local_addr == nullptr) return false;
  auto *block =
      static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;
  const size_t client_idx = rdma::thread_info.thread_id;
  if (rdma::get_client(client_idx) == nullptr) return false;
  EvictBufferSet buffers;
  buffers.init(::starfish::get_config().server_count);

  // Lock the entry before deriving/using its block. Normal fetch, free and
  // eviction paths honor this move lock; it remains held until try_evict
  // publishes EVICTING and takes its own write reference.
  auto locked = state;
  locked.invalid = 1;
  if (!entry.cas_state_weak(state, locked)) return false;
  if (entry.local_addr() != local_addr ||
      block->obj_meta_data.load(std::memory_order_acquire) != obj) {
    auto unlocked = locked;
    unlocked.invalid = 0;
    ASSERT(entry.cas_state_strong(locked, unlocked));
    return false;
  }
  auto target = locked;
  target.state = MARKED;
  target.hotness = 0;
  if (!entry.cas_state_strong(locked, target))
    ERROR("recompute protection lost its move lock before eviction");

  const auto result = try_evict(block, buffers, true, obj);
  buffers.flush_all(client_idx, this);
  (void)ec_batch_poll_all_cqs_once();
  return result == EVICTING && has_ec_recompute_recipe_backing(obj);
}

inline bool
ConcurrentArrayCache::detach_recompute_recipe_after_protection(far_obj_t obj) {
  if (!has_ec_recompute_recipe_backing(obj)) return false;
  auto &entry = get_entry_of(obj);
  recompute::InputState *inputs = nullptr;
  for (;;) {
    auto current = entry.load_state(std::memory_order_acquire);
    if (current.invalid || current.state == BUSY ||
        current.state == EVICTING) {
      uthread::yield();
      continue;
    }
    if (current.state != REMOTE || !entry.has_recompute_recipe())
      return !entry.has_recompute_recipe();
    const auto remote = entry.remote_addr();
    if (remote == FarObjectEntry::RemoteAddrInvalid48 ||
        !remote_allocator.small_object_stripe_manager().owns(remote))
      return false;
    auto locked = current;
    locked.invalid = 1;
    if (!entry.cas_state_weak(current, locked)) continue;
    if (entry.load_state(std::memory_order_relaxed).state != REMOTE ||
        entry.remote_addr() != remote ||
        !remote_allocator.small_object_stripe_manager().owns(remote) ||
        !entry.has_recompute_recipe()) {
      auto unlocked = locked;
      unlocked.invalid = 0;
      ASSERT(entry.cas_state_strong(locked, unlocked));
      return !entry.has_recompute_recipe();
    }
    inputs = entry.detach_recompute_recipe_remote_locked();
    ASSERT(inputs != nullptr);
    auto unlocked = locked;
    unlocked.invalid = 0;
    ASSERT(entry.cas_state_strong(locked, unlocked));
    break;
  }
  inputs->release();
  return true;
}

}  // namespace starfish::cache
