#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mm/allocator/region_remote_allocator.hpp"

namespace starfish::cache::design2::temporary_replica {

// Shard-sized remote slabs are divided into power-of-two slots. The charge
// reported to the directory is this rounded slot size; physical capacity is
// separately capped in whole EC shard units.
class SlotPool {
 private:
  static constexpr size_t kShardBytes = ::starfish::allocator::RegionSize;
  using Key = std::pair<size_t, size_t>;  // endpoint, rounded slot size

  struct Slab {
    uint64_t base = ::starfish::allocator::remote::InvalidRemoteAddr;
    std::vector<size_t> free_slots;
    size_t in_use = 0;
  };

  using SlabList = std::list<Slab>;

  struct ClassPool {
    SlabList slabs;
  };

  struct LiveSlot {
    Key key{};
    SlabList::iterator slab;
    size_t slot_index = 0;
  };

 public:
  SlotPool() = default;
  SlotPool(const SlotPool &) = delete;
  SlotPool &operator=(const SlotPool &) = delete;

  ~SlotPool() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto &entry : classes_) {
      for (auto &slab : entry.second.slabs) {
        if (slab.in_use == 0) {
          (void)::starfish::allocator::remote::remote_global_heap
              .release_whole_region(slab.base);
        }
      }
    }
  }

  // Round to the next power-of-two class, with a 64-byte minimum. Zero means
  // the request cannot be represented by one shard-sized slab.
  static size_t slot_size(size_t requested_bytes) noexcept {
    if (requested_bytes == 0 || requested_bytes > kShardBytes) return 0;
    size_t rounded = 64;
    while (rounded < requested_bytes) rounded <<= 1;
    return rounded;
  }

  static size_t charge_bytes(size_t requested_bytes) noexcept {
    return slot_size(requested_bytes);
  }

  // Set once during allocator initialization, before any allocations.
  void set_capacity(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    capacity_bytes_ = bytes;
    capacity_configured_ = true;
  }

  // Return InvalidRemoteAddr on an unsupported size, an invalid endpoint, or
  // remote-capacity pressure. One shard unit backs many objects of this class.
  uint64_t allocate(size_t endpoint, size_t requested_bytes) {
    const size_t rounded = slot_size(requested_bytes);
    if (rounded == 0) return invalid_addr();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!capacity_configured_) return invalid_addr();

    const Key key{endpoint, rounded};
    auto existing_pool = classes_.find(key);
    if (existing_pool != classes_.end()) {
      for (auto slab = existing_pool->second.slabs.begin();
           slab != existing_pool->second.slabs.end(); ++slab) {
        if (slab->free_slots.empty()) continue;
        return claim_slot_locked(key, existing_pool->second, slab);
      }
    }

    if (!can_reserve_shard_locked()) {
      reclaim_idle_slabs_locked();
      if (!can_reserve_shard_locked()) return invalid_addr();
    }

    const size_t slot_count = kShardBytes / rounded;
    std::vector<size_t> free_slots;
    try {
      free_slots.reserve(slot_count);
      for (size_t i = slot_count; i != 0; --i) {
        free_slots.push_back(i - 1);
      }
    } catch (const std::bad_alloc &) {
      return invalid_addr();
    }

    auto pool = classes_.end();
    SlabList::iterator slab;
    try {
      pool = classes_.try_emplace(key).first;
      slab = pool->second.slabs.emplace(pool->second.slabs.end());
    } catch (const std::bad_alloc &) {
      if (pool != classes_.end() && pool->second.slabs.empty())
        classes_.erase(pool);
      return invalid_addr();
    }

    const uint64_t base =
        ::starfish::allocator::remote::remote_global_heap
            .allocate_whole_region_on_endpoint(endpoint);
    if (base == invalid_addr() || base % kShardBytes != 0) {
      if (base != invalid_addr()) {
        (void)::starfish::allocator::remote::remote_global_heap
            .release_whole_region(base);
      }
      pool->second.slabs.erase(slab);
      if (pool->second.slabs.empty()) classes_.erase(pool);
      return invalid_addr();
    }

    slab->base = base;
    slab->free_slots = std::move(free_slots);
    reserved_bytes_ += kShardBytes;
    const uint64_t addr = claim_slot_locked(key, pool->second, slab);
    if (addr == invalid_addr() && slab->in_use == 0 &&
        ::starfish::allocator::remote::remote_global_heap
            .release_whole_region(slab->base)) {
      reserved_bytes_ -= kShardBytes;
      pool->second.slabs.erase(slab);
      if (pool->second.slabs.empty()) classes_.erase(pool);
    }
    return addr;
  }

  // Approximate heap metadata retained by the pool. This includes free-slot
  // vectors and hash-table buckets, so shutdown reports account for both live
  // objects and allocator overhead.
  size_t metadata_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t bytes = sizeof(*this);
    bytes += classes_.size() *
             (sizeof(std::map<Key, ClassPool>::value_type) +
              3 * sizeof(void *));
    for (const auto &entry : classes_) {
      for (const auto &slab : entry.second.slabs) {
        bytes += sizeof(Slab) + 3 * sizeof(void *);
        bytes += slab.free_slots.capacity() * sizeof(size_t);
      }
    }
    bytes += live_slots_.bucket_count() * sizeof(void *);
    bytes += live_slots_.size() *
             (sizeof(std::unordered_map<uint64_t, LiveSlot>::value_type) +
              2 * sizeof(void *));
    return bytes;
  }

  // The allocation contract requires one release per successful allocate.
  // Unknown/stale addresses are ignored rather than freeing another slab.
  void release(uint64_t addr) {
    if (addr == invalid_addr()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto live = live_slots_.find(addr);
    if (live == live_slots_.end()) return;

    const LiveSlot slot = live->second;
    auto pool = classes_.find(slot.key);
    if (pool == classes_.end()) {
      live_slots_.erase(live);
      return;
    }
    auto slab = slot.slab;
    if (slab == pool->second.slabs.end() || slab->in_use == 0 ||
        slab->base + slot.slot_index * slot.key.second != addr) {
      live_slots_.erase(live);
      return;
    }

    live_slots_.erase(live);
    slab->free_slots.push_back(slot.slot_index);
    --slab->in_use;
    if (slab->in_use == 0 &&
        ::starfish::allocator::remote::remote_global_heap
            .release_whole_region(slab->base)) {
      reserved_bytes_ -= kShardBytes;
      pool->second.slabs.erase(slab);
      if (pool->second.slabs.empty()) classes_.erase(pool);
    }
  }

 private:
  static constexpr uint64_t invalid_addr() {
    return ::starfish::allocator::remote::InvalidRemoteAddr;
  }

  bool can_reserve_shard_locked() const {
    return capacity_configured_ && reserved_bytes_ <= capacity_bytes_ &&
           kShardBytes <= capacity_bytes_ - reserved_bytes_;
  }

  void reclaim_idle_slabs_locked() {
    for (auto pool = classes_.begin(); pool != classes_.end();) {
      auto &slabs = pool->second.slabs;
      for (auto slab = slabs.begin(); slab != slabs.end();) {
        if (slab->in_use == 0 &&
            ::starfish::allocator::remote::remote_global_heap
                .release_whole_region(slab->base)) {
          reserved_bytes_ -= kShardBytes;
          slab = slabs.erase(slab);
          if (can_reserve_shard_locked()) break;
        } else {
          ++slab;
        }
      }
      if (slabs.empty()) {
        pool = classes_.erase(pool);
      } else {
        ++pool;
      }
      if (can_reserve_shard_locked()) return;
    }
  }

  uint64_t claim_slot_locked(const Key &key, ClassPool &pool,
                             SlabList::iterator slab) {
    if (slab == pool.slabs.end() || slab->free_slots.empty())
      return invalid_addr();
    const size_t slot_index = slab->free_slots.back();
    slab->free_slots.pop_back();
    const uint64_t addr = slab->base + slot_index * key.second;
    try {
      const auto inserted =
          live_slots_.emplace(addr, LiveSlot{key, slab, slot_index});
      if (!inserted.second) {
        slab->free_slots.push_back(slot_index);
        return invalid_addr();
      }
    } catch (const std::bad_alloc &) {
      slab->free_slots.push_back(slot_index);
      return invalid_addr();
    }
    ++slab->in_use;
    return addr;
  }

  mutable std::mutex mutex_;
  std::map<Key, ClassPool> classes_;
  std::unordered_map<uint64_t, LiveSlot> live_slots_;
  size_t capacity_bytes_ = 0;
  size_t reserved_bytes_ = 0;
  bool capacity_configured_ = false;
};

}  // namespace starfish::cache::design2::temporary_replica
