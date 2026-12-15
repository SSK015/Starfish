#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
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

  using SlotIndex = uint16_t;
  static constexpr size_t kMinSlotBytes = 64;
  static constexpr SlotIndex kLive = std::numeric_limits<SlotIndex>::max();
  static_assert(kShardBytes / kMinSlotBytes < kLive);

  struct Slab {
    uint64_t base = ::starfish::allocator::remote::InvalidRemoteAddr;
    // Each slot is live or links to the next free slot. links.size() ends
    // the chain. Initial order is ascending, recycled slots are LIFO.
    std::vector<SlotIndex> links;
    SlotIndex first_free = 0;
    SlotIndex in_use = 0;

    bool full() const { return first_free == links.size(); }
  };

  using SlabList = std::list<Slab>;

  struct ClassPool {
    // Partially free slabs precede full slabs. Splicing a node within
    // this list preserves every outstanding slab iterator.
    SlabList slabs;
  };

  using Classes = std::map<Key, ClassPool>;
  struct SlabRef {
    Classes::iterator pool;
    SlabList::iterator slab;
  };
  using SlabIndex = std::unordered_map<uint64_t, SlabRef>;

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
    size_t rounded = kMinSlotBytes;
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
      auto &pool = existing_pool->second;
      if (!pool.slabs.empty() && !pool.slabs.front().full())
        return claim_slot_locked(key, pool, pool.slabs.begin());
    }

    if (!can_reserve_shard_locked()) {
      reclaim_idle_slabs_locked();
      if (!can_reserve_shard_locked()) return invalid_addr();
    }

    const size_t slot_count = kShardBytes / rounded;
    std::vector<SlotIndex> links;
    try {
      links.reserve(slot_count);
      for (size_t i = 1; i <= slot_count; ++i)
        links.push_back(static_cast<SlotIndex>(i));
    } catch (const std::bad_alloc &) {
      return invalid_addr();
    }

    auto pool = classes_.end();
    SlabList::iterator slab;
    SlabIndex::node_type index;
    try {
      pool = classes_.try_emplace(key).first;
      // Reserve the index node and buckets before acquiring remote space.
      // The sentinel is outside the shard-number range. Under the pool
      // lock, reinserting this node at the same size needs no growth.
      auto pending = slab_index_.try_emplace(invalid_addr(), SlabRef{});
      index = slab_index_.extract(pending.first);
      slab = pool->second.slabs.emplace(pool->second.slabs.begin());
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

    // The allocator leases aligned, disjoint shard units. Both halves of
    // one remote region may be in use by separate pools or size classes.
    index.key() = base / kShardBytes;
    index.mapped() = SlabRef{pool, slab};
    if (!slab_index_.insert(std::move(index)).inserted) {
      // Never return a duplicate lease that is still owned by another slab.
      pool->second.slabs.erase(slab);
      if (pool->second.slabs.empty()) classes_.erase(pool);
      return invalid_addr();
    }
    slab->base = base;
    slab->links = std::move(links);
    reserved_bytes_ += kShardBytes;
    return claim_slot_locked(key, pool->second, slab);
  }

  // The heap accounts for whole shard reservations separately. For a
  // sampled active allocation count include only live, rounded slots.
  void add_endpoint_usage(std::vector<uint64_t> &bytes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto &[key, pool] : classes_) {
      const auto [endpoint, width] = key;
      uint64_t count = 0;
      for (const auto &slab : pool.slabs) count += slab.in_use;
      bytes.at(endpoint) += count * width;
    }
  }

  // Count retained link capacity and hash buckets even when unused. The
  // container node overhead follows the same estimate as the other tables.
  size_t metadata_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t bytes = sizeof(*this);
    bytes += classes_.size() *
             (sizeof(Classes::value_type) +
              3 * sizeof(void *));
    for (const auto &entry : classes_) {
      for (const auto &slab : entry.second.slabs) {
        bytes += sizeof(Slab) + 3 * sizeof(void *);
        bytes += slab.links.capacity() * sizeof(SlotIndex);
      }
    }
    bytes += slab_index_.bucket_count() * sizeof(void *);
    bytes += slab_index_.size() *
             (sizeof(SlabIndex::value_type) +
              2 * sizeof(void *));
    return bytes;
  }

  // Exactly one release per lease. Reject unknown, misaligned and already
  // free slots. As before, a reused address alone cannot identify a prior lease.
  void release(uint64_t addr) {
    if (addr == invalid_addr()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = slab_index_.find(addr / kShardBytes);
    if (found == slab_index_.end()) return;
    auto pool = found->second.pool;
    auto slab = found->second.slab;
    const size_t width = pool->first.second;
    const uint64_t offset = addr - slab->base;
    if (offset >= kShardBytes || (offset & (width - 1)) != 0) return;
    const size_t slot = offset >> std::countr_zero(width);
    if (slot >= slab->links.size() || slab->links[slot] != kLive) return;

    if (slab->full()) {
      auto &slabs = pool->second.slabs;
      slabs.splice(slabs.begin(), slabs, slab);
    }
    slab->links[slot] = slab->first_free;
    slab->first_free = static_cast<SlotIndex>(slot);
    --slab->in_use;
    if (slab->in_use == 0 &&
        ::starfish::allocator::remote::remote_global_heap
            .release_whole_region(slab->base)) {
      slab_index_.erase(found);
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
          slab_index_.erase(slab->base / kShardBytes);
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
    if (slab == pool.slabs.end() || slab->full()) return invalid_addr();
    const SlotIndex slot = slab->first_free;
    slab->first_free = slab->links[slot];
    slab->links[slot] = kLive;
    ++slab->in_use;
    if (slab->full())
      pool.slabs.splice(pool.slabs.end(), pool.slabs, slab);
    return slab->base + static_cast<uint64_t>(slot) * key.second;
  }

  mutable std::mutex mutex_;
  Classes classes_;
  SlabIndex slab_index_;  // indexed by aligned shard number, not remote region
  size_t capacity_bytes_ = 0;
  size_t reserved_bytes_ = 0;
  bool capacity_configured_ = false;
};

}  // namespace starfish::cache::design2::temporary_replica
