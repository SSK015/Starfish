#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <thread>

#include "ft/replication/replica_slots.hpp"
#include "transport/rdma/config.hpp"

namespace starfish {
static rdma::Configure config;
const rdma::Configure &get_config() { return config; }
}  // namespace starfish

namespace starfish::allocator::remote {
RemoteGlobalHeap remote_global_heap;
}  // namespace starfish::allocator::remote

int main() {
  using namespace starfish;
  using allocator::remote::InvalidRemoteAddr;
  using cache::design2::temporary_replica::SlotPool;
  auto &heap = allocator::remote::remote_global_heap;
  constexpr size_t shard_bytes = allocator::RegionSize;
  config.ft_method_type = rdma::Configure::FT_EC_BATCH;
  config.mapping_type = rdma::Configure::MAPPING_RANGE;
  config.server_count = 6;
  config.server_buffer_size = allocator::remote::RegionSize;
  config.remote_total = config.server_count * config.server_buffer_size;
  heap.register_remote(config.remote_total);

  SlotPool slots;
  slots.set_capacity(shard_bytes);
  assert(SlotPool::slot_size(1) == 64);
  assert(SlotPool::slot_size(64) == 64);
  assert(SlotPool::slot_size(65) == 128);
  assert(SlotPool::slot_size(shard_bytes) == shard_bytes);
  assert(SlotPool::slot_size(shard_bytes + 1) == 0);
  const uint64_t first = slots.allocate(0, 64);
  const uint64_t second = slots.allocate(0, 64);
  assert(first != InvalidRemoteAddr && second != InvalidRemoteAddr);
  assert(first != second && first / shard_bytes == second / shard_bytes);
  assert(slots.allocate(1, 64) == InvalidRemoteAddr);

  const uint64_t neighbor = heap.allocate_whole_region_on_endpoint(0);
  assert(neighbor != InvalidRemoteAddr);
  assert(heap.allocate_whole_region_on_endpoint(0) == InvalidRemoteAddr);

  slots.release(first);
  assert(heap.allocate_whole_region_on_endpoint(0) == InvalidRemoteAddr);
  slots.release(second);

  const uint64_t returned = heap.allocate_whole_region_on_endpoint(0);
  assert(returned == (first / shard_bytes) * shard_bytes);
  assert(heap.release_whole_region(neighbor));
  assert(heap.release_whole_region(returned));

  const uint64_t reuse_of_credit = slots.allocate(1, 1024);
  assert(reuse_of_credit != InvalidRemoteAddr);
  assert(config.map_remote_addr(reuse_of_credit).first == 1);
  slots.release(reuse_of_credit);

  // Releasing the last live slot returns its physical shard and metadata;
  // repeated repair attempts cannot accumulate empty slab tombstones.
  const size_t metadata_baseline = slots.metadata_bytes();
  for (size_t attempt = 0; attempt < 8; ++attempt) {
    const uint64_t leased = slots.allocate(2, 4096);
    assert(leased != InvalidRemoteAddr);
    assert(slots.metadata_bytes() > metadata_baseline);
    slots.release(leased);
    assert(slots.metadata_bytes() == metadata_baseline);
    const uint64_t reclaimed =
        heap.allocate_whole_region_on_endpoint(2);
    assert(reclaimed != InvalidRemoteAddr);
    assert(heap.release_whole_region(reclaimed));
  }

  // Two slabs for one endpoint. Fill both, free a non-front slot, and
  // refill under a hard capacity limit. Existing live addresses must
  // still release the right slab after every splice.
  slots.set_capacity(2 * shard_bytes);
  constexpr size_t half = shard_bytes / 2;
  const auto a = slots.allocate(0, half);
  const auto b = slots.allocate(0, half);
  const auto c = slots.allocate(0, half);
  const auto d = slots.allocate(0, half);
  assert(a != InvalidRemoteAddr && b != InvalidRemoteAddr &&
         c != InvalidRemoteAddr && d != InvalidRemoteAddr);
  assert(a != b && c != d && a / shard_bytes == b / shard_bytes &&
         c / shard_bytes == d / shard_bytes && a / shard_bytes != c / shard_bytes);
  assert(slots.allocate(0, half) == InvalidRemoteAddr);
  for (int i = 0; i < 4; ++i) {
    slots.release(d);
    assert(slots.allocate(0, half) == d);
    slots.release(a);
    assert(slots.allocate(0, half) == a);
  }
  slots.release(d);
  slots.release(a);
  const auto x = slots.allocate(0, half);
  const auto y = slots.allocate(0, half);
  assert((x == d && y == a) || (x == a && y == d));
  slots.release(b);
  slots.release(c);
  slots.release(x);
  slots.release(y);
  const auto whole1 = slots.allocate(0, shard_bytes);
  const auto whole2 = slots.allocate(0, shard_bytes);
  assert(whole1 != InvalidRemoteAddr && whole2 != InvalidRemoteAddr &&
         whole1 != whole2);
  slots.release(whole1);
  slots.release(whole2);

  // A rejected backend request must leave no pending index or capacity.
  assert(slots.allocate(config.server_count, 64) == InvalidRemoteAddr);
  assert(slots.metadata_bytes() == metadata_baseline);

  // Both halves of a remote region can coexist in different size classes.
  // A 64-byte-aligned address need not be a valid slot in the second class.
  const auto small = slots.allocate(3, 1);
  const auto large = slots.allocate(3, 129);
  assert(small != InvalidRemoteAddr && large != InvalidRemoteAddr);
  assert(small != large);
  assert(small / allocator::remote::RegionSize ==
         large / allocator::remote::RegionSize);
  assert(small % shard_bytes == 0 && large % shard_bytes == 0);
  slots.release(InvalidRemoteAddr);
  slots.release(small + 1);
  slots.release(large + 64);
  slots.release(large + 256);  // aligned but never allocated
  slots.release(large + shard_bytes - 1);
  assert(slots.allocate(4, 64) == InvalidRemoteAddr);
  const auto next = slots.allocate(3, 255);
  assert(next == large + 256);
  std::vector<uint64_t> usage(config.server_count, 100);
  slots.add_endpoint_usage(usage);
  for (size_t i = 0; i < usage.size(); ++i)
    assert(usage[i] == (i == 3 ? 100 + 64 + 2 * 256 : 100));
  slots.release(large);
  slots.release(large);
  assert(slots.allocate(4, 64) == InvalidRemoteAddr);
  assert(slots.allocate(3, 256) == large);
  const auto third = slots.allocate(3, 256);
  assert(third == large + 512);
  slots.release(next);
  slots.release(third);
  slots.release(large);
  slots.release(small);
  std::vector<uint64_t> empty(config.server_count, 0);
  slots.add_endpoint_usage(empty);
  for (auto value : empty) assert(value == 0);
  assert(slots.metadata_bytes() == metadata_baseline);

  // Maximum slot index and a nonsequential free chain. Only one compact
  // link per slot should be retained regardless of the number of leases.
  slots.set_capacity(shard_bytes);
  constexpr size_t count = shard_bytes / 64;
  const auto base = slots.allocate(0, 64);
  assert(base != InvalidRemoteAddr && base % shard_bytes == 0);
  const size_t retained = slots.metadata_bytes();
  assert(retained >= metadata_baseline + count * sizeof(uint16_t));
  assert(retained < metadata_baseline + count * sizeof(uint32_t));
  for (size_t i = 1; i < count; ++i)
    assert(slots.allocate(0, 64) == base + i * 64);
  assert(slots.metadata_bytes() == retained);
  assert(slots.allocate(0, 64) == InvalidRemoteAddr);
  const auto permuted = [base](size_t i) {
    return base + ((i * 73) % count) * 64;
  };
  for (size_t i = 1; i < count; ++i) {
    slots.release(permuted(i));
    slots.release(permuted(i));
  }
  for (size_t i = count - 1; i != 0; --i)
    assert(slots.allocate(0, 64) == permuted(i));
  assert(slots.allocate(0, 64) == InvalidRemoteAddr);
  for (size_t i = 0; i < count; ++i) slots.release(base + i * 64);
  slots.release(base);
  assert(slots.metadata_bytes() == metadata_baseline);

  // Keep one reference while multiple owners repeatedly allocate and
  // recycle slots in the same slab. The anchor also fixes its base address.
  const auto anchor = slots.allocate(1, 512);
  assert(anchor != InvalidRemoteAddr);
  std::array<std::atomic<bool>, shard_bytes / 512> active{};
  std::array<std::thread, 4> workers;
  for (auto &worker : workers) {
    worker = std::thread([&] {
      std::array<uint64_t, 16> owned{};
      for (size_t round = 0; round < 64; ++round) {
        for (auto &addr : owned) {
          addr = slots.allocate(1, 511);
          assert(addr > anchor && addr < anchor + shard_bytes);
          assert((addr - anchor) % 512 == 0);
          const bool previous = active[(addr - anchor) / 512].exchange(true);
          assert(!previous);
        }
        for (const auto addr : owned) {
          const bool previous = active[(addr - anchor) / 512].exchange(false);
          assert(previous);
          slots.release(addr);
        }
      }
    });
  }
  for (auto &worker : workers) worker.join();
  slots.release(anchor);
  assert(slots.metadata_bytes() == metadata_baseline);
}
