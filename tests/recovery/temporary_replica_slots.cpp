#include <cassert>
#include <cstddef>
#include <cstdint>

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
}
