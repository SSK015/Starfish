// Ordinary flat regions and EC stripe shards must fit together under range mapping.
#include <array>
#include <cassert>
#include "ft/ec/small_object_stripe.hpp"
#include "transport/rdma/config.hpp"

namespace starfish {
static rdma::Configure config;
const rdma::Configure &get_config() { return config; }
}  // namespace starfish

namespace starfish::allocator::remote {
RemoteGlobalHeap remote_global_heap;
}  // namespace starfish::allocator::remote

int main(int argc, char **) {
  using namespace starfish;
  using Manager = cache::SmallObjectStripeManager;
  auto &heap = allocator::remote::remote_global_heap;
  constexpr size_t region_bytes = allocator::remote::RegionSize;
  config.ft_method = "ec_batch";
  config.ft_method_type = rdma::Configure::FT_EC_BATCH;
  config.mapping_type = rdma::Configure::MAPPING_RANGE;
  config.server_count = 7;
  config.ft_standby_endpoint = 6;
  config.server_buffer_size = 2 * region_bytes;
  config.remote_total = config.server_count * config.server_buffer_size;
  // Match runtime_init ordering. In the behavior run the global heap already
  // exists when routing turns on. Recipes allocate from the flat lists even
  // while ordinary objects compete for whole EC regions on the same hosts.
  if (argc > 1) {
    config.behavior_group = true;
    config.enable_region_resident_placement = true;
    behavior_group_runtime::configure(true);
    assert(simple_region_heat::remote_grouping_enabled());
  }
  heap.register_remote(config.remote_total);
  Manager manager;
  manager.init(config.remote_total, rdma::Configure::ft_ec_shard_size_bytes);

  // Two flat regions used to consume endpoint 0's entire range. A fresh
  // six-way stripe would then fail despite ten free regions on peers 1..5.
  std::array<uint64_t, 2> flat_regions{};
  for (auto &index : flat_regions) {
    auto *region = heap.allocate_region(allocator::RegionBinCount - 1);
    assert(region);
    index = region->allocate() / region_bytes;
  }
  assert(flat_regions[0] != flat_regions[1]);
  assert(heap.get_committed_bytes() == 2 * region_bytes);

  auto check_group = [&](size_t excluded_endpoint) {
    Manager::SlotGroupHandle group;
    assert(manager.allocate_slot_group(528, &group));
    std::array<bool, 7> seen{};
    for (const auto &segment : group.segments) {
      const size_t ep = config.map_remote_addr(segment.addr).first;
      assert(ep == segment.endpoint_idx && ep < seen.size());
      assert(ep != excluded_endpoint && !seen[ep]);
      seen[ep] = true;
      for (auto flat : flat_regions) assert(segment.addr / region_bytes != flat);
    }
  };
  check_group(6);  // Cold standby.
  assert(heap.get_committed_bytes() == 8 * region_bytes);
  assert(manager.mark_endpoint_dead(0));
  check_group(0);  // The replacement stripe includes the activated standby.
  assert(heap.get_committed_bytes() == 9 * region_bytes);
}
