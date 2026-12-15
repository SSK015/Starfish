// Ported from nq-resident-six r2/t8; assertions intentionally retained.
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "async/uthreads.hpp"
#include "mm/allocator/region_based_allocator.hpp"
#include "mm/placement/batched_backup_budget.hpp"
#include "mm/placement/simple_region_heat.hpp"
#include "transport/rdma/config.hpp"
#include "lib/control.hpp"

namespace allocator = starfish::allocator;
namespace heat = starfish::simple_region_heat;

namespace {

constexpr std::size_t kBin = 7;
constexpr std::size_t kRegionCount = 8;

bool supply_band_matches(const allocator::RegionHead *region) {
  const auto placement = region->load_placement();
  const auto klass =
      heat::allocation_class_for(reinterpret_cast<std::uintptr_t>(region));
  if (placement == allocator::RegionPlacement::Resident)
    return klass >= 3 && klass < 6;
  if (placement == allocator::RegionPlacement::Streaming) return klass < 3;
  return false;
}

void retire(allocator::BlockHead *block) {
  block->obj_meta_data.store(starfish::cache::far_obj_t::null(),
                             std::memory_order_release);
  allocator::block_to_region(block)->pending_reclaims.fetch_add(
      1, std::memory_order_relaxed);
}

// One real ThreadHeap, no NIC or cache worker. Control the public-supply
// predicate and the credit handoff rather than depending on wakeup timing.
void test_private_demand_progress() {
  using RP = allocator::RegionPlacement;
  using Policy = starfish::cache::DemandRefetch;
  using Budget = starfish::cache::BatchedBackupBudget;
  auto &heap = allocator::global_heap;
  heap.set_on_memory_low([] {});
  std::vector<allocator::BlockHead *> live;
  obj_id_t id = 0x500;
  auto take = [&](uint32_t bytes, RP placement, bool pin) {
    starfish::cache::far_obj_t obj{.size = bytes, .obj_id = id++};
    return allocator::thread_local_allocate(bytes, obj, nullptr, placement, 0,
                                           placement == RP::Resident ? 3 : 0,
                                           pin);
  };
  auto hold = [&](uint32_t bytes, RP placement) {
    auto *block = take(bytes, placement, false);
    assert(block && allocator::block_to_region(block)->load_placement() == placement);
    live.push_back(block);
  };
  // Eight distinct bins, each with only one block allocated. The first
  // bin has free Resident slots in this owner but no global supply.
  hold(8, RP::Resident);
  hold(24, RP::Resident);
  for (auto n : {40, 56, 72, 88, 104, 136}) hold(n, RP::Streaming);
  assert(heap.get_resident_reserved_regions() == 2);
  assert(heap.get_streaming_reserved_regions() == 6);
  const auto bin = allocator::block_to_region(live[0])->bin;
  assert(!heap.can_allocate_region_now(bin));
  assert(!heap.can_allocate_region_directly_now(bin, RP::Resident));
  assert(!take(8, RP::Streaming, true));
  assert(Policy::wait_for_supply(true, false, true));
  assert(Policy::wait_for_supply(false, false, false));
  assert(!Policy::wait_for_supply(false, false, true));
  assert(!take(8, RP::Streaming, true));  // The public sweep found nothing.

  Budget budget(64, 16);
  Budget::Handle holder, requester;
  assert(budget.acquire(holder, 64));
  unsigned tries = 0, ordinary = 0;
  auto reserve = [&](bool tentative, uint64_t bytes, bool &resident_only) {
    return Policy::reserve_fetch_credit(
        tentative, resident_only,
        [&] { ++tries; return budget.acquire(requester, bytes); },
        [&] { ++ordinary; return budget.acquire(requester, bytes); });
  };
  bool required = false;
  assert(!reserve(true, 8, required) && required && !ordinary);
  auto *resident = take(8, RP::Resident, true);
  assert(resident && allocator::block_to_region(resident) ==
                         allocator::block_to_region(live[0]));
  {
    allocator::PendingLocalAllocation token(resident, true);
    assert(!token.cancel_unless_resident([](void *) { assert(false); }));
    assert(token.get() == resident->get_object_ptr());
    assert(allocator::block_to_region(resident)->pending_allocation_publications == 1);
  }
  assert(allocator::block_to_region(resident)->pending_allocation_publications == 0);
  live.push_back(resident);

  // This Resident request races a full heap and actually consumes a private
  // Streaming slot. The lost preference cannot authorize an unbacked fetch.
  required = false;
  assert(!reserve(true, 40, required) && required && !ordinary);
  auto *fallback = take(40, RP::Resident, true);
  assert(fallback);
  auto *region = allocator::block_to_region(fallback);
  assert(region->load_placement() == RP::Streaming);
  {
    allocator::PendingLocalAllocation token(fallback, true);
    assert(token.cancel_unless_resident([&](void *ptr) {
      assert(ptr == fallback->get_object_ptr());
      assert(region->pending_allocation_publications == 1);
      retire(fallback);
    }));
    assert(fallback->obj_meta_data.load().is_null());
    assert(region->pending_allocation_publications == 0);
  }
  assert(region->pending_allocation_publications == 0);
  assert(tries == 2 && ordinary == 0 && budget.snapshot().actual_bytes == 64);
  allocator::release_current_thread_heap_regions();
  assert(heap.can_allocate_region_directly_now(region->bin, RP::Streaming));
  for (auto *block : live) retire(block);
  heap.reclaim_all_deallocated_regions();
  heap.reclaim_all_deallocated_regions();
  assert(!heap.get_streaming_reserved_regions() && !heap.get_resident_reserved_regions());

  // After credit is released, exactly one funded handoff is possible.
  budget.release(holder, 64);
  required = false;
  assert(reserve(true, 40, required) && !required && tries == 3 && !ordinary);
  assert(budget.snapshot().actual_bytes == 40);
  budget.release(requester, 40);
  assert(reserve(false, 8, required) && tries == 3 && ordinary == 1);
  budget.release(requester, 8);
  assert(budget.snapshot().actual_bytes == 0);
}

}  // namespace

int main() {
  // Keep this executable self-contained when run outside CTest. These are
  // intentionally set before any mode helper is first evaluated.
  setenv("FARLIB_FIBRE_HEAP", "0", 1);
  setenv("FARLIB_SIMPLE_HOTCOLD", "1", 1);
  setenv("FARLIB_SIMPLE_REGION_HEAT", "1", 1);
  setenv("FARLIB_SIMPLE_LOCAL_RESIDENT", "1", 1);
  setenv("FARLIB_SIMPLE_LOCAL_ROUTING", "1", 1);
  setenv("FARLIB_SIMPLE_REMOTE_HOTCOLD", "1", 1);
  setenv("FARLIB_SIMPLE_SIX_GROUPS", "1", 1);
  setenv("FARLIB_SIMPLE_REGION_BUDGET", "fixed", 1);
  setenv("FARLIB_LIST_ONLY_SIX", "1", 1);
  setenv("FARLIB_LIST_ONLY_SIX_GROUPS", "0", 1);
  setenv("FARLIB_FIXED_SIX_GROUPS", "0", 1);
  setenv("FARLIB_FIXED_SIX_POOLS", "0", 1);

  assert(heat::local_resident_enabled());
  const auto streaming_order = heat::local_fallback_order(0);
  const auto resident_order = heat::local_fallback_order(3);
  assert(streaming_order[0] == 0 && streaming_order[1] == 1 &&
         streaming_order[2] == 2);
  assert(resident_order[0] == 3 && resident_order[1] == 4 &&
         resident_order[2] == 5);
  for (std::uint8_t dirty = 0; dirty < 3; ++dirty) {
    assert(heat::class_for_placement(false, dirty) == dirty);
    assert(heat::class_for_placement(true, dirty) == dirty + 3);
  }

  auto &config =
      const_cast<starfish::rdma::Configure &>(starfish::get_config());
  config.enable_region_resident_placement = true;
  config.region_placement_bind_groups = false;
  config.exclusive_cache = true;
  config.enable_selective_backup = false;
  config.local_resident_budget_bytes = 3 * allocator::RegionSize;

  const std::size_t heap_bytes = kRegionCount * allocator::RegionSize;
  void *memory = std::aligned_alloc(allocator::RegionSize, heap_bytes);
  assert(memory != nullptr);
  allocator::global_heap.register_heap(memory, heap_bytes);
  allocator::global_heap.reserve_demand_regions(2);
  heat::classes().configure(reinterpret_cast<std::uintptr_t>(memory),
                            heap_bytes, allocator::RegionSize);

  std::vector<allocator::RegionHead *> regions;
  std::vector<allocator::BlockHead *> blocks;
  regions.reserve(4);
  blocks.reserve(4);
  for (std::uint32_t dirty = 0; dirty < 4; ++dirty) {
    const auto *region = allocator::global_heap.allocate_region(
        kBin, allocator::RegionPlacement::Resident, 0,
        static_cast<std::uint32_t>(3 + (dirty % 3)));
    assert(region != nullptr);
    auto *mutable_region = const_cast<allocator::RegionHead *>(region);
    assert(mutable_region->load_placement() ==
           (dirty < 3 ? allocator::RegionPlacement::Resident
                      : allocator::RegionPlacement::Streaming));
    assert(supply_band_matches(mutable_region));
    auto object = starfish::cache::far_obj_t{
        .size = 8, .obj_id = static_cast<obj_id_t>(0x100 + dirty)};
    auto *block = mutable_region->allocate(object);
    assert(block != nullptr);
    mutable_region->state.store(allocator::IN_USE, std::memory_order_relaxed);
    regions.push_back(mutable_region);
    blocks.push_back(block);
  }
  assert(allocator::global_heap.get_resident_reserved_regions() == 3);

  // Keep partially-used Regions private until all four claims have been
  // made. Otherwise a public Region would correctly satisfy the next
  // same-band request before a new Region is needed.
  for (auto *region : regions) {
    allocator::global_heap.return_back_region(region);
    assert(region->owner_list.load(std::memory_order_acquire) != nullptr);
  }

  // Free one Resident Region to leave budget headroom while retaining two
  // public same-band donors. The next miss must release its tentative
  // reservation when it consumes a donor instead of leaking the count.
  retire(blocks[2]);
  allocator::global_heap.reclaim_all_deallocated_regions();
  assert(allocator::global_heap.get_resident_reserved_regions() == 2);

  // A resident-class miss must consume the public same-band alternative
  // before fresh supply; it must not reserve a third Resident Region.
  auto *fallback = allocator::global_heap.allocate_region(
      kBin, allocator::RegionPlacement::Resident, 0, 5);
  assert(fallback != nullptr);
  assert(fallback->load_placement() == allocator::RegionPlacement::Resident);
  assert(heat::allocation_class_for(
             reinterpret_cast<std::uintptr_t>(fallback)) >= 3);
  assert(allocator::global_heap.get_resident_reserved_regions() == 2);
  fallback->state.store(allocator::IN_USE, std::memory_order_relaxed);
  allocator::global_heap.return_back_region(fallback);

  // Empty/recycled Regions unregister their supply ledger before entering
  // FREE, so a subsequent claim starts with a clean placement band.
  for (std::size_t i = 0; i < blocks.size(); ++i)
    if (i != 2) retire(blocks[i]);
  allocator::global_heap.reclaim_all_deallocated_regions();
  allocator::global_heap.reclaim_all_deallocated_regions();
  auto &heap = allocator::global_heap;
  assert(heap.get_streaming_reserved_regions() == 0);
  assert(heap.get_resident_reserved_regions() == 0);
  // Six covered Streaming Regions, two reserved for observed demand.
  // A third real Resident uses ordinary shared capacity, so a failed
  // bump/free claim must not leak a Streaming credit. Exercise both the
  // original bump and a second round supplied by the public FREE list.
  using RP = allocator::RegionPlacement;
  for (unsigned pass = 0; pass != 2; ++pass) {
    blocks.clear();
    auto take = [&](RP placement) {
      auto *r = heap.allocate_region(kBin, placement, 0,
                                     placement == RP::Resident ? 4 : 1);
      assert(r && r->load_placement() == placement && supply_band_matches(r));
      auto object = starfish::cache::far_obj_t{
          .size = 8, .obj_id = static_cast<obj_id_t>(0x400 + blocks.size())};
      auto *block = r->allocate(object);
      assert(block);
      r->state.store(allocator::IN_USE, std::memory_order_relaxed);
      blocks.push_back(block);
    };
    for (size_t i = 0; i < 6 - pass; ++i) take(RP::Streaming);
    if (!pass) {
      assert(!heap.can_allocate_region_directly_now(kBin, RP::Streaming));
      assert(heap.can_allocate_region_directly_now(kBin, RP::Resident));
      assert(heap.allocate_region(kBin, RP::Streaming, 0, 0) == nullptr);
      assert(heap.get_streaming_reserved_regions() == 6);
    }
    // For a three-region hard cap, leave one cold, one first-demand
    // and one repeat region. Only the first pass has hit the Streaming cap.
    auto prefer = [&](bool work, bool dirty) {
      return starfish::cache::DemandRefetch::prefer_fresh(
          work, dirty, heap.get_resident_reserved_regions(), 2,
          heap.get_resident_region_budget(), 2);
    };
    assert(prefer(false, false) && prefer(true, true));
    take(RP::Resident);
    assert(!prefer(false, true) && !prefer(true, false));
    // The first-demand floor remains reserved even when a Streaming
    // region becomes available again.
    assert(prefer(true, true));
    take(RP::Resident);
    assert(!prefer(true, true));
    if (pass) take(RP::Resident);
    assert(heap.allocate_region(kBin, RP::Streaming, 0, 0) == nullptr);
    assert(heap.get_streaming_reserved_regions() == 6 - pass);
    assert(heap.get_resident_reserved_regions() == 2 + pass);
    for (auto *block : blocks) {
      auto *region = allocator::block_to_region(block);
      heap.return_back_region(region);
      retire(block);
    }
    heap.reclaim_all_deallocated_regions();
    heap.reclaim_all_deallocated_regions();
    assert(heap.get_resident_reserved_regions() == 0);
    assert(heap.get_streaming_reserved_regions() == 0);
    assert(heap.get_free_bytes() == static_cast<int64_t>(heap_bytes));
  }
  starfish::uthread::runtime_init(1);
  test_private_demand_progress();
  allocator::global_heap.verify_no_detached_regions_for_shutdown();
  allocator::global_heap.destroy();
  starfish::uthread::runtime_destroy();
  std::free(memory);
  std::cout << "PASS simple resident allocator placement-band routing\n";
}
