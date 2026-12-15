// Exercise the exact interleaving at the physical free-list boundary.
// All steps are sequenced so no thread scheduling or RDMA is required.
#include "mm/cache/entry.hpp"
#include "mm/allocator/region_based_allocator.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>

namespace {

using starfish::allocator::BlockHead;
using starfish::allocator::RegionHead;
namespace cache = starfish::cache;

void test_stale_free(bool marked) {
  RegionHead region{};
  BlockHead block{};
  cache::FarObjectEntry before, after;
  constexpr size_t bytes = 4072;
  before.reset<true>(block.get_object_ptr(), 0, bytes, true);
  const auto old_owner = cache::far_obj_t::for_entry(&before, bytes);
  const auto new_owner = cache::far_obj_t::for_entry(&after, bytes);
  block.obj_meta_data.store(old_owner);
  auto &list = marked ? region.marked_list : region.active_list;
  list = &block;
  region.used_count = 1;

  auto sweep = [&](auto fn) {
    if (marked) region.evict(fn);
    else region.mark(fn);
  };
  auto live = [&] {
    assert(region.free_list == nullptr && region.used_count == 1);
    assert(list == &block && block.next == nullptr);
  };

  sweep([&](BlockHead *b) {
    // The sweeper has sampled the old token. A move publishes the new
    // entry on this same block before invalidating the old one.
    auto observed = b->obj_meta_data.load();
    assert(observed == old_owner);
    after.reset<true>(b->get_object_ptr(), 0, bytes, true);
    b->obj_meta_data.store(new_owner, std::memory_order_release);
    before.set_free();
    return observed.get_entry_ptr()->load_state().state;
  });
  live();
  assert(block.obj_meta_data.load() == new_owner);

  // Completion can make the entry remote before clearing the block.
  // A mismatch is insufficient to free it until that final clear.
  auto done = after.load_state();
  done.state = cache::REMOTE;
  after.set_state(done);
  after.set_local_addr(nullptr);
  auto free_result = [](BlockHead *) { return cache::FREE; };
  sweep(free_result);
  live();

  block.pending_rdma_reads.store(1);
  block.obj_meta_data.store(cache::far_obj_t::null(), std::memory_order_release);
  sweep(free_result);
  live();
  block.pending_rdma_reads.store(0);
  assert(starfish::allocator::try_borrow_ec_write_source(&block, true));
  sweep(free_result);
  live();
  starfish::allocator::release_ec_write_source(&block);
  sweep(free_result);
  assert(region.used_count == 0 && list == nullptr && region.free_list == &block);
  sweep(free_result);
  assert(region.used_count == 0 && region.free_list == &block && !block.next);
  after.set_free();
}

void test_sweep_order_and_owner_changes() {
  RegionHead region{};
  constexpr size_t count = 8;
  BlockHead blocks[count]{};
  cache::FarObjectEntry entries[count];
  for (size_t i = 0; i < count; ++i) {
    auto &b = blocks[i];
    b.next = i + 1 < count ? &blocks[i + 1] : nullptr;
    entries[i].reset<true>(b.get_object_ptr(), 0, 512, true);
    b.obj_meta_data.store(cache::far_obj_t::for_entry(&entries[i], 512));
  }
  auto retire = [&](size_t i) {
    blocks[i].obj_meta_data.store(cache::far_obj_t::null());
    entries[i].set_free();
  };
  region.active_list = blocks;
  region.used_count = count;
  retire(7);
  // A completion can clear a token after lookahead but before visiting it.
  size_t visited = 0;
  region.mark([&](BlockHead *b) {
    assert(visited < count && b == &blocks[visited]);
    if (visited == 0) retire(4);
    const bool empty = b->obj_meta_data.load().is_null();
    assert(empty == (visited == 4 || visited == 7));
    ++visited;
    return empty ? cache::FREE : cache::MARKED;
  });
  assert(visited == count && region.used_count == 6 && !region.active_list);
  constexpr size_t order[] = {6, 5, 3, 2, 1, 0};
  visited = 0;
  region.evict([&](BlockHead *b) {
    assert(visited < 6 && b == &blocks[order[visited]]);
    if (visited == 0) retire(3);
    const bool empty = b->obj_meta_data.load().is_null();
    assert(empty == (order[visited] == 3));
    ++visited;
    return empty ? cache::FREE : cache::LOCAL;
  });
  assert(visited == 6 && region.used_count == 5 && !region.marked_list);
  auto *active = region.active_list;
  for (size_t i : {0u, 1u, 2u, 5u, 6u}) {
    assert(active == &blocks[i]);
    active = active->next;
    retire(i);
  }
  assert(!active);
  region.mark([](BlockHead *) { return cache::FREE; });
  assert(!region.active_list && !region.used_count);
}

void test_pinned_retry() {
  RegionHead region{};
  BlockHead block{};
  cache::FarObjectEntry owner;
  owner.reset<true>(block.get_object_ptr(), 0, 4072, true);
  block.obj_meta_data.store(cache::far_obj_t::for_entry(&owner, 4072));
  region.marked_list = &block;
  region.used_count = 1;
  region.evict([](BlockHead *) { return cache::PINNED; });
  assert(region.used_count == 1 && !region.free_list && !region.marked_list);
  assert(region.active_list == &block);
  owner.set_free();
}

}  // namespace

int main() {
  test_stale_free(false);
  test_stale_free(true);
  assert(starfish::allocator::live_owner_reclaim_deferrals.load() == 4);
  test_pinned_retry();
  test_sweep_order_and_owner_changes();
  std::puts("REGION_OWNER_RECLAIM_OK");
}
