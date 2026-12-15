// Exercise the exact state transitions used by try_evict, the two moves
// and CQ completion. No hardware, mocked completions or timing assumptions.
#include "mm/cache/entry.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <thread>

using namespace starfish::cache;

namespace {
void test_fast_demand_hit() {
  FarObjectEntry entry;
  constexpr uint64_t remote = 0x123400002000ULL;
  entry.reset<true>(reinterpret_cast<void *>(0x8000), remote, 512);
  entry.set_remote_backup_reservation(true);
  auto clean = entry.load_state();
  assert(clean.hotness == EntryStateBits::INITIAL_HOTNESS);
  assert(clean.is_deref_fast_path<false>() && !clean.is_deref_fast_path<true>());
  entry.refresh_demand_hotness(clean);
  clean = entry.load_state();
  assert(clean.hotness == EntryStateBits::HOTNESS_MAX && !clean.dirty);
  assert(entry.remote_addr() == remote && entry.has_remote_backup_reservation());
  entry.set_remote_backup_reservation(false);

  EntryStateBits local{};
  local.state = LOCAL;
  local.dirty = 1;
  local.hotness = EntryStateBits::INITIAL_HOTNESS;
  local.size_low = 512;
  auto cold = local;
  cold.dec_hotness();
  assert(cold.can_evict() && cold.dirty);
  entry.set_state(local);
  const auto &view = entry;
  view.refresh_demand_hotness(local);
  auto refreshed = entry.load_state();
  assert(refreshed.hotness == EntryStateBits::HOTNESS_MAX);
  assert(refreshed.state == LOCAL && refreshed.dirty && refreshed.size_low == 512);
  auto untouched = [&](EntryStateBits current) {
    entry.set_state(current);
    view.refresh_demand_hotness(local);  // losing a race cannot resurrect it
    view.refresh_demand_hotness(current);
    const auto after = entry.load_state();
    assert(after.state == current.state && after.hotness == current.hotness);
    assert(after.invalid == current.invalid && after.dirty == current.dirty);
    assert(after.ec_write_pending == current.ec_write_pending &&
           after.ref_cnt == current.ref_cnt);
  };
  for (const auto kind : {MARKED, EVICTING, FETCHING, PINNED, REMOTE, FREE, BUSY}) {
    auto other = local;
    other.state = kind;
    untouched(other);
  }
  auto before = local;
  before.invalid = true;
  untouched(before);
  before = local;
  before.ec_write_pending = true;
  untouched(before);
  before = local;
  before.ref_cnt = 1;
  untouched(before);
  before = local;
  before.hotness = 2;
  untouched(before);
  before.hotness = 0;
  untouched(before);
  entry.set_resident_local(true);
  untouched(local);
  entry.set_resident_local(false);
  entry.set_free();
}

void test_demand_refetch_headroom() {
  constexpr size_t region = 256 * 1024;
  constexpr size_t heap = 16383 * region;
  constexpr size_t resident = 3435973837ULL;
  constexpr uint64_t budget = 1717986918ULL;
  constexpr size_t hard = resident / region;
  constexpr size_t streaming = heap - hard * region;
  constexpr size_t spare =
      DemandRefetch::headroom(heap, resident, budget, region);
  static_assert(hard == 13107 && spare == 2621 && spare == hard / 5);
  using Hint = DemandRefetch::Hint;
  constexpr size_t floor = hard - spare;
  constexpr size_t late = DemandRefetch::deferred_first(hard, spare, budget, region);
  static_assert(late > 0 && late < floor);
  static_assert(late + spare == budget / region);
  static_assert(hard - spare - late == 6554);
  // With no preloaded allocations, a protected floor used to strand its
  // cold share until enough remote reads happened to populate it.
  static_assert(DemandRefetch::fresh_limit(true, floor, hard, spare + late) ==
                hard - spare - late);
  static_assert(DemandRefetch::fresh_limit(false, floor, hard, spare + late) ==
                hard - spare - late);
  static_assert(!DemandRefetch::prefer_fresh(true, true, 0, 0, hard, spare));
  static_assert(!DemandRefetch::prefer_fresh(true, true, hard, hard, hard, 0));
  static_assert(DemandRefetch::fresh_limit(true, 0, hard, spare) == 0);
  static_assert(DemandRefetch::fresh_limit(false, 0, hard, spare) == floor);
  static_assert(DemandRefetch::fresh_limit(true, 1, 2, 3) == 0);
  static_assert(DemandRefetch::fresh_limit(true, 1, 2, 2) == 0);
  // Late refetch shrinks Streaming. Return part of the transient capacity
  // to cold Resident without changing first-demand space or the hard cap.
  constexpr size_t repeat =
      DemandRefetch::repeat_reserve(spare, streaming, heap / 10, region);
  static_assert(repeat == 1638 && hard - repeat - late == 7537);
  static_assert(hard - repeat == 11469 && streaming + repeat * region <= budget);
  static_assert(DemandRefetch::admit(Hint::First, hard - repeat - 1,
                                     hard, hard - repeat));
  static_assert(!DemandRefetch::admit(Hint::First, hard - repeat,
                                      hard, hard - repeat));
  static_assert(DemandRefetch::admit(Hint::Repeat, hard - repeat,
                                     hard, hard - repeat));
  static_assert(DemandRefetch::repeat_reserve(1, 0, 0, region) == 1);
  static_assert(DemandRefetch::repeat_reserve(1, region, 0, region) == 1);
  static_assert(DemandRefetch::repeat_reserve(1, region, 0, 0) == 1);
  static_assert(DemandRefetch::repeat_reserve(0, 12, 2, 1) == 0);
  static_assert(DemandRefetch::repeat_reserve(2, 12, 2, 1) == 2);
  static_assert(DemandRefetch::repeat_reserve(6, 5, 7, 1) == 6);
  static_assert(DemandRefetch::repeat_reserve(6, 5, 6, 1) == 2);
  static_assert(DemandRefetch::repeat_reserve(6, 5, 0, 1) == 2);
  static_assert(DemandRefetch::deferred_first(7, 3, 4 * region - 1, region) == 0);
  static_assert(DemandRefetch::deferred_first(7, 3, 4 * region, region) == 1);
  static_assert(DemandRefetch::deferred_first(7, 3, UINT64_MAX, region) == 4);
  static_assert(DemandRefetch::deferred_first(2, 3, UINT64_MAX, region) == 0);
  static_assert(DemandRefetch::deferred_first(7, 3, UINT64_MAX, 0) == 0);
  static_assert(DemandRefetch::admit(Hint::First, floor - 1, hard, floor));
  static_assert(!DemandRefetch::admit(Hint::First, floor, hard, floor));
  static_assert(DemandRefetch::admit(Hint::Repeat, floor, hard, floor));
  static_assert(!DemandRefetch::admit(Hint::Ignore, 0, hard, floor));
  static_assert(!DemandRefetch::admit(Hint::Repeat, hard, hard, floor));
  static_assert(heap - (hard - spare) * region <= budget);
  // Fractional Resident bytes and fractional backup slack cannot fund
  // another physical region, even at the exact coverage boundary.
  static_assert(DemandRefetch::headroom(heap, resident, streaming - 1,
                                        region) == 0);
  static_assert(DemandRefetch::headroom(heap, resident, streaming,
                                        region) == 0);
  static_assert(DemandRefetch::headroom(heap, resident, streaming + region - 1,
                                        region) == 0);
  static_assert(DemandRefetch::headroom(heap, resident, streaming + region,
                                        region) == 1);
  static_assert(DemandRefetch::headroom(heap, 4 * region, heap, region) == 0);
  static_assert(DemandRefetch::headroom(heap, 0, heap, region) == 0);
  static_assert(DemandRefetch::headroom(heap, resident, UINT64_MAX,
                                        region) == spare);

  // Sweep small heaps independently of the workload and include a partial
  // region in each credit window. The new reserve must never expand either
  // budget or reduce the original first-demand allowance.
  for (size_t cap = 5; cap <= 44; ++cap) {
    for (size_t s = 1; s <= 31; ++s) {
      for (size_t credits = s + 1; credits <= s + cap; ++credits) {
        const size_t bytes = (s + cap) * region;
        const size_t credit = credits * region + region - 1;
        const auto covered = DemandRefetch::headroom(
            bytes, cap * region + region / 2, credit, region);
        const auto first =
            DemandRefetch::deferred_first(cap, covered, credit, region);
        const size_t old_window = (s + covered) * region;
        for (size_t release : {size_t{0}, old_window / 2, old_window - 1}) {
          const auto room = DemandRefetch::repeat_reserve(
              covered, s * region, release, region);
          const size_t new_window = (s + room) * region;
          assert(room && room <= covered && room + first <= cap);
          for (bool work : {false, true}) {
            const auto cold = DemandRefetch::fresh_limit(
                work, cap - room, cap, room + first);
            assert(cold + first + room == cap);
            for (bool dirty : {false, true}) {
              const auto limit = work && dirty ? cap - room : cold;
              auto prefer = [&](size_t n) {
                return DemandRefetch::prefer_fresh(
                    work, dirty, n, cap - room, cap, room + first);
              };
              assert(!prefer(limit) && !prefer(cap));
              if (limit) assert(prefer(limit - 1));
            }
            assert((cold + first) * region + new_window == bytes);
          }
          assert((room + first) * region <= credit);
          assert(new_window > release && new_window <= old_window &&
                 old_window <= credit);
          assert((cap - room - first) * region + first * region +
                     new_window == bytes);
          if (room < covered) assert(3 * room * region <= new_window);
        }
      }
    }
  }
}

void test_demand_refetch_history() {
  using Hint = DemandRefetch::Hint;
  FarObjectEntry entry;
  constexpr uint64_t addr = 0x123400002000ULL;
  entry.reset<true>(reinterpret_cast<void *>(0x8000), addr, 65537);
  entry.set_simple_heat_hot(true);
  entry.set_remote_backup_reservation(true);
  auto remote = entry.load_state();
  remote.state = REMOTE;
  remote.hotness = 0;
  entry.set_state(remote);
  // Choosing a placement is read-only. Lost CASes do not advance history.
  auto claim = remote;
  claim.state = FETCHING;
  claim.invalid = true;
  for (unsigned retry = 0; retry < 3; ++retry) {
    auto stale = remote;
    stale.hotness = 1;
    assert(entry.remote_demand_hint(true) == Hint::First);
    assert(!entry.cas_state_strong(stale, claim));
  }
  // A speculative claim can win and complete without becoming demand.
  auto publish = [&](bool demand, bool write) {
    const auto hint = entry.remote_demand_hint(demand);
    auto before = remote;
    auto locked = claim;
    locked.dirty = write;
    assert(entry.cas_state_strong(before, locked));
    auto published = locked;
    published.invalid = false;
    assert(entry.cas_state_strong(locked, published));
    entry.record_remote_demand(hint);
    assert(entry.load_state().state == FETCHING);
    assert(entry.load_state().dirty == write);
    entry.set_state(remote);  // next eviction, same logical object
    return hint;
  };
  assert(publish(false, false) == Hint::Ignore);
  assert(!DemandRefetch::admit(Hint::Ignore, 4, 5));
  assert(publish(true, true) == Hint::First);
  assert(!DemandRefetch::admit(Hint::First, 4, 5));
  assert(publish(false, false) == Hint::Ignore);
  assert(publish(true, false) == Hint::Repeat);
  assert(!DemandRefetch::admit(Hint::Repeat, 5, 5));
  assert(DemandRefetch::admit(publish(true, true), 4, 5));
  assert(entry.simple_heat_hot() && entry.has_remote_backup_reservation());
  assert(entry.size_bytes() == 65537 && entry.remote_addr() == addr);
  assert(!entry.has_recompute_recipe());
  entry.set_simple_heat_hot(false);
  assert(entry.remote_demand_hint(true) == Hint::Repeat);
  entry.set_remote_backup_reservation(false);
  FarObjectEntry moved;
  moved.take_six_metadata_from(entry);
  assert(moved.remote_demand_hint(true) == Hint::Repeat);
  assert(entry.remote_demand_hint(true) == Hint::First);
  moved.set_free();
  assert(moved.remote_demand_hint(true) == Hint::First);
  entry.record_remote_demand(Hint::First);
  entry.reset<true>(reinterpret_cast<void *>(0x9000), addr, 512);
  assert(entry.remote_demand_hint(true) == Hint::First);
  entry.set_free();
}

void test_prefetch_demand_accounting() {
  for (const auto kind : {LOCAL, PINNED, FETCHING, REMOTE, MARKED, EVICTING}) {
    EntryStateBits state{};
    state.state = kind;
    state.hotness = 1;
    state.ref_cnt = 2;
    state.ec_write_pending = kind == EVICTING;
    unsigned requests = 0;
    auto note = [&] { ++requests; };
    // The CAS may retry before the winning transition is published.
    for (int retry = 0; retry < 3; ++retry)
      (void)PostedRead<true>::prepare(state);
    auto hint = PostedRead<false>::prepare(state);
    PostedRead<false>::accepted(note);
    assert(requests == 0 && hint.state == kind);
    assert(hint.hotness == 1 && hint.ref_cnt == 2);
    assert(hint.ec_write_pending == state.ec_write_pending);
    auto demand = PostedRead<true>::prepare(hint);
    PostedRead<true>::accepted(note);
    assert(requests == 1 && demand.hotness == EntryStateBits::HOTNESS_MAX);
    assert(demand.ref_cnt == 3 && demand.ec_write_pending == state.ec_write_pending);
    // A second speculative callback cannot suppress another fibre's demand.
    PostedRead<false>::accepted(note);
    PostedRead<true>::accepted(note);
    assert(requests == 2);
  }
}

// Reproduce a destructor losing its first CAS to a clean eviction or
// a move. The owner must still be able to publish, including when the
// destructor has already retried with the locked snapshot.
void test_free_during_publication(EntryState initial) {
  FarObjectEntry entry;
  constexpr uint64_t address = 0x123400002000ULL;
  entry.reset<true>(reinterpret_cast<void *>(0x8000), address, 65537);
  auto stale = entry.load_state();
  stale.state = initial;
  stale.hotness = 0;
  entry.set_state(stale);
  std::atomic<bool> claimed{}, retried{};
  std::thread owner([&] {
    auto before = stale;
    auto locked = before;
    locked.invalid = 1;
    assert(entry.cas_state_strong(before, locked));
    claimed.store(true, std::memory_order_release);
    while (!retried.load(std::memory_order_acquire)) std::this_thread::yield();
    auto published = locked;
    published.invalid = 0;
    published.state = REMOTE;
    assert(entry.cas_state_strong(locked, published));
  });
  while (!claimed.load(std::memory_order_acquire)) std::this_thread::yield();
  assert(!entry.try_publish_free(stale));
  const auto held = entry.load_state();
  assert(held.invalid && held.state == initial);
  assert(!entry.try_publish_free(held));
  retried.store(true, std::memory_order_release);
  owner.join();
  const auto published = entry.load_state();
  assert(published.state == REMOTE && !published.invalid);
  assert(entry.remote_addr() == address && entry.size_bytes() == 65537);
  assert(entry.try_publish_free(published));
  assert(!entry.try_publish_free(published));
  assert(!entry.try_publish_free(entry.load_state()));
}

void test_retired_ec_hint() {
  constexpr uint64_t none = FarObjectEntry::RemoteAddrInvalid48;
  constexpr uint64_t address = 0x123400002000ULL;
  auto *local = reinterpret_cast<void *>(0x8000);
  auto lock_as = [](FarObjectEntry &entry, EntryState state) {
    auto old = entry.load_state();
    assert(!old.invalid);
    old.state = state;
    entry.set_state(old);
    auto held = old;
    held.invalid = true;
    assert(entry.cas_state_strong(old, held));
    return held;
  };
  auto unlock = [](FarObjectEntry &entry, EntryStateBits held) {
    auto next = held;
    next.invalid = false;
    next.state = LOCAL;
    assert(entry.cas_state_strong(held, next));
  };
  auto take = [&](FarObjectEntry &entry) {
    auto held = lock_as(entry, MARKED);
    const auto result = entry.take_retired_ec_hint_locked(held);
    assert(entry.remote_invalid() && !entry.has_remote());
    assert(!entry.has_remote_backup_reservation());
    unlock(entry, held);
    return result;
  };

  FarObjectEntry source, moved;
  source.reset<true>(local, address, 512);
  source.set_simple_heat_hot(true);
  auto held = lock_as(source, FETCHING);
  // The old allocation remains owned by the original release path.
  const auto old = source.remote_addr();
  source.set_remote_invalid();
  source.remember_retired_ec_hint_locked(held, old);
  assert(source.remote_addr() == none && source.simple_heat_hot());
  assert(!source.has_recompute_recipe() && !source.is_recomputable());
  assert(!source.recompute_binding().inputs && !source.recompute_binding().arg);
  unlock(source, held);
  moved.reset<true>(local, source.remote_addr(), 512);
  moved.take_six_metadata_from(source);
  moved.take_recompute_recipe_from(source);
  assert(take(source) == none && take(moved) == address);
  assert(take(moved) == none && moved.simple_heat_hot());

  // Backup invalidation must retire the actual address and release its
  // reservation independently. Offset zero is a valid non-owning hint.
  moved.set_remote_addr(0);
  moved.set_remote_backup_reservation(true);
  held = lock_as(moved, LOCAL);
  moved.remember_retired_ec_hint_locked(held, address);
  assert(moved.remote_addr() == 0 && moved.has_remote_backup_reservation());
  moved.set_remote_invalid();
  moved.set_remote_backup_reservation(false);
  unlock(moved, held);
  assert(take(moved) == none);
  held = lock_as(moved, LOCAL);
  moved.remember_retired_ec_hint_locked(held, 0);
  unlock(moved, held);
  assert(take(moved) == 0 && take(moved) == none);

  // A Resident fetch retires the remote state without withholding a
  // vacancy. A later demotion cannot recover a stale address from it.
  moved.set_resident_local(true);
  held = lock_as(moved, FETCHING);
  assert(!moved.remember_retired_ec_hint_locked(held, address));
  assert(moved.remote_invalid() && moved.is_resident_local());
  unlock(moved, held);
  moved.set_resident_local(false);
  assert(take(moved) == none);
  held = lock_as(moved, FETCHING);
  assert(moved.remember_retired_ec_hint_locked(held, address));
  unlock(moved, held);
  assert(take(moved) == address);

  // A move pin excludes the ordinary binding storage even under invalid.
  moved.pin();
  held = lock_as(moved, LOCAL);
  moved.remember_retired_ec_hint_locked(held, address);
  unlock(moved, held);
  moved.unpin();
  assert(take(moved) == none);
  held = lock_as(moved, LOCAL);
  moved.remember_retired_ec_hint_locked(held, address);
  unlock(moved, held);
  moved.reset<true>(local, none, 512);
  assert(take(moved) == none);

  held = lock_as(moved, LOCAL);
  moved.remember_retired_ec_hint_locked(held, address);
  unlock(moved, held);
  const auto inputs = starfish::recompute::Inputs::immutable_compute_owned(
      std::make_shared<int>(7));
  const auto replay = +[](void *, size_t, const void *, uint64_t) {
    return true;
  };
  assert(moved.try_bind_recompute_recipe(inputs, replay, UINT64_MAX));
  held = lock_as(moved, MARKED);
  // Input mutation clears Recomputable before the recipe itself detaches.
  moved.mark_recompute_recipe_protection_locked();
  moved.remember_retired_ec_hint_locked(held, address);
  assert(moved.take_retired_ec_hint_locked(held) == none);
  assert(moved.recompute_binding().inputs != nullptr);
  assert(moved.recompute_binding().arg == UINT64_MAX);
  auto *detached = moved.detach_recompute_recipe_locked();
  assert(detached != nullptr);
  unlock(moved, held);
  detached->release();
  assert(take(moved) == none);
  source.set_free();
  moved.set_free();
}

void test_free_during_writeback() {
  FarObjectEntry entry;
  EntryStateBits state{};
  for (const auto kind : {BUSY, FETCHING, EVICTING, FREE}) {
    state.state = kind;
    entry.set_state(state);
    assert(!entry.try_publish_free(state));
  }
  state.state = MARKED;
  entry.set_state(state);
  auto writer = state;
  writer.begin_writeback(true);
  writer.state = LOCAL;  // rescued, but the last CQE has not arrived
  assert(entry.cas_state_strong(state, writer));
  assert(!entry.try_publish_free(state));
  assert(!entry.try_publish_free(writer));
  auto ready = writer;
  ready.finish_writeback();
  assert(entry.cas_state_strong(writer, ready));
  assert(entry.try_publish_free(ready));
  for (const auto kind : {LOCAL, PINNED, MARKED}) {
    ready.state = kind;
    ready.ref_cnt = 1;
    entry.set_state(ready);
    assert(!entry.try_publish_free(ready));
    ready.ref_cnt = 0;
    entry.set_state(ready);
    assert(entry.try_publish_free(ready));
  }
}

void test_publication(bool rescue) {
  FarObjectEntry source, destination;
  constexpr uint64_t old_addr = 0x123400002000ULL;
  constexpr uint64_t new_addr = 0x23456789abcdULL;
  source.reset<true>(reinterpret_cast<void *>(0x8000), old_addr, 65537, true);
  auto old = source.load_state();
  old.state = MARKED;
  source.set_state(old);
  auto posting = old;
  posting.begin_writeback(true);
  assert(posting.ec_write_pending && posting.ref_cnt == 1);
  assert(source.cas_state_strong(old, posting));

  // A move that started before publication owns no write reference.
  auto move = old;
  move.state = BUSY;
  assert(!source.cas_state_strong(old, move));
  assert(old.ec_write_pending);
  if (rescue) {
    auto local = posting;
    local.state = LOCAL;
    local.inc_hotness();
    assert(source.cas_state_strong(posting, local));
    assert(source.load_state().ec_write_pending);
  }

  std::atomic<bool> waiting{}, moved{};
  std::thread mover([&] {
    const auto state = source.wait_for_ec_publication([&] {
      waiting.store(true, std::memory_order_release);
      std::this_thread::yield();
    });
    assert(!state.ec_write_pending && state.ref_cnt == 0);
    assert(state.state == (rescue ? LOCAL : REMOTE));
    destination.set_remote_addr(source.remote_addr());
    destination.set_moved_state(state, source);
    moved.store(true, std::memory_order_release);
  });
  while (!waiting.load(std::memory_order_acquire)) std::this_thread::yield();
  assert(!moved.load());
  // A producer that yielded before setting the address still owns source.
  source.set_remote_addr(new_addr);
  auto before = source.load_state();
  auto done = before;
  done.finish_writeback();
  if (!rescue) done.state = REMOTE;
  assert(source.cas_state_strong(before, done));
  mover.join();
  assert(moved && destination.remote_addr() == new_addr);
  assert(destination.size_bytes() == 65537);
  source.set_free();
  destination.set_free();
}
}  // namespace

int main() {
  static_assert(sizeof(EntryStateBits) == 4);
  static_assert(sizeof(FarObjectEntry) == 48);
  test_fast_demand_hit();
  test_prefetch_demand_accounting();
  test_demand_refetch_headroom();
  test_demand_refetch_history();
  test_free_during_publication(MARKED);
  test_free_during_publication(REMOTE);
  test_free_during_writeback();
  test_retired_ec_hint();
  test_publication(false);
  test_publication(true);
  EntryStateBits state{};
  state.inc_hotness();
  assert(state.hotness == 3 && !state.ec_write_pending);
  state.begin_writeback(false);
  assert(!state.ec_write_pending && state.ref_cnt == 1);
  state.finish_writeback();
  assert(!state.ec_write_pending && state.ref_cnt == 0);
}
