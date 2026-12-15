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
