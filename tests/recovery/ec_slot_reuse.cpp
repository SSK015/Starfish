// CPU-only lifecycle checks for one-slot EC reuse.  No RDMA requests are
// posted: the test exercises the allocator's reservation, publication, ABA,
// and accounting gates that surround the three-part update protocol.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#if __has_include(<infiniband/verbs.h>)

#include "ft/ec/small_object_stripe.hpp"
#include "transport/rdma/config.hpp"

namespace starfish {
static rdma::Configure g_ec_slot_reuse_config;
const rdma::Configure &get_config() { return g_ec_slot_reuse_config; }
}  // namespace starfish

namespace starfish::allocator::remote {
RemoteGlobalHeap remote_global_heap;
}  // namespace starfish::allocator::remote

namespace {

using Manager = starfish::cache::SmallObjectStripeManager;
using GroupState = Manager::SlotGroupState;
using Release = Manager::GroupReleaseResult;

struct Checks {
  int count = 0;
  int failures = 0;

  void check(bool value, const char *what) {
    ++count;
    if (value) {
      std::printf("  ok   %s\n", what);
    } else {
      ++failures;
      std::printf("  FAIL %s\n", what);
    }
  }

  template <typename T, typename U>
  void equal(T got, U want, const char *what) {
    ++count;
    if (got == want) {
      std::printf("  ok   %s\n", what);
      return;
    }
    ++failures;
    std::printf("  FAIL %s (got=%llu want=%llu)\n", what,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(want));
  }
};

bool configure_fixture() {
  auto &config = starfish::g_ec_slot_reuse_config;
  const size_t shard_size = starfish::rdma::Configure::ft_ec_shard_size_bytes;
  config.server_count =
      static_cast<int>(starfish::rdma::Configure::ft_ec_batch_endpoint_count);
  // The sparse-index test needs more than 64 stripes per endpoint. This
  // CPU fixture only registers allocator geometry, not RDMA buffers.
  config.server_buffer_size = 24ull * 1024 * 1024;
  config.ft_incremental_update = true;
  config.ft_reclaim_dead_ratio_bp = 2500;
  config.ft_incremental_one_sided = false;
  config.client_buffer_size = 4ull * 1024 * 1024;
  config.remote_total =
      config.server_buffer_size * static_cast<size_t>(config.server_count);
  config.mapping_type = starfish::rdma::Configure::MAPPING_RANGE;
  config.ft_method_type = starfish::rdma::Configure::FT_EC_BATCH;
  config.ft_method = "ec_batch";
  config.exclusive_cache = true;
  config.ft_ec_data_shards = 4;
  config.ft_ec_parity_shards = 2;
  config.ft_small_object_cutoff = 4096;
  config.ft_small_stripe_shard_size_bytes = shard_size;
  ::starfish::allocator::remote::remote_global_heap.register_remote(
      config.remote_total);
  return config.is_ec_batch_mode();
}

bool seal_partial(Manager &manager, size_t size, uint32_t behavior,
                  uint8_t live_mask, Manager::SlotGroupHandle *group,
                  bool durable) {
  if (group == nullptr || !manager.allocate_slot_group(size, group)) {
    return false;
  }
  std::array<uint32_t, 4> payloads{};
  for (size_t shard = 0; shard < 4; ++shard) {
    if ((live_mask & static_cast<uint8_t>(1u << shard)) != 0) {
      payloads[shard] = group->slot_size;
    }
  }
  if (!manager.seal_slot_group(group->id, live_mask, payloads.data(),
                               behavior)) {
    return false;
  }
  if (durable) manager.mark_slot_group_durable(group->id);
  return true;
}

template <uint32_t width>
void test_update_scan(Manager &manager, Checks &checks) {
  constexpr uint32_t count = starfish::cache::SmallObjectStripeShardSize / width;
  static_assert(count >= 5 && count <= 128);
  constexpr uint32_t last = count - 1;
  std::array<Manager::SlotGroupHandle, count> groups;
  // Only slots 0, last-1 and last have key 5. Initially hide slot 0.
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t key = i == 0 || i >= last - 1 ? 5 : i == 1 ? 17 : 1;
    if (!seal_partial(manager, width, key, i == 1 ? 0x0f : 0x0e,
                      &groups[i], i != 0) ||
        groups[i].id.slot_id != i ||
        groups[i].id.stripe_id != groups[0].id.stripe_id) {
      checks.check(false, "populate one stripe in slot order");
      return;
    }
  }
  Manager::EcUpdateReservation high, tail, low, retry, other;
  bool busy = false;
  checks.check(manager.begin_ec_update_reuse(width, 5, &high) &&
                   high.group.id.slot_id == last - 1,
               "skip non-durable first slot");
  manager.mark_slot_group_durable(groups[0].id);
  checks.check(manager.begin_ec_update_reuse(width, 5, &tail) &&
                   tail.group.id.slot_id == last &&
                   manager.begin_ec_update_reuse(width, 5, &low) &&
                   low.group.id.slot_id == 0,
               "visit last slot before wrapping to the newly durable slot");
  checks.check(!manager.begin_ec_update_reuse(width, 5, &other, &busy) && busy &&
                   !manager.begin_ec_update_reuse(width, 4, &other, &busy) && !busy,
               "only pending slots of the requested key report busy");
  checks.check(manager.abort_ec_update_reuse(tail) &&
                   manager.begin_ec_update_reuse(width, 5, &retry, &busy) &&
                   busy && retry.group.id.slot_id == last &&
                   manager.commit_ec_update_reuse(retry) &&
                   manager.commit_ec_update_reuse(high) &&
                   manager.commit_ec_update_reuse(low),
               "miss keeps cursor, pending predecessor precedes aborted hole");
  checks.check(manager.release_group_object(groups[1].segments[0].addr) ==
                   Release::kGroupReleaseObjectReleased &&
                   manager.begin_ec_update_reuse(width, 17, &other) &&
                   other.group.id.slot_id == 1 &&
                   manager.abort_ec_update_reuse(other),
               "non-indexed keys keep the ordinary scan");

  // Reassign the sole available slot to packed key 2 and then back to key 5.
  auto &g = groups[last];
  uint64_t addr = 0;
  if (!manager.mark_dead_group(g.id) ||
      !manager.allocate_packed_group(width, width / 2, 2, &g, 2) ||
      g.id.slot_id != last || g.id.stripe_id != groups[0].id.stripe_id ||
      !manager.reserve_packed_slot(g.id, 0, width / 2, &addr) ||
      !manager.seal_packed_group(g.id)) {
    checks.check(false, "recycle last slot for packed members");
    return;
  }
  manager.mark_slot_group_durable(g.id);
  checks.check(manager.begin_ec_update_reuse(width / 2, 2, &other) &&
                   other.packed_member() && other.member_ordinal == 1 &&
                   !manager.begin_ec_update_reuse(width, 2, &low, &busy) && busy &&
                   manager.abort_ec_update_reuse(other),
               "packed update preserves pending check before stride check");
  checks.check(manager.mark_dead_group(g.id) &&
                   seal_partial(manager, width, 5, 0x0e, &g, true) &&
                   manager.begin_ec_update_reuse(width, 5, &low) &&
                   low.group.id.slot_id == last &&
                   !manager.commit_ec_update_reuse(tail) &&
                   !manager.abort_ec_update_reuse(retry) &&
                   manager.abort_ec_update_reuse(low),
               "stale callbacks cannot touch a reassigned same-key slot");
  for (uint32_t i = 0; i < count; ++i)
    if (!manager.mark_dead_group(groups[i].id))
      checks.check(false, "retire scan test groups");
}

void test_wide_update_scan(Manager &manager, Checks &checks) {
  // 512 B -> 512 slots in one stripe. Exercise both word boundaries
  // and the cyclic 128-slot range following the final physical word.
  constexpr uint32_t width = 512;
  constexpr uint32_t count =
      starfish::cache::SmallObjectStripeShardSize / width;
  static_assert(count == 512);
  std::array<Manager::SlotGroupHandle, count> groups;
  for (uint32_t i = 0; i < count; ++i) {
    const bool selected = i == 63 || i == 64 || i == 191 || i == 320 ||
                          i == 447 || i == 511 || i == 0;
    const uint32_t behavior = selected ? 4 : 1;
    if (!seal_partial(manager, width, behavior, 0x0e, &groups[i], i != 0 && i != 511) ||
        groups[i].id.slot_id != i ||
        groups[i].id.stripe_id != groups.front().id.stripe_id) {
      checks.check(false, "populate one 512-slot stripe");
      return;
    }
  }
  Manager::EcUpdateReservation at63{}, at64{}, end{}, tail{}, wrapped{};
  bool busy = false;
  auto reserve = [&](uint32_t slot, auto &update) {
    return manager.begin_ec_update_reuse(width, 4, &update, &busy) &&
           update.group.id.slot_id == slot;
  };
  checks.check(reserve(63, at63) && reserve(64, at64) && reserve(191, end),
               "wide scan selects slots across 63/64 and partial words");
  manager.mark_slot_group_durable(groups[0].id);
  // Starting at 192, [192,320) must exclude 320. The next call
  // starts at 320 and picks it up before the key in slot 447.
  Manager::EcUpdateReservation at320{}, at447{}, probe{};
  checks.check(!manager.begin_ec_update_reuse(width, 4, &at320, &busy) &&
                   !busy && reserve(320, at320) && reserve(447, at447),
               "wide scan bounds and advances by physical slots");
  // From 448 the same scan must wrap over the non-durable tail to 0.
  checks.check(reserve(0, wrapped), "single scan wraps across the last word");
  manager.mark_slot_group_durable(groups[511].id);
  for (int i = 0; i < 3; ++i)
    checks.check(!manager.begin_ec_update_reuse(width, 4, &probe, &busy) && busy,
                 "busy-only window advances without consuming a slot");
  checks.check(reserve(511, tail) &&
                   !manager.begin_ec_update_reuse(width, 4, &probe, &busy) && busy,
               "late durability and pending groups remain visible");
  for (const auto *reservation : {&at63, &at64, &end, &at320, &at447, &tail, &wrapped})
    checks.check(manager.abort_ec_update_reuse(*reservation),
                 "abort long-stripe update");
  for (auto &g : groups)
    if (!manager.mark_dead_group(g.id))
      checks.check(false, "retire 512-slot scan groups");
}

void test_long_update_scan(Manager &manager, Checks &checks) {
  std::array<Manager::SlotGroupHandle, 129> groups;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!seal_partial(manager, 1024, i == 128 ? 3 : 1, 0x0e, &groups[i], true)) {
      checks.check(false, "populate stripe exceeding the scan budget");
      return;
    }
  }
  Manager::EcUpdateReservation update;
  checks.check(!manager.begin_ec_update_reuse(1024, 3, &update) &&
                   manager.begin_ec_update_reuse(1024, 3, &update) &&
                   update.group.id.slot_id == 128 &&
                   manager.abort_ec_update_reuse(update),
               "long stripe advances by 128 slots after a bounded miss");
  for (const auto &g : groups)
    if (!manager.mark_dead_group(g.id))
      checks.check(false, "retire long stripe test groups");
}

void test_sibling_retirement(Manager &manager, Checks &checks) {
  Manager::SlotGroupHandle first, second;
  constexpr uint32_t group = 3;
  if (!seal_partial(manager, 4096, group, 0x0e, &first, true) ||
      !seal_partial(manager, 4096, group, 0x0f, &second, true)) {
    checks.check(false, "allocate sibling groups");
    return;
  }
  checks.check(first.id.stripe_id == second.id.stripe_id,
               "test groups occupy the same metadata stripe");
  checks.check(manager.mark_dead_group(second.id),
               "retire the sibling of a durable partial group");
  Manager::EcUpdateReservation reservation{};
  const bool reserved = manager.begin_ec_update_reuse(4072, group, &reservation);
  checks.check(reserved, "retiring a sibling does not mask a live hole");
  if (reserved) {
    checks.check(reservation.group.id.stripe_id == first.id.stripe_id &&
                     reservation.group.id.slot_id == first.id.slot_id &&
                     reservation.data_shard == 0,
                 "2PC reserves only the surviving group's empty slot");
    checks.check(manager.commit_ec_update_reuse(reservation),
                 "fill the final hole with a committed partial update");
    checks.check(!manager.begin_ec_update_reuse(4072, group, &reservation),
                 "full group no longer offers a hole");
  }
  checks.check(manager.mark_dead_group(first.id), "retire test group");
}

void test_packed_ec_update_reuse(Manager &manager, Checks &checks) {
  constexpr uint32_t kFragmentBytes = 2048;
  const uint32_t kMemberStride = static_cast<uint32_t>(
      starfish::allocator::get_bin_size(starfish::allocator::bin_from_wsize(
          starfish::allocator::wsize_from_size(777))));
  constexpr uint32_t kBehavior = 4;
  Manager::SlotGroupHandle packed;
  checks.check(manager.allocate_packed_group(kFragmentBytes, kMemberStride,
                                              kBehavior, &packed, 2),
               "allocate two-member-per-shard packed group");
  if (!packed.id.valid()) return;

  uint64_t first = 0;
  uint64_t retired = 0;
  checks.check(manager.reserve_packed_slot(packed.id, 0, 777, &first) &&
                   manager.reserve_packed_slot(packed.id, 1, 721, &retired),
               "publish two packed members in one data shard");
  checks.check(manager.seal_packed_group(packed.id),
               "seal packed update candidate");
  manager.mark_slot_group_durable(packed.id);
  const auto stable_before =
      manager.stable_slot_group_generation(packed.id);
  checks.check(stable_before.has_value(),
               "durable packed group exposes a stable generation snapshot");
  uint32_t remaining = 0;
  checks.equal(static_cast<uint8_t>(
                   manager.release_group_object(retired, &remaining)),
               static_cast<uint8_t>(Release::kGroupReleaseObjectReleased),
               "retiring one packed member leaves its data shard live");
  checks.equal(remaining, 1u, "packed member release reports survivor");

  Manager::EcUpdateReservation update{};
  checks.check(manager.begin_ec_update_reuse(777, kBehavior, &update),
               "2PC allocator reserves a packed member tombstone");
  checks.check(!manager.stable_slot_group_generation(packed.id).has_value(),
               "PREPARE pending state hides the stable read generation");
  checks.check(update.packed_member() &&
                   update.group.id.stripe_id == packed.id.stripe_id &&
                   update.group.id.slot_id == packed.id.slot_id &&
                   update.data_shard == 0 && update.byte_offset == kMemberStride &&
                   update.write_bytes == kMemberStride &&
                   update.member_ordinal == 1 && update.old_size == 721,
               "packed reservation carries exact offset, span, and tombstone size");
  checks.equal(update.dead_ratio_bp(), 8750u,
               "packed reservation reports its dead-member ratio");
  const uint64_t replacement = update.group.segments[0].addr +
                               update.byte_offset;
  checks.check(manager.addr_update_pending(replacement),
               "pending gate covers the packed sub-slot address");
  auto stale = update;
  ++stale.old_size;
  checks.check(!manager.commit_ec_update_reuse(stale),
               "stale tombstone metadata cannot commit");
  checks.check(manager.slot_group_update_pending(packed.id),
               "rejected stale commit leaves reservation intact");

  checks.equal(static_cast<uint8_t>(
                   manager.release_group_object(first, &remaining)),
               static_cast<uint8_t>(Release::kGroupReleaseObjectReleased),
               "last old packed member can retire during PREPARE");
  checks.equal(remaining, 0u,
               "pending packed replacement remains separate from old members");
  Manager::SlotGroupState state = GroupState::kSlotGroupFree;
  uint8_t live_mask = 0xff;
  checks.check(manager.get_slot_group_state(packed.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 0,
               "old packed group remains sealed until 2PC settles");
  checks.check(manager.commit_ec_update_reuse(update),
               "2PC commit publishes replacement packed member");
  const auto stable_after_commit =
      manager.stable_slot_group_generation(packed.id);
  checks.check(stable_after_commit.has_value() && stable_before.has_value() &&
                   *stable_after_commit != *stable_before,
               "COMMIT rejects the pre-reservation generation snapshot");
  checks.check(!manager.slot_group_update_pending(packed.id) &&
                   manager.get_slot_group_state(packed.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 1,
               "commit restores only the replacement data shard");
  starfish::cache::SmallObjectStripeManager::SlotLayout layout{};
  checks.check(manager.get_slot_layout(replacement, &layout) &&
                   layout.data_addr == replacement &&
                   layout.packed_object_size == 777,
               "committed packed member maps to its exact reused address");
  uint32_t objects = 0;
  checks.check(manager.get_slot_group_object_count(packed.id, &objects) &&
                   objects == 1,
               "packed object count matches committed replacement");
  checks.check(!manager.commit_ec_update_reuse(update),
               "duplicate packed commit is rejected");
  checks.check(manager.release_group_object(replacement) ==
                   Release::kGroupReleaseGroupReleased,
               "last replacement release retires the packed group");

  Manager::SlotGroupHandle live_abort_group;
  checks.check(manager.allocate_packed_group(kFragmentBytes, kMemberStride,
                                              kBehavior - 1, &live_abort_group, 2),
               "allocate packed live-abort generation group");
  if (!live_abort_group.id.valid()) return;
  uint64_t live_survivor = 0;
  uint64_t live_hole = 0;
  checks.check(manager.reserve_packed_slot(live_abort_group.id, 0, 777,
                                            &live_survivor) &&
                   manager.reserve_packed_slot(live_abort_group.id, 1, 500,
                                               &live_hole) &&
                   manager.seal_packed_group(live_abort_group.id),
               "seal packed live-abort generation group");
  manager.mark_slot_group_durable(live_abort_group.id);
  const auto stable_before_abort =
      manager.stable_slot_group_generation(live_abort_group.id);
  checks.check(stable_before_abort.has_value(),
               "durable abort group exposes a stable generation snapshot");
  checks.check(manager.release_group_object(live_hole, &remaining) ==
                   Release::kGroupReleaseObjectReleased,
               "live-abort group has one retired member");
  Manager::EcUpdateReservation live_abort_update{};
  checks.check(manager.begin_ec_update_reuse(777, kBehavior - 1,
                                              &live_abort_update),
               "reserve packed live-abort generation group");
  checks.check(!manager.stable_slot_group_generation(live_abort_group.id)
                    .has_value(),
               "ABORT PREPARE hides the stable generation");
  checks.check(manager.abort_ec_update_reuse(live_abort_update),
               "abort leaves packed survivor published");
  const auto stable_after_abort =
      manager.stable_slot_group_generation(live_abort_group.id);
  checks.check(stable_after_abort.has_value() &&
                   stable_before_abort.has_value() &&
                   *stable_after_abort != *stable_before_abort,
               "ABORT rejects the pre-reservation generation snapshot");
  checks.check(manager.get_slot_group_state(live_abort_group.id, &state,
                                             &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 1,
               "ABORT keeps the unchanged packed survivor live");
  checks.check(manager.release_group_object(live_survivor) ==
                   Release::kGroupReleaseGroupReleased,
               "live-abort generation group releases after the check");

  Manager::SlotGroupHandle abort_group;
  checks.check(manager.allocate_packed_group(kFragmentBytes, kMemberStride,
                                              kBehavior + 1, &abort_group, 2),
               "allocate packed abort group");
  if (!abort_group.id.valid()) return;
  uint64_t survivor = 0;
  uint64_t hole = 0;
  checks.check(manager.reserve_packed_slot(abort_group.id, 0, 777, &survivor) &&
                   manager.reserve_packed_slot(abort_group.id, 1, 500, &hole) &&
                   manager.seal_packed_group(abort_group.id),
               "seal packed abort candidate");
  manager.mark_slot_group_durable(abort_group.id);
  checks.check(manager.release_group_object(hole, &remaining) ==
                   Release::kGroupReleaseObjectReleased,
               "packed abort candidate has one retired member");
  Manager::EcUpdateReservation abort_update{};
  checks.check(manager.begin_ec_update_reuse(777, kBehavior + 1,
                                              &abort_update),
               "reserve packed abort candidate");
  checks.check(manager.release_group_object(survivor, &remaining) ==
                   Release::kGroupReleaseObjectReleased && remaining == 0,
               "last packed survivor retires while update is pending");
  checks.check(manager.abort_ec_update_reuse(abort_update),
               "2PC abort retires now-empty packed group");
  checks.check(manager.get_slot_group_state(abort_group.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupDead,
               "packed abort settles the empty group exactly once");
}

bool test_group_search() {
  using starfish::cache::detail::find_available_group;
  if (find_available_group({}, 0, 0, [](uint32_t) { return true; }) != 0)
    return false;
  for (uint32_t count : {1u, 31u, 32u, 33u, 63u, 64u, 65u, 512u}) {
    for (unsigned pattern = 0; pattern < 7; ++pattern) {
      std::vector<uint64_t> words((count + 31) / 32);
      std::vector<unsigned> states(count);
      for (uint32_t i = 0; i < count; ++i) {
        unsigned state = Manager::kSlotGroupSealed;
        if (pattern == 1) state = Manager::kSlotGroupInProgress;
        if (pattern == 2) state = Manager::kSlotGroupFree;
        if (pattern == 3 && i == 0) state = Manager::kSlotGroupDead;
        if (pattern == 4 && i + 1 == count) state = Manager::kSlotGroupDead;
        if (pattern == 5 && i % 11 == 0) state = Manager::kSlotGroupFree;
        // Interleave Dead and Free offsets. Varying the cursor must let
        // either win (e.g. Dead at zero, all-shards Free at five).
        if (pattern == 6) state = (i + 3) % 4;
        states[i] = state;
        words[i / 32] |= uint64_t{state} << ((i % 32) * 2);
      }
      for (uint32_t start = 0; start < count; ++start) {
        auto all_free = [&](uint32_t slot) {
          return pattern != 2 && slot % 5 == 0;
        };
        uint32_t expected = count;
        for (uint32_t i = 0; i < count; ++i) {
          uint32_t slot = (start + i) % count;
          if (states[slot] == Manager::kSlotGroupDead ||
              (states[slot] == Manager::kSlotGroupFree && all_free(slot))) {
            expected = slot;
            break;
          }
        }
        bool valid = true;
        uint32_t actual = find_available_group(
            words, count, start, [&](uint32_t slot) {
              if (slot >= count || states[slot] != Manager::kSlotGroupFree)
                valid = false;
              return all_free(slot);
            });
        if (!valid || actual != expected) return false;
      }
    }
  }
  return true;
}

void test_sparse_update_index(Checks &checks) {
  const auto &config = starfish::g_ec_slot_reuse_config;
  Manager manager;
  manager.init(config.remote_total,
               starfish::rdma::Configure::ft_ec_shard_size_bytes);
  using Reservation = Manager::EcUpdateReservation;
  constexpr uint32_t width = 4096;
  constexpr uint32_t key = 4;
  constexpr size_t per_stripe = starfish::cache::SmallObjectStripeShardSize / width;
  Manager::SlotGroupHandle target;
  // The original first 64-stripe probe cannot reach the only vacancy.
  for (size_t i = 0; i <= 65 * per_stripe; ++i) {
    if (!seal_partial(manager, width, key, 0x0f, &target, true)) {
      checks.check(false, "seed fully occupied normal 2PC stripes");
      return;
    }
  }
  checks.check(!manager.has_ec_update_candidate(width, key),
               "full durable stripes do not publish a candidate");
  checks.check(target.id.stripe_id == 65 &&
                   manager.release_group_object(target.segments[2].addr) ==
                       Release::kGroupReleaseObjectReleased,
               "one durable hole beyond 65 full stripes");
  const auto before = manager.space_usage();
  Reservation update{}, retry{}, other{};
  checks.check(manager.has_ec_update_candidate(width, key) &&
                   !manager.has_ec_update_candidate(width, key - 1) &&
                   !manager.has_ec_update_candidate(width / 2, key),
               "only the matching stride and behavior advertise a hole");
  if (!manager.try_begin_ec_update_reuse_indexed(width, key, &update)) {
    checks.check(false, "indexed probe reaches a hole outside the first window");
    return;
  }
  checks.check(update.group.id.stripe_id == target.id.stripe_id &&
                   update.group.id.slot_id == target.id.slot_id &&
                   update.data_shard == 2 && !update.packed_member(),
               "indexed probe owns the expected data segment");
  other = update;
  checks.check(!manager.has_ec_update_candidate(width, key) &&
                   !manager.try_begin_ec_update_reuse_indexed(width, key, &other) &&
                   other.generation == 0,
               "indexed miss clears the output and leaves the cursor untouched");
  bool busy = true;
  checks.check(!manager.begin_ec_update_reuse_fast(width, key, &other, &busy) &&
                   !busy &&
                   !manager.begin_ec_update_reuse_fast(width, key, &other, &busy) &&
                   busy,
               "busy follows the original two physical cursor windows");
  checks.check(!manager.begin_ec_update_reuse_fast(width, key, &other) &&
                   !manager.begin_ec_update_reuse_fast(width, key - 1, &other),
               "pending slots and wrong keys cannot be claimed");
  checks.check(manager.abort_ec_update_reuse(update) &&
                   manager.has_ec_update_candidate(width, key) &&
                   manager.begin_ec_update_reuse_fast(width, key, &retry) &&
                   retry.generation != update.generation &&
                   !manager.commit_ec_update_reuse(update) &&
                   manager.commit_ec_update_reuse(retry) &&
                   !manager.has_ec_update_candidate(width, key) &&
                   !manager.begin_ec_update_reuse_fast(width, key, &other),
               "abort republishes a hole, stale commit fails, full disappears");
  const auto after = manager.space_usage();
  checks.check(after.occupied_group_bytes == before.occupied_group_bytes &&
                   after.parity_bytes == before.parity_bytes &&
                   after.live_payload_bytes == before.live_payload_bytes + width &&
                   after.trapped_hole_bytes + width == before.trapped_hole_bytes,
               "in-place commit charges no new group or parity");

  // Two reservations in one initially uniform page. The second widens
  // the length representation while the first is still pending.
  {
    Manager::SlotGroupHandle a, b;
    // Use a separate bin so the long-stripe case below starts at slot 0.
    constexpr size_t bytes = 2048;
    constexpr uint32_t group = 1;
    Reservation one{}, two{}, again{};
    if (!seal_partial(manager, bytes, group, 7, &a, true) ||
        !seal_partial(manager, bytes, group, 7, &b, true) ||
        a.id.stripe_id != b.id.stripe_id ||
        a.id.slot_id / 64 != b.id.slot_id / 64 ||
        !manager.try_begin_ec_update_reuse_indexed(bytes, group, &one) ||
        !manager.try_begin_ec_update_reuse_indexed(bytes - 1, group, &two)) {
      checks.check(false, "prepare two updates sharing one length page");
      return;
    }
    checks.check(manager.commit_ec_update_reuse(one) &&
                     manager.abort_ec_update_reuse(two) &&
                     manager.has_ec_update_candidate(bytes, group) &&
                     manager.try_begin_ec_update_reuse_indexed(bytes, group, &again) &&
                     again.group.id.slot_id == two.group.id.slot_id &&
                     again.old_size == two.old_size &&
                     !manager.commit_ec_update_reuse(two) &&
                     manager.commit_ec_update_reuse(again) &&
                     !manager.has_ec_update_candidate(bytes, group),
                 "page expansion preserves pending writes and retired lengths");
    checks.check(manager.mark_dead_group(a.id) && manager.mark_dead_group(b.id),
                 "release both length-page groups after publication");
  }

  // A single hole out of eight does not pass the 25% reclaim threshold.
  // It must not hide the next eligible group of this same physical class.
  {
    Manager::SlotGroupHandle shallow, eligible;
    auto seed = [&](auto &g, uint32_t live) {
      if (!manager.allocate_packed_group(512, 256, 2, &g, 2)) return false;
      for (uint32_t i = 0; i < live; ++i) {
        uint64_t address;
        if (!manager.reserve_packed_slot(g.id, i, 256, &address)) return false;
      }
      if (!manager.seal_packed_group(g.id)) return false;
      manager.mark_slot_group_durable(g.id);
      return true;
    };
    if (!seed(shallow, 7) || !seed(eligible, 6)) {
      checks.check(false, "prepare under-threshold and reclaimable groups");
      return;
    }
    Reservation reuse{};
    checks.check(shallow.id.stripe_id == eligible.id.stripe_id &&
                     shallow.id.slot_id < eligible.id.slot_id &&
                     !manager.try_reuse_ec_capacity(256, 2, 1, 2500, &reuse) &&
                     manager.try_reuse_ec_capacity(256, 2, 2, 2500, &reuse) &&
                     reuse.group.id.slot_id == eligible.id.slot_id &&
                     reuse.behavior_group == 2 && reuse.packed_member() &&
                     manager.commit_ec_update_reuse(reuse) &&
                     !manager.try_reuse_ec_capacity(256, 2, 2, 2500, &reuse) &&
                     manager.try_begin_ec_update_reuse_indexed(256, 2, &reuse) &&
                     manager.abort_ec_update_reuse(reuse),
                 "skip shallow holes while preserving the raw pressure index");
    checks.check(manager.mark_dead_group(shallow.id) &&
                     manager.mark_dead_group(eligible.id),
                 "release both packed groups");
  }

  // Prefer a matching physical group, then use compatible dead storage.
  // Neither allocation nor failure may change an existing group's key.
  {
    Manager::SlotGroupHandle own, old;
    if (!seal_partial(manager, 768, 2, 7, &old, true) ||
        !seal_partial(manager, 768, 3, 7, &own, true)) {
      checks.check(false, "prepare two physical classes for reuse");
      return;
    }
    Reservation local{}, remote{}, retry{};
    const auto space = manager.space_usage().occupied_group_bytes;
    checks.check(manager.try_reuse_ec_capacity(768, 3, 1, 2500, &local) &&
                     local.behavior_group == 3 &&
                     manager.commit_ec_update_reuse(local) &&
                     !manager.try_begin_ec_update_reuse_indexed(768, 3, &remote) &&
                     !manager.try_reuse_ec_capacity(768, 3, 2, 2500, &remote) &&
                     manager.try_reuse_ec_capacity(768, 3, 1, 2500, &remote) &&
                     remote.behavior_group == 2 &&
                     manager.abort_ec_update_reuse(remote) &&
                     manager.try_reuse_ec_capacity(768, 3, 1, 2500, &retry) &&
                     !manager.commit_ec_update_reuse(remote) &&
                     manager.commit_ec_update_reuse(retry) &&
                     !manager.has_ec_holes(768) &&
                     manager.space_usage().occupied_group_bytes == space,
                 "reclaimed compatible capacity keeps the physical epoch and key");
    checks.check(manager.mark_dead_group(own.id) && manager.mark_dead_group(old.id),
                 "release the refilled groups");
  }

  {
    // A fully durable group becomes a cross-class candidate only after
    // release, even when two holes are required by the configured ratio.
    Manager::SlotGroupHandle full;
    if (!seal_partial(manager, 512, 0, 0x0f, &full, true)) {
      checks.check(false, "prepare full group for physical reuse");
      return;
    }
    Manager::WholeProbeStats stats{};
    Reservation r{}, s{};
    checks.check(!manager.try_reuse_ec_capacity(512, 5, 1, 2500, &r, &stats) &&
                     stats.empty == 1 &&
                     manager.release_group_object(full.segments[1].addr) ==
                         Release::kGroupReleaseObjectReleased &&
                     !manager.try_reuse_ec_capacity(512, 5, 1, 5000, &r, &stats) &&
                     manager.release_group_object(full.segments[2].addr) ==
                         Release::kGroupReleaseObjectReleased &&
                     manager.try_reuse_ec_capacity(512, 5, 1, 5000, &r, &stats) &&
                     r.behavior_group == 0 && r.dead_slots == 2 &&
                     !manager.try_reuse_ec_capacity(512, 4, 1, 2500, &s, &stats) &&
                     manager.commit_ec_update_reuse(r) &&
                     manager.try_reuse_ec_capacity(512, 4, 1, 2500, &s, &stats) &&
                     !manager.abort_ec_update_reuse(r) &&
                     manager.abort_ec_update_reuse(s) &&
                     manager.mark_dead_group(full.id) &&
                     !manager.try_reuse_ec_capacity(512, 5, 1, 2500, &r, &stats) &&
                     stats.hits == 2 && stats.empty == 3 && stats.attempts == 6,
                 "whole index tracks physical holes through pending and retirement");
  }

  {
    // A hint is an address, not a lease. It cannot evict a newer live
    // object, force a sub-threshold reservation or authorize a second
    // transaction against an already-pending codeword.
    Manager::SlotGroupHandle g;
    if (!seal_partial(manager, 512, 0, 0xf, &g, true)) {
      checks.check(false, "prepare preferred physical slot");
      return;
    }
    Manager::WholeProbeStats stats{};
    const auto a = g.segments[1].addr;
    const auto b = g.segments[3].addr;
    Reservation first{}, second{}, third{};
    auto reserve = [&](uint64_t hint, uint32_t required, Reservation *r) {
      return manager.try_reuse_ec_capacity(512, 5, 1, required, r, &stats, hint);
    };
    checks.check(manager.release_group_object(b) ==
                     Release::kGroupReleaseObjectReleased &&
                     !reserve(b, 5000, &first) &&
                     manager.release_group_object(a) ==
                         Release::kGroupReleaseObjectReleased &&
                     reserve(b, 5000, &first) &&
                     first.data_shard == 3 && first.behavior_group == 0 &&
                     !reserve(a, 2500, &second) &&
                     manager.commit_ec_update_reuse(first) &&
                     reserve(b, 2500, &second) && second.data_shard == 1 &&
                     manager.abort_ec_update_reuse(second) &&
                     reserve(a + 1, 2500, &third) && third.data_shard == 1 &&
                     !manager.commit_ec_update_reuse(second) &&
                     manager.commit_ec_update_reuse(third) &&
                     !reserve(b, 2500, &second) &&
                     stats.hints == 6 && stats.hint_hits == 1 &&
                     manager.mark_dead_group(g.id),
                 "exact vacancy preferred, stale and unaligned hints revalidated");
  }

  {
    constexpr uint32_t stride = 1536;
    constexpr size_t capacity =
        starfish::cache::SmallObjectStripeShardSize / stride / 4;
    static_assert(capacity > 2);
    // No extra ownership. A vacancy remains visible to the original
    // exact-class pressure lookup and to its prior address immediately.
    std::vector<Manager::SlotGroupHandle> slots(capacity + 1);
    const auto start = manager.space_usage().occupied_group_bytes;
    for (auto &g : slots) {
      if (!seal_partial(manager, stride, 2, 0x0f, &g, true) ||
          g.id.stripe_id != slots.front().id.stripe_id) {
        checks.check(false, "prepare second-chance stripe");
        return;
      }
    }
    auto release = [&](const Manager::SlotGroupHandle &g) {
      return manager.release_group_object(g.segments[2].addr, nullptr, true) ==
             Release::kGroupReleaseObjectReleased;
    };
    bool ok = true;
    for (size_t i = 0; i < capacity; ++i) ok &= release(slots[i]);
    Reservation ordinary{}, pressure{}, exact{};
    Manager::WholeProbeStats counts{};
    checks.check(ok && manager.has_ec_update_candidate(stride, 2) &&
                     !manager.try_reuse_ec_capacity(stride, 4, 1, 2500, &ordinary) &&
                     release(slots.back()) &&
                     manager.try_reuse_ec_capacity(stride, 4, 1, 2500, &ordinary) &&
                     ordinary.group.id.slot_id == slots.front().id.slot_id &&
                     manager.commit_ec_update_reuse(ordinary) &&
                     manager.try_reuse_ec_capacity(
                         stride, 5, 1, 2500, &exact, &counts,
                         slots.back().segments[2].addr) &&
                     counts.hint_hits == 1 && exact.data_shard == 2 &&
                     manager.commit_ec_update_reuse(exact) &&
                     manager.try_whole_under_pressure(stride, 4, &pressure) &&
                     pressure.behavior_group == 2 &&
                     manager.abort_ec_update_reuse(pressure) &&
                     manager.try_reuse_ec_capacity(stride, 4, 1, 2500, &ordinary) &&
                     manager.commit_ec_update_reuse(ordinary) &&
                     !manager.commit_ec_update_reuse(pressure),
                 "recent release order is bounded and cannot block pressure");
    for (const auto &g : slots) ok &= manager.mark_dead_group(g.id);
    checks.check(ok && !manager.has_ec_holes(stride) &&
                     manager.space_usage().occupied_group_bytes == start,
                 "retired hints are neither live slots nor retained groups");
    // Roll over stale slots in the ring. No dead group can be revived.
    for (size_t i = 0; i < capacity; ++i) {
      Manager::SlotGroupHandle g;
      if (!seal_partial(manager, stride, 2, 0x0f, &g, true) ||
          !release(g) ||
          manager.try_reuse_ec_capacity(stride, 4, 1, 2500, &ordinary) ||
          !manager.mark_dead_group(g.id)) {
        checks.check(false, "aged stale entries cannot expose a retired group");
        return;
      }
    }
  }

  {
    Manager::SlotGroupHandle g;
    Reservation r{};
    constexpr uint32_t stride = 2560;
    checks.check(seal_partial(manager, stride, 4, 0x0f, &g, true) &&
                     manager.release_group_object(g.segments[3].addr, nullptr,
                                                  true) ==
                         Release::kGroupReleaseObjectReleased &&
                     !manager.try_reuse_ec_capacity(stride, 3, 1, 2500, &r) &&
                     manager.release_group_object(g.segments[1].addr) ==
                         Release::kGroupReleaseObjectReleased &&
                     manager.try_reuse_ec_capacity(stride, 3, 1, 5000, &r) &&
                     r.data_shard == 1 && r.dead_slots == 2 &&
                     manager.commit_ec_update_reuse(r) &&
                     manager.mark_dead_group(g.id),
                 "second death exposes the group without waiting for another stripe event");
  }

  // A packed hole in a still-live shard is padding, not a whole-shard hole.
  // Keep its slot outside the first 128 physical positions in this stripe.
  Manager::SlotGroupHandle filler, packed;
  for (unsigned i = 0; i < 130; ++i) {
    if (!seal_partial(manager, 1024, key, 0x0f, &filler, true)) {
      checks.check(false, "seed wide stripe");
      return;
    }
  }
  if (!manager.allocate_packed_group(1024, 512, key, &packed, 2)) {
    checks.check(false, "allocate sparse packed group");
    return;
  }
  std::array<uint64_t, 8> addresses{};
  for (unsigned i = 0; i < addresses.size(); ++i) {
    if (!manager.reserve_packed_slot(packed.id, i, 510, &addresses[i])) {
      checks.check(false, "populate packed members");
      return;
    }
  }
  checks.check(packed.id.slot_id == 130, "packed slot is beyond the first 128");
  checks.check(manager.seal_packed_group(packed.id),
               "seal full packed group in long stripe");
  manager.mark_slot_group_durable(packed.id);
  checks.check(manager.release_group_object(addresses[1]) ==
                   Release::kGroupReleaseObjectReleased,
               "release one packed member without emptying its shard");
  checks.check(manager.has_ec_update_candidate(500, key) &&
                   !manager.has_ec_update_candidate(1024, key),
               "packed member indexed by rounded member size, not shard");
  {
    Manager::WholeProbeStats stats{};
    Reservation r{};
    checks.check(!manager.try_reuse_ec_capacity(512, key, 1, 0, &r, &stats) &&
                     stats.empty == 1 && stats.stripes == 0,
                 "packed members cannot consume the whole-slot probe window");
  }
  Reservation a{}, b{};
  bool won_a = false, won_b = false;
  std::thread left([&] {
    won_a = manager.try_begin_ec_update_reuse_indexed(500, key, &a);
  });
  std::thread right([&] {
    won_b = manager.try_begin_ec_update_reuse_indexed(500, key, &b);
  });
  left.join();
  right.join();
  const auto &winner = won_a ? a : b;
  checks.check(won_a != won_b && winner.packed_member() &&
                   winner.group.id.stripe_id == packed.id.stripe_id &&
                   winner.group.id.slot_id == packed.id.slot_id &&
                   winner.member_ordinal == 1 && winner.byte_offset == 512 &&
                   winner.old_size == 510,
               "one concurrent winner for a sparse packed member");
  checks.check(!manager.has_ec_update_candidate(512, key) &&
                   manager.abort_ec_update_reuse(winner) &&
                   manager.has_ec_update_candidate(512, key) &&
                   !manager.try_begin_ec_update_reuse_indexed(256, key, &other) &&
                   !manager.try_begin_ec_update_reuse_indexed(512, key - 1, &other) &&
                   manager.try_begin_ec_update_reuse_indexed(512, key, &retry) &&
                   manager.commit_ec_update_reuse(retry) &&
                   !manager.abort_ec_update_reuse(winner),
               "packed stride, key, abort and generation fencing");
  checks.check(manager.release_group_object(addresses[2]) ==
                   Release::kGroupReleaseObjectReleased &&
                   manager.has_ec_update_candidate(512, key) &&
                   manager.mark_dead_group(packed.id) &&
                   !manager.has_ec_update_candidate(512, key) &&
                   !manager.try_begin_ec_update_reuse_indexed(512, key, &other),
               "whole-group retirement withdraws the packed candidate");

  Manager::SlotGroupHandle partial;
  checks.check(seal_partial(manager, 1024, key, 0x01, &partial, false) &&
                   !manager.has_ec_update_candidate(1024, key),
               "a fresh partial group waits for durability");
  manager.mark_slot_group_durable(partial.id);
  checks.check(manager.try_begin_ec_update_reuse_indexed(1024, key, &update) &&
                   manager.release_group_object(partial.segments[0].addr) ==
                       Release::kGroupReleaseObjectReleased &&
                   !manager.has_ec_update_candidate(1024, key) &&
                   manager.abort_ec_update_reuse(update) &&
                   !manager.has_ec_update_candidate(1024, key),
               "last release during PREPARE and empty abort withdraw the key");
}

int run() {
  Checks checks;
  checks.check(test_group_search(), "word search preserves cyclic group order");
  checks.check(configure_fixture(), "ec_batch fixture configured");
  const auto &config = starfish::g_ec_slot_reuse_config;
  Manager manager;
  manager.init(config.remote_total,
               starfish::rdma::Configure::ft_ec_shard_size_bytes);
  checks.check(manager.enabled(), "stripe manager initialized");
  if (!manager.enabled()) return checks.failures == 0 ? 0 : 1;

  test_sparse_update_index(checks);

  constexpr size_t kGroupBytes = 64 * 1024;
  constexpr size_t kOtherClassBytes = 128 * 1024;

  Manager::SlotGroupHandle not_durable;
  checks.check(
      seal_partial(manager, kGroupBytes, 11, 0x03, &not_durable, false),
      "sealed partial group starts non-durable");
  checks.check(!manager.begin_slot_reuse(not_durable.slot_size, 11, nullptr),
               "null reuse output is rejected");
  Manager::SlotReuse reuse{};
  checks.check(!manager.begin_slot_reuse(not_durable.slot_size, 11, &reuse),
               "non-durable group is not reusable");
  Manager::EcUpdateReservation update_not_durable{};
  checks.check(!manager.begin_ec_update_reuse(
                   not_durable.slot_size, 11, &update_not_durable),
               "2PC reuse also rejects a non-durable group");

  Manager::SlotGroupHandle split;
  checks.check(manager.allocate_slot_group(kGroupBytes, &split),
               "allocate split candidate");
  checks.check(manager.seal_split_slot_group(
                   split.id, static_cast<uint32_t>(split.slot_size)),
               "seal split candidate");
  manager.mark_slot_group_durable(split.id);
  checks.check(!manager.begin_slot_reuse(split.slot_size, 0, &reuse),
               "split group is not reusable");

  Manager::SlotGroupHandle wrong_class;
  checks.check(
      seal_partial(manager, kOtherClassBytes, 12, 0x01, &wrong_class, true),
      "seal durable different-class group");
  checks.check(!manager.begin_slot_reuse(not_durable.slot_size, 12, &reuse),
               "canonical size class is required");

  Manager::SlotGroupHandle wrong_behavior;
  checks.check(
      seal_partial(manager, kGroupBytes, 13, 0x01, &wrong_behavior, true),
      "seal durable wrong-behavior group");
  checks.check(!manager.begin_slot_reuse(not_durable.slot_size, 14, &reuse),
               "behavior group is required");

  // Release one old object before reserving its replacement.  The first
  // hole is shard 0 after this release, and the reservation must not expose
  // that bit in the committed mask until COMMIT.
  Manager::SlotGroupHandle partial;
  checks.check(seal_partial(manager, kGroupBytes, 21, 0x03, &partial, true),
               "seal durable partial reuse candidate");
  uint32_t remaining = 0;
  checks.equal(static_cast<uint8_t>(manager.release_group_object(
                   partial.segments[0].addr, &remaining)),
               static_cast<uint8_t>(Release::kGroupReleaseObjectReleased),
               "release one old object leaves a hole");
  checks.equal(remaining, 1u, "partial release reports one survivor");
  checks.check(manager.begin_slot_reuse(partial.slot_size, 21, &reuse),
               "partial durable group reserves one hole");
  checks.equal(reuse.data_shard, static_cast<uint8_t>(0),
               "reservation targets the retired data shard");
  checks.check(manager.slot_group_update_pending(partial.id),
               "reservation publishes pending group gate");
  checks.check(
      manager.addr_update_pending(reuse.group.segments[reuse.data_shard].addr),
      "reservation publishes pending address gate");
  Manager::SlotGroupState state = GroupState::kSlotGroupFree;
  uint8_t live_mask = 0xff;
  checks.check(manager.get_slot_group_state(partial.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 0x02,
               "committed live mask stays unchanged during PREPARE");
  Manager::SlotReuse second;
  bool busy = false;
  checks.check(!manager.begin_slot_reuse(partial.slot_size, 21, &second, &busy),
               "second update skips busy group");
  checks.check(busy, "deferred sender can distinguish occupied update tag");
  busy = true;
  checks.check(
      !manager.begin_slot_reuse(partial.slot_size, 999, &second, &busy) &&
          !busy,
      "wrong behavior does not report another class as busy");

  // The final old object may retire while PREPARE is outstanding.  COMMIT
  // then publishes the replacement as the sole live object and closes the
  // hole accounting without retiring the six-segment reservation.
  checks.equal(static_cast<uint8_t>(manager.release_group_object(
                   partial.segments[1].addr, &remaining)),
               static_cast<uint8_t>(Release::kGroupReleaseObjectReleased),
               "last old object is deferred while update is pending");
  checks.equal(remaining, 0u, "deferred final release reports zero survivors");
  checks.check(manager.slot_group_update_pending(partial.id),
               "pending survives final old-object release");
  checks.check(manager.get_slot_group_state(partial.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 0,
               "deferred final release keeps group sealed");
  const auto before_commit = manager.space_usage();
  const Manager::SlotReuse *duplicates[]{&reuse, &reuse};
  checks.check(!manager.commit_slot_reuse_batch(duplicates, 2) &&
                   manager.slot_group_update_pending(partial.id),
               "duplicate reservations are rejected before any publication");
  checks.check(manager.commit_slot_reuse(reuse),
               "COMMIT publishes the replacement slot");
  checks.check(!manager.slot_group_update_pending(partial.id) &&
                   !manager.addr_update_pending(
                       reuse.group.segments[reuse.data_shard].addr),
               "COMMIT clears both pending gates");
  checks.check(manager.get_slot_group_state(partial.id, &state, &live_mask) &&
                   state == GroupState::kSlotGroupSealed && live_mask == 0x01,
               "COMMIT publishes only the replacement bit");
  const auto after_commit = manager.space_usage();
  checks.equal(after_commit.occupied_group_bytes,
               before_commit.occupied_group_bytes,
               "slot reuse preserves physical group occupancy");
  checks.equal(after_commit.live_data_slot_bytes,
               before_commit.live_data_slot_bytes + partial.slot_size,
               "slot reuse restores one live data slot");
  checks.equal(after_commit.trapped_hole_bytes,
               before_commit.trapped_hole_bytes - partial.slot_size,
               "slot reuse removes one trapped hole");
  checks.check(!manager.commit_slot_reuse(reuse),
               "duplicate COMMIT is rejected");
  checks.check(!manager.abort_slot_reuse(reuse), "duplicate ABORT is rejected");

  // A new generation on the same group fences a delayed callback from the
  // prior transaction.  Abort the new reservation to leave the group live.
  Manager::SlotReuse next_generation;
  checks.check(
      manager.begin_slot_reuse(partial.slot_size, 21, &next_generation),
      "same group admits a later generation");
  checks.check(!manager.commit_slot_reuse(reuse),
               "stale generation cannot COMMIT a later reservation");
  checks.check(manager.abort_slot_reuse(next_generation),
               "later generation can ABORT");

  // The abort path must retire an empty old group only after clearing its
  // pending bit, and must close all physical accounting exactly once.
  Manager::SlotGroupHandle abort_group;
  checks.check(seal_partial(manager, kGroupBytes, 31, 0x01, &abort_group, true),
               "seal durable abort candidate");
  Manager::SlotReuse abort_reuse;
  checks.check(
      manager.begin_slot_reuse(abort_group.slot_size, 31, &abort_reuse),
      "reserve abort candidate");
  const auto before_abort_release = manager.space_usage();
  checks.equal(static_cast<uint8_t>(manager.release_group_object(
                   abort_group.segments[0].addr, &remaining)),
               static_cast<uint8_t>(Release::kGroupReleaseObjectReleased),
               "abort candidate final release is deferred");
  checks.check(manager.abort_slot_reuse(abort_reuse),
               "ABORT retires empty old group");
  checks.check(
      !manager.slot_group_update_pending(abort_group.id) &&
          manager.slot_group_addr_is_settled(abort_group.segments[0].addr),
      "ABORT closes pending and settled gates");
  checks.check(
      manager.get_slot_group_state(abort_group.id, &state, &live_mask) &&
          state == GroupState::kSlotGroupDead,
      "ABORT transitions empty group to dead");
  const auto after_abort = manager.space_usage();
  checks.equal(
      after_abort.occupied_group_bytes,
      before_abort_release.occupied_group_bytes - 6ull * abort_group.slot_size,
      "ABORT releases physical group occupancy once");

  test_update_scan<3072>(manager, checks);  // 85 slots, short final word
  test_update_scan<4096>(manager, checks);
  test_update_scan<8192>(manager, checks);
  test_long_update_scan(manager, checks);
  test_wide_update_scan(manager, checks);
  test_sibling_retirement(manager, checks);
  test_packed_ec_update_reuse(manager, checks);

  // Failure is monotone: once one endpoint is fenced, no new independent
  // update may start, even for a different candidate group.
  Manager::SlotGroupHandle dead_endpoint_group;
  checks.check(
      seal_partial(manager, kGroupBytes, 41, 0x01, &dead_endpoint_group, true),
      "seal endpoint-dead candidate");
  Manager::SlotGroupHandle indexed_dead;
  checks.check(seal_partial(manager, 4096, 2, 0x0e, &indexed_dead, true),
               "publish indexed candidate before a failure");
  const uint32_t dead_endpoint = dead_endpoint_group.segments[0].endpoint_idx;
  checks.check(manager.endpoint_is_alive(dead_endpoint),
               "candidate endpoint starts alive");
  checks.check(manager.mark_endpoint_dead(dead_endpoint),
               "fence candidate endpoint");
  checks.check(
      !manager.begin_slot_reuse(dead_endpoint_group.slot_size, 41, &reuse),
      "endpoint failure blocks new slot reuse");

  Manager::EcUpdateReservation blocked;
  checks.check(!manager.try_begin_ec_update_reuse_indexed(4096, 2, &blocked) &&
                   !manager.begin_ec_update_reuse_fast(4096, 2, &blocked),
               "a stale summary cannot authorize a fenced endpoint");

  std::printf("EC_SLOT_REUSE checks=%d failures=%d\n", checks.count,
              checks.failures);
  return checks.failures == 0 ? 0 : 1;
}

}  // namespace

#endif  // __has_include(<infiniband/verbs.h>)

int main() {
#if __has_include(<infiniband/verbs.h>)
  return run();
#else
  std::puts("EC_SLOT_REUSE_SKIP_NO_VERBS");
  return 0;
#endif
}
