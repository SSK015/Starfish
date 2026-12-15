// CPU-only lifecycle checks for one-slot EC reuse.  No RDMA requests are
// posted: the test exercises the allocator's reservation, publication, ABA,
// and accounting gates that surround the three-part update protocol.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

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
  config.server_buffer_size = 4ull * 1024 * 1024;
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

int run() {
  Checks checks;
  checks.check(configure_fixture(), "ec_batch fixture configured");
  const auto &config = starfish::g_ec_slot_reuse_config;
  Manager manager;
  manager.init(config.remote_total,
               starfish::rdma::Configure::ft_ec_shard_size_bytes);
  checks.check(manager.enabled(), "stripe manager initialized");
  if (!manager.enabled()) return checks.failures == 0 ? 0 : 1;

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

  test_packed_ec_update_reuse(manager, checks);

  // Failure is monotone: once one endpoint is fenced, no new independent
  // update may start, even for a different candidate group.
  Manager::SlotGroupHandle dead_endpoint_group;
  checks.check(
      seal_partial(manager, kGroupBytes, 41, 0x01, &dead_endpoint_group, true),
      "seal endpoint-dead candidate");
  const uint32_t dead_endpoint = dead_endpoint_group.segments[0].endpoint_idx;
  checks.check(manager.endpoint_is_alive(dead_endpoint),
               "candidate endpoint starts alive");
  checks.check(manager.mark_endpoint_dead(dead_endpoint),
               "fence candidate endpoint");
  checks.check(
      !manager.begin_slot_reuse(dead_endpoint_group.slot_size, 41, &reuse),
      "endpoint failure blocks new slot reuse");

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
