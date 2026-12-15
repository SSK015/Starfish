#include "ft/policy/behavior_group_policy.hpp"
#include "ft/policy/behavior_group_signals.hpp"
#include "ft/policy/fine_ec_budget.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace {

namespace policy = starfish::cache::design2::behavior_group;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::cerr << "check failed: " << #condition << " at "          \
                      << __FILE__ << ':' << __LINE__ << '\n';                \
            return false;                                                      \
        }                                                                      \
    } while (false)

policy::ProtectionPredicates predicates_for_mask(std::uint8_t mask) {
  return {
      .transient = (mask & (1u << 0)) != 0,
      .replication_budget_slack = (mask & (1u << 1)) != 0,
      .frequent_lifecycle = (mask & (1u << 2)) != 0,
      .stable_cold = (mask & (1u << 3)) != 0,
      .large_object = (mask & (1u << 4)) != 0,
      .low_fanout_sensitivity = (mask & (1u << 5)) != 0,
      .batched_region_scan_profitable = (mask & (1u << 6)) != 0,
  };
}

policy::ProtectionDecision expected_for(
    const policy::ProtectionPredicates &predicates) {
  if (predicates.transient && predicates.replication_budget_slack) {
    return {
        .method = policy::ProtectionMethod::Replication,
        .ec_granularity = policy::EcGranularity::NotApplicable,
        .object_layout = policy::ObjectLayout::Whole,
        .use_batched_region_scan = false,
    };
  }

  policy::ProtectionDecision expected;
  expected.ec_granularity =
      predicates.frequent_lifecycle ? policy::EcGranularity::Fine
      : predicates.stable_cold      ? policy::EcGranularity::CoarsePacked
                                    : policy::EcGranularity::SizeClassPacked;
  expected.object_layout =
      predicates.large_object && predicates.low_fanout_sensitivity
          ? policy::ObjectLayout::Split
          : policy::ObjectLayout::Whole;
  expected.use_batched_region_scan = predicates.batched_region_scan_profitable;
  return expected;
}

bool test_all_predicate_combinations() {
  for (std::uint16_t mask = 0; mask < (1u << 7); ++mask) {
    const auto predicates =
        predicates_for_mask(static_cast<std::uint8_t>(mask));
    const auto actual = policy::choose_protection(predicates);
    CHECK(actual == expected_for(predicates));
    CHECK(policy::valid_decision(actual));
  }
  return true;
}

bool test_dense_behavior_classes() {
  constexpr std::array expected{
      policy::BehaviorClass::ColdLow,   policy::BehaviorClass::ColdMedium,
      policy::BehaviorClass::ColdHigh,  policy::BehaviorClass::HotLow,
      policy::BehaviorClass::HotMedium, policy::BehaviorClass::HotHigh,
  };
  for (std::uint8_t id = 0; id < expected.size(); ++id) {
    CHECK(policy::valid_behavior_class_id(id));
    CHECK(policy::valid_behavior_class(expected[id]));
    CHECK(policy::behavior_class_id(expected[id]) == id);
    const auto parsed = policy::behavior_class_from_id(id);
    CHECK(parsed.has_value() && *parsed == expected[id]);
  }
  CHECK(!policy::valid_behavior_class_id(6));
  CHECK(!policy::valid_behavior_class_id(255));
  CHECK(!policy::valid_behavior_class_id(256));
  CHECK(!policy::valid_behavior_class_id(UINT32_MAX));
  CHECK(!policy::valid_behavior_class(static_cast<policy::BehaviorClass>(6)));
  CHECK(!policy::valid_behavior_class(static_cast<policy::BehaviorClass>(255)));
  CHECK(!policy::behavior_class_from_id(6).has_value());
  CHECK(!policy::behavior_class_from_id(255).has_value());
  CHECK(!policy::behavior_class_from_id(256).has_value());
  CHECK(!policy::behavior_class_from_id(UINT32_MAX).has_value());

  // There is intentionally no local-resident input in this API: the six
  // dense IDs are stable identities, while locality is an external
  // classification concern.
  CHECK(policy::to_string(policy::BehaviorClass::ColdLow) ==
        std::string_view("cold_low"));
  CHECK(policy::to_string(policy::BehaviorClass::HotHigh) ==
        std::string_view("hot_high"));
  CHECK(policy::to_string(static_cast<policy::BehaviorClass>(6)) ==
        std::string_view("unknown"));
  return true;
}

bool test_invalid_decision_enums() {
  policy::ProtectionDecision decision;
  CHECK(policy::valid_decision(decision));

  decision.method = static_cast<policy::ProtectionMethod>(255);
  CHECK(!policy::valid_decision(decision));

  decision = {};
  decision.ec_granularity = static_cast<policy::EcGranularity>(255);
  CHECK(!policy::valid_decision(decision));

  decision = {};
  decision.object_layout = static_cast<policy::ObjectLayout>(255);
  CHECK(!policy::valid_decision(decision));

  CHECK(std::string_view(policy::to_string(
            static_cast<policy::ProtectionMethod>(255))) == "unknown");
  CHECK(std::string_view(policy::to_string(
            static_cast<policy::EcGranularity>(255))) == "unknown");
  CHECK(std::string_view(policy::to_string(
            static_cast<policy::ObjectLayout>(255))) == "unknown");
  return true;
}

bool test_eviction_protection_routes() {
  using policy::EcGranularity;
  using policy::ObjectLayout;
  auto frequent = policy::ProtectionPredicates{.frequent_lifecycle = true};
  CHECK(policy::choose_ec_protection(frequent, true, true).ec_granularity ==
        EcGranularity::Fine);
  CHECK(policy::choose_ec_protection(frequent, false, true).ec_granularity ==
        EcGranularity::CoarsePacked);

  auto cold = policy::ProtectionPredicates{.stable_cold = true,
                                           .large_object = true};
  CHECK(policy::choose_ec_protection(cold, true, true).object_layout ==
        ObjectLayout::Whole);
  cold.low_fanout_sensitivity = true;
  CHECK(policy::choose_ec_protection(cold, true, true).object_layout ==
        ObjectLayout::Split);
  cold.low_fanout_sensitivity = false;
  CHECK(policy::choose_ec_protection(cold, true, false).object_layout ==
        ObjectLayout::Split);
  CHECK(policy::choose_ec_protection({}, false, true).ec_granularity ==
        EcGranularity::SizeClassPacked);

  auto transient = policy::ProtectionPredicates{.transient = true,
      .replication_budget_slack = true, .batched_region_scan_profitable = true};
  const auto route = policy::choose_ec_protection(transient, true, true);
  CHECK(route.method == policy::ProtectionMethod::ErasureCoding);
  CHECK(route.use_batched_region_scan);
  return true;
}

bool test_live_protection_profiles() {
  using policy::EcGranularity;
  using policy::ObjectLayout;
  policy::ProtectionProfiles profiles;

  // Dirty evictions and invalidations are actual group events. Eight dirty
  // completions make the sampled group transient.
  for (std::uintptr_t i = 0; i < 8; ++i) {
    const auto key = std::uintptr_t{0x100000} + i * 64;
    profiles.note_eviction(0, key, 4096, true);
    profiles.note_invalidation(0, key);
  }

  // Successful remote fetch completions provide the lifecycle signal used by
  // the real dispatcher.
  for (std::uintptr_t i = 0; i < 50; ++i)
    profiles.note_fetch(1, std::uintptr_t{0x200000} + i * 64, 4096);

  // Demand reads are 1/64 sampled and weighted by the recorder; one logical
  // remote request across 16 accesses gives a low estimated split fanout cost.
  for (std::uintptr_t i = 0; i < 16; ++i)
    profiles.note_demand(2, std::uintptr_t{0x300000} + i * 64, 64, false);
  profiles.note_read_request(2, std::uintptr_t{0x300000}, 64);
  profiles.advance_window_for_testing();

  const auto transient = profiles.predicates(0, 4096);
  CHECK(transient.transient);
  const auto transient_route = policy::choose_ec_protection(transient, true, true);
  CHECK(transient_route.method == policy::ProtectionMethod::ErasureCoding);

  const auto frequent = profiles.predicates(1, 4096);
  CHECK(frequent.frequent_lifecycle);
  CHECK(policy::choose_ec_protection(frequent, true, true).ec_granularity ==
        EcGranularity::Fine);

  auto low_fanout = profiles.predicates(2, 8192);
  CHECK(low_fanout.low_fanout_sensitivity);
  low_fanout.large_object = true;
  const auto split_route = policy::choose_ec_protection(low_fanout, true, true);
  CHECK(split_route.object_layout == ObjectLayout::Split);

  const auto metrics = profiles.metrics(2);
  CHECK(metrics.demand_reads == 16);
  CHECK(metrics.read_requests == 1);
  CHECK(metrics.remote_demand_byte_ratio_ppm == 62'500);
  CHECK(metrics.split_extra_requests_ppm == 187'500);
  CHECK(!profiles.predicates(6, 4096).transient);
  return true;
}

std::uintptr_t sampled_profile_key(std::uintptr_t candidate) {
  for (;;) {
    std::uint64_t value = static_cast<std::uint64_t>(candidate);
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    if ((value & 63u) == 0) return candidate;
    candidate += 64;
  }
}

bool test_open_lifecycle_evidence() {
  policy::ProtectionProfiles p;
  constexpr std::uintptr_t region = 0x610000;
  constexpr std::size_t bytes = 512;
  // Reads, clean evictions and weighted demand are not lifecycle events.
  for (size_t i = 0; i < 100; ++i) {
    p.note_read_request(0, 0, bytes, region);
    p.note_demand(0, 0, bytes, false, 64, region);
    p.note_eviction(0, 0, bytes, false, region);
  }
  for (size_t i = 0; i < 39; ++i) p.note_fetch(0, 0, bytes, region);
  CHECK(!p.predicates(0, bytes, region).frequent_lifecycle);
  p.note_eviction(0, 0, bytes, true, region);
  const auto early = p.predicates(0, bytes, region, true, true);
  CHECK(early.frequent_lifecycle && !early.transient);
  CHECK(policy::choose_ec_protection(early, true, true).ec_granularity ==
        policy::EcGranularity::Fine);
  CHECK(policy::choose_ec_protection(early, false, true).ec_granularity ==
        policy::EcGranularity::CoarsePacked);
  CHECK(!p.predicates(1, bytes, region).frequent_lifecycle);

  // The normal refresh consumes those 40 events once. They cannot
  // maintain 4/s over two windows and do not carry into a new class.
  p.advance_window_for_testing();
  CHECK(p.predicates(0, bytes).frequent_lifecycle);
  p.advance_window_for_testing();
  CHECK(!p.predicates(0, bytes).frequent_lifecycle);
  for (size_t i = 0; i < p.kHistoryWindows; ++i)
    p.advance_window_for_testing();
  for (size_t i = 1; i < p.kHistoryWindows * 40; ++i)
    p.note_fetch(1, 0, bytes, region);
  CHECK(!p.predicates(1, bytes).frequent_lifecycle);
  p.note_fetch(1, 0, bytes, region);
  CHECK(p.predicates(1, bytes).frequent_lifecycle);
  p.advance_window_for_testing();
  CHECK(p.predicates(1, bytes).frequent_lifecycle);
  for (size_t i = 0; i < p.kHistoryWindows; ++i)
    p.advance_window_for_testing();
  CHECK(!p.predicates(1, bytes).frequent_lifecycle);
  return true;
}

bool test_region_policy_refinement() {
  policy::ProtectionProfiles profiles;
  constexpr std::uintptr_t transient_region = 0x700000;
  constexpr std::uintptr_t frequent_region = 0x710000;

  for (std::uintptr_t i = 0; i < 8; ++i)
    profiles.note_eviction(3, 0x720000 + i * 64, 4096, true,
                           transient_region);
  for (std::uintptr_t i = 0; i < 50; ++i)
    profiles.note_fetch(3, 0x730000 + i * 64, 4096, frequent_region);
  profiles.advance_window_for_testing();

  const auto transient =
      profiles.predicates(3, 4096, transient_region, false, true);
  const auto frequent =
      profiles.predicates(3, 4096, frequent_region, false, true);
  CHECK(transient.transient && !transient.frequent_lifecycle);
  // A regional conflict keeps precedence even after the aggregate
  // accumulates enough open-window events for early fine admission.
  for (size_t i = 0; i < 100; ++i)
    profiles.note_fetch(3, 0, 4096, frequent_region);
  CHECK(!profiles.predicates(3, 4096, transient_region).frequent_lifecycle);
  CHECK(frequent.frequent_lifecycle && !frequent.transient);

  const auto aggregate = profiles.predicates(3, 4096);
  CHECK(aggregate.transient && aggregate.frequent_lifecycle);
  CHECK(policy::choose_protection(transient).ec_granularity ==
        policy::EcGranularity::SizeClassPacked);
  CHECK(policy::choose_protection(frequent).ec_granularity ==
        policy::EcGranularity::Fine);
  const auto frequent_without_fine =
      profiles.predicates(3, 4096, frequent_region, false, false);
  CHECK(frequent_without_fine.frequent_lifecycle);
  CHECK(policy::choose_ec_protection(frequent_without_fine, false, true)
            .ec_granularity == policy::EcGranularity::CoarsePacked);
  return true;
}

bool test_profile_cache_identity() {
  // Reuse the same address. A stale cache entry must never outlive its owner.
  std::optional<policy::ProtectionProfiles> profiles;
  for (int pass = 0; pass < 3; ++pass) {
    auto &p = profiles.emplace();
    (void)p.predicates(2, 4096, 0x800000, true, true);
    p.note_fetch(2, 0, 4096, 0x800000);
    std::ostringstream stats;
    p.print_stats(stats);
    CHECK(stats.str().find("region_profiles=1 ") != std::string::npos);
  }
  return true;
}

bool test_region_directory_saturation() {
  using Profiles = policy::ProtectionProfiles;
  std::optional<Profiles> storage(std::in_place);
  auto &profiles = *storage;
  constexpr auto limit = Profiles::kMaxRegionProfiles;
  constexpr std::uintptr_t hot = 1;
  for (std::uintptr_t i = 1; i < limit - 1; ++i)
    profiles.note_fetch(0, 0, 128, i);
  profiles.note_fetch(3, 0, 4096, hot);

  // Four competing keys, one slot. The winner must retain all eight
  // events, including those observed after publication.
  std::array<std::thread, 4> workers;
  std::barrier<> start(static_cast<std::ptrdiff_t>(workers.size()));
  for (std::size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::thread([&, i] {
      start.arrive_and_wait();
      for (int n = 0; n < 8; ++n) {
        profiles.note_eviction(3, 0, 4096, true, 2 + i);
        profiles.note_fetch(3, 0, 4096, hot);
        profiles.note_fetch(3, 0, 4096, hot);
      }
    });
  }
  for (auto &worker : workers) worker.join();
  profiles.advance_window_for_testing();
  const auto all = profiles.metrics(3);
  CHECK(all.fetches == 1 + 16 * workers.size());
  CHECK(all.dirty_evictions == 8 * workers.size());
  const auto frequent = profiles.predicates(3, 4096, hot);
  CHECK(frequent.frequent_lifecycle && !frequent.transient);
  std::size_t winners = 0;
  for (std::size_t i = 0; i < workers.size(); ++i) {
    const auto decision = profiles.predicates(3, 4096, 2 + i);
    CHECK(decision.transient);
    if (!decision.frequent_lifecycle) ++winners;
  }
  CHECK(winners == 1);
  // A lookup alone must not count as a dropped update.
  constexpr std::uintptr_t missing = 99;
  const auto fallback = profiles.predicates(3, 4096, missing);
  CHECK(fallback.transient && fallback.frequent_lifecycle);
  std::ostringstream stats;
  profiles.print_stats(stats);
  CHECK(stats.str().find("protection_profiles.region_profiles=" +
                         std::to_string(limit) + " ") == 0);
  CHECK(stats.str().find("dropped_region_profiles=" +
                         std::to_string(8 * (workers.size() - 1)) + " ") !=
        std::string::npos);

  // Repeated misses still count every update. A different size bucket
  // must never shadow an existing key on this same thread.
  for (int i = 0; i < 2; ++i) profiles.note_fetch(3, 0, 4096, missing);
  profiles.note_fetch(3, 0, 512, hot);
  profiles.note_fetch(3, 0, 4096, hot);
  std::ostringstream updated;
  profiles.print_stats(updated);
  CHECK(updated.str().find("dropped_region_profiles=" +
                           std::to_string(8 * (workers.size() - 1) + 3) + " ") !=
        std::string::npos);
  (void)profiles.predicates(3, 4096, missing);

  // Same address, new instance: clear the published state, cache and shards.
  auto &fresh = storage.emplace();
  fresh.note_fetch(3, 0, 4096, missing);
  fresh.note_fetch(3, 0, 4096, hot);
  std::ostringstream reset;
  fresh.print_stats(reset);
  CHECK(reset.str().find("protection_profiles.region_profiles=2 ") == 0);
  CHECK(reset.str().find("dropped_region_profiles=0 ") != std::string::npos);
  return true;
}

bool test_eviction_profile_snapshot() {
  policy::ProtectionProfiles profiles;
  constexpr std::uintptr_t dirty = 0x700000;
  constexpr std::uintptr_t busy = 0x740000;
  // Looking up an absent Region must not suppress its later creation.
  CHECK(!profiles.predicates(2, 4096, dirty).transient);
  for (int i = 0; i < 8; ++i)
    profiles.note_eviction(2, 0, 4096, true, dirty);
  for (int i = 0; i < 50; ++i)
    profiles.note_fetch(2, 0, 4096, busy);
  profiles.advance_window_for_testing();

  // Race the first refresh, then reuse the same Region profiles on each
  // thread. EC still follows the block if the entry key differs.
  std::atomic<bool> ok{true};
  std::array<std::thread, 4> readers;
  for (auto &reader : readers) {
    reader = std::thread([&] {
      for (int i = 0; i < 256; ++i) {
        bool wanted = false;
        const auto source = profiles.eviction_predicates(
            2, 4096, dirty, i % 2 ? dirty : busy, true, true, wanted);
        if (!source.transient || source.frequent_lifecycle ||
            wanted != (i % 2 != 0))
          ok.store(false);
        profiles.note_fetch(2, 0, 4096, busy);
      }
    });
  }
  for (auto &reader : readers) reader.join();
  CHECK(ok.load());

  // Both Regions now prefer Fine EC. With tight replica budgets, the
  // old conflict disappears and the aggregate includes the dirty Region.
  for (int i = 0; i < 100; ++i)
    profiles.note_fetch(2, 0, 4096, dirty);
  profiles.advance_window_for_testing();
  CHECK(profiles.metrics(2).fetches == 150 + 256 * readers.size());
  bool wanted = true;
  const auto common = profiles.eviction_predicates(
      2, 4096, busy, busy, false, true, wanted);
  CHECK(common.transient && common.frequent_lifecycle && !wanted);
  CHECK(!profiles.predicates(2, 4096, busy, true, true).transient);
  return true;
}

bool test_region_size_bucket_and_split_conflict() {
  policy::ProtectionProfiles profiles;
  constexpr std::uintptr_t low_fanout_region = 0x800000;
  constexpr std::uintptr_t high_fanout_region = 0x810000;
  for (std::uintptr_t i = 0; i < 50; ++i)
    profiles.note_demand(4, 0x820000 + i * 64, 4096, false, 1,
                         low_fanout_region);
  for (std::uintptr_t i = 0; i < 8; ++i) {
    const auto key = 0x830000 + i * 64;
    profiles.note_demand(4, key, 4096, false, 1, high_fanout_region);
    profiles.note_read_request(4, key, 4096, high_fanout_region);
  }
  profiles.advance_window_for_testing();

  const auto small_low = profiles.predicates(4, 4096, low_fanout_region);
  const auto small_high = profiles.predicates(4, 4096, high_fanout_region);
  CHECK(!small_low.large_object && !small_high.large_object);
  CHECK(!small_low.low_fanout_sensitivity &&
        !small_high.low_fanout_sensitivity);

  const auto low = profiles.predicates(4, 4097, low_fanout_region);
  const auto high = profiles.predicates(4, 4097, high_fanout_region);
  CHECK(low.low_fanout_sensitivity);
  CHECK(!high.low_fanout_sensitivity);
  CHECK(low.large_object && high.large_object);
  CHECK(policy::choose_protection(low).object_layout ==
        policy::ObjectLayout::Split);
  CHECK(policy::choose_protection(high).object_layout ==
        policy::ObjectLayout::Whole);

  const auto other_bucket = profiles.predicates(4, 64, low_fanout_region);
  CHECK(other_bucket.low_fanout_sensitivity ==
        profiles.predicates(4, 64).low_fanout_sensitivity);
  return true;
}

bool test_profile_lifetime_follows_entry_move() {
  policy::ProtectionProfiles profiles;
  const auto old_key = sampled_profile_key(0x900000);
  auto new_key = old_key + 0x1000;
  while (sampled_profile_key(new_key) == new_key) new_key += 64;
  constexpr std::uintptr_t origin_region = 0x910000;
  constexpr std::uintptr_t moved_region = 0x920000;

  profiles.note_eviction(5, 0, 2048, true, origin_region);
  profiles.note_free(5, old_key, 2048, origin_region);
  profiles.advance_window_for_testing();
  CHECK(profiles.metrics(5).completed_protected_lifetimes == 0);
  profiles.note_eviction(5, 0, 2048, true, origin_region);
  profiles.note_publication(5, old_key, 2048, origin_region);
  profiles.note_publication(5, old_key, 2048, origin_region);
  profiles.move_entry(old_key, new_key);
  profiles.note_invalidation(1, new_key, 4096, moved_region);
  profiles.advance_window_for_testing();

  const auto origin = profiles.metrics(5);
  const auto wrong_route = profiles.metrics(1);
  CHECK(origin.completed_protected_lifetimes == 1);
  CHECK(origin.invalidations == 1);
  CHECK(wrong_route.invalidations == 0);

  profiles.note_free(5, 0xa00000, 1024, origin_region);
  profiles.advance_window_for_testing();
  CHECK(profiles.metrics(5).frees == 2);
  return true;
}

bool test_bounded_fine_admission() {
  using namespace std::chrono_literals;
  using starfish::cache::design2::FineEcBudget;
  using starfish::cache::design2::FineEcProbe;
  using State = FineEcProbe::State;
  using Time = FineEcBudget::Clock::time_point;
  using Tick = FineEcBudget::Clock::duration;

  unsigned reads = 0;
  const auto ready = FineEcProbe::bounded([&] {
    ++reads;
    return State::Available;
  });
  CHECK(ready.available() && ready.retries == 0 && reads == 1);
  reads = 0;
  const auto released = FineEcProbe::bounded([&] {
    return ++reads == FineEcProbe::kMaxRetries + 1 ? State::Available
                                                   : State::Busy;
  });
  CHECK(released.available() && released.retries == FineEcProbe::kMaxRetries);
  CHECK(reads == FineEcProbe::kMaxRetries + 1);
  reads = 0;
  const auto debt = FineEcProbe::bounded([&] {
    if (++reads == 1) return State::Busy;
    return reads == 2 ? State::Debt : State::Available;
  });
  CHECK(debt.state == State::Debt && debt.retries == 1 && reads == 2);
  reads = 0;
  const auto stuck = FineEcProbe::bounded([&] {
    ++reads;
    return State::Busy;
  });
  CHECK(stuck.state == State::Busy && stuck.retries == FineEcProbe::kMaxRetries);
  CHECK(reads == FineEcProbe::kMaxRetries + 1);

  // A reentrant policy probe on the same thread cannot wait for its
  // enclosing guard. A direct charge may also close CPU while it is full.
  FineEcBudget budget(4);
  const auto now = Time{} + 1s;
  {
    FineEcBudget::EncodeCharge in_flight(&budget);
    const auto full = budget.probe(now);
    CHECK(full.state == State::Busy && full.retries == FineEcProbe::kMaxRetries);
    CHECK(!budget.allows_fine(now));
    budget.charge(8ms, now);
    const auto blocked = budget.probe(now);
    CHECK(blocked.state == State::Debt && blocked.retries == 0);
    const auto recovering = budget.probe(now + 5ms - Tick{1});
    CHECK(recovering.state == State::Debt && recovering.retries == 0);
    CHECK(budget.probe(now + 5ms).state == State::Busy);
  }
  CHECK(budget.probe(Time::max()).available());
  CHECK(budget.allows_fine(Time::max()));

  FineEcBudget saturated(1);
  saturated.charge(2s, Time::max() - 1ms);
  const auto max = saturated.probe(Time::max());
  CHECK(max.state == State::Debt && max.retries == 0);
  return true;
}

bool test_shared_fine_ec_cpu_budget() {
  using namespace std::chrono_literals;
  using starfish::cache::design2::FineEcBudget;

  using Time = FineEcBudget::Clock::time_point;
  using Tick = FineEcBudget::Clock::duration;
  FineEcBudget parallel(24);
  CHECK(!parallel.allows_fine(Time::min()));
  CHECK(parallel.allows_fine(Time::min() + Tick{1}));
  {
    FineEcBudget::EncodeCharge first(&parallel);
    CHECK(parallel.allows_fine(Time::max()));
    {
      FineEcBudget::EncodeCharge second(&parallel);
      CHECK(!parallel.allows_fine(Time::max()));
    }
    CHECK(parallel.allows_fine(Time::max()));
  }
  // Saturation is exclusive even for the largest representable timestamp.
  FineEcBudget saturated(1);
  saturated.charge(2s, Time::max() - 1ms);
  CHECK(!saturated.allows_fine(Time::max()));

  // With four app workers, 8 ms CPU exhausts a 20 ms window at 10%.
  FineEcBudget budget(4);
  const auto now = FineEcBudget::Clock::time_point{} + 1s;
  CHECK(budget.allows_fine(now));
  budget.charge(4ms, now);
  CHECK(budget.allows_fine(now));
  budget.charge(4ms, now);
  CHECK(!budget.allows_fine(now));
  CHECK(!budget.allows_fine(now + 4ms));
  CHECK(!budget.allows_fine(now + 5ms - Tick{1}));
  CHECK(budget.allows_fine(now + 5ms));

  // An encoding already admitted reserves the shared in-flight slot so a
  // concurrent dispatcher cannot admit another Fine batch on stale state.
  {
    FineEcBudget guard_budget(4);
    FineEcBudget::EncodeCharge in_flight(&guard_budget);
    CHECK(!guard_budget.allows_fine());
  }

  // A seal already in flight adds real CPU debt even after admission closes.
  budget.charge(2ms, now);
  CHECK(!budget.allows_fine(now + 9ms));
  CHECK(budget.allows_fine(now + 10ms));
  budget.charge(8ms, now + 1s);
  CHECK(!budget.allows_fine(now + 1s));
  CHECK(budget.allows_fine(now + 1s + 5ms));
  return true;
}

}  // namespace

int main() {
  if (!test_all_predicate_combinations() || !test_dense_behavior_classes() ||
      !test_invalid_decision_enums() || !test_eviction_protection_routes() ||
      !test_live_protection_profiles() || !test_open_lifecycle_evidence() ||
      !test_region_policy_refinement() ||
      !test_profile_cache_identity() || !test_region_directory_saturation() ||
      !test_eviction_profile_snapshot() ||
      !test_region_size_bucket_and_split_conflict() ||
      !test_profile_lifetime_follows_entry_move() ||
      !test_bounded_fine_admission() || !test_shared_fine_ec_cpu_budget()) {
    return 1;
  }
  std::cout << "BEHAVIOR_GROUP_POLICY_TEST_OK predicates=128\n";
  return 0;
}
