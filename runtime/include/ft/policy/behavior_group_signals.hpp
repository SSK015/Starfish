#pragma once

// Per-route-class and per-region evidence for Design 2 policy decisions.
// The six semantic routing classes stay the physical allocator contract;
// protection metadata refines a class only when sibling Regions choose
// different policies for the same object-size bucket.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ft/ec/ec_geometry.hpp"
#include "ft/policy/behavior_group_policy.hpp"
#include "profiling/sharded_diagnostic_counter.hpp"

namespace starfish::cache::design2::behavior_group {

struct ProtectionProfileMetrics {
  std::uint64_t demand_reads = 0;
  std::uint64_t demand_writes = 0;
  std::uint64_t fetches = 0;
  std::uint64_t read_requests = 0;
  std::uint64_t demand_read_bytes = 0;
  std::uint64_t remote_read_bytes = 0;
  std::uint64_t clean_evictions = 0;
  std::uint64_t dirty_evictions = 0;
  std::uint64_t invalidations = 0;
  std::uint64_t frees = 0;
  std::uint64_t completed_protected_lifetimes = 0;
  std::uint64_t mean_protected_lifetime_ns = 0;
  std::uint64_t remote_demand_byte_ratio_ppm = 0;
  std::uint64_t split_extra_requests_ppm = 0;
  std::size_t complete_windows = 0;
};

// Bounded rolling event profiles. Hot counters are relaxed atomics; policy
// queries refresh at most one complete window per 10 seconds. Six route
// classes remain fixed while their protection profiles can be regional.
class ProtectionProfiles {
 public:
  static constexpr std::size_t kGroupCount = kBehaviorClassCount;
  static constexpr std::size_t kHistoryWindows = 8;
  static constexpr std::size_t kLifetimeSampleShift = 6;  // one in 64
  static constexpr std::size_t kMaxTrackedLifetimeSamples = 65'536;
  static constexpr std::size_t kMaxRegionProfiles = 65'536;
  static constexpr std::size_t kSizeBucketCount = 64;
  static constexpr std::uint64_t kProfileWindowNs = 10'000'000'000ULL;

  ProtectionProfiles() : instance_id_(next_instance_id()) {
    const auto now = monotonic_now_ns();
    for (auto &group : groups_) {
      group.last_snapshot_ns = now;
      group.published_snapshot_ns.store(now, std::memory_order_relaxed);
      group.initialized = true;
    }
  }

  ProtectionProfiles(const ProtectionProfiles &) = delete;
  ProtectionProfiles &operator=(const ProtectionProfiles &) = delete;

  void note_demand(std::uint32_t group, std::uintptr_t protected_address,
                   std::size_t bytes, bool write,
                   std::uint64_t sample_weight = 1,
                   std::uintptr_t region = 0) noexcept {
    if (group >= kGroupCount || sample_weight == 0) return;
    update_counters(group, region, size_bucket(bytes), [&](Counters &counters) {
      if (write) {
        counters.demand_writes.fetch_add(sample_weight,
                                         std::memory_order_relaxed);
      } else {
        counters.demand_reads.fetch_add(sample_weight,
                                        std::memory_order_relaxed);
        counters.demand_read_bytes.fetch_add(
            multiply_saturated(bytes, sample_weight),
            std::memory_order_relaxed);
      }
    });
    (void)protected_address;
  }

  // Count one logical remote object read request, not an RDMA WR or split
  // fragment. The ratio metric is remote-demand bytes / demand-read bytes.
  void note_read_request(std::uint32_t group,
                         std::uintptr_t protected_address,
                         std::size_t bytes,
                         std::uintptr_t region = 0) noexcept {
    if (group >= kGroupCount) return;
    update_counters(group, region, size_bucket(bytes), [bytes](Counters &counters) {
      counters.read_requests.fetch_add(1, std::memory_order_relaxed);
      counters.remote_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
    });
    (void)protected_address;
  }

  // A successful remote fetch completion, attributed to the current Region.
  void note_fetch(std::uint32_t group, std::uintptr_t protected_address,
                  std::size_t bytes, std::uintptr_t region = 0) noexcept {
    if (group >= kGroupCount) return;
    update_counters(group, region, size_bucket(bytes), [](Counters &counters) {
      counters.fetches.fetch_add(1, std::memory_order_relaxed);
    });
    (void)protected_address;
  }

  // Count an admitted write immediately, but pass address 0 until its
  // terminal CQE. A retained backup already has a durable address.
  void note_publication(std::uint32_t group, std::uintptr_t address,
                        std::size_t bytes, std::uintptr_t region) noexcept {
    if (group < kGroupCount)
      begin_protected_lifetime(group, address, region, size_bucket(bytes));
  }

  void note_eviction(std::uint32_t group, std::uintptr_t protected_address,
                     std::size_t bytes, bool dirty,
                     std::uintptr_t region = 0) noexcept {
    if (group >= kGroupCount) return;
    const auto bucket = size_bucket(bytes);
    update_counters(group, region, bucket, [&](Counters &counters) {
      (dirty ? counters.dirty_evictions : counters.clean_evictions)
          .fetch_add(1, std::memory_order_relaxed);
    });
    begin_protected_lifetime(group, protected_address, region, bucket);
  }

  // Source-compatible form for call sites that have no byte count.
  void note_invalidation(std::uint32_t group,
                         std::uintptr_t protected_address,
                         std::uintptr_t region = 0) noexcept {
    note_invalidation_impl(group, protected_address, 0, region);
  }

  // Sized form keeps unsampled invalidations in the correct Region/size
  // bucket. A sampled protected lifetime is always charged to its origin.
  void note_invalidation(std::uint32_t group,
                         std::uintptr_t protected_address, std::size_t bytes,
                         std::uintptr_t region) noexcept {
    note_invalidation_impl(group, protected_address, bytes, region);
  }

  void note_free(std::uint32_t group, std::uintptr_t protected_address,
                 std::uintptr_t region = 0) noexcept {
    note_free_impl(group, protected_address, 0, region);
  }

  void note_free(std::uint32_t group, std::uintptr_t protected_address,
                 std::size_t bytes, std::uintptr_t region) noexcept {
    note_free_impl(group, protected_address, bytes, region);
  }

  // Entry compaction/move changes the key used by completion hooks, but does
  // not restart or reattribute an already protected-state lifetime.
  void move_entry(std::uintptr_t from, std::uintptr_t to) noexcept {
    if (from == 0 || to == 0 || from == to) return;
    try {
      std::lock_guard<std::mutex> lock(lifetime_mutex_);
      auto source = protected_lifetimes_.find(from);
      if (source == protected_lifetimes_.end()) return;
      auto destination = protected_lifetimes_.find(to);
      if (destination == protected_lifetimes_.end()) {
        protected_lifetimes_.emplace(to, source->second);
      } else if (source->second.started_ns < destination->second.started_ns) {
        destination->second = source->second;
      }
      // emplace may have rehashed the table and invalidated source.
      protected_lifetimes_.erase(from);
      lifetime_moves_.fetch_add(1, std::memory_order_release);
    } catch (...) {
      // Profiling allocation failure never affects entry movement.
    }
  }

  ProtectionProfileMetrics metrics(std::uint32_t group) {
    if (group >= kGroupCount) return {};
    auto &state = groups_[group];
    std::lock_guard<std::mutex> lock(state.history_mutex);
    advance_history_locked(state, monotonic_now_ns());

    Window aggregate;
    for (std::size_t i = 0; i < state.history_count; ++i)
      add_window(aggregate, state.history[i]);

    ProtectionProfileMetrics result;
    result.demand_reads = aggregate.demand_reads;
    result.demand_writes = aggregate.demand_writes;
    result.fetches = aggregate.fetches;
    result.read_requests = aggregate.read_requests;
    result.demand_read_bytes = aggregate.demand_read_bytes;
    result.remote_read_bytes = aggregate.remote_read_bytes;
    result.clean_evictions = aggregate.clean_evictions;
    result.dirty_evictions = aggregate.dirty_evictions;
    result.invalidations = aggregate.invalidations;
    result.frees = aggregate.frees;
    result.completed_protected_lifetimes = aggregate.lifetime_samples;
    result.mean_protected_lifetime_ns =
        aggregate.lifetime_samples == 0
            ? 0
            : aggregate.lifetime_sum_ns / aggregate.lifetime_samples;
    result.remote_demand_byte_ratio_ppm =
        ratio_ppm(aggregate.remote_read_bytes, aggregate.demand_read_bytes);
    result.split_extra_requests_ppm = ratio_ppm(
        multiply_saturated(aggregate.read_requests, ec_geometry::kData - 1),
        aggregate.demand_reads);
    result.complete_windows = state.history_count;
    return result;
  }

  // EC uses the source block. Only share its evidence with replication
  // when the entry names that same Region, including the aggregate key 0.
  ProtectionPredicates eviction_predicates(
      std::uint32_t group, std::size_t bytes, std::uintptr_t block_region,
      std::uintptr_t entry_region, bool rep_slack, bool fine_available,
      bool &replica_wanted) {
    const auto source =
        predicates(group, bytes, block_region, rep_slack, fine_available);
    const auto replica = !rep_slack || entry_region == block_region
        ? source
        : predicates(group, bytes, entry_region, rep_slack, fine_available);
    replica_wanted = choose_protection(replica).method ==
                     ProtectionMethod::Replication;
    return source;
  }

  // Regional predicates are selected only if eligible Regions in the same
  // route class and size bucket currently make different choose_protection()
  // decisions. A zero region requests the unchanged class aggregate.
  ProtectionPredicates predicates(std::uint32_t group, std::size_t bytes,
                                  std::uintptr_t region = 0,
                                  bool rep_slack = false,
                                  bool fine_available = true) {
    if (group >= kGroupCount) return {};
    auto &group_state = groups_[group];
    const auto now = monotonic_now_ns();
    refresh_predicates(group_state, now);
    auto aggregate = unpack_predicates(
        group_state.published_predicate_bits.load(std::memory_order_relaxed));
    aggregate.large_object = bytes > 4096;
    aggregate.replication_budget_slack = rep_slack;
    const auto fallback = [&] {
      // A class can start seeing lifecycle events long after its first
      // snapshot. Use actual events, never a prior region's class or an
      // extrapolation from a short observation interval.
      if (!aggregate.frequent_lifecycle)
        aggregate.frequent_lifecycle = confirm_open_window(group_state);
      return aggregate;
    };
    if (region == 0) return fallback();

    const auto bucket = size_bucket(bytes);
    auto *specific = region_state_for(group, region, bucket, false);
    if (specific == nullptr) return fallback();

    refresh_conflicts(group, bucket, now);
    const auto context = context_index(aggregate.large_object, rep_slack,
                                       fine_available);
    const auto refinement =
        specific->refinement.load(std::memory_order_acquire);
    if ((refinement & (kFirstContextBit << context)) == 0) return fallback();

    auto result = unpack_predicates(refinement);
    result.large_object = aggregate.large_object;
    result.replication_budget_slack = rep_slack;
    return result;
  }

  // Deterministic boundary hook for unit tests and explicit maintenance.
  void advance_window_for_testing() {
    const auto now = monotonic_now_ns();
    for (auto &state : groups_) {
      std::lock_guard<std::mutex> lock(state.history_mutex);
      advance_one_window_for_testing(state, now);
    }
    std::lock_guard<std::mutex> lock(conflict_mutex_);
    {
      std::shared_lock<std::shared_mutex> map_lock(region_map_mutex_);
      for (const auto &item : region_profiles_) {
        auto &state = *item.second;
        std::lock_guard<std::mutex> history_lock(state.history_mutex);
        advance_one_window_for_testing(state, now);
      }
    }
    for (auto &cache : conflict_cache_)
      cache.last_refresh_ns.store(0, std::memory_order_release);
  }

  std::size_t metadata_bytes() const {
    std::size_t total = sizeof(*this);
    {
      std::shared_lock<std::shared_mutex> lock(region_map_mutex_);
      total += region_profiles_.bucket_count() * sizeof(void *);
      total += region_profiles_.size() *
               (sizeof(RegionProfileKey) + sizeof(std::unique_ptr<RegionState>) +
                sizeof(RegionState));
      for (const auto &bucket : region_buckets_)
        total += bucket.capacity() * sizeof(RegionState *);
    }
    {
      std::lock_guard<std::mutex> lock(lifetime_mutex_);
      total += protected_lifetimes_.bucket_count() * sizeof(void *);
      total += protected_lifetimes_.size() *
               (sizeof(std::uintptr_t) + sizeof(ProtectedLifetime));
    }
    return total;
  }

  void print_stats(std::ostream &out) const {
    std::size_t region_count = 0;
    {
      std::shared_lock<std::shared_mutex> lock(region_map_mutex_);
      region_count = region_profiles_.size();
    }
    std::size_t lifetime_count = 0;
    {
      std::lock_guard<std::mutex> lock(lifetime_mutex_);
      lifetime_count = protected_lifetimes_.size();
    }
    std::size_t conflict_buckets = 0;
    {
      std::lock_guard<std::mutex> lock(conflict_mutex_);
      for (const auto &cache : conflict_cache_) {
        if (cache.last_refresh_ns == 0) continue;
        for (const auto mask : cache.decision_masks) {
          if (std::popcount(mask) > 1) {
            ++conflict_buckets;
            break;
          }
        }
      }
    }
    out << "protection_profiles.region_profiles=" << region_count
        << " tracked_lifetimes=" << lifetime_count
        << " dropped_region_profiles="
        << dropped_region_profiles_.load(std::memory_order_relaxed)
        << " dropped_lifetimes="
        << dropped_lifetimes_.load(std::memory_order_relaxed)
        << " moved_lifetimes=" << lifetime_moves_.load(std::memory_order_relaxed)
        << " conflicting_group_size_buckets=" << conflict_buckets
        << " metadata_bytes=" << metadata_bytes() << '\n';
  }

 private:
  struct Counters {
    std::atomic<std::uint64_t> demand_reads{0};
    std::atomic<std::uint64_t> demand_writes{0};
    std::atomic<std::uint64_t> fetches{0};
    std::atomic<std::uint64_t> read_requests{0};
    std::atomic<std::uint64_t> demand_read_bytes{0};
    std::atomic<std::uint64_t> remote_read_bytes{0};
    std::atomic<std::uint64_t> clean_evictions{0};
    std::atomic<std::uint64_t> dirty_evictions{0};
    std::atomic<std::uint64_t> invalidations{0};
    std::atomic<std::uint64_t> frees{0};
    std::atomic<std::uint64_t> lifetime_sum_ns{0};
    std::atomic<std::uint64_t> lifetime_samples{0};
  };

  struct Window {
    std::uint64_t demand_reads = 0;
    std::uint64_t demand_writes = 0;
    std::uint64_t fetches = 0;
    std::uint64_t read_requests = 0;
    std::uint64_t demand_read_bytes = 0;
    std::uint64_t remote_read_bytes = 0;
    std::uint64_t clean_evictions = 0;
    std::uint64_t dirty_evictions = 0;
    std::uint64_t invalidations = 0;
    std::uint64_t frees = 0;
    std::uint64_t lifetime_sum_ns = 0;
    std::uint64_t lifetime_samples = 0;
  };

  struct GroupState {
    Counters counters;
    std::mutex history_mutex;
    std::array<Window, kHistoryWindows> history{};
    std::size_t history_count = 0;
    std::size_t history_next = 0;
    Window previous_totals{};
    std::uint64_t last_snapshot_ns = 0;
    std::atomic<std::uint64_t> published_snapshot_ns{0};
    std::atomic<std::uint32_t> published_predicate_bits{0};
    bool initialized = false;
  };

  struct RegionProfileKey {
    std::uint32_t group = 0;
    std::uintptr_t region = 0;
    std::uint8_t bucket = 0;
    friend bool operator==(const RegionProfileKey &, const RegionProfileKey &) =
        default;
  };

  struct RegionProfileKeyHash {
    std::size_t operator()(const RegionProfileKey &key) const noexcept {
      std::uint64_t value = static_cast<std::uint64_t>(key.region);
      value ^= static_cast<std::uint64_t>(key.group) * 0x9e3779b97f4a7c15ULL;
      value ^= static_cast<std::uint64_t>(key.bucket) * 0xbf58476d1ce4e5b9ULL;
      value ^= value >> 30;
      value *= 0xbf58476d1ce4e5b9ULL;
      value ^= value >> 27;
      value *= 0x94d049bb133111ebULL;
      value ^= value >> 31;
      return static_cast<std::size_t>(value);
    }
  };

  // Publish evidence and its eight applicable decision contexts in one
  // word. A reader racing a refresh always sees a complete Region result.
  static constexpr std::uint32_t kFirstContextBit = 1u << 8;

  struct RegionState {
    RegionState(std::uint32_t route_group, std::uintptr_t region_token,
                std::uint8_t size_bucket, std::uint64_t now)
        : group(route_group), region(region_token), bucket(size_bucket),
          last_snapshot_ns(now) {
      published_snapshot_ns.store(now, std::memory_order_relaxed);
      initialized = true;
    }

    const std::uint32_t group;
    const std::uintptr_t region;
    const std::uint8_t bucket;
    Counters counters;
    std::mutex history_mutex;
    std::array<Window, kHistoryWindows> history{};
    std::size_t history_count = 0;
    std::size_t history_next = 0;
    Window previous_totals{};
    std::uint64_t last_snapshot_ns = 0;
    std::atomic<std::uint64_t> published_snapshot_ns{0};
    std::atomic<std::uint32_t> published_predicate_bits{0};
    std::atomic<bool> published_evidence{false};
    std::atomic<std::uint32_t> refinement{0};
    bool initialized = false;
  };

  struct ConflictCache {
    std::atomic<std::uint64_t> last_refresh_ns{0};
    std::array<std::uint64_t, 8> decision_masks{};
  };

  struct ProtectedLifetime {
    std::uint32_t group = 0;
    std::uintptr_t region = 0;
    std::uint8_t bucket = 0;
    std::uint64_t started_ns = 0;
  };

  // libfibre creates workers with PTHREAD_STACK_MIN. Keep static TLS small
  // by storing ownership once and comparing the immutable keys in RegionState.
  struct LocalRegionCache {
    const ProtectionProfiles *owner = nullptr;
    std::uint64_t instance = 0;
    std::array<RegionState *, 32> entries{};
    RegionProfileKey last_frozen_miss{};
  };
  static_assert(sizeof(LocalRegionCache) <= 512);

  static std::uint64_t next_instance_id() noexcept {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
  }

  static std::uint64_t monotonic_now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  static std::uint8_t size_bucket(std::size_t bytes) noexcept {
    if (bytes == 0) return 0;
    const auto width = std::bit_width(static_cast<std::uint64_t>(bytes));
    return static_cast<std::uint8_t>(std::min<std::size_t>(width, 63));
  }

  static std::size_t bucket_index(std::uint32_t group,
                                  std::uint8_t bucket) noexcept {
    return static_cast<std::size_t>(group) * kSizeBucketCount + bucket;
  }

  static std::uint8_t context_index(bool large, bool rep_slack,
                                    bool fine_available) noexcept {
    return static_cast<std::uint8_t>((large ? 1u : 0u) |
                                     (rep_slack ? 2u : 0u) |
                                     (fine_available ? 4u : 0u));
  }

  static std::uint64_t add_saturated(std::uint64_t lhs,
                                     std::uint64_t rhs) noexcept {
    return rhs > std::numeric_limits<std::uint64_t>::max() - lhs
               ? std::numeric_limits<std::uint64_t>::max()
               : lhs + rhs;
  }

  static std::uint64_t multiply_saturated(std::uint64_t lhs,
                                          std::uint64_t rhs) noexcept {
    return rhs != 0 && lhs > std::numeric_limits<std::uint64_t>::max() / rhs
               ? std::numeric_limits<std::uint64_t>::max()
               : lhs * rhs;
  }

  static std::uint64_t ratio_ppm(std::uint64_t numerator,
                                 std::uint64_t denominator) noexcept {
    if (denominator == 0) return 0;
#if defined(__SIZEOF_INT128__)
    const auto value =
        (static_cast<unsigned __int128>(numerator) * 1'000'000) / denominator;
    return value > std::numeric_limits<std::uint64_t>::max()
               ? std::numeric_limits<std::uint64_t>::max()
               : static_cast<std::uint64_t>(value);
#else
    if (numerator > std::numeric_limits<std::uint64_t>::max() / 1'000'000)
      return std::numeric_limits<std::uint64_t>::max();
    return numerator * 1'000'000 / denominator;
#endif
  }

  static bool rate_at_least(std::uint64_t events, std::uint64_t duration_ns,
                            std::uint64_t events_per_second) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<unsigned __int128>(events) * 1'000'000'000 >=
           static_cast<unsigned __int128>(duration_ns) * events_per_second;
#else
    return duration_ns != 0 &&
           events >= duration_ns / 1'000'000'000 * events_per_second;
#endif
  }

  static std::uint64_t mix_address(std::uintptr_t address) noexcept {
    std::uint64_t value = static_cast<std::uint64_t>(address);
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
  }

  static bool sample_address(std::uintptr_t address) noexcept {
    return address != 0 &&
           (mix_address(address) & ((std::uint64_t{1} <<
                                      kLifetimeSampleShift) - 1)) == 0;
  }

  Counters *get(std::uint32_t group) noexcept {
    return group < kGroupCount ? &groups_[group].counters : nullptr;
  }

  RegionState *region_state_for(std::uint32_t group, std::uintptr_t region,
                                std::uint8_t bucket, bool create = true) noexcept {
    if (group >= kGroupCount || region == 0) return nullptr;
    const RegionProfileKey key{group, region, bucket};
    // RegionState addresses are stable until this instance is destroyed.
    // Only a frozen directory can cache a miss. While the directory is
    // growing, the next event may create a previously missing Region.
    thread_local LocalRegionCache cache;
    if (cache.owner != this || cache.instance != instance_id_) {
      cache.entries.fill(nullptr);
      cache.last_frozen_miss = {};
      cache.owner = this;
      cache.instance = instance_id_;
    }
    if (cache.last_frozen_miss == key) {
      if (create)
        dropped_region_profiles_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    auto &slot = cache.entries[RegionProfileKeyHash{}(key) % cache.entries.size()];
    if (slot && slot->region == region && slot->group == group &&
        slot->bucket == bucket)
      return slot;

    // Once the last slot and its bucket are published, no more insertions
    // or rehashes are possible. Only the profile contents continue to change.
    // A miss still contributes to the group counters and falls back to them.
    if (region_directory_frozen_.load(std::memory_order_acquire)) {
      const auto &directory = region_profiles_;
      const auto it = directory.find(key);
      if (it != directory.end()) {
        slot = it->second.get();
        return slot;
      }
      cache.last_frozen_miss = key;
      if (create)
        dropped_region_profiles_.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }

    RegionState *state = nullptr;
    {
      std::shared_lock<std::shared_mutex> lock(region_map_mutex_);
      const auto it = region_profiles_.find(key);
      if (it != region_profiles_.end()) state = it->second.get();
    }
    if (state == nullptr && create) {
      try {
        std::unique_lock<std::shared_mutex> lock(region_map_mutex_);
        const auto it = region_profiles_.find(key);
        if (it != region_profiles_.end()) {
          state = it->second.get();
        } else if (region_profiles_.size() < kMaxRegionProfiles) {
          auto created = std::make_unique<RegionState>(
              group, region, bucket, monotonic_now_ns());
          state = created.get();
          const auto added = region_profiles_.emplace(key, std::move(created));
          try {
            region_buckets_[bucket_index(group, bucket)].push_back(state);
          } catch (...) {
            // No reader can see this new key until both indexes agree.
            region_profiles_.erase(added.first);
            throw;
          }
          if (region_profiles_.size() == kMaxRegionProfiles)
            region_directory_frozen_.store(true, std::memory_order_release);
        } else {
          dropped_region_profiles_.fetch_add(1, std::memory_order_relaxed);
        }
      } catch (...) {
        dropped_region_profiles_.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
    }
    if (state != nullptr) slot = state;
    return state;
  }

  template <typename Update>
  void update_counters(std::uint32_t group, std::uintptr_t region,
                       std::uint8_t bucket, Update update) noexcept {
    if (auto *counters = get(group)) update(*counters);
    if (region == 0) return;
    if (auto *state = region_state_for(group, region, bucket)) {
      update(state->counters);
    }
  }

  void begin_protected_lifetime(std::uint32_t group, std::uintptr_t address,
                                std::uintptr_t region,
                                std::uint8_t bucket) noexcept {
    if (!sample_address(address)) return;
    try {
      std::lock_guard<std::mutex> lock(lifetime_mutex_);
      if (protected_lifetimes_.size() >= kMaxTrackedLifetimeSamples &&
          protected_lifetimes_.find(address) == protected_lifetimes_.end()) {
        dropped_lifetimes_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      protected_lifetimes_.try_emplace(
          address, ProtectedLifetime{group, region, bucket, monotonic_now_ns()});
    } catch (...) {
      // Profiling allocation failure must never affect eviction correctness.
    }
  }

  std::optional<ProtectedLifetime> take_protected_lifetime(
      std::uintptr_t address) noexcept {
    if (address == 0) return std::nullopt;
    // A sampled lifetime can move to an unsampled address. After the
    // first move, always consult the table, even for an unsampled key.
    if (!sample_address(address) &&
        lifetime_moves_.load(std::memory_order_acquire) == 0)
      return std::nullopt;
    try {
      std::lock_guard<std::mutex> lock(lifetime_mutex_);
      const auto it = protected_lifetimes_.find(address);
      if (it == protected_lifetimes_.end()) return std::nullopt;
      const auto lifetime = it->second;
      protected_lifetimes_.erase(it);
      return lifetime;
    } catch (...) {
      return std::nullopt;
    }
  }

  void finish_protected_lifetime(const ProtectedLifetime &lifetime,
                                 bool invalidated, bool freed) noexcept {
    if (lifetime.group >= kGroupCount) return;
    const auto now = monotonic_now_ns();
    const auto elapsed = now >= lifetime.started_ns ? now - lifetime.started_ns : 0;
    update_counters(lifetime.group, lifetime.region, lifetime.bucket,
                    [&](Counters &counters) {
      if (invalidated)
        counters.invalidations.fetch_add(1, std::memory_order_relaxed);
      if (freed) counters.frees.fetch_add(1, std::memory_order_relaxed);
      counters.lifetime_sum_ns.fetch_add(elapsed, std::memory_order_relaxed);
      counters.lifetime_samples.fetch_add(1, std::memory_order_relaxed);
    });
  }

  void note_invalidation_impl(std::uint32_t group, std::uintptr_t address,
                              std::size_t bytes,
                              std::uintptr_t region) noexcept {
    if (const auto lifetime = take_protected_lifetime(address)) {
      finish_protected_lifetime(*lifetime, true, false);
      return;
    }
    if (group >= kGroupCount) return;
    update_counters(group, region, size_bucket(bytes),
                    [](Counters &counters) {
      counters.invalidations.fetch_add(1, std::memory_order_relaxed);
    });
  }

  void note_free_impl(std::uint32_t group, std::uintptr_t address,
                      std::size_t bytes, std::uintptr_t region) noexcept {
    if (const auto lifetime = take_protected_lifetime(address)) {
      finish_protected_lifetime(*lifetime, false, true);
      return;
    }
    if (group >= kGroupCount) return;
    update_counters(group, region, size_bucket(bytes), [](Counters &counters) {
      counters.frees.fetch_add(1, std::memory_order_relaxed);
    });
  }

  static Window snapshot(const Counters &counters) noexcept {
    return {
        .demand_reads = counters.demand_reads.load(std::memory_order_relaxed),
        .demand_writes = counters.demand_writes.load(std::memory_order_relaxed),
        .fetches = counters.fetches.load(std::memory_order_relaxed),
        .read_requests = counters.read_requests.load(std::memory_order_relaxed),
        .demand_read_bytes =
            counters.demand_read_bytes.load(std::memory_order_relaxed),
        .remote_read_bytes =
            counters.remote_read_bytes.load(std::memory_order_relaxed),
        .clean_evictions =
            counters.clean_evictions.load(std::memory_order_relaxed),
        .dirty_evictions =
            counters.dirty_evictions.load(std::memory_order_relaxed),
        .invalidations = counters.invalidations.load(std::memory_order_relaxed),
        .frees = counters.frees.load(std::memory_order_relaxed),
        .lifetime_sum_ns =
            counters.lifetime_sum_ns.load(std::memory_order_relaxed),
        .lifetime_samples =
            counters.lifetime_samples.load(std::memory_order_relaxed),
    };
  }

  static std::uint64_t difference(std::uint64_t current,
                                  std::uint64_t previous) noexcept {
    return current >= previous ? current - previous : current;
  }

  static Window difference(const Window &current,
                           const Window &previous) noexcept {
    return {
        .demand_reads = difference(current.demand_reads, previous.demand_reads),
        .demand_writes =
            difference(current.demand_writes, previous.demand_writes),
        .fetches = difference(current.fetches, previous.fetches),
        .read_requests = difference(current.read_requests, previous.read_requests),
        .demand_read_bytes =
            difference(current.demand_read_bytes, previous.demand_read_bytes),
        .remote_read_bytes =
            difference(current.remote_read_bytes, previous.remote_read_bytes),
        .clean_evictions =
            difference(current.clean_evictions, previous.clean_evictions),
        .dirty_evictions =
            difference(current.dirty_evictions, previous.dirty_evictions),
        .invalidations = difference(current.invalidations, previous.invalidations),
        .frees = difference(current.frees, previous.frees),
        .lifetime_sum_ns =
            difference(current.lifetime_sum_ns, previous.lifetime_sum_ns),
        .lifetime_samples =
            difference(current.lifetime_samples, previous.lifetime_samples),
    };
  }

  static void add_window(Window &destination, const Window &source) noexcept {
    destination.demand_reads = add_saturated(destination.demand_reads,
                                             source.demand_reads);
    destination.demand_writes = add_saturated(destination.demand_writes,
                                              source.demand_writes);
    destination.fetches = add_saturated(destination.fetches, source.fetches);
    destination.read_requests =
        add_saturated(destination.read_requests, source.read_requests);
    destination.demand_read_bytes =
        add_saturated(destination.demand_read_bytes, source.demand_read_bytes);
    destination.remote_read_bytes =
        add_saturated(destination.remote_read_bytes, source.remote_read_bytes);
    destination.clean_evictions =
        add_saturated(destination.clean_evictions, source.clean_evictions);
    destination.dirty_evictions =
        add_saturated(destination.dirty_evictions, source.dirty_evictions);
    destination.invalidations =
        add_saturated(destination.invalidations, source.invalidations);
    destination.frees = add_saturated(destination.frees, source.frees);
    destination.lifetime_sum_ns =
        add_saturated(destination.lifetime_sum_ns, source.lifetime_sum_ns);
    destination.lifetime_samples =
        add_saturated(destination.lifetime_samples, source.lifetime_samples);
  }

  template <typename State>
  static void push_window(State &state, const Window &window) noexcept {
    state.history[state.history_next] = window;
    state.history_next = (state.history_next + 1) % kHistoryWindows;
    state.history_count = std::min(state.history_count + 1, kHistoryWindows);
  }

  static std::uint64_t lifecycle_events(const Window &window) noexcept {
    return add_saturated(add_saturated(window.fetches, window.dirty_evictions),
                         window.frees);
  }

  static constexpr std::uint64_t kMinEvidenceEvents = 8;
  static constexpr std::uint64_t kFrequentLifecyclePerSecond = 4;
  static constexpr std::uint32_t kFrequentBit = 1u << 1;

  // Confirm the same rate as the next completed snapshot only when the
  // open window ALONE already covers the entire upcoming history horizon.
  // Even if all historical events were zero and the rest of the interval
  // were idle, these events meet the unchanged count and rate thresholds.
  // A delayed refresh spanning several intervals cannot be used here.
  static bool confirm_open_window(GroupState &state) noexcept {
    std::unique_lock lock(state.history_mutex, std::try_to_lock);
    if (!lock || !state.initialized) return false;
    const auto bits =
        state.published_predicate_bits.load(std::memory_order_relaxed);
    if (bits & kFrequentBit) return true;
    const auto &c = state.counters;
    const auto &old = state.previous_totals;
    const auto events = add_saturated(
        add_saturated(difference(c.fetches.load(std::memory_order_relaxed),
                                 old.fetches),
                      difference(c.dirty_evictions.load(std::memory_order_relaxed),
                                 old.dirty_evictions)),
        difference(c.frees.load(std::memory_order_relaxed), old.frees));
    const auto horizon =
        std::min(kHistoryWindows, state.history_count + 1) * kProfileWindowNs;
    if (events < kMinEvidenceEvents ||
        !rate_at_least(events, horizon, kFrequentLifecyclePerSecond))
      return false;
    const auto end = monotonic_now_ns();
    if (end < state.last_snapshot_ns ||
        end - state.last_snapshot_ns >= kProfileWindowNs)
      return false;
    // The next normal refresh replaces this bit. Do not move a snapshot
    // boundary, consume an event, or change any other predicate.
    state.published_predicate_bits.store(bits | kFrequentBit,
                                         std::memory_order_release);
    return true;
  }

  static bool has_policy_evidence(const Window &aggregate) noexcept {
    return lifecycle_events(aggregate) >= 8 ||
           add_saturated(aggregate.demand_reads, aggregate.demand_writes) >= 8 ||
           aggregate.lifetime_samples >= 2;
  }

  static std::uint32_t calculate_predicate_bits(
      const Window *history, std::size_t history_count,
      std::size_t history_next) noexcept {
    Window aggregate;
    for (std::size_t i = 0; i < history_count; ++i)
      add_window(aggregate, history[i]);

    constexpr std::uint64_t kTransientDirtyPpm = 500'000;
    constexpr std::uint64_t kShortProtectedLifetimeNs = 5'000'000'000ULL;
    constexpr std::uint64_t kLongProtectedLifetimeNs = 60'000'000'000ULL;
    constexpr std::uint64_t kStableColdMaxDemandRefsPerWindow = 32;
    constexpr std::uint64_t kLowSplitExtraRequestsPpm = 250'000;
    constexpr std::size_t kStableColdWindows = 3;

    const auto evictions = add_saturated(aggregate.clean_evictions,
                                         aggregate.dirty_evictions);
    const auto lifecycle = lifecycle_events(aggregate);
    const auto duration_ns =
        static_cast<std::uint64_t>(history_count) * kProfileWindowNs;
    const auto mean_lifetime = aggregate.lifetime_samples == 0
                                   ? 0
                                   : aggregate.lifetime_sum_ns /
                                         aggregate.lifetime_samples;
    const bool transient =
        (evictions >= kMinEvidenceEvents &&
         ratio_ppm(aggregate.dirty_evictions, evictions) >=
             kTransientDirtyPpm) ||
        (aggregate.lifetime_samples >= 2 &&
         mean_lifetime <= kShortProtectedLifetimeNs);
    const bool frequent =
        lifecycle >= kMinEvidenceEvents && duration_ns != 0 &&
        rate_at_least(lifecycle, duration_ns, kFrequentLifecyclePerSecond);

    bool stable_quiet = history_count >= kStableColdWindows;
    if (stable_quiet) {
      for (std::size_t age = 0; age < kStableColdWindows; ++age) {
        const auto index =
            (history_next + kHistoryWindows - 1 - age) % kHistoryWindows;
        const auto &window = history[index];
        if (add_saturated(window.demand_reads, window.demand_writes) >
            kStableColdMaxDemandRefsPerWindow) {
          stable_quiet = false;
          break;
        }
      }
    }
    const bool stable_cold =
        stable_quiet && aggregate.lifetime_samples >= 2 &&
        mean_lifetime >= kLongProtectedLifetimeNs;
    const auto split_extra_requests_ppm = ratio_ppm(
        multiply_saturated(aggregate.read_requests, ec_geometry::kData - 1), aggregate.demand_reads);
    const bool low_fanout =
        aggregate.demand_reads >= kMinEvidenceEvents &&
        split_extra_requests_ppm <= kLowSplitExtraRequestsPpm;

    return (transient ? 1u << 0 : 0) | (frequent ? kFrequentBit : 0) |
           (stable_cold ? 1u << 2 : 0) | (low_fanout ? 1u << 3 : 0);
  }

  static std::uint32_t calculate_predicate_bits(
      const GroupState &state) noexcept {
    return calculate_predicate_bits(state.history.data(), state.history_count,
                                    state.history_next);
  }

  static std::uint32_t calculate_predicate_bits(
      const RegionState &state) noexcept {
    return calculate_predicate_bits(state.history.data(), state.history_count,
                                    state.history_next);
  }

  static Window aggregate_history(const GroupState &state) noexcept {
    Window aggregate;
    for (std::size_t i = 0; i < state.history_count; ++i)
      add_window(aggregate, state.history[i]);
    return aggregate;
  }

  static Window aggregate_history(const RegionState &state) noexcept {
    Window aggregate;
    for (std::size_t i = 0; i < state.history_count; ++i)
      add_window(aggregate, state.history[i]);
    return aggregate;
  }

  static ProtectionPredicates unpack_predicates(std::uint32_t bits) noexcept {
    return {
        .transient = (bits & (1u << 0)) != 0,
        .frequent_lifecycle = (bits & kFrequentBit) != 0,
        .stable_cold = (bits & (1u << 2)) != 0,
        .low_fanout_sensitivity = (bits & (1u << 3)) != 0,
    };
  }

  static ProtectionDecision decision_for(std::uint32_t bits, bool large,
                                         bool rep_slack,
                                         bool fine_available) noexcept {
    auto predicates = unpack_predicates(bits);
    predicates.large_object = large;
    predicates.replication_budget_slack = rep_slack;
    auto decision = choose_protection(predicates);
    if (decision.ec_granularity == EcGranularity::Fine && !fine_available)
      decision.ec_granularity = EcGranularity::CoarsePacked;
    // Scan profitability is attached to an individual eviction, not a stable
    // Region distinction, so it does not create refinement by itself.
    decision.use_batched_region_scan = false;
    return decision;
  }

  static std::uint8_t decision_key(const ProtectionDecision &decision) noexcept {
    return static_cast<std::uint8_t>(
        (static_cast<std::uint8_t>(decision.method) << 3) |
        (static_cast<std::uint8_t>(decision.ec_granularity) << 1) |
        static_cast<std::uint8_t>(decision.object_layout));
  }

  static void advance_one_window_for_testing(GroupState &state,
                                             std::uint64_t now) noexcept {
    const auto current = snapshot(state.counters);
    if (!state.initialized) {
      state.previous_totals = current;
      state.initialized = true;
    } else {
      push_window(state, difference(current, state.previous_totals));
      state.previous_totals = current;
    }
    state.last_snapshot_ns = now;
    state.published_predicate_bits.store(calculate_predicate_bits(state),
                                         std::memory_order_relaxed);
    state.published_snapshot_ns.store(now, std::memory_order_release);
  }

  static void advance_one_window_for_testing(RegionState &state,
                                             std::uint64_t now) noexcept {
    const auto current = snapshot(state.counters);
    if (!state.initialized) {
      state.previous_totals = current;
      state.initialized = true;
    } else {
      push_window(state, difference(current, state.previous_totals));
      state.previous_totals = current;
    }
    state.last_snapshot_ns = now;
    const auto aggregate = aggregate_history(state);
    state.published_predicate_bits.store(calculate_predicate_bits(state),
                                         std::memory_order_relaxed);
    state.published_evidence.store(has_policy_evidence(aggregate),
                                   std::memory_order_relaxed);
    state.published_snapshot_ns.store(now, std::memory_order_release);
  }

  static void advance_history_locked(GroupState &state,
                                    std::uint64_t now_ns) noexcept {
    const auto current = snapshot(state.counters);
    if (!state.initialized) {
      state.previous_totals = current;
      state.last_snapshot_ns = now_ns;
      state.initialized = true;
      return;
    }
    if (now_ns < state.last_snapshot_ns ||
        now_ns - state.last_snapshot_ns < kProfileWindowNs)
      return;

    const auto elapsed_windows =
        (now_ns - state.last_snapshot_ns) / kProfileWindowNs;
    const auto delta = difference(current, state.previous_totals);
    state.previous_totals = current;
    state.last_snapshot_ns += elapsed_windows * kProfileWindowNs;
    const auto empty_windows = std::min<std::uint64_t>(
        elapsed_windows - 1, kHistoryWindows - 1);
    if (elapsed_windows >= kHistoryWindows) {
      state.history_count = 0;
      state.history_next = 0;
    }
    for (std::uint64_t i = 0; i < empty_windows; ++i)
      push_window(state, Window{});
    push_window(state, delta);
    state.published_predicate_bits.store(calculate_predicate_bits(state),
                                         std::memory_order_relaxed);
    state.published_snapshot_ns.store(state.last_snapshot_ns,
                                      std::memory_order_release);
  }

  static void advance_region_history_locked(RegionState &state,
                                           std::uint64_t now_ns) noexcept {
    const auto current = snapshot(state.counters);
    if (!state.initialized) {
      state.previous_totals = current;
      state.last_snapshot_ns = now_ns;
      state.initialized = true;
      return;
    }
    if (now_ns < state.last_snapshot_ns ||
        now_ns - state.last_snapshot_ns < kProfileWindowNs)
      return;

    const auto elapsed_windows =
        (now_ns - state.last_snapshot_ns) / kProfileWindowNs;
    const auto delta = difference(current, state.previous_totals);
    state.previous_totals = current;
    state.last_snapshot_ns += elapsed_windows * kProfileWindowNs;
    const auto empty_windows = std::min<std::uint64_t>(
        elapsed_windows - 1, kHistoryWindows - 1);
    if (elapsed_windows >= kHistoryWindows) {
      state.history_count = 0;
      state.history_next = 0;
    }
    for (std::uint64_t i = 0; i < empty_windows; ++i)
      push_window(state, Window{});
    push_window(state, delta);
    const auto aggregate = aggregate_history(state);
    state.published_predicate_bits.store(calculate_predicate_bits(state),
                                         std::memory_order_relaxed);
    state.published_evidence.store(has_policy_evidence(aggregate),
                                   std::memory_order_relaxed);
    state.published_snapshot_ns.store(state.last_snapshot_ns,
                                      std::memory_order_release);
  }

  static void refresh_predicates(GroupState &state, std::uint64_t now) noexcept {
    const auto published =
        state.published_snapshot_ns.load(std::memory_order_relaxed);
    if (now < published || now - published < kProfileWindowNs) return;
    std::unique_lock<std::mutex> lock(state.history_mutex, std::try_to_lock);
    if (lock.owns_lock()) advance_history_locked(state, now);
  }

  void refresh_conflicts(std::uint32_t group, std::uint8_t bucket,
                         std::uint64_t now) {
    auto &cache = conflict_cache_[bucket_index(group, bucket)];
    const auto fresh = [&] {
      const auto last = cache.last_refresh_ns.load(std::memory_order_acquire);
      return last != 0 && (now <= last || now - last < kProfileWindowNs);
    };
    if (fresh()) return;
    std::lock_guard<std::mutex> cache_lock(conflict_mutex_);
    if (fresh()) return;

    std::array<std::uint64_t, 8> decision_masks{};
    {
      std::shared_lock<std::shared_mutex> map_lock(region_map_mutex_);
      for (auto *state : region_buckets_[bucket_index(group, bucket)]) {
        std::lock_guard<std::mutex> history_lock(state->history_mutex);
        advance_region_history_locked(*state, now);
        if (!state->published_evidence.load(std::memory_order_relaxed))
          continue;
        const auto bits = state->published_predicate_bits.load(
            std::memory_order_relaxed);
        for (std::uint8_t context = 0; context < 8; ++context) {
          const bool large = (context & 1u) != 0;
          const bool rep_slack = (context & 2u) != 0;
          const bool fine_available = (context & 4u) != 0;
          const auto decision =
              decision_for(bits, large, rep_slack, fine_available);
          decision_masks[context] |= std::uint64_t{1} << decision_key(decision);
        }
      }
      std::uint32_t contexts = 0;
      for (std::size_t i = 0; i < decision_masks.size(); ++i)
        if (std::popcount(decision_masks[i]) > 1)
          contexts |= kFirstContextBit << i;
      for (auto *state : region_buckets_[bucket_index(group, bucket)]) {
        const auto bits = state->published_evidence.load(std::memory_order_relaxed)
            ? contexts | state->published_predicate_bits.load(std::memory_order_relaxed)
            : 0u;
        state->refinement.store(bits, std::memory_order_release);
      }
    }
    cache.decision_masks = decision_masks;
    cache.last_refresh_ns.store(now, std::memory_order_release);
  }

  // Append-only for this instance. A future erase or reset would require
  // synchronizing with readers that observed a frozen directory.
  std::atomic<bool> region_directory_frozen_{false};
  mutable std::shared_mutex region_map_mutex_;
  std::unordered_map<RegionProfileKey, std::unique_ptr<RegionState>,
                     RegionProfileKeyHash>
      region_profiles_;
  std::array<std::vector<RegionState *>, kGroupCount * kSizeBucketCount>
      region_buckets_{};
  std::array<GroupState, kGroupCount> groups_{};
  std::array<ConflictCache, kGroupCount * kSizeBucketCount> conflict_cache_{};
  mutable std::mutex conflict_mutex_;
  mutable std::mutex lifetime_mutex_;
  std::unordered_map<std::uintptr_t, ProtectedLifetime> protected_lifetimes_;
  const std::uint64_t instance_id_;
  ::starfish::profile::ShardedDiagnosticCounter dropped_region_profiles_{};
  std::atomic<std::uint64_t> dropped_lifetimes_{0};
  std::atomic<std::uint64_t> lifetime_moves_{0};
};

}  // namespace starfish::cache::design2::behavior_group
