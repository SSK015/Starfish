#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace starfish::cache::design1 {

enum class BackupBudgetSource : uint8_t {
  Disabled,
  AbsoluteBytes,
  ExplicitWorkloadPercentage,
  ObservedWorkloadPercentage,
};

struct BackupBudgetPlan {
  BackupBudgetSource source{BackupBudgetSource::Disabled};
  // Fixed B for the fixed sources; hard remote-capacity ceiling for the
  // observed-workload source.
  uint64_t cap_bytes{0};
};

inline uint64_t workload_percentage_budget(uint64_t workload_bytes,
                                           size_t percentage,
                                           uint64_t remote_capacity_bytes) {
  const uint64_t pct =
      std::min<uint64_t>(100, static_cast<uint64_t>(percentage));
  const uint64_t bytes = static_cast<uint64_t>(
      static_cast<__uint128_t>(workload_bytes) * pct / 100);
  return std::min(bytes, remote_capacity_bytes);
}

// A nonzero byte limit is the legacy absolute override, including when the
// percentage is zero.
inline BackupBudgetPlan resolve_backup_budget(
    bool exclusive_cache, bool selective_backup, uint64_t remote_capacity_bytes,
    uint64_t absolute_budget_bytes, size_t percentage,
    uint64_t explicit_workload_bytes) {
  if (!exclusive_cache || !selective_backup || remote_capacity_bytes == 0)
    return {};
  if (absolute_budget_bytes != 0) {
    const uint64_t bytes =
        std::min(absolute_budget_bytes, remote_capacity_bytes);
    return bytes == 0
               ? BackupBudgetPlan{}
               : BackupBudgetPlan{BackupBudgetSource::AbsoluteBytes, bytes};
  }
  if (percentage == 0) return {};
  if (explicit_workload_bytes != 0) {
    const uint64_t bytes = workload_percentage_budget(
        explicit_workload_bytes, percentage, remote_capacity_bytes);
    return bytes == 0
               ? BackupBudgetPlan{}
               : BackupBudgetPlan{
                     BackupBudgetSource::ExplicitWorkloadPercentage, bytes};
  }
  return {BackupBudgetSource::ObservedWorkloadPercentage,
          remote_capacity_bytes};
}

// Tracks live FarObjectEntry allocation footprints. It is updated only at
// allocation/deallocation lifecycle events; fetches and ordinary accesses do
// not touch it.
class ObservedWorkloadFootprint {
  const uint64_t cap_bytes_;
  const size_t percentage_;
  std::atomic<uint64_t> live_bytes_{0};
  std::atomic<uint64_t> high_water_bytes_{0};
  std::atomic<uint64_t> budget_bytes_{0};

 public:
  ObservedWorkloadFootprint(uint64_t cap_bytes, size_t percentage) noexcept
      : cap_bytes_(cap_bytes),
        percentage_(std::min<size_t>(100, percentage)) {}

  uint64_t record_allocation(uint64_t bytes) noexcept {
    uint64_t current = live_bytes_.load(std::memory_order_relaxed);
    uint64_t next;
    do {
      const uint64_t max = UINT64_MAX;
      next = bytes > max - current ? max : current + bytes;
    } while (!live_bytes_.compare_exchange_weak(
        current, next, std::memory_order_acq_rel, std::memory_order_relaxed));

    uint64_t high = high_water_bytes_.load(std::memory_order_relaxed);
    while (high < next &&
           !high_water_bytes_.compare_exchange_weak(
               high, next, std::memory_order_acq_rel,
               std::memory_order_relaxed)) {
    }
    if (high < next) high = next;

    const uint64_t next_budget =
        workload_percentage_budget(high, percentage_, cap_bytes_);
    uint64_t budget = budget_bytes_.load(std::memory_order_relaxed);
    while (budget < next_budget &&
           !budget_bytes_.compare_exchange_weak(
               budget, next_budget, std::memory_order_release,
               std::memory_order_relaxed)) {
    }
    return budget_bytes_.load(std::memory_order_acquire);
  }

  bool record_deallocation(uint64_t bytes) noexcept {
    uint64_t current = live_bytes_.load(std::memory_order_relaxed);
    for (;;) {
      if (current < bytes) return false;
      if (live_bytes_.compare_exchange_weak(
              current, current - bytes, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        return true;
      }
    }
  }

  uint64_t live_bytes() const noexcept {
    return live_bytes_.load(std::memory_order_acquire);
  }
  uint64_t high_water_bytes() const noexcept {
    return high_water_bytes_.load(std::memory_order_acquire);
  }
  uint64_t budget_bytes() const noexcept {
    return budget_bytes_.load(std::memory_order_acquire);
  }
};

}  // namespace starfish::cache::design1
