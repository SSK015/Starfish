#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "mm/placement/workload_backup_budget.hpp"

#if __has_include(<infiniband/verbs.h>)
#include "transport/rdma/config.hpp"
#endif

namespace {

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
};

int run() {
  using starfish::cache::design1::BackupBudgetSource;
  using starfish::cache::design1::ObservedWorkloadFootprint;
  using starfish::cache::design1::resolve_backup_budget;
  using starfish::cache::design1::workload_percentage_budget;

  Checks checks;
#if __has_include(<infiniband/verbs.h>)
  const starfish::rdma::Configure defaults;
  checks.check(defaults.exclusive_cache && defaults.enable_selective_backup &&
                   defaults.remote_backup_mode == "ranked" &&
                   defaults.remote_backup_budget_pct == 10 &&
                   defaults.workload_memory_bytes == 0,
               "default policy is ranked with observed 10 percent budget");
#endif

  auto off = resolve_backup_budget(true, false, 4096, 1024, 10, 0);
  checks.check(off.source == BackupBudgetSource::Disabled && off.cap_bytes == 0,
               "explicit disable beats byte and percentage settings");
  off = resolve_backup_budget(true, true, 4096, 0, 0, 0);
  checks.check(off.source == BackupBudgetSource::Disabled,
               "zero percentage closes the zero-byte percentage mode");
  auto absolute = resolve_backup_budget(true, true, 4096, 1024, 0, 0);
  checks.check(absolute.source == BackupBudgetSource::AbsoluteBytes &&
                   absolute.cap_bytes == 1024,
               "legacy absolute byte override wins over zero percentage");
  auto explicit_t =
      resolve_backup_budget(true, true, 4096, 0, 10, 10'000);
  checks.check(explicit_t.source ==
                       BackupBudgetSource::ExplicitWorkloadPercentage &&
                   explicit_t.cap_bytes == 1000,
               "explicit workload T produces a fixed percentage budget");
  auto observed = resolve_backup_budget(true, true, 4096, 0, 10, 0);
  checks.check(observed.source ==
                       BackupBudgetSource::ObservedWorkloadPercentage &&
                   observed.cap_bytes == 4096,
               "missing T uses a dynamic estimate capped by remote capacity");
  checks.check(workload_percentage_budget(
                   std::numeric_limits<uint64_t>::max(), 50,
                   std::numeric_limits<uint64_t>::max()) ==
                   std::numeric_limits<uint64_t>::max() / 2,
               "percentage multiplication handles uint64 maximum safely");

  ObservedWorkloadFootprint estimate(1u << 20, 10);
  checks.check(estimate.record_allocation(50) == 5,
               "dynamic budget follows live allocation high water");
  checks.check(estimate.record_deallocation(50) &&
                   estimate.live_bytes() == 0 &&
                   estimate.high_water_bytes() == 50 &&
                   estimate.budget_bytes() == 5,
               "free reduces live bytes but keeps monotone high water budget");
  checks.check(!estimate.record_deallocation(1) &&
                   estimate.live_bytes() == 0,
               "invalid free leaves the estimator unchanged");

  ObservedWorkloadFootprint concurrent(1u << 20, 10);
  constexpr size_t kThreads = 8;
  constexpr uint64_t kObjectBytes = 1024;
  std::atomic<size_t> ready{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (size_t i = 0; i < kThreads; ++i) {
    workers.emplace_back([&] {
      concurrent.record_allocation(kObjectBytes);
      ready.fetch_add(1, std::memory_order_release);
      while (ready.load(std::memory_order_acquire) != kThreads)
        std::this_thread::yield();
      concurrent.record_deallocation(kObjectBytes);
    });
  }
  for (auto &worker : workers) worker.join();
  checks.check(concurrent.live_bytes() == 0 &&
                   concurrent.high_water_bytes() == kThreads * kObjectBytes &&
                   concurrent.budget_bytes() ==
                       (kThreads * kObjectBytes * 10) / 100,
               "cross-thread allocation and free preserve live high water");


  std::printf("WORKLOAD_BACKUP_BUDGET checks=%d failures=%d\n", checks.count,
              checks.failures);
  return checks.failures == 0 ? 0 : 1;
}

}  // namespace

int main() {
  return run();
}
