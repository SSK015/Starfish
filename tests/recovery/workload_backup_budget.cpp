#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "mm/allocator/evacuation_window.hpp"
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

void check_evacuation_window(Checks &checks) {
  using Window = starfish::allocator::EvacuationWindow;
  constexpr Window::Percentages pct{20, 80, 10};
  constexpr int64_t region = 256 * 1024;
  constexpr int64_t heap = 16'383 * region;
  constexpr int64_t low = heap / 5;
  constexpr int64_t streaming = (16'383 - 13'107) * region;
  constexpr Window global{low, low, heap * 4 / 5, heap / 10};
  checks.check(global.should_start() && !global.need_evacuate(false) &&
                   global.need_evacuate(true),
               "whole-heap thresholds retain strict allocation wakeup");
  auto pressure = [&](int64_t available, int64_t resident_holes = 0) {
    return Window::streaming(available, resident_holes, 16'383, 13'107,
                             region, pct);
  };
  const auto full = pressure(streaming);
  checks.check(streaming < low && !full.should_start() && full.high_ready() &&
                   full.need_evacuate(true),
               "fully available Streaming sleeps even below global low");
  checks.check(full.low == streaming / 5 && full.high == streaming * 4 / 5 &&
                   full.release == streaming / 10,
               "configured percentages apply to physically reachable supply");
  checks.check(!pressure(full.low + 1).should_start() &&
                   pressure(full.low).need_evacuate(false) &&
                   pressure(full.low).should_start() &&
                   pressure(full.low - 1).should_start(),
               "allocation and background trigger meet exactly at low");
  checks.check(!pressure(full.high - 1).high_ready() &&
                   pressure(full.high).high_ready() &&
                   pressure(full.high + 1).high_ready(),
               "high target is reachable and inclusive");
  checks.check(!pressure(full.release - 1).release_ready() &&
                   pressure(full.release).release_ready(),
               "release target is inclusive");
  const auto partial = Window::streaming(0, 0, 16'383, 10'486, region, pct);
  checks.check(partial.low == (heap - 10'486 * region) / 5 &&
                   partial.low > full.low && partial.low < low,
               "only reserved regions constrain a partially occupied heap");
  checks.check(pressure(full.low + region, region).should_start() &&
                   !pressure(full.low + region + 1, region).should_start(),
               "Resident holes cannot mask Streaming exhaustion");
  checks.check(pressure(-1).available == 0 &&
                   pressure(heap).available == streaming &&
                   pressure(0, region).should_start(),
               "independent supply snapshots cannot wrap or exceed capacity");
  const auto single = Window::streaming(0, 0, 5, 4, region, pct);
  const auto restored = Window::streaming(region, 0, 5, 4, region, pct);
  checks.check(single.should_start() && !single.release_ready() &&
                   !restored.should_start() && restored.high_ready() &&
                   restored.release_ready(),
               "a whole-region allocation and return rearm and clear pressure");
  const auto empty = Window::streaming(0, 0, 5, 5, region, pct);
  checks.check(!empty.should_start() && !empty.release_ready() &&
                   empty.high_ready() && empty.need_evacuate(true),
               "no Streaming space suppresses background work only");
  const auto custom =
      Window::streaming(0, 0, 17, 7, region, Window::Percentages{17, 75, 6});
  checks.check(custom.low == 10 * region * 17 / 100 &&
                   custom.high == 10 * region * 75 / 100 &&
                   custom.release == 10 * region * 6 / 100,
               "non-default watermarks also follow the original configuration");
}

int run() {
  using starfish::cache::design1::BackupBudgetSource;
  using starfish::cache::design1::ObservedWorkloadFootprint;
  using starfish::cache::design1::resolve_backup_budget;
  using starfish::cache::design1::workload_percentage_budget;

  Checks checks;
  check_evacuation_window(checks);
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
