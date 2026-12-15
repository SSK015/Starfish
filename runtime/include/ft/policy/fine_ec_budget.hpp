#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <limits>
#include <mutex>

namespace starfish::cache::design2 {

// Probe only. An available result never owns a permit. Retrying cannot
// advance the CPU clock or enter the scheduler while holding an entry lock.
struct FineEcProbe {
  enum class State : std::uint8_t { Available, Busy, Debt };
  // A short local spin can cover a finishing encoder's accounting
  // and handoff. Always cap it, even for a preempted or reentrant caller.
  // Actual CPU debt never enters this loop.
  static constexpr std::uint8_t kMaxRetries = 128;

  State state;
  std::uint8_t retries = 0;

  bool available() const { return state == State::Available; }

  template <class Read>
  static FineEcProbe bounded(Read read) {
    FineEcProbe result{read()};
    while (result.state == State::Busy && result.retries < kMaxRetries) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#else
      std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
      ++result.retries;
      result.state = read();
    }
    return result;
  }
};

// Shared 10%-of-application-CPU budget for Fine EC. Admission is a read-only
// check. Encode guards reserve a bounded in-flight set before measuring thread
// CPU time, so concurrent workers cannot all spend a stale allowance.
// A group already staged as Fine waits for its turn and is never rejected;
// later groups see the reservation/debt and select Coarse instead.
class FineEcBudget {
 public:
  using Clock = std::chrono::steady_clock;
  using Duration = std::chrono::nanoseconds;
  static constexpr auto kBurstWindow = std::chrono::milliseconds(20);
  static constexpr auto kResumeCredit = kBurstWindow / 4;

  explicit FineEcBudget(std::size_t application_workers)
      : workers_(std::max<std::size_t>(application_workers, 1)),
        max_concurrent_encoders_(std::max<std::size_t>(1, workers_ / 10)) {}

  bool allows_fine(Clock::time_point now = Clock::now()) const {
    return admission(now) == FineEcProbe::State::Available;
  }

  FineEcProbe probe(Clock::time_point now = Clock::now()) const {
    // Sample time once. Never spend a retry waiting out a debt deadline.
    return FineEcProbe::bounded([this, now] { return admission(now); });
  }

  // Direct accounting hook retained for deterministic budget tests and
  // callers that already have a measured CPU interval.
  void charge(Duration cpu_time, Clock::time_point now = Clock::now()) {
    if (cpu_time <= Duration::zero()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      charge_locked(cpu_time, now);
      publish_admission_locked();
    }
    condition_.notify_all();
  }

  class EncodeCharge {
   public:
    explicit EncodeCharge(FineEcBudget *budget) : budget_(budget) {
      if (!budget_) return;
      budget_->begin_encoding();
      start_ = thread_cpu_time();
    }

    EncodeCharge(const EncodeCharge &) = delete;
    EncodeCharge &operator=(const EncodeCharge &) = delete;

    ~EncodeCharge() {
      if (!budget_) return;
      const auto end = thread_cpu_time();
      const auto cpu_time =
          start_ >= Duration::zero() && end > start_ ? end - start_
                                                     : Duration::zero();
      budget_->finish_encoding(cpu_time);
    }

   private:
    FineEcBudget *budget_;
    Duration start_{};

    static Duration thread_cpu_time() {
      timespec time{};
      if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) != 0)
        return Duration{-1};
      return std::chrono::seconds(time.tv_sec) + Duration(time.tv_nsec);
    }
  };

 private:
  FineEcProbe::State admission(Clock::time_point now) const {
    using State = FineEcProbe::State;
    const auto tick = now.time_since_epoch().count();
    const auto cutoff = blocked_through_.load(std::memory_order_acquire);
    // This is the only granting test, including on the last retry.
    if (tick > cutoff) return State::Available;
    if (cutoff != Clock::duration::max().count()) return State::Debt;
    // The auxiliary value can only decide whether to pause. A racing
    // publication can never grant a permit through this secondary read.
    return tick > full_cpu_through_.load(std::memory_order_acquire)
               ? State::Busy : State::Debt;
  }

  // Publish one coherent answer to the read-only policy probe. A full set
  // of encoders blocks every time point. Otherwise now must be strictly past
  // the CPU debt and at or beyond the recovery deadline. Actual reservations
  // and CPU charges still take the mutex and use the original clock.
  void publish_admission_locked() {
    const auto minimum = Clock::time_point::min();
    const auto before_resume = resume_after_ == minimum
        ? minimum : resume_after_ - Clock::duration{1};
    const auto cpu = std::max(charged_until_, before_resume);
    const auto cutoff = in_flight_encoders_ >= max_concurrent_encoders_
        ? Clock::time_point::max() : cpu;
    // Preserve the real CPU cutoff behind the full-set sentinel. A
    // saturated CPU clock uses the same sentinel and must never spin.
    if (cutoff == Clock::time_point::max())
      full_cpu_through_.store(cpu.time_since_epoch().count(),
                              std::memory_order_release);
    blocked_through_.store(cutoff.time_since_epoch().count(),
                           std::memory_order_release);
  }

  void begin_encoding() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      const auto now = Clock::now();
      if (in_flight_encoders_ < max_concurrent_encoders_ &&
          now >= resume_after_ && now > charged_until_) {
        if (++in_flight_encoders_ == max_concurrent_encoders_)
          publish_admission_locked();
        return;
      }
      if (in_flight_encoders_ >= max_concurrent_encoders_) {
        condition_.wait(lock, [this] {
          return in_flight_encoders_ < max_concurrent_encoders_;
        });
        continue;
      }
      auto eligible = resume_after_;
      if (charged_until_ < Clock::time_point::max()) {
        const auto after_charge = charged_until_ + Duration{1};
        if (after_charge > eligible) eligible = after_charge;
      }
      if (eligible <= now) continue;
      condition_.wait_until(lock, eligible);
    }
  }

  void finish_encoding(Duration cpu_time) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cpu_time > Duration::zero()) charge_locked(cpu_time, Clock::now());
      if (in_flight_encoders_ != 0) --in_flight_encoders_;
      publish_admission_locked();
    }
    condition_.notify_all();
  }

  void charge_locked(Duration cpu_time, Clock::time_point now) {
    const auto cpu_ns = static_cast<std::uint64_t>(cpu_time.count());
#if defined(__SIZEOF_INT128__)
    const auto numerator =
        static_cast<unsigned __int128>(cpu_ns) * 10 + workers_ - 1;
    const auto virtual_ns = numerator / workers_;
    const auto max_ns =
        static_cast<unsigned __int128>(std::numeric_limits<Duration::rep>::max());
    const auto virtual_duration = Duration(static_cast<Duration::rep>(
        std::min(virtual_ns, max_ns)));
#else
    const auto max_cpu =
        static_cast<std::uint64_t>(std::numeric_limits<Duration::rep>::max());
    const auto scaled = cpu_ns > max_cpu / 10 ? max_cpu : cpu_ns * 10;
    const auto virtual_ns =
        std::min<std::uint64_t>(max_cpu, (scaled + workers_ - 1) / workers_);
    const auto virtual_duration = Duration(
        static_cast<Duration::rep>(virtual_ns));
#endif
    const auto floor = now - kBurstWindow;
    const auto base = std::max(charged_until_, floor);
    const auto max_time = Clock::time_point::max();
    charged_until_ =
        virtual_duration > max_time - base ? max_time : base + virtual_duration;
    if (charged_until_ >= now) {
      const auto credit =
          std::chrono::duration_cast<Clock::duration>(kResumeCredit);
      resume_after_ =
          credit > max_time - charged_until_ ? max_time : charged_until_ + credit;
    }
  }

  const std::size_t workers_;
  const std::size_t max_concurrent_encoders_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::size_t in_flight_encoders_ = 0;
  Clock::time_point charged_until_ = Clock::time_point::min();
  Clock::time_point resume_after_ = Clock::time_point::min();
  alignas(64) std::atomic<Clock::duration::rep> blocked_through_{
      Clock::duration::min().count()};
  std::atomic<Clock::duration::rep> full_cpu_through_{
      Clock::duration::max().count()};
};

}  // namespace starfish::cache::design2
