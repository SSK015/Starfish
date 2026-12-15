#pragma once

#include "ft/replication/temporary_replica.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>

namespace starfish::cache::design2::temporary_replica {

// Owned by the single conversion fibre. Stop prevents admission at the outer
// loop. A batch already holding the maintenance guard can finish normally,
// including all completions of posted requests. Limit additional credit waits
// to one rolling window for the entire drain, not one window per fragment.
class MaintenanceIo {
 public:
  enum class Result { Complete, Failed, Shutdown };

  MaintenanceIo(Directory &directory, const std::atomic<bool> &stop)
      : directory_(directory), stop_(stop) {}

  template <class Post, class Yield, class Now = decltype(&Clock::now)>
  Result transfer(std::size_t bytes, Post post, Yield yield,
                  Now now = &Clock::now) {
    if (bytes == 0) return Result::Complete;
    if (expired_) return Result::Shutdown;
    const auto budget = directory_.budget_snapshot(now());
    if (!budget.bandwidth_limit_bytes || !budget.message_limit)
      return Result::Failed;
    const auto cap = static_cast<std::size_t>(std::min<std::uint64_t>(
        budget.bandwidth_limit_bytes, std::numeric_limits<std::size_t>::max()));

    for (std::size_t offset = 0; offset < bytes;) {
      const auto chunk = std::min(bytes - offset, cap);
      Directory::TrafficCredit credit;
      while (!credit) {
        const auto time = now();
        credit = directory_.reserve_traffic(chunk, 1, time);
        if (credit) break;
        if (stop_.load(std::memory_order_acquire)) {
          if (first_stall_ == Clock::time_point::max()) first_stall_ = time;
          if (time - first_stall_ >= budget.rolling_window) {
            expired_ = true;
            return Result::Shutdown;
          }
        }
        yield();
      }
      // Do not abandon reserved or posted work on a concurrent stop. A failed
      // completion may have transferred a prefix and still consumes credit.
      if (!credit.note_transfer_posted(chunk, 1)) return Result::Failed;
      const bool ok = post(offset, chunk);
      if (!credit.finish_transfer() || !ok) return Result::Failed;
      offset += chunk;
    }
    return Result::Complete;
  }

  // Only this unpublished destination is discarded on failure. The caller
  // may switch aliases only after the last shard is durable.
  template <class Manager, class Group, class Write>
  bool persist_group(Manager &manager, const Group &group, Write write) {
    using Failure = Directory::ConversionFailure;
    for (std::size_t i = 0; i < group.segments.size(); ++i) {
      const auto result = write(i);
      if (result != Result::Complete) {
        (void)manager.mark_dead_group(group.id);
        directory_.note_conversion_failure(
            result == Result::Shutdown ? Failure::Shutdown : Failure::Write);
        return false;
      }
    }
    manager.mark_slot_group_durable(group.id);
    return true;
  }

 private:
  Directory &directory_;
  const std::atomic<bool> &stop_;
  Clock::time_point first_stall_ = Clock::time_point::max();
  bool expired_ = false;
};

}  // namespace starfish::cache::design2::temporary_replica
