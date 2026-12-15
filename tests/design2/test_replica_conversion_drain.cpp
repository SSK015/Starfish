#include "ft/replication/maintenance_io.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace {

using namespace starfish::cache::design2::temporary_replica;
using namespace std::chrono_literals;
using Result = MaintenanceIo::Result;
using Failure = Directory::ConversionFailure;

struct Group {
  int id = 9;
  std::array<int, starfish::ec_geometry::kTotal> segments{};
};

struct Manager {
  std::size_t completed = 0;
  int discarded = 0;
  bool durable = false;

  void mark_dead_group(int id) {
    assert(id == 9 && !durable && !discarded);
    ++discarded;
  }
  void mark_slot_group_durable(int id) {
    assert(id == 9 && !discarded && !durable);
    assert(completed == starfish::ec_geometry::kTotal);
    durable = true;
  }
};

void unexpected_yield() { assert(false); }

// Stop during a member read, the first shard write or the final completion.
// A real failed completion must still be attributed to the write.
void check_drain(std::size_t stop_at, bool fail_write) {
  std::size_t released = 0, released_ec = 0;
  Directory directory;
  assert(directory.initialize(8192, 8192, 128, 60s));
  CopyList copies{};
  for (std::size_t i = 0; i < copies.size(); ++i)
    copies[i] = {static_cast<DomainId>(i + 1), 100 + i};
  auto admission = directory.reserve(64 * copies.size(), 64 * copies.size());
  assert(admission && admission.mark_transfer_started());
  auto alias = directory.insert(
      77, 64, copies,
      [&](std::uint64_t, const CopyList &old) {
        assert(old == copies);
        ++released;
      },
      std::move(admission));
  assert(alias);
  auto lease = directory.find(alias);
  assert(lease && lease.kind() == Kind::Replicated);

  std::atomic<bool> stop{false};
  MaintenanceIo io(directory, stop);
  auto guard = directory.enter_maintenance();
  assert(guard);
  Group group;
  Manager manager;
  std::size_t posted = 0;
  const auto post = [&](std::size_t offset, std::size_t length) {
    assert(offset == 0 && length == 64);
    assert(!manager.durable && !manager.discarded);
    assert(directory.find(alias).kind() == Kind::Replicated);
    assert(directory.budget_snapshot().bandwidth_inflight_bytes == 64);
    if (++posted == stop_at) stop.store(true);
    return !(fail_write && posted == stop_at);
  };
  constexpr auto reads = starfish::ec_geometry::kData;
  for (std::size_t i = 0; i < reads; ++i)
    assert(io.transfer(64, post, unexpected_yield) == Result::Complete);
  const bool ok = io.persist_group(manager, group, [&](std::size_t i) {
    assert(i == manager.completed);
    const auto result = io.transfer(64, post, unexpected_yield);
    if (result == Result::Complete) ++manager.completed;
    return result;
  });
  assert(stop && ok == !fail_write);
  const auto stats = directory.stats_snapshot();
  assert(stats.budget.messages_inflight == 0);
  assert(stats.budget.bandwidth_inflight_bytes == 0);
  assert(stats.budget.bandwidth_used_bytes == 64 * (copies.size() + posted));
  if (fail_write) {
    assert(manager.discarded == 1 && !manager.durable && posted == stop_at);
    assert(stats.conversion_failures == 1);
    assert(stats.conversion_errors[static_cast<std::size_t>(Failure::Write)] == 1);
    assert(directory.find(alias).copies() == copies);
  } else {
    assert(manager.durable && !manager.discarded && !stats.conversion_failures);
    assert(posted == reads + group.segments.size());
    assert(directory.publish_durable_member(
        lease, 9001, [&](std::uint64_t address) {
          assert(address == 9001);
          ++released_ec;
        }));
    assert(directory.find(alias).ec_address() == 9001);
  }
  assert(lease.copies() == copies && !released);
  assert(directory.erase(alias));
  lease = Directory::Lease{};
  assert(released == 1 && released_ec == (fail_write ? 0 : 1));
  assert(directory.budget_snapshot().memory_used_bytes == 0);
}

void check_chunked_transfer_and_failure() {
  Directory directory;
  assert(directory.initialize(1024, 64, 1, 1s));
  auto guard = directory.enter_maintenance();
  assert(guard);
  std::atomic<bool> stop{false};
  MaintenanceIo io(directory, stop);
  auto t = Clock::now();
  std::size_t total = 0, calls = 0;
  const auto result = io.transfer(
      130,
      [&](std::size_t offset, std::size_t length) {
        assert(offset == total && length == (calls < 2 ? 64 : 2));
        ++calls;
        total += length;
        t += 2s;
        return true;
      },
      unexpected_yield, [&] { return t; });
  assert(result == Result::Complete && calls == 3 && total == 130);
  const auto failure = io.transfer(
      32, [&](auto, auto) {
        stop.store(true);
        return false;
      },
      unexpected_yield, [&] { return t; });
  assert(failure == Result::Failed);
  assert(directory.budget_snapshot().messages_inflight == 0);
}

void check_bounded_credit_wait() {
  Directory directory;
  assert(directory.initialize(1024, 64, 1, 1s));
  auto guard = directory.enter_maintenance();
  assert(guard);
  std::atomic<bool> stop{false};
  MaintenanceIo io(directory, stop);
  Group group;
  Manager manager;
  auto t = Clock::now();
  auto now = [&] { return t; };
  auto blocker = directory.reserve_traffic(64, 1, t);
  assert(blocker);
  int waits = 0;
  const bool ok = io.persist_group(manager, group, [&](std::size_t i) {
    if (i == 1) {
      // The first write finished. Consume all future credits without posting.
      t += 2s;
      blocker = directory.reserve_traffic(64, 1, t);
      assert(blocker);
    }
    return io.transfer(
        64,
        [&](std::size_t, std::size_t) {
          assert(i == 0 && stop.load());
          ++manager.completed;
          return true;
        },
        [&] {
          t += 250ms;
          ++waits;
          assert(waits <= 2);
          if (waits == 1) stop.store(true);
          if (waits == 2) blocker = Directory::TrafficCredit{};
        },
        now);
  });
  assert(!ok && waits == 2 && manager.completed == 1);
  assert(!manager.durable && manager.discarded == 1);
  blocker = Directory::TrafficCredit{};
  const auto stats = directory.stats_snapshot();
  assert(stats.conversion_failures == 1);
  assert(stats.conversion_errors[static_cast<std::size_t>(Failure::Shutdown)] == 1);
  assert(!stats.budget.messages_inflight && !stats.budget.bandwidth_inflight_bytes);
  // No source retry or fresh timeout after the shared deadline expired.
  assert(io.transfer(64, [](auto, auto) { return true; }, unexpected_yield, now) ==
         Result::Shutdown);
}

void check_no_credit_on_stop() {
  Directory directory;
  assert(directory.initialize(1024, 64, 1, 1s));
  auto guard = directory.enter_maintenance();
  auto held = directory.reserve_traffic(64, 1);
  assert(guard && held);
  std::atomic<bool> stop{true};
  MaintenanceIo io(directory, stop);
  auto t = Clock::now();
  const auto first = t;
  assert(io.transfer(64, [](auto, auto) { assert(false); return false; },
                     [&] { t += 250ms; assert(t - first <= 1s); },
                     [&] { return t; }) == Result::Shutdown);
  assert(t - first == 1s);
  held = Directory::TrafficCredit{};
  assert(directory.budget_snapshot().messages_used == 0);
}

}  // namespace

int main() {
  constexpr auto reads = starfish::ec_geometry::kData;
  constexpr auto writes = starfish::ec_geometry::kTotal;
  check_drain(2, false);
  check_drain(reads + 1, false);
  check_drain(reads + writes, false);
  check_drain(reads + 2, true);
  check_drain(reads + writes, true);
  check_chunked_transfer_and_failure();
  check_bounded_credit_wait();
  check_no_credit_on_stop();
}
