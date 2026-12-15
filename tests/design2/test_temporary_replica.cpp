#include "ft/policy/behavior_group_policy.hpp"
#include "ft/replication/temporary_replica.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::cerr << "check failed: " << #condition << " at " << __FILE__       \
                << ':' << __LINE__ << '\n';                                    \
      return false;                                                            \
    }                                                                          \
  } while (false)

namespace {
using namespace std::chrono_literals;
using starfish::cache::design2::behavior_group::ProtectionMethod;
using starfish::cache::design2::behavior_group::ProtectionPredicates;
using starfish::cache::design2::temporary_replica::Alias;
using starfish::cache::design2::temporary_replica::Cleanup;
using starfish::cache::design2::temporary_replica::CopyList;
using starfish::cache::design2::temporary_replica::Directory;
using starfish::cache::design2::temporary_replica::EcCleanup;
using starfish::cache::design2::temporary_replica::Kind;
using Lease = starfish::cache::design2::temporary_replica::Directory::Lease;
using starfish::cache::design2::temporary_replica::ReplicaCopy;

CopyList copies_for(std::uint64_t base, std::uint32_t domain_base = 10) {
  return {{{domain_base, base}, {domain_base + 1, base + 1},
           {domain_base + 2, base + 2}}};
}

bool test_published_budget_slack() {
  using starfish::cache::design2::temporary_replica::Clock;
  using starfish::cache::design2::temporary_replica::kTotalCopies;
  Directory directory;
  CHECK(!directory.budget_slack() && !directory.replica_writes_paused());
  CHECK(directory.initialize(1001, 1001, kTotalCopies + 2, 1s));
  CHECK(!directory.initialize(100, 100, 1s));
  {
    auto half = directory.reserve(500, 500, 2);
    CHECK(half && directory.budget_slack());
    CHECK(!directory.budget_slack(kTotalCopies + 1));
    {
      auto more = directory.reserve(1, 1, 1);
      CHECK(more && !directory.budget_slack());
      CHECK(!directory.budget_slack(Clock::now() + 2s));
      CHECK(!directory.reserve(1, 1, 1));
    }
    CHECK(directory.budget_slack());
  }
  {
    auto over = directory.reserve(1, 750, 3);
    CHECK(over && !directory.budget_slack());
    CHECK(over.note_transfer_posted(100, 1) && over.finish_transfer());
    CHECK(directory.budget_slack());
    CHECK(directory.budget_snapshot(Clock::now() + 2s).messages_used == 0);
    auto messages = directory.reserve(1, 1, 3);
    CHECK(messages && !directory.budget_slack());
    CHECK(directory.budget_slack(1));
  }
  CHECK(directory.budget_slack());
  {
    auto first = directory.enter_maintenance();
    auto second = directory.enter_maintenance();
    CHECK(first && second && directory.replica_writes_paused());
    CHECK(directory.budget_slack() && !directory.reserve(1, 1, 1));
    first.reset();
    CHECK(directory.replica_writes_paused());
    auto traffic = directory.reserve_traffic(600, 1);
    CHECK(traffic && traffic.note_transfer_posted(600, 1));
    CHECK(!directory.budget_slack());
    const auto before_finish = Clock::now();
    CHECK(traffic.finish_transfer() && !directory.budget_slack(before_finish));
  }
  CHECK(!directory.replica_writes_paused() && !directory.reserve_traffic(1, 1));
  CHECK(directory.budget_slack(Clock::now() + 2s));
  CHECK(directory.budget_slack() && directory.budget_snapshot().messages_used == 0);
  // Cross-thread receipt and return of a memory-only half-budget violation.
  std::atomic<bool> reached{false}, done{false};
  std::thread writer([&] {
    auto credit = directory.reserve(501, 1, 1);
    reached.store(true, std::memory_order_release);
    while (!done.load(std::memory_order_acquire)) std::this_thread::yield();
  });
  while (!reached.load(std::memory_order_acquire)) std::this_thread::yield();
  const bool tight = !directory.budget_slack();
  done.store(true, std::memory_order_release);
  writer.join();
  CHECK(tight && directory.budget_slack());
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  return true;
}

bool test_quota_gate_drives_policy_at_half_free_boundary() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 1s));
  CHECK(directory.budget_slack());

  auto half_memory = directory.reserve(500, 500);
  CHECK(half_memory);
  CHECK(directory.budget_slack());  // Exactly 50% free in both budgets.
  auto choose = [&] {
    ProtectionPredicates predicates{.transient = true,
                                    .replication_budget_slack =
                                        directory.budget_slack()};
    return starfish::cache::design2::behavior_group::choose_protection(
        predicates);
  };
  CHECK(choose().method == ProtectionMethod::Replication);

  auto below_half = directory.reserve(1, 1);
  CHECK(below_half);
  CHECK(!directory.budget_slack());
  CHECK(choose().method == ProtectionMethod::ErasureCoding);
  return true;
}

bool test_unpublished_credit_refunds_both_quotas() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 1s));
  const auto now = starfish::cache::design2::temporary_replica::Clock::now();
  {
    auto staged = directory.reserve(400, 400, now);
    CHECK(staged);
    CHECK(directory.budget_snapshot(now).memory_used_bytes == 400);
    CHECK(directory.budget_snapshot(now).bandwidth_used_bytes == 400);
    // No transfer started and no metadata was published: RAII cancels both.
  }
  const auto after = directory.budget_snapshot(now);
  CHECK(after.memory_used_bytes == 0);
  CHECK(after.bandwidth_used_bytes == 0);
  CHECK(directory.budget_slack(now));
  return true;
}

bool test_started_bandwidth_stays_reserved_until_completion() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 1s));
  auto transfer = directory.reserve(100, 600);
  CHECK(transfer);
  CHECK(transfer.mark_transfer_started());
  const auto far_future =
      starfish::cache::design2::temporary_replica::Clock::now() + 10s;
  CHECK(directory.budget_snapshot(far_future).bandwidth_used_bytes == 600);
  CHECK(!directory.budget_slack(far_future));

  CHECK(transfer.finish_transfer());
  CHECK(directory.budget_snapshot().bandwidth_used_bytes == 600);
  const auto after_window =
      starfish::cache::design2::temporary_replica::Clock::now() + 2s;
  CHECK(directory.budget_snapshot(after_window).bandwidth_used_bytes == 0);
  transfer = Directory::Credit{};
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  return true;
}

bool test_immutable_leases_and_rep_to_ec_swap() {
  Directory directory;
  CHECK(directory.initialize(4096, 4096, 1s));
  std::atomic<std::size_t> replicas_freed{0};
  std::atomic<std::size_t> ec_freed{0};
  std::atomic<std::uint64_t> ec_freed_address{0};
  auto credit = directory.reserve(300, 300);
  CHECK(credit);
  CHECK(credit.mark_transfer_started());
  const auto copies = copies_for(100, 20);
  const Cleanup release_replicas = [&](std::uint64_t group,
                                       const CopyList &released) {
    if (group == 77 && released == copies) ++replicas_freed;
  };
  const Alias alias = directory.insert(77, 100, copies, release_replicas,
                                       std::move(credit));
  CHECK(alias != 0 && Directory::is_alias_address(alias));
  CHECK(alias != starfish::cache::design2::temporary_replica::kAliasTag);
  CHECK(alias !=
        starfish::cache::design2::temporary_replica::kAliasAddressMask);

  Lease replica_lease = directory.find(alias);
  CHECK(replica_lease);
  CHECK(replica_lease.kind() == Kind::Replicated);
  CHECK(replica_lease.alias() == alias && replica_lease.group_id() == 77);
  CHECK(replica_lease.object_bytes() == 100);
  CHECK(replica_lease.copies() == copies);
  std::array<Lease, 2> candidates{};
  CHECK(directory.candidates(candidates.data(), candidates.size()) == 1);
  CHECK(candidates[0].alias() == alias);

  std::size_t attempts = 0;
  CHECK(starfish::cache::design2::temporary_replica::read_any_replica(
      replica_lease.copies(), [&](const ReplicaCopy &copy) {
        ++attempts;
        return copy.domain == 22;
      }));
  CHECK(attempts == 3);

  const EcCleanup release_ec = [&](std::uint64_t address) {
    ec_freed_address.store(address, std::memory_order_relaxed);
    ++ec_freed;
  };
  CHECK(directory.publish_ec(alias, replica_lease, 9001, release_ec));
  CHECK(replicas_freed.load() == 0);
  CHECK(directory.candidates(candidates.data(), candidates.size()) == 0);

  Lease ec_lease = directory.find(alias);
  CHECK(ec_lease);
  CHECK(ec_lease.alias() == alias && ec_lease.kind() == Kind::ErasureCoded);
  CHECK(ec_lease.ec_address() == 9001);
  CHECK(ec_lease.generation() == replica_lease.generation() + 1);
  CHECK(!directory.publish_ec(alias, replica_lease, 9002, release_ec));
  std::vector<uint64_t> discarded;
  for (uint64_t address : {9003, 9004}) {
    CHECK(!directory.publish_durable_member(
        replica_lease, address, [&](uint64_t a) { discarded.push_back(a); }));
  }
  CHECK(discarded.size() == 2 && discarded[0] == 9003 && discarded[1] == 9004);
  CHECK(directory.find(alias).ec_address() == 9001);
  directory.note_conversion_failure(Directory::ConversionFailure::Scratch);
  directory.note_conversion_failure(Directory::ConversionFailure::Write);
  const auto stats = directory.stats_snapshot();
  CHECK(stats.conversion_failures == 2);
  CHECK(stats.conversion_errors[static_cast<size_t>(
            Directory::ConversionFailure::Scratch)] == 1);
  CHECK(stats.conversion_errors[static_cast<size_t>(
            Directory::ConversionFailure::Write)] == 1);
  CHECK(directory.erase(alias));
  CHECK(!directory.find(alias));
  CHECK(replicas_freed.load() == 0 && ec_freed.load() == 0);

  candidates[0] = Lease{};
  replica_lease = Lease{};
  CHECK(replicas_freed.load() == 1);
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  CHECK(ec_freed.load() == 0);
  ec_lease = Lease{};
  CHECK(ec_freed.load() == 1);
  CHECK(ec_freed_address.load() == 9001);
  directory.clear();
  return true;
}

bool test_rejects_duplicate_domains_without_taking_cleanup() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 1s));
  std::atomic<std::size_t> cleanups{0};
  auto invalid = copies_for(100, 5);
  invalid[2].domain = invalid[1].domain;
  auto credit = directory.reserve(100, 100);
  CHECK(credit);
  const Cleanup cleanup = [&](std::uint64_t, const CopyList &) { ++cleanups; };
  CHECK(directory.insert(1, 100, invalid, cleanup, std::move(credit)) == 0);
  credit = Directory::Credit{};
  CHECK(cleanups.load() == 0);
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  CHECK(directory.budget_snapshot().bandwidth_used_bytes == 0);
  return true;
}

bool test_concurrent_insert_swap_erase_and_read_leases() {
  constexpr std::size_t kThreads = 6;
  constexpr std::size_t kPerThread = 24;
  constexpr std::size_t kTotal = kThreads * kPerThread;
  Directory directory;
  CHECK(directory.initialize(1'000'000, 1'000'000, 1min));
  std::atomic<std::size_t> failures{0};
  std::atomic<std::size_t> replica_cleanups{0};
  std::atomic<std::size_t> ec_cleanups{0};
  std::mutex aliases_mutex;
  std::set<Alias> aliases;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);

  for (std::size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (std::size_t i = 0; i < kPerThread; ++i) {
        const std::uint64_t object_id = t * kPerThread + i + 1;
        auto credit = directory.reserve(3, 3);
        if (!credit || !credit.mark_transfer_started()) {
          ++failures;
          continue;
        }
        const auto copies = copies_for(10000 + object_id * 4,
                                       static_cast<std::uint32_t>(t * 3));
        const Cleanup replica_cleanup = [&](std::uint64_t,
                                             const CopyList &) {
          ++replica_cleanups;
        };
        const Alias alias = directory.insert(object_id, 1, copies,
                                             replica_cleanup,
                                             std::move(credit));
        if (!alias) {
          ++failures;
          continue;
        }
        {
          std::lock_guard lock(aliases_mutex);
          if (!aliases.insert(alias).second) ++failures;
        }
        Lease replicas = directory.find(alias);
        if (!replicas || replicas.kind() != Kind::Replicated) {
          ++failures;
          continue;
        }
        const EcCleanup ec_cleanup = [&](std::uint64_t) { ++ec_cleanups; };
        const auto ec_address = 100000 + object_id;
        if (!directory.publish_ec(alias, replicas, ec_address, ec_cleanup)) {
          ++failures;
          continue;
        }
        Lease ec = directory.find(alias);
        if (!ec || ec.kind() != Kind::ErasureCoded ||
            ec.ec_address() != ec_address || !directory.erase(alias))
          ++failures;
      }
    });
  }
  for (auto &thread : threads) thread.join();
  CHECK(failures.load() == 0);
  CHECK(aliases.size() == kTotal);
  CHECK(replica_cleanups.load() == kTotal);
  CHECK(ec_cleanups.load() == kTotal);
  CHECK(directory.candidates(nullptr, 1) == 0);
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  directory.clear();
  return true;
}


bool test_message_budget_tracks_inflight_and_rolling_events() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 2, 1s));
  {
    auto pending = directory.reserve(100, 200, 2);
    CHECK(pending);
    const auto reserved = directory.budget_snapshot();
    CHECK(reserved.bandwidth_inflight_bytes == 200);
    CHECK(reserved.messages_inflight == 2);
    CHECK(!directory.reserve(1, 1, 1));
  }
  auto cancelled = directory.budget_snapshot();
  CHECK(cancelled.memory_used_bytes == 0);
  CHECK(cancelled.bandwidth_used_bytes == 0);
  CHECK(cancelled.messages_used == 0);
  CHECK(cancelled.messages_inflight == 0);

  auto submitted = directory.reserve(100, 200, 2);
  CHECK(submitted && submitted.mark_transfer_started());
  CHECK(submitted.finish_transfer());
  const auto committed = directory.budget_snapshot();
  CHECK(committed.bandwidth_used_bytes == 200);
  CHECK(committed.messages_used == 2);
  submitted = Directory::Credit{};
  const auto after_window =
      starfish::cache::design2::temporary_replica::Clock::now() + 2s;
  const auto expired = directory.budget_snapshot(after_window);
  CHECK(expired.bandwidth_used_bytes == 0);
  CHECK(expired.messages_used == 0);
  return true;
}

bool test_maintenance_traffic_progresses_without_rep_admission_slack() {
  Directory directory;
  CHECK(directory.initialize(1000, 1000, 4, 1s));
  auto existing = directory.reserve(500, 500, 3);
  CHECK(existing && existing.mark_transfer_started());
  CHECK(existing.finish_transfer());
  existing = Directory::Credit{};

  auto maintenance = directory.enter_maintenance();
  CHECK(maintenance);
  CHECK(!directory.reserve(1, 1, 1));
  auto traffic = directory.reserve_traffic(500, 1);
  CHECK(traffic);
  CHECK(traffic.note_transfer_posted(500, 1));
  CHECK(traffic.finish_transfer());
  const auto snapshot = directory.budget_snapshot();
  CHECK(snapshot.bandwidth_used_bytes == 1000);
  CHECK(snapshot.messages_used == 4);
  CHECK(!directory.budget_slack());
  maintenance.reset();
  return true;
}

bool test_unpublished_repair_targets_are_returned_exactly_once() {
  using starfish::cache::design2::temporary_replica::PendingRepair;
  struct Pool {
    std::vector<std::uint64_t> freed;
    void release(std::uint64_t address) { freed.push_back(address); }
  };
  for (bool published : {false, true}) {
    Pool pool;
    {
      PendingRepair pending(pool, copies_for(100, 20));
      pending.replace(0, {23, 500});
      pending.replace(2, {24, 600});
      CHECK(pool.freed.empty());
      // The new endpoint fails again before the whole repair is published.
      pending.replace(0, {25, 700});
      CHECK(pool.freed.size() == 1 && pool.freed[0] == 500);
      CHECK(pending.copies()[0].address == 700);
      CHECK(pending.copies()[1].address == 101);
      if (published) pending.published();
    }
    std::sort(pool.freed.begin(), pool.freed.end());
    const std::vector<std::uint64_t> expected =
        published ? std::vector<std::uint64_t>{500}
                  : std::vector<std::uint64_t>{500, 600, 700};
    CHECK(pool.freed == expected);
  }
  return true;
}

bool test_only_the_winning_repair_owns_new_slots() {
  std::vector<std::uint64_t> freed;
  Directory directory;
  CHECK(directory.initialize(4096, 4096, 100, 1s));
  auto credit = directory.reserve(300, 300, 3);
  CHECK(credit && credit.mark_transfer_started());
  auto alias = directory.insert(
      7, 100, copies_for(100, 20),
      [&](std::uint64_t, const CopyList &retired) {
        for (auto copy : retired)
          if (copy.address !=
              starfish::cache::design2::temporary_replica::kInvalidAddress)
            freed.push_back(copy.address);
      },
      std::move(credit));
  auto old = directory.find(alias);
  CHECK(old);
  auto invalid = old.copies();
  invalid[0] = {25, invalid[1].address};
  CHECK(!directory.publish_repaired_replicas(alias, old, invalid));
  invalid[0] = {25, old.copies()[0].address};
  CHECK(!directory.publish_repaired_replicas(alias, old, invalid));

  std::array<bool, 2> won{};
  std::array<std::thread, 2> workers;
  std::atomic<int> ready{0};
  for (int i = 0; i < 2; ++i) {
    workers[i] = std::thread([&, i] {
      auto copy = old.copies();
      std::swap(copy[0], copy[2]);
      copy[1] = {23, static_cast<std::uint64_t>(900 + i)};
      ++ready;
      while (ready.load() < 2) std::this_thread::yield();
      won[i] = directory.publish_repaired_replicas(alias, old, copy);
    });
  }
  for (auto &worker : workers) worker.join();
  CHECK(won[0] != won[1]);
  const std::uint64_t winner = won[0] ? 900 : 901;
  CHECK(freed.empty());
  auto current = directory.find(alias);
  CHECK(current.copies()[1].address == winner);
  // Even if every old slot is replaced the alias itself is still live.
  CHECK(directory.publish_repaired_replicas(alias, current, copies_for(1000, 30)));
  CHECK(directory.stats_snapshot().reclaimed_objects == 0);
  current = Lease{};
  CHECK(freed.size() == 1 && freed.front() == winner);
  directory.clear();
  CHECK(freed.size() == 4);
  old = Lease{};
  std::sort(freed.begin(), freed.end());
  const std::vector<std::uint64_t> expected{100, 101, 102, winner, 1000, 1001, 1002};
  CHECK(freed == expected);
  CHECK(directory.stats_snapshot().reclaimed_objects == 1);
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  return true;
}

bool test_repair_releases_shared_copies_after_the_last_generation() {
  using starfish::cache::design2::temporary_replica::kInvalidAddress;
  for (bool convert : {false, true}) {
    std::vector<std::uint64_t> released;
    std::size_t ec_freed = 0;
    Directory directory;
    CHECK(directory.initialize(4096, 4096, 100, 1s));
    auto credit = directory.reserve(300, 300, 3);
    CHECK(credit && credit.mark_transfer_started());
    auto copies = copies_for(100, 20);
    const Alias alias = directory.insert(
        77, 100, copies,
        [&](std::uint64_t, const CopyList &retired) {
          for (const auto &copy : retired)
            if (copy.address != kInvalidAddress) released.push_back(copy.address);
        },
        std::move(credit));
    CHECK(alias);
    auto a = directory.find(alias);
    copies[0] = {23, 201};
    CHECK(directory.publish_repaired_replicas(alias, a, copies));
    auto b = directory.find(alias);
    copies[1] = {24, 202};
    CHECK(directory.publish_repaired_replicas(alias, b, copies));
    auto c = directory.find(alias);
    CHECK(c.generation() == 2 && c.copies() == copies);
    // Losing a repair race must not release the caller's new slot.
    auto stale = copies;
    stale[0] = {25, 203};
    CHECK(!directory.publish_repaired_replicas(alias, b, stale));
    if (convert) {
      CHECK(directory.publish_ec(alias, c, 9001, [&](auto) { ++ec_freed; }));
    }
    CHECK(directory.erase(alias));
    CHECK(ec_freed == (convert ? 1u : 0u));
    CHECK(released.empty());
    // Both the latest and intermediate states retire before the oldest read.
    c = Lease{};
    CHECK(released.size() == 1 && released.front() == 202);
    b = Lease{};
    CHECK(released.size() == 2 && released.back() == 201);
    CHECK(a.copies() == copies_for(100, 20));
    CHECK(directory.budget_snapshot().memory_used_bytes == 300);
    a = Lease{};
    std::sort(released.begin(), released.end());
    const std::vector<std::uint64_t> expected{100, 101, 102, 201, 202};
    CHECK(released == expected);
    CHECK(directory.budget_snapshot().memory_used_bytes == 0);
    CHECK(directory.stats_snapshot().active_aliases == 0);
  }
  return true;
}

bool test_repair_publication_keeps_old_leases_safe() {
  Directory directory;
  CHECK(directory.initialize(4096, 4096, 100, 1s));
  CHECK(directory.metadata_bytes() >= sizeof(Directory));
  std::atomic<std::size_t> released_copies{0};
  const auto original = copies_for(100, 20);
  auto credit = directory.reserve(300, 300, 3);
  CHECK(credit && credit.mark_transfer_started());
  const Cleanup cleanup = [&](std::uint64_t, const CopyList &released) {
    for (const auto &copy : released)
      if (copy.address !=
          starfish::cache::design2::temporary_replica::kInvalidAddress)
        ++released_copies;
  };
  const Alias alias =
      directory.insert(77, 100, original, cleanup, std::move(credit), 0xabc);
  CHECK(alias != 0);
  Lease old_lease = directory.find(alias);
  CHECK(old_lease && old_lease.region_key() == 0xabc);

  auto repaired = original;
  repaired[0] = {23, 9001};
  CHECK(directory.publish_repaired_replicas(alias, old_lease, repaired));
  Lease current = directory.find(alias);
  CHECK(current && current.kind() == Kind::Replicated);
  CHECK(current.generation() == old_lease.generation() + 1);
  CHECK(current.copies() == repaired);
  CHECK(released_copies.load() == 0);

  old_lease = Lease{};
  CHECK(released_copies.load() == 1);
  CHECK(directory.erase(alias));
  CHECK(released_copies.load() == 1);
  current = Lease{};
  CHECK(released_copies.load() == 4);
  const auto stats = directory.stats_snapshot();
  CHECK(stats.repairs_succeeded == 1);
  CHECK(stats.reclaimed_copies == 4);
  CHECK(stats.reclaimed_bytes == 400);
  CHECK(stats.reclaimed_objects == 1);
  CHECK(directory.budget_snapshot().memory_used_bytes == 0);
  std::ostringstream output;
  directory.print_stats(output);
  CHECK(output.str().find("repairs_succeeded=1") != std::string::npos);
  return true;
}

bool test_fine_ec_budget_exhaustion_selects_coarse_fallback() {
  ProtectionPredicates predicates{.frequent_lifecycle = true};
  const auto decision =
      starfish::cache::design2::behavior_group::choose_ec_protection(
          predicates, false, true);
  CHECK(decision.method == ProtectionMethod::ErasureCoding);
  CHECK(decision.ec_granularity ==
        starfish::cache::design2::behavior_group::EcGranularity::CoarsePacked);
  return true;
}

}  // namespace

int main() {
  if (!test_published_budget_slack() ||
      !test_quota_gate_drives_policy_at_half_free_boundary() ||
      !test_unpublished_credit_refunds_both_quotas() ||
      !test_started_bandwidth_stays_reserved_until_completion() ||
      !test_immutable_leases_and_rep_to_ec_swap() ||
      !test_rejects_duplicate_domains_without_taking_cleanup() ||
      !test_concurrent_insert_swap_erase_and_read_leases() ||
      !test_message_budget_tracks_inflight_and_rolling_events() ||
      !test_maintenance_traffic_progresses_without_rep_admission_slack() ||
      !test_repair_publication_keeps_old_leases_safe() ||
      !test_repair_releases_shared_copies_after_the_last_generation() ||
      !test_unpublished_repair_targets_are_returned_exactly_once() ||
      !test_only_the_winning_repair_owns_new_slots() ||
      !test_fine_ec_budget_exhaustion_selects_coarse_fallback())
    return 1;
  std::cout << "TEMPORARY_REPLICA_TEST_OK\n";
  return 0;
}
