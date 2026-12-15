#include "ft/policy/behavior_group_policy.hpp"
#include "ft/replication/temporary_replica.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <set>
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

}  // namespace

int main() {
  if (!test_quota_gate_drives_policy_at_half_free_boundary() ||
      !test_unpublished_credit_refunds_both_quotas() ||
      !test_started_bandwidth_stays_reserved_until_completion() ||
      !test_immutable_leases_and_rep_to_ec_swap() ||
      !test_rejects_duplicate_domains_without_taking_cleanup() ||
      !test_concurrent_insert_swap_erase_and_read_leases())
    return 1;
  std::cout << "TEMPORARY_REPLICA_TEST_OK\n";
  return 0;
}
