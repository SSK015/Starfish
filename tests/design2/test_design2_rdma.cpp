// The external controller stops only the test servers named in "request".
// This fixture observes production state, never synthesizes a completion,
// modifies a profile, or marks an endpoint or stripe.
#include "lib/control.hpp"
#include "mm/cache/accessor.hpp"
#include "mm/cache/cache.hpp"
#include "transport/rdma/config.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace starfish::cache {
struct Design2Probe {
  static uint64_t updates(ConcurrentArrayCache &c) {
    return c.policy_counts_.updates.load();
  }
  static auto &repair(ConcurrentArrayCache &c) {
    return c.background_rebuild_state_;
  }
  static uint64_t decoded(ConcurrentArrayCache &c) {
    return c.ec_recovery_completions_.load();
  }
  static uint64_t redirected(ConcurrentArrayCache &c) {
    return c.background_rebuild_redirected_reads_.load();
  }
  static auto &replicas(ConcurrentArrayCache &c) {
    return c.remote_allocator.temporary_replicas();
  }
};
}  // namespace starfish::cache

namespace {
using namespace starfish::cache;
using namespace std::chrono_literals;
using Object = std::array<uint64_t, 128>;
using Ptr = UniqueFarPtr<Object>;
using Clock = std::chrono::steady_clock;
using Kind = design2::temporary_replica::Kind;
constexpr size_t kActiveDomains = starfish::ec_geometry::kTotal;

void check(bool ok, const char *reason) {
  if (!ok) throw std::runtime_error(reason);
}

template <class F>
void await(F ready, std::chrono::seconds timeout, const char *reason) {
  const auto end = Clock::now() + timeout;
  while (!ready()) {
    check(Clock::now() < end, reason);
    std::this_thread::sleep_for(2ms);
  }
}

uint64_t value(size_t id, size_t word) {
  return (id + 1) * 0x9e3779b97f4a7c15ULL ^ (word + 1) * 0xd6e8feb86659fd93ULL;
}

void fill(Ptr &ptr, size_t id, uint32_t owner) {
  RootDereferenceScope scope;
  auto view = ptr.allocate_lite_uninitialized<true>(scope, owner);
  auto &words = *const_cast<Object *>(view.as_ptr());
  for (size_t j = 0; j < words.size(); ++j) words[j] = value(id, j);
}

void verify(const Ptr &ptr, size_t id) {
  RootDereferenceScope scope;
  auto &cache = *starfish::Cache::get_default();
  auto *words = static_cast<const Object *>(cache.sync_fetch(ptr.obj(), scope));
  check(words != nullptr, "null read");
  bool match = true;
  for (size_t j = 0; j < words->size(); ++j) match &= (*words)[j] == value(id, j);
  cache.release_cache(ptr.obj(), false);
  check(match, "incorrect payload");
}

void run(const starfish::rdma::Configure &cfg, const std::filesystem::path &dir,
         bool replica) {
  auto &cache = *starfish::Cache::get_default();
  auto &repair = Design2Probe::repair(cache);
  auto &replicas = Design2Probe::replicas(cache);
  const size_t wave = cfg.client_buffer_size / sizeof(Object);
  check(wave >= 8192 && wave <= 65536, "requires 8..64 MiB client cache");
  const uint32_t owner = cache.register_logical_object();
  std::vector<Ptr> objects(4 * wave);
  std::vector<bool> live(objects.size(), true);
  size_t count = 0;
  auto grow = [&](size_t end) {
    for (; count < end; ++count) fill(objects[count], count, owner);
    std::this_thread::sleep_for(150ms);
  };
  grow(2 * wave);
  if (cfg.ft_incremental_update) {
    // Leave holes inside live groups. Keep untouched peers for readback.
    for (size_t i = 0; i < wave; i += 3) {
      if (objects[i].get_entry().load_state().state != REMOTE) continue;
      objects[i].reset();
      live[i] = false;
    }
    grow(3 * wave);
    std::cout << "fixture updates=" << Design2Probe::updates(cache) << std::endl;
    check(Design2Probe::updates(cache) > 0, "no incremental write admitted");
  }
  if (replica) {
    std::this_thread::sleep_for(11s);  // production profile interval
    grow(4 * wave);
  }
  size_t victim = count;
  uint64_t target = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!live[i]) continue;
    const auto &entry = objects[i].get_entry();
    if (entry.load_state().state != REMOTE || !entry.has_remote()) continue;
    const uint64_t addr = entry.remote_addr();
    if (replica) {
      auto lease = replicas.find(addr);
      if (!lease || lease.kind() != Kind::Replicated) continue;
      for (const auto &copy : lease.copies())
        check(copy.domain < kActiveDomains, "standby used before failure");
      target = lease.copies()[0].domain;
    } else {
      target = addr / cfg.server_buffer_size;
      if (target >= kActiveDomains) continue;
    }
    victim = i;
    break;
  }
  check(victim < count, "no remote victim of requested kind");
  const unsigned failures = cfg.ft_background_rebuild_failures;
  const bool ordered = replica && failures == 2;
  // Remember the identities of live aliases which will lose a copy. For
  // ordered failures, the second read must use one of these exact aliases.
  std::vector<std::pair<size_t, uint64_t>> exposed;
  if (ordered) {
    for (size_t i = 0; i < count; ++i) {
      if (i == victim || !live[i]) continue;
      const auto &entry = objects[i].get_entry();
      if (entry.load_state().state != REMOTE) continue;
      auto lease = replicas.find(entry.remote_addr());
      if (!lease || lease.kind() != Kind::Replicated) continue;
      for (const auto &copy : lease.copies()) {
        if (copy.domain == target) exposed.emplace_back(i, lease.alias());
      }
    }
    check(!exposed.empty(), "no additional replica exposed to first failure");
  }
  std::ofstream request(dir / "request.tmp");
  request << target;
  if (failures == 2 && !ordered) request << ' ' << (target + 1) % kActiveDomains;
  request << '\n';
  request.close();
  check(request.good(), "could not publish request");
  std::filesystem::rename(dir / "request.tmp", dir / "request");
  std::cout << "fixture ready victim=" << victim << " target=" << target
            << " failures=" << failures << std::endl;
  await([&] { return std::filesystem::exists(dir / "injected"); }, 90s,
        "controller did not inject failure");
  verify(objects[victim], victim);
  if (replica) {
    check(replicas.stats_snapshot().surviving_reads > 0, "no surviving read");
  } else {
    check(Design2Probe::decoded(cache) > 0, "no foreground decode");
  }
  if (ordered) {
    size_t converted = count;
    size_t second = 0;
    uint64_t identity = 0;
    await([&] {
      const auto stats = replicas.stats_snapshot();
      if (stats.repairs_succeeded == 0 ||
          !(stats.conversions_whole_objects || stats.conversions_packed_objects))
        return false;
      for (const auto &[i, alias] : exposed) {
        const auto &entry = objects[i].get_entry();
        if (entry.load_state().state != REMOTE || entry.remote_addr() != alias)
          continue;
        auto lease = replicas.find(alias);
        if (!lease || lease.kind() != Kind::ErasureCoded) continue;
        const auto ep = cfg.map_remote_addr(lease.ec_address()).first;
        if (ep >= kActiveDomains || ep == target) continue;
        converted = i;
        second = ep;
        identity = alias;
        return true;
      }
      std::this_thread::sleep_for(100ms);
      return false;
    }, 120s, "no converted alias from the failed replica set");
    std::ofstream next(dir / "request2.tmp");
    next << second << '\n';
    next.close();
    check(next.good(), "could not publish second request");
    std::filesystem::rename(dir / "request2.tmp", dir / "request2");
    std::cout << "fixture converted alias=" << identity << " victim=" << converted
              << " second_target=" << second << std::endl;
    await([&] { return std::filesystem::exists(dir / "injected2"); }, 90s,
          "controller did not inject second failure");
    check(objects[converted].get_entry().remote_addr() == identity,
          "converted alias changed before read");
    verify(objects[converted], converted);
    std::cout << "fixture converted_read_pass alias=" << identity << std::endl;
  } else if (failures == 2) {
    // Trigger detection even if decode happened to pick four survivors.
    for (size_t i = 0; i < count; ++i) {
      if (!live[i]) continue;
      const auto &entry = objects[i].get_entry();
      if (entry.load_state().state != REMOTE ||
          entry.remote_addr() / cfg.server_buffer_size != (target + 1) % kActiveDomains)
        continue;
      verify(objects[i], i);
      break;
    }
  }
  await([&] { return repair.failed.load() || repair.fully_rebuilt.load(); },
        120s, "background repair stalled");
  check(!repair.failed.load() && repair.completed.load() > 0,
        "repair did not rebuild live stripes");
  if (replica) {
    await([&] {
      auto stats = replicas.stats_snapshot();
      return stats.conversions_whole_objects + stats.conversions_packed_groups +
             stats.conversions_split_objects > 0;
    }, 110s, "no Rep to EC conversion");
  }
  size_t verified = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!live[i]) continue;
    verify(objects[i], i);
    ++verified;
  }
  check(Design2Probe::redirected(cache) > 0, "no read through rebuilt location");
  std::cout << "fixture pass verified_objects=" << verified
            << " decoded=" << Design2Probe::decoded(cache)
            << " redirected=" << Design2Probe::redirected(cache)
            << " rebuilt=" << repair.completed.load()
            << " repair_bytes=" << repair.write_bytes.load() << std::endl;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 4 || (std::string(argv[3]) != "ec" &&
                    std::string(argv[3]) != "rep")) {
    std::cerr << "usage: test_design2_rdma CLIENT_CONFIG CONTROL_DIR ec|rep\n";
    return 2;
  }
  starfish::rdma::Configure cfg;
  cfg.from_file(argv[1]);
  if (!cfg.ft_background_rebuild || !cfg.is_ec_batch_mode() ||
      !cfg.behavior_group || cfg.server_count != kActiveDomains + cfg.ft_background_rebuild_failures)
    return 2;
  starfish::runtime_init(cfg);
  int result = 0;
  try {
    run(cfg, argv[2], std::string(argv[3]) == "rep");
  } catch (const std::exception &ex) {
    std::cerr << "fixture fail " << ex.what() << std::endl;
    result = 1;
  }
  starfish::runtime_quiesce_cache();
  starfish::runtime_destroy();
  return result;
}
