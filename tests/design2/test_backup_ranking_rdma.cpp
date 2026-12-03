#include "lib/control.hpp"
#include "mm/cache/accessor.hpp"
#include "mm/cache/cache.hpp"
#include "transport/rdma/config.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using starfish::cache::RootDereferenceScope;
using starfish::cache::UniqueFarPtr;
using starfish::cache::REMOTE;

constexpr size_t kLowBytes = 16 * 1024;
constexpr size_t kHighBytes = 4 * 1024;
constexpr size_t kPressureCount = 2048;
using Low = std::array<uint8_t, kLowBytes>;
using High = std::array<uint8_t, kHighBytes>;
constexpr uint8_t kLowValue = 0x29;
constexpr uint8_t kHighValue = 0x5b;

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename T>
bool remote(const UniqueFarPtr<T> &object) {
  const auto &entry = object.get_entry();
  return entry.load_state().state == REMOTE && entry.has_remote();
}

template <typename T>
bool retained(const UniqueFarPtr<T> &object) {
  const auto &entry = object.get_entry();
  return entry.has_remote_backup_reservation() && entry.has_remote();
}

template <typename T>
void allocate(UniqueFarPtr<T> &object, uint32_t owner, uint8_t value) {
  RootDereferenceScope scope;
  auto view = object.template allocate_lite_uninitialized<false>(scope, owner);
  std::memset(const_cast<T *>(view.as_ptr()), value, sizeof(T));
}

template <typename T>
void read(const UniqueFarPtr<T> &object, uint8_t expected) {
  RootDereferenceScope scope;
  auto *cache = starfish::Cache::get_default();
  const auto *bytes =
      static_cast<const uint8_t *>(cache->sync_fetch(object.obj(), scope));
  require(bytes != nullptr, "read did not return a local access");
  const bool payload_matches = std::all_of(
      bytes, bytes + sizeof(T), [expected](uint8_t byte) { return byte == expected; });
  cache->release_cache(object.obj(), false);
  require(payload_matches, "payload changed under backup pressure");
}

void evict_both(const UniqueFarPtr<Low> &low, const UniqueFarPtr<High> &high) {
  // Fill both target size classes so a partly filled thread-local region
  // cannot keep either target out of the evacuator. The pressure objects
  // have no logical owner and leave both target profiles untouched.
  std::vector<UniqueFarPtr<Low>> large(kPressureCount);
  std::vector<UniqueFarPtr<High>> small(kPressureCount);
  for (size_t i = 0; i < kPressureCount; ++i) {
    if (i % 32 == 0 && remote(low) && remote(high)) return;
    allocate(large[i], 0, 0x5d);
    allocate(small[i], 0, 0x5d);
  }
  require(remote(low) && remote(high), "pressure did not evict both targets");
}

void run() {
  auto *cache = starfish::Cache::get_default();
  const uint32_t low_owner = cache->register_logical_object();
  const uint32_t high_owner = cache->register_logical_object();
  require(low_owner != 0 && high_owner != 0,
          "logical group registration is required");
  UniqueFarPtr<Low> low;
  UniqueFarPtr<High> high;
  allocate(low, low_owner, kLowValue);
  allocate(high, high_owner, kHighValue);
  cache->record_logical_object_allocation(low_owner, 1, kLowBytes);
  cache->record_logical_object_allocation(high_owner, 1, kHighBytes);
  require(!low.get_entry().is_resident_local() &&
              !high.get_entry().is_resident_local(),
          "the two targets must be evictable");
  evict_both(low, high);

  // Train the high group's clean-refetch history without reading the low group.
  for (size_t i = 0; i < 3; ++i) {
    read(high, kHighValue);
    evict_both(low, high);
  }

  read(low, kLowValue);
  require(retained(low), "the low-benefit group did not fill the backup budget");
  require(remote(high), "the high-benefit group must fetch from remote");
  const auto before = cache->simple_resident_state_snapshot();
  require(before.backup_used_bytes == kLowBytes, "budget is not exactly full");

  read(high, kHighValue);
  require(retained(high), "the high-benefit group did not obtain a backup");
  require(!retained(low),
          "the low-benefit backup survived the higher-priority fetch");
  const auto after = cache->simple_resident_state_snapshot();
  require(after.backup_used_bytes == kHighBytes,
          "unexpected backup accounting after replacement");

  evict_both(low, high);
  read(low, kLowValue);
  read(high, kHighValue);
  std::cout << "backup_ranking_rdma status=pass reclaimed_bytes=" << kLowBytes
            << " admitted_bytes=" << kHighBytes << " readback=both\n";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: test_backup_ranking_rdma <client-config>\n";
    return 2;
  }
  starfish::rdma::Configure config;
  config.from_file(argv[1]);
  if (config.ft_enabled() || !config.exclusive_cache ||
      !config.enable_selective_backup || config.remote_backup_mode != "ranked" ||
      config.client_buffer_size != 16 * 1024 * 1024 ||
      config.local_resident_budget_bytes != 0 ||
      config.enable_region_resident_placement ||
      config.remote_backup_budget_bytes != kLowBytes ||
      config.logical_object_profile_sample_shift != 0 ||
      config.remote_backup_profile_window_events != 1) {
    std::cerr << "requires nonFT ranked backup, a 16 MiB local cache, no Resident "
                 "allocation, a 16 KiB backup budget, exact sampling, and a "
                 "one-event profile window\n";
    return 2;
  }
  starfish::runtime_init(config);
  int status = 0;
  try {
    run();
  } catch (const std::exception &error) {
    std::cerr << "backup_ranking_rdma status=fail detail=" << error.what() << '\n';
    status = 1;
  }
  starfish::runtime_quiesce_cache();
  starfish::runtime_destroy();
  return status;
}
