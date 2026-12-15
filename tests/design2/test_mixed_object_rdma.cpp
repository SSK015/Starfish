// Manual six-server regression. Like ChunkedGraph, grow the vector without
// reserving it, so entries move during real eviction and address publication.
// Run test_mixed_object_rdma CLIENT_CONFIG WAVES with a 512 MiB client cache,
// 4 GiB per server and 6 waves. No failure-injection controller is needed.
#include "lib/control.hpp"
#include "mm/cache/cache.hpp"
#include "mm/cache/accessor.hpp"
#include "transport/rdma/config.hpp"
#include "async/fork_join.hpp"
#include "profiling/stats.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <thread>
#include <vector>

namespace {
using namespace starfish;
using namespace starfish::cache;
using Ptr = UniqueFarPtr<void>;

size_t bytes_for(size_t i) {
  constexpr size_t sizes[] = {
      4, 28, 32, 36, 96, 132, 508, 512, 1020, 1024, 2044, 2048, 4068,
      4072, 4076, 4080, 4092, 4096, 4100, 4116, 4132, 4180, 4300, 4512,
      5004, 5188, 6144, 8168, 8192, 8196, 11116, 15120, 16384, 18948,
      20480, 27952, 32768, 49148, 65535, 65536, 65537, 80164, 131072, 229352};
  return i % 11 ? 4072 : sizes[(i / 11) % std::size(sizes)];
}

uint32_t word(size_t i, size_t pos, unsigned version) {
  return static_cast<uint32_t>((i + 1) * 0xa3867c71u) ^
         static_cast<uint32_t>((pos + 1) * 0xd6e8feb9u) ^
         (version * 0x8f3bb721u);
}

void fill(uint32_t *data, size_t i, size_t bytes, unsigned version) {
  for (size_t k = 0; k < bytes / 4; ++k) data[k] = word(i, k, version);
  if (bytes % 4) {
    const auto tail = word(i, bytes / 4, version);
    std::memcpy(data + bytes / 4, &tail, bytes % 4);
  }
}

bool matches(const uint32_t *data, size_t i, size_t bytes, unsigned version) {
  for (size_t k = 0; k < bytes / 4; ++k)
    if (data[k] != word(i, k, version)) return false;
  const auto tail = word(i, bytes / 4, version);
  return bytes % 4 == 0 || !std::memcmp(data + bytes / 4, &tail, bytes % 4);
}

int run(const rdma::Configure &cfg, unsigned waves) {
  std::vector<Ptr> objects;
  size_t live_bytes = 0;
  while (live_bytes < waves * cfg.client_buffer_size) {
    RootDereferenceScope scope;
    Ptr object;
    const size_t i = objects.size(), n = bytes_for(i);
    {
      auto a = object.allocate_lite<true>(n, scope).as<uint32_t>();
      fill(a.as_ptr(), i, n, 0);
    }
    objects.push_back(std::move(object));
    live_bytes += n;
  }
  std::fprintf(stderr, "mixed built objects=%zu payload=%zu\n",
               objects.size(), live_bytes);
  std::atomic_size_t errors{}, checked{}, remote{}, wide_remote{};
  // Cross a real policy window without changing any profile predicates.
  if (std::getenv("STARFISH_TEST_PROFILE_WINDOW"))
    std::this_thread::sleep_for(std::chrono::seconds(11));
  profile::start_work();
  for (size_t pass = 0; pass < 3; ++pass) {
    std::atomic_size_t next{};
    auto visit = [&](size_t) {
      for (;;) {
        const size_t begin = next.fetch_add(64);
        if (begin >= objects.size()) break;
        RootDereferenceScope scope;
        for (size_t j = begin; j < std::min(begin + 64, objects.size()); ++j) {
          const size_t i = pass == 1 ? objects.size() - 1 - j : j;
          const auto &object = objects[i];
          const size_t n = bytes_for(i);
          if (object.size() != n || object.obj().size != n) {
            ++errors;
            continue;
          }
          if (object.get_entry().load_state().state == REMOTE) {
            ++remote;
            if (n >= 65536) ++wide_remote;
          }
          const unsigned version = pass == 2 && i % 7 == 0 ? 1 : 0;
          {
            LiteAccessor<uint32_t> a(object, scope);
            if (!matches(a.as_ptr(), i, n, version) && errors.fetch_add(1) < 8)
              std::fprintf(stderr, "mixed error pass=%zu id=%zu bytes=%zu\n",
                           pass, i, n);
          }
          if (pass == 1 && i % 7 == 0) {
            LiteAccessor<uint32_t, true> a(objects[i], scope);
            fill(a.as_ptr(), i, n, 1);
          }
          ++checked;
        }
      }
    };
    uthread::fork_join(2 * cfg.max_thread_cnt, visit);
    std::fprintf(stderr,
                 "mixed pass=%zu checked=%zu remote=%zu wide_remote=%zu errors=%zu\n",
                 pass, checked.load(), remote.load(), wide_remote.load(),
                 errors.load());
  }
  profile::end_work();
  runtime_quiesce_cache();
  const auto expected = 3 * objects.size();
  objects.clear();
  const auto remaining = allocator::remote::remote_global_heap.get_used_bytes();
  std::fprintf(stderr, "mixed teardown remaining_bytes=%zu\n", size_t(remaining));
  return errors || !wide_remote || checked != expected || remaining != 0;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  starfish::rdma::Configure cfg;
  cfg.from_file(argv[1]);
  const auto waves = std::strtoul(argv[2], nullptr, 10);
  if (waves < 3 || waves > 16 || !cfg.is_ec_batch_mode()) return 2;
  starfish::runtime_init(cfg);
  const int result = run(cfg, waves);
  starfish::runtime_destroy();
  return result;
}
