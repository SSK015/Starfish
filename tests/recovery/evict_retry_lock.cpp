#include "mm/evacuator/evict_retry_lock.hpp"

#include <cstdint>
#include <iostream>

namespace {

#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::cerr << "check failed: " << #condition << " at " << __FILE__      \
                << ':' << __LINE__ << '\n';                                \
      return false;                                                          \
    }                                                                        \
  } while (false)

bool test_retry_limit_boundary_and_preheld_release() {
  using starfish::cache::BUSY;
  using starfish::cache::FarObjectEntry;
  using namespace starfish::cache::try_evict_detail;

  CHECK(!retry_limit_reached(kRetryLimit));
  CHECK(retry_limit_reached(kRetryLimit + 1));

  FarObjectEntry held;
  held.reset<true>(reinterpret_cast<void *>(0x1000),
                   FarObjectEntry::RemoteAddrInvalid48, sizeof(std::uint64_t));
  auto locked = held.load_state();
  locked.state = starfish::cache::MARKED;
  locked.invalid = 1;
  locked.dirty = 1;
  held.set_state(locked);

  CHECK(retry_limit_exit(&held, true) == BUSY);
  const auto after_release = held.load_state();
  CHECK(!after_release.invalid);
  CHECK(after_release.state == starfish::cache::MARKED);
  CHECK(after_release.dirty);

  // A normal evacuator call does not own the move lock and must not clear an
  // invalid bit that belongs to another transition.
  FarObjectEntry unheld;
  unheld.reset<true>(reinterpret_cast<void *>(0x2000),
                     FarObjectEntry::RemoteAddrInvalid48, sizeof(std::uint64_t));
  auto other_owner = unheld.load_state();
  other_owner.state = starfish::cache::MARKED;
  other_owner.invalid = 1;
  unheld.set_state(other_owner);
  CHECK(retry_limit_exit(&unheld, false) == BUSY);
  const auto still_locked = unheld.load_state();
  CHECK(still_locked.invalid);
  CHECK(still_locked.state == starfish::cache::MARKED);
  return true;
}

}  // namespace

int main() {
  if (!test_retry_limit_boundary_and_preheld_release()) return 1;
  std::cout << "EVICT_RETRY_LOCK_RELEASE_OK\n";
  return 0;
}
