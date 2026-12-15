#pragma once

#include <cstdint>

#include "lib/debug.hpp"
#include "mm/cache/entry.hpp"

namespace starfish::cache::try_evict_detail {

inline constexpr std::uint32_t kRetryLimit = 4096;

inline bool retry_limit_reached(std::uint32_t retry_count) noexcept {
  return retry_count > kRetryLimit;
}

// A targeted recipe eviction enters with Entry::invalid already owned by its
// caller. On retry exhaustion release only that move-lock bit, preserving all
// other state. The ordinary unheld path deliberately has no Entry side effect.
inline EntryState retry_limit_exit(FarObjectEntry *entry,
                                   bool entry_lock_held) noexcept {
  if (!entry_lock_held) return BUSY;
  ASSERT(entry != nullptr);
  for (;;) {
    auto locked = entry->load_state(std::memory_order_acquire);
    if (!locked.invalid) return BUSY;
    auto unlocked = locked;
    unlocked.invalid = 0;
    if (entry->cas_state_strong(locked, unlocked)) return BUSY;
  }
}

}  // namespace starfish::cache::try_evict_detail
