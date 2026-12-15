#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace starfish::allocator {

// Advisory pressure only. Allocation and eviction still check the requested
// bin, the physical Region budget, and the entry's publication state.
struct EvacuationWindow {
  struct Percentages {
    std::size_t low, high, release;
  };
  enum class Basis { Heap, Streaming, Empty };

  std::int64_t available, low, high, release;
  Basis basis = Basis::Heap;

  constexpr bool should_start() const {
    return basis != Basis::Empty && available <= low;
  }

  constexpr bool need_evacuate(bool waiting) const {
    // Keep the legacy strict allocation threshold outside demand placement.
    // For Streaming, wake at equality so a region-sized step cannot miss it.
    return waiting || (basis == Basis::Heap ? available < low : should_start());
  }

  constexpr bool high_ready() const { return available >= high; }
  constexpr bool release_ready() const {
    return basis != Basis::Empty && available >= release;
  }

  // allocatable excludes any protected, uncommitted Resident space. Public
  // holes in existing Resident regions are still counted and come out once.
  static constexpr EvacuationWindow streaming(
      std::int64_t allocatable, std::int64_t resident_holes,
      std::size_t heap_regions, std::size_t protected_regions,
      std::size_t region_bytes, Percentages pct) {
    if (protected_regions >= heap_regions)
      return {0, 0, 0, 0, Basis::Empty};
    const auto capacity = static_cast<std::int64_t>(
        (heap_regions - protected_regions) * region_bytes);
    // These counters change independently while regions are transferred.
    const auto supply = std::max<std::int64_t>(0, allocatable) -
                        std::max<std::int64_t>(0, resident_holes);
    auto threshold = [capacity](std::int64_t percent) {
      return (capacity / 100) * percent + (capacity % 100) * percent / 100;
    };
    return {std::clamp<std::int64_t>(supply, 0, capacity),
            threshold(pct.low), threshold(pct.high), threshold(pct.release),
            Basis::Streaming};
  }
};

}  // namespace starfish::allocator
