#pragma once

// Erasure-coded (EC) stripe layout for small remote objects.
//
// The layout originated in the design-3 "sponge" prototype. A stripe uses the
// configured number of data and parity shards. Each shard occupies one allocator region. The manager maps object addresses back to their stripe and slot so
// eviction and recovery can locate the corresponding data and parity.
//
// SmallObjectStripeEncoder provides shard encoding and reconstruction. The
// background rebuild workers use it to reconstruct missing shard data.
//
// ec_batch may configure one connected standby endpoint
// (Configure::ft_standby_endpoint).  It is excluded from new stripe/group
// placement until mark_endpoint_dead() observes a failure; existing stripes
// retain their original addresses for recovery.

#include <array>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "profiling/runtime_metadata.hpp"
#include "mm/allocator/region_remote_allocator.hpp"
#include "ft/ec/ec_geometry.hpp"
#include "ft/ec/ec_update_protocol.hpp"
#include "ft/ec/small_object_stripe_codec.hpp"

#include "ft/ec/ec_benchmark_phase.hpp"
#include "profiling/ec_rmw_prepare_trace.hpp"

#include "transport/rdma/config.hpp"
#include "lib/debug.hpp"

namespace starfish::cache {

namespace detail {
// Two-bit states 00 (free) and 11 (dead) have equal bits. Reject the
// other pairs a word at a time, in the same cyclic order as the cursor.
// Dead groups still own their offsets. Free groups need all data shards.
template <class AllFree>
inline uint32_t find_available_group(const std::vector<uint64_t> &states,
                                     uint32_t count, uint32_t cursor,
                                     AllFree &&all_free) {
  constexpr uint32_t per_word = 32;
  constexpr uint64_t low_bits = 0x5555555555555555ULL;
  assert(count == 0 || cursor < count);
  uint32_t remaining = count;
  while (remaining) {
    const uint32_t first = cursor % per_word;
    const uint32_t width =
        std::min({remaining, count - cursor, per_word - first});
    const uint64_t word = states[cursor / per_word] >> (2 * first);
    uint64_t mask =
        ~(word ^ (word >> 1)) & (low_bits >> (64 - 2 * width));
    while (mask) {
      const unsigned bit = std::countr_zero(mask);
      const uint32_t slot = cursor + bit / 2;
      if (((word >> bit) & 1) || all_free(slot)) return slot;
      mask &= mask - 1;
    }
    remaining -= width;
    cursor += width;
    if (cursor == count) cursor = 0;
  }
  return count;
}
}  // namespace detail

// One EC shard is one region.  The value must track the library's region size;
// the static_assert below makes any drift a compile-time error.
inline constexpr size_t SmallObjectStripeShardSize =
    ::starfish::allocator::RegionSize;
static_assert(
    SmallObjectStripeShardSize ==
        ::starfish::rdma::Configure::ft_ec_shard_size_bytes,
    "EC shard size must equal the region size (and ft_small_stripe_shard_size_bytes)");

// Configured geometry: kData data shards + kParity parity shards, one region each.
inline constexpr uint8_t kSmallObjectStripeDataShards =
    static_cast<uint8_t>(::starfish::ec_geometry::kData);
inline constexpr uint8_t kSmallObjectStripeParityShards =
    static_cast<uint8_t>(::starfish::ec_geometry::kParity);
inline constexpr uint8_t kSmallObjectStripeShardCount =
    static_cast<uint8_t>(::starfish::ec_geometry::kTotal);
static_assert(kSmallObjectStripeDataShards == ::starfish::ec_geometry::kData &&
                  kSmallObjectStripeParityShards ==
                      ::starfish::ec_geometry::kParity &&
                  kSmallObjectStripeShardCount == ::starfish::ec_geometry::kTotal,
              "stripe geometry must match the configured RS layout");

// A manager-side snapshot for one single-shard background rebuild.  The
// addresses in original_base remain logical: the manager keeps its existing
// bindings immutable and publishes a replacement only through
// resolve_rebuilt_addr().
struct BackgroundRebuildStripe {
  uint64_t stripe_id = std::numeric_limits<uint64_t>::max();
  uint8_t failed_shard = 0xff;
  uint32_t failed_endpoint = std::numeric_limits<uint32_t>::max();
  uint32_t slot_size = 0;
  uint64_t shard_bytes = 0;
  std::array<uint64_t, kSmallObjectStripeShardCount> original_base{};
  std::array<uint32_t, kSmallObjectStripeShardCount> endpoint{};
  uint64_t live_groups = 0;
  uint64_t live_objects = 0;
  // Valid, durable sealed groups whose codewords contain at least one live
  // object.  This is optional metadata for a worker doing bounded
  // codeword validation; free/dead slots are deliberately not listed.
  std::vector<uint32_t> live_slot_ids;
  BackgroundRebuildStripe() {
    original_base.fill(::starfish::allocator::remote::InvalidRemoteAddr);
    endpoint.fill(std::numeric_limits<uint32_t>::max());
  }
};

// Manager-side metadata for rebuilding one or two failed shard roles from a
// frozen stripe.  original_base/endpoint are immutable logical placement
// snapshots; rebuilt targets are supplied by the external worker and are
// published only after the complete live-set check succeeds.
struct BackgroundRebuildSet {
  uint64_t stripe_id = std::numeric_limits<uint64_t>::max();
  uint32_t slot_size = 0;
  uint64_t shard_bytes = 0;
  std::array<uint64_t, kSmallObjectStripeShardCount> original_base{};
  std::array<uint32_t, kSmallObjectStripeShardCount> endpoint{};
  uint8_t missing_mask = 0;
  uint64_t live_groups = 0;
  uint64_t live_objects = 0;
  std::vector<uint32_t> live_slot_ids;

  BackgroundRebuildSet() {
    original_base.fill(::starfish::allocator::remote::InvalidRemoteAddr);
    endpoint.fill(std::numeric_limits<uint32_t>::max());
  }
};

enum class BackgroundRebuildStatus : uint8_t {
  Skip = 0,
  Busy = 1,
  Ready = 2,
  Unsupported = 3,
};
// Stripe geometry relative to a remote capacity (in shard/region units).
class SmallObjectStripeShardTable {
 public:
  struct Location {
    uint64_t shard_region_id = 0;
    uint32_t slot_id = 0;
    uint32_t slot_size = 0;
    uint64_t slot_offset = 0;
  };

  SmallObjectStripeShardTable() = default;

  SmallObjectStripeShardTable(size_t remote_capacity_bytes, size_t shard_size) {
    init(remote_capacity_bytes, shard_size);
  }

  void init(size_t remote_capacity_bytes, size_t shard_size) {
    assert(shard_size != 0);
    assert((shard_size & (shard_size - 1)) == 0);
    remote_capacity_bytes_ = remote_capacity_bytes;
    shard_size_ = shard_size;
    shard_region_count_ = remote_capacity_bytes / shard_size_;
  }

  bool enabled() const { return shard_region_count_ != 0; }

  size_t remote_capacity_bytes() const { return remote_capacity_bytes_; }
  size_t shard_region_count() const { return shard_region_count_; }
  size_t shard_size() const { return shard_size_; }

  // Number of stripes that fit into the configured remote capacity.
  size_t stripe_count() const {
    return shard_region_count_ / kSmallObjectStripeShardCount;
  }

  // Address reverse mapping step 1: which shard (== region) does an address
  // belong to?  Pure arithmetic, valid for every address inside the stripe
  // range, independent of any runtime state.
  uint64_t shard_region_id_of_addr(uint64_t remote_addr) const {
    if (!enabled() || shard_size_ == 0 ||
        remote_addr >= remote_capacity_bytes_) {
      return kInvalidShardRegionId;
    }
    return remote_addr / shard_size_;
  }

  // Geometric shard label of a *contiguous* shard unit, i.e. of the
  // idealized addressing where shard unit n is simply the n-th 256 KiB extent
  // (so shard slot = n % 6).  This is the convention the prototype used.
  //
  // NOTE: under the region-pair allocator actually in use,
  // RemoteGlobalHeap::allocate_whole_region_on_endpoint() hands out whole
  // 512 KiB regions, so every shard base is at a 512 KiB boundary and its
  // 256 KiB region id is always even.  A stripe's 6 shards therefore live in
  // 6 *distinct* regions and are NOT contiguous, so shard index can no longer
  // be recovered from the region id alone.  The authoritative attribution is
  // the per-region binding table (binding_for_addr / get_slot_layout), which
  // records the exact (stripe_id, shard_idx, bin) for every data shard at
  // allocation time.  The two helpers below are kept only for the geometric
  // convention and must not be used to classify a live address.
  static uint8_t data_shard_index(uint64_t shard_region_id) {
    return static_cast<uint8_t>(shard_region_id % kSmallObjectStripeShardCount);
  }

  static bool is_parity_shard(uint8_t shard_index) {
    return shard_index >= kSmallObjectStripeDataShards;
  }
  // Slot-level decode: object address -> (shard region, slot, offset).
  Location decode(uint64_t remote_addr, uint32_t slot_size) const {
    assert(slot_size != 0);
    assert((slot_size & (slot_size - 1)) == 0);
    assert(shard_size_ != 0);
    assert((shard_size_ % slot_size) == 0);
    assert(remote_addr < remote_capacity_bytes_);
    Location loc;
    loc.shard_region_id = remote_addr / shard_size_;
    loc.slot_offset = remote_addr % shard_size_;
    loc.slot_id = static_cast<uint32_t>(loc.slot_offset / slot_size);
    loc.slot_size = slot_size;
    return loc;
  }

  static bool size_is_supported(const ::starfish::rdma::Configure &config,
                                size_t size) {
    return config.ft_small_object(size);
  }

  static constexpr uint64_t kInvalidShardRegionId =
      std::numeric_limits<uint64_t>::max();

 private:
  size_t remote_capacity_bytes_ = 0;
  size_t shard_size_ = 0;
  size_t shard_region_count_ = 0;
};

class SmallObjectStripeManager {
 public:
  using BackgroundRebuildStripe = ::starfish::cache::BackgroundRebuildStripe;
  using BackgroundRebuildSet = ::starfish::cache::BackgroundRebuildSet;
  using BackgroundRebuildStatus = ::starfish::cache::BackgroundRebuildStatus;
  using View = BackgroundRebuildStripe;
#ifdef STARFISH_REBUILD_TEST_HOOK
  inline static void (*background_test_after_create)(SmallObjectStripeManager *,
                                                     uint64_t) = nullptr;
#endif
  // Aggregate counters only: do not collect example objects on the hot path.
  struct SpaceUsage {
    // Active means sealed or in-progress.  A dead group is retained as a
    // reusable reservation and is reported separately below.
    uint64_t occupied_group_bytes = 0;
    uint64_t sealed_group_bytes = 0;
    uint64_t live_payload_bytes = 0;
    uint64_t live_data_slot_bytes = 0;
    // Short name used by the reporting layer; equal to
    // live_data_slot_bytes in every snapshot.
    uint64_t live_slot_bytes = 0;
    uint64_t parity_bytes = 0;
    uint64_t trapped_hole_bytes = 0;
    uint64_t padding_bytes = 0;
    std::array<uint64_t, kSmallObjectStripeDataShards + 1> group_counts_by_live{};
    uint64_t split_groups = 0;
    uint64_t in_progress_groups = 0;
    uint64_t reusable_groups = 0;
    uint64_t reusable_group_bytes = 0;
    uint64_t reserved_stripe_bytes = 0;
    uint64_t unknown_payload_objects = 0;
    uint64_t sealed_small_groups = 0;
    std::vector<uint64_t> endpoint_occupied_bytes;
  };

 private:
  static constexpr uint8_t kDataShards = kSmallObjectStripeDataShards;
  static constexpr uint8_t kParityShards = kSmallObjectStripeParityShards;
  static constexpr uint8_t kShardCount = kSmallObjectStripeShardCount;
  static constexpr uint64_t kInvalidStripeId =
      std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kInvalidRemoteAddr =
      ::starfish::allocator::remote::InvalidRemoteAddr;
  static constexpr uint64_t kBitsPerWord = 64;
  static constexpr uint64_t kInvalidBinding =
      std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kStripeIdMask = (1ULL << 48) - 1ULL;

  struct Bitmap {
    std::vector<uint64_t> words;
    size_t next_word = 0;

    void init_full(size_t bit_count) {
      size_t word_count = (bit_count + kBitsPerWord - 1) / kBitsPerWord;
      words.assign(word_count, std::numeric_limits<uint64_t>::max());
      next_word = 0;
      if (bit_count == 0 || word_count == 0) return;
      size_t valid_bits = bit_count % kBitsPerWord;
      if (valid_bits != 0) {
        words[word_count - 1] = (1ULL << valid_bits) - 1ULL;
      }
    }

    void init_empty(size_t bit_count) {
      size_t word_count = (bit_count + kBitsPerWord - 1) / kBitsPerWord;
      words.assign(word_count, 0);
      next_word = 0;
    }

    bool test(size_t bit) const {
      return (words[bit / kBitsPerWord] & (1ULL << (bit % kBitsPerWord))) != 0;
    }

    void set(size_t bit) {
      size_t word_idx = bit / kBitsPerWord;
      words[word_idx] |= (1ULL << (bit % kBitsPerWord));
      next_word = word_idx;
    }

    void reset(size_t bit) {
      words[bit / kBitsPerWord] &= ~(1ULL << (bit % kBitsPerWord));
    }

    bool any_set() const {
      for (uint64_t word : words) {
        if (word != 0) return true;
      }
      return false;
    }

    bool find_and_reset(size_t *bit_out) {
      if (words.empty()) return false;
      for (size_t i = 0; i < words.size(); i++) {
        size_t word_idx = next_word + i;
        if (word_idx >= words.size()) {
          word_idx -= words.size();
        }
        uint64_t word = words[word_idx];
        if (word == 0) continue;
        int bit = __builtin_ffsl(word);
        assert(bit > 0);
        size_t bit_idx = word_idx * kBitsPerWord + static_cast<size_t>(bit - 1);
        words[word_idx] = word & ~(1ULL << (bit - 1));
        if (words[word_idx] == 0) {
          next_word = word_idx + 1;
          if (next_word >= words.size()) {
            next_word = 0;
          }
        } else {
          next_word = word_idx;
        }
        *bit_out = bit_idx;
        return true;
      }
      return false;
    }

    // Find a set bit without changing bitmap.  Candidate bitmaps are
    // protected by their stripe mutex, so this gives indexed reuse a
    // bounded cursor walk without an object/slot table scan.
    bool find_set(size_t start, size_t *bit_out) const {
      if (words.empty() || bit_out == nullptr) return false;
      const size_t word_count = words.size();
      const size_t first_word = (start / kBitsPerWord) % word_count;
      const size_t first_bit = start % kBitsPerWord;
      for (size_t i = 0; i < word_count; i++) {
        const size_t word_idx = (first_word + i) % word_count;
        uint64_t word = words[word_idx];
        if (i == 0 && first_bit != 0) {
          word &= ~((1ULL << first_bit) - 1ULL);
        }
        if (word == 0) continue;
        const int bit = __builtin_ctzll(word);
        *bit_out = word_idx * kBitsPerWord + static_cast<size_t>(bit);
        return true;
      }
      // With one word, the loop above masks bits before `start` and
      // never visits that same word again. Complete the wraparound
      // explicitly; otherwise a lone candidate below the cursor could
      // remain unreachable forever.
      if (first_bit != 0) {
        const uint64_t word = words[first_word] & ((1ULL << first_bit) - 1ULL);
        if (word != 0) {
          const int bit = __builtin_ctzll(word);
          *bit_out = first_word * kBitsPerWord + static_cast<size_t>(bit);
          return true;
        }
      }
      return false;
    }
  };

  // Reuse keys are the six semantic behavior groups used by ec_batch.  The
  // key is intentionally fixed-size: index construction happens before the
  // first Work phase and never allocates on the RMW hot path.
  static constexpr uint8_t kReuseBehaviorGroupCount = 6;

  // Manager-wide stripe summary.  Bits are published with release ordering
  // after a per-stripe candidate bit is set, and cleared only while holding
  // that stripe's mutex.  A stale set bit is harmless; begin_slot_reuse_*()
  // revalidates under the same mutex before reserving.
  struct AtomicBitmap {
    std::unique_ptr<std::atomic<uint64_t>[]> words;
    // Used only by normal 2PC. Each stripe's bit changes under its own
    // mutex, so only the first/last matching hole updates this count.
    std::atomic<size_t> update_stripes{0};
    size_t word_count = 0;
    size_t bit_count = 0;

    void init(size_t bits) {
      bit_count = bits;
      update_stripes.store(0, std::memory_order_relaxed);
      word_count = (bits + kBitsPerWord - 1) / kBitsPerWord;
      words.reset(word_count == 0 ? nullptr
                                  : new std::atomic<uint64_t>[word_count]);
      for (size_t i = 0; i < word_count; i++) {
        words[i].store(0, std::memory_order_relaxed);
      }
    }

    bool test(size_t bit) const {
      return bit < bit_count &&
             (words[bit / kBitsPerWord].load(std::memory_order_relaxed) &
              (uint64_t{1} << (bit % kBitsPerWord))) != 0;
    }

    void set(size_t bit) {
      if (bit >= bit_count || word_count == 0) return;
      words[bit / kBitsPerWord].fetch_or(1ULL << (bit % kBitsPerWord),
                                         std::memory_order_release);
    }

    void reset(size_t bit) {
      if (bit >= bit_count || word_count == 0) return;
      words[bit / kBitsPerWord].fetch_and(~(1ULL << (bit % kBitsPerWord)),
                                          std::memory_order_release);
    }

    bool find_set(size_t start, size_t *bit_out) const {
      if (word_count == 0 || bit_out == nullptr) return false;
      const size_t first_word = (start / kBitsPerWord) % word_count;
      const size_t first_bit = start % kBitsPerWord;
      for (size_t i = 0; i < word_count; i++) {
        const size_t word_idx = (first_word + i) % word_count;
        uint64_t word = words[word_idx].load(std::memory_order_acquire);
        if (i == 0 && first_bit != 0) {
          word &= ~((1ULL << first_bit) - 1ULL);
        }
        if (word == 0) continue;
        const int bit = __builtin_ctzll(word);
        const size_t candidate =
            word_idx * kBitsPerWord + static_cast<size_t>(bit);
        if (candidate < bit_count) {
          *bit_out = candidate;
          return true;
        }
      }
      // Complete one-word wraparound; see Bitmap::find_set().
      if (first_bit != 0) {
        const uint64_t word =
            words[first_word].load(std::memory_order_acquire) &
            ((1ULL << first_bit) - 1ULL);
        if (word != 0) {
          const int bit = __builtin_ctzll(word);
          const size_t candidate =
              first_word * kBitsPerWord + static_cast<size_t>(bit);
          if (candidate < bit_count) {
            *bit_out = candidate;
            return true;
          }
        }
      }
      return false;
    }
  };

  // Both packed layouts keep a member table under the stripe mutex.
  struct PackedGroup {
    uint32_t member_stride = 0;
    uint32_t members_per_shard = 0;
    uint32_t live_members = 0;
    uint32_t behavior_group = 0;
    uint32_t member_scan_ordinal = 0;
    bool reuse_candidate_published = false;
    std::array<uint32_t, kDataShards> live_per_shard{};
    std::vector<uint32_t> member_bytes;
    std::vector<uint32_t> retired_member_bytes;

    size_t member_index(uint8_t shard, uint64_t offset) const {
      if (offset % member_stride != 0 ||
          offset / member_stride >= members_per_shard) {
        return member_bytes.size();
      }
      return shard * members_per_shard + offset / member_stride;
    }
  };

  // Under stripe.mutex, a page of equal nonzero lengths needs just one
  // value and a presence mask per group. Presence includes tombstones: a
  // retired segment retains its length for 2PC, unlike a never-written hole.
  // The independent unknown mask still describes live estimates only.
  class GroupPayloadSizes {
    static constexpr size_t kGroups = 64;
    using Row = std::array<uint32_t, kDataShards>;
    struct Page {
      uint32_t common = 0;
      std::unique_ptr<Row[]> rows;
    };
    std::unique_ptr<Page[]> pages_;
    std::unique_ptr<uint8_t[]> present_;
    size_t count_ = 0;

    size_t page_size(size_t page) const {
      return std::min(kGroups, count_ - page * kGroups);
    }

    // Expand only at seal or before a reservation. Never shrink: other
    // slots in this page may already have pending generation-fenced writes.
    bool expand(size_t page) {
      auto &p = pages_[page];
      if (p.rows) return true;
      const size_t count = page_size(page);
      std::unique_ptr<Row[]> rows(new (std::nothrow) Row[count]{});
      if (!rows) return false;
      for (size_t i = 0; i < count; ++i) {
        const auto mask = present_[page * kGroups + i];
        for (uint8_t shard = 0; shard < kDataShards; ++shard)
          if (mask & (1u << shard)) rows[i][shard] = p.common;
      }
      p.rows = std::move(rows);
      return true;
    }

   public:
    bool init(size_t count) {
      const size_t pages = (count + kGroups - 1) / kGroups;
      std::unique_ptr<Page[]> directory(new (std::nothrow) Page[pages]);
      std::unique_ptr<uint8_t[]> masks(new (std::nothrow) uint8_t[count]{});
      if (!directory || !masks) return false;
      pages_ = std::move(directory);
      present_ = std::move(masks);
      count_ = count;
      return true;
    }

    size_t size() const { return count_; }

    uint64_t allocated_bytes() const {
      const size_t pages = (count_ + kGroups - 1) / kGroups;
      uint64_t bytes = pages * sizeof(Page) + count_ * sizeof(uint8_t);
      for (size_t i = 0; i < pages; ++i)
        if (pages_[i].rows) bytes += page_size(i) * sizeof(Row);
      return bytes;
    }

    void clear(size_t slot) {
      auto &page = pages_[slot / kGroups];
      if (page.rows)
        page.rows[slot % kGroups].fill(0);
      else
        present_[slot] = 0;
    }

    // Packed fragment totals can change on any member release, so always
    // provision these pages at seal. No partial row is visible on failure.
    bool seal(size_t slot, const Row &row, bool packed = false) {
      auto &page = pages_[slot / kGroups];
      if (!page.rows && !packed) {
        uint32_t common = page.common;
        uint8_t present = 0;
        bool mixed = false;
        for (uint8_t shard = 0; shard < kDataShards; ++shard) {
          if (!row[shard]) continue;
          if (!common) common = row[shard];
          if (row[shard] != common) {
            mixed = true;
            break;
          }
          present |= static_cast<uint8_t>(1u << shard);
        }
        if (!mixed) {
          page.common = common;
          present_[slot] = present;
          return true;
        }
      }
      if (!expand(slot / kGroups)) return false;
      page.rows[slot % kGroups] = row;
      return true;
    }

    uint32_t get(size_t slot, uint8_t shard) const {
      const auto &page = pages_[slot / kGroups];
      if (page.rows) return page.rows[slot % kGroups][shard];
      return present_[slot] & (1u << shard) ? page.common : 0;
    }

    bool reserve(size_t slot, uint32_t value) {
      auto &page = pages_[slot / kGroups];
      if (page.rows || page.common == value) return true;
      if (!page.common) {
        page.common = value;
        return true;
      }
      return expand(slot / kGroups);
    }

    bool fits(size_t slot, uint32_t value) const {
      const auto &page = pages_[slot / kGroups];
      return page.rows || page.common == value;
    }

    void set(size_t slot, uint8_t shard, uint32_t value) {
      assert(value && fits(slot, value));
      auto &page = pages_[slot / kGroups];
      if (page.rows)
        page.rows[slot % kGroups][shard] = value;
      else
        present_[slot] |= static_cast<uint8_t>(1u << shard);
    }

    uint32_t &packed(size_t slot, uint8_t shard) {
      auto &page = pages_[slot / kGroups];
      assert(page.rows);
      return page.rows[slot % kGroups][shard];
    }
  };

  struct Stripe {
    uint64_t stripe_id = kInvalidStripeId;
    // Placement and group-only status are immutable after publication.
    bool group_stripe = false;
    // Protected by recovery_replacement_mutex_, not the stripe mutex.
    bool recovery_replacement_credited = false;
    uint16_t bin = 0;
    uint32_t slot_size = 0;
    uint32_t slots_per_shard = 0;
    uint32_t live_count = 0;
    uint32_t dead_count = 0;
    uint32_t free_count = 0;
    uint8_t next_data_shard = 0;
    bool in_pool = false;
    // --- slot-group metadata (EC group allocation; lazily materialised) --
    // group_state_words is the group state bitmap: 2 bits per slot_id
    // (slot_id -> bits [2*slot_id, 2*slot_id+1]); group_live_mask holds the
    // Data-shard live mask per slot_id (bit i = data shard i).
    bool in_group_pool = false;
    uint32_t next_group_slot = 0;   // group allocation cursor
    uint32_t reuse_scan_slot = 0;   // bounded retired-slot scan cursor
    uint32_t group_dead_count = 0;  // dead groups, reusable as a whole
    std::array<uint32_t, kShardCount> shard_endpoint{};
    std::vector<uint64_t> group_state_words;
    std::vector<uint8_t> group_live_mask;
    // A slot-reuse transaction reserves one retired data bit without
    // changing the committed live mask.  The coordinator publishes the
    // bit only after its three absolute writes have reached terminal
    // completion.  Keeping this separate is what prevents a pending
    // target from being mistaken for a readable object or a dead group.
    std::vector<uint8_t> group_pending_mask;
    std::vector<uint8_t> group_durable;
    std::vector<uint32_t> group_behavior_group;
    std::vector<uint64_t> group_generation;
    // Live *object* counter per slot_id: how many of the group's data
    // segments still hold an object.  Maintained together with
    // group_live_mask (count == popcount(mask)) by seal_slot_group /
    // release_group_object / mark_dead_group.
    std::vector<uint8_t> group_live_objects;
    // A split object owns all data fragments as one public object.
    // The live mask contains all data shards; this metadata distinguishes split
    // ownership from an ordinary batch with holes.
    std::vector<uint8_t> group_is_split;
    // Payload accounting is group-local so release can subtract the
    // exact object size without an address-keyed table or a global lock.
    GroupPayloadSizes group_payload_sizes;
    std::vector<uint8_t> group_payload_unknown;
    std::unordered_map<uint32_t, PackedGroup> packed_groups;
    std::atomic<bool> has_packed_groups{false};
    // Per-stripe accounting.  All fields below are plain values and are
    // read/written only while this stripe's existing mutex is held.
    uint64_t occupied_group_bytes = 0;
    // Observer mirror: updated with the same modular group reservation
    // transitions, read without stripe.mutex during Work sampling.
    std::atomic<uint64_t> observer_occupied_group_bytes{0};
    uint64_t sealed_group_bytes = 0;
    uint64_t live_payload_bytes = 0;
    uint64_t live_data_slot_bytes = 0;
    uint64_t parity_bytes = 0;
    uint64_t trapped_hole_bytes = 0;
    uint64_t padding_bytes = 0;
    std::array<uint64_t, kSmallObjectStripeDataShards + 1> group_counts_by_live{};
    uint64_t split_groups = 0;
    uint64_t in_progress_groups = 0;
    uint64_t reusable_groups = 0;
    uint64_t unknown_payload_objects = 0;
    uint64_t sealed_small_groups = 0;
    // Set (never cleared) when group metadata is materialised for this
    // stripe, so the group-aware release can tell "this stripe never served
    // a group" without taking the stripe mutex.
    std::atomic<bool> has_groups{false};
    // Conservative fast-path hint for begin_slot_reuse().  It may stay
    // true after a candidate is consumed, but it is cleared only by a
    // complete under-lock slot sweep; false is never published while an
    // eligible partial durable group can still exist.
    std::atomic<bool> reuse_candidate{false};
    // Single-word 2PC filter. Include both whole and packed groups, even
    // when full or pending: a later release can create a hole, and a pending
    // group must remain visible to busy_out. Counted inline by sizeof(Stripe).
    std::array<std::atomic<uint64_t>, kReuseBehaviorGroupCount> durable_slots{};

    // Longer stripes keep the same membership under the stripe lock. They
    // cannot skip an entire stripe on an empty key: a bounded miss must
    // still advance the shared physical cursor by up to 128 slots.
    using DurableWord = std::array<uint64_t, kReuseBehaviorGroupCount>;
    std::vector<DurableWord> wide_durable;

    std::atomic<uint64_t> *durable_mask(uint32_t behavior) {
      return slots_per_shard <= kBitsPerWord && behavior < durable_slots.size()
                 ? &durable_slots[behavior] : nullptr;
    }

    void set_durable_locked(uint32_t slot, bool durable) {
      if (group_durable[slot] == durable) return;
      group_durable[slot] = durable;
      if (group_is_split[slot]) return;
      const auto key = group_behavior_group[slot];
      if (!wide_durable.empty() && key < kReuseBehaviorGroupCount) {
        auto &word = wide_durable[slot / kBitsPerWord][key];
        const auto bit = uint64_t{1} << (slot % kBitsPerWord);
        word = durable ? word | bit : word & ~bit;
        return;
      }
      auto *mask = durable_mask(key);
      if (!mask) return;
      // All writers hold this stripe's mutex, including reuse under a new key.
      const auto bits = mask->load(std::memory_order_relaxed);
      const auto bit = uint64_t{1} << slot;
      mask->store(durable ? bits | bit : bits & ~bit, std::memory_order_release);
    }

    // Number of durable packed groups with at least one reusable member.
    // Every transition is protected by stripe.mutex.
    uint32_t packed_reuse_group_count = 0;
    // Phased RMW uses six behavior maps. In ordinary 2PC, bitmap 0
    // includes every hole, bitmap 1 whole slots ready for general
    // reuse. Both exclude pending reservations under this stripe's mutex.
    std::array<Bitmap, kReuseBehaviorGroupCount> reuse_bits;
    // Bounded second chance for recent releases. Entries are untrusted
    // slot numbers, never references or reservations. Pressure, exact
    // address and ordinary sparse probes always retain the full index.
    std::vector<uint32_t> recent_holes;
    size_t recent_next = 0;
    std::array<uint64_t, kShardCount> shard_base{};
    // Published replacement regions are physical-only redirects.  The
    // original shard_base values above are never rewritten.
    std::array<std::atomic<uint64_t>, kShardCount> rebuilt_base;

    std::array<Bitmap, kDataShards> free_bits;
    std::array<Bitmap, kDataShards> dead_bits;
    mutable std::mutex mutex;

    Stripe() {
      shard_base.fill(kInvalidRemoteAddr);
      shard_endpoint.fill(std::numeric_limits<uint32_t>::max());
      for (auto &base : rebuilt_base) {
        base.store(kInvalidRemoteAddr, std::memory_order_relaxed);
      }
    }
  };

  struct DecodedBinding {
    uint64_t stripe_id = kInvalidStripeId;
    uint8_t shard_idx = 0xff;
    uint16_t bin = 0;
  };

 public:
  // Everything needed to locate one small object and its parity peers.
  struct SlotLayout {
    uint64_t stripe_id = kInvalidStripeId;
    uint16_t bin = 0;
    uint32_t slot_size = 0;
    uint32_t slots_per_shard = 0;
    uint32_t slot_id = 0;
    uint64_t slot_offset = 0;
    uint32_t packed_object_size = 0;
    uint8_t data_shard_idx = 0xff;
    uint64_t data_addr = kInvalidRemoteAddr;
    uint64_t data_shard_base = kInvalidRemoteAddr;
    std::array<uint64_t, kParityShards> parity_addr{};
    std::array<uint64_t, kParityShards> parity_shard_base{};
    std::array<uint8_t, kParityShards> parity_shard_idx{};

    SlotLayout() {
      parity_addr.fill(kInvalidRemoteAddr);
      parity_shard_base.fill(kInvalidRemoteAddr);
      for (uint8_t i = 0; i < kParityShards; i++) {
        parity_shard_idx[i] = static_cast<uint8_t>(kDataShards + i);
      }
    }
  };

  // -------------------------------------------------------------------
  // Slot groups (EC group-granularity allocation)
  //
  // One group is one slot offset across all shards: one data segment per data
  // shard followed by the parity segments. The segments live on distinct
  // endpoints. The data slots of a group only ever exist together:
  // they are reserved atomically from the per-shard free bitmaps and can
  // only be reused as a whole group, never piecewise.
  // -------------------------------------------------------------------
  enum SlotGroupState : uint8_t {
    kSlotGroupFree = 0,
    kSlotGroupInProgress = 1,
    kSlotGroupSealed = 2,
    kSlotGroupDead = 3,
  };

  struct SlotGroupId {
    uint64_t stripe_id = kInvalidStripeId;
    uint32_t slot_id = 0;

    bool valid() const { return stripe_id != kInvalidStripeId; }
  };

  // One segment of a group. offset is the in-shard byte offset shared by all
  // segments.
  struct SlotGroupSegment {
    uint8_t shard_idx = 0xff;  // data shards first, then parity shards
    uint32_t endpoint_idx = std::numeric_limits<uint32_t>::max();
    uint64_t offset = 0;
    uint64_t addr = kInvalidRemoteAddr;
    uint32_t slot_size = 0;
  };

  // Handle of one allocated group: all data and parity segments plus the
  // common slot offset/size needed to re-derive the layout later.
  struct SlotGroupHandle {
    SlotGroupId id;
    uint16_t bin = 0;
    uint32_t slot_size = 0;
    uint32_t slots_per_shard = 0;
    uint64_t slot_offset = 0;
    std::array<SlotGroupSegment, kShardCount> segments{};
  };

  // Client-coordinated reuse of one retired data slot in an already sealed
  // group.  `generation` is an ABA guard for delayed commit/abort callbacks;
  // `data_shard` identifies the retired data segment that remains outside
  // the committed live mask until commit_slot_reuse().
  struct SlotReuse {
    SlotGroupHandle group;
    uint64_t generation = 0;
    uint8_t data_shard = 0xff;
    uint32_t size = 0;
    uint32_t behavior_group = 0;
  };

  struct WholeProbeStats {
    uint64_t attempts = 0, empty = 0, stripes = 0, contended = 0, hits = 0;
    uint64_t hints = 0, hint_hits = 0;
    void add(const WholeProbeStats &s) {
      attempts += s.attempts;
      empty += s.empty;
      stripes += s.stripes;
      contended += s.contended;
      hits += s.hits;
      hints += s.hints;
      hint_hits += s.hint_hits;
    }
  };

  enum class EcUpdateLayout : uint8_t {
    WholeSlot = 0,
    PackedMember = 1,
  };

  // A 2PC update can replace either one ordinary data slot or one member
  // range inside a packed data shard. byte_offset/write_bytes are relative to
  // the selected shard's segment; the group handle and generation fence the
  // surrounding codeword. old_size is retained tombstone metadata, while
  // the participant still derives the parity delta from the actual old bytes.
  struct EcUpdateReservation {
    SlotGroupHandle group;
    uint64_t generation = 0;
    uint8_t data_shard = 0xff;
    EcUpdateLayout layout = EcUpdateLayout::WholeSlot;
    uint32_t byte_offset = 0;
    uint32_t write_bytes = 0;
    uint32_t size = 0;
    uint32_t old_size = 0;
    uint32_t member_ordinal = std::numeric_limits<uint32_t>::max();
    uint32_t behavior_group = 0;
    uint32_t dead_slots = 0;
    uint32_t capacity_slots = 0;

    uint32_t dead_ratio_bp() const {
      return capacity_slots == 0
                 ? 0
                 : static_cast<uint32_t>(std::min<uint64_t>(
                       10000, static_cast<uint64_t>(dead_slots) * 10000 /
                                  capacity_slots));
    }

    bool packed_member() const noexcept {
      return layout == EcUpdateLayout::PackedMember;
    }
  };

 private:
  struct SizeClassPool {
    std::mutex mutex;
    std::vector<uint64_t> stripes_with_space;
  };

  struct LocalLeaseEntry {
    const SmallObjectStripeManager *owner;
    uint64_t stripe_id;

    LocalLeaseEntry() : owner(nullptr), stripe_id(kInvalidStripeId) {}
  };

  struct LocalLeases {
    std::array<LocalLeaseEntry, ::starfish::allocator::RegionBinCount> bins;
  };

  SmallObjectStripeShardTable shard_table_;
  std::vector<std::unique_ptr<Stripe>> stripe_storage_;
  std::unique_ptr<std::atomic<Stripe *>[]> stripe_index_;
  std::unique_ptr<std::atomic<uint64_t>[]> shard_bindings_;
  size_t stripe_capacity_ = 0;
  size_t shard_binding_count_ = 0;
  std::atomic<uint64_t> stripe_count_{0};
  std::atomic<uint64_t> backup_growth_limit_stripes_{0};
  std::atomic<uint64_t> backup_growth_stripes_{0};
  std::mutex recovery_replacement_mutex_;
  std::atomic<uint64_t> recovery_replacement_limit_stripes_{0};
  std::atomic<uint64_t> recovery_replacement_stripes_{0};
  std::array<SizeClassPool, ::starfish::allocator::RegionBinCount> pools_;
  // Group allocations use their own candidate pool: group stripes stay out
  // of the single-object pool so the two paths cannot hand out the same
  // slot offset.
  std::array<SizeClassPool, ::starfish::allocator::RegionBinCount> group_pools_;
  // Direct reuse index: one atomic stripe-summary bitmap per (size class,
  // behavior) key. Stripe-local candidate bitmaps carry exact slot IDs;
  // summaries avoid scanning unrelated stripes while remaining lock-free
  // for readers.
  std::array<std::array<AtomicBitmap, kReuseBehaviorGroupCount>,
             ::starfish::allocator::RegionBinCount>
      reuse_stripe_summaries_;
  // Whole vacancies cannot be hidden behind packed members sharing
  // the same stride. Each bin indexes all physical behavior keys.
  std::array<AtomicBitmap, ::starfish::allocator::RegionBinCount>
      whole_stripe_summaries_;
  bool index_ec_updates_ = false;
  // create_stripe() and the rebuild scan use this barrier to ensure that a
  // pre-failure endpoint selection cannot be published after the scan limit
  // is captured.
  mutable std::mutex stripes_mutex_;
  std::atomic<uint64_t> next_endpoint_{0};
  // Endpoint liveness lives in RemoteGlobalHeap and is shared with ordinary
  // flat allocation.  A dead endpoint never changes the addresses already
  // published by a stripe; it only filters future placement and reusable
  // group-pool candidates here.
  inline static thread_local LocalLeases local_leases_;

  struct LocalReuseCursor {
    const SmallObjectStripeManager *owner;
    // One traversal cursor is sufficient across keys. Keep TLS compact:
    // libfibre idle pthreads have a small stack shared with static TLS.
    size_t next_stripe = 0;
    size_t legacy_next_stripe = 0;
    size_t whole_resume = 0;  // one-based, independent of packed probes

    LocalReuseCursor() : owner(nullptr) {}
  };
  inline static thread_local LocalReuseCursor local_reuse_cursor_;

  static size_t bin_from_size(size_t size) {
    size_t wsize = ::starfish::allocator::wsize_from_size(size);
    size_t bin = ::starfish::allocator::bin_from_wsize(wsize);
    assert(::starfish::allocator::get_bin_size(bin) >= size);
    return bin;
  }

  uint64_t allocate_region_for_endpoint(size_t endpoint_idx) {
    return ::starfish::allocator::remote::remote_global_heap
        .allocate_whole_region_on_endpoint(endpoint_idx);
  }

  void release_allocated_shards(
      const std::array<uint64_t, kShardCount> &shard_base) {
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if (shard_base[shard] == kInvalidRemoteAddr) {
        continue;
      }
      bool ok = ::starfish::allocator::remote::remote_global_heap
                    .release_whole_region(shard_base[shard]);
      ASSERT(ok);
    }
  }
  // Background workers are joined before init() is used as manager reset.
  // Exchange each published target exactly once, then return its whole
  // region to the remote heap; the old logical region is never released by
  // this helper.
  void release_published_background_targets() {
    for (auto &stripe_ptr : stripe_storage_) {
      if (stripe_ptr == nullptr) continue;
      for (uint8_t shard = 0; shard < kShardCount; shard++) {
        const uint64_t target = stripe_ptr->rebuilt_base[shard].exchange(
            kInvalidRemoteAddr, std::memory_order_acq_rel);
        if (target == kInvalidRemoteAddr) continue;
        const bool ok = ::starfish::allocator::remote::remote_global_heap
                            .release_whole_region(target);
        ASSERT(ok);
      }
    }
  }

  bool stripe_has_space_locked(const Stripe &stripe) const {
    return stripe.dead_count != 0 || stripe.free_count != 0;
  }

  Stripe *stripe_by_id(uint64_t stripe_id) {
    if (stripe_id >= stripe_capacity_) return nullptr;
    return stripe_index_[static_cast<size_t>(stripe_id)].load(
        std::memory_order_acquire);
  }

  const Stripe *stripe_by_id(uint64_t stripe_id) const {
    if (stripe_id >= stripe_capacity_) return nullptr;
    return stripe_index_[static_cast<size_t>(stripe_id)].load(
        std::memory_order_acquire);
  }

  static uint64_t encode_binding(uint64_t stripe_id, uint8_t shard_idx,
                                 uint16_t bin) {
    assert(stripe_id <= kStripeIdMask);
    assert(shard_idx < kDataShards);
    assert(bin < ::starfish::allocator::RegionBinCount);
    return (stripe_id & kStripeIdMask) |
           (static_cast<uint64_t>(shard_idx) << 48) |
           (static_cast<uint64_t>(bin) << 56);
  }

  static DecodedBinding decode_binding(uint64_t raw) {
    DecodedBinding binding;
    binding.stripe_id = raw & kStripeIdMask;
    binding.shard_idx = static_cast<uint8_t>((raw >> 48) & 0xff);
    binding.bin = static_cast<uint16_t>((raw >> 56) & 0xff);
    return binding;
  }

  // Address reverse mapping step 2: addr -> (stripe, data shard, bin).
  // shard region id == addr / shard_size; the per-region binding records to
  // which stripe/shard that region belongs.  Only data shards are bound, so a
  // parity shard address is not "owned" by the stripe allocator.
  bool binding_for_addr(uint64_t addr, DecodedBinding *binding) const {
    if (!enabled() || addr >= shard_table_.remote_capacity_bytes()) {
      return false;
    }
    uint64_t region_id = addr / shard_table_.shard_size();
    if (region_id >= shard_binding_count_) {
      return false;
    }
    uint64_t raw = shard_bindings_[static_cast<size_t>(region_id)].load(
        std::memory_order_acquire);
    if (raw == kInvalidBinding) {
      return false;
    }
    if (binding != nullptr) {
      *binding = decode_binding(raw);
    }
    return true;
  }

  uint64_t pop_candidate(SizeClassPool &pool) {
    std::lock_guard<std::mutex> lock(pool.mutex);
    if (pool.stripes_with_space.empty()) {
      return kInvalidStripeId;
    }
    uint64_t stripe_id = pool.stripes_with_space.back();
    pool.stripes_with_space.pop_back();
    return stripe_id;
  }

  void push_candidate(uint16_t bin, uint64_t stripe_id) {
    auto &pool = pools_[bin];
    std::lock_guard<std::mutex> lock(pool.mutex);
    pool.stripes_with_space.push_back(stripe_id);
  }

  bool mark_queued_if_has_space_locked(Stripe &stripe) {
    if (!stripe_has_space_locked(stripe) || stripe.in_pool) {
      return false;
    }
    stripe.in_pool = true;
    return true;
  }

  bool allocate_from_stripe_locked(Stripe &stripe, uint64_t *addr_out,
                                   bool *dead_source_out = nullptr) {
    auto try_source = [&](std::array<Bitmap, kDataShards> &bits,
                          bool dead_source) -> bool {
      for (uint8_t attempt = 0; attempt < kDataShards; attempt++) {
        uint8_t shard = static_cast<uint8_t>(
            (stripe.next_data_shard + attempt) % kDataShards);
        size_t slot = 0;
        if (!bits[shard].find_and_reset(&slot)) {
          continue;
        }
        if (slot >= stripe.slots_per_shard) {
          continue;
        }
        stripe.next_data_shard =
            static_cast<uint8_t>((shard + 1) % kDataShards);
        if (dead_source) {
          assert(stripe.dead_count > 0);
          stripe.dead_count--;
        } else {
          assert(stripe.free_count > 0);
          stripe.free_count--;
        }
        stripe.live_count++;
        *addr_out = stripe.shard_base[shard] +
                    slot * static_cast<uint64_t>(stripe.slot_size);
        if (dead_source_out != nullptr) {
          *dead_source_out = dead_source;
        }
        return true;
      }
      return false;
    };

    if (try_source(stripe.dead_bits, true)) return true;
    return try_source(stripe.free_bits, false);
  }

  // -------------------------- slot-group helpers --------------------------
  // kGroupBitsPerSlot bits per slot_id in the group state bitmap, so
  // slot_id -> bit pair [2*slot_id, 2*slot_id+1] of group_state_words.
  static constexpr uint8_t kGroupBitsPerSlot = 2;
  static constexpr uint64_t kGroupStateMask = 3;
  static constexpr uint32_t kInvalidEndpointIdx =
      std::numeric_limits<uint32_t>::max();

  static size_t group_state_bit(size_t slot) {
    return slot * kGroupBitsPerSlot;
  }

  static uint8_t group_state_locked(const Stripe &stripe, uint32_t slot) {
    if (stripe.group_state_words.empty()) return kSlotGroupFree;
    size_t bit = group_state_bit(slot);
    uint64_t word = stripe.group_state_words[bit / kBitsPerWord];
    return static_cast<uint8_t>((word >> (bit % kBitsPerWord)) &
                                kGroupStateMask);
  }

  static void set_group_state_locked(Stripe &stripe, uint32_t slot,
                                     uint8_t state) {
    size_t bit = group_state_bit(slot);
    uint64_t &word = stripe.group_state_words[bit / kBitsPerWord];
    size_t shift = bit % kBitsPerWord;
    word = (word & ~(kGroupStateMask << shift)) |
           ((static_cast<uint64_t>(state) & kGroupStateMask) << shift);
  }

  static bool group_owns_slot_locked(const Stripe &stripe, uint32_t slot) {
    return group_state_locked(stripe, slot) != kSlotGroupFree;
  }

  static uint8_t group_pending_mask_locked(const Stripe &stripe,
                                           uint32_t slot) {
    if (slot >= stripe.group_pending_mask.size()) return 0;
    return static_cast<uint8_t>(stripe.group_pending_mask[slot] & ::starfish::ec_geometry::kDataMask);
  }

  static bool group_update_pending_locked(const Stripe &stripe, uint32_t slot) {
    return group_pending_mask_locked(stripe, slot) != 0;
  }

  // Snapshot only durable sealed groups with at least one live object.
  // `busy` also covers sealed groups whose initial full-stripe write has not
  // yet become durable; rebuilding such a codeword would race its writer.
  static bool background_live_groups_locked(const Stripe &stripe,
                                            uint64_t *live_groups,
                                            uint64_t *live_objects,
                                            std::vector<uint32_t> *live_slots,
                                            bool *busy) {
    if (live_groups == nullptr || live_objects == nullptr ||
        live_slots == nullptr || busy == nullptr) {
      return false;
    }
    *live_groups = 0;
    *live_objects = 0;
    live_slots->clear();
    *busy = false;
    if (stripe.group_state_words.empty()) {
      return stripe.live_count == 0;
    }
    if (stripe.group_pending_mask.size() < stripe.slots_per_shard ||
        stripe.group_durable.size() < stripe.slots_per_shard ||
        stripe.group_live_mask.size() < stripe.slots_per_shard ||
        stripe.group_live_objects.size() < stripe.slots_per_shard) {
      return false;
    }
    for (uint32_t slot = 0; slot < stripe.slots_per_shard; slot++) {
      const uint8_t state = group_state_locked(stripe, slot);
      if (state == kSlotGroupInProgress) {
        *busy = true;
        continue;
      }
      if (stripe.group_pending_mask[slot] != 0) {
        *busy = true;
      }
      if (state != kSlotGroupSealed) continue;
      if (stripe.group_durable[slot] == 0) {
        *busy = true;
        continue;
      }
      const uint8_t live =
          static_cast<uint8_t>(stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask);
      if (live == 0) continue;
      live_slots->push_back(slot);
      ++(*live_groups);
      *live_objects += stripe.group_live_objects[slot];
    }
    return true;
  }
  // Behavior-independent aggregate hint. Exact candidate slots live in the
  // per-behavior bitmaps, so this helper never walks group records.
  static bool stripe_has_reuse_candidate_locked(const Stripe &stripe) {
    if (stripe.packed_reuse_group_count != 0) return true;
    if (!::starfish::ec_benchmark_phase::enabled()) {
      if (stripe.group_state_words.empty()) return false;
      for (uint32_t slot = 0; slot < stripe.slots_per_shard; slot++) {
        if (group_state_locked(stripe, slot) != kSlotGroupSealed ||
            slot >= stripe.group_durable.size() ||
            stripe.group_durable[slot] == 0 ||
            slot >= stripe.group_is_split.size() ||
            stripe.group_is_split[slot] != 0 ||
            slot >= stripe.group_live_mask.size()) {
          continue;
        }
        const uint8_t live =
            static_cast<uint8_t>(stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask);
        if (live != ::starfish::ec_geometry::kDataMask) return true;
      }
      return false;
    }
    for (uint8_t behavior = 0; behavior < kReuseBehaviorGroupCount;
         behavior++) {
      if (stripe.reuse_bits[behavior].any_set()) return true;
    }
    return false;
  }

  static uint64_t next_group_generation_locked(Stripe &stripe, uint32_t slot) {
    if (slot >= stripe.group_generation.size()) return 0;
    uint64_t next = stripe.group_generation[slot] + 1;
    if (next == 0) next = 1;
    stripe.group_generation[slot] = next;
    return next;
  }

  static bool group_endpoints_alive_for_reuse(const Stripe &stripe) {
    auto &heap = ::starfish::allocator::remote::remote_global_heap;
    if (!heap.endpoint_liveness_enabled()) return true;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint32_t endpoint = stripe.shard_endpoint[shard];
      if (endpoint == kInvalidEndpointIdx ||
          !heap.endpoint_is_alive(endpoint)) {
        return false;
      }
    }
    return true;
  }

  // Invariant 3: every shard in a group must sit on a distinct
  // endpoints; unset endpoints (kInvalidEndpointIdx) also fail here.
  static bool endpoints_distinct(const Stripe &stripe) {
    for (uint8_t a = 0; a < kShardCount; a++) {
      for (uint8_t b = static_cast<uint8_t>(a + 1); b < kShardCount; b++) {
        if (stripe.shard_endpoint[a] == stripe.shard_endpoint[b]) {
          return false;
        }
      }
    }
    return true;
  }

  // Materialise group metadata only on stripes serving group allocations.
  bool ensure_group_metadata_locked(Stripe &stripe) const {
    if (!stripe.group_state_words.empty()) return true;
    if (stripe.slots_per_shard == 0) return false;
    if (!stripe.group_payload_sizes.init(stripe.slots_per_shard)) return false;
    size_t bits =
        static_cast<size_t>(stripe.slots_per_shard) * kGroupBitsPerSlot;
    stripe.group_state_words.assign((bits + kBitsPerWord - 1) / kBitsPerWord,
                                    0);
    stripe.group_live_mask.assign(stripe.slots_per_shard, 0);
    stripe.group_pending_mask.assign(stripe.slots_per_shard, 0);
    stripe.group_durable.assign(stripe.slots_per_shard, 0);
    stripe.group_behavior_group.assign(stripe.slots_per_shard, 0);
    stripe.group_generation.assign(stripe.slots_per_shard, 0);
    stripe.next_group_slot = 0;
    stripe.group_dead_count = 0;
    stripe.group_live_objects.assign(stripe.slots_per_shard, 0);
    stripe.group_is_split.assign(stripe.slots_per_shard, 0);
    stripe.group_payload_unknown.assign(stripe.slots_per_shard, 0);
    if (::starfish::ec_benchmark_phase::enabled()) {
      for (uint8_t behavior = 0; behavior < kReuseBehaviorGroupCount;
           behavior++) {
        stripe.reuse_bits[behavior].init_empty(stripe.slots_per_shard);
      }
    } else if (stripe.slots_per_shard > kBitsPerWord) {
      stripe.wide_durable.resize(
          (stripe.slots_per_shard + kBitsPerWord - 1) / kBitsPerWord);
    }
    if (index_ec_updates_) {
      stripe.reuse_bits[0].init_empty(stripe.slots_per_shard);
      if (stripe.slot_size <= ::starfish::rdma::ec_update::kMaxBytes) {
        stripe.reuse_bits[1].init_empty(stripe.slots_per_shard);
        // Delay at most the configured dead fraction of this stripe's
        // groups. A whole group becoming empty is immediately reusable.
        const auto bp = std::min<size_t>(
            10000, ::starfish::get_config().ft_reclaim_dead_ratio_bp);
        const auto capacity = stripe.slots_per_shard * bp / 10000;
        stripe.recent_holes.assign(capacity, UINT32_MAX);
      }
    }
    // Published before the first group slot address can exist: the release
    // path uses it to skip the group lookup for stripes that never served a
    // group, and it is never cleared again.
    stripe.has_groups.store(true, std::memory_order_release);
    return true;
  }

  static uint64_t group_reserved_bytes(const Stripe &stripe) {
    return static_cast<uint64_t>(kShardCount) * stripe.slot_size;
  }

  static uint64_t group_parity_bytes(const Stripe &stripe) {
    return static_cast<uint64_t>(kParityShards) * stripe.slot_size;
  }

  static uint8_t group_live_slots_locked(const Stripe &stripe, uint32_t slot) {
    if (slot >= stripe.group_live_mask.size()) return 0;
    return static_cast<uint8_t>(__builtin_popcount(
        static_cast<unsigned>(stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask)));
  }

  static uint32_t group_unknown_count_locked(const Stripe &stripe,
                                             uint32_t slot) {
    if (slot >= stripe.group_payload_unknown.size() ||
        slot >= stripe.group_live_mask.size()) {
      return 0;
    }
    return static_cast<uint32_t>(__builtin_popcount(
        static_cast<unsigned>(stripe.group_payload_unknown[slot] &
                              stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask)));
  }

  static uint64_t group_payload_bytes_locked(const Stripe &stripe,
                                             uint32_t slot) {
    if (slot >= stripe.group_payload_sizes.size() ||
        slot >= stripe.group_live_mask.size()) {
      return 0;
    }
    const uint8_t mask = stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask;
    uint64_t bytes = 0;
    for (uint8_t i = 0; i < kDataShards; i++) {
      if ((mask & static_cast<uint8_t>(1u << i)) != 0) {
        bytes += stripe.group_payload_sizes.get(slot, i);
      }
    }
    return bytes;
  }

  // Account a fresh or dead-group-backed allocation.  The caller owns the
  // stripe mutex; no global atomic or lock is involved.
  static void account_group_allocate_locked(Stripe &stripe, bool from_dead) {
    if (from_dead) {
      assert(stripe.reusable_groups > 0);
      stripe.reusable_groups--;
    }
    stripe.occupied_group_bytes += group_reserved_bytes(stripe);
    stripe.observer_occupied_group_bytes.fetch_add(group_reserved_bytes(stripe),
                                                   std::memory_order_relaxed);
    stripe.in_progress_groups++;
  }

  static void account_group_seal_locked(Stripe &stripe, uint32_t slot,
                                        bool split) {
    const uint64_t reserved = group_reserved_bytes(stripe);
    const uint64_t parity = group_parity_bytes(stripe);
    const uint8_t live =
        split ? kDataShards : group_live_slots_locked(stripe, slot);
    const uint64_t payload = group_payload_bytes_locked(stripe, slot);
    const uint32_t unknown = group_unknown_count_locked(stripe, slot);
    assert(stripe.in_progress_groups > 0);
    stripe.in_progress_groups--;
    stripe.sealed_group_bytes += reserved;
    stripe.parity_bytes += parity;
    stripe.live_data_slot_bytes +=
        static_cast<uint64_t>(live) * stripe.slot_size;
    if (!split) {
      stripe.trapped_hole_bytes +=
          static_cast<uint64_t>(kDataShards - live) * stripe.slot_size;
      assert(live <= kDataShards);
      stripe.group_counts_by_live[live]++;
      stripe.sealed_small_groups++;
    }
    stripe.live_payload_bytes += payload;
    const uint64_t live_capacity =
        static_cast<uint64_t>(live) * stripe.slot_size;
    assert(live_capacity >= payload);
    stripe.padding_bytes += live_capacity - payload;
    stripe.unknown_payload_objects += unknown;
    if (split) {
      stripe.split_groups++;
    }
  }

  static void account_group_dead_locked(Stripe &stripe, uint32_t slot,
                                        bool split) {
    const uint64_t reserved = group_reserved_bytes(stripe);
    const uint64_t parity = group_parity_bytes(stripe);
    const uint8_t live =
        split ? kDataShards : group_live_slots_locked(stripe, slot);
    const uint64_t payload = group_payload_bytes_locked(stripe, slot);
    const uint32_t unknown = group_unknown_count_locked(stripe, slot);
    assert(stripe.occupied_group_bytes >= reserved);
    stripe.occupied_group_bytes -= reserved;
    stripe.observer_occupied_group_bytes.fetch_sub(reserved,
                                                   std::memory_order_relaxed);
    const uint8_t state = group_state_locked(stripe, slot);
    if (state == kSlotGroupInProgress) {
      assert(stripe.in_progress_groups > 0);
      stripe.in_progress_groups--;
    } else if (state == kSlotGroupSealed) {
      assert(stripe.sealed_group_bytes >= reserved);
      assert(stripe.parity_bytes >= parity);
      assert(stripe.live_data_slot_bytes >=
             static_cast<uint64_t>(live) * stripe.slot_size);
      stripe.sealed_group_bytes -= reserved;
      stripe.parity_bytes -= parity;
      stripe.live_data_slot_bytes -=
          static_cast<uint64_t>(live) * stripe.slot_size;
      const uint64_t holes =
          split ? 0
                : static_cast<uint64_t>(kDataShards - live) * stripe.slot_size;
      assert(stripe.trapped_hole_bytes >= holes);
      stripe.trapped_hole_bytes -= holes;
      assert(stripe.live_payload_bytes >= payload);
      stripe.live_payload_bytes -= payload;
      const uint64_t live_capacity =
          static_cast<uint64_t>(live) * stripe.slot_size;
      assert(live_capacity >= payload);
      assert(stripe.padding_bytes >= live_capacity - payload);
      stripe.padding_bytes -= live_capacity - payload;
      assert(stripe.unknown_payload_objects >= unknown);
      stripe.unknown_payload_objects -= unknown;
      if (split) {
        assert(stripe.split_groups > 0);
        stripe.split_groups--;
      } else {
        assert(live <= kDataShards);
        assert(stripe.group_counts_by_live[live] > 0);
        stripe.group_counts_by_live[live]--;
        assert(stripe.sealed_small_groups > 0);
        stripe.sealed_small_groups--;
      }
    } else {
      // The helper is only called for a live group transition.  Keep an
      // assertion here so a future state-machine change cannot silently
      // corrupt the counters.
      assert(false && "account_group_dead_locked on non-live group");
    }
    stripe.reusable_groups++;
  }

  static void account_group_object_release_locked(Stripe &stripe, uint32_t slot,
                                                  uint8_t shard) {
    assert(slot < stripe.group_payload_sizes.size());
    assert(shard < kDataShards);
    const uint32_t payload = stripe.group_payload_sizes.get(slot, shard);
    assert(stripe.live_data_slot_bytes >= stripe.slot_size);
    assert(stripe.live_payload_bytes >= payload);
    stripe.live_data_slot_bytes -= stripe.slot_size;
    stripe.live_payload_bytes -= payload;
    assert(stripe.padding_bytes >= stripe.slot_size - payload);
    stripe.padding_bytes -= stripe.slot_size - payload;
    stripe.trapped_hole_bytes += stripe.slot_size;
    const uint8_t bit = static_cast<uint8_t>(1u << shard);
    if ((stripe.group_payload_unknown[slot] & bit) != 0) {
      assert(stripe.unknown_payload_objects > 0);
      stripe.unknown_payload_objects--;
      stripe.group_payload_unknown[slot] =
          static_cast<uint8_t>(stripe.group_payload_unknown[slot] & ~bit);
    }
  }

  // Fill one previously retired data slot while keeping the full-stripe
  // reservation and sealed-group parity accounting intact.  The caller has
  // already validated the pending generation and holds stripe.mutex.
  static void account_group_slot_reuse_commit_locked(Stripe &stripe,
                                                     uint32_t slot,
                                                     uint8_t shard,
                                                     uint32_t payload) {
    assert(shard < kDataShards);
    assert(slot < stripe.group_live_mask.size());
    const uint8_t old_live = group_live_slots_locked(stripe, slot);
    assert(old_live < kDataShards);
    assert((stripe.group_live_mask[slot] & static_cast<uint8_t>(1u << shard)) ==
           0);
    assert(payload > 0 && payload <= stripe.slot_size);
    assert(stripe.trapped_hole_bytes >= stripe.slot_size);
    stripe.trapped_hole_bytes -= stripe.slot_size;
    stripe.live_data_slot_bytes += stripe.slot_size;
    stripe.live_payload_bytes += payload;
    stripe.padding_bytes += stripe.slot_size - payload;
    if (old_live <= kDataShards) {
      assert(stripe.group_counts_by_live[old_live] > 0);
      stripe.group_counts_by_live[old_live]--;
      stripe.group_counts_by_live[old_live + 1]++;
    }
  }

  // Invariants 1 and 2: a candidate offset is only taken when all data
  // shards have that offset free *at the same time*; their free bits are
  // then cleared together inside this single critical section.  A dead group
  // already has its data slots reserved, so it is reused as a whole.
  bool allocate_group_from_stripe_locked(Stripe &stripe, uint32_t *slot_id_out,
                                         bool *from_dead_out = nullptr) {
    // Creation publishes the empty stripe before its first group is
    // reserved. Recheck under the stripe lock: a fault can land between
    // those events, after the rebuild scan already skipped the empty stripe.
    if (::starfish::get_config().ft_background_rebuild &&
        !stripe_eligible_for_new_group(stripe))
      return false;
    if (!ensure_group_metadata_locked(stripe)) return false;
    if (!group_has_space_locked(stripe)) return false;
    static_assert(kGroupBitsPerSlot == 2 && kSlotGroupFree == 0 &&
                  kSlotGroupDead == 3);
    const auto slot = detail::find_available_group(
        stripe.group_state_words, stripe.slots_per_shard,
        stripe.next_group_slot, [&](uint32_t candidate) {
          for (uint8_t shard = 0; shard < kDataShards; ++shard)
            if (!stripe.free_bits[shard].test(candidate)) return false;
          return true;
        });
    if (slot == stripe.slots_per_shard) return false;
    const bool from_dead = group_state_locked(stripe, slot) == kSlotGroupDead;
    if (!from_dead) {
      for (uint8_t shard = 0; shard < kDataShards; ++shard)
        stripe.free_bits[shard].reset(slot);
      assert(stripe.free_count >= kDataShards);
      stripe.free_count -= kDataShards;
    }

    stripe.next_group_slot = slot + 1;
    if (stripe.next_group_slot >= stripe.slots_per_shard) {
      stripe.next_group_slot = 0;
    }
    if (from_dead) {
      assert(stripe.group_dead_count > 0);
      stripe.group_dead_count--;
    }
    set_group_state_locked(stripe, slot, kSlotGroupInProgress);
    stripe.group_live_mask[slot] = 0;
    stripe.group_pending_mask[slot] = 0;
    stripe.group_durable[slot] = 0;
    stripe.group_behavior_group[slot] = 0;
    (void)next_group_generation_locked(stripe, slot);
    stripe.group_live_objects[slot] = 0;
    stripe.group_is_split[slot] = 0;
    stripe.group_payload_sizes.clear(slot);
    stripe.group_payload_unknown[slot] = 0;
    account_group_allocate_locked(stripe, from_dead);
    stripe.live_count += kDataShards;
    *slot_id_out = slot;
    if (from_dead_out != nullptr) *from_dead_out = from_dead;
    return true;
  }

  bool group_has_space_locked(const Stripe &stripe) const {
    if (stripe.group_dead_count != 0) return true;
    // Necessary but not sufficient: a fresh group also needs all data-shard free
    // bits to sit at one common offset.
    return stripe.free_count >= kDataShards;
  }

  bool mark_group_queued_if_has_space_locked(Stripe &stripe) {
    if (!group_has_space_locked(stripe) || stripe.in_group_pool) {
      return false;
    }
    stripe.in_group_pool = true;
    return true;
  }

  void push_group_candidate(uint16_t bin, uint64_t stripe_id) {
    auto &pool = group_pools_[bin];
    std::lock_guard<std::mutex> lock(pool.mutex);
    pool.stripes_with_space.push_back(stripe_id);
  }

  // Fills every segment of a handle in one shot; never returns a partial
  // handle. Also re-checks the distinct-endpoint invariant.
  bool fill_group_handle(const Stripe &stripe, uint16_t bin, uint32_t slot_id,
                         SlotGroupHandle *group_out,
                         bool check_endpoint_distinct = true) const {
    if (group_out == nullptr || stripe.slot_size == 0) return false;
    if (slot_id >= stripe.slots_per_shard) return false;
    if (check_endpoint_distinct && !endpoints_distinct(stripe)) return false;
    const uint64_t slot_offset =
        static_cast<uint64_t>(slot_id) * stripe.slot_size;
    SlotGroupHandle handle;
    handle.id.stripe_id = stripe.stripe_id;
    handle.id.slot_id = slot_id;
    handle.bin = bin;
    handle.slot_size = stripe.slot_size;
    handle.slots_per_shard = stripe.slots_per_shard;
    handle.slot_offset = slot_offset;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      uint64_t base = stripe.shard_base[shard];
      if (base == kInvalidRemoteAddr) return false;
      SlotGroupSegment &segment = handle.segments[shard];
      segment.shard_idx = shard;
      segment.endpoint_idx = stripe.shard_endpoint[shard];
      segment.offset = slot_offset;
      segment.slot_size = stripe.slot_size;
      segment.addr = base + slot_offset;
    }
    *group_out = handle;
    return true;
  }

  // Validate the immutable physical handle carried by a slot-reuse
  // callback.  The generation check protects allocator metadata from ABA;
  // this check additionally prevents a caller that retained or modified a
  // stale handle from committing metadata for a different physical layout.
  static bool same_group_handle(const SlotGroupHandle &a,
                                const SlotGroupHandle &b) {
    if (a.id.stripe_id != b.id.stripe_id || a.id.slot_id != b.id.slot_id ||
        a.bin != b.bin || a.slot_size != b.slot_size ||
        a.slots_per_shard != b.slots_per_shard ||
        a.slot_offset != b.slot_offset) {
      return false;
    }
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const SlotGroupSegment &as = a.segments[shard];
      const SlotGroupSegment &bs = b.segments[shard];
      if (as.shard_idx != bs.shard_idx || as.endpoint_idx != bs.endpoint_idx ||
          as.offset != bs.offset || as.addr != bs.addr ||
          as.slot_size != bs.slot_size) {
        return false;
      }
    }
    return true;
  }

  void clear_local_lease(uint16_t bin) {
    auto &lease = local_leases_.bins[bin];
    if (lease.owner == this) {
      lease.owner = nullptr;
      lease.stripe_id = kInvalidStripeId;
    }
  }

  void set_local_lease(uint16_t bin, uint64_t stripe_id) {
    auto &lease = local_leases_.bins[bin];
    lease.owner = this;
    lease.stripe_id = stripe_id;
  }

  bool endpoint_alive_for_policy(size_t endpoint_idx) const {
    return ::starfish::allocator::remote::remote_global_heap
        .endpoint_is_eligible_for_allocation(endpoint_idx);
  }

  bool standby_active_for_policy() const {
    return ::starfish::allocator::remote::remote_global_heap
        .standby_active_for_allocation();
  }

  size_t count_endpoints_for_new_allocations() const {
    size_t count = 0;
    const size_t endpoint_count =
        ::starfish::allocator::remote::remote_global_heap.endpoint_count();
    for (size_t endpoint = 0; endpoint < endpoint_count; endpoint++) {
      if (endpoint_alive_for_policy(endpoint)) count++;
    }
    return count;
  }

  // Select exactly kShardCount distinct endpoints for one new stripe. Once
  // the standby is activated it is deliberately included in every newly
  // chosen group, even when server_count has additional endpoints.
  std::vector<size_t> select_endpoints_for_new_stripe() {
    std::vector<size_t> regular;
    const bool standby_active = standby_active_for_policy();
    const int standby_endpoint =
        ::starfish::allocator::remote::remote_global_heap.standby_endpoint();
    const size_t endpoint_count =
        ::starfish::allocator::remote::remote_global_heap.endpoint_count();
    for (size_t endpoint = 0; endpoint < endpoint_count; endpoint++) {
      if (!endpoint_alive_for_policy(endpoint)) continue;
      if (standby_active && endpoint == static_cast<size_t>(standby_endpoint)) {
        continue;
      }
      regular.push_back(endpoint);
    }

    std::vector<size_t> selected;
    if (standby_active) {
      if (regular.size() + 1 < kShardCount) return selected;
      selected.push_back(static_cast<size_t>(standby_endpoint));
    } else if (regular.size() < kShardCount) {
      return selected;
    }

    if (regular.empty()) return selected;
    const size_t start = static_cast<size_t>(
        next_endpoint_.fetch_add(1, std::memory_order_relaxed) %
        regular.size());
    while (selected.size() < kShardCount) {
      selected.push_back(
          regular[(start + selected.size() - (standby_active ? 1 : 0)) %
                  regular.size()]);
    }
    return selected;
  }

  bool stripe_eligible_for_new_group(const Stripe &stripe) const {
    const bool standby_active = standby_active_for_policy();
    const int standby_endpoint =
        ::starfish::allocator::remote::remote_global_heap.standby_endpoint();
    bool has_standby = false;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint32_t endpoint = stripe.shard_endpoint[shard];
      if (!endpoint_alive_for_policy(endpoint)) return false;
      if (standby_active &&
          endpoint == static_cast<uint32_t>(standby_endpoint)) {
        has_standby = true;
      }
    }
    // Background repair freezes only affected old stripes (rejected by
    // the liveness loop above). Healthy old stripes must remain reusable;
    // otherwise normal sources can starve once bounded growth is spent.
    // Fresh stripe selection still includes the standby. Retain the
    // legacy policy when background reconstruction is disabled.
    return !standby_active || has_standby ||
           ::starfish::get_config().ft_background_rebuild;
  }

  static bool reuse_behavior_indexable(uint32_t behavior_group) {
    return behavior_group < kReuseBehaviorGroupCount;
  }

  AtomicBitmap &reuse_summary(uint16_t bin, uint32_t behavior_group) {
    assert(bin < ::starfish::allocator::RegionBinCount);
    assert(reuse_behavior_indexable(behavior_group));
    return reuse_stripe_summaries_[bin][behavior_group];
  }

  const AtomicBitmap &reuse_summary(uint16_t bin,
                                    uint32_t behavior_group) const {
    assert(bin < ::starfish::allocator::RegionBinCount);
    assert(reuse_behavior_indexable(behavior_group));
    return reuse_stripe_summaries_[bin][behavior_group];
  }

  // Both helpers require stripe.mutex. The local map is shared across
  // behaviors, but only actual holes of this key reach the layout check.
  static uint32_t indexed_update_slot_locked(
      Stripe &stripe, uint32_t stride, uint32_t behavior,
      uint32_t threshold_bp = 0, uint32_t members_per_shard = 0) {
    const auto &holes = stripe.reuse_bits[0].words;
    const auto *narrow = stripe.durable_mask(behavior);
    for (size_t i = 0; i < holes.size(); ++i) {
      if (!holes[i]) continue;
      uint64_t matches = holes[i] &
          (narrow ? narrow->load(std::memory_order_relaxed)
                  : stripe.wide_durable[i][behavior]);
      while (matches) {
        const auto slot = static_cast<uint32_t>(i * kBitsPerWord +
                                                std::countr_zero(matches));
        matches &= matches - 1;
        if (stripe.packed_groups.empty() && stripe.slot_size != stride)
          return stripe.slots_per_shard;
        const auto it = stripe.packed_groups.find(slot);
        const bool packed = it != stripe.packed_groups.end();
        const auto width = packed ? it->second.member_stride : stripe.slot_size;
        if (width != stride) continue;
        const auto members = packed ? it->second.members_per_shard : 1u;
        if (members_per_shard && members_per_shard != members) continue;
        if (threshold_bp) {
          const auto live = packed ? it->second.live_members :
              stripe.group_live_objects[slot];
          const auto capacity = kDataShards * members;
          if (!::starfish::rdma::ec_update::reclaim_dead_ratio_met(
                  capacity - live, capacity, threshold_bp)) continue;
        }
        return slot;
      }
    }
    return stripe.slots_per_shard;
  }

  // Publish whole slots for general use in release order. A recently
  // invalidated slot with an address hint may be the source of a small
  // delta. Stealing it immediately can turn successive updates into a
  // chain of unrelated full-width replacements. This is a preference:
  // never hide the hole from its owner, pressure or sparse probes.
  void publish_whole_locked(Stripe &stripe, uint32_t slot, bool eligible,
                            bool hinted) {
    auto &whole = stripe.reuse_bits[1];
    auto &physical = whole_stripe_summaries_[stripe.bin];
    const auto id = stripe.stripe_id;
    if (!eligible) {
      if (!whole.test(slot)) return;
      whole.reset(slot);
      if (!whole.any_set()) {
        physical.reset(id);
        physical.update_stripes.fetch_sub(1, std::memory_order_release);
      }
      return;
    }
    if (hinted && stripe.group_live_objects[slot] + 1u == kDataShards &&
        !stripe.recent_holes.empty()) {
      auto &old = stripe.recent_holes[stripe.recent_next];
      if (++stripe.recent_next == stripe.recent_holes.size())
        stripe.recent_next = 0;
      const uint32_t expired = old;
      old = slot;
      // The previous occupant can have been filled, retired or even
      // replaced by a packed layout. A recycled eligible slot may only
      // lose some preference time. It cannot be reserved by this hint.
      if (expired >= stripe.slots_per_shard || expired == slot ||
          !stripe.reuse_bits[0].test(expired) ||
          stripe.packed_groups.contains(expired)) return;
      slot = expired;
    }
    whole.set(slot);
    if (!physical.test(id)) {
      physical.set(id);
      physical.update_stripes.fetch_add(1, std::memory_order_release);
    }
  }

  // Withdraw before changing the behavior or erasing packed metadata.
  // Only the first/last matching hole changes a shared summary word.
  void update_ec_hole_locked(Stripe &stripe, uint32_t slot,
                             bool retiring = false, bool hinted = false) {
    if (!index_ec_updates_) return;
    auto &holes = stripe.reuse_bits[0];
    const bool was = holes.test(slot);
    const uint32_t behavior = stripe.group_behavior_group[slot];
    if (!reuse_behavior_indexable(behavior)) return;
    const bool available = !retiring && stripe.group_durable[slot] &&
        !stripe.group_is_split[slot] && stripe.group_live_mask[slot] &&
        group_state_locked(stripe, slot) == kSlotGroupSealed &&
        !group_update_pending_locked(stripe, slot);
    if (!was && !available) return;
    const auto it = stripe.packed_groups.find(slot);
    const bool packed = it != stripe.packed_groups.end();
    const bool eligible = available &&
        (packed ? it->second.live_members < it->second.member_bytes.size()
                : stripe.group_live_mask[slot] != ::starfish::ec_geometry::kDataMask);
    if (was == eligible) {
      // The first vacancy may wait for an exact update. A second
      // release must expose the group immediately, even in a cold
      // stripe whose recent queue will never wrap. Bound delayed
      // capacity to one data slot per queued group.
      if (was && !packed && stripe.group_live_objects[slot] + 1u < kDataShards &&
          !stripe.reuse_bits[1].test(slot))
        publish_whole_locked(stripe, slot, true, false);
      return;
    }
    const uint32_t stride = packed ? it->second.member_stride : stripe.slot_size;
    if (stride > ::starfish::rdma::ec_update::kMaxBytes) return;
    const auto bin = packed ? bin_from_size(stride) : stripe.bin;
    if (::starfish::allocator::get_bin_size(bin) != stride) return;
    if (!packed) publish_whole_locked(stripe, slot, eligible, hinted);
    auto &summary = reuse_summary(static_cast<uint16_t>(bin), behavior);
    if (eligible) {
      holes.set(slot);
      if (!summary.test(stripe.stripe_id)) {
        summary.set(stripe.stripe_id);
        summary.update_stripes.fetch_add(1, std::memory_order_release);
      }
    } else {
      holes.reset(slot);
      if (indexed_update_slot_locked(stripe, stride, behavior) ==
          stripe.slots_per_shard) {
        summary.reset(stripe.stripe_id);
        summary.update_stripes.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  static void refresh_reuse_hint_locked(Stripe &stripe) {
    // The per-behavior bitmaps only exist in the phased protocol. In
    // normal 2PC, retiring one group must not hide another's dead slots.
    // The accounting counters are updated under this same mutex. A hit
    // is advisory: the reservation still rechecks durability and ownership.
    if (!::starfish::ec_benchmark_phase::enabled()) {
      const bool holes = stripe.trapped_hole_bytes != 0 ||
                         stripe.packed_reuse_group_count != 0;
      stripe.reuse_candidate.store(holes, std::memory_order_release);
      return;
    }
    bool any = stripe.packed_reuse_group_count != 0;
    for (uint8_t behavior = 0; !any && behavior < kReuseBehaviorGroupCount;
         behavior++) {
      if (stripe.reuse_bits[behavior].any_set()) any = true;
    }
    stripe.reuse_candidate.store(any, std::memory_order_release);
  }

  void clear_reuse_summary_if_empty_locked(Stripe &stripe,
                                           uint32_t behavior_group) {
    if (!reuse_behavior_indexable(behavior_group)) return;
    if (!stripe.reuse_bits[behavior_group].any_set()) {
      reuse_summary(stripe.bin, behavior_group)
          .reset(static_cast<size_t>(stripe.stripe_id));
    }
  }

  // Publish or clear one exact candidate bit. Caller holds stripe.mutex.
  // The summary is deliberately conservative: an occasional stale set bit
  // is revalidated and cleared by begin_slot_reuse_indexed().
  void update_reuse_index_locked(Stripe &stripe, uint32_t slot) {
    if (!::starfish::ec_benchmark_phase::enabled()) return;
    if (slot >= stripe.slots_per_shard || stripe.reuse_bits[0].words.empty()) {
      return;
    }
    uint32_t behavior = 0;
    bool eligible = false;
    if (group_state_locked(stripe, slot) == kSlotGroupSealed &&
        slot < stripe.group_durable.size() && stripe.group_durable[slot] != 0 &&
        slot < stripe.group_is_split.size() &&
        stripe.group_is_split[slot] == 0 &&
        slot < stripe.group_live_mask.size() &&
        (stripe.group_live_mask[slot] & ::starfish::ec_geometry::kDataMask) != ::starfish::ec_geometry::kDataMask &&
        !group_update_pending_locked(stripe, slot) &&
        slot < stripe.group_behavior_group.size()) {
      behavior = stripe.group_behavior_group[slot];
      eligible = reuse_behavior_indexable(behavior) &&
                 endpoints_distinct(stripe) &&
                 group_endpoints_alive_for_reuse(stripe) &&
                 stripe_eligible_for_new_group(stripe);
    }

    if (eligible) {
      stripe.reuse_bits[behavior].set(slot);
      reuse_summary(stripe.bin, behavior)
          .set(static_cast<size_t>(stripe.stripe_id));
    } else {
      // Behavior is immutable for a sealed group. For stale metadata,
      // clear every key defensively; this path is transition-only.
      for (uint8_t key = 0; key < kReuseBehaviorGroupCount; key++) {
        stripe.reuse_bits[key].reset(slot);
        clear_reuse_summary_if_empty_locked(stripe, key);
      }
    }
    refresh_reuse_hint_locked(stripe);
  }

  void clear_reuse_index_locked(Stripe &stripe, uint32_t slot) {
    if (!::starfish::ec_benchmark_phase::enabled()) return;
    if (slot >= stripe.slots_per_shard || stripe.reuse_bits[0].words.empty()) {
      return;
    }
    for (uint8_t key = 0; key < kReuseBehaviorGroupCount; key++) {
      stripe.reuse_bits[key].reset(slot);
      clear_reuse_summary_if_empty_locked(stripe, key);
    }
    refresh_reuse_hint_locked(stripe);
  }

  // Normal indexed lookup knows the immutable behavior key of the sealed
  // group.  Remove only that exact candidate bit; the aggregate hint is
  // deliberately conservative and is refreshed by batch operations (or by
  // full cleanup) rather than scanning all behavior keys per object.
  void clear_reuse_key_locked(Stripe &stripe, uint32_t slot,
                              uint32_t behavior_group) {
    if (!::starfish::ec_benchmark_phase::enabled() ||
        !reuse_behavior_indexable(behavior_group) ||
        slot >= stripe.slots_per_shard ||
        stripe.reuse_bits[behavior_group].words.empty()) {
      return;
    }
    stripe.reuse_bits[behavior_group].reset(slot);
    clear_reuse_summary_if_empty_locked(stripe, behavior_group);
  }

  void clear_all_reuse_index_locked(Stripe &stripe) {
    if (!::starfish::ec_benchmark_phase::enabled()) return;
    if (stripe.reuse_bits[0].words.empty()) return;
    for (uint8_t key = 0; key < kReuseBehaviorGroupCount; key++) {
      for (uint64_t &word : stripe.reuse_bits[key].words) word = 0;
      reuse_summary(stripe.bin, key)
          .reset(static_cast<size_t>(stripe.stripe_id));
    }
    refresh_reuse_hint_locked(stripe);
  }

  bool allocate_from_local_lease(uint16_t bin, uint64_t *addr_out,
                                 uint32_t *accounted_size_out,
                                 bool *from_dead_out) {
    auto &lease = local_leases_.bins[bin];
    if (lease.owner != this || lease.stripe_id == kInvalidStripeId) {
      return false;
    }

    Stripe *stripe = stripe_by_id(lease.stripe_id);
    if (stripe == nullptr) {
      clear_local_lease(bin);
      return false;
    }

    uint64_t addr = kInvalidRemoteAddr;
    bool from_dead = false;
    bool has_space = false;
    bool ok = false;
    uint32_t accounted_size = 0;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (stripe->bin == bin && stripe_eligible_for_new_group(*stripe)) {
        ok = allocate_from_stripe_locked(*stripe, &addr, &from_dead);
        if (ok) {
          accounted_size = stripe->slot_size;
          has_space = stripe_has_space_locked(*stripe);
        }
      }
    }

    if (!ok) {
      clear_local_lease(bin);
      return false;
    }

    if (!has_space) {
      clear_local_lease(bin);
    }
    *addr_out = addr;
    *accounted_size_out = accounted_size;
    *from_dead_out = from_dead;
    return true;
  }

  // require_distinct_endpoints: a slot group needs every shard on a distinct
  // endpoint, so group allocations create stripes with this set
  // (and bail out instead of building a stripe that cannot host a group).
  // One failed physical group stripe may fund at most one replacement.
  // Credits are discovered only on a fault-enabled allocation miss and
  // consumed only for fresh physical stripes, never for an object/RMW.
  bool reserve_recovery_replacement_stripe() {
    if (!recovery_replacement_enabled()) return false;
    auto reserve = [&] {
      auto used = recovery_replacement_stripes_.load(std::memory_order_relaxed);
      do {
        if (used >=
            recovery_replacement_limit_stripes_.load(std::memory_order_acquire))
          return false;
      } while (!recovery_replacement_stripes_.compare_exchange_weak(
          used, used + 1, std::memory_order_relaxed));
      return true;
    };
    if (reserve()) return true;
    {
      std::lock_guard<std::mutex> lock(recovery_replacement_mutex_);
      const auto count = stripe_count_.load(std::memory_order_acquire);
      uint64_t credits = 0;
      for (uint64_t i = 0; i < count; ++i) {
        Stripe *s = stripe_by_id(i);
        if (s && s->group_stripe && !s->recovery_replacement_credited &&
            !group_endpoints_alive_for_reuse(*s)) {
          s->recovery_replacement_credited = true;
          ++credits;
        }
      }
      recovery_replacement_limit_stripes_.fetch_add(credits,
                                                    std::memory_order_release);
    }
    return reserve();
  }

  Stripe *create_stripe(size_t bin, bool require_distinct_endpoints = false,
                        bool backup_growth = false,
                        bool recovery_replacement = false) {
    if (backup_growth && recovery_replacement) return nullptr;
    const auto &config = ::starfish::get_config();
    std::array<size_t, kShardCount> endpoints{};
    const bool endpoint_liveness_enabled =
        ::starfish::allocator::remote::remote_global_heap
            .endpoint_liveness_enabled();
    if (!endpoint_liveness_enabled) {
      // Preserve the pre-standby placement exactly for sponge and for
      // all legacy/non-ec_batch callers: the original modulo walk was
      // allowed to repeat endpoints when the caller did not require a
      // multi-shard group.
      if (require_distinct_endpoints &&
          (config.server_count < static_cast<int>(kShardCount) ||
           config.server_count <= 0)) {
        return nullptr;
      }
      const uint64_t start =
          next_endpoint_.fetch_add(1, std::memory_order_relaxed);
      for (uint8_t shard = 0; shard < kShardCount; shard++) {
        endpoints[shard] = static_cast<size_t>(
            (start + shard) % static_cast<size_t>(config.server_count));
      }
    } else {
      const auto selected = select_endpoints_for_new_stripe();
      if (selected.size() < kShardCount) return nullptr;
      for (uint8_t shard = 0; shard < kShardCount; shard++) {
        endpoints[shard] = selected[shard];
      }
    }
    std::array<uint64_t, kShardCount> shard_base;
    std::array<uint32_t, kShardCount> shard_endpoint;
    shard_base.fill(kInvalidRemoteAddr);
    shard_endpoint.fill(kInvalidEndpointIdx);

    // Charge physical capacity once per new stripe, never per RMW object.
    if (recovery_replacement && !reserve_recovery_replacement_stripe())
      return nullptr;
    if (backup_growth) {
      auto used = backup_growth_stripes_.load(std::memory_order_relaxed);
      do {
        if (used >= backup_growth_limit_stripes_.load(
                         std::memory_order_acquire))
          return nullptr;
      } while (!backup_growth_stripes_.compare_exchange_weak(
          used, used + 1, std::memory_order_relaxed));
    }
    auto refund_growth = [&] {
      if (backup_growth)
        backup_growth_stripes_.fetch_sub(1, std::memory_order_relaxed);
      if (recovery_replacement)
        recovery_replacement_stripes_.fetch_sub(1, std::memory_order_relaxed);
    };

    // Shards of one stripe live on distinct live memory servers. The
    // endpoint selector excludes a configured standby until failure and
    // includes it in every new post-failure stripe.
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      size_t endpoint = endpoints[shard];
      uint64_t base = allocate_region_for_endpoint(endpoint);
      if (base == kInvalidRemoteAddr) {
        release_allocated_shards(shard_base);
        refund_growth();
        return nullptr;
      }
      shard_base[shard] = base;
      shard_endpoint[shard] = static_cast<uint32_t>(endpoint);
    }

    auto stripe = std::make_unique<Stripe>();
    stripe->stripe_id = 0;
    stripe->group_stripe = require_distinct_endpoints;
    stripe->bin = static_cast<uint16_t>(bin);
    stripe->slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    stripe->slots_per_shard =
        static_cast<uint32_t>(shard_table_.shard_size() / stripe->slot_size);
    stripe->live_count = 0;
    stripe->dead_count = 0;
    stripe->free_count = stripe->slots_per_shard * kDataShards;
    stripe->next_data_shard = 0;
    stripe->shard_base = shard_base;
    stripe->shard_endpoint = shard_endpoint;
    for (uint8_t shard = 0; shard < kDataShards; shard++) {
      stripe->free_bits[shard].init_full(stripe->slots_per_shard);
      stripe->dead_bits[shard].init_empty(stripe->slots_per_shard);
    }

    Stripe *stripe_ptr = nullptr;
    uint64_t stripe_id = kInvalidStripeId;
    std::lock_guard<std::mutex> lock(stripes_mutex_);
    // Endpoint selection happened before physical allocation, so repeat
    // the liveness/policy check at this publication barrier.  In
    // particular, a selection made before failure must not be published
    // after the standby becomes active.
    if (endpoint_liveness_enabled &&
        ::starfish::get_config().ft_background_rebuild) {
      bool has_standby = false;
      const bool standby_active = standby_active_for_policy();
      const int standby_endpoint =
          ::starfish::allocator::remote::remote_global_heap.standby_endpoint();
      for (uint8_t a = 0; a < kShardCount; a++) {
        if (!endpoint_alive_for_policy(endpoints[a])) {
          release_allocated_shards(shard_base);
          refund_growth();
          return nullptr;
        }
        if (standby_active &&
            endpoints[a] == static_cast<size_t>(standby_endpoint)) {
          has_standby = true;
        }
        if (require_distinct_endpoints) {
          for (uint8_t b = 0; b < a; b++) {
            if (endpoints[a] == endpoints[b]) {
              release_allocated_shards(shard_base);
              refund_growth();
              return nullptr;
            }
          }
        }
      }
      if (standby_active && !has_standby) {
        release_allocated_shards(shard_base);
        refund_growth();
        return nullptr;
      }
    }

    stripe_id = stripe_count_.load(std::memory_order_relaxed);
    if (stripe_id >= stripe_capacity_) {
      release_allocated_shards(shard_base);
      refund_growth();
      return nullptr;
    }
    stripe->stripe_id = stripe_id;
    stripe_ptr = stripe.get();
    stripe_storage_.push_back(std::move(stripe));
    stripe_index_[static_cast<size_t>(stripe_id)].store(
        stripe_ptr, std::memory_order_release);
    // Only the data shards are registered for the address reverse mapping;
    // parity shards are reachable through the stripe object.
    for (uint8_t shard = 0; shard < kDataShards; shard++) {
      uint64_t region_id = shard_base[shard] / shard_table_.shard_size();
      assert(region_id < shard_binding_count_);
      shard_bindings_[static_cast<size_t>(region_id)].store(
          encode_binding(stripe_id, shard, static_cast<uint16_t>(bin)),
          std::memory_order_release);
    }
    stripe_count_.store(stripe_id + 1, std::memory_order_release);
    return stripe_ptr;
  }

 public:
  SmallObjectStripeManager() = default;

  // remote_capacity_bytes: total remote capacity (server_count *
  // server_buffer_size); shard_size: one region, i.e. SmallObjectStripeShardSize.
  void init(size_t remote_capacity_bytes, size_t shard_size) {
    // The owning recovery worker is joined before manager reset.  Do not
    // release targets from any worker path; this is the sole owner-side
    // cleanup point and exchanges each target before storage is cleared.
    release_published_background_targets();
    shard_table_.init(remote_capacity_bytes, shard_size);
    shard_binding_count_ = shard_table_.shard_region_count();
    shard_bindings_.reset(new std::atomic<uint64_t>[shard_binding_count_]);
    for (size_t i = 0; i < shard_binding_count_; i++) {
      shard_bindings_[i].store(kInvalidBinding, std::memory_order_relaxed);
    }
    stripe_capacity_ = shard_binding_count_ / kShardCount;
    stripe_index_.reset(new std::atomic<Stripe *>[stripe_capacity_]);
    for (size_t i = 0; i < stripe_capacity_; i++) {
      stripe_index_[i].store(nullptr, std::memory_order_relaxed);
    }
    const bool phased = ::starfish::ec_benchmark_phase::enabled();
    const auto &config = ::starfish::get_config();
    index_ec_updates_ = !phased && config.ft_incremental_update &&
                        !config.ft_incremental_one_sided;
    for (size_t bin = 0; bin < reuse_stripe_summaries_.size(); ++bin) {
      // A packed fragment may be wider than the protocol limit. Its key
      // is the member stride, not the physical fragment width.
      const bool enabled = phased ||
          (index_ec_updates_ && ::starfish::allocator::get_bin_size(bin) <=
                                    ::starfish::rdma::ec_update::kMaxBytes);
      for (auto &summary : reuse_stripe_summaries_[bin])
        summary.init(enabled ? stripe_capacity_ : 0);
      whole_stripe_summaries_[bin].init(
          enabled && index_ec_updates_ ? stripe_capacity_ : 0);
    }
    stripe_storage_.clear();
    stripe_storage_.reserve(stripe_capacity_);
    stripe_count_.store(0, std::memory_order_relaxed);
    backup_growth_limit_stripes_.store(0, std::memory_order_relaxed);
    backup_growth_stripes_.store(0, std::memory_order_relaxed);
    recovery_replacement_limit_stripes_.store(0, std::memory_order_relaxed);
    recovery_replacement_stripes_.store(0, std::memory_order_relaxed);
    next_endpoint_.store(0, std::memory_order_relaxed);
  }

  void configure_backup_growth(uint64_t data_bytes) {
    const uint64_t quantum = kDataShards * shard_table_.shard_size();
    const uint64_t limit =
        data_bytes / quantum + uint64_t(data_bytes % quantum != 0);
    uint64_t current =
        backup_growth_limit_stripes_.load(std::memory_order_relaxed);
    while (current < limit &&
           !backup_growth_limit_stripes_.compare_exchange_weak(
               current, limit, std::memory_order_release,
               std::memory_order_relaxed)) {
    }
  }

  bool backup_growth_enabled() const {
    return backup_growth_limit_stripes_.load(std::memory_order_acquire) != 0;
  }

  uint64_t backup_growth_data_limit_bytes() const {
    return backup_growth_limit_stripes_.load(std::memory_order_acquire) *
           kDataShards *
           shard_table_.shard_size();
  }

  uint64_t backup_growth_data_bytes() const {
    return backup_growth_stripes_.load(std::memory_order_relaxed) *
           kDataShards * shard_table_.shard_size();
  }

  bool recovery_replacement_enabled() const {
    const auto &config = ::starfish::get_config();
    return config.ft_rmw_read_failure_fallback &&
           config.ft_incremental_one_sided && config.server_count > 0 &&
           live_endpoint_count() < static_cast<size_t>(config.server_count);
  }
  uint64_t recovery_replacement_data_bytes() const {
    return recovery_replacement_stripes_.load(std::memory_order_relaxed) *
           kDataShards * shard_table_.shard_size();
  }
  uint64_t recovery_replacement_data_limit_bytes() const {
    return recovery_replacement_limit_stripes_.load(std::memory_order_acquire) *
           kDataShards * shard_table_.shard_size();
  }

  bool enabled() const { return shard_table_.enabled(); }

  ::starfish::runtime_metadata::Snapshot metadata_usage() {
    using Snapshot = ::starfish::runtime_metadata::Snapshot;
    Snapshot snapshot{};

    // Inline manager storage is counted once, including compiler padding.
    // The enclosing cache does not add sizeof(this manager) a second time.
    snapshot.region_bytes += sizeof(shard_table_);
    std::lock_guard<std::mutex> stripes_lock(stripes_mutex_);
    snapshot.mapping_bytes += sizeof(*this) - sizeof(shard_table_);
    snapshot.mapping_bytes +=
        static_cast<uint64_t>(stripe_storage_.capacity()) *
        sizeof(std::unique_ptr<Stripe>);
    if (stripe_index_ != nullptr) {
      snapshot.mapping_bytes += static_cast<uint64_t>(stripe_capacity_) *
                                sizeof(std::atomic<Stripe *>);
    }
    if (shard_bindings_ != nullptr) {
      snapshot.mapping_bytes += static_cast<uint64_t>(shard_binding_count_) *
                                sizeof(std::atomic<uint64_t>);
    }

    // Pool objects include their mutex/vector headers in sizeof(manager);
    // only the vector backing stores are added below.
    const auto add_pool_backing = [&](auto &pools) {
      for (auto &pool : pools) {
        std::lock_guard<std::mutex> lock(pool.mutex);
        snapshot.mapping_bytes +=
            static_cast<uint64_t>(pool.stripes_with_space.capacity()) *
            sizeof(uint64_t);
      }
    };
    add_pool_backing(pools_);
    add_pool_backing(group_pools_);

    // AtomicBitmap contains its unique_ptr/size fields in the manager.
    // Count only the allocated words as backing storage.
    for (const auto &summary : whole_stripe_summaries_)
      snapshot.mapping_bytes += static_cast<uint64_t>(summary.word_count) *
                                sizeof(std::atomic<uint64_t>);
    for (const auto &by_behavior : reuse_stripe_summaries_) {
      for (const auto &summary : by_behavior) {
        snapshot.mapping_bytes += static_cast<uint64_t>(summary.word_count) *
                                  sizeof(std::atomic<uint64_t>);
      }
    }

    const auto add_bitmap_backing = [](const Bitmap &bitmap) {
      return static_cast<uint64_t>(bitmap.words.capacity()) * sizeof(uint64_t);
    };
    for (const auto &holder : stripe_storage_) {
      if (holder == nullptr) continue;
      const Stripe &stripe = *holder;
      std::lock_guard<std::mutex> stripe_lock(stripe.mutex);
      const uint64_t stripe_measurement_aux_bytes =
          sizeof(stripe.occupied_group_bytes) +
          sizeof(stripe.observer_occupied_group_bytes) +
          sizeof(stripe.sealed_group_bytes) +
          sizeof(stripe.live_payload_bytes) +
          sizeof(stripe.live_data_slot_bytes) + sizeof(stripe.parity_bytes) +
          sizeof(stripe.trapped_hole_bytes) + sizeof(stripe.padding_bytes) +
          sizeof(stripe.group_counts_by_live) + sizeof(stripe.split_groups) +
          sizeof(stripe.in_progress_groups) + sizeof(stripe.reusable_groups) +
          sizeof(stripe.unknown_payload_objects) +
          sizeof(stripe.sealed_small_groups) +
          sizeof(stripe.group_payload_sizes) +
          sizeof(stripe.group_payload_unknown);
      ++snapshot.stripes;
      snapshot.stripe_bytes += sizeof(Stripe) - stripe_measurement_aux_bytes;
      snapshot.measurement_aux_bytes += stripe_measurement_aux_bytes;

      for (const auto &bitmap : stripe.free_bits)
        snapshot.stripe_bytes += add_bitmap_backing(bitmap);
      for (const auto &bitmap : stripe.dead_bits)
        snapshot.stripe_bytes += add_bitmap_backing(bitmap);
      for (const auto &bitmap : stripe.reuse_bits)
        snapshot.group_bytes += add_bitmap_backing(bitmap);
      snapshot.group_bytes +=
          stripe.wide_durable.capacity() * sizeof(Stripe::DurableWord);
      snapshot.group_bytes +=
          stripe.recent_holes.capacity() * sizeof(uint32_t);

      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_state_words.capacity()) *
          sizeof(uint64_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_live_mask.capacity()) *
          sizeof(uint8_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_pending_mask.capacity()) *
          sizeof(uint8_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_durable.capacity()) *
          sizeof(uint8_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_behavior_group.capacity()) *
          sizeof(uint32_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_generation.capacity()) *
          sizeof(uint64_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_live_objects.capacity()) *
          sizeof(uint8_t);
      snapshot.group_bytes +=
          static_cast<uint64_t>(stripe.group_is_split.capacity()) *
          sizeof(uint8_t);

      // The unordered_map header is already included in sizeof(Stripe).
      // Members and tombstones are needed by fetch and 2PC, even when
      // optional space measurement is disabled. Account for retained buckets
      // and allocated node/array payloads, excluding allocator bookkeeping.
      if (stripe.packed_groups.bucket_count() > 1)
        snapshot.group_bytes += stripe.packed_groups.bucket_count() * sizeof(void *);
      for (const auto &item : stripe.packed_groups) {
        const auto &packed = item.second;
        snapshot.group_bytes += sizeof(item) + sizeof(void *);
        snapshot.group_bytes +=
            (packed.member_bytes.capacity() +
             packed.retired_member_bytes.capacity()) * sizeof(uint32_t);
      }

      // Payload-size/unknown tables are useful for space measurement but
      // are not part of the five metadata categories.
      snapshot.measurement_aux_bytes +=
          stripe.group_payload_sizes.allocated_bytes();
      snapshot.measurement_aux_bytes +=
          static_cast<uint64_t>(stripe.group_payload_unknown.capacity()) *
          sizeof(uint8_t);
      snapshot.group_slots +=
          static_cast<uint64_t>(stripe.group_live_mask.capacity());
    }
    return snapshot;
  }

  const SmallObjectStripeShardTable &shard_table() const {
    return shard_table_;
  }

  // Mark one connected endpoint dead after a failed RDMA operation.  This
  // hook is intentionally independent of stripe state: existing groups keep
  // their original physical addresses for degraded recovery, while future
  // allocation filters the endpoint and (when configured) activates the
  // standby.  The transition is idempotent; false means invalid or already
  // dead, and no allocator state is changed in either case.
  bool mark_endpoint_dead(size_t endpoint_idx) {
    return ::starfish::allocator::remote::remote_global_heap.mark_endpoint_dead(
        endpoint_idx);
  }
  // Capture an exclusive upper bound for a background scan.  The same
  // stripes_mutex_ is the create_stripe() publication barrier: a creator
  // that selected a pre-failure endpoint either appears before this bound
  // or is rejected before publication.
  uint64_t background_rebuild_scan_limit() const {
    std::lock_guard<std::mutex> lock(stripes_mutex_);
    return stripe_count_.load(std::memory_order_acquire);
  }
  // The endpoint overload documents the worker's fault domain; the limit
  // itself is the manager-wide stripe-id upper bound and is intentionally
  // captured under the same publication barrier.
  uint64_t background_rebuild_scan_limit(uint32_t /*failed_endpoint*/) const {
    return background_rebuild_scan_limit();
  }
  // Unsupported obligations must not disappear from completion accounting.
  uint64_t count_rebuild_remaining(uint32_t failed_endpoint) const {
    const uint64_t limit = background_rebuild_scan_limit();
    uint64_t remaining = 0;
    for (uint64_t stripe_id = 0; stripe_id < limit; stripe_id++) {
      BackgroundRebuildStripe view;
      const BackgroundRebuildStatus status =
          background_rebuild_view(stripe_id, failed_endpoint, &view);
      if (status != BackgroundRebuildStatus::Skip) {
        ++remaining;
      }
    }
    return remaining;
  }
  // Inspect one stripe without taking any I/O lock.  Stripe metadata is
  // protected by stripe->mutex; physical addresses and endpoint labels are
  // immutable after publication and are copied as logical bases.
  BackgroundRebuildStatus background_rebuild_view(
      uint64_t stripe_id, uint32_t failed_endpoint,
      BackgroundRebuildStripe *view_out) const {
    if (view_out == nullptr) return BackgroundRebuildStatus::Unsupported;
    *view_out = BackgroundRebuildStripe{};
    if (failed_endpoint >= ::starfish::allocator::remote::remote_global_heap
                               .endpoint_count() ||
        endpoint_is_alive(failed_endpoint))
      return BackgroundRebuildStatus::Unsupported;
    const Stripe *stripe = stripe_by_id(stripe_id);
    if (stripe == nullptr) return BackgroundRebuildStatus::Skip;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (stripe->stripe_id != stripe_id) return BackgroundRebuildStatus::Skip;
    uint8_t failed_shard = 0xff;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if (stripe->shard_endpoint[shard] != failed_endpoint) continue;
      if (failed_shard != 0xff) {
        // A group with two copies on one failed endpoint is outside
        // the single-fault contract, even if its metadata is live.
        return BackgroundRebuildStatus::Unsupported;
      }
      failed_shard = shard;
    }
    if (failed_shard == 0xff) return BackgroundRebuildStatus::Skip;
    if (!stripe->group_stripe) {
      return stripe->live_count == 0 ? BackgroundRebuildStatus::Skip
                                     : BackgroundRebuildStatus::Unsupported;
    }
    if (!endpoints_distinct(*stripe)) {
      return BackgroundRebuildStatus::Unsupported;
    }
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint64_t redirected =
          stripe->rebuilt_base[shard].load(std::memory_order_acquire);
      if (redirected == kInvalidRemoteAddr) continue;
      if (shard == failed_shard) return BackgroundRebuildStatus::Skip;
      // This manager supports one failed shard per stripe.  A second
      // published redirect needs a different recovery protocol.
      return BackgroundRebuildStatus::Unsupported;
    }
    uint64_t live_groups = 0;
    uint64_t live_objects = 0;
    std::vector<uint32_t> live_slots;
    bool busy = false;
    if (!background_live_groups_locked(*stripe, &live_groups, &live_objects,
                                       &live_slots, &busy)) {
      return BackgroundRebuildStatus::Unsupported;
    }
    // Zero *durable* groups does not mean empty: initial writes can still
    // publish their live groups. Wait for all such reservations first.
    if (busy) return BackgroundRebuildStatus::Busy;
    if (live_groups == 0) return BackgroundRebuildStatus::Skip;
    if (stripe->slot_size == 0 ||
        stripe->shard_base[failed_shard] == kInvalidRemoteAddr) {
      return BackgroundRebuildStatus::Unsupported;
    }
    BackgroundRebuildStripe snapshot;
    snapshot.stripe_id = stripe_id;
    snapshot.failed_shard = failed_shard;
    snapshot.failed_endpoint = failed_endpoint;
    snapshot.slot_size = stripe->slot_size;
    snapshot.shard_bytes = shard_table_.shard_size();
    snapshot.original_base = stripe->shard_base;
    snapshot.endpoint = stripe->shard_endpoint;
    snapshot.live_groups = live_groups;
    snapshot.live_objects = live_objects;
    snapshot.live_slot_ids = std::move(live_slots);
    *view_out = std::move(snapshot);
    return busy ? BackgroundRebuildStatus::Busy
                : BackgroundRebuildStatus::Ready;
  }
  // Publish one caller-owned replacement region after the worker has copied
  // the full shard.  Returning false leaves target_base caller-owned, so the
  // caller can release it exactly once on every failed publication.
  bool publish_background_rebuild(const BackgroundRebuildStripe &view,
                                  uint64_t target_base) {
    if (target_base == kInvalidRemoteAddr || view.failed_shard >= kShardCount ||
        view.stripe_id == kInvalidStripeId || view.slot_size == 0 ||
        view.shard_bytes != shard_table_.shard_size() ||
        (target_base % shard_table_.shard_size()) != 0 ||
        view.live_groups == 0 ||
        view.live_groups != view.live_slot_ids.size() ||
        view.live_objects < view.live_groups) {
      return false;
    }
    const auto &cfg = ::starfish::get_config();
    const auto mapped = cfg.map_remote_addr(target_base);
    if (cfg.ft_standby_endpoint < 0 ||
        mapped.first != static_cast<size_t>(cfg.ft_standby_endpoint) ||
        !endpoint_is_alive(mapped.first) ||
        view.failed_endpoint >=
            ::starfish::allocator::remote::remote_global_heap
                .endpoint_count() ||
        endpoint_is_alive(view.failed_endpoint) ||
        !cfg.validate_mapping(target_base, view.shard_bytes))
      return false;
    Stripe *stripe = stripe_by_id(view.stripe_id);
    if (stripe == nullptr) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (!stripe->group_stripe || stripe->stripe_id != view.stripe_id ||
        stripe->slot_size != view.slot_size ||
        stripe->shard_endpoint[view.failed_shard] != view.failed_endpoint ||
        stripe->shard_base[view.failed_shard] == kInvalidRemoteAddr) {
      return false;
    }
    if (!endpoints_distinct(*stripe)) return false;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if (stripe->shard_base[shard] != view.original_base[shard] ||
          stripe->shard_endpoint[shard] != view.endpoint[shard]) {
        return false;
      }
      const uint64_t redirected =
          stripe->rebuilt_base[shard].load(std::memory_order_acquire);
      if (redirected != kInvalidRemoteAddr) return false;
      if (target_base == stripe->shard_base[shard]) return false;
    }
    // Target ownership comes from one fresh whole-region allocation by
    // the sole repair worker. Do not scan the concurrently growing vector.
    uint64_t live_groups = 0;
    uint64_t live_objects = 0;
    std::vector<uint32_t> live_slots;
    bool busy = false;
    if (!background_live_groups_locked(*stripe, &live_groups, &live_objects,
                                       &live_slots, &busy) ||
        busy || live_groups > view.live_groups ||
        live_objects > view.live_objects) {
      return false;
    }
    // Only releases can reduce the live set after a failed endpoint: old
    // stripes are ineligible for new allocation/reuse.  Ensure no new
    // live codeword appeared after the snapshot while allowing a worker
    // to finish if all objects in a snapshotted group were released.
    if (!std::is_sorted(view.live_slot_ids.begin(), view.live_slot_ids.end()))
      return false;
    for (uint32_t current_slot : live_slots)
      if (!std::binary_search(view.live_slot_ids.begin(),
                              view.live_slot_ids.end(), current_slot))
        return false;
    stripe->rebuilt_base[view.failed_shard].store(target_base,
                                                  std::memory_order_release);
    return true;
  }

  // Count one- or two-fault rebuild obligations in the same bounded stripe
  // snapshot used by the recovery worker. Unsupported stripes remain
  // obligations so callers cannot silently drop a safety failure.
  uint64_t count_rebuild_set_remaining(uint64_t missing_endpoint_mask) const {
    const uint64_t limit = background_rebuild_scan_limit();
    uint64_t remaining = 0;
    for (uint64_t stripe_id = 0; stripe_id < limit; stripe_id++) {
      BackgroundRebuildSet view;
      const BackgroundRebuildStatus status =
          background_rebuild_set_view(stripe_id, missing_endpoint_mask, &view);
      if (status != BackgroundRebuildStatus::Skip) {
        ++remaining;
      }
    }
    return remaining;
  }

  // Capture the logical placement and a durable live-codeword snapshot for
  // one failed endpoint role or a pair of failed endpoint roles. The caller
  // supplies the endpoint failure bitmask; this method never changes source
  // placement or allocator ownership.
  BackgroundRebuildStatus background_rebuild_set_view(
      uint64_t stripe_id, uint64_t missing_endpoint_mask,
      BackgroundRebuildSet *view_out) const {
    if (view_out == nullptr) return BackgroundRebuildStatus::Unsupported;
    *view_out = BackgroundRebuildSet{};

    const auto &heap = ::starfish::allocator::remote::remote_global_heap;
    const size_t endpoint_count = heap.endpoint_count();
    if (endpoint_count == 0 || endpoint_count > 64 ||
        missing_endpoint_mask == 0) {
      return BackgroundRebuildStatus::Unsupported;
    }
    const uint64_t valid_endpoint_mask =
        endpoint_count == 64 ? std::numeric_limits<uint64_t>::max()
                             : ((uint64_t{1} << endpoint_count) - 1);
    if ((missing_endpoint_mask & ~valid_endpoint_mask) != 0) {
      return BackgroundRebuildStatus::Unsupported;
    }

    const Stripe *stripe = stripe_by_id(stripe_id);
    if (stripe == nullptr) return BackgroundRebuildStatus::Skip;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (stripe->stripe_id != stripe_id) {
      return BackgroundRebuildStatus::Skip;
    }

    if (!stripe->group_stripe || !endpoints_distinct(*stripe)) {
      return stripe->live_count == 0 ? BackgroundRebuildStatus::Skip
                                     : BackgroundRebuildStatus::Unsupported;
    }

    uint8_t missing_mask = 0;
    uint8_t missing_count = 0;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint32_t endpoint = stripe->shard_endpoint[shard];
      if (endpoint >= endpoint_count || endpoint >= 64) {
        return BackgroundRebuildStatus::Unsupported;
      }
      if ((missing_endpoint_mask & (uint64_t{1} << endpoint)) == 0) {
        continue;
      }
      if (endpoint_is_alive(endpoint)) {
        return BackgroundRebuildStatus::Unsupported;
      }
      missing_mask = static_cast<uint8_t>(missing_mask |
                                          static_cast<uint8_t>(1u << shard));
      ++missing_count;
    }
    if (missing_count == 0) return BackgroundRebuildStatus::Skip;
    if (missing_count > kParityShards ||
        static_cast<uint8_t>(kShardCount - missing_count) < kDataShards) {
      return BackgroundRebuildStatus::Unsupported;
    }
    if (missing_count > 1 &&
        ::starfish::get_config().ft_background_rebuild_failures != 2) {
      return BackgroundRebuildStatus::Unsupported;
    }

    // Every surviving shard is a healthy source. A failure bit that does
    // not name a role in this stripe is harmless; a dead surviving role
    // means the caller's failure snapshot is incomplete.
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if ((missing_mask & static_cast<uint8_t>(1u << shard)) != 0) {
        continue;
      }
      if (!endpoint_is_alive(stripe->shard_endpoint[shard])) {
        return BackgroundRebuildStatus::Unsupported;
      }
    }

    uint8_t published_mask = 0;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint64_t redirected =
          stripe->rebuilt_base[shard].load(std::memory_order_acquire);
      if (redirected == kInvalidRemoteAddr) continue;
      if ((missing_mask & static_cast<uint8_t>(1u << shard)) == 0) {
        return BackgroundRebuildStatus::Unsupported;
      }
      published_mask = static_cast<uint8_t>(published_mask |
                                            static_cast<uint8_t>(1u << shard));
    }
    // A set is published in one call by its sole worker. Partial
    // publication is not a resumable state because it could expose a
    // mixed-generation codeword to readers.
    if (published_mask == missing_mask) return BackgroundRebuildStatus::Skip;
    if (published_mask != 0) return BackgroundRebuildStatus::Unsupported;

    uint64_t live_groups = 0;
    uint64_t live_objects = 0;
    std::vector<uint32_t> live_slots;
    bool busy = false;
    if (!background_live_groups_locked(*stripe, &live_groups, &live_objects,
                                       &live_slots, &busy)) {
      return BackgroundRebuildStatus::Unsupported;
    }
    if (busy) return BackgroundRebuildStatus::Busy;
    if (live_groups == 0) return BackgroundRebuildStatus::Skip;
    if (stripe->slot_size == 0) {
      return BackgroundRebuildStatus::Unsupported;
    }
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if ((missing_mask & static_cast<uint8_t>(1u << shard)) != 0 &&
          stripe->shard_base[shard] == kInvalidRemoteAddr) {
        return BackgroundRebuildStatus::Unsupported;
      }
    }

    BackgroundRebuildSet snapshot;
    snapshot.stripe_id = stripe_id;
    snapshot.slot_size = stripe->slot_size;
    snapshot.shard_bytes = shard_table_.shard_size();
    snapshot.original_base = stripe->shard_base;
    snapshot.endpoint = stripe->shard_endpoint;
    snapshot.missing_mask = missing_mask;
    snapshot.live_groups = live_groups;
    snapshot.live_objects = live_objects;
    snapshot.live_slot_ids = std::move(live_slots);
    *view_out = std::move(snapshot);
    return BackgroundRebuildStatus::Ready;
  }

  // Publish every replacement in a two-fault set after the external worker
  // has completed all RDMA writes. On false, every target remains caller
  // owned. On true, the manager owns all missing-role targets and releases
  // them through release_published_background_targets() at shutdown.
  bool publish_background_rebuild_set(
      const BackgroundRebuildSet &view,
      const std::array<uint64_t, kSmallObjectStripeShardCount> &targets) {
    constexpr uint8_t kAllShardMask = ::starfish::ec_geometry::kAllMask;
    if (view.stripe_id == kInvalidStripeId || view.missing_mask == 0 ||
        (view.missing_mask & static_cast<uint8_t>(~kAllShardMask)) != 0 ||
        view.slot_size == 0 || view.shard_bytes != shard_table_.shard_size() ||
        view.live_groups == 0 ||
        view.live_groups != view.live_slot_ids.size() ||
        view.live_objects < view.live_groups) {
      return false;
    }

    uint8_t missing_count = 0;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if ((view.missing_mask & static_cast<uint8_t>(1u << shard)) != 0) {
        ++missing_count;
      }
    }
    if (missing_count == 0 || missing_count > kParityShards ||
        static_cast<uint8_t>(kShardCount - missing_count) < kDataShards) {
      return false;
    }

    const auto &cfg = ::starfish::get_config();
    if (missing_count > 1 && cfg.ft_background_rebuild_failures != 2) {
      return false;
    }

    const size_t endpoint_count =
        ::starfish::allocator::remote::remote_global_heap.endpoint_count();
    if (endpoint_count == 0 || endpoint_count > 64) return false;

    Stripe *stripe = stripe_by_id(view.stripe_id);
    if (stripe == nullptr) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (!stripe->group_stripe || stripe->stripe_id != view.stripe_id ||
        stripe->slot_size != view.slot_size) {
      return false;
    }
    if (!endpoints_distinct(*stripe)) return false;

    uint8_t actual_missing_mask = 0;
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if (stripe->shard_base[shard] != view.original_base[shard] ||
          stripe->shard_endpoint[shard] != view.endpoint[shard]) {
        return false;
      }
      const uint32_t endpoint = stripe->shard_endpoint[shard];
      if (endpoint >= endpoint_count || endpoint >= 64) return false;
      const uint8_t bit = static_cast<uint8_t>(1u << shard);
      if ((view.missing_mask & bit) != 0) {
        if (endpoint_is_alive(endpoint)) return false;
        actual_missing_mask = static_cast<uint8_t>(actual_missing_mask | bit);
      } else if (!endpoint_is_alive(endpoint)) {
        return false;
      }
      if (stripe->rebuilt_base[shard].load(std::memory_order_acquire) !=
          kInvalidRemoteAddr) {
        // This includes a partial set and prevents a second worker
        // from publishing over an already visible generation.
        return false;
      }
    }
    if (actual_missing_mask != view.missing_mask) return false;

    std::array<uint32_t, kSmallObjectStripeShardCount> target_endpoint{};
    target_endpoint.fill(std::numeric_limits<uint32_t>::max());
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      const uint8_t bit = static_cast<uint8_t>(1u << shard);
      if ((view.missing_mask & bit) == 0) continue;
      const uint64_t target = targets[shard];
      if (target == kInvalidRemoteAddr || (target % view.shard_bytes) != 0 ||
          !cfg.validate_mapping(target, view.shard_bytes)) {
        return false;
      }
      const auto mapped = cfg.map_remote_addr(target);
      if (mapped.first >= endpoint_count || !endpoint_is_alive(mapped.first)) {
        return false;
      }
      if (missing_count == 1) {
        // In legacy one-fault mode the sole replacement is the
        // configured standby. With the dual-fault policy enabled, a
        // stripe created after the first failure may already contain
        // the standby as a survivor; use any other healthy endpoint
        // that is not in the surviving layout.
        if (cfg.ft_background_rebuild_failures != 2 &&
            (cfg.ft_standby_endpoint < 0 ||
             mapped.first != static_cast<size_t>(cfg.ft_standby_endpoint))) {
          return false;
        }
      }
      for (uint8_t prior = 0; prior < kShardCount; prior++) {
        if (stripe->shard_base[prior] == target) return false;
        if ((view.missing_mask & static_cast<uint8_t>(1u << prior)) != 0) {
          if (prior < shard && target_endpoint[prior] == mapped.first) {
            return false;
          }
        } else if (stripe->shard_endpoint[prior] == mapped.first) {
          return false;
        }
      }
      target_endpoint[shard] = static_cast<uint32_t>(mapped.first);
    }

    // The old stripe is frozen after failure: releases may shrink this
    // set, but no new durable codeword may appear after the view.
    uint64_t live_groups = 0;
    uint64_t live_objects = 0;
    std::vector<uint32_t> live_slots;
    bool busy = false;
    if (!background_live_groups_locked(*stripe, &live_groups, &live_objects,
                                       &live_slots, &busy) ||
        busy || live_groups > view.live_groups ||
        live_objects > view.live_objects ||
        !std::is_sorted(view.live_slot_ids.begin(), view.live_slot_ids.end())) {
      return false;
    }
    for (size_t i = 0; i < view.live_slot_ids.size(); i++) {
      if (view.live_slot_ids[i] >= stripe->slots_per_shard ||
          (i != 0 && view.live_slot_ids[i] == view.live_slot_ids[i - 1])) {
        return false;
      }
    }
    for (uint32_t current_slot : live_slots) {
      if (!std::binary_search(view.live_slot_ids.begin(),
                              view.live_slot_ids.end(), current_slot)) {
        return false;
      }
    }

    // No operation below can fail: all mapping, ownership, placement and
    // live-subset checks are complete while holding stripe->mutex.
    for (uint8_t shard = 0; shard < kShardCount; shard++) {
      if ((view.missing_mask & static_cast<uint8_t>(1u << shard)) == 0) {
        continue;
      }
      stripe->rebuilt_base[shard].store(targets[shard],
                                        std::memory_order_release);
    }
    return true;
  }

  // Caller already has stripe/shard identity from the logical group view.
  // O(1), including parity: no reverse-binding changes or global scan.
  uint64_t resolve_rebuilt_addr(uint64_t stripe_id, uint8_t shard,
                                uint64_t logical_addr) const {
    if (shard >= kShardCount) return logical_addr;
    const Stripe *stripe = stripe_by_id(stripe_id);
    if (!stripe) return logical_addr;
    const uint64_t base = stripe->shard_base[shard];
    if (base == kInvalidRemoteAddr || logical_addr < base ||
        logical_addr - base >= shard_table_.shard_size())
      return logical_addr;
    const uint64_t target =
        stripe->rebuilt_base[shard].load(std::memory_order_acquire);
    return target == kInvalidRemoteAddr ? logical_addr
                                        : target + (logical_addr - base);
  }
  // Quiescent lifecycle only: repair fibre, application and eviction I/O
  // must all be joined/drained. Repaired regions are never freed on release.
  void release_background_targets_for_shutdown() {
    release_published_background_targets();
  }
  // Translate a logical address only after its stripe has published a
  // replacement for the containing shard.  The original binding table and
  // Stripe::shard_base are intentionally untouched.
  uint64_t resolve_rebuilt_addr(uint64_t logical_addr) const {
    const Stripe *stripe = nullptr;
    uint8_t shard_idx = 0xff;
    uint64_t logical_base = kInvalidRemoteAddr;
    DecodedBinding binding;
    if (binding_for_addr(logical_addr, &binding) &&
        binding.shard_idx < kDataShards) {
      const Stripe *candidate = stripe_by_id(binding.stripe_id);
      if (candidate != nullptr) {
        const uint64_t base = candidate->shard_base[binding.shard_idx];
        if (base != kInvalidRemoteAddr && logical_addr >= base &&
            logical_addr - base < shard_table_.shard_size()) {
          stripe = candidate;
          shard_idx = binding.shard_idx;
          logical_base = base;
        }
      }
    }
    // Parity regions are deliberately absent from shard_bindings_; locate
    // those logical addresses through immutable stripe geometry.
    if (stripe == nullptr) {
      const uint64_t count = stripe_count_.load(std::memory_order_acquire);
      for (uint64_t id = 0; id < count && stripe == nullptr; id++) {
        const Stripe *candidate = stripe_by_id(id);
        if (candidate == nullptr) continue;
        for (uint8_t shard = kDataShards; shard < kShardCount; shard++) {
          const uint64_t base = candidate->shard_base[shard];
          if (base != kInvalidRemoteAddr && logical_addr >= base &&
              logical_addr - base < shard_table_.shard_size()) {
            stripe = candidate;
            shard_idx = shard;
            logical_base = base;
            break;
          }
        }
      }
    }
    if (stripe == nullptr || shard_idx >= kShardCount ||
        logical_base == kInvalidRemoteAddr) {
      return logical_addr;
    }
    const uint64_t target =
        stripe->rebuilt_base[shard_idx].load(std::memory_order_acquire);
    if (target == kInvalidRemoteAddr) return logical_addr;
    return target + (logical_addr - logical_base);
  }

  // Read-only liveness diagnostics used by recovery/self-check code.
  bool endpoint_is_alive(size_t endpoint_idx) const {
    return ::starfish::allocator::remote::remote_global_heap.endpoint_is_alive(
        endpoint_idx);
  }

  size_t live_endpoint_count() const {
    return ::starfish::allocator::remote::remote_global_heap
        .live_endpoint_count();
  }

  // Address reverse mapping for the allocator side: true iff addr belongs to
  // a data shard handed out by this manager.
  bool owns(uint64_t addr) const { return binding_for_addr(addr, nullptr); }

  // Immutable placement remains valid after the old slot is retired.
  bool data_address_needs_replacement(uint64_t addr) const {
    if (!recovery_replacement_enabled()) return false;
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding) || binding.shard_idx >= kDataShards)
      return false;
    const Stripe *s = stripe_by_id(binding.stripe_id);
    return s && s->group_stripe && !group_endpoints_alive_for_reuse(*s);
  }

  // Full layout of a live data slot, including the parity slot addresses.
  bool get_slot_layout(uint64_t data_addr, SlotLayout *layout_out) const {
    DecodedBinding binding;
    if (!binding_for_addr(data_addr, &binding)) return false;
    if (binding.shard_idx >= kDataShards) return false;

    const Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr) return false;
    uint64_t data_base = stripe->shard_base[binding.shard_idx];
    if (data_base == kInvalidRemoteAddr || data_addr < data_base) {
      return false;
    }
    const uint64_t slot_offset = data_addr - data_base;
    if (stripe->slot_size == 0) return false;
    const uint64_t slot_id = slot_offset / stripe->slot_size;
    if (slot_id >= stripe->slots_per_shard) return false;
    const uint64_t member_offset = slot_offset % stripe->slot_size;
    uint32_t packed_size = 0;
    if (stripe->has_packed_groups.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      const auto group = stripe->packed_groups.find(slot_id);
      if (group != stripe->packed_groups.end()) {
        if (group_state_locked(*stripe, slot_id) != kSlotGroupSealed)
          return false;
        const auto &packed = group->second;
        const size_t index = packed.member_index(binding.shard_idx, member_offset);
        if (index >= packed.member_bytes.size()) return false;
        packed_size = packed.member_bytes[index];
        if (packed_size == 0) return false;
      }
    }
    if (member_offset != 0 && packed_size == 0) return false;

    if (layout_out != nullptr) {
      SlotLayout layout;
      layout.stripe_id = binding.stripe_id;
      layout.bin = binding.bin;
      layout.slot_size = stripe->slot_size;
      layout.slots_per_shard = stripe->slots_per_shard;
      layout.slot_id = static_cast<uint32_t>(slot_id);
      layout.slot_offset = slot_offset;
      layout.packed_object_size = packed_size;
      layout.data_shard_idx = binding.shard_idx;
      layout.data_addr = data_addr;
      layout.data_shard_base = data_base;
      for (uint8_t i = 0; i < kParityShards; i++) {
        uint8_t parity_shard = static_cast<uint8_t>(kDataShards + i);
        uint64_t parity_base = stripe->shard_base[parity_shard];
        if (parity_base == kInvalidRemoteAddr) return false;
        layout.parity_shard_idx[i] = parity_shard;
        layout.parity_shard_base[i] = parity_base;
        layout.parity_addr[i] = parity_base + slot_offset;
      }
      *layout_out = layout;
    }
    return true;
  }

  uint64_t allocate(size_t size) {
    size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size()) {
      return kInvalidRemoteAddr;
    }

    uint64_t leased_addr = kInvalidRemoteAddr;
    uint32_t leased_accounted_size = 0;
    bool leased_from_dead = false;
    if (allocate_from_local_lease(static_cast<uint16_t>(bin), &leased_addr,
                                  &leased_accounted_size, &leased_from_dead)) {
      ::starfish::allocator::remote::remote_global_heap.inc_used_bytes(
          leased_accounted_size, leased_addr);
      return leased_addr;
    }

    auto &pool = pools_[bin];
    while (true) {
      uint64_t stripe_id = pop_candidate(pool);
      if (stripe_id == kInvalidStripeId) break;
      Stripe *stripe = stripe_by_id(stripe_id);
      if (stripe == nullptr) continue;
      uint64_t addr = kInvalidRemoteAddr;
      uint32_t accounted_size = 0;
      bool should_enqueue = false;
      bool from_dead = false;
      {
        std::lock_guard<std::mutex> lock(stripe->mutex);
        if (!stripe->in_pool) continue;
        stripe->in_pool = false;
        if (!stripe_eligible_for_new_group(*stripe)) continue;
        if (!allocate_from_stripe_locked(*stripe, &addr, &from_dead)) {
          continue;
        }
        accounted_size = stripe->slot_size;
        should_enqueue = stripe_has_space_locked(*stripe);
      }
      if (should_enqueue) {
        set_local_lease(static_cast<uint16_t>(bin), stripe_id);
      }
      ::starfish::allocator::remote::remote_global_heap.inc_used_bytes(
          accounted_size, addr);
      return addr;
    }

    Stripe *stripe = create_stripe(bin);
    if (stripe == nullptr) return kInvalidRemoteAddr;
    uint64_t addr = kInvalidRemoteAddr;
    uint32_t accounted_size = 0;
    bool should_enqueue = false;
    bool from_dead = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      bool ok = allocate_from_stripe_locked(*stripe, &addr, &from_dead);
      assert(ok);
      accounted_size = stripe->slot_size;
      should_enqueue = stripe_has_space_locked(*stripe);
    }
    if (should_enqueue) {
      set_local_lease(static_cast<uint16_t>(bin), stripe->stripe_id);
    }
    ::starfish::allocator::remote::remote_global_heap.inc_used_bytes(
        accounted_size, addr);
    return addr;
  }

  // Removes a small object from its stripe slot and re-queues the stripe if it
  // regained capacity.
  bool mark_dead(uint64_t addr) {
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding)) return false;
    Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr || binding.shard_idx >= kDataShards) {
      return false;
    }

    bool should_enqueue = false;
    uint32_t accounted_size = 0;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      uint64_t base = stripe->shard_base[binding.shard_idx];
      if (base == kInvalidRemoteAddr || addr < base) return false;
      uint64_t offset = addr - base;
      if (stripe->slot_size == 0 || (offset % stripe->slot_size) != 0) {
        return false;
      }
      uint64_t slot = offset / stripe->slot_size;
      if (slot >= stripe->slots_per_shard) return false;
      // Slots owned by a slot group belong to the group and are only
      // released as a whole (mark_dead_group); never break a group up.
      if (group_owns_slot_locked(*stripe, static_cast<uint32_t>(slot))) {
        return false;
      }
      if (stripe->dead_bits[binding.shard_idx].test(slot) ||
          stripe->free_bits[binding.shard_idx].test(slot)) {
        return false;
      }
      stripe->dead_bits[binding.shard_idx].set(slot);
      assert(stripe->live_count > 0);
      stripe->live_count--;
      stripe->dead_count++;
      accounted_size = stripe->slot_size;
      should_enqueue = mark_queued_if_has_space_locked(*stripe);
    }
    ::starfish::allocator::remote::remote_global_heap.dec_used_bytes(
        accounted_size, addr);
    if (should_enqueue) {
      push_candidate(binding.bin, binding.stripe_id);
    }
    return true;
  }

  // Conservative pressure hint used by eviction admission. A nonempty
  // group-pool queue means at least one previously provisioned stripe may
  // have a whole group slot; stale queue entries are harmless and merely
  // suppress this pressure signal until the normal allocator revalidates.
  bool has_unallocated_group_slot(uint16_t bin) {
    if (bin >= group_pools_.size()) return false;
    auto &pool = group_pools_[bin];
    std::lock_guard<std::mutex> lock(pool.mutex);
    return !pool.stripes_with_space.empty();
  }

  // ---------------------------- slot-group API ----------------------------
  // Allocates one slot group whose size class contains `size`. The handle
  // holds all data and parity segments and their common slot offset/size;
  // handle.id identifies the group for seal / release / layout
  // queries. Returns false if fewer than kShardCount endpoints are available
  // or if no stripe has kData data slots free at one common offset.
  bool allocate_slot_group(size_t size, SlotGroupHandle *group_out,
                           bool backup_growth = false,
                           bool recovery_replacement = false) {
    if (group_out == nullptr) return false;
    if (recovery_replacement &&
        (backup_growth || !recovery_replacement_enabled()))
      return false;
    if (count_endpoints_for_new_allocations() < kShardCount) {
      // Distinct live endpoints per shard are required. A
      // configured standby is counted only after failure activation.
      return false;
    }
    size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size()) return false;

    auto &pool = group_pools_[bin];
    while (true) {
      uint64_t stripe_id = pop_candidate(pool);
      if (stripe_id == kInvalidStripeId) break;
      Stripe *stripe = stripe_by_id(stripe_id);
      if (stripe == nullptr) continue;
      uint32_t slot_id = 0;
      bool should_enqueue = false;
      {
        std::lock_guard<std::mutex> lock(stripe->mutex);
        if (!stripe->in_group_pool) continue;
        stripe->in_group_pool = false;
        // A released pre-failure group may still be present in the
        // candidate pool.  Never hand it out after one of its old
        // physical endpoints died; its handle remains available to
        // the recovery path at its original addresses.
        if (!stripe_eligible_for_new_group(*stripe)) continue;
        if (!endpoints_distinct(*stripe)) continue;
        if (!allocate_group_from_stripe_locked(*stripe, &slot_id)) {
          continue;
        }
        should_enqueue = mark_group_queued_if_has_space_locked(*stripe);
      }
      if (should_enqueue) {
        push_group_candidate(static_cast<uint16_t>(bin), stripe_id);
      }
      return fill_group_handle(*stripe, static_cast<uint16_t>(bin), slot_id,
                               group_out);
    }

    Stripe *stripe =
        create_stripe(bin, true, backup_growth, recovery_replacement);
    if (stripe == nullptr) return false;
#ifdef STARFISH_REBUILD_TEST_HOOK
    if (background_test_after_create)
      background_test_after_create(this, stripe->stripe_id);
#endif
    uint32_t slot_id = 0;
    bool should_enqueue = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (!allocate_group_from_stripe_locked(*stripe, &slot_id)) {
        return false;
      }
      should_enqueue = mark_group_queued_if_has_space_locked(*stripe);
    }
    if (should_enqueue) {
      push_group_candidate(static_cast<uint16_t>(bin), stripe->stripe_id);
    }
    return fill_group_handle(*stripe, static_cast<uint16_t>(bin), slot_id,
                             group_out);
  }

  bool allocate_packed_group(uint32_t fragment_stride, uint32_t member_stride,
                             uint32_t behavior_group, SlotGroupHandle *out,
                             uint32_t members_per_shard = 0) {
    if (out == nullptr || member_stride == 0 ||
        fragment_stride / member_stride < 2 ||
        fragment_stride > 64 * 1024 ||
        behavior_group >= kReuseBehaviorGroupCount) {
      return false;
    }
    if (members_per_shard == 0)
      members_per_shard = fragment_stride / member_stride;
    const uint64_t member_extent =
        static_cast<uint64_t>(members_per_shard) * member_stride;
    if (members_per_shard < 2 || member_extent > fragment_stride) return false;
    PackedGroup packed;
    packed.member_stride = member_stride;
    packed.members_per_shard = members_per_shard;
    packed.behavior_group = behavior_group;
    packed.member_bytes.resize(kDataShards * packed.members_per_shard);
    packed.retired_member_bytes.resize(kDataShards * packed.members_per_shard);
    if (!allocate_slot_group(fragment_stride, out)) return false;
    if (out->slot_size < member_extent) {
      mark_dead_group(out->id);
      return false;
    }
    auto *stripe = stripe_by_id(out->id.stripe_id);
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const bool inserted =
        stripe->packed_groups.emplace(out->id.slot_id, std::move(packed)).second;
    ASSERT(inserted);
    stripe->has_packed_groups.store(true, std::memory_order_release);
    return true;
  }

  bool reserve_packed_slot(const SlotGroupId &id, uint32_t ordinal,
                           uint32_t payload_size, uint64_t *addr) {
    auto *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || addr == nullptr ||
        id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    auto it = stripe->packed_groups.find(id.slot_id);
    if (it == stripe->packed_groups.end() ||
        group_state_locked(*stripe, id.slot_id) != kSlotGroupInProgress) {
      return false;
    }
    auto &packed = it->second;
    if (ordinal >= packed.member_bytes.size() || payload_size == 0 ||
        payload_size > packed.member_stride || packed.member_bytes[ordinal] != 0) {
      return false;
    }
    const auto shard = ordinal / packed.members_per_shard;
    const auto member = ordinal % packed.members_per_shard;
    *addr = stripe->shard_base[shard] +
            static_cast<uint64_t>(id.slot_id) * stripe->slot_size +
            static_cast<uint64_t>(member) * packed.member_stride;
    packed.member_bytes[ordinal] = payload_size;
    packed.retired_member_bytes[ordinal] = 0;
    ++packed.live_members;
    ++packed.live_per_shard[shard];
    return true;
  }

  bool seal_packed_group(const SlotGroupId &id) {
    auto *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const auto it = stripe->packed_groups.find(id.slot_id);
    if (it == stripe->packed_groups.end() || it->second.live_members == 0)
      return false;
    const auto &packed = it->second;
    std::array<uint32_t, kDataShards> payload{};
    uint8_t live_mask = 0;
    for (size_t shard = 0; shard < kDataShards; ++shard) {
      const size_t first = shard * packed.members_per_shard;
      for (size_t i = 0; i < packed.members_per_shard; ++i)
        payload[shard] += packed.member_bytes[first + i];
      if (payload[shard] != 0) live_mask |= static_cast<uint8_t>(1u << shard);
    }
    return seal_slot_group_locked(stripe, id, live_mask, payload.data(),
                                  packed.behavior_group);
  }

  // Allocate a bounded prefix of fresh split groups.  The caller owns the
  // returned handles until it either seals them or retires an unused handle
  // with mark_dead_group().  A candidate Stripe is checked once and its
  // mutex is held while the existing group allocator reserves the prefix;
  // all state/generation/accounting transitions therefore remain exactly the
  // scalar path's transitions.  The candidate-pool marker is still updated
  // and requeued through the same helper, so this is not a private lease.
  size_t allocate_slot_group_batch(size_t size, SlotGroupHandle *groups,
                                   size_t capacity, bool backup_growth = false,
                                   bool recovery_replacement = false) {
    constexpr size_t kMaxBatch = 8;
    if (groups == nullptr || capacity == 0) return 0;
    capacity = std::min(capacity, kMaxBatch);
    if (recovery_replacement &&
        (backup_growth || !recovery_replacement_enabled()))
      return 0;
    if (count_endpoints_for_new_allocations() < kShardCount) return 0;

    const size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size()) return 0;

    size_t total = 0;
    auto allocate_from_stripe = [&](Stripe *stripe,
                                    bool from_group_pool) -> size_t {
      if (stripe == nullptr) return 0;
      std::array<uint32_t, kMaxBatch> slots{};
      size_t local = 0;
      bool should_enqueue = false;
      {
        std::lock_guard<std::mutex> lock(stripe->mutex);
        if (from_group_pool) {
          if (!stripe->in_group_pool) return 0;
          stripe->in_group_pool = false;
        }
        if (!stripe_eligible_for_new_group(*stripe) ||
            !endpoints_distinct(*stripe)) {
          return 0;
        }
        while (local < capacity - total) {
          uint32_t slot_id = 0;
          if (!allocate_group_from_stripe_locked(*stripe, &slot_id)) break;
          slots[local++] = slot_id;
        }
        if (local != 0) {
          const size_t allocated = local;
          bool handles_valid = true;
          for (size_t i = 0; i < allocated; ++i) {
            if (!fill_group_handle(*stripe, static_cast<uint16_t>(bin),
                                   slots[i], &groups[total + i], false)) {
              handles_valid = false;
              break;
            }
          }
          if (!handles_valid) {
            // This is defensive (the endpoint/layout checks above
            // make it unreachable); never leak a partially filled
            // batch if a physical handle is malformed.
            for (size_t i = 0; i < allocated; ++i) {
              SlotGroupId id{stripe->stripe_id, slots[i]};
              if (!mark_dead_group_locked(*stripe, id)) {
                ERROR("ec_split: failed to retire malformed batch group");
              }
            }
            local = 0;
          }
          should_enqueue = mark_group_queued_if_has_space_locked(*stripe);
        }
      }
      if (should_enqueue) {
        push_group_candidate(static_cast<uint16_t>(bin), stripe->stripe_id);
      }
      total += local;
      return local;
    };

    auto &pool = group_pools_[bin];
    while (total < capacity) {
      const uint64_t stripe_id = pop_candidate(pool);
      if (stripe_id == kInvalidStripeId) break;
      Stripe *stripe = stripe_by_id(stripe_id);
      (void)allocate_from_stripe(stripe, true);
    }
    if (total != 0) return total;

    Stripe *stripe =
        create_stripe(bin, true, backup_growth, recovery_replacement);
    if (stripe != nullptr) {
#ifdef STARFISH_REBUILD_TEST_HOOK
      if (background_test_after_create)
        background_test_after_create(this, stripe->stripe_id);
#endif
      (void)allocate_from_stripe(stripe, false);
    }
    return total;
  }

  // A worker-owned preallocated handle may sit across fibre yields.  Check
  // the immutable layout and current endpoint policy before consuming it;
  // callers retire the whole unused batch when this returns false.
  bool group_handle_eligible_for_new_group(
      const SlotGroupHandle &handle) const {
    if (!handle.id.valid()) return false;
    const Stripe *stripe = stripe_by_id(handle.id.stripe_id);
    if (stripe == nullptr || stripe->bin != handle.bin ||
        stripe->slot_size != handle.slot_size ||
        stripe->slots_per_shard != handle.slots_per_shard ||
        handle.id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    return endpoints_distinct(*stripe) &&
           stripe_eligible_for_new_group(*stripe);
  }

  // Reserve one retired data slot from a sealed, durable, non-split group.
  // Candidate lookup is two-level indexed: (bin, behavior) selects an
  // atomic stripe-summary bitmap, then the stripe-local candidate bitmap
  // selects a slot. The reservation leaves group_live_mask unchanged until
  // commit, so a concurrent reader/recovery path still describes old codeword.
  bool begin_slot_reuse_indexed(
      size_t size, uint32_t behavior_group, SlotReuse *reuse_out,
      bool *busy_out = nullptr,
      ::starfish::profile::ec_rmw_prepare::Trace *trace = nullptr) {
    if (busy_out != nullptr) *busy_out = false;
    if (!::starfish::ec_benchmark_phase::enabled()) return false;
    if (reuse_out == nullptr || size == 0) return false;
    *reuse_out = SlotReuse{};
    const size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size() || size > slot_size ||
        size > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    if (!reuse_behavior_indexable(behavior_group) || stripe_capacity_ == 0) {
      return false;
    }

    auto &cursor = local_reuse_cursor_;
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    if (count == 0) return false;
    if (cursor.owner != this) {
      cursor.owner = this;
      cursor.next_stripe = 0;
      cursor.legacy_next_stripe = 0;
    }
    constexpr size_t kStripeCandidateBudget = 64;
    auto &summary = reuse_summary(static_cast<uint16_t>(bin), behavior_group);
    for (size_t visited = 0; visited < kStripeCandidateBudget; visited++) {
      size_t index = 0;
      bool summary_found = false;
      {
        ::starfish::profile::ec_rmw_prepare::Scope summary_scope(
            trace != nullptr ? &trace->summary : nullptr);
        summary_found = summary.find_set(cursor.next_stripe, &index);
      }
      if (trace != nullptr) {
        trace->summary_calls++;
        if (!summary_found || index >= count) {
          trace->summary_misses++;
        }
      }
      if (!summary_found || index >= count) {
        return false;
      }
      cursor.next_stripe = (index + 1) % count;
      Stripe *stripe = stripe_by_id(index);
      if (stripe == nullptr) {
        summary.reset(index);
        continue;
      }

      ::starfish::profile::ec_rmw_prepare::Scope lock_wait(
          trace != nullptr ? &trace->lock_wait : nullptr);
      std::lock_guard<std::mutex> lock(stripe->mutex);
      lock_wait.stop();
      ::starfish::profile::ec_rmw_prepare::Scope stripe_held(
          trace != nullptr ? &trace->stripe_held : nullptr);
      if (stripe->bin != bin || stripe->slot_size != slot_size ||
          stripe->group_state_words.empty() || !endpoints_distinct(*stripe) ||
          !group_endpoints_alive_for_reuse(*stripe) ||
          !stripe_eligible_for_new_group(*stripe)) {
        // The candidate may have become invalid after publication
        // (endpoint death/standby activation); clear exact bits while
        // holding the stripe lock so no later publication is lost.
        if (stripe->bin == bin && stripe->slot_size == slot_size) {
          {
            ::starfish::profile::ec_rmw_prepare::Scope index_scope(
                trace != nullptr ? &trace->index : nullptr);
            clear_all_reuse_index_locked(*stripe);
            summary.reset(index);
          }
        } else {
          summary.reset(index);
        }
        continue;
      }
      auto &candidates = stripe->reuse_bits[behavior_group];
      size_t slot = 0;
      if (!candidates.find_set(stripe->reuse_scan_slot, &slot) ||
          slot >= stripe->slots_per_shard) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_summary_if_empty_locked(*stripe, behavior_group);
          refresh_reuse_hint_locked(*stripe);
        }
        continue;
      }
      stripe->reuse_scan_slot =
          (static_cast<uint32_t>(slot) + 1) % stripe->slots_per_shard;
      const uint32_t slot_id = static_cast<uint32_t>(slot);
      if (group_state_locked(*stripe, slot_id) != kSlotGroupSealed ||
          slot_id >= stripe->group_durable.size() ||
          stripe->group_durable[slot_id] == 0 ||
          slot_id >= stripe->group_is_split.size() ||
          stripe->group_is_split[slot_id] != 0 ||
          slot_id >= stripe->group_behavior_group.size() ||
          stripe->group_behavior_group[slot_id] != behavior_group) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      const uint8_t live =
          static_cast<uint8_t>(stripe->group_live_mask[slot_id] & ::starfish::ec_geometry::kDataMask);
      const uint8_t holes = static_cast<uint8_t>(~live & ::starfish::ec_geometry::kDataMask);
      if (holes == 0) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      if (group_update_pending_locked(*stripe, slot_id)) {
        if (busy_out != nullptr) *busy_out = true;
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      const uint8_t data_shard =
          static_cast<uint8_t>(__builtin_ctz(static_cast<unsigned>(holes)));
      SlotGroupHandle handle;
      if (!fill_group_handle(*stripe, stripe->bin, slot_id, &handle)) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      if (slot_id >= stripe->group_generation.size()) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      if (!stripe->group_payload_sizes.reserve(
              slot_id, static_cast<uint32_t>(size)))
        return false;
      const uint64_t generation =
          next_group_generation_locked(*stripe, slot_id);
      if (generation == 0) {
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_reuse_key_locked(*stripe, slot_id, behavior_group);
        }
        continue;
      }
      stripe->group_pending_mask[slot_id] =
          static_cast<uint8_t>(1u << data_shard);
      // Pending target is no longer readable/reusable. Clear exact
      // candidate bit and summary before exposing reservation.
      {
        ::starfish::profile::ec_rmw_prepare::Scope index_scope(
            trace != nullptr ? &trace->index : nullptr);
        clear_reuse_key_locked(*stripe, slot_id, behavior_group);
      }
      reuse_out->group = handle;
      reuse_out->generation = generation;
      reuse_out->data_shard = data_shard;
      reuse_out->size = static_cast<uint32_t>(size);
      reuse_out->behavior_group = behavior_group;
      return true;
    }
    return false;
  }

  // Reserve independent holes by metadata Stripe, holding each selected
  // Stripe's mutex only once.  Each output still owns its own handle, data
  // shard, generation and pending bit; this is an allocator metadata
  // optimization, not a wider EC transaction.
  //
  // The indexed bitmap is exact for the requested behavior key.  A stale
  // candidate is cleared only from that key in the normal path; the full
  // six-key cleanup remains reserved for an invalid Stripe/endpoint state.
  // The return value is a successful prefix; later output pointers are not
  // touched when candidate supply is exhausted.
  size_t begin_slot_reuse_indexed_batch(
      size_t size, uint32_t behavior_group, SlotReuse **outputs,
      size_t capacity, bool *busy_out = nullptr,
      ::starfish::profile::ec_rmw_prepare::Trace *trace = nullptr) {
    if (busy_out != nullptr) *busy_out = false;
    if (outputs == nullptr || capacity == 0 || size == 0) return 0;
    for (size_t i = 0; i < capacity; ++i) {
      if (outputs[i] == nullptr) return 0;
    }
    if (!::starfish::ec_benchmark_phase::enabled()) return 0;
    if (!reuse_behavior_indexable(behavior_group) || stripe_capacity_ == 0) {
      return 0;
    }

    const size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size() || size > slot_size ||
        size > std::numeric_limits<uint32_t>::max()) {
      return 0;
    }

    auto &cursor = local_reuse_cursor_;
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    if (count == 0) return 0;
    if (cursor.owner != this) {
      cursor.owner = this;
      cursor.next_stripe = 0;
      cursor.legacy_next_stripe = 0;
    }

    constexpr size_t kStripeCandidateBudget = 64;
    auto &summary = reuse_summary(static_cast<uint16_t>(bin), behavior_group);
    size_t total_acquired = 0;
    for (size_t visited = 0; visited < kStripeCandidateBudget; ++visited) {
      size_t index = 0;
      bool summary_found = false;
      {
        ::starfish::profile::ec_rmw_prepare::Scope summary_scope(
            trace != nullptr ? &trace->summary : nullptr);
        summary_found = summary.find_set(cursor.next_stripe, &index);
      }
      if (trace != nullptr) {
        ++trace->summary_calls;
        if (!summary_found || index >= count) ++trace->summary_misses;
      }
      if (!summary_found || index >= count) return total_acquired;
      cursor.next_stripe = (index + 1) % count;
      Stripe *stripe = stripe_by_id(index);
      if (stripe == nullptr) {
        summary.reset(index);
        continue;
      }

      ::starfish::profile::ec_rmw_prepare::Scope lock_wait(
          trace != nullptr ? &trace->lock_wait : nullptr);
      std::lock_guard<std::mutex> lock(stripe->mutex);
      lock_wait.stop();
      ::starfish::profile::ec_rmw_prepare::Scope stripe_held(
          trace != nullptr ? &trace->stripe_held : nullptr);

      if (stripe->bin != bin || stripe->slot_size != slot_size ||
          stripe->group_state_words.empty() || !endpoints_distinct(*stripe) ||
          !group_endpoints_alive_for_reuse(*stripe) ||
          !stripe_eligible_for_new_group(*stripe)) {
        // Endpoint/Stripe invalidation is the exceptional path where
        // all keys must be cleared while this lock is held.
        if (stripe->bin == bin && stripe->slot_size == slot_size) {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          clear_all_reuse_index_locked(*stripe);
          summary.reset(index);
        } else {
          summary.reset(index);
        }
        continue;
      }

      auto &candidates = stripe->reuse_bits[behavior_group];
      while (total_acquired < capacity) {
        size_t slot = 0;
        if (!candidates.find_set(stripe->reuse_scan_slot, &slot) ||
            slot >= stripe->slots_per_shard) {
          break;
        }
        stripe->reuse_scan_slot =
            (static_cast<uint32_t>(slot) + 1) % stripe->slots_per_shard;
        const uint32_t slot_id = static_cast<uint32_t>(slot);

        const bool structurally_valid =
            group_state_locked(*stripe, slot_id) == kSlotGroupSealed &&
            slot_id < stripe->group_durable.size() &&
            stripe->group_durable[slot_id] != 0 &&
            slot_id < stripe->group_is_split.size() &&
            stripe->group_is_split[slot_id] == 0 &&
            slot_id < stripe->group_live_mask.size() &&
            slot_id < stripe->group_pending_mask.size() &&
            slot_id < stripe->group_generation.size() &&
            slot_id < stripe->group_behavior_group.size() &&
            stripe->group_behavior_group[slot_id] == behavior_group;
        if (!structurally_valid) {
          // Behavior is immutable for a sealed group, so a
          // stale indexed bit can be removed from this key only.
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
          continue;
        }

        const uint8_t live =
            static_cast<uint8_t>(stripe->group_live_mask[slot_id] & ::starfish::ec_geometry::kDataMask);
        const uint8_t holes = static_cast<uint8_t>(~live & ::starfish::ec_geometry::kDataMask);
        if (holes == 0) {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
          continue;
        }
        if (group_update_pending_locked(*stripe, slot_id)) {
          if (busy_out != nullptr) *busy_out = true;
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
          continue;
        }

        const uint8_t data_shard =
            static_cast<uint8_t>(__builtin_ctz(static_cast<unsigned>(holes)));
        SlotGroupHandle handle;
        if (!fill_group_handle(*stripe, stripe->bin, slot_id, &handle)) {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
          continue;
        }
        if (!stripe->group_payload_sizes.reserve(
                slot_id, static_cast<uint32_t>(size)))
          break;
        const uint64_t generation =
            next_group_generation_locked(*stripe, slot_id);
        if (generation == 0) {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
          continue;
        }

        // The output pointer was checked before touching metadata;
        // assigning it cannot leave a pending reservation without
        // a caller-visible SlotReuse record.
        stripe->group_pending_mask[slot_id] =
            static_cast<uint8_t>(1u << data_shard);
        {
          ::starfish::profile::ec_rmw_prepare::Scope index_scope(
              trace != nullptr ? &trace->index : nullptr);
          candidates.reset(slot_id);
        }
        SlotReuse &reuse = *outputs[total_acquired];
        reuse = SlotReuse{};
        reuse.group = handle;
        reuse.generation = generation;
        reuse.data_shard = data_shard;
        reuse.size = static_cast<uint32_t>(size);
        reuse.behavior_group = behavior_group;
        ++total_acquired;
      }

      // Publish/clear the manager summary only once for this Stripe;
      // all exact candidate bits above were changed under stripe->mutex.
      {
        ::starfish::profile::ec_rmw_prepare::Scope index_scope(
            trace != nullptr ? &trace->index : nullptr);
        const bool remaining = candidates.any_set();
        if (!remaining) {
          clear_reuse_summary_if_empty_locked(*stripe, behavior_group);
        }
        refresh_reuse_hint_locked(*stripe);
      }
      if (total_acquired == capacity) return total_acquired;
    }
    return total_acquired;
  }

  // Compatibility entry point. All callers now share indexed lookup; no
  // phase flag is set. The legacy path intentionally preserves its bounded
  // hint-guided scan and all prior behavior when phased mode is disabled.
  bool begin_slot_reuse(size_t size, uint32_t behavior_group,
                        SlotReuse *reuse_out, bool *busy_out = nullptr) {
    if (busy_out != nullptr) *busy_out = false;
    if (reuse_out == nullptr || size == 0) return false;
    *reuse_out = SlotReuse{};
    const size_t bin = bin_from_size(size);
    const uint32_t slot_size =
        static_cast<uint32_t>(::starfish::allocator::get_bin_size(bin));
    if (slot_size > shard_table_.shard_size() || size > slot_size ||
        size > std::numeric_limits<uint32_t>::max()) {
      return false;
    }

    auto &cursor = local_reuse_cursor_;
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    if (count == 0) return false;
    if (cursor.owner != this) {
      cursor.owner = this;
      cursor.next_stripe = 0;
      cursor.legacy_next_stripe = 0;
    }
    const size_t start = cursor.legacy_next_stripe % count;
    constexpr size_t kStripeScanBudget = 64;
    constexpr size_t kSlotScanBudget = 128;
    const size_t stripe_budget = std::min(count, kStripeScanBudget);
    for (size_t visited = 0; visited < stripe_budget; visited++) {
      const size_t index = (start + visited) % count;
      cursor.legacy_next_stripe = (index + 1) % count;
      Stripe *stripe = stripe_by_id(index);
      if (stripe == nullptr) continue;
      if (stripe->bin != bin || stripe->slot_size != slot_size ||
          !stripe->reuse_candidate.load(std::memory_order_acquire)) {
        continue;
      }

      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (stripe->group_state_words.empty() || !endpoints_distinct(*stripe) ||
          !group_endpoints_alive_for_reuse(*stripe) ||
          !stripe_eligible_for_new_group(*stripe)) {
        continue;
      }
      const size_t slot_count = stripe->slots_per_shard;
      if (slot_count == 0) continue;
      const size_t slot_start = stripe->reuse_scan_slot % slot_count;
      const size_t slot_budget = std::min(slot_count, kSlotScanBudget);
      bool found_any_hole = false;
      for (size_t step = 0; step < slot_budget; step++) {
        const uint32_t slot =
            static_cast<uint32_t>((slot_start + step) % slot_count);
        stripe->reuse_scan_slot = (slot + 1) % stripe->slots_per_shard;
        if (group_state_locked(*stripe, slot) != kSlotGroupSealed ||
            slot >= stripe->group_durable.size() ||
            stripe->group_durable[slot] == 0 ||
            slot >= stripe->group_is_split.size() ||
            stripe->group_is_split[slot] != 0 ||
            stripe->packed_groups.contains(slot)) {
          continue;
        }
        const uint8_t live =
            static_cast<uint8_t>(stripe->group_live_mask[slot] & ::starfish::ec_geometry::kDataMask);
        const uint8_t holes = static_cast<uint8_t>(~live & ::starfish::ec_geometry::kDataMask);
        if (holes == 0) continue;
        found_any_hole = true;
        if (slot >= stripe->group_behavior_group.size() ||
            stripe->group_behavior_group[slot] != behavior_group) {
          continue;
        }
        if (group_update_pending_locked(*stripe, slot)) {
          if (busy_out != nullptr) *busy_out = true;
          continue;
        }
        const uint8_t data_shard =
            static_cast<uint8_t>(__builtin_ctz(static_cast<unsigned>(holes)));
        SlotGroupHandle handle;
        if (!fill_group_handle(*stripe, stripe->bin, slot, &handle)) {
          continue;
        }
        if (slot >= stripe->group_generation.size()) continue;
        if (!stripe->group_payload_sizes.reserve(
                slot, static_cast<uint32_t>(size)))
          return false;
        const uint64_t generation = next_group_generation_locked(*stripe, slot);
        if (generation == 0) continue;
        stripe->group_pending_mask[slot] =
            static_cast<uint8_t>(1u << data_shard);
        update_ec_hole_locked(*stripe, slot);
        reuse_out->group = handle;
        reuse_out->generation = generation;
        reuse_out->data_shard = data_shard;
        reuse_out->size = static_cast<uint32_t>(size);
        reuse_out->behavior_group = behavior_group;
        return true;
      }
      if (!found_any_hole && !stripe_has_reuse_candidate_locked(*stripe)) {
        stripe->reuse_candidate.store(false, std::memory_order_release);
      }
    }
    return false;
  }

 private:
  // Shared by the indexed probe and the original physical cursor. A bitmap
  // does not confer ownership. Revalidate the complete group under the same
  // stripe lock before bumping the generation and installing a pending bit.
  bool reserve_ec_update_slot_locked(Stripe *stripe, uint32_t slot,
                                     uint32_t member_stride, size_t size,
                                     uint32_t behavior_group,
                                     EcUpdateReservation *reuse_out,
                                     bool *busy_out,
                                     uint8_t preferred_shard = kDataShards) {
    if (group_state_locked(*stripe, slot) != kSlotGroupSealed ||
        slot >= stripe->group_durable.size() ||
        stripe->group_durable[slot] == 0 ||
        slot >= stripe->group_is_split.size() ||
        stripe->group_is_split[slot] != 0 ||
        slot >= stripe->group_pending_mask.size() ||
        slot >= stripe->group_generation.size() ||
        slot >= stripe->group_behavior_group.size() ||
        stripe->group_behavior_group[slot] != behavior_group) {
      return false;
    }
    if (group_update_pending_locked(*stripe, slot)) {
      if (busy_out != nullptr) *busy_out = true;
      return false;
    }

    // A packed group needs at least two strides. Check busy above even
    // on a stride mismatch, then reject full or incompatible candidates
    // before initializing the reservation and its segment records.
    if (stripe->slot_size == member_stride &&
        (slot >= stripe->group_live_mask.size() ||
         stripe->group_live_mask[slot] == ::starfish::ec_geometry::kDataMask))
      return false;
    const auto packed_it = stripe->packed_groups.find(slot);
    if (packed_it != stripe->packed_groups.end()) {
      if (preferred_shard != kDataShards) return false;
      const auto &packed = packed_it->second;
      if (packed.behavior_group != behavior_group ||
          packed.member_stride != member_stride ||
          packed.members_per_shard == 0 ||
          packed.member_bytes.empty() ||
          packed.member_bytes.size() !=
              packed.retired_member_bytes.size() ||
          packed.live_members >= packed.member_bytes.size()) {
        return false;
      }
    } else if (stripe->slot_size != member_stride) {
      return false;
    }

    EcUpdateReservation candidate{};
    if (packed_it != stripe->packed_groups.end()) {
      auto &packed = packed_it->second;
      const size_t members = packed.member_bytes.size();
      const size_t start = packed.member_scan_ordinal % members;
      size_t ordinal = members;
      for (size_t n = 0; n < members; ++n) {
        const size_t probe = (start + n) % members;
        if (packed.member_bytes[probe] == 0) {
          ordinal = probe;
          packed.member_scan_ordinal =
              static_cast<uint32_t>((probe + 1) % members);
          break;
        }
      }
      if (ordinal == members) return false;
      const uint8_t shard = static_cast<uint8_t>(
          ordinal / packed.members_per_shard);
      const uint32_t member = static_cast<uint32_t>(
          ordinal % packed.members_per_shard);
      const uint64_t byte_offset =
          static_cast<uint64_t>(member) * packed.member_stride;
      if (shard >= kDataShards ||
          byte_offset + packed.member_stride > stripe->slot_size) {
        return false;
      }
      candidate.layout = EcUpdateLayout::PackedMember;
      candidate.data_shard = shard;
      candidate.byte_offset = static_cast<uint32_t>(byte_offset);
      candidate.write_bytes = packed.member_stride;
      candidate.old_size = packed.retired_member_bytes[ordinal];
      candidate.member_ordinal = static_cast<uint32_t>(ordinal);
      candidate.dead_slots = static_cast<uint32_t>(
          packed.member_bytes.size() - packed.live_members);
      candidate.capacity_slots =
          static_cast<uint32_t>(packed.member_bytes.size());
    } else {
      const uint8_t live =
          static_cast<uint8_t>(stripe->group_live_mask[slot] & ::starfish::ec_geometry::kDataMask);
      const uint8_t holes = static_cast<uint8_t>(~live & ::starfish::ec_geometry::kDataMask);
      if (holes == 0) return false;
      const uint8_t shard = preferred_shard < kDataShards ? preferred_shard :
          static_cast<uint8_t>(__builtin_ctz(static_cast<unsigned>(holes)));
      if (!(holes & (1u << shard))) return false;
      candidate.layout = EcUpdateLayout::WholeSlot;
      candidate.data_shard = shard;
      candidate.byte_offset = 0;
      candidate.write_bytes = stripe->slot_size;
      candidate.old_size =
          slot < stripe->group_payload_sizes.size()
              ? stripe->group_payload_sizes.get(slot, shard)
              : 0;
      candidate.dead_slots =
          static_cast<uint32_t>(kDataShards -
                                __builtin_popcount(static_cast<unsigned>(live)));
      candidate.capacity_slots = kDataShards;
    }

    SlotGroupHandle handle;
    if (!fill_group_handle(*stripe, stripe->bin, slot, &handle)) return false;
    if (!stripe->group_payload_sizes.reserve(slot, static_cast<uint32_t>(size)))
      return false;
    const uint64_t generation =
        next_group_generation_locked(*stripe, slot);
    if (generation == 0) return false;
    candidate.group = handle;
    candidate.generation = generation;
    candidate.size = static_cast<uint32_t>(size);
    candidate.behavior_group = behavior_group;
    stripe->group_pending_mask[slot] =
        static_cast<uint8_t>(1u << candidate.data_shard);
    if (!candidate.packed_member()) {
      update_reuse_index_locked(*stripe, slot);
    }
    update_ec_hole_locked(*stripe, slot);
    *reuse_out = candidate;
    return true;
  }

  // Prefer a previous physical position only while it is an ordinary
  // eligible vacancy. It may have been recycled any number of times.
  // A miss changes nothing, and a hit still starts a new generation and
  // reads the actual previous bytes at the data participant.
  bool try_preferred_whole(size_t size, uint32_t threshold_bp, uint64_t addr,
                           EcUpdateReservation *out) {
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding) || binding.shard_idx >= kDataShards)
      return false;
    const size_t bin = bin_from_size(size);
    if (binding.bin != bin) return false;
    auto *stripe = stripe_by_id(binding.stripe_id);
    const auto stride = ::starfish::allocator::get_bin_size(bin);
    if (!stripe || stripe->slot_size != stride) return false;
    const auto base = stripe->shard_base[binding.shard_idx];
    if (base > addr || (addr - base) % stride) return false;
    const auto index = (addr - base) / stride;
    if (index >= stripe->slots_per_shard) return false;
    const auto slot = static_cast<uint32_t>(index);
    std::unique_lock lock(stripe->mutex, std::try_to_lock);
    if (!lock || stripe->reuse_bits[0].words.empty() ||
        !stripe->reuse_bits[0].test(slot) ||
        (stripe->group_live_mask[slot] & (1u << binding.shard_idx)) ||
        !::starfish::rdma::ec_update::reclaim_dead_ratio_met(
            kDataShards - stripe->group_live_objects[slot],
            kDataShards, threshold_bp) ||
        !endpoints_distinct(*stripe) ||
        !group_endpoints_alive_for_reuse(*stripe) ||
        !stripe_eligible_for_new_group(*stripe))
      return false;
    return reserve_ec_update_slot_locked(
        stripe, slot, static_cast<uint32_t>(stride), size,
        stripe->group_behavior_group[slot], out, nullptr, binding.shard_idx);
  }

  // Select a physical slot under the lock. Prefer the logical class in
  // this stripe, then admit any compatible whole hole. Old layout, key
  // and generation remain authoritative in the reservation.
  static uint32_t select_whole_locked(Stripe &stripe, uint32_t logical,
                                      uint32_t threshold_bp) {
    const auto &words = stripe.reuse_bits[1].words;
    const auto *narrow = stripe.durable_mask(logical);
    uint32_t fallback = stripe.slots_per_shard;
    for (size_t i = 0; i < words.size(); ++i) {
      auto matches = words[i];
      if (!matches) continue;
      if (threshold_bp > 10000u / kDataShards) {
        for (uint64_t bits = matches; bits; bits &= bits - 1) {
          const auto slot = i * kBitsPerWord + std::countr_zero(bits);
          if (!::starfish::rdma::ec_update::reclaim_dead_ratio_met(
                  kDataShards - stripe.group_live_objects[slot],
                  kDataShards, threshold_bp))
            matches &= ~(bits & -bits);
        }
        if (!matches) continue;
      }
      const auto base = static_cast<uint32_t>(i * kBitsPerWord);
      const auto preferred = matches &
          (narrow ? narrow->load(std::memory_order_relaxed)
                  : stripe.wide_durable[i][logical]);
      if (preferred) return base + std::countr_zero(preferred);
      if (fallback == stripe.slots_per_shard)
        fallback = base + std::countr_zero(matches);
    }
    return fallback;
  }

  bool probe_ec_update(size_t size, uint32_t behavior, EcUpdateReservation *out,
                       uint32_t threshold_bp = 0, uint32_t members_per_shard = 0,
                       WholeProbeStats *stats = nullptr,
                       bool include_recent = false) {
    if (!index_ec_updates_ || !reuse_behavior_indexable(behavior) ||
        out == nullptr || !size || size > ::starfish::rdma::ec_update::kMaxBytes)
      return false;
    const auto bin = bin_from_size(size);
    const bool whole = members_per_shard == 1 && !include_recent;
    const auto &summary = whole ? whole_stripe_summaries_[bin]
                                : reuse_summary(static_cast<uint16_t>(bin), behavior);
    if (stats) ++stats->attempts;
    if (!summary.update_stripes.load(std::memory_order_acquire)) {
      if (stats) ++stats->empty;
      return false;
    }
    const auto stride = static_cast<uint32_t>(
        ::starfish::allocator::get_bin_size(bin));
    const auto count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    if (!count || stride < size || stride > shard_table_.shard_size())
      return false;
    auto &cursor = local_reuse_cursor_;
    if (cursor.owner != this) {
      cursor.owner = this;
      cursor.next_stripe = cursor.legacy_next_stripe = 0;
    }
    // Phased and ordinary 2PC are mutually exclusive. Use the idle phased
    // cursor and stagger its first probe across OS workers without a shared
    // increment, affinity assumption, or owner-specific TLS array.
    auto &resume = whole ? cursor.whole_resume : cursor.next_stripe;
    if (!resume) {
      const auto seed = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&cursor));
      resume = 1 + ((seed * 0x9e3779b97f4a7c15ULL) >> 32);
    }
    size_t start = (resume - 1) % count;
    size_t remaining = count;
    // On actual capacity refusal look through the raw summary once.
    // Its stride may also advertise incompatible packed fragments.
    const size_t probe_limit = include_recent ? count : 8;
    for (size_t probe = 0; probe < probe_limit && remaining; ++probe) {
      size_t index;
      if (!summary.find_set(start, &index) || index >= count) break;
      const auto distance = index >= start ? index - start : count - start + index;
      if (distance >= remaining) break;
      remaining -= distance + 1;
      start = index + 1 == count ? 0 : index + 1;
      resume = start + 1;
      if (stats) ++stats->stripes;
      auto *stripe = stripe_by_id(index);
      if (!stripe || stripe->slot_size < stride ||
          (whole && stripe->slot_size != stride)) continue;
      std::unique_lock lock(stripe->mutex, std::try_to_lock);
      if (!lock) {
        if (stats) ++stats->contended;
        continue;
      }
      if (stripe->group_state_words.empty() ||
          !endpoints_distinct(*stripe) || !group_endpoints_alive_for_reuse(*stripe) ||
          !stripe_eligible_for_new_group(*stripe)) continue;
      const auto slot = whole ? select_whole_locked(*stripe, behavior, threshold_bp)
          : indexed_update_slot_locked(*stripe, stride, behavior, threshold_bp,
                                       members_per_shard);
      if (slot >= stripe->slots_per_shard) continue;
      const auto key = whole ? stripe->group_behavior_group[slot] : behavior;
      if (!reserve_ec_update_slot_locked(stripe, slot, stride, size, key,
                                         out, nullptr)) continue;
      // Keep neighboring slots hot until empty or contended.
      if (whole && summary.test(index)) resume = index + 1;
      if (stats) ++stats->hits;
      return true;
    }
    return false;
  }

 public:
  // Neither a promise nor an ownership claim. Endpoint liveness, layout and
  // generation are checked under the stripe lock by the actual probe.
  bool has_ec_update_candidate(size_t size, uint32_t behavior_group) const {
    if (!index_ec_updates_ || !reuse_behavior_indexable(behavior_group) ||
        !size || size > ::starfish::rdma::ec_update::kMaxBytes)
      return false;
    const auto &summary = reuse_summary(
        static_cast<uint16_t>(bin_from_size(size)), behavior_group);
    return summary.update_stripes.load(std::memory_order_acquire) != 0;
  }

  // A protection decision is about the logical object. A dead EC slot
  // is physical capacity. Prefer the original class within the matching
  // stripe. Do not change any live member's profile or its layout.
  // The reservation retains the original physical key for generation and
  // ownership checks. The caller retains the logical key for retries.
  bool try_reuse_ec_capacity(size_t size, uint32_t logical,
                             uint32_t members_per_shard, uint32_t threshold_bp,
                             EcUpdateReservation *out,
                             WholeProbeStats *stats = nullptr,
                             uint64_t preferred_addr = kInvalidRemoteAddr) {
    if (!out) return false;
    if (index_ec_updates_ && reuse_behavior_indexable(logical) &&
        members_per_shard && threshold_bp <= 10000 &&
        size && size <= ::starfish::rdma::ec_update::kMaxBytes) {
      if (members_per_shard == 1) {
        if (preferred_addr < shard_table_.remote_capacity_bytes()) {
          if (stats) ++stats->hints;
          if (try_preferred_whole(size, threshold_bp, preferred_addr, out)) {
            if (stats) ++stats->hint_hits;
            return true;
          }
        }
        if (probe_ec_update(size, logical, out, threshold_bp, 1, stats))
          return true;
        *out = {};
        return false;
      }
      for (uint32_t distance = 0; distance < kReuseBehaviorGroupCount;
           ++distance) {
        const uint32_t key = (logical + distance) % kReuseBehaviorGroupCount;
        if (probe_ec_update(size, key, out, threshold_bp, members_per_shard))
          return true;
      }
    }
    *out = {};
    return false;
  }

  // A failed fresh allocation may consume even the newest whole slot
  // under any compatible physical key. Full liveness, pending state,
  // width and generation checks still run under the stripe mutex.
  bool try_whole_under_pressure(size_t size, uint32_t logical,
                                EcUpdateReservation *out) {
    if (!out || !reuse_behavior_indexable(logical)) return false;
    for (uint32_t distance = 0; distance < kReuseBehaviorGroupCount; ++distance) {
      const auto physical = (logical + distance) % kReuseBehaviorGroupCount;
      if (probe_ec_update(size, physical, out, 0, 1, nullptr, true)) return true;
    }
    *out = {};
    return false;
  }

  bool has_ec_holes(size_t size) const {
    if (!index_ec_updates_ || !size ||
        size > ::starfish::rdma::ec_update::kMaxBytes) return false;
    const auto bin = static_cast<uint16_t>(bin_from_size(size));
    for (const auto &summary : reuse_stripe_summaries_[bin])
      if (summary.update_stripes.load(std::memory_order_acquire)) return true;
    return false;
  }

  // Optional probe for a dense fresh batch. Misses and lock contention
  // leave no pending state and never run the legacy physical scan.
  bool try_begin_ec_update_reuse_indexed(size_t size, uint32_t behavior_group,
                                         EcUpdateReservation *out) {
    if (probe_ec_update(size, behavior_group, out)) return true;
    if (out) *out = {};
    return false;
  }

  // Callers observing busy require the original physical scan order, even
  // when the matching stripe has no available hole. Leave that scan intact.
  bool begin_ec_update_reuse_fast(size_t size, uint32_t behavior_group,
                                  EcUpdateReservation *reuse_out,
                                  bool *busy_out = nullptr) {
    if (!busy_out && probe_ec_update(size, behavior_group, reuse_out))
      return true;
    return begin_ec_update_reuse(size, behavior_group, reuse_out, busy_out);
  }

  // Reserve one durable hole for the 2PC updater. Unlike SlotReuse (used by
  // the read/modify/write path), this record also describes a sub-slot range
  // in a SizeClassPacked or CoarsePacked data fragment.
  bool begin_ec_update_reuse(size_t size, uint32_t behavior_group,
                             EcUpdateReservation *reuse_out,
                             bool *busy_out = nullptr) {
    if (busy_out != nullptr) *busy_out = false;
    if (reuse_out == nullptr || size == 0 ||
        size > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    *reuse_out = EcUpdateReservation{};
    const size_t request_bin = bin_from_size(size);
    const uint32_t member_stride = static_cast<uint32_t>(
        ::starfish::allocator::get_bin_size(request_bin));
    if (member_stride == 0 || size > member_stride ||
        member_stride > shard_table_.shard_size()) {
      return false;
    }

    auto &cursor = local_reuse_cursor_;
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    if (count == 0) return false;
    if (cursor.owner != this) {
      cursor.owner = this;
      cursor.next_stripe = 0;
      cursor.legacy_next_stripe = 0;
    }

    constexpr size_t kStripeScanBudget = 64;
    constexpr size_t kSlotScanBudget = 128;
    const size_t stripe_budget = std::min(count, kStripeScanBudget);
    const size_t stripe_start = cursor.legacy_next_stripe % count;
    for (size_t visited = 0; visited < stripe_budget; ++visited) {
      const size_t index = (stripe_start + visited) % count;
      cursor.legacy_next_stripe = (index + 1) % count;
      Stripe *stripe = stripe_by_id(index);
      // The slot width is immutable after stripe publication. Wider
      // fragments can only be a match through packed-member metadata.
      if (stripe == nullptr || stripe->slot_size < member_stride ||
          !stripe->reuse_candidate.load(std::memory_order_acquire) ||
          (stripe->slot_size != member_stride &&
           !stripe->has_packed_groups.load(std::memory_order_acquire))) {
        continue;
      }
      const auto *mask = stripe->durable_mask(behavior_group);
      if (mask && mask->load(std::memory_order_acquire) == 0) continue;
      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (stripe->group_state_words.empty() || !endpoints_distinct(*stripe) ||
          !group_endpoints_alive_for_reuse(*stripe) ||
          !stripe_eligible_for_new_group(*stripe)) {
        continue;
      }
      const size_t slot_count = stripe->slots_per_shard;
      if (slot_count == 0) continue;
      // A one-word stripe always fits the original budget. Reload under
      // lock, since slots could have been retired and reassigned. Rotate the
      // cursor to bit zero to maintain cyclic order even for <64 slots.
      static_assert(kSlotScanBudget >= kBitsPerWord);
      const size_t slot_start = stripe->reuse_scan_slot;
      assert(slot_start < slot_count);
      const size_t slot_budget = std::min(slot_count, kSlotScanBudget);
      uint64_t matches = mask ? std::rotr(mask->load(std::memory_order_relaxed),
                                          static_cast<int>(slot_start)) : 0;
      const bool wide = !stripe->wide_durable.empty() &&
                        behavior_group < kReuseBehaviorGroupCount;
      // Restrict each loaded word to the intersection with the cyclic
      // window. The budget is in physical slots, not matching set bits.
      size_t next = slot_start, left = slot_budget, first = 0;
      for (size_t step = 0; step < slot_budget; ++step) {
        uint32_t slot;
        if (mask) {
          if (matches == 0) break;
          slot = static_cast<uint32_t>(
              (slot_start + std::countr_zero(matches)) % kBitsPerWord);
          matches &= matches - 1;
        } else if (wide) {
          while (!matches && left) {
            const size_t offset = next % kBitsPerWord;
            const size_t width =
                std::min({left, slot_count - next, kBitsPerWord - offset});
            const uint64_t word =
                stripe->wide_durable[next / kBitsPerWord][behavior_group];
            matches = (word >> offset) & (~uint64_t{0} >> (kBitsPerWord - width));
            first = next;
            left -= width;
            next += width;
            if (next == slot_count) next = 0;
          }
          if (!matches) break;
          slot = static_cast<uint32_t>(first + std::countr_zero(matches));
          matches &= matches - 1;
        } else {
          slot = static_cast<uint32_t>((slot_start + step) % slot_count);
        }
        if (!reserve_ec_update_slot_locked(stripe, slot, member_stride, size,
                                           behavior_group, reuse_out, busy_out))
          continue;
        stripe->reuse_scan_slot = slot + 1 == slot_count ? 0 : slot + 1;
        cursor.legacy_next_stripe = (index + 1) % count;
        return true;
      }
      // A complete miss wraps to the starting slot. Only longer stripes
      // need a cursor advance after a bounded unsuccessful scan.
      if (slot_budget < slot_count)
        stripe->reuse_scan_slot =
            static_cast<uint32_t>((slot_start + slot_budget) % slot_count);
    }
    return false;
  }

  bool commit_ec_update_reuse(const EcUpdateReservation &reuse) {
    if (!reuse.group.id.valid() || reuse.generation == 0 || reuse.size == 0 ||
        reuse.data_shard >= kDataShards || reuse.write_bytes == 0 ||
        reuse.size > reuse.write_bytes) {
      return false;
    }
    if (!reuse.packed_member()) {
      if (reuse.byte_offset != 0 ||
          reuse.write_bytes != reuse.group.slot_size ||
          reuse.member_ordinal != std::numeric_limits<uint32_t>::max()) {
        return false;
      }
      SlotReuse whole{};
      whole.group = reuse.group;
      whole.generation = reuse.generation;
      whole.data_shard = reuse.data_shard;
      whole.size = reuse.size;
      whole.behavior_group = reuse.behavior_group;
      return commit_slot_reuse(whole);
    }

    const SlotGroupId &id = reuse.group.id;
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (group_state_locked(*stripe, id.slot_id) != kSlotGroupSealed ||
        id.slot_id >= stripe->group_durable.size() ||
        stripe->group_durable[id.slot_id] == 0 ||
        id.slot_id >= stripe->group_is_split.size() ||
        stripe->group_is_split[id.slot_id] != 0 ||
        id.slot_id >= stripe->group_pending_mask.size() ||
        stripe->group_pending_mask[id.slot_id] !=
            static_cast<uint8_t>(1u << reuse.data_shard) ||
        id.slot_id >= stripe->group_generation.size() ||
        stripe->group_generation[id.slot_id] != reuse.generation ||
        id.slot_id >= stripe->group_behavior_group.size() ||
        stripe->group_behavior_group[id.slot_id] != reuse.behavior_group ||
        id.slot_id >= stripe->group_live_mask.size() ||
        id.slot_id >= stripe->group_live_objects.size() ||
        id.slot_id >= stripe->group_payload_sizes.size() ||
        reuse.group.slot_size != stripe->slot_size ||
        reuse.group.bin != stripe->bin) {
      return false;
    }
    SlotGroupHandle current;
    if (!fill_group_handle(*stripe, stripe->bin, id.slot_id, &current) ||
        !same_group_handle(reuse.group, current)) {
      return false;
    }
    auto packed_it = stripe->packed_groups.find(id.slot_id);
    if (packed_it == stripe->packed_groups.end()) return false;
    auto &packed = packed_it->second;
    const uint32_t ordinal = reuse.member_ordinal;
    if (packed.behavior_group != reuse.behavior_group ||
        ordinal >= packed.member_bytes.size() ||
        ordinal >= packed.retired_member_bytes.size() ||
        packed.member_bytes[ordinal] != 0 ||
        packed.retired_member_bytes[ordinal] != reuse.old_size ||
        reuse.write_bytes != packed.member_stride ||
        reuse.size > packed.member_stride ||
        packed.members_per_shard == 0 ||
        ordinal / packed.members_per_shard != reuse.data_shard ||
        static_cast<uint64_t>(ordinal % packed.members_per_shard) *
                packed.member_stride !=
            reuse.byte_offset ||
        static_cast<uint64_t>(reuse.byte_offset) + reuse.write_bytes >
            stripe->slot_size) {
      return false;
    }

    const uint8_t bit = static_cast<uint8_t>(1u << reuse.data_shard);
    const uint8_t old_live = group_live_slots_locked(*stripe, id.slot_id);
    auto &payload =
        stripe->group_payload_sizes.packed(id.slot_id, reuse.data_shard);
    const bool shard_was_empty = packed.live_per_shard[reuse.data_shard] == 0;
    if (shard_was_empty) {
      if ((stripe->group_live_mask[id.slot_id] & bit) != 0 ||
          old_live >= kDataShards) {
        return false;
      }
      account_group_slot_reuse_commit_locked(*stripe, id.slot_id,
                                             reuse.data_shard, reuse.size);
      stripe->group_live_mask[id.slot_id] =
          static_cast<uint8_t>(stripe->group_live_mask[id.slot_id] | bit);
      stripe->group_live_objects[id.slot_id] =
          static_cast<uint8_t>(old_live + 1);
      payload = reuse.size;
      ++stripe->live_count;
    } else {
      if ((stripe->group_live_mask[id.slot_id] & bit) == 0 ||
          payload > std::numeric_limits<uint32_t>::max() - reuse.size ||
          stripe->padding_bytes < reuse.size) {
        return false;
      }
      payload += reuse.size;
      stripe->live_payload_bytes += reuse.size;
      stripe->padding_bytes -= reuse.size;
    }

    packed.member_bytes[ordinal] = reuse.size;
    packed.retired_member_bytes[ordinal] = 0;
    ++packed.live_members;
    ++packed.live_per_shard[reuse.data_shard];
    stripe->group_payload_unknown[id.slot_id] =
        static_cast<uint8_t>(stripe->group_payload_unknown[id.slot_id] & ~bit);
    stripe->group_pending_mask[id.slot_id] = 0;
    update_ec_hole_locked(*stripe, id.slot_id);
    if (packed.live_members == packed.member_bytes.size() &&
        packed.reuse_candidate_published) {
      assert(stripe->packed_reuse_group_count > 0);
      --stripe->packed_reuse_group_count;
      packed.reuse_candidate_published = false;
    }
    refresh_reuse_hint_locked(*stripe);
    return true;
  }

  bool abort_ec_update_reuse(const EcUpdateReservation &reuse) {
    if (!reuse.group.id.valid() || reuse.generation == 0 ||
        reuse.data_shard >= kDataShards) {
      return false;
    }
    if (!reuse.packed_member()) {
      if (reuse.byte_offset != 0 ||
          reuse.write_bytes != reuse.group.slot_size ||
          reuse.member_ordinal != std::numeric_limits<uint32_t>::max()) {
        return false;
      }
      SlotReuse whole{};
      whole.group = reuse.group;
      whole.generation = reuse.generation;
      whole.data_shard = reuse.data_shard;
      whole.size = reuse.size;
      whole.behavior_group = reuse.behavior_group;
      return abort_slot_reuse(whole);
    }

    const SlotGroupId &id = reuse.group.id;
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) return false;
    bool became_dead = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (group_state_locked(*stripe, id.slot_id) != kSlotGroupSealed ||
          id.slot_id >= stripe->group_pending_mask.size() ||
          stripe->group_pending_mask[id.slot_id] !=
              static_cast<uint8_t>(1u << reuse.data_shard) ||
          id.slot_id >= stripe->group_generation.size() ||
          stripe->group_generation[id.slot_id] != reuse.generation ||
          id.slot_id >= stripe->group_behavior_group.size() ||
          stripe->group_behavior_group[id.slot_id] != reuse.behavior_group ||
          reuse.group.slot_size != stripe->slot_size ||
          reuse.group.bin != stripe->bin) {
        return false;
      }
      SlotGroupHandle current;
      if (!fill_group_handle(*stripe, stripe->bin, id.slot_id, &current) ||
          !same_group_handle(reuse.group, current)) {
        return false;
      }
      auto packed_it = stripe->packed_groups.find(id.slot_id);
      if (packed_it == stripe->packed_groups.end()) return false;
      const auto &packed = packed_it->second;
      const uint32_t ordinal = reuse.member_ordinal;
      if (ordinal >= packed.member_bytes.size() ||
          ordinal >= packed.retired_member_bytes.size() ||
          packed.member_bytes[ordinal] != 0 ||
          packed.retired_member_bytes[ordinal] != reuse.old_size ||
          reuse.write_bytes != packed.member_stride ||
          ordinal / packed.members_per_shard != reuse.data_shard ||
          static_cast<uint64_t>(ordinal % packed.members_per_shard) *
                  packed.member_stride !=
              reuse.byte_offset) {
        return false;
      }
      stripe->group_pending_mask[id.slot_id] = 0;
      update_ec_hole_locked(*stripe, id.slot_id);
      if (packed.live_members == 0 &&
          stripe->group_live_mask[id.slot_id] == 0) {
        became_dead = mark_dead_group_locked(*stripe, id);
      } else {
        refresh_reuse_hint_locked(*stripe);
      }
    }
    if (became_dead) requeue_group_stripe(*stripe);
    return true;
  }

  // Commit a slot reuse after the coordinator has drained the three
  // absolute-write completions.  The generation and target bit are checked
  // under stripe.mutex so stale callbacks cannot publish an ABA-reused slot.
  bool commit_slot_reuse(const SlotReuse &reuse) {
    const SlotGroupId &id = reuse.group.id;
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || !id.valid() ||
        id.slot_id >= stripe->slots_per_shard ||
        reuse.data_shard >= kDataShards || reuse.size == 0) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (group_state_locked(*stripe, id.slot_id) != kSlotGroupSealed ||
        id.slot_id >= stripe->group_pending_mask.size() ||
        stripe->group_pending_mask[id.slot_id] !=
            static_cast<uint8_t>(1u << reuse.data_shard) ||
        id.slot_id >= stripe->group_generation.size() ||
        stripe->group_generation[id.slot_id] != reuse.generation ||
        id.slot_id >= stripe->group_behavior_group.size() ||
        stripe->group_behavior_group[id.slot_id] != reuse.behavior_group ||
        reuse.group.slot_size != stripe->slot_size ||
        reuse.group.bin != stripe->bin || reuse.size > stripe->slot_size ||
        !stripe->group_payload_sizes.fits(id.slot_id, reuse.size)) {
      return false;
    }
    SlotGroupHandle current;
    if (!fill_group_handle(*stripe, stripe->bin, id.slot_id, &current) ||
        !same_group_handle(reuse.group, current)) {
      return false;
    }
    const uint8_t bit = static_cast<uint8_t>(1u << reuse.data_shard);
    const uint8_t old_live = group_live_slots_locked(*stripe, id.slot_id);
    if ((stripe->group_live_mask[id.slot_id] & bit) != 0 ||
        old_live >= kDataShards) {
      return false;
    }
    account_group_slot_reuse_commit_locked(*stripe, id.slot_id,
                                           reuse.data_shard, reuse.size);
    stripe->group_live_mask[id.slot_id] =
        static_cast<uint8_t>(stripe->group_live_mask[id.slot_id] | bit);
    stripe->group_live_objects[id.slot_id] = static_cast<uint8_t>(old_live + 1);
    stripe->group_payload_sizes.set(id.slot_id, reuse.data_shard, reuse.size);
    stripe->group_payload_unknown[id.slot_id] =
        static_cast<uint8_t>(stripe->group_payload_unknown[id.slot_id] & ~bit);
    stripe->group_pending_mask[id.slot_id] = 0;
    update_ec_hole_locked(*stripe, id.slot_id);
    stripe->live_count++;
    if (!::starfish::ec_benchmark_phase::enabled())
      refresh_reuse_hint_locked(*stripe);
    else
      update_reuse_index_locked(*stripe, id.slot_id);
    return true;
  }

  // Commit a set of already-completed slot reuses.  Reservations are grouped
  // by metadata Stripe without allocating or holding more than one Stripe
  // lock at a time.  Each Stripe is fully preflighted before its live masks
  // or accounting are modified.
  bool commit_slot_reuse_batch(const SlotReuse *const *reuses, size_t count) {
    if (count == 0) return true;
    if (reuses == nullptr) return false;

    // The only production caller is the bounded worker batch (64
    // transactions).  Keeping the grouping marks on the stack avoids a
    // hot-path allocation and lets each metadata Stripe take one lock.
    constexpr size_t kCommitBatchCapacity = 64;
    if (count > kCommitBatchCapacity) return false;
    auto same_stripe = [](const SlotReuse &left, const SlotReuse &right) {
      return left.group.id.stripe_id == right.group.id.stripe_id;
    };

    for (size_t i = 0; i < count; ++i) {
      if (reuses[i] == nullptr || !reuses[i]->group.id.valid() ||
          reuses[i]->generation == 0 || reuses[i]->size == 0 ||
          reuses[i]->data_shard >= kDataShards) {
        return false;
      }
      // Validate uniqueness before modifying any stripe. A duplicate can
      // pass both pending checks and otherwise apply the same live bit twice.
      for (size_t j = 0; j < i; ++j) {
        if (same_stripe(*reuses[i], *reuses[j]) &&
            reuses[i]->group.id.slot_id == reuses[j]->group.id.slot_id)
          return false;
      }
      if (::starfish::ec_benchmark_phase::enabled() &&
          !reuse_behavior_indexable(reuses[i]->behavior_group)) {
        return false;
      }
    }

    auto validate_locked = [&](Stripe &stripe, const SlotReuse &reuse) -> bool {
      const SlotGroupId &id = reuse.group.id;
      if (id.stripe_id != stripe.stripe_id ||
          id.slot_id >= stripe.slots_per_shard ||
          reuse.data_shard >= kDataShards || reuse.size == 0 ||
          reuse.group.slot_size != stripe.slot_size ||
          reuse.group.bin != stripe.bin || reuse.size > stripe.slot_size ||
          group_state_locked(stripe, id.slot_id) != kSlotGroupSealed ||
          id.slot_id >= stripe.group_durable.size() ||
          stripe.group_durable[id.slot_id] == 0 ||
          id.slot_id >= stripe.group_is_split.size() ||
          stripe.group_is_split[id.slot_id] != 0 ||
          id.slot_id >= stripe.group_live_mask.size() ||
          id.slot_id >= stripe.group_live_objects.size() ||
          id.slot_id >= stripe.group_pending_mask.size() ||
          id.slot_id >= stripe.group_generation.size() ||
          id.slot_id >= stripe.group_behavior_group.size() ||
          id.slot_id >= stripe.group_payload_sizes.size() ||
          id.slot_id >= stripe.group_payload_unknown.size() ||
          !stripe.group_payload_sizes.fits(id.slot_id, reuse.size) ||
          stripe.group_pending_mask[id.slot_id] !=
              static_cast<uint8_t>(1u << reuse.data_shard) ||
          stripe.group_generation[id.slot_id] != reuse.generation ||
          stripe.group_behavior_group[id.slot_id] != reuse.behavior_group) {
        return false;
      }
      SlotGroupHandle current;
      if (!fill_group_handle(stripe, stripe.bin, id.slot_id, &current) ||
          !same_group_handle(reuse.group, current)) {
        return false;
      }
      const uint8_t bit = static_cast<uint8_t>(1u << reuse.data_shard);
      const uint8_t old_live = group_live_slots_locked(stripe, id.slot_id);
      return (stripe.group_live_mask[id.slot_id] & bit) == 0 &&
             old_live < kDataShards;
    };

    // Validate and apply each distinct Stripe under one short lock.  A
    // pending bit prevents another allocator path from changing these
    // reservations while this lock is held.
    std::array<bool, kCommitBatchCapacity> visited{};
    for (size_t i = 0; i < count; ++i) {
      if (visited[i]) continue;
      Stripe *stripe = stripe_by_id(reuses[i]->group.id.stripe_id);
      if (stripe == nullptr) return false;
      for (size_t j = i; j < count; ++j) {
        if (!visited[j] && same_stripe(*reuses[i], *reuses[j]))
          visited[j] = true;
      }
      std::lock_guard<std::mutex> lock(stripe->mutex);
      for (size_t j = i; j < count; ++j) {
        if (same_stripe(*reuses[i], *reuses[j]) &&
            !validate_locked(*stripe, *reuses[j])) {
          return false;
        }
      }
      std::array<bool, kReuseBehaviorGroupCount> touched{};
      const bool index_eligible = endpoints_distinct(*stripe) &&
                                  group_endpoints_alive_for_reuse(*stripe) &&
                                  stripe_eligible_for_new_group(*stripe);
      for (size_t j = i; j < count; ++j) {
        if (!same_stripe(*reuses[i], *reuses[j])) continue;
        const SlotReuse &reuse = *reuses[j];
        const uint32_t slot = reuse.group.id.slot_id;
        const uint8_t bit = static_cast<uint8_t>(1u << reuse.data_shard);
        const uint8_t old_live = group_live_slots_locked(*stripe, slot);
        account_group_slot_reuse_commit_locked(*stripe, slot, reuse.data_shard,
                                               reuse.size);
        stripe->group_live_mask[slot] =
            static_cast<uint8_t>(stripe->group_live_mask[slot] | bit);
        stripe->group_live_objects[slot] = static_cast<uint8_t>(old_live + 1);
        stripe->group_payload_sizes.set(slot, reuse.data_shard, reuse.size);
        stripe->group_payload_unknown[slot] =
            static_cast<uint8_t>(stripe->group_payload_unknown[slot] & ~bit);
        stripe->group_pending_mask[slot] = 0;
        update_ec_hole_locked(*stripe, slot);
        stripe->live_count++;
        if (!::starfish::ec_benchmark_phase::enabled()) {
          if (stripe->group_live_mask[slot] != ::starfish::ec_geometry::kDataMask) {
            stripe->reuse_candidate.store(true, std::memory_order_release);
          }
        } else {
          touched[reuse.behavior_group] = true;
          auto &candidates = stripe->reuse_bits[reuse.behavior_group];
          if (index_eligible && stripe->group_live_mask[slot] != ::starfish::ec_geometry::kDataMask) {
            candidates.set(slot);
          } else {
            candidates.reset(slot);
          }
        }
      }
      if (::starfish::ec_benchmark_phase::enabled()) {
        if (!index_eligible) {
          // Recovery/endpoint invalidation is exceptional: clear
          // every key so no stale candidate survives the failure.
          clear_all_reuse_index_locked(*stripe);
        } else {
          for (uint32_t behavior = 0; behavior < kReuseBehaviorGroupCount;
               ++behavior) {
            if (!touched[behavior]) continue;
            // Reservation may have removed the last candidate
            // and cleared this summary bit. A committed group
            // with another hole must become discoverable again.
            auto &summary = reuse_summary(stripe->bin, behavior);
            if (stripe->reuse_bits[behavior].any_set()) {
              summary.set(static_cast<size_t>(stripe->stripe_id));
            } else {
              summary.reset(static_cast<size_t>(stripe->stripe_id));
            }
          }
        }
        refresh_reuse_hint_locked(*stripe);
      }
    }
    return true;
  }

  // Abort a pending reuse.  If the old group lost its final live object
  // while the transaction was in flight, retire the now-empty group only
  // after clearing the pending bit and revalidate the same generation.
  bool abort_slot_reuse(const SlotReuse &reuse) {
    const SlotGroupId &id = reuse.group.id;
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || !id.valid() ||
        id.slot_id >= stripe->slots_per_shard ||
        reuse.data_shard >= kDataShards) {
      return false;
    }
    bool became_dead = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      if (group_state_locked(*stripe, id.slot_id) != kSlotGroupSealed ||
          id.slot_id >= stripe->group_pending_mask.size() ||
          stripe->group_pending_mask[id.slot_id] !=
              static_cast<uint8_t>(1u << reuse.data_shard) ||
          id.slot_id >= stripe->group_generation.size() ||
          stripe->group_generation[id.slot_id] != reuse.generation ||
          id.slot_id >= stripe->group_behavior_group.size() ||
          stripe->group_behavior_group[id.slot_id] != reuse.behavior_group) {
        return false;
      }
      SlotGroupHandle current;
      if (!fill_group_handle(*stripe, stripe->bin, id.slot_id, &current) ||
          !same_group_handle(reuse.group, current)) {
        return false;
      }
      stripe->group_pending_mask[id.slot_id] = 0;
      update_ec_hole_locked(*stripe, id.slot_id);
      if (stripe->group_live_mask[id.slot_id] == 0) {
        const bool retain_empty = ::starfish::ec_benchmark_phase::enabled() &&
                                  id.slot_id < stripe->group_is_split.size() &&
                                  stripe->group_is_split[id.slot_id] == 0;
        if (retain_empty) {
          update_reuse_index_locked(*stripe, id.slot_id);
        } else {
          became_dead = mark_dead_group_locked(*stripe, id);
        }
      } else {
        if (!::starfish::ec_benchmark_phase::enabled() &&
            stripe->group_live_mask[id.slot_id] != ::starfish::ec_geometry::kDataMask) {
          stripe->reuse_candidate.store(true, std::memory_order_release);
        } else {
          update_reuse_index_locked(*stripe, id.slot_id);
        }
      }
    }
    if (became_dead) requeue_group_stripe(*stripe);
    return true;
  }

  bool slot_group_update_pending(const SlotGroupId &id) const {
    const Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    return group_update_pending_locked(*stripe, id.slot_id);
  }

  // Return one atomic read snapshot for a sealed, durable codeword. The
  // generation advances when reuse is reserved; the pending bit covers the
  // interval through COMMIT/ABORT. Readers compare snapshots around survivor
  // I/O so a complete 2PC round cannot be mistaken for one stable version.
  std::optional<uint64_t> stable_slot_group_generation(
      const SlotGroupId &id) const {
    const Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard)
      return std::nullopt;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const uint32_t slot = id.slot_id;
    if (group_state_locked(*stripe, slot) != kSlotGroupSealed ||
        slot >= stripe->group_durable.size() ||
        stripe->group_durable[slot] == 0 ||
        slot >= stripe->group_pending_mask.size() ||
        group_update_pending_locked(*stripe, slot) ||
        slot >= stripe->group_generation.size() ||
        stripe->group_generation[slot] == 0 ||
        slot >= stripe->group_live_mask.size() ||
        (stripe->group_live_mask[slot] & ::starfish::ec_geometry::kDataMask) == 0)
      return std::nullopt;
    return stripe->group_generation[slot];
  }

  // Mark initial group publication durable after all shard write outcomes
  // are observed.  Slot reuse is intentionally restricted to this
  // state so its PREPARE reads never race an initial write round.
  void mark_slot_group_durable(const SlotGroupId &id) {
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) return;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (group_state_locked(*stripe, id.slot_id) == kSlotGroupSealed &&
        !group_update_pending_locked(*stripe, id.slot_id) &&
        id.slot_id < stripe->group_durable.size()) {
      stripe->set_durable_locked(id.slot_id, true);
      update_ec_hole_locked(*stripe, id.slot_id);
      auto packed_it = stripe->packed_groups.find(id.slot_id);
      if (packed_it != stripe->packed_groups.end()) {
        auto &packed = packed_it->second;
        if (packed.live_members < packed.member_bytes.size() &&
            !packed.reuse_candidate_published) {
          packed.reuse_candidate_published = true;
          ++stripe->packed_reuse_group_count;
        }
        refresh_reuse_hint_locked(*stripe);
        return;
      }
      if (!::starfish::ec_benchmark_phase::enabled() &&
          id.slot_id < stripe->group_live_mask.size() &&
          (stripe->group_live_mask[id.slot_id] & ::starfish::ec_geometry::kDataMask) != ::starfish::ec_geometry::kDataMask &&
          id.slot_id < stripe->group_is_split.size() &&
          stripe->group_is_split[id.slot_id] == 0) {
        stripe->reuse_candidate.store(true, std::memory_order_release);
      } else {
        update_reuse_index_locked(*stripe, id.slot_id);
      }
    }
  }

  bool addr_update_pending(uint64_t addr) const {
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding) || binding.shard_idx >= kDataShards) {
      return false;
    }
    const Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr ||
        !stripe->has_groups.load(std::memory_order_acquire)) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const uint64_t base = stripe->shard_base[binding.shard_idx];
    if (base == kInvalidRemoteAddr || addr < base || stripe->slot_size == 0) {
      return false;
    }
    const uint64_t offset = addr - base;
    const uint64_t slot64 = offset / stripe->slot_size;
    if (slot64 >= stripe->slots_per_shard) return false;
    const uint32_t slot = static_cast<uint32_t>(slot64);
    if ((offset % stripe->slot_size) != 0 &&
        !stripe->packed_groups.contains(slot)) {
      return false;
    }
    const uint8_t pending = group_pending_mask_locked(*stripe, slot);
    return (pending & static_cast<uint8_t>(1u << binding.shard_idx)) != 0;
  }

  // free -> in_progress -> sealed. live_mask has one bit per data shard. Slots
  // that are not live hold no object and their shard content is defined to be
  // zero (the writer guarantees it). The group keeps owning every data slot,
  // live or not, so they are never handed out singly.
  bool seal_slot_group(const SlotGroupId &id, uint8_t live_mask,
                       const uint32_t *sizes = nullptr,
                       uint32_t behavior_group = 0) {
    if ((live_mask & static_cast<uint8_t>(
                         ~::starfish::ec_geometry::kDataMask)) != 0) {
      return false;
    }
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (stripe->packed_groups.contains(id.slot_id)) return false;
    return seal_slot_group_locked(stripe, id, live_mask, sizes, behavior_group);
  }

 private:
  bool seal_slot_group_locked(Stripe *stripe, const SlotGroupId &id,
                              uint8_t live_mask, const uint32_t *sizes,
                              uint32_t behavior_group) {
    if (group_state_locked(*stripe, id.slot_id) != kSlotGroupInProgress) {
      return false;
    }
    // Validate before touching either state or accounting.  A supplied
    // size is an exact payload length, not a slot capacity; holes must be
    // represented by zero and live objects must be non-zero and fit.
    if (sizes != nullptr) {
      for (uint8_t i = 0; i < kDataShards; i++) {
        const bool live = (live_mask & static_cast<uint8_t>(1u << i)) != 0;
        const uint32_t payload = sizes[i];
        if ((live && (payload == 0 || payload > stripe->slot_size)) ||
            (!live && payload != 0)) {
          return false;
        }
      }
    }
    const bool packed = stripe->packed_groups.contains(id.slot_id);
    std::array<uint32_t, kDataShards> row{};
    for (uint8_t i = 0; i < kDataShards; ++i) {
      if (live_mask & (1u << i)) row[i] = sizes ? sizes[i] : stripe->slot_size;
    }
    if (!stripe->group_payload_sizes.seal(id.slot_id, row, packed)) return false;
    uint32_t live = static_cast<uint32_t>(
        __builtin_popcount(static_cast<unsigned>(live_mask)));
    assert(stripe->live_count >= kDataShards - live);
    stripe->live_count -= (kDataShards - live);
    stripe->group_live_mask[id.slot_id] = live_mask;
    stripe->group_pending_mask[id.slot_id] = 0;
    stripe->group_durable[id.slot_id] = 0;
    stripe->group_behavior_group[id.slot_id] = behavior_group;
    stripe->group_live_objects[id.slot_id] = static_cast<uint8_t>(live);
    stripe->group_payload_unknown[id.slot_id] = sizes ? 0 : live_mask;
    set_group_state_locked(*stripe, id.slot_id, kSlotGroupSealed);
    account_group_seal_locked(*stripe, id.slot_id, false);
    if (!packed) update_reuse_index_locked(*stripe, id.slot_id);
    return true;
  }

 public:
  // Seal one large-object split group. All data fragments are valid internal
  // shards, while data[0] remains the sole public owner.
  bool seal_split_slot_group(const SlotGroupId &id, uint32_t payload_size = 0) {
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (group_state_locked(*stripe, id.slot_id) != kSlotGroupInProgress ||
        id.slot_id >= stripe->group_is_split.size() ||
        stripe->packed_groups.contains(id.slot_id)) {
      return false;
    }
    const uint64_t max_payload =
        static_cast<uint64_t>(kDataShards) * stripe->slot_size;
    if (payload_size != 0 && payload_size > max_payload) return false;
    // A split object has one public length, even if it exceeds slot_size.
    std::array<uint32_t, kDataShards> row{};
    row[0] = payload_size ? payload_size : static_cast<uint32_t>(max_payload);
    if (!stripe->group_payload_sizes.seal(id.slot_id, row)) return false;
    stripe->group_live_mask[id.slot_id] = ::starfish::ec_geometry::kDataMask;
    stripe->group_pending_mask[id.slot_id] = 0;
    stripe->group_durable[id.slot_id] = 0;
    stripe->group_behavior_group[id.slot_id] = 0;
    stripe->group_live_objects[id.slot_id] = kDataShards;
    stripe->group_is_split[id.slot_id] = 1;
    stripe->group_payload_unknown[id.slot_id] =
        payload_size == 0 ? static_cast<uint8_t>(1u) : 0;
    set_group_state_locked(*stripe, id.slot_id, kSlotGroupSealed);
    account_group_seal_locked(*stripe, id.slot_id, true);
    update_reuse_index_locked(*stripe, id.slot_id);
    return true;
  }

  // Whole-group release: in_progress/sealed -> dead. The data slots
  // stay reserved inside the group, so they can only come back as one new
  // group (dead -> in_progress); the single-object path never sees them.
  bool mark_dead_group(const SlotGroupId &id) {
    Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    bool released = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      released = mark_dead_group_locked(*stripe, id);
    }
    if (released) requeue_group_stripe(*stripe);
    return released;
  }

  // State-machine core of a group release: in_progress/sealed -> dead, with
  // the group's remaining live objects taken out of the stripe's live count
  // (an in_progress group owns the slots it never published). dead is
  // the only legal terminal state a group can be reused from
  // (dead -> in_progress).  The caller holds stripe.mutex; an already
  // dead/free group is refused and left untouched.
  bool mark_dead_group_locked(Stripe &stripe, const SlotGroupId &id) {
    const uint8_t state = group_state_locked(stripe, id.slot_id);
    if (state != kSlotGroupInProgress && state != kSlotGroupSealed) {
      return false;
    }
    // A sealed group with an outstanding slot-reuse transaction still
    // owns the old codeword.  Do not retire it underneath the coordinator;
    // abort_slot_reuse() will clear the reservation and retry this
    // transition once the three-part update has settled.
    if (group_update_pending_locked(stripe, id.slot_id)) return false;
    // Retained empty groups carry an indexed RMW candidate. Remove that
    // publication before changing state to dead (shutdown path and the
    // legacy non-phased last-release path both use this helper).
    update_ec_hole_locked(stripe, id.slot_id, true);
    clear_reuse_index_locked(stripe, id.slot_id);
    uint32_t live = kDataShards;
    if (state == kSlotGroupSealed) {
      live = static_cast<uint32_t>(__builtin_popcount(
          static_cast<unsigned>(stripe.group_live_mask[id.slot_id])));
    }
    assert(stripe.live_count >= live);
    const bool split = id.slot_id < stripe.group_is_split.size() &&
                       stripe.group_is_split[id.slot_id] != 0;
    account_group_dead_locked(stripe, id.slot_id, split);
    auto packed_it = stripe.packed_groups.find(id.slot_id);
    if (packed_it != stripe.packed_groups.end() &&
        packed_it->second.reuse_candidate_published) {
      assert(stripe.packed_reuse_group_count > 0);
      --stripe.packed_reuse_group_count;
      packed_it->second.reuse_candidate_published = false;
    }
    stripe.packed_groups.erase(id.slot_id);
    refresh_reuse_hint_locked(stripe);
    stripe.live_count -= live;
    stripe.group_live_mask[id.slot_id] = 0;
    stripe.group_pending_mask[id.slot_id] = 0;
    stripe.set_durable_locked(id.slot_id, false);
    stripe.group_behavior_group[id.slot_id] = 0;
    stripe.group_live_objects[id.slot_id] = 0;
    stripe.group_payload_sizes.clear(id.slot_id);
    stripe.group_payload_unknown[id.slot_id] = 0;
    if (id.slot_id < stripe.group_is_split.size()) {
      stripe.group_is_split[id.slot_id] = 0;
    }
    set_group_state_locked(stripe, id.slot_id, kSlotGroupDead);
    stripe.group_dead_count++;
    return true;
  }

  // A stripe that owns a reusable (dead) group slot can serve a group again:
  // re-queue it exactly like allocate_slot_group() does after an allocation.
  // Takes the stripe mutex, so the caller must not hold it.
  void requeue_group_stripe(Stripe &stripe) {
    bool should_enqueue = false;
    {
      std::lock_guard<std::mutex> lock(stripe.mutex);
      should_enqueue = mark_group_queued_if_has_space_locked(stripe);
    }
    if (should_enqueue) {
      push_group_candidate(stripe.bin, stripe.stripe_id);
    }
  }

  // Cold shutdown hook for phased mode. Producers must be quiesced before
  // calling: convert retained sealed-empty groups to ordinary dead groups
  // under their existing stripe mutex, without requeueing or recursively
  // retaining them. This restores normal group accounting before allocator
  // teardown releases backing regions.
  void release_retained_empty_groups_for_shutdown() {
    if (!::starfish::ec_benchmark_phase::enabled()) return;
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    for (size_t i = 0; i < count && i < stripe_capacity_; i++) {
      Stripe *stripe = stripe_by_id(i);
      if (stripe == nullptr || stripe->group_state_words.empty()) {
        continue;
      }
      std::lock_guard<std::mutex> lock(stripe->mutex);
      for (uint32_t slot = 0; slot < stripe->slots_per_shard; slot++) {
        if (group_state_locked(*stripe, slot) != kSlotGroupSealed ||
            slot >= stripe->group_live_mask.size() ||
            stripe->group_live_mask[slot] != 0 ||
            slot >= stripe->group_is_split.size() ||
            stripe->group_is_split[slot] != 0 ||
            group_update_pending_locked(*stripe, slot)) {
          continue;
        }
        SlotGroupId id;
        id.stripe_id = stripe->stripe_id;
        id.slot_id = slot;
        (void)mark_dead_group_locked(*stripe, id);
      }
    }
  }

  // ------------------------------------------------- per-object release --
  // Result of an address-based per-object release.
  enum GroupReleaseResult : uint8_t {
    // The address is not owned by a slot group: the caller must fall back
    // to mark_dead(), i.e. exactly the pre-group behaviour.
    kGroupReleaseNotGrouped = 0,
    // The address named a live object of a sealed group that still holds
    // other objects.  Only that one data segment was released; the group
    // keeps owning all of its data slots, so none becomes singly
    // allocatable.
    kGroupReleaseObjectReleased = 1,
    // The address named the group's last live object: the whole group is
    // dead now and can be reused as a group.
    kGroupReleaseGroupReleased = 2,
    // The address lies inside a slot group but does not name a live object
    // of it (double release, a zero-filled hole, a not yet sealed group, an
    // already dead group).  Nothing was modified.
    kGroupReleaseRejected = 3,
  };

  // Group-aware counterpart of mark_dead(): releases one object addressed by
  // the data-segment address it lives at.  The remote allocator dispatches on
  // this first and only falls back to mark_dead() for
  // kGroupReleaseNotGrouped.
  //
  // Invariants: the group's data slots stay reserved (dead_bits /
  // free_bits are never touched here, so the single-object path cannot see
  // them), a sealed group is only released as a whole, and a group only
  // becomes reusable through the group allocator.  `remaining_out`, when
  // given, receives the group's live object count after the release.
  GroupReleaseResult release_group_object(uint64_t addr,
                                          uint32_t *remaining_out = nullptr,
                                          bool hinted = false) {
    if (remaining_out != nullptr) *remaining_out = 0;
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding)) {
      return kGroupReleaseNotGrouped;
    }
    Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr || binding.shard_idx >= kDataShards) {
      return kGroupReleaseNotGrouped;
    }
    // A stripe that never served a group has no group state at all, so the
    // address is a plain single-object slot.  has_groups is published
    // before the first group slot address can exist, so this cannot turn a
    // group address into a single-object one.
    if (!stripe->has_groups.load(std::memory_order_acquire)) {
      return kGroupReleaseNotGrouped;
    }

    SlotGroupId id;
    id.stripe_id = binding.stripe_id;
    bool group_released = false;
    {
      std::lock_guard<std::mutex> lock(stripe->mutex);
      uint64_t base = stripe->shard_base[binding.shard_idx];
      if (base == kInvalidRemoteAddr || addr < base) {
        return kGroupReleaseNotGrouped;
      }
      uint64_t offset = addr - base;
      if (stripe->slot_size == 0) return kGroupReleaseNotGrouped;
      uint64_t slot64 = offset / stripe->slot_size;
      if (slot64 >= stripe->slots_per_shard) {
        return kGroupReleaseNotGrouped;
      }
      const uint32_t slot = static_cast<uint32_t>(slot64);
      id.slot_id = slot;
      const uint8_t state = group_state_locked(*stripe, slot);
      const auto packed = stripe->packed_groups.find(slot);
      if (packed != stripe->packed_groups.end()) {
        if (state != kSlotGroupSealed) return kGroupReleaseRejected;
        const auto result = release_packed_member_locked(
            *stripe, id, binding.shard_idx, offset % stripe->slot_size,
            packed->second, remaining_out);
        if (result != kGroupReleaseGroupReleased) return result;
        group_released = true;
      } else if (state == kSlotGroupDead) {
        return kGroupReleaseRejected;
      } else if (offset % stripe->slot_size != 0) {
        return kGroupReleaseNotGrouped;
      } else if (state == kSlotGroupFree) {
        // No group ever owned this offset: a plain single-object slot.
        return kGroupReleaseNotGrouped;
      } else if (state == kSlotGroupInProgress) {
        // An in-progress group has not published a sealed live-mask;
        // releasing one of its addresses must not silently turn it
        // into a reusable/dead group.  The write/refcount owner must
        // settle the group through the normal sealed path first.
        return kGroupReleaseRejected;
      } else if (state != kSlotGroupSealed) {
        // Already dead: the object was released before (double
        // release) or the whole group was.
        return kGroupReleaseRejected;
      } else {
        // A split group has one public owner at data shard 0. Never
        // release an internal fragment as an independent object.
        if (slot < stripe->group_is_split.size() &&
            stripe->group_is_split[slot] != 0) {
          const uint64_t anchor =
              stripe->shard_base[0] +
              static_cast<uint64_t>(slot) * stripe->slot_size;
          if (binding.shard_idx != 0 || addr != anchor) {
            return kGroupReleaseRejected;
          }
          if (!mark_dead_group_locked(*stripe, id)) {
            return kGroupReleaseRejected;
          }
          group_released = true;
        } else {
          const uint8_t bit = static_cast<uint8_t>(1u << binding.shard_idx);
          if ((stripe->group_live_mask[slot] & bit) == 0) {
            // Zero-filled hole or a second release of the same object.
            return kGroupReleaseRejected;
          }
          assert(slot < stripe->group_live_objects.size());
          assert(stripe->group_live_objects[slot] > 0);
          const uint8_t prior_live = stripe->group_live_objects[slot];
          const uint32_t remaining = static_cast<uint32_t>(prior_live - 1);
          const bool update_pending =
              group_update_pending_locked(*stripe, slot);
          if (remaining == 0) {
            if (update_pending) {
              // Keep the sealed reservation alive while the pending
              // target is being prepared.  abort_slot_reuse() or
              // commit_slot_reuse() will settle the empty-old-live
              // case after this release has removed its metadata.
              account_group_object_release_locked(*stripe, slot,
                                                  binding.shard_idx);
              stripe->group_live_mask[slot] =
                  static_cast<uint8_t>(stripe->group_live_mask[slot] & ~bit);
              stripe->group_live_objects[slot] = 0;
              assert(stripe->live_count > 0);
              stripe->live_count--;
              assert(stripe->group_counts_by_live[prior_live] > 0);
              stripe->group_counts_by_live[prior_live]--;
              stripe->group_counts_by_live[0]++;
              if (!::starfish::ec_benchmark_phase::enabled()) {
                stripe->reuse_candidate.store(true, std::memory_order_release);
              } else {
                update_reuse_index_locked(*stripe, slot);
              }
              if (remaining_out != nullptr) *remaining_out = 0;
              return kGroupReleaseObjectReleased;
            }
            // In phased benchmark mode, preserve an empty sealed
            // non-split group as an RMW target.  Its sealed/parity
            // accounting, group_counts_by_live[0], holes and live
            // count remain coherent; only object payload ownership is
            // removed.  Legacy modes still retire the group below.
            const bool retain_empty =
                ::starfish::ec_benchmark_phase::enabled() &&
                slot < stripe->group_is_split.size() &&
                stripe->group_is_split[slot] == 0;
            if (retain_empty) {
              account_group_object_release_locked(*stripe, slot,
                                                  binding.shard_idx);
              stripe->group_live_mask[slot] =
                  static_cast<uint8_t>(stripe->group_live_mask[slot] & ~bit);
              stripe->group_live_objects[slot] = 0;
              assert(stripe->live_count > 0);
              stripe->live_count--;
              assert(stripe->group_counts_by_live[prior_live] > 0);
              stripe->group_counts_by_live[prior_live]--;
              stripe->group_counts_by_live[0]++;
              update_reuse_index_locked(*stripe, slot);
              if (remaining_out != nullptr) *remaining_out = 0;
              return kGroupReleaseObjectReleased;
            }
            // Retire the sealed group while its mask/payload metadata
            // still describe the final live object.  This keeps the
            // structural and payload counters balanced in one lock.
            if (!mark_dead_group_locked(*stripe, id)) {
              return kGroupReleaseRejected;
            }
            group_released = true;
          }
          if (!group_released) {
            account_group_object_release_locked(*stripe, slot,
                                                binding.shard_idx);
            stripe->group_live_mask[slot] =
                static_cast<uint8_t>(stripe->group_live_mask[slot] & ~bit);
            stripe->group_live_objects[slot] = static_cast<uint8_t>(remaining);
            assert(remaining ==
                   static_cast<uint32_t>(__builtin_popcount(
                       static_cast<unsigned>(stripe->group_live_mask[slot]))));
            assert(stripe->live_count > 0);
            stripe->live_count--;
            assert(stripe->group_counts_by_live[prior_live] > 0);
            stripe->group_counts_by_live[prior_live]--;
            stripe->group_counts_by_live[remaining]++;
            update_ec_hole_locked(*stripe, slot, /*retiring=*/false, hinted);
            if (!::starfish::ec_benchmark_phase::enabled()) {
              stripe->reuse_candidate.store(true, std::memory_order_release);
            } else {
              update_reuse_index_locked(*stripe, slot);
            }
            if (remaining_out != nullptr) *remaining_out = remaining;
            return kGroupReleaseObjectReleased;
          }
        }
      }
    }

    const bool group_dead = group_released || mark_dead_group(id);
    // False only if the same group was already released as a whole by a
    // concurrent path; the re-queue below is harmless then.
    if (!group_dead) return kGroupReleaseRejected;
    // A dead group means the stripe can serve a group again, so re-queue it
    // exactly like allocate_slot_group() does after an allocation: without
    // this the released slots would be unreachable and the group pool would
    // keep creating fresh stripes.
    requeue_group_stripe(*stripe);
    return kGroupReleaseGroupReleased;
  }

 private:
  GroupReleaseResult release_packed_member_locked(
      Stripe &stripe, const SlotGroupId &id, uint8_t shard, size_t offset,
      PackedGroup &packed, uint32_t *remaining_out) {
    const size_t index = packed.member_index(shard, offset);
    if (index >= packed.member_bytes.size() || packed.member_bytes[index] == 0)
      return kGroupReleaseRejected;

    if (packed.live_members == 1 &&
        !group_update_pending_locked(stripe, id.slot_id)) {
      return mark_dead_group_locked(stripe, id) ? kGroupReleaseGroupReleased
                                               : kGroupReleaseRejected;
    }

    const uint32_t payload = packed.member_bytes[index];
    packed.member_bytes[index] = 0;
    packed.retired_member_bytes[index] = payload;
    --packed.live_members;
    const uint32_t slot = id.slot_id;
    if (--packed.live_per_shard[shard] == 0) {
      // Last member in this data fragment. Keep the bytes in the codeword,
      // but retire the entire fragment from the live-shard accounting.
      account_group_object_release_locked(stripe, slot, shard);
      const auto bit = static_cast<uint8_t>(1u << shard);
      stripe.group_live_mask[slot] &= static_cast<uint8_t>(~bit);
      const uint8_t previous = stripe.group_live_objects[slot]--;
      --stripe.live_count;
      --stripe.group_counts_by_live[previous];
      ++stripe.group_counts_by_live[previous - 1];
    } else {
      stripe.group_payload_sizes.packed(slot, shard) -= payload;
      stripe.live_payload_bytes -= payload;
      stripe.padding_bytes += payload;
    }
    if (slot < stripe.group_durable.size() &&
        stripe.group_durable[slot] != 0 &&
        !packed.reuse_candidate_published) {
      packed.reuse_candidate_published = true;
      ++stripe.packed_reuse_group_count;
    }
    update_ec_hole_locked(stripe, slot);
    refresh_reuse_hint_locked(stripe);
    if (remaining_out != nullptr) *remaining_out = packed.live_members;
    return kGroupReleaseObjectReleased;
  }

 public:
  // Settled-address query used by the remote allocator's per-object release:
  // true when the slot group this address belongs to holds no object any
  // more - it reached the terminal state dead, or (safety net) it is a
  // sealed group whose last live object is already back.  A
  // kGroupReleaseRejected answer for such an address means "the group is
  // already settled, this release has nothing to do" and not "invalid
  // input"; an in_progress group is never settled, because the group
  // allocator is still filling it.
  bool slot_group_addr_is_settled(uint64_t addr) const {
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding)) return false;
    const Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr || binding.shard_idx >= kDataShards) return false;
    if (!stripe->has_groups.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const uint64_t base = stripe->shard_base[binding.shard_idx];
    if (base == kInvalidRemoteAddr || addr < base) return false;
    const uint64_t offset = addr - base;
    if (stripe->slot_size == 0) return false;
    const uint64_t slot64 = offset / stripe->slot_size;
    if (slot64 >= stripe->slots_per_shard) return false;
    const uint32_t slot = static_cast<uint32_t>(slot64);
    const uint8_t state = group_state_locked(*stripe, slot);
    const bool at_fragment_base = offset % stripe->slot_size == 0;
    if (state == kSlotGroupDead) {
      return at_fragment_base ||
             stripe->has_packed_groups.load(std::memory_order_relaxed);
    }
    if (state == kSlotGroupSealed) {
      if (!at_fragment_base || stripe->packed_groups.contains(slot)) return false;
      if (group_update_pending_locked(*stripe, slot)) return false;
      return stripe->group_live_objects[slot] == 0;
    }
    return false;
  }

  // Group-level layout accessor: all data and parity segments as
  // (endpoint_idx, offset, slot_size) plus their absolute addresses in one
  // call.  Valid for any non-free state; a dead group keeps its addresses
  // until the offset is reused by a new group.
  bool get_slot_group_layout(const SlotGroupId &id,
                             SlotGroupHandle *group_out) const {
    if (group_out == nullptr) return false;
    const Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (group_state_locked(*stripe, id.slot_id) == kSlotGroupFree) {
      return false;
    }
    return fill_group_handle(*stripe, stripe->bin, id.slot_id, group_out);
  }

  // Current group state plus (for sealed groups) the data-shard live mask.
  bool get_slot_group_state(const SlotGroupId &id, SlotGroupState *state_out,
                            uint8_t *live_mask_out = nullptr) const {
    const Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    uint8_t state = group_state_locked(*stripe, id.slot_id);
    if (state_out != nullptr) {
      *state_out = static_cast<SlotGroupState>(state);
    }
    if (live_mask_out != nullptr) {
      *live_mask_out = (state == kSlotGroupSealed &&
                        id.slot_id < stripe->group_live_mask.size())
                           ? stripe->group_live_mask[id.slot_id]
                           : 0;
    }
    return true;
  }
  // True only for a live/in-progress split group at a data-segment address.
  bool slot_group_is_split(uint64_t addr) const {
    DecodedBinding binding;
    if (!binding_for_addr(addr, &binding) || binding.shard_idx >= kDataShards) {
      return false;
    }
    const Stripe *stripe = stripe_by_id(binding.stripe_id);
    if (stripe == nullptr ||
        !stripe->has_groups.load(std::memory_order_acquire)) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    const uint64_t base = stripe->shard_base[binding.shard_idx];
    if (base == kInvalidRemoteAddr || addr < base || stripe->slot_size == 0) {
      return false;
    }
    const uint64_t offset = addr - base;
    if ((offset % stripe->slot_size) != 0) return false;
    const uint64_t slot64 = offset / stripe->slot_size;
    if (slot64 >= stripe->slots_per_shard ||
        slot64 >= stripe->group_is_split.size()) {
      return false;
    }
    return group_state_locked(*stripe, static_cast<uint32_t>(slot64)) !=
               kSlotGroupFree &&
           stripe->group_is_split[static_cast<size_t>(slot64)] != 0;
  }

  // Live internal-segment counter of one group. For a split object it is
  // kData fragments for one public owner.
  bool get_slot_group_object_count(const SlotGroupId &id,
                                   uint32_t *count_out) const {
    const Stripe *stripe = stripe_by_id(id.stripe_id);
    if (stripe == nullptr || id.slot_id >= stripe->slots_per_shard) {
      return false;
    }
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (count_out != nullptr) {
      const auto packed = stripe->packed_groups.find(id.slot_id);
      if (packed != stripe->packed_groups.end()) {
        *count_out = packed->second.live_members;
        return true;
      }
      *count_out = (id.slot_id < stripe->group_live_objects.size())
                       ? stripe->group_live_objects[id.slot_id]
                       : 0;
    }
    return true;
  }

  // O(stripes) accounting snapshot.  In the exact/quiescent mode no stripe
  // mutates while this method runs, so the result is a coherent total.  If
  // allocation/release continues concurrently, each stripe is copied while
  // holding only that stripe's existing mutex; the returned total is a
  // rolling per-stripe snapshot (not a globally linearizable instant).
  // Cold diagnostic only. Walk sealed groups at the metadata boundary,
  // never during a reservation or the periodic one-second space samples.
  struct ClassUsage {
    uint64_t groups = 0, packed = 0, live_bytes = 0, capacity_bytes = 0;
  };
  auto class_usage() const {
    std::array<ClassUsage, kReuseBehaviorGroupCount + 1> totals{};
    const auto count = stripe_count_.load(std::memory_order_acquire);
    for (size_t i = 0; i < count && i < stripe_capacity_; ++i) {
      const Stripe *s = stripe_by_id(i);
      if (!s) continue;
      std::lock_guard lock(s->mutex);
      if (s->group_state_words.empty()) continue;
      for (uint32_t slot = 0; slot < s->slots_per_shard; ++slot) {
        if (group_state_locked(*s, slot) != kSlotGroupSealed ||
            s->group_is_split[slot]) continue;
        const auto group = s->group_behavior_group[slot];
        auto &r = totals[std::min<size_t>(group, kReuseBehaviorGroupCount)];
        ++r.groups;
        r.packed += s->packed_groups.count(slot);
        r.live_bytes += group_payload_bytes_locked(*s, slot);
        r.capacity_bytes += kDataShards * uint64_t{s->slot_size};
      }
    }
    return totals;
  }

  SpaceUsage space_usage() const {
    SpaceUsage result;
    size_t endpoint_count =
        ::starfish::allocator::remote::remote_global_heap.endpoint_count();
    if (endpoint_count == 0) {
      const int configured = ::starfish::get_config().server_count;
      endpoint_count = configured > 0 ? static_cast<size_t>(configured) : 0;
    }
    result.endpoint_occupied_bytes.assign(endpoint_count, 0);

    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    for (size_t i = 0; i < count && i < stripe_capacity_; i++) {
      const Stripe *stripe = stripe_by_id(i);
      if (stripe == nullptr) continue;
      std::lock_guard<std::mutex> lock(stripe->mutex);
      result.reserved_stripe_bytes +=
          static_cast<uint64_t>(kShardCount) * shard_table_.shard_size();
      result.occupied_group_bytes += stripe->occupied_group_bytes;
      result.sealed_group_bytes += stripe->sealed_group_bytes;
      result.live_payload_bytes += stripe->live_payload_bytes;
      result.live_data_slot_bytes += stripe->live_data_slot_bytes;
      result.parity_bytes += stripe->parity_bytes;
      result.trapped_hole_bytes += stripe->trapped_hole_bytes;
      result.padding_bytes += stripe->padding_bytes;
      result.split_groups += stripe->split_groups;
      result.in_progress_groups += stripe->in_progress_groups;
      result.reusable_groups += stripe->reusable_groups;
      result.reusable_group_bytes +=
          stripe->reusable_groups * group_reserved_bytes(*stripe);
      result.unknown_payload_objects += stripe->unknown_payload_objects;
      result.sealed_small_groups += stripe->sealed_small_groups;
      for (size_t live = 0; live < result.group_counts_by_live.size(); live++) {
        result.group_counts_by_live[live] += stripe->group_counts_by_live[live];
      }

      // Endpoint occupancy is derived from active groups only.  Dead
      // groups are reusable reservations and are intentionally excluded;
      // including both their dead reservation and the next reuse would
      // double count one physical stripe offset.
      const uint64_t group_bytes = group_reserved_bytes(*stripe);
      const uint64_t active_groups =
          group_bytes == 0 ? 0 : stripe->occupied_group_bytes / group_bytes;
      for (uint8_t shard = 0; shard < kShardCount; shard++) {
        const uint32_t endpoint = stripe->shard_endpoint[shard];
        if (endpoint >= result.endpoint_occupied_bytes.size()) continue;
        result.endpoint_occupied_bytes[endpoint] +=
            active_groups * stripe->slot_size;
      }
    }
    result.live_slot_bytes = result.live_data_slot_bytes;
    return result;
  }

  // Observer-only endpoint occupancy. Stripe publication and layout
  // (slot_size/shard_endpoint) are immutable after create; only the
  // reservation mirror changes during Work. No registry or stripe lock is
  // acquired here. The exact locked space_usage() remains unchanged.
  std::vector<uint64_t> snapshot_group_endpoint_bytes_observer() const {
    const int configured = ::starfish::get_config().server_count;
    const size_t endpoint_count =
        configured > 0 ? static_cast<size_t>(configured) : 0;
    std::vector<uint64_t> result(endpoint_count, 0);
    const size_t count =
        static_cast<size_t>(stripe_count_.load(std::memory_order_acquire));
    for (size_t i = 0; i < count && i < stripe_capacity_; ++i) {
      const Stripe *stripe = stripe_by_id(i);
      if (stripe == nullptr) continue;
      const uint64_t occupied =
          stripe->observer_occupied_group_bytes.load(std::memory_order_acquire);
      const uint64_t group_bytes =
          static_cast<uint64_t>(kShardCount) * stripe->slot_size;
      if (occupied == 0 || group_bytes == 0) continue;
      const uint64_t active_groups = occupied / group_bytes;
      for (uint8_t shard = 0; shard < kShardCount; ++shard) {
        const uint32_t endpoint = stripe->shard_endpoint[shard];
        if (endpoint < result.size())
          result[endpoint] += active_groups * stripe->slot_size;
      }
    }
    return result;
  }

  size_t stripe_count() const {
    return stripe_count_.load(std::memory_order_acquire);
  }

  bool get_stripe_counts(uint64_t stripe_id, uint32_t *live, uint32_t *dead,
                         uint32_t *free_count) const {
    const Stripe *stripe = stripe_by_id(stripe_id);
    if (stripe == nullptr) return false;
    std::lock_guard<std::mutex> lock(stripe->mutex);
    if (live) *live = stripe->live_count;
    if (dead) *dead = stripe->dead_count;
    if (free_count) *free_count = stripe->free_count;
    return true;
  }
};

// ---------------------------------------------------------------------------
// Configured RS parity encoder and shard reconstruction.
//
// The field arithmetic and parity lookup tables live in
// ft/ec/small_object_stripe_codec.hpp.
//
// Shard representation: one shard is one SmallObjectStripeShardSize
// (== RegionSize, 256 KiB) contiguous buffer, i.e. exactly what
// Stripe::shard_base and SlotLayout::shard_base / SlotLayout::parity_shard_base
// describe for remote memory.  Every entry point takes a (shard_offset,
// byte_count) window, so only the dirty / missing part of a shard has to be
// touched instead of rewriting whole shards.
// ---------------------------------------------------------------------------
class SmallObjectStripeEncoder {
 public:
  static constexpr uint8_t kDataShards = kSmallObjectStripeDataShards;
  static constexpr uint8_t kParityShards = kSmallObjectStripeParityShards;
  static constexpr uint8_t kShardCount = kSmallObjectStripeShardCount;
  static constexpr size_t kShardSize = SmallObjectStripeShardSize;

  static_assert(kStripeCodecDataShards == kSmallObjectStripeDataShards &&
                    kStripeCodecParityShards == kSmallObjectStripeParityShards,
                "the codec geometry and the stripe geometry must agree");

  static constexpr bool implemented() { return true; }

  // Encode the parity shards of one stripe from its data shards:
  //   parity[p][i] = sum_j coef[p][j] * data[j][i]      (GF(2^8), poly 0x1d)
  // with the default 4+2 coefficient table. byte_count defaults to a whole shard.
  static bool encode(const void *const data_shards[kDataShards],
                     void *const parity_shards[kParityShards],
                     size_t byte_count = kShardSize, size_t shard_offset = 0) {
    return small_object_stripe_encode_shards(data_shards, parity_shards,
                                             byte_count, shard_offset);
  }

  // Rebuild missing shards in place. Data shards come first, followed by parity
  // shards, as in Stripe::shard_base / SlotLayout. The complement of alive_mask
  // must name 1..kParity shards; all kTotal buffers are required. Supports all
  // erasure sets allowed by the configured geometry.
  static bool rebuild(uint8_t alive_mask, void *const shards[kShardCount],
                      size_t byte_count = kShardSize, size_t shard_offset = 0) {
    return small_object_stripe_rebuild_shards(alive_mask, shards, byte_count,
                                              shard_offset);
  }

  // Rebuild one missing shard from kData explicitly listed survivors.
  static bool rebuild_one(uint8_t missing_shard_idx,
                          const uint8_t survivor_idx[kDataShards],
                          const void *const survivors[kDataShards], void *dst,
                          size_t byte_count = kShardSize,
                          size_t shard_offset = 0) {
    return small_object_stripe_rebuild_one(missing_shard_idx, survivor_idx,
                                           survivors, dst, byte_count,
                                           shard_offset);
  }
};

}  // namespace starfish::cache
