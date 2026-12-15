#pragma once
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mm/cache/entry.hpp"
#include "mm/placement/simple_region_heat.hpp"
#include "mm/cache/base/object.hpp"
#include "mm/allocator/fixed_six_runtime.hpp"
#include "lib/control.hpp"
#include "profiling/alloc_reclaim_rate_diag.hpp"
#include "lib/debug.hpp"
#include "profiling/stats.hpp"
#include "mm/allocator/bounded_return_queue.hpp"
#include "mm/allocator/evacuation_window.hpp"
#include "profiling/runtime_metadata.hpp"

// Debug (compile-time opt-in; zero cost when disabled)
//
// - STARFISH_ALLOC_DEBUG:
//   Enables debug-only invariants, structured logs (non-interleaving), and tags.
// - STARFISH_ALLOC_DEBUG_FENCE:
//   Adds debug-only fences around publish points to help diagnose ordering issues.
//
// Enable via build system, e.g. CMake:
//   target_compile_definitions(<target> PRIVATE STARFISH_ALLOC_DEBUG STARFISH_ALLOC_DEBUG_FENCE)
#ifdef STARFISH_ALLOC_DEBUG
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#endif
namespace starfish {

namespace allocator {

namespace list_only_six = six_group::list_only_six;

#ifdef STARFISH_ALLOC_DEBUG
inline void alloc_debug_printf(const char *fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  if (n <= 0) return;
  size_t len = (static_cast<size_t>(n) < sizeof(buf)) ? static_cast<size_t>(n)
                                                      : (sizeof(buf) - 1);
  (void)::write(2, buf, len);
}
#endif

// set to true to prioritize large objects for evacuation
constexpr bool EVACUATE_PRIORITY_LARGE_OBJ = false;
// only valid when EVACUATE_PRIORITY_LARGE_OBJ is true
// objects smaller than this threshold will not be evacuated (will be pinned in the local memory)
constexpr size_t OBJECT_SIZE_THRESHOLD = 256;

constexpr size_t RegionSize = 256 * 1024;

constexpr size_t RegionBinCount = 56;

constexpr size_t BinSize[RegionBinCount] = {
    1,     2,     3,     4,     5,     6,    7,    8,    10,    12,
    14,    16,    20,    24,    28,    32,   40,   48,   56,    64,
    80,    96,    112,   128,   160,   192,  224,  256,  320,   384,
    448,   512,   640,   768,   896,   1024, 1280, 1536, 1792,  2048,
    2560,  3072,  3584,  4096,  5120,  6144, 7168, 8192, 10240, 12288,
    14336, 16384, 20480, 24576, 28672, 32768};

inline size_t get_smaller_limit() {
  if (OBJECT_SIZE_THRESHOLD > 0) {
    for (size_t i = 0; i < RegionBinCount; i++) {
      if (BinSize[i] * 8 >= OBJECT_SIZE_THRESHOLD) {
        return i;
      }
    }
  }
  return 0;
}

constexpr size_t MaxBinSize = BinSize[RegionBinCount - 1];
inline constexpr size_t get_bin_size(size_t bin) {
  return BinSize[bin] * sizeof(void *);
}

// aligned to sizeof(void *)
inline constexpr size_t wsize_from_size(size_t size) {
  return (size + sizeof(void *) - 1) / sizeof(void *);
}

// bit scan reverse: return the index of the highest bit
inline uint8_t bsr32(uint32_t x) { return 31 - __builtin_clz(x); }

// get a proper bin from a specific wsize
inline static size_t bin_from_wsize(size_t wsize) {
  if (wsize <= 8) {
    if (wsize <= 1) [[unlikely]] {
      return 0;
    }
    // round to double word sizes
    return (wsize - 1) | 1;
  } else {
    if (wsize > MaxBinSize) [[unlikely]] {
      // size >= MaxBinSize, too large
      ERROR("too large to allocate");
    }
    wsize -= 1;
    uint8_t b = bsr32(static_cast<uint32_t>(wsize));
    // (~16% worst internal fragmentation)
    return ((b << 2) + (uint8_t)((wsize >> (b - 2)) & 0x03)) - 4;
  }
}

// actually the allocator allocates blocks
// a block include its header (metadata) and the user data
struct BlockHead {
  BlockHead *next;
  std::atomic<cache::far_obj_t> obj_meta_data;
  // A normal RDMA READ carries a generation-tagged user pointer as wr_id. Keep the
  // block resident until that completion (including a flushed/error WC) is
  // consumed; otherwise a late WC can dereference a reclaimed/reused block.
  std::atomic<uint32_t> pending_rdma_reads{0};
  // Fourteen-bit generation embedded in an ordinary READ wr_id.  The
  // generation distinguishes a delayed completion for an old occupant from
  // a new READ that reuses the same allocator address (ABA protection).
  std::atomic<uint16_t> rdma_read_generation{0};
  // Serializes the transition between an empty READ epoch and its first
  // request.  Multiple fibres can otherwise observe pending==0 and publish
  // different generations, causing one legitimate completion to be treated
  // as stale (and leaking its pin).
  std::atomic_flag rdma_read_pin_lock = ATOMIC_FLAG_INIT;
  // Close new ordinary READ acquisition during recovery. Place the flag in
  // the existing tail padding so the x86-64 header remains 24 bytes.
  // Bit 0 closes ordinary READ admission; bit 1 pins this block for the
  // single degraded-read owner. Bit 2 borrows the source for direct EC WRITE;
  // bit 3 marks an outstanding flat recompute-recipe WRITE. All fit in the
  // existing byte; object/header sizes do not change.
  std::atomic<uint8_t> normal_read_recovery_active{0};

  void *get_object_ptr() { return static_cast<void *>(this + 1); }
};
static_assert(sizeof(BlockHead) == 24,
              "recovery ownership must not enlarge the object header");

// Ordinary READ wr_id namespace.  EC uses bit 63 (and bit 62 for its read
// namespace); using bit 62 with bit 63 clear keeps the namespaces disjoint
// while leaving the low 48 bits for the canonical user pointer.  Bits 48..61
// carry a non-zero per-block generation, preventing an old CQE from claiming
// a later request after the block address is reused.
inline constexpr uint64_t kNormalReadWrIdTagBit = 1ull << 62;
inline constexpr uint64_t kNormalReadWrIdPointerMask = (1ull << 48) - 1;
inline constexpr unsigned kNormalReadWrIdGenerationShift = 48;
inline constexpr uint16_t kNormalReadWrIdGenerationMask = (1u << 14) - 1;

inline uint16_t next_normal_read_generation(BlockHead *block) {
  uint16_t old = block->rdma_read_generation.load(std::memory_order_relaxed);
  while (true) {
    uint16_t next = static_cast<uint16_t>((static_cast<unsigned>(old) + 1u) &
                                          kNormalReadWrIdGenerationMask);
    if (next == 0) next = 1;
    if (block->rdma_read_generation.compare_exchange_weak(
            old, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return next;
    }
  }
}

// Acquire one ordinary-READ lifetime pin and return the epoch token to put in
// its wr_id.  All requests that overlap the same FETCHING epoch share one
// generation; this is intentional.  Each request still contributes one pin,
// and completions release those pins independently, while a later allocator
// reuse advances the generation exactly once after the old epoch drains.
inline uint16_t acquire_normal_read_pin(BlockHead *block) {
  if (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire)) {
    while (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire)) {
      // The critical section is a pair of atomic loads/stores; a plain
      // acquire spin avoids yielding from a fibre while holding no
      // runtime scheduling context.
    }
  }
  if (block->normal_read_recovery_active.load(std::memory_order_relaxed)) {
    block->rdma_read_pin_lock.clear(std::memory_order_release);
    return 0;
  }
  const uint32_t pending =
      block->pending_rdma_reads.load(std::memory_order_relaxed);
  uint16_t generation =
      block->rdma_read_generation.load(std::memory_order_relaxed);
  if (pending == 0) {
    generation = next_normal_read_generation(block);
  }
  block->pending_rdma_reads.store(pending + 1, std::memory_order_release);
  block->rdma_read_pin_lock.clear(std::memory_order_release);
  return generation;
}

// Close the ordinary-READ gate before a degraded read is posted.  The same
// pin lock serializes this transition with a racing pin acquisition: a pin
// that wins first is included in the drain, and a pin that arrives later is
// rejected.
inline void begin_normal_read_recovery(BlockHead *block) {
  while (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire)) {
  }
  block->normal_read_recovery_active.fetch_or(1, std::memory_order_release);
  block->rdma_read_pin_lock.clear(std::memory_order_release);
}

inline bool normal_read_recovery_active(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          3u) != 0;
}

inline bool ec_write_source_borrowed(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          4u) != 0;
}
inline bool recompute_flat_write_pending(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          8u) != 0;
}
inline constexpr uint8_t kTemporaryReplicaWrite = 16;

inline bool try_begin_recompute_flat_write(BlockHead *block) {
  if (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire)) {
    return false;
  }
  const uint8_t flags =
      block->normal_read_recovery_active.load(std::memory_order_relaxed);
  const bool accepted =
      block->pending_rdma_reads.load(std::memory_order_acquire) == 0 &&
      (flags & (14u | kTemporaryReplicaWrite)) == 0;
  if (accepted) {
    block->normal_read_recovery_active.store(flags | uint8_t{8},
                                             std::memory_order_release);
  }
  block->rdma_read_pin_lock.clear(std::memory_order_release);
  return accepted;
}
inline void end_recompute_flat_write(BlockHead *block) {
  block->normal_read_recovery_active.fetch_and(
      static_cast<uint8_t>(~uint8_t{8}), std::memory_order_release);
}
inline bool try_borrow_ec_write_source(BlockHead *block,
                                       bool allow_closed_read_gate = false) {
  // Reuse the existing per-block READ admission gate. Contention takes the
  // snapshot fallback; eviction never spins here or takes a global lock.
  if (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire))
    return false;
  const uint8_t flags =
      block->normal_read_recovery_active.load(std::memory_order_relaxed);
  const bool borrowed =
      block->pending_rdma_reads.load(std::memory_order_acquire) == 0 &&
      (flags == 0 || (allow_closed_read_gate && flags == 1));
  // READ/recovery admission uses the same gate, so no second CAS is needed.
  // A completed degraded read deliberately leaves bit0 closed against late
  // ordinary READs. Borrow only after its owner/pins drain, and retain bit0
  // across the WRITE borrow/release rather than reopening that old epoch.
  if (borrowed)
    block->normal_read_recovery_active.store(flags | uint8_t{4},
                                             std::memory_order_release);
  block->rdma_read_pin_lock.clear(std::memory_order_release);
  return borrowed;
}
// A replica producer uses the existing source borrow and still needs the
// entry identity to publish the new address. Ordinary EC producers need
// only the bytes once they have staged their records.
inline void begin_temporary_replica_write(BlockHead *block) {
  ASSERT(ec_write_source_borrowed(block));
  block->normal_read_recovery_active.fetch_or(kTemporaryReplicaWrite,
                                              std::memory_order_release);
}

inline void end_temporary_replica_write(BlockHead *block) {
  block->normal_read_recovery_active.fetch_and(
      static_cast<uint8_t>(~kTemporaryReplicaWrite), std::memory_order_release);
}

inline bool temporary_replica_write_active(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          kTemporaryReplicaWrite) != 0;
}

inline void release_ec_write_source(BlockHead *block) {
  block->normal_read_recovery_active.fetch_and(
      static_cast<uint8_t>(~uint8_t{4}), std::memory_order_release);
}

inline bool block_has_completion_owner(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          (14u | kTemporaryReplicaWrite)) != 0;
}

inline bool degraded_read_owned(const BlockHead *block) {
  return (block->normal_read_recovery_active.load(std::memory_order_acquire) &
          uint8_t{2}) != 0;
}

// Replaces the global target->token lookup. The owner bit is also a lifetime
// pin observed by the allocator, separate from ordinary RDMA READ pins.
inline bool try_claim_degraded_read(BlockHead *block) {
  while (block->rdma_read_pin_lock.test_and_set(std::memory_order_acquire)) {
  }
  uint8_t expected = 1;
  const bool claimed =
      block->pending_rdma_reads.load(std::memory_order_acquire) == 0 &&
      block->normal_read_recovery_active.compare_exchange_strong(
          expected, uint8_t{3}, std::memory_order_acq_rel);
  block->rdma_read_pin_lock.clear(std::memory_order_release);
  return claimed;
}

inline uint64_t encode_normal_read_wr_id(void *local_addr,
                                         uint16_t generation) {
  const uint64_t pointer = reinterpret_cast<uintptr_t>(local_addr);
  ASSERT((pointer & ~kNormalReadWrIdPointerMask) == 0);
  ASSERT(generation != 0 && generation <= kNormalReadWrIdGenerationMask);
  return kNormalReadWrIdTagBit |
         (static_cast<uint64_t>(generation) << kNormalReadWrIdGenerationShift) |
         (pointer & kNormalReadWrIdPointerMask);
}

inline bool is_normal_read_wr_id(uint64_t wr_id) {
  return (wr_id & kNormalReadWrIdTagBit) != 0 && (wr_id & (1ull << 63)) == 0;
}

inline void *normal_read_wr_id_local_addr(uint64_t wr_id) {
  return reinterpret_cast<void *>(wr_id & kNormalReadWrIdPointerMask);
}

inline uint16_t normal_read_wr_id_generation(uint64_t wr_id) {
  return static_cast<uint16_t>((wr_id >> kNormalReadWrIdGenerationShift) &
                               kNormalReadWrIdGenerationMask);
}

enum RegionState {
  FREE,    // this region has no block allocated
  IN_USE,  // this region belongs to a thread, and is used for allocation
  USABLE,  // this region has free blocks, and is in the global region list
  FULL,    // this region is exhausted
};

enum class RegionPlacement : uint8_t {
  Unclassified = 0,
  Resident = 1,
  Streaming = 2,
  Mixed = 3,
};

enum class EvacuationEligibility : uint8_t {
  All = 0,
  LegacyConcurrent = 1,
};

inline constexpr size_t RegionPlacementCount = 4;
inline constexpr size_t RegionFallbackDirectionCount = 2;

inline constexpr size_t placement_index(RegionPlacement placement) {
  return static_cast<size_t>(placement);
}

struct RegionListNodeBase {
  RegionListNodeBase() = default;
  RegionListNodeBase(RegionListNodeBase *n) : next_region(n), prev_region(n) {}

  RegionListNodeBase *next_region = nullptr;
  RegionListNodeBase *prev_region = nullptr;
};

struct RegionList;
struct RegionGroupBucket;

template <typename Fn>
concept BlockInvoker = requires(Fn &&f, BlockHead *block) {
  { f(block) } -> std::same_as<cache::EntryState>;
};

// Only one thread can allocate from the region
// But any threads can deallocate blocks in it
// A region includes a header (metadata) and blocks to be allocate
struct alignas(64) RegionHead : public RegionListNodeBase {
  // Main-list ownership is production state: the fixed-six metadata
  // callback uses it to repair the secondary group index without touching
  // registry metadata while a list lock is held.
  std::atomic<RegionList *> owner_list{nullptr};
  RegionHead *six_group_prev = nullptr;
  RegionHead *six_group_next = nullptr;
  uint32_t six_indexed_group_id = 0;
  std::atomic<six_group::Record *> six_record{nullptr};
  std::atomic<RegionState> state;
  std::atomic<RegionPlacement> placement;
  std::atomic<uint32_t> placement_group_id;
  std::atomic<uint64_t> placement_epoch;
  std::atomic_bool placement_list_owned;
  std::atomic_flag placement_lock;
  std::atomic_flag requeue_lock;
  std::atomic<uint32_t> pending_reclaims;
  std::atomic<uint32_t> pending_allocation_publications;
  BlockHead *free_list;
  BlockHead *active_list;
  BlockHead *marked_list;
  uint32_t used_count;
  uint32_t unused_offset;
  uint32_t bin;
  // used for multithread mark & evict
  uint32_t sweep_time_stamp;
  std::atomic<uint32_t> last_mark_epoch;
  std::atomic<uint32_t> evict_drained_epoch;
  std::atomic<uint32_t> evict_processed_epoch;
  std::atomic<uint64_t> profile_window_read_references;
  std::atomic<uint64_t> profile_window_write_references;
  std::atomic<uint64_t> profile_ema_read_references;
  std::atomic<uint64_t> profile_ema_write_references;
  std::atomic<uint64_t> profile_total_read_references;
  std::atomic<uint64_t> profile_total_write_references;
  std::atomic<uint64_t> profile_window_resident_fetch_intent_bytes;
  std::atomic<uint64_t> profile_ema_resident_fetch_intent_bytes;
  std::atomic<uint8_t> profile_last_target_placement;
  std::atomic<uint8_t> profile_target_streak;
  std::atomic<uint8_t> profile_pending_target_placement;
  std::atomic<uint64_t> profile_pending_plan_id;
  std::atomic<uint32_t> profile_pending_plan_rank;
#ifdef STARFISH_ALLOC_DEBUG
  // Debug-only: track which RegionList currently owns/enqueues this region.
  // This catches double-enqueue even across different lists.
  std::atomic<void *> dbg_enqueued_list;
  const char *dbg_last_push_tag;
#endif

  void init(size_t bin, uint64_t new_placement_epoch,
            bool reused_physical = false);

  uint32_t six_group_id() const;
  void ensure_six_group(uint32_t preferred = 0);
  void reindex_six_group();

  void lock_placement();
  void unlock_placement();
  RegionPlacement load_placement() const;
  uint32_t load_placement_group_id() const;
  uint64_t load_placement_epoch() const;
  bool placement_class_matches(RegionPlacement expected_placement) const;
  bool placement_matches(RegionPlacement expected_placement,
                         uint32_t expected_group_id) const;
  void claim_placement(RegionPlacement new_placement, uint32_t new_group_id,
                       uint64_t new_placement_epoch);
  void reset_placement(uint64_t new_placement_epoch);
  bool try_set_profile_pending_target(uint64_t expected_placement_epoch,
                                      RegionPlacement expected_placement,
                                      RegionPlacement target_placement,
                                      uint64_t plan_id, uint32_t plan_rank);
  bool clear_profile_pending_target(uint64_t expected_plan_id);
  bool profile_pending_resident() const;
  bool profile_pending_plan_matches(uint64_t plan_id) const;
  uint32_t load_profile_pending_plan_rank() const;

  // not thread safe
  // return nullptr on exhausted
  BlockHead *allocate(cache::far_obj_t obj, bool pin_publication = false);

  void note_mark_epoch(uint32_t epoch);
  void note_evict_drained_epoch(uint32_t epoch);
  void note_evict_processed_epoch();
  bool evict_processed_for_last_mark() const;

  // not thread safe
  bool can_allocate() const;

  size_t free_size() const;

  bool is_empty() const;

  bool has_deallocated_blocks() const;
  size_t reclaim_deallocated_blocks(bool force = false);

  // not thread safe
  // traverse active list
  // return: freed size
  template <BlockInvoker Fn>
  void mark(Fn &&fn);

  // traverse marked list
  template <BlockInvoker Fn>
  void evict(Fn &&fn);
};

// A RegionList snapshot is only a discovery hint. The list may release and
// later reuse the Region after the list lock is dropped, so consumers must
// revalidate both fields while holding the Region placement lock.
struct RegionListSnapshotHandle {
  RegionHead *region = nullptr;
  uint64_t placement_epoch = 0;
  RegionPlacement placement = RegionPlacement::Unclassified;
};

struct RegionGroupBucket {
  RegionHead *first = nullptr;
  RegionHead *last = nullptr;
};

struct SimpleBudgetExtractStats {
  size_t scanned = 0;
  size_t eligible = 0;
  size_t busy = 0;
};

// concurrent double linked list
struct MarkBreakdownStats {
  size_t held_slot = std::numeric_limits<size_t>::max();
  uint32_t sample_state = 1;
  uint32_t pop_countdown = 1;
  uint32_t try_countdown = 1;
  bool segment_enabled = false;
  uint64_t segment_body_cycles = 0;
  uint64_t pop_whole_calls = 0;
  uint64_t pop_whole_cycles = 0;
  uint64_t region_mark_whole_calls = 0;
  uint64_t region_mark_whole_cycles = 0;
  uint64_t post_push_whole_calls = 0;
  uint64_t post_push_whole_cycles = 0;
  uint64_t push_list_lock_calls = 0;
  uint64_t push_list_lock_wait_cycles = 0;
  uint64_t push_list_lock_hold_cycles = 0;
  uint64_t push_placement_lock_cycles = 0;
  uint64_t pop_calls = 0;
  uint64_t nodes_examined = 0;
  uint64_t stamped_skips = 0;
  uint64_t eligible_calls = 0;
  uint64_t eligible_false = 0;
  uint64_t eligible_pending_resident = 0;
  uint64_t eligible_in_use = 0;
  uint64_t eligible_resident_no_reclaim = 0;
  uint64_t eligible_stable = 0;
  uint64_t eligible_inadmissible = 0;
  uint64_t regions_popped = 0;
  uint64_t regions_marked = 0;
  uint64_t resident_placements_skipped = 0;
  uint64_t pop_samples = 0;
  uint64_t list_lock_wait_cycles = 0;
  uint64_t list_lock_wait_max_cycles = 0;
  uint64_t list_lock_hold_cycles = 0;
  uint64_t list_lock_hold_max_cycles = 0;
  uint64_t try_calls = 0;
  uint64_t try_samples = 0;
  uint64_t try_sample_cycles = 0;
  uint64_t try_sample_max_cycles = 0;
  uint64_t try_invalid_retries = 0;
  uint64_t try_cas_retries = 0;
  uint64_t try_demote_retries = 0;
  uint64_t try_yields = 0;
  uint64_t try_retry_cap = 0;
  uint64_t try_results[8] = {};

  uint32_t next_interval() {
    sample_state = sample_state * 1664525u + 1013904223u;
    return 1u + (sample_state % 127u);
  }
  bool sample_pop() {
    if (--pop_countdown != 0) return false;
    pop_countdown = next_interval();
    return true;
  }
  bool sample_try() {
    if (--try_countdown != 0) return false;
    try_countdown = next_interval();
    return true;
  }
};

// Per-marker state for an optional round-local early-stop request. The stop
// is observed only after this worker has completed and published one full
// nonempty batch, so no owned Region is abandoned and every participating
// marker makes progress while round budget/work remains.
struct MarkStopContext {
  std::atomic_bool *requested = nullptr;
  size_t completed_batches = 0;
  size_t completed_regions = 0;
  bool stopped = false;

  bool should_stop() const {
    return requested != nullptr && completed_batches != 0 &&
           requested->load(std::memory_order_acquire);
  }
};

// Per-evict-fibre collector-only diagnostic state. It follows the explicit
// collect call chain and is never recovered from OS-thread-local storage.
struct EvictCollectorDiag {
  size_t held_slot = std::numeric_limits<size_t>::max();
  bool segment_enabled = false;
  uint64_t calls = 0;
  uint64_t nodes_examined = 0;
  uint64_t stamped_skips = 0;
  uint64_t eligible_false = 0;
  uint64_t selected = 0;
  uint64_t list_lock_wait_cycles = 0;
  uint64_t list_lock_hold_cycles = 0;
  uint64_t list_lock_hold_max_cycles = 0;
  uint64_t cursor_more_returns = 0;
  uint64_t cursor_visit_budget_exhaustions = 0;
  uint64_t selected_unmarked_nonempty = 0;
  uint64_t processed_regions = 0;
  uint64_t processing_zero_reclaim = 0;
  uint64_t processing_cycles = 0;
  uint64_t processing_max_cycles = 0;
  uint64_t reclaimed_bytes = 0;
};

struct GcProcessedFilterStats {
  uint64_t accepted_checks = 0;
  uint64_t rejected_checks = 0;
};

// concurrent double linked list
struct RegionList {
  enum PopUnmatchedReason {
    PopUnmatchedEmpty = 0,
    PopUnmatchedHeadMatched = 1,
    PopUnmatchedSuccess = 2,
  };
  std::atomic_flag lock;
  RegionListNodeBase head;
  RegionListNodeBase *tail;
  std::atomic_size_t item_count;
  // Cursor for bounded native-thread scans of public usable lists.  It is
  // protected by lock and advanced on every unlink so an ineligible prefix
  // cannot starve later donor Regions.
  RegionListNodeBase *simple_budget_scan_cursor;

  // Optional O(1) group discovery for usable lists.  The map is protected
  // by lock; RegionHead stores only intrusive links and the indexed key, so
  // map rehash never invalidates a live node's membership.
  bool six_group_index_enabled = false;
  std::unordered_map<uint32_t, RegionGroupBucket> six_group_buckets;

  // List-only six-way ablation.  The parent is a routing wrapper with no
  // intrusive nodes of its own; each child owns an independent list and
  // cursor.  Production placement is intentionally fixed to child zero.
  // Children 1..5 are retained so GC/evict traversal can aggregate every
  // physical list, including test-seeded nonzero children.
  std::unique_ptr<RegionList[]> list_only_six_children;
  RegionList *list_only_six_parent = nullptr;
  // Parent-only cursors for the exploratory six-independent-list mode.
  // Children never consult these atomics.
  std::atomic<uint32_t> list_only_six_next_push{0};
  std::atomic<uint32_t> list_only_six_next_pop{0};

  // Shared, lock-protected progress for one LegacyConcurrent mark epoch.
  // scan_prev is the predecessor of the next original node to inspect;
  // scan_last is the tail captured when the epoch starts.  Appends and
  // prepends are deliberately outside that captured epoch.
  uint32_t mark_scan_epoch;
  bool mark_scan_initialized;
  bool mark_scan_done;
  RegionListNodeBase *mark_scan_prev;
  RegionListNodeBase *mark_scan_last;

  // Independent shared progress for LegacyConcurrent evict selection.
  // The boundary is captured once per epoch, so tail appends are deferred
  // to the next epoch instead of extending the current scan indefinitely.
  uint64_t evict_scan_epoch;
  bool evict_scan_initialized;
  bool evict_scan_done;
  RegionListNodeBase *evict_scan_prev;
  RegionListNodeBase *evict_scan_last;

  // Direct GC has an independent cursor. Collector and GC may run in the
  // same round and must not consume one another's scan position.
  uint64_t gc_scan_epoch;
  bool gc_scan_initialized;
  bool gc_scan_done;
  RegionListNodeBase *gc_scan_prev;
  RegionListNodeBase *gc_scan_last;

  RegionList();

  void enable_six_group_index();
  void enable_list_only_six_children();
  RegionList *list_only_six_child(size_t slot) const;
  size_t reclassify_simple_heat();

  void push(RegionHead *node);
  void push_dbg(RegionHead *node, const char *tag,
                MarkBreakdownStats *mark_diag = nullptr);
  void push_batch_dbg(RegionHead **nodes, size_t count, const char *tag);
  RegionHead *pop();
  template <typename EligibleFn>
  RegionHead *pop_for_six_group(uint32_t group_id, EligibleFn &&eligible);
  template <typename EligibleFn>
  RegionHead *pop_for_group(uint32_t group_id, EligibleFn &&eligible);
  void add_six_group_index_locked(RegionHead *node, bool front = false);
  void remove_six_group_index_locked(RegionHead *node);
  void reindex_six_group_locked(RegionHead *node);
  void set_owner_locked(RegionHead *node, bool front = false);
  void clear_owner_locked(RegionHead *node);
  template <typename EligibleFn>
  RegionHead *pop_first_matching(EligibleFn &&eligible);
  template <typename EligibleFn>
  size_t extract_all_matching(std::vector<RegionHead *> &out,
                              EligibleFn &&eligible);
  void push_front_batch_dbg(RegionHead **nodes, size_t count, const char *tag);
  RegionHead *pop_unmatched(uint32_t time_stamp, int *reason = nullptr);

  template <typename EligibleFn>
  size_t pop_matching_batch(uint32_t time_stamp, RegionHead **out_batch,
                            size_t max_count, int *reason,
                            EligibleFn &&eligible,
                            MarkBreakdownStats *mark_diag = nullptr,
                            EvictCollectorDiag *evict_diag = nullptr);

  template <typename EligibleFn>
  // Calls for different epochs must not overlap on the same list.  The
  // LegacyConcurrent master satisfies this by joining its mark workers
  // before advancing the evacuation timestamp.
  size_t pop_matching_batch_cursor(uint32_t time_stamp, RegionHead **out_batch,
                                   size_t max_count, int *reason,
                                   EligibleFn &&eligible,
                                   MarkBreakdownStats *mark_diag = nullptr);

  template <typename EligibleFn>
  // Calls for different evict epochs must not overlap on one list. The
  // LegacyConcurrent master joins all evict workers before advancing the
  // shared reclamation timestamp.
  size_t pop_matching_batch_evict_cursor(
      uint32_t time_stamp, RegionHead **out_batch, size_t max_count,
      size_t visit_limit, int *reason, bool *has_unscanned,
      bool *visit_budget_exhausted, EligibleFn &&eligible,
      EvictCollectorDiag *evict_diag = nullptr, uint64_t scan_generation = 0,
      bool gc_cursor = false, size_t *visited_out = nullptr);

  template <typename EligibleFn>
  RegionHead *pop_matching(uint32_t time_stamp, int *reason,
                           EligibleFn &&eligible);

  // Batch variant of pop_unmatched():
  // pop up to max_count regions whose sweep timestamp is not equal to time_stamp
  // under a single lock hold, reducing lock contention for parallel workers.
  size_t pop_unmatched_batch(uint32_t time_stamp, RegionHead **out_batch,
                             size_t max_count, int *reason = nullptr,
                             uint32_t max_mark_epoch = 0,
                             MarkBreakdownStats *mark_diag = nullptr,
                             EvictCollectorDiag *evict_diag = nullptr);

  size_t size() const {
    if (list_only_six_children) {
      size_t result = 0;
      for (size_t i = 0; i < list_only_six::kChildCount; ++i)
        result += list_only_six_children[i].size();
      return result;
    }
    return item_count.load(std::memory_order_acquire);
  }

  void append_metadata(size_t &bytes) {
    while (lock.test_and_set(std::memory_order_acquire)) {
    }
    const size_t bucket_count = six_group_buckets.bucket_count();
    const size_t group_count = six_group_buckets.size();
    RegionList *children = list_only_six_children.get();
    // libstdc++'s default bucket_count==1 is an inline sentinel, not a
    // heap allocation.  For this uint32_t-keyed map, _Hash_node is the
    // actual allocated node (including its next pointer).  The fallback
    // keeps the logical entry size on non-libstdc++ builds.
    const size_t bucket_bytes =
        bucket_count > 1 ? bucket_count * sizeof(void *) : 0;
#if defined(__GLIBCXX__)
    using map_node =
        std::__detail::_Hash_node<std::pair<const uint32_t, RegionGroupBucket>,
                                  false>;
    bytes += bucket_bytes + group_count * sizeof(map_node);
#else
    bytes += bucket_bytes +
             group_count * sizeof(std::pair<const uint32_t, RegionGroupBucket>);
#endif
    lock.clear(std::memory_order_release);
    if (children == nullptr) return;
    bytes += list_only_six::kChildCount * sizeof(RegionList);
    for (size_t i = 0; i < list_only_six::kChildCount; ++i) {
      children[i].append_metadata(bytes);
    }
  }

  bool nonempty() const { return size() != 0; }

  void append_region_snapshot(std::vector<RegionListSnapshotHandle> &regions);

  // Add publicly reusable free bytes to the two simple-budget supply
  // classes.  The list lock and placement lock are held while free_size()
  // is read; callers must not use this for private ThreadHeap slots.
  void append_simple_budget_supply(simple_region_budget::Supply &supply);
  size_t extract_simple_budget_usable(std::vector<RegionHead *> &out,
                                      simple_region_budget::Supply &remaining,
                                      size_t bin, size_t max_count,
                                      size_t visit_limit,
                                      SimpleBudgetExtractStats &stats);

 private:
  bool mark_cursor_active_locked() const;
  void finish_mark_cursor_locked();
  void mark_cursor_on_unlink_locked(RegionListNodeBase *prev,
                                    RegionListNodeBase *node);
  void mark_cursor_on_prepend_locked(RegionListNodeBase *new_prefix_last);
  bool evict_cursor_active_locked() const;
  void finish_evict_cursor_locked();
  void evict_cursor_on_unlink_locked(RegionListNodeBase *prev,
                                     RegionListNodeBase *node);
  void evict_cursor_on_prepend_locked(RegionListNodeBase *new_prefix_last);
  bool gc_cursor_active_locked() const;
  void finish_gc_cursor_locked();
  void gc_cursor_on_unlink_locked(RegionListNodeBase *prev,
                                  RegionListNodeBase *node);
  void gc_cursor_on_prepend_locked(RegionListNodeBase *new_prefix_last);
  void simple_budget_cursor_on_unlink_locked(RegionListNodeBase *node,
                                             RegionListNodeBase *next);
};

inline constexpr size_t RegionReturnBatchSize = 8;

struct EvictTask {
  RegionHead *region = nullptr;
  RegionList *source_list = nullptr;
  uint32_t epoch = 0;
  RegionPlacement placement = RegionPlacement::Unclassified;
  uint32_t placement_group_id = 0;
  uint64_t placement_epoch = 0;
  bool reserved_free_size = false;

  EvictTask() = default;
  EvictTask(RegionHead *region, RegionList *source_list, uint32_t epoch,
            bool reserved_free_size = false)
      : region(region),
        source_list(source_list),
        epoch(epoch),
        placement(region == nullptr ? RegionPlacement::Unclassified
                                    : region->load_placement()),
        placement_group_id(
            region == nullptr ? 0 : region->load_placement_group_id()),
        placement_epoch(region == nullptr ? 0 : region->load_placement_epoch()),
        reserved_free_size(reserved_free_size) {}

  bool placement_still_matches() const {
    return region != nullptr && region->load_placement() == placement &&
           (!starfish::get_config().region_placement_bind_groups ||
            region->load_placement_group_id() == placement_group_id) &&
           region->load_placement_epoch() == placement_epoch;
  }
};

void release_current_thread_heap_regions();
void release_all_thread_heap_regions_for_shutdown();

void print_thread_heap_diagnostics(const char *phase, size_t iteration,
                                   size_t level);

struct GlobalHeapBinSnapshot {
  size_t target_usable_regions = 0;
  size_t free_regions = 0;
  size_t full_regions = 0;
  size_t total_usable_regions = 0;
  size_t committed_regions = 0;
  size_t unallocated_regions = 0;
  bool can_allocate_now = false;
};

struct RegionPlacementGroupSnapshot {
  size_t total_regions = 0;
  size_t resident_regions = 0;
  size_t streaming_regions = 0;
  size_t transitionable_regions = 0;
};

struct RegionHotnessSnapshot {
  RegionHead *region = nullptr;
  uint64_t placement_epoch = 0;
  RegionPlacement placement = RegionPlacement::Unclassified;
  RegionState state = FREE;
  uint32_t bin = 0;
  uint64_t free_bytes = 0;
  uint64_t resident_fetch_intent_bytes = 0;
  uint64_t read_references = 0;
  uint64_t write_references = 0;
  uint64_t weighted_references = 0;
  uint64_t total_weighted_references = 0;
  bool list_owned = false;
};

struct RegionReclassifyResult {
  bool changed = false;
  bool transitionable = false;
  size_t changed_bytes = 0;
};

enum class RegionExchangeFailure : uint8_t {
  None = 0,
  InvalidInput,
  HotInvalidRegionState,
  ColdInvalidRegionState,
  ColdRegionUnavailable,
  HotRegionUnavailable,
  RegionChanged,
  ColdEntryBusy,
  HotEntryBusy,
  Count,
};

struct RegionExchangeResult {
  bool changed = false;
  size_t promoted_bytes = 0;
  size_t demoted_bytes = 0;
  RegionExchangeFailure failure = RegionExchangeFailure::None;
};

using RegionPlacementTransitionFn = std::function<void(
    cache::FarObjectEntry &, size_t, RegionPlacement, RegionPlacement)>;

struct ReclaimSupplySnapshot {
  size_t usable_regions = 0;
  size_t free_regions = 0;
};

class GlobalHeap {
 private:
  BoundedReturnQueue<RegionHead, 512> async_full_returns_;
  std::atomic<uint64_t> async_full_return_drain_cycles_{0};
  std::atomic<uint64_t> async_full_return_wakes_{0};
  RegionList usable_region_list[RegionPlacementCount][RegionBinCount];
  RegionList full_region_list[RegionPlacementCount];
  RegionList free_region_list;
  std::atomic_size_t unallocated_offset;
  size_t heap_size;
  int64_t memory_low_water_mark;
  int64_t memory_high_water_mark;
  int64_t memory_release_water_mark;
  EvacuationWindow::Percentages pressure_pct_{};
  bool use_demand_window_ = false;
  EvacuationWindow evacuation_window() const;
  void *heap;
  std::atomic_bool is_dead;
  std::atomic_int64_t free_size;
  std::atomic<uint64_t> next_placement_epoch;
  std::atomic_size_t resident_reserved_regions;
  std::atomic_size_t streaming_reserved_regions;
  std::atomic_int64_t resident_counted_free_size;
  std::atomic<uint64_t> full_to_usable_after_mark_count{0};
  std::atomic<uint64_t> full_region_free_size_violation_count{0};
  std::atomic<uint64_t> shutdown_full_origin_free_bytes{0};
  std::atomic<uint64_t>
      placement_fallback_attempts[RegionFallbackDirectionCount]
                                 [RegionBinCount]{};
  std::atomic<uint64_t>
      placement_fallback_successes[RegionFallbackDirectionCount]
                                  [RegionBinCount]{};
  std::atomic<uint64_t>
      placement_fallback_capacity_bytes[RegionFallbackDirectionCount]
                                       [RegionBinCount]{};
  size_t resident_region_budget;
  // Before demand fills Resident, Streaming may only claim regions whose
  // entire payload would fit the backup window. This is a limit on fresh
  // ownership, never a reservation of handles or an object reclassification.
  size_t demand_region_floor_ = 0;
  size_t streaming_region_limit_ = 0;
  bool try_claim_streaming_region();
  bool streaming_supply_open() const;
  int64_t allocatable_free_bytes() const;
  bool region_placement_enabled;

  uint64_t allocate_placement_epoch();
  void account_region_claim(RegionPlacement placement);
  void account_region_release(RegionPlacement placement);
  void add_resident_counted_free_size(int64_t bytes);
  void sub_resident_counted_free_size(int64_t bytes);
  void reclaim_resident_region(RegionHead *region, RegionList &source_list);

 public:
  std::function<void(void)> on_memory_low = [] {};

 public:
  GlobalHeap();

  void register_heap(void *buffer, size_t size, bool demand_window = false);
  size_t reclassify_simple_heat();

  void destroy();

  bool dead() const;

  void set_on_memory_low(std::function<void(void)> fn);

  bool need_evacuate(bool evacuator_waiting);

  // allocate a region with free blocks
  // this region may not be empty
  // return nullptr if failed to allocate
  // return a locked region if success
  RegionHead *allocate_region(
      size_t bin,
      RegionPlacement requested_placement = RegionPlacement::Unclassified,
      uint32_t requested_group_id = 0,
      uint32_t requested_behavior_group_id = 0);

  RegionPlacement resolve_allocation_placement(
      RegionPlacement requested_placement, uint32_t requested_group_id) const;

  void add_free_size(int64_t size);

  void sub_free_size(int64_t size);

  inline void check_free_size_negative_after_alloc(
      const char *where, size_t bin, void *region_ptr, int64_t sub_bytes,
      int64_t region_free_bytes, size_t unalloc_off, size_t heap_sz);

  RegionHead *allocate_region_impl(size_t bin,
                                   RegionPlacement requested_placement,
                                   uint32_t requested_group_id,
                                   uint32_t requested_behavior_group_id);

  void return_back_region(RegionHead *region);
  void return_back_full_regions_batch(RegionHead **regions, size_t count);
  static bool async_full_returns_enabled();
  void submit_full_regions_batch(RegionHead **regions, size_t count);
  size_t drain_async_full_returns(size_t limit = 64);
  bool has_async_full_returns() const;
  void print_async_full_returns(const char *phase, size_t fibres = 0) const;
  void finish_async_full_returns_for_shutdown();
  void publish_owned_evict_region(RegionHead *region);
  void requeue_evict_task(EvictTask &task);
  bool adopt_collected_evict_task(EvictTask &task);
  void reclaim_all_deallocated_regions();
  void verify_no_detached_regions_for_shutdown() const;
  void mark_streaming_region_shared(RegionHead *region);

  bool region_placement_is_enabled() const;
  size_t get_resident_region_budget() const;
  void reserve_demand_regions(size_t floor);
  bool demand_regions_enabled() const { return demand_region_floor_ != 0; }
  size_t get_resident_reserved_regions() const;
  size_t get_streaming_reserved_regions() const;
  void get_region_placement_group_snapshots(
      std::vector<RegionPlacementGroupSnapshot> &snapshots) const;
  void collect_region_hotness_snapshots(
      std::vector<RegionHotnessSnapshot> &snapshots, size_t write_weight,
      size_t ema_decay_shift);
  size_t prioritize_profile_pending_regions(uint64_t plan_id);
  RegionReclassifyResult try_reclassify_hotness_region(
      RegionHead *region, uint64_t expected_placement_epoch,
      RegionPlacement from, RegionPlacement to,
      const RegionPlacementTransitionFn &on_entry_transition = {});
  RegionExchangeResult try_exchange_hotness_regions(
      RegionHead *hot_streaming_region, uint64_t expected_hot_placement_epoch,
      RegionHead *cold_resident_region, uint64_t expected_cold_placement_epoch,
      const RegionPlacementTransitionFn &on_entry_transition = {});
  size_t reclassify_region_placement_group(uint32_t placement_group_id,
                                           RegionPlacement from,
                                           RegionPlacement to,
                                           size_t max_regions);

  void *get_heap();

  size_t get_heap_size() const;
  int64_t get_free_bytes() const;
  int64_t get_used_bytes() const;
  size_t get_committed_bytes() const;
  runtime_metadata::Snapshot metadata_usage();
  ReclaimSupplySnapshot reclaim_supply_snapshot(size_t bin) const;

  void print_used_memory();

  // Called once per completed simple-heat window.  The implementation
  // snapshots only globally published Region-list supply before forwarding
  // it to the opt-in local controller.
  void tick_simple_budget(uint64_t window);

  template <BlockInvoker Fn>
  size_t mark_list(
      Fn &&fn, RegionList &list, uint32_t timestamp,
      std::vector<EvictTask> *ready_tasks = nullptr,
      std::atomic_size_t *ready_task_budget = nullptr,
      bool legacy_cursors = false,
      EvacuationEligibility eligibility = EvacuationEligibility::All,
      MarkBreakdownStats *mark_diag = nullptr,
      std::atomic_size_t *legacy_region_budget = nullptr,
      MarkStopContext *stop_context = nullptr);

  template <BlockInvoker Fn>
  size_t mark(Fn &&fn, uint32_t timestamp,
              std::vector<EvictTask> *ready_tasks = nullptr,
              std::atomic_size_t *ready_task_budget = nullptr,
              bool legacy_cursors = false,
              EvacuationEligibility eligibility = EvacuationEligibility::All,
              MarkBreakdownStats *mark_diag = nullptr,
              std::atomic_size_t *legacy_region_budget = nullptr,
              MarkStopContext *stop_context = nullptr);

  template <BlockInvoker Fn, typename ReadyTaskSink>
  size_t mark_list_to_sink(Fn &&fn, RegionList &list, uint32_t timestamp,
                           ReadyTaskSink *ready_tasks,
                           std::atomic_size_t *ready_task_budget = nullptr);

  template <BlockInvoker Fn, typename ReadyTaskSink>
  size_t mark_to_sink(Fn &&fn, uint32_t timestamp, ReadyTaskSink *ready_tasks,
                      std::atomic_size_t *ready_task_budget = nullptr);

  // Collect evictable regions from one list into task descriptors.
  // Tasks decouple region selection from region processing so multiple workers
  // can process evictions in parallel without repeatedly contending on list pops.
  bool collect_evict_tasks_from_list(
      std::vector<EvictTask> &tasks, RegionList &list, uint32_t timestamp,
      size_t max_tasks, uint32_t max_mark_epoch = 0,
      bool legacy_cursors = false,
      EvacuationEligibility eligibility = EvacuationEligibility::All,
      EvictCollectorDiag *evict_diag = nullptr, uint64_t scan_generation = 0,
      std::atomic_size_t *visit_budget = nullptr,
      bool *list_complete = nullptr);

 public:
  // Collect evict tasks across all region lists (full first, then usable bins).
  // Returns true when max_tasks is reached early.
  bool collect_evict_tasks(
      uint32_t timestamp, std::vector<EvictTask> &tasks,
      size_t max_tasks = SIZE_MAX, uint32_t max_mark_epoch = 0,
      bool legacy_cursors = false,
      EvacuationEligibility eligibility = EvacuationEligibility::All,
      EvictCollectorDiag *evict_diag = nullptr, uint64_t scan_generation = 0,
      std::atomic_size_t *visit_budget = nullptr,
      std::atomic_bool *pass_complete = nullptr);

  template <BlockInvoker Fn>
  // Process one previously collected eviction task and publish the region back
  // to the appropriate global list based on post-evict occupancy/state.
  void process_evict_task(EvictTask &task, Fn &&fn,
                          EvictCollectorDiag *evict_diag = nullptr);

 private:
  template <BlockInvoker Fn>
  size_t evict_list(
      Fn &&fn, RegionList &list, uint32_t timestamp,
      EvacuationEligibility eligibility = EvacuationEligibility::All,
      uint64_t scan_generation = 0, std::atomic_size_t *visit_budget = nullptr,
      bool *list_complete = nullptr, bool require_evict_processed = false,
      GcProcessedFilterStats *filter_stats = nullptr);

 public:
  template <BlockInvoker Fn>
  size_t evict(Fn &&fn, uint32_t timestamp,
               EvacuationEligibility eligibility = EvacuationEligibility::All,
               uint64_t scan_generation = 0,
               std::atomic_size_t *visit_budget = nullptr,
               std::atomic_bool *pass_complete = nullptr,
               bool require_evict_processed = false,
               GcProcessedFilterStats *filter_stats = nullptr);

  bool memory_low();

  bool evacuator_continue();

  bool evacuator_should_start();

  bool mutator_release_ready();

  bool can_allocate_region_now(size_t bin) const;

  bool can_allocate_region_directly_now(
      size_t bin, RegionPlacement requested_placement) const;

  GlobalHeapBinSnapshot get_bin_snapshot(size_t bin) const;

  int64_t get_memory_low_water_mark();
  int64_t get_memory_release_water_mark();
  int64_t get_free_size();
  int64_t get_streaming_free_size() const;
};

extern GlobalHeap global_heap;
inline RegionHead *block_to_region(BlockHead *block) {
  auto *heap_start = static_cast<char *>(global_heap.get_heap());
  auto *block_addr = reinterpret_cast<char *>(block);
  auto offset = static_cast<size_t>(block_addr - heap_start);
  auto region_offset = (offset / RegionSize) * RegionSize;
  return reinterpret_cast<RegionHead *>(heap_start + region_offset);
}

// Keep the allocation-to-entry-publication interval visible to the marker.
// This owns no allocator lock, and can safely follow a migrating fibre.
class PendingLocalAllocation {
  BlockHead *block_;
  bool pinned_;

 public:
  PendingLocalAllocation(BlockHead *block, bool pinned)
      : block_(block), pinned_(pinned) {}
  PendingLocalAllocation(const PendingLocalAllocation &) = delete;
  PendingLocalAllocation &operator=(const PendingLocalAllocation &) = delete;
  PendingLocalAllocation(PendingLocalAllocation &&other) noexcept
      : block_(other.block_), pinned_(other.pinned_) {
    other.pinned_ = false;
  }
  ~PendingLocalAllocation() {
    if (!pinned_) return;
    const auto previous =
        block_to_region(block_)->pending_allocation_publications.fetch_sub(
            1, std::memory_order_release);
    ASSERT(previous != 0);
  }
  void *get() const { return static_cast<void *>(block_ + 1); }

  // No entry was published. Retire the block while the marker still
  // sees its publication pin, then release that pin before any wait.
  template <class Retire>
  bool cancel_unless_resident(Retire retire) {
    if (block_to_region(block_)->load_placement() == RegionPlacement::Resident)
      return false;
    PendingLocalAllocation canceled(std::move(*this));
    block_ = nullptr;
    retire(canceled.get());
    return true;
  }
};

BlockHead *thread_local_allocate(
    size_t size, cache::far_obj_t obj, cache::DereferenceScope *scope,
    RegionPlacement requested_placement = RegionPlacement::Unclassified,
    uint32_t requested_group_id = 0, uint32_t requested_behavior_group_id = 0,
    bool pin_publication = false);

constexpr size_t BlockHeadSize = sizeof(BlockHead);

inline runtime_metadata::Snapshot GlobalHeap::metadata_usage() {
  runtime_metadata::Snapshot snapshot;
  const size_t committed_regions = get_committed_bytes() / RegionSize;
  snapshot.local_regions = committed_regions;
  snapshot.region_bytes =
      static_cast<uint64_t>(committed_regions * sizeof(RegionHead));
  snapshot.group_bytes = sizeof(GlobalHeap);
  size_t dynamic_group_bytes = 0;
  for (size_t placement = 0; placement < RegionPlacementCount; ++placement) {
    for (size_t bin = 0; bin < RegionBinCount; ++bin) {
      usable_region_list[placement][bin].append_metadata(dynamic_group_bytes);
    }
    full_region_list[placement].append_metadata(dynamic_group_bytes);
  }
  free_region_list.append_metadata(dynamic_group_bytes);
  snapshot.group_bytes += dynamic_group_bytes;
  return snapshot;
}

}  // namespace allocator

}  // namespace starfish

#include "mm/allocator/region_list_path.hpp"
#include "mm/allocator/global_heap_path.hpp"
#include "mm/allocator/async_full_return_path.hpp"
#include "mm/allocator/region_head_path.hpp"
