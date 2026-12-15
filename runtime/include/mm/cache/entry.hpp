#pragma once
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "mm/cache/base/object.hpp"
#include "mm/placement/entry_frequency.hpp"
#include "ft/recompute/recompute_recipe.hpp"

namespace starfish {
namespace allocator::six_group {
struct Record;
}

namespace cache {

enum EntryState {
  FREE,      // this entry is not used
  PINNED,    // the entry is pinned, do not evacuate
  LOCAL,     // the object is at local and not evicting
  MARKED,    // the object is marked to evict
  EVICTING,  // the object is evicting to remote
  REMOTE,    // the object is at remote, no local buffer used
  FETCHING,  // the object is being fetched
  BUSY,      // the entry is modifying, e.g. moving
};

struct EntryStateBits {
  uint32_t invalid : 1;
  uint32_t dirty : 1;
  EntryState state : 3;
  uint32_t hotness : 2;
  // A writer may still use this entry after a demand fetch rescues
  // EVICTING as LOCAL. Relocation must wait for its last publication.
  uint32_t ec_write_pending : 1;
  uint32_t ref_cnt : 8;
  uint32_t size_low : 16;  // decode with FarObjectEntry::size_bytes

  static constexpr uint32_t HOTNESS_MAX = 3;
  static constexpr uint32_t INITIAL_HOTNESS = 1;
  static constexpr uint32_t COLD = 0;
  static_assert(COLD < HOTNESS_MAX && HOTNESS_MAX < (1u << 2));

  void begin_writeback(bool ec) {
    dirty = 0;
    state = EVICTING;
    ec_write_pending = ec;
    inc_ref_cnt();
  }

  void finish_writeback() {
    dec_ref_cnt();
    ec_write_pending = 0;
  }

  void inc_hotness() { hotness = HOTNESS_MAX; }

  void dec_hotness() {
    if (hotness != 0) hotness--;
  }

  void inc_ref_cnt() { ref_cnt++; }

  void dec_ref_cnt() { ref_cnt--; }

  __attribute__((always_inline)) bool can_evict() const {
    return hotness == 0 && ref_cnt == 0 && state < EVICTING &&
           state != PINNED /* FREE, LOCAL or MARKED_CLEAN */;
  }

  template <bool Mut>
  __attribute__((always_inline)) bool is_deref_fast_path() const {
    if (invalid) [[unlikely]] {
      return false;
    }
#ifdef ASSERT_ALL_LOCAL
    return true;
#else
    if (state == PINNED) {
      return true;
    }
    return (state == LOCAL) && (hotness > EntryStateBits::COLD) &&
           ((!Mut) || dirty);
#endif
  }
};

static_assert(sizeof(EntryStateBits) == sizeof(uint32_t));

// post_fetch() has two callers: a demand read acquires a reference,
// while a speculative read only initiates transport. Keep the choice
// local to the operation even if allocation moves the fibre to another CPU.
template <bool Demand>
struct PostedRead {
  static EntryStateBits prepare(EntryStateBits state) {
    if constexpr (Demand) {
      state.inc_ref_cnt();
      state.inc_hotness();
    }
    return state;
  }

  // Only call this after the state transition succeeds. A retried CAS
  // and a prefetch must not advance the demand sampling sequence.
  template <class NoteDemand>
  static void accepted(NoteDemand note) {
    if constexpr (Demand) note();
  }
};
static_assert(std::atomic<EntryStateBits>::is_always_lock_free);

// A one-time cold-allocation allowance. Count whole physical regions:
// fractional Resident bytes cannot reduce the Streaming footprint.
struct DemandRefetch {
  enum class Hint : uint8_t { Ignore, First, Repeat };

  // The non-legacy wait predicate can see public queues only. A real
  // wakeup also permits the bounded owner-local retry in allocate_local().
  static constexpr bool wait_for_supply(bool blocked, bool public_ready,
                                        bool private_retry) {
    return blocked || (!public_ready && !private_retry);
  }

  // A tentative Resident fetch must not queue behind Streaming credits.
  // Absence of a credit makes the actual placement a pre-publication guard.
  template <class TryCredit, class Reserve>
  static bool reserve_fetch_credit(bool tentative, bool &resident_only,
                                   TryCredit try_credit, Reserve reserve) {
    resident_only = false;
    if (!tentative) return reserve();
    const bool acquired = try_credit();
    resident_only = !acquired;
    return acquired;
  }

  // A protected demand floor caps Streaming supply from the first
  // allocation. Its cold Resident share must remain available even if
  // allocation begins after Work starts. With no floor, keep the existing
  // initialization-only policy (including explicitly configured planners).
  static constexpr size_t fresh_limit(bool working, size_t demand_floor,
                                      size_t hard, size_t headroom) {
    if ((working && !demand_floor) || hard <= headroom) return 0;
    return hard - headroom;
  }

  // New writes during work may use the same physical floor as first
  // demand. Streaming cannot claim that space even when one of its own
  // regions is recycled. Preloads and clean allocations stay cold. This
  // is a placement preference only: it records no remote reference and
  // leaves repeat preference and the allocator's hard cap unchanged.
  static constexpr bool prefer_fresh(bool working, bool dirty, size_t used,
                                     size_t floor, size_t hard, size_t headroom) {
    return used < fresh_limit(working, floor, hard, headroom) ||
           (working && dirty && admit(Hint::First, used, hard, floor));
  }

  static constexpr size_t headroom(size_t heap_bytes, size_t resident_bytes,
                                   uint64_t backup_bytes, size_t region_bytes) {
    if (!region_bytes || resident_bytes > heap_bytes) return 0;
    const size_t hard = resident_bytes / region_bytes;
    const size_t streaming = heap_bytes - hard * region_bytes;
    if (backup_bytes <= streaming) return 0;
    const uint64_t covered = (backup_bytes - streaming) / region_bytes;
    return covered < hard / 5 ? static_cast<size_t>(covered) : hard / 5;
  }

  // When a late refetch fills Resident, the Streaming pool shrinks and
  // can leave partially occupied remote groups. Limit this contraction
  // to a third of the starting pool when there is room to do so. Keep
  // the old allowance for tiny heaps or a binding release watermark.
  static constexpr size_t repeat_reserve(size_t covered,
                                         size_t steady_streaming,
                                         size_t release_bytes, size_t region) {
    if (!region) return covered;
    const size_t limit = (steady_streaming / region) / 2;
    if (!limit || limit >= covered) return covered;
    if (steady_streaming <= release_bytes &&
        limit <= (release_bytes - steady_streaming) / region)
      return covered;
    return limit;
  }

  // Leaving Resident entirely empty displaces too much live payload to
  // remote storage before any demand has been observed. Bound the total
  // unfilled space (first demand and refetch combined) by the configured
  // backup byte window. This does not consume a backup credit. The full
  // covered allowance is used here even when repeat_reserve() returns
  // less: put the difference into cold Resident, never another request
  // for first-demand space.
  static constexpr size_t deferred_first(size_t hard, size_t covered,
                                         uint64_t window, size_t region) {
    if (!region || covered >= hard) return 0;
    const uint64_t limit = window / region;
    if (limit <= covered) return 0;
    return limit < hard ? static_cast<size_t>(limit) - covered : hard - covered;
  }

  static constexpr bool admit(Hint hint, size_t reserved, size_t hard,
                              size_t demand_floor = 0) {
    return reserved < hard && (hint == Hint::Repeat ||
           (hint == Hint::First && reserved < demand_floor));
  }
};

class FarObjectEntry {
 private:
  mutable std::atomic<EntryStateBits> state;
  uint32_t local_addr_low;
  uint32_t remote_addr_low;
  uint16_t local_addr_high;
  uint16_t remote_addr_high;
  // A deallocator can help poll a CQ while its owner publishes a new
  // client under the move lock. This is a polling hint, not ownership.
  std::atomic<uint8_t> client_idx{0};
  enum PlacementFlag : uint8_t {
    ResidentLocal = 1u << 0,
    RemoteBackupReserved = 1u << 1,
    // Recovery owns bit 2.  Design-2 dirty evidence uses bits 3-7;
    // keeping all of these in one byte preserves resident snapshots.
    Recomputable = 1u << 2,
    SimpleDirtyScoreMask = 0x0fu << 3,
    SimpleDirtyScoreKnown = 1u << 7,
  };
  std::atomic<uint8_t> placement_flags{0};
  // Heat is a routing hint, not placement identity.  Keep it in the one-byte
  // alignment gap so Recovery's placement bit 2 remains Recomputable.
  enum RoutingFlag : uint8_t {
    SimpleHeatHot = 1u << 0,
    RecomputeRecipeBound = 1u << 1,
    // Moves with the routing byte and resets with the logical object.
    RemoteDemandSeen = 1u << 2,
  };
  std::atomic<uint8_t> routing_flags_{0};
  // Use the spare byte before logical_owner_id_. The move path
  // initializes the destination before publishing its state.
  std::atomic<uint8_t> size_high_{0};
  uint32_t logical_owner_id_{0};
  uint32_t resident_group_id_{0};
  std::atomic<uint8_t> six_pending_evict_{0};
  bool six_remote_committed_{false};
  std::atomic<uint16_t> object_trace_slot_{0};
  // Zero means unsampled; the stable handle follows the logical object
  // across entries.
  // When inputs is null, arg may hold a retired EC address plus one.
  // It confers no ownership. Real binding, move, reset and free already
  // replace, transfer or clear the entire pair.
  recompute::Binding recompute_binding_{};

  bool can_use_ec_hint_locked(EntryStateBits held) const {
    // A relocating accessor pins the source before copying the binding.
    // Reject a pin or BUSY before reading either non-atomic binding field.
    return held.invalid && !held.ref_cnt && !held.ec_write_pending &&
           (held.state == LOCAL || held.state == MARKED ||
            held.state == FETCHING) &&
           !has_recompute_recipe() && !is_recomputable() &&
           remote_invalid() && !has_remote_backup_reservation() &&
           recompute_binding_.inputs == nullptr;
  }

  static constexpr uint64_t MASK_HIGH = ((1ULL << 16) - 1) << 32;
  static constexpr uint64_t MASK_LOW = (1ULL << 32) - 1;
  static constexpr uint32_t OFFS_LOW = 32;

 public:
  FarObjectEntry() noexcept : recompute_binding_{} { set_free(); }

  ~FarObjectEntry() {
    release_recompute_recipe();
    detail::EntrySixBindingStore::erase(this);
    reset_frequency_profile();
  }

  FarObjectEntry(const FarObjectEntry &) = delete;
  FarObjectEntry &operator=(const FarObjectEntry &) = delete;

  // One routing hint in an existing flag byte, not an object access counter.
  // Written under eviction move-lock; safe to read before the fetch CAS.
  bool simple_heat_hot() const {
    return (routing_flags_.load(std::memory_order_relaxed) & SimpleHeatHot) !=
           0;
  }
  void set_simple_heat_hot(bool hot) {
    update_routing_flag(SimpleHeatHot, hot);
  }

  DemandRefetch::Hint remote_demand_hint(bool track) const {
    using Hint = DemandRefetch::Hint;
    if (!track) return Hint::Ignore;
    const auto flags = routing_flags_.load(std::memory_order_relaxed);
    return flags & RemoteDemandSeen ? Hint::Repeat : Hint::First;
  }

  // A hint, never an ownership token. Only the winner of a demand
  // REMOTE -> FETCHING transition records a first observation, after
  // publication and before posting the read. A racing hint is harmless.
  void record_remote_demand(DemandRefetch::Hint hint) {
    if (hint == DemandRefetch::Hint::First)
      routing_flags_.fetch_or(RemoteDemandSeen, std::memory_order_relaxed);
  }

  // The dirty dimension is a committed logical-eviction EWMA packed into
  // the spare placement-flag bits.  Zero is the Low prior: the first dirty
  // eviction reaches q=4 (still Low), without a first-eviction special case.
  static constexpr uint8_t SimpleDirtyLow = 0;
  static constexpr uint8_t SimpleDirtyMedium = 1;
  static constexpr uint8_t SimpleDirtyHigh = 2;
  static constexpr uint8_t SimpleDirtyUnknownQ = 0;
  static constexpr uint8_t SimpleDirtyScoreShift = 3;

  uint8_t simple_dirty_score_q() const {
    const uint8_t flags = placement_flags.load(std::memory_order_acquire);
    if ((flags & SimpleDirtyScoreKnown) == 0) return SimpleDirtyUnknownQ;
    return static_cast<uint8_t>((flags & SimpleDirtyScoreMask) >>
                                SimpleDirtyScoreShift);
  }

  bool simple_dirty_score_known() const {
    return (placement_flags.load(std::memory_order_acquire) &
            SimpleDirtyScoreKnown) != 0;
  }

  static constexpr uint8_t simple_dirty_class_for_q(uint8_t q) {
    if (q <= 4) return SimpleDirtyLow;
    if (q >= 11) return SimpleDirtyHigh;
    return SimpleDirtyMedium;
  }

  uint8_t simple_dirty_class() const {
    // Unknown scores use the same Low prior as the first EWMA update.
    // Keep the known bit clear until an eviction actually commits.
    return simple_dirty_class_for_q(simple_dirty_score_q());
  }

  // Record exactly one committed logical eviction.  This deliberately
  // updates only the dirty score; heat, resident, and backup flag bits are
  // preserved by the atomic read/modify/write.
  void note_simple_dirty_eviction(bool dirty) {
    uint8_t current = placement_flags.load(std::memory_order_relaxed);
    for (;;) {
      const uint8_t q =
          (current & SimpleDirtyScoreKnown) == 0
              ? SimpleDirtyUnknownQ
              : static_cast<uint8_t>((current & SimpleDirtyScoreMask) >>
                                     SimpleDirtyScoreShift);
      const uint8_t next_q =
          static_cast<uint8_t>((3u * q + (dirty ? 15u : 0u) + 2u) / 4u);
      const uint8_t desired = static_cast<uint8_t>(
          (current & static_cast<uint8_t>(
                         ~(SimpleDirtyScoreMask | SimpleDirtyScoreKnown))) |
          static_cast<uint8_t>(next_q << SimpleDirtyScoreShift) |
          SimpleDirtyScoreKnown);
      if (placement_flags.compare_exchange_weak(current, desired,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed))
        return;
    }
  }
  uint16_t object_trace_slot() const {
    return object_trace_slot_.load(std::memory_order_relaxed);
  }
  void set_object_trace_slot(uint16_t slot) {
    object_trace_slot_.store(slot, std::memory_order_relaxed);
  }
  // Compatibility reference for the legacy fixed-six registry.  The
  // semantic-six path does not call this method and therefore never creates
  // the sidecar or takes its shard mutex.
  auto &six_binding() { return detail::EntrySixBindingStore::binding(this); }
  allocator::six_group::Record *six_record() const {
    return detail::EntrySixBindingStore::load(this);
  }
  void set_six_pending_evict(bool dirty) {
    six_pending_evict_.store(dirty ? 2 : 1, std::memory_order_release);
  }
  uint8_t take_six_pending_evict() {
    return six_pending_evict_.exchange(0, std::memory_order_acq_rel);
  }
  bool six_first_remote_commit() {
    const bool first = !six_remote_committed_;
    six_remote_committed_ = true;
    return first;
  }
  // Entry relocation changes no physical object or Region occupancy.
  void take_six_metadata_from(FarObjectEntry &other) {
    // The sidecar is keyed by Entry address; move the non-owning Record
    // pointer before the source address is recycled.
    auto *binding = detail::EntrySixBindingStore::exchange(&other, nullptr);
    detail::EntrySixBindingStore::erase(this);
    if (binding != nullptr) detail::EntrySixBindingStore::store(this, binding);
    // Accessor relocation uses this routine as the common metadata move;
    // heat must follow the logical object even though it no longer shares
    // the Recovery placement byte.
    routing_flags_.store(other.routing_flags_.exchange(0),
                         std::memory_order_release);
    six_pending_evict_.store(other.six_pending_evict_.exchange(0),
                             std::memory_order_release);
    six_remote_committed_ = other.six_remote_committed_;
    other.six_remote_committed_ = false;
    object_trace_slot_.store(other.object_trace_slot_.exchange(0),
                             std::memory_order_release);
  }
  static constexpr uint64_t RemoteAddrInvalid48 = (1ULL << 48) - 1;
  static constexpr uint32_t FrequencyCounterMax =
      std::numeric_limits<uint32_t>::max();

  // tell poller which client to poll from
  inline uint8_t get_client_idx() const {
    return client_idx.load(std::memory_order_relaxed);
  }

  inline void set_client_idx(uint8_t idx) {
    client_idx.store(idx, std::memory_order_relaxed);
  }

  inline void *local_addr() const {
    return reinterpret_cast<void *>(((uint64_t)(local_addr_high) << 32) |
                                    local_addr_low);
  }

  void set_local_addr(void *p) {
    uint64_t local_addr = reinterpret_cast<uint64_t>(p);
    local_addr_low = local_addr & MASK_LOW;
    local_addr_high = local_addr >> OFFS_LOW;
  }

  inline size_t remote_addr() const {
    return (((uint64_t)remote_addr_high) << 32) | remote_addr_low;
  }

  inline bool remote_invalid() const {
    return remote_addr() == RemoteAddrInvalid48;
  }

  inline bool has_remote() const { return !remote_invalid(); }

  void set_remote_addr(size_t remote_addr) {
    remote_addr_low = remote_addr & MASK_LOW;
    remote_addr_high = remote_addr >> OFFS_LOW;
  }

  void set_remote_invalid() {
    set_remote_addr(RemoteAddrInvalid48);
    six_remote_committed_ = false;
  }

  bool is_resident_local() const {
    return (placement_flags.load(std::memory_order_acquire) & ResidentLocal) !=
           0;
  }

  bool has_remote_backup_reservation() const {
    return (placement_flags.load(std::memory_order_acquire) &
            RemoteBackupReserved) != 0;
  }

  void set_resident_local(bool resident) {
    update_placement_flag(ResidentLocal, resident);
  }

  void set_remote_backup_reservation(bool reserved) {
    update_placement_flag(RemoteBackupReserved, reserved);
  }

  bool is_recomputable() const {
    return (placement_flags.load(std::memory_order_acquire) & Recomputable) !=
           0;
  }

  // This atomic hint is safe to inspect without the move lock. The binding
  // itself remains entry-owned plain storage and may only be read or changed
  // while invalid=1 is held.
  bool has_recompute_recipe() const {
    return (routing_flags_.load(std::memory_order_acquire) &
            RecomputeRecipeBound) != 0;
  }

  // With invalid=1 held, route an input-mutation protection write through the
  // ordinary EC candidate path while retaining the recipe until the EC commit
  // is visible. Recovery still uses RecomputeRecipeBound during this window.
  void mark_recompute_recipe_protection_locked() noexcept {
    assert(load_state(std::memory_order_relaxed).invalid);
    assert(has_recompute_recipe());
    update_placement_flag(Recomputable, false);
  }

  // Caller must hold invalid=1. The returned reference is transferred to the
  // caller, which releases it after publishing the unlocked entry state.
  recompute::InputState *detach_recompute_recipe_locked() noexcept {
    const auto current = load_state(std::memory_order_relaxed);
    assert(current.invalid);
    if (current.state != LOCAL && current.state != PINNED &&
        current.state != MARKED) {
      return nullptr;
    }
    recompute::InputState *input_state = recompute_binding_.inputs;
    if (input_state == nullptr) return nullptr;
    recompute_binding_ = {};
    update_routing_flag(RecomputeRecipeBound, false);
    update_placement_flag(Recomputable, false);
    return input_state;
  }

  // Input mutation may detach only after a committed EC backing is verified.
  // This variant deliberately accepts REMOTE; the caller validates that the
  // remote address belongs to the active EC layout while holding invalid=1.
  recompute::InputState *detach_recompute_recipe_remote_locked() noexcept {
    const auto current = load_state(std::memory_order_relaxed);
    assert(current.invalid);
    if (current.state != REMOTE) return nullptr;
    recompute::InputState *input_state = recompute_binding_.inputs;
    if (input_state == nullptr) return nullptr;
    recompute_binding_ = {};
    update_routing_flag(RecomputeRecipeBound, false);
    update_placement_flag(Recomputable, false);
    return input_state;
  }

  recompute::Binding recompute_binding() const {
    return recompute_binding_.inputs ? recompute_binding_ : recompute::Binding{};
  }

  // The caller holds the entry's existing invalid lock. A hint may be
  // dropped at any time; only a fresh reservation can authorize a write.
  bool remember_retired_ec_hint_locked(EntryStateBits held, uint64_t addr) {
    // Only an evictable object can make near-term use of its old slot.
    // A Resident fetch invalidates its backing just as before, but makes
    // the vacancy visible to ordinary 2PC reuse immediately. A later
    // demotion is still free to acquire any valid reservation.
    if (addr >= RemoteAddrInvalid48 || is_resident_local() ||
        !can_use_ec_hint_locked(held))
      return false;
    recompute_binding_.arg = addr + 1;
    return true;
  }

  uint64_t take_retired_ec_hint_locked(EntryStateBits held) {
    if (held.state != MARKED || !can_use_ec_hint_locked(held))
      return RemoteAddrInvalid48;
    const uint64_t encoded = recompute_binding_.arg;
    recompute_binding_.arg = 0;
    return encoded ? encoded - 1 : RemoteAddrInvalid48;
  }

  // Bind one immutable input set and callback before the entry has acquired
  // its first remote address. The entry invalid bit is the existing per-entry
  // move lock used to serialize this publication with eviction/moves.
  template <typename Callback>
  bool try_bind_recompute_recipe(const recompute::Inputs &inputs,
                                 Callback callback, uint64_t arg) {
    if (!inputs.valid() || callback == nullptr) return false;
    auto *input_state = inputs.input_state()->plan_for(callback);
    if (!input_state) return false;
    auto current = load_state();
    for (;;) {
      if (current.invalid) return false;
      if (current.state != LOCAL && current.state != MARKED &&
          current.state != PINNED) {
        return false;
      }

      auto locked = current;
      locked.invalid = 1;
      if (!cas_state_weak(current, locked)) continue;

      bool accepted = false;
      if (remote_invalid() && !has_recompute_recipe()) {
        input_state->retain();
        recompute_binding_ = {input_state, arg};
        update_routing_flag(RecomputeRecipeBound, true);
        set_recomputable();
        accepted = true;
      }

      auto unlocked = locked;
      unlocked.invalid = 0;
      if (accepted && unlocked.state == MARKED) {
        unlocked.state = LOCAL;
        unlocked.inc_hotness();
      }
      const bool restored = cas_state_strong(locked, unlocked);
      assert(restored);
      (void)restored;
      return accepted;
    }
  }

  // Drop the entry's intrusive InputState reference. The placement flag is
  // intentionally left alone: reset/free clear flags as a separate step.
  void release_recompute_recipe() noexcept {
    recompute::InputState *input_state = recompute_binding_.inputs;
    recompute_binding_ = {};
    if (input_state != nullptr) {
      update_routing_flag(RecomputeRecipeBound, false);
      input_state->release();
    }
  }

  void clear_recompute_metadata() noexcept {
    release_recompute_recipe();
    update_placement_flag(Recomputable, false);
  }

  // Move both the recipe reference and Recovery's placement bit. The
  // reference is transferred, rather than retained/released, before the
  // source entry is cleared by an accessor move/free path.
  void take_recompute_recipe_from(FarObjectEntry &source) noexcept {
    if (this == &source) return;
    release_recompute_recipe();
    recompute::InputState *source_inputs = source.recompute_binding_.inputs;
    recompute_binding_ = source.recompute_binding_;
    source.recompute_binding_ = {};
    if (source_inputs != nullptr) {
      update_routing_flag(RecomputeRecipeBound, true);
      source.update_routing_flag(RecomputeRecipeBound, false);
    }
    const bool source_recomputable = source.is_recomputable();
    update_placement_flag(Recomputable, source_recomputable);
    source.update_placement_flag(Recomputable, false);
  }

  // Publication is serialized by ConcurrentArrayCache's recovery entry
  // operation. Recovery reserves placement_flags bit 2 for this identity.
  void set_recomputable() { update_placement_flag(Recomputable, true); }

  bool try_mark_recomputable_before_eviction(bool *newly_marked = nullptr) {
    if (newly_marked != nullptr) *newly_marked = false;
    auto current = load_state();
    for (;;) {
      if (current.state == FREE || current.state == BUSY) return false;
      if (is_recomputable()) return true;
      if (current.invalid ||
          (current.state != LOCAL && current.state != MARKED &&
           current.state != PINNED)) {
        return false;
      }
      auto locked = current;
      locked.invalid = 1;
      if (!cas_state_weak(current, locked)) continue;
      const bool accepted = remote_invalid();
      if (accepted) set_recomputable();
      auto unlocked = locked;
      unlocked.invalid = 0;
      if (accepted && unlocked.state == MARKED) {
        unlocked.state = LOCAL;
        unlocked.inc_hotness();
      }
      const bool restored = cas_state_strong(locked, unlocked);
      assert(restored);
      (void)restored;
      if (newly_marked != nullptr) *newly_marked = accepted;
      return accepted;
    }
  }

  uint8_t load_placement_flags() const {
    return placement_flags.load(std::memory_order_acquire);
  }

  void store_placement_flags(uint8_t flags) {
    placement_flags.store(flags, std::memory_order_release);
  }

  uint32_t logical_owner_id() const { return logical_owner_id_; }

  void set_logical_owner_id(uint32_t owner_id) { logical_owner_id_ = owner_id; }
  uint32_t resident_group_id() const { return resident_group_id_; }
  void set_resident_group_id(uint32_t group_id) {
    resident_group_id_ = group_id;
  }

 private:
  void update_placement_flag(uint8_t flag, bool enabled) {
    uint8_t current = placement_flags.load(std::memory_order_relaxed);
    uint8_t desired;
    do {
      desired = enabled ? static_cast<uint8_t>(current | flag)
                        : static_cast<uint8_t>(current & ~flag);
    } while (!placement_flags.compare_exchange_weak(current, desired,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_relaxed));
  }

  void update_routing_flag(uint8_t flag, bool enabled) {
    uint8_t current = routing_flags_.load(std::memory_order_relaxed);
    uint8_t desired;
    do {
      desired = enabled ? static_cast<uint8_t>(current | flag)
                        : static_cast<uint8_t>(current & ~flag);
    } while (!routing_flags_.compare_exchange_weak(current, desired,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed));
  }

 public:
  void set_pinned(bool pinned = false) {
    EntryStateBits old_state = load_state();
    EntryStateBits new_state = old_state;
    new_state.state = pinned ? PINNED : LOCAL;
    while (!cas_state_weak(old_state, new_state)) {
      old_state = load_state();
      new_state = old_state;
      new_state.state = pinned ? PINNED : LOCAL;
    }
  }

  bool is_pinned() const { return load_state().state == PINNED; }

  uint32_t load_window_frequency(
      std::memory_order order = std::memory_order::relaxed) const {
    (void)order;
    return detail::EntryFrequencyStore::load_window(this);
  }

  uint32_t load_ema_frequency(
      std::memory_order order = std::memory_order::relaxed) const {
    (void)order;
    return detail::EntryFrequencyStore::load_ema(this);
  }

  uint32_t load_published_window_frequency(
      std::memory_order order = std::memory_order::relaxed) const {
    (void)order;
    return detail::EntryFrequencyStore::load_published_window(this);
  }

  uint32_t load_published_ema_frequency(
      std::memory_order order = std::memory_order::relaxed) const {
    (void)order;
    return detail::EntryFrequencyStore::load_published_ema(this);
  }

  void add_window_frequency(uint32_t delta) const {
    detail::EntryFrequencyStore::add_window(this, delta);
  }

  bool try_add_window_frequency(uint32_t delta) const {
    return detail::EntryFrequencyStore::try_add_window(this, delta);
  }

  uint32_t consume_window_frequency() const {
    return detail::EntryFrequencyStore::consume_window(this);
  }

  void update_ema_frequency(uint32_t observed_frequency,
                            size_t ema_decay_shift) const {
    detail::EntryFrequencyStore::update_ema(
        this, observed_frequency, static_cast<uint32_t>(ema_decay_shift));
  }

  void publish_frequency_profile(uint32_t window, uint32_t ema) const {
    detail::EntryFrequencyStore::publish(this, window, ema);
  }

  void copy_frequency_profile_from(const FarObjectEntry &other) {
    detail::EntryFrequencyStore::copy(&other, this);
  }

  void reset_frequency_profile() { detail::EntryFrequencyStore::erase(this); }

 public:
  EntryStateBits load_state(
      std::memory_order order = std::memory_order::seq_cst) const {
    return state.load(order);
  }

  // A synchronous hit can leave even a heavily reused object one
  // sweep away from eviction. Refresh only that last chance, once. Never
  // upgrade a stale snapshot or interfere with a move, pin or publication.
  void refresh_demand_hotness(EntryStateBits snapshot) const {
    if (snapshot.hotness != EntryStateBits::INITIAL_HOTNESS ||
        snapshot.state != LOCAL || snapshot.invalid ||
        snapshot.ec_write_pending || snapshot.ref_cnt || is_resident_local())
      return;
    auto refreshed = snapshot;
    refreshed.inc_hotness();
    state.compare_exchange_strong(snapshot, refreshed, std::memory_order_relaxed);
  }

  // A successful move CAS must use the fresh snapshot. Checking just the
  // state or ref count would miss a rescued writer or wait on normal pins.
  template <class Progress>
  EntryStateBits wait_for_ec_publication(Progress progress) const {
    auto bits = load_state(std::memory_order_acquire);
    while (bits.ec_write_pending) {
      progress();
      bits = load_state(std::memory_order_acquire);
    }
    return bits;
  }

  size_t size_bytes(EntryStateBits bits) const {
    return (static_cast<size_t>(size_high_.load(std::memory_order_relaxed))
            << 16) | bits.size_low;
  }

  size_t size_bytes(std::memory_order order = std::memory_order_seq_cst) const {
    return size_bytes(load_state(order));
  }

  void set_moved_state(EntryStateBits bits, const FarObjectEntry &source) {
    size_high_.store(source.size_high_.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
    state.store(bits);
  }

  void set_state(EntryStateBits bits) { state.store(bits); }

  bool cas_state_weak(EntryStateBits &expected, EntryStateBits desired) {
    return state.compare_exchange_weak(expected, desired);
  }

  bool cas_state_strong(EntryStateBits &expected, EntryStateBits desired) {
    return state.compare_exchange_strong(expected, desired);
  }

  // A failed CAS can observe a move lock or a new writer. Never feed its
  // replacement snapshot into another FREE transition without revalidation.
  // Pass the original snapshot by value so only the winner can free storage.
  bool try_publish_free(EntryStateBits observed) {
    if (observed.invalid || observed.ref_cnt || observed.ec_write_pending)
      return false;
    if (observed.state != LOCAL && observed.state != MARKED &&
        observed.state != PINNED && observed.state != REMOTE)
      return false;
    auto freed = observed;
    freed.state = FREE;
    return cas_state_strong(observed, freed);
  }

  bool is_local() const { return state.load().state <= EVICTING; }

  template <bool Lite>
  void reset(void *local_ptr, size_t remote_ptr, size_t size,
             bool dirty = false, bool resident_local = false,
             uint32_t logical_owner_id = 0, uint32_t resident_group_id = 0) {
    if (size > FarObject::kMaxSize) [[unlikely]]
      throw std::length_error("far object entry size exceeds token capacity");
    release_recompute_recipe();
    size_high_.store(static_cast<uint8_t>(size >> 16),
                     std::memory_order_relaxed);
    EntryStateBits reset_state = {
        .invalid = 0,
        .dirty = dirty ? 1u : 0u,
        .state = LOCAL,
        .hotness = EntryStateBits::INITIAL_HOTNESS,
        .ref_cnt = Lite ? 0 : 1,
        .size_low = static_cast<uint16_t>(size),
    };
    placement_flags.store(resident_local ? ResidentLocal : 0,
                          std::memory_order_release);
    routing_flags_.store(0, std::memory_order_release);
    logical_owner_id_ = logical_owner_id;
    resident_group_id_ = resident_group_id;
    detail::EntrySixBindingStore::erase(this);
    six_pending_evict_.store(0, std::memory_order_relaxed);
    six_remote_committed_ = false;
    state.store(reset_state, std::memory_order::relaxed);
    object_trace_slot_.store(0, std::memory_order_relaxed);
    set_local_addr(local_ptr);
    set_remote_addr(remote_ptr);
    reset_frequency_profile();
    detail::EntryFrequencyStore::register_entry(this);
  }

  void set_free() {
    release_recompute_recipe();
    EntryStateBits free_state = {
        .invalid = 0,
        .dirty = 0,
        .state = FREE,
        .hotness = 0,
        .ref_cnt = 0,
        .size_low = 0,
    };
    state.store(free_state);
    size_high_.store(0, std::memory_order_relaxed);
    placement_flags.store(0, std::memory_order_release);
    routing_flags_.store(0, std::memory_order_release);
    logical_owner_id_ = 0;
    resident_group_id_ = 0;
    assert(detail::EntrySixBindingStore::load(this) == nullptr);
    detail::EntrySixBindingStore::erase(this);
    six_pending_evict_.store(0, std::memory_order_relaxed);
    set_local_addr(nullptr);
    object_trace_slot_.store(0, std::memory_order_relaxed);
    set_remote_invalid();
    reset_frequency_profile();
  }

  void pin() {
    auto old_state = load_state();
    assert(old_state.state != MARKED);
    assert(old_state.state != EVICTING);
    assert(old_state.state != REMOTE);
  retry:
    auto new_state = old_state;
    new_state.inc_ref_cnt();
    if (new_state.state == MARKED || new_state.state == EVICTING) {
      new_state.state = LOCAL;
    }
    if (!cas_state_weak(old_state, new_state)) goto retry;
  }

  void unpin() {
    auto old_state = load_state();
    assert(old_state.state != MARKED);
    assert(old_state.state != EVICTING);
    assert(old_state.state != REMOTE);
  retry:
    if (old_state.ref_cnt == 0) {
      return;
    }
    auto new_state = old_state;
    new_state.dec_ref_cnt();
    if (!cas_state_weak(old_state, new_state)) goto retry;
  }

  void mark_dirty() {
    EntryStateBits old_state = load_state();
    if (old_state.dirty) return;
    EntryStateBits new_state;
    do {
      new_state = old_state;
      new_state.dirty = 1;
    } while (!cas_state_weak(old_state, new_state));
  }

  friend class ConcurrentArrayCache;
};

// Recovery's ABI-critical Entry remains 48B: the legacy six binding is lazy
// sidecar state, while D2's routing/pending/trace metadata occupies the
// otherwise unused bytes before the 16B recompute Binding.
static_assert(sizeof(FarObjectEntry) == 48);
static_assert(alignof(FarObjectEntry) >= (1u << FarObject::kAlignmentShift));

class DereferenceScope;

}  // namespace cache

}  // namespace starfish
