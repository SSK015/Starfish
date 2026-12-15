#pragma once

#include "ft/ec/ec_geometry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <ostream>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace starfish::cache::design2::temporary_replica {

using Alias = std::uint64_t;
using GroupId = std::uint64_t;
using DomainId = std::uint32_t;
using RegionKey = std::uintptr_t;
using Clock = std::chrono::steady_clock;
inline constexpr std::size_t kTotalCopies =
    ::starfish::ec_geometry::kParity + 1;
// Preserve the former public name for existing tests and integrations.
inline constexpr std::size_t kTotalCopiesForEc42 = kTotalCopies;
inline constexpr std::size_t kMaxCandidateScan = 64;
inline constexpr Alias kAliasTag = Alias{1} << 47;
inline constexpr Alias kAliasAddressMask = (Alias{1} << 48) - 1;
inline constexpr Alias kMaxAliasId = kAliasTag - 2;
inline constexpr Alias kInvalidAlias = 0;
inline constexpr std::uint64_t kInvalidAddress =
    std::numeric_limits<std::uint64_t>::max();

enum class Kind : std::uint8_t {
  Replicated = 0,
  ErasureCoded = 1,
  Retired = 2,
};

struct ReplicaCopy {
  DomainId domain = 0;
  std::uint64_t address = kInvalidAddress;
  friend constexpr bool operator==(const ReplicaCopy &,
                                   const ReplicaCopy &) = default;
};
using CopyList = std::array<ReplicaCopy, kTotalCopies>;
using Cleanup = std::function<void(GroupId, const CopyList &)>;
using EcCleanup = std::function<void(std::uint64_t)>;

constexpr bool is_alias_reserved_range(std::uint64_t address) noexcept {
  return (address & ~kAliasAddressMask) == 0 &&
         (address & kAliasTag) != 0;
}

constexpr bool is_alias(std::uint64_t address) noexcept {
  return is_alias_reserved_range(address) && address != kAliasTag &&
         address != kAliasAddressMask;
}

// The runtime callback checks endpoint health and performs one read attempt.
template <class Read>
bool read_any_replica(const CopyList &copies, Read &&read) {
  for (const auto &copy : copies)
    if (std::invoke(read, copy)) return true;
  return false;
}

// Keep newly written repair slots provisional until publication. A target
// can itself fail between two iterations of the same repair. Replacing that
// target must release its uncommitted slot, never a reader's original slot.
template <class SlotPool>
class PendingRepair {
 public:
  PendingRepair(SlotPool &pool, const CopyList &original)
      : pool_(pool), copies_(original) {}
  PendingRepair(const PendingRepair &) = delete;
  PendingRepair &operator=(const PendingRepair &) = delete;
  ~PendingRepair() {
    for (std::size_t i = 0; i < copies_.size(); ++i)
      if (pending_[i]) pool_.release(copies_[i].address);
  }

  const CopyList &copies() const noexcept { return copies_; }
  void replace(std::size_t index, ReplicaCopy copy) {
    if (pending_[index]) pool_.release(copies_[index].address);
    copies_[index] = copy;
    pending_[index] = true;
  }
  void published() noexcept { pending_.fill(false); }

 private:
  SlotPool &pool_;
  CopyList copies_;
  std::array<bool, kTotalCopies> pending_{};
};

struct BudgetSnapshot {
  std::uint64_t memory_limit_bytes = 0;
  std::uint64_t memory_used_bytes = 0;
  // Limit fields are effective capacities for the rolling window. The
  // *_per_sec fields retain the configured rates.
  std::uint64_t bandwidth_limit_bytes = 0;
  std::uint64_t bandwidth_used_bytes = 0;
  std::uint64_t bandwidth_limit_bytes_per_sec = 0;
  std::uint64_t bandwidth_inflight_bytes = 0;
  std::uint64_t message_limit = 0;
  std::uint64_t messages_used = 0;
  std::uint64_t messages_inflight = 0;
  std::uint64_t message_limit_per_sec = 0;
  std::uint64_t peak_memory_used_bytes = 0;
  std::uint64_t peak_bandwidth_used_bytes = 0;
  std::uint64_t peak_messages_used = 0;
  std::chrono::milliseconds rolling_window{0};

  std::uint64_t memory_free_bytes() const noexcept {
    return memory_limit_bytes - std::min(memory_limit_bytes, memory_used_bytes);
  }
  std::uint64_t bandwidth_free_bytes() const noexcept {
    return bandwidth_limit_bytes -
           std::min(bandwidth_limit_bytes, bandwidth_used_bytes);
  }
  std::uint64_t messages_free() const noexcept {
    return message_limit - std::min(message_limit, messages_used);
  }
};

class Directory {
 private:
  struct BandwidthEvent {
    std::uint64_t id = 0;
    std::uint64_t bytes = 0;
    std::uint64_t messages = 0;
    bool transfer_started = false;
    Clock::time_point finished{};
  };

  struct BudgetState {
    BudgetState(std::uint64_t memory_limit,
                std::uint64_t bandwidth_limit_per_sec,
                std::uint64_t message_limit_per_sec,
                std::chrono::milliseconds window)
        : memory_limit_bytes(memory_limit),
          bandwidth_limit_bytes_per_sec(bandwidth_limit_per_sec),
          message_limit_per_sec(message_limit_per_sec),
          rolling_window(window),
          bandwidth_window_limit_bytes(window_capacity(
              bandwidth_limit_per_sec, window)),
          message_window_limit(window_capacity(message_limit_per_sec, window)) {
      publish_slack_locked();
    }

    static std::uint64_t window_capacity(
        std::uint64_t per_sec, std::chrono::milliseconds window) noexcept {
      if (per_sec == 0 || window <= std::chrono::milliseconds::zero()) return 0;
      const auto millis = static_cast<std::uint64_t>(window.count());
      if (per_sec > std::numeric_limits<std::uint64_t>::max() / millis)
        return std::numeric_limits<std::uint64_t>::max();
      const auto scaled = per_sec * millis;
      const auto capacity = scaled / 1000 + (scaled % 1000 != 0);
      return std::max<std::uint64_t>(capacity, 1);
    }

    static constexpr std::uint64_t half_capacity(std::uint64_t capacity) {
      return capacity / 2 + capacity % 2;
    }

    // The common probe asks for one complete set of copies. Expiration
    // can only improve an already sufficient window, and it cannot free
    // memory. Only rate-limited answers need to inspect the clock. A hint
    // never grants a credit: reserve() still rechecks all quotas together.
    enum class Slack : std::uint8_t { Available, MemoryTight, CheckWindow };
    void publish_slack_locked() noexcept {
      auto next = Slack::CheckWindow;
      if (memory_used_bytes > memory_limit_bytes / 2) {
        next = Slack::MemoryTight;
      } else if (bandwidth_used_bytes <= bandwidth_window_limit_bytes / 2 &&
                 messages_used <= message_window_limit &&
                 message_window_limit - messages_used >= kTotalCopies) {
        next = Slack::Available;
      }
      if (slack.load(std::memory_order_relaxed) != next)
        slack.store(next, std::memory_order_release);
    }

    void prune_locked(Clock::time_point now) {
      const auto before = rolling_events.size();
      while (!rolling_events.empty() && now >= rolling_events.front().finished &&
             now - rolling_events.front().finished >= rolling_window) {
        bandwidth_used_bytes -= rolling_events.front().bytes;
        messages_used -= rolling_events.front().messages;
        rolling_events.pop_front();
      }
      if (rolling_events.size() != before) publish_slack_locked();
    }

    void update_peaks_locked() {
      peak_memory_used_bytes = std::max(peak_memory_used_bytes,
                                       memory_used_bytes);
      peak_bandwidth_used_bytes = std::max(peak_bandwidth_used_bytes,
                                           bandwidth_used_bytes);
      peak_messages_used = std::max(peak_messages_used, messages_used);
    }

    bool reserve(std::uint64_t memory_bytes, std::uint64_t bandwidth_bytes,
                 std::uint64_t messages, Clock::time_point now,
                 std::uint64_t *event_id_out, bool require_rep_slack,
                 bool maintenance_traffic) {
      if (!event_id_out || bandwidth_bytes == 0 || messages == 0) return false;
      std::lock_guard lock(mutex);
      prune_locked(now);
      if ((maintenance_active != 0) != maintenance_traffic) return false;

      const auto memory_free =
          memory_limit_bytes - std::min(memory_limit_bytes, memory_used_bytes);
      const auto bandwidth_free =
          bandwidth_window_limit_bytes -
          std::min(bandwidth_window_limit_bytes, bandwidth_used_bytes);
      const auto message_free =
          message_window_limit -
          std::min(message_window_limit, messages_used);
      if (require_rep_slack &&
          (memory_free < half_capacity(memory_limit_bytes) ||
           bandwidth_free < half_capacity(bandwidth_window_limit_bytes)))
        return false;
      if (memory_bytes > memory_free || bandwidth_bytes > bandwidth_free ||
          messages > message_free)
        return false;

      const auto id = next_event_id++;
      if (id == 0) return false;
      try {
        pending_events.push_back({id, bandwidth_bytes, messages, false, {}});
        const auto event = std::prev(pending_events.end());
        if (!pending_index.emplace(id, event).second) {
          pending_events.erase(event);
          return false;
        }
      } catch (...) {
        if (!pending_events.empty() && pending_events.back().id == id)
          pending_events.pop_back();
        return false;
      }
      memory_used_bytes += memory_bytes;
      bandwidth_used_bytes += bandwidth_bytes;
      messages_used += messages;
      bandwidth_inflight_bytes += bandwidth_bytes;
      messages_inflight += messages;
      update_peaks_locked();
      publish_slack_locked();
      *event_id_out = id;
      return true;
    }

    bool begin_maintenance() {
      std::lock_guard lock(mutex);
      if (maintenance_active == std::numeric_limits<std::size_t>::max())
        return false;
      if (++maintenance_active == 1)
        paused.store(true, std::memory_order_release);
      return true;
    }

    void end_maintenance() noexcept {
      std::lock_guard lock(mutex);
      if (maintenance_active && --maintenance_active == 0)
        paused.store(false, std::memory_order_release);
    }

    bool mark_started(std::uint64_t id) {
      std::lock_guard lock(mutex);
      const auto it = pending_index.find(id);
      if (it == pending_index.end() || it->second->transfer_started)
        return false;
      it->second->transfer_started = true;
      return true;
    }

    void cancel_unsubmitted(std::uint64_t id) noexcept {
      std::lock_guard lock(mutex);
      const auto it = pending_index.find(id);
      if (it == pending_index.end() || it->second->transfer_started) return;
      const auto bytes = it->second->bytes;
      const auto messages = it->second->messages;
      bandwidth_used_bytes -= std::min(bandwidth_used_bytes, bytes);
      messages_used -= std::min(messages_used, messages);
      bandwidth_inflight_bytes -=
          std::min(bandwidth_inflight_bytes, bytes);
      messages_inflight -= std::min(messages_inflight, messages);
      pending_events.erase(it->second);
      pending_index.erase(it);
      publish_slack_locked();
    }

    bool finish_transfer(std::uint64_t id, bool require_started,
                         std::uint64_t actual_bytes,
                         std::uint64_t actual_messages) noexcept {
      std::lock_guard lock(mutex);
      const auto it = pending_index.find(id);
      if (it == pending_index.end() ||
          (require_started && !it->second->transfer_started) ||
          actual_bytes > it->second->bytes ||
          actual_messages > it->second->messages)
        return false;

      const auto reserved_bytes = it->second->bytes;
      const auto reserved_messages = it->second->messages;
      bandwidth_inflight_bytes -=
          std::min(bandwidth_inflight_bytes, reserved_bytes);
      messages_inflight -=
          std::min(messages_inflight, reserved_messages);
      bandwidth_used_bytes -= std::min(
          bandwidth_used_bytes, reserved_bytes - actual_bytes);
      messages_used -= std::min(
          messages_used, reserved_messages - actual_messages);
      publish_slack_locked();
      if (actual_bytes == 0 && actual_messages == 0) {
        pending_events.erase(it->second);
        pending_index.erase(it);
        return true;
      }
      it->second->bytes = actual_bytes;
      it->second->messages = actual_messages;
      it->second->finished = Clock::now();
      // The event node was reserved before I/O; splice cannot allocate.
      rolling_events.splice(rolling_events.end(), pending_events, it->second);
      pending_index.erase(it);
      return true;
    }

    void release_memory(std::uint64_t bytes) noexcept {
      std::lock_guard lock(mutex);
      memory_used_bytes -= std::min(memory_used_bytes, bytes);
      publish_slack_locked();
    }

    BudgetSnapshot snapshot(Clock::time_point now) {
      std::lock_guard lock(mutex);
      prune_locked(now);
      BudgetSnapshot result;
      result.memory_limit_bytes = memory_limit_bytes;
      result.memory_used_bytes = memory_used_bytes;
      result.bandwidth_limit_bytes = bandwidth_window_limit_bytes;
      result.bandwidth_used_bytes = bandwidth_used_bytes;
      result.bandwidth_limit_bytes_per_sec =
          bandwidth_limit_bytes_per_sec;
      result.bandwidth_inflight_bytes = bandwidth_inflight_bytes;
      result.message_limit = message_window_limit;
      result.messages_used = messages_used;
      result.messages_inflight = messages_inflight;
      result.message_limit_per_sec = message_limit_per_sec;
      result.peak_memory_used_bytes = peak_memory_used_bytes;
      result.peak_bandwidth_used_bytes = peak_bandwidth_used_bytes;
      result.peak_messages_used = peak_messages_used;
      result.rolling_window = rolling_window;
      return result;
    }

    const std::uint64_t memory_limit_bytes;
    const std::uint64_t bandwidth_limit_bytes_per_sec;
    const std::uint64_t message_limit_per_sec;
    const std::chrono::milliseconds rolling_window;
    const std::uint64_t bandwidth_window_limit_bytes;
    const std::uint64_t message_window_limit;
    std::mutex mutex;
    std::uint64_t memory_used_bytes = 0;
    std::uint64_t bandwidth_used_bytes = 0;
    std::uint64_t messages_used = 0;
    std::uint64_t bandwidth_inflight_bytes = 0;
    std::uint64_t messages_inflight = 0;
    std::uint64_t peak_memory_used_bytes = 0;
    std::uint64_t peak_bandwidth_used_bytes = 0;
    std::uint64_t peak_messages_used = 0;
    std::uint64_t next_event_id = 1;
    std::size_t maintenance_active = 0;
    std::list<BandwidthEvent> pending_events;
    std::unordered_map<std::uint64_t,
                       std::list<BandwidthEvent>::iterator> pending_index;
    std::list<BandwidthEvent> rolling_events;
    alignas(64) std::atomic<Slack> slack{Slack::CheckWindow};
    std::atomic<bool> paused{false};
  };

  struct MemoryCharge {
    MemoryCharge(std::shared_ptr<BudgetState> state, std::uint64_t bytes)
        : budget(std::move(state)), bytes(bytes) {}
    ~MemoryCharge() {
      if (budget) budget->release_memory(bytes);
    }
    std::shared_ptr<BudgetState> budget;
    std::uint64_t bytes;
  };

  // The common path owns all slots as one list. Only repair needs individual
  // owners: a reader of any retained generation may still use the survivors.
  struct SlotOwner {
    SlotOwner(GroupId group, const Cleanup &release)
        : group_id(group), cleanup(release) {}
    ~SlotOwner() {
      if (copy.address == kInvalidAddress) return;
      CopyList retired{};
      retired[0] = copy;
      try {
        cleanup(group_id, retired);
      } catch (...) {
      }
    }

    GroupId group_id;
    Cleanup cleanup;
    ReplicaCopy copy{};  // Armed only by a successful publication.
  };
  using SlotOwners = std::array<std::shared_ptr<SlotOwner>, kTotalCopies>;

  struct State {
    Kind kind = Kind::Retired;
    Alias alias = kInvalidAlias;
    GroupId group_id = 0;
    RegionKey region_key = 0;
    std::uint32_t object_bytes = 0;
    CopyList copies{};
    std::uint64_t ec_address = kInvalidAddress;
    std::uint64_t generation = 0;
    std::shared_ptr<MemoryCharge> memory_charge;
    Cleanup replica_cleanup;
    std::unique_ptr<SlotOwners> slot_owners;
    EcCleanup ec_cleanup;
    bool owns_replica_resources = false;
    bool owns_ec_resource = false;

    ~State() {
      try {
        if (owns_replica_resources && !slot_owners && replica_cleanup)
          replica_cleanup(group_id, copies);
      } catch (...) {
      }
      try {
        if (owns_ec_resource && ec_cleanup) ec_cleanup(ec_address);
      } catch (...) {
      }
    }
  };

  struct Entry {
    std::shared_ptr<State> current;
    std::list<Alias>::iterator candidate_position{};
    Clock::time_point retry_after{};
    bool in_candidates = false;
  };

 public:
  enum class ConversionFailure : uint8_t {
    Capacity, Scratch, Read, Encode, Write, Publication, Layout, Shutdown, Count
  };
  static constexpr size_t kFailureKinds =
      static_cast<size_t>(ConversionFailure::Count);
  struct StatsSnapshot {
    BudgetSnapshot budget;
    std::uint64_t writes_succeeded = 0;
    std::uint64_t writes_fallback = 0;
    std::uint64_t surviving_reads = 0;
    std::uint64_t repairs_succeeded = 0;
    std::uint64_t repairs_failed = 0;
    std::uint64_t conversions_whole_objects = 0;
    std::uint64_t conversions_packed_groups = 0;
    std::uint64_t conversions_packed_objects = 0;
    std::uint64_t conversions_split_objects = 0;
    std::uint64_t conversion_failures = 0;
    std::array<std::uint64_t, kFailureKinds> conversion_errors{};
    std::uint64_t reclaimed_objects = 0;
    std::uint64_t reclaimed_copies = 0;
    std::uint64_t reclaimed_bytes = 0;
    std::uint64_t stale_publications = 0;
    std::size_t active_aliases = 0;
  };

  class MaintenanceGuard {
   public:
    MaintenanceGuard() = default;
    MaintenanceGuard(const MaintenanceGuard &) = delete;
    MaintenanceGuard &operator=(const MaintenanceGuard &) = delete;
    MaintenanceGuard(MaintenanceGuard &&other) noexcept
        : budget_(std::move(other.budget_)),
          active_(std::exchange(other.active_, false)) {}
    MaintenanceGuard &operator=(MaintenanceGuard &&other) noexcept {
      if (this == &other) return *this;
      reset();
      budget_ = std::move(other.budget_);
      active_ = std::exchange(other.active_, false);
      return *this;
    }
    ~MaintenanceGuard() { reset(); }
    explicit operator bool() const noexcept {
      return budget_ != nullptr && active_;
    }
    void reset() noexcept {
      if (budget_ && active_) budget_->end_maintenance();
      budget_.reset();
      active_ = false;
    }

   private:
    friend class Directory;
    explicit MaintenanceGuard(std::shared_ptr<BudgetState> budget)
        : budget_(std::move(budget)), active_(budget_ != nullptr) {}
    std::shared_ptr<BudgetState> budget_;
    bool active_ = false;
  };

  class Credit {
   public:
    Credit() = default;
    Credit(const Credit &) = delete;
    Credit &operator=(const Credit &) = delete;
    Credit(Credit &&other) noexcept { move_from(std::move(other)); }
    Credit &operator=(Credit &&other) noexcept {
      if (this == &other) return *this;
      reset();
      move_from(std::move(other));
      return *this;
    }
    ~Credit() { reset(); }

    explicit operator bool() const noexcept {
      return budget_ != nullptr && event_id_ != 0 && memory_bytes_ != 0 &&
             bandwidth_bytes_ != 0 && messages_ != 0;
    }
    std::uint64_t memory_bytes() const noexcept { return memory_bytes_; }
    std::uint64_t bandwidth_bytes() const noexcept {
      return bandwidth_bytes_;
    }
    std::uint64_t messages() const noexcept { return messages_; }

    bool note_transfer_posted(std::uint64_t bytes, std::uint64_t messages) {
      if (!*this || bytes == 0 || messages == 0 ||
          bytes > bandwidth_bytes_ - actual_bytes_ ||
          messages > messages_ - actual_messages_)
        return false;
      if (!transfer_started_) {
        if (!budget_->mark_started(event_id_)) return false;
        transfer_started_ = true;
      }
      actual_bytes_ += bytes;
      actual_messages_ += messages;
      return true;
    }

    // Compatibility helper for tests and callers that reserve one aggregate
    // operation and know it was fully posted.
    bool mark_transfer_started() {
      if (!*this || transfer_started_) return false;
      return note_transfer_posted(bandwidth_bytes_, messages_);
    }

    bool finish_transfer() {
      if (!*this || !transfer_started_) return false;
      if (!budget_->finish_transfer(event_id_, true, actual_bytes_,
                                    actual_messages_))
        return false;
      event_id_ = 0;
      bandwidth_bytes_ = 0;
      messages_ = 0;
      actual_bytes_ = 0;
      actual_messages_ = 0;
      transfer_started_ = false;
      return true;
    }

   private:
    friend class Directory;
    Credit(std::shared_ptr<BudgetState> budget, std::uint64_t memory_bytes,
           std::uint64_t bandwidth_bytes, std::uint64_t messages,
           std::uint64_t event_id)
        : budget_(std::move(budget)),
          memory_bytes_(memory_bytes),
          bandwidth_bytes_(bandwidth_bytes),
          messages_(messages),
          event_id_(event_id) {}

    std::shared_ptr<MemoryCharge> transfer_memory_charge() {
      auto charge = std::make_shared<MemoryCharge>(budget_, memory_bytes_);
      memory_bytes_ = 0;
      return charge;
    }
    void published() noexcept {
      if (event_id_ != 0) {
        if (transfer_started_)
          (void)budget_->finish_transfer(event_id_, true, actual_bytes_,
                                         actual_messages_);
        else
          budget_->cancel_unsubmitted(event_id_);
        event_id_ = 0;
        bandwidth_bytes_ = 0;
        messages_ = 0;
      }
      budget_.reset();
      transfer_started_ = false;
      actual_bytes_ = 0;
      actual_messages_ = 0;
    }
    void reset() noexcept {
      if (!budget_) return;
      if (memory_bytes_ != 0) budget_->release_memory(memory_bytes_);
      if (event_id_ != 0) {
        if (transfer_started_)
          (void)budget_->finish_transfer(event_id_, true, actual_bytes_,
                                         actual_messages_);
        else
          budget_->cancel_unsubmitted(event_id_);
      }
      budget_.reset();
      memory_bytes_ = 0;
      bandwidth_bytes_ = 0;
      messages_ = 0;
      event_id_ = 0;
      actual_bytes_ = 0;
      actual_messages_ = 0;
      transfer_started_ = false;
    }
    void move_from(Credit &&other) noexcept {
      budget_ = std::move(other.budget_);
      memory_bytes_ = std::exchange(other.memory_bytes_, 0);
      bandwidth_bytes_ = std::exchange(other.bandwidth_bytes_, 0);
      messages_ = std::exchange(other.messages_, 0);
      event_id_ = std::exchange(other.event_id_, 0);
      actual_bytes_ = std::exchange(other.actual_bytes_, 0);
      actual_messages_ = std::exchange(other.actual_messages_, 0);
      transfer_started_ = std::exchange(other.transfer_started_, false);
    }

    std::shared_ptr<BudgetState> budget_;
    std::uint64_t memory_bytes_ = 0;
    std::uint64_t bandwidth_bytes_ = 0;
    std::uint64_t messages_ = 0;
    std::uint64_t event_id_ = 0;
    std::uint64_t actual_bytes_ = 0;
    std::uint64_t actual_messages_ = 0;
    bool transfer_started_ = false;
  };

  class TrafficCredit {
   public:
    TrafficCredit() = default;
    TrafficCredit(const TrafficCredit &) = delete;
    TrafficCredit &operator=(const TrafficCredit &) = delete;
    TrafficCredit(TrafficCredit &&other) noexcept { move_from(std::move(other)); }
    TrafficCredit &operator=(TrafficCredit &&other) noexcept {
      if (this == &other) return *this;
      reset();
      move_from(std::move(other));
      return *this;
    }
    ~TrafficCredit() { reset(); }

    explicit operator bool() const noexcept {
      return budget_ != nullptr && event_id_ != 0 &&
             bandwidth_bytes_ != 0 && messages_ != 0;
    }
    bool note_transfer_posted(std::uint64_t bytes, std::uint64_t messages) {
      if (!*this || bytes == 0 || messages == 0 ||
          bytes > bandwidth_bytes_ - actual_bytes_ ||
          messages > messages_ - actual_messages_)
        return false;
      if (!transfer_started_) {
        if (!budget_->mark_started(event_id_)) return false;
        transfer_started_ = true;
      }
      actual_bytes_ += bytes;
      actual_messages_ += messages;
      return true;
    }
    bool finish_transfer() {
      if (!budget_ || event_id_ == 0) return false;
      bool finished = false;
      if (transfer_started_) {
        finished = budget_->finish_transfer(event_id_, true, actual_bytes_,
                                            actual_messages_);
      } else {
        budget_->cancel_unsubmitted(event_id_);
        finished = true;
      }
      if (!finished) return false;
      event_id_ = 0;
      bandwidth_bytes_ = 0;
      messages_ = 0;
      actual_bytes_ = 0;
      actual_messages_ = 0;
      transfer_started_ = false;
      budget_.reset();
      return true;
    }

   private:
    friend class Directory;
    TrafficCredit(std::shared_ptr<BudgetState> budget,
                  std::uint64_t bandwidth_bytes, std::uint64_t messages,
                  std::uint64_t event_id)
        : budget_(std::move(budget)),
          bandwidth_bytes_(bandwidth_bytes),
          messages_(messages),
          event_id_(event_id) {}
    void reset() noexcept {
      if (!budget_) return;
      if (event_id_ != 0) {
        if (transfer_started_)
          (void)budget_->finish_transfer(event_id_, true, actual_bytes_,
                                         actual_messages_);
        else
          budget_->cancel_unsubmitted(event_id_);
      }
      budget_.reset();
      event_id_ = 0;
      bandwidth_bytes_ = 0;
      messages_ = 0;
      actual_bytes_ = 0;
      actual_messages_ = 0;
      transfer_started_ = false;
    }
    void move_from(TrafficCredit &&other) noexcept {
      budget_ = std::move(other.budget_);
      bandwidth_bytes_ = std::exchange(other.bandwidth_bytes_, 0);
      messages_ = std::exchange(other.messages_, 0);
      event_id_ = std::exchange(other.event_id_, 0);
      actual_bytes_ = std::exchange(other.actual_bytes_, 0);
      actual_messages_ = std::exchange(other.actual_messages_, 0);
      transfer_started_ = std::exchange(other.transfer_started_, false);
    }

    std::shared_ptr<BudgetState> budget_;
    std::uint64_t bandwidth_bytes_ = 0;
    std::uint64_t messages_ = 0;
    std::uint64_t event_id_ = 0;
    std::uint64_t actual_bytes_ = 0;
    std::uint64_t actual_messages_ = 0;
    bool transfer_started_ = false;
  };

  class Lease {
   public:
    Lease() = default;
    explicit operator bool() const noexcept {
      return state_ && state_->kind != Kind::Retired;
    }
    Kind kind() const noexcept {
      return state_ ? state_->kind : Kind::Retired;
    }
    Alias alias() const noexcept { return state_ ? state_->alias : 0; }
    GroupId group_id() const noexcept { return state_ ? state_->group_id : 0; }
    RegionKey region_key() const noexcept {
      return state_ ? state_->region_key : 0;
    }
    std::uint32_t object_bytes() const noexcept {
      return state_ ? state_->object_bytes : 0;
    }
    std::uint64_t ec_address() const noexcept {
      return state_ && state_->kind == Kind::ErasureCoded
                 ? state_->ec_address
                 : kInvalidAddress;
    }
    std::uint64_t generation() const noexcept {
      return state_ ? state_->generation : 0;
    }
    const CopyList &copies() const noexcept {
      static const CopyList empty{};
      return state_ && state_->kind == Kind::Replicated ? state_->copies
                                                        : empty;
    }

   private:
    friend class Directory;
    explicit Lease(std::shared_ptr<const State> state)
        : state_(std::move(state)) {}
    std::shared_ptr<const State> state_;
  };

  Directory() = default;
  Directory(const Directory &) = delete;
  Directory &operator=(const Directory &) = delete;

  bool initialize(std::uint64_t memory_limit_bytes,
                  std::uint64_t bandwidth_limit_bytes_per_sec,
                  std::uint64_t message_limit_per_sec,
                  std::chrono::milliseconds rolling_window =
                      std::chrono::milliseconds{1000}) {
    if (memory_limit_bytes == 0 || bandwidth_limit_bytes_per_sec == 0 ||
        message_limit_per_sec == 0 ||
        rolling_window <= std::chrono::milliseconds::zero())
      return false;
    std::unique_lock lock(mutex_);
    if (initialized_) return false;
    try {
      budget_ = std::make_shared<BudgetState>(
          memory_limit_bytes, bandwidth_limit_bytes_per_sec,
          message_limit_per_sec, rolling_window);
    } catch (...) {
      return false;
    }
    // budget_ is immutable after the only successful initialization.
    // Credits keep shared ownership even when they outlive this directory.
    initialized_.store(true, std::memory_order_release);
    return true;
  }

  // Backward-compatible test/helper overload. Production passes all rates.
  bool initialize(std::uint64_t memory_limit_bytes,
                  std::uint64_t bandwidth_limit_bytes_per_sec,
                  std::chrono::milliseconds rolling_window =
                      std::chrono::milliseconds{1000}) {
    return initialize(memory_limit_bytes, bandwidth_limit_bytes_per_sec,
                      1'000'000, rolling_window);
  }

  Credit reserve(std::uint64_t memory_bytes, std::uint64_t bandwidth_bytes,
                 std::uint64_t messages,
                 Clock::time_point now = Clock::now()) {
    const auto budget = budget_state();
    if (!budget) return {};
    std::uint64_t event_id = 0;
    if (!budget->reserve(memory_bytes, bandwidth_bytes, messages, now,
                         &event_id, true, false))
      return {};
    return Credit(budget, memory_bytes, bandwidth_bytes, messages, event_id);
  }

  Credit reserve(std::uint64_t memory_bytes, std::uint64_t bandwidth_bytes,
                 Clock::time_point now = Clock::now()) {
    return reserve(memory_bytes, bandwidth_bytes, 1, now);
  }

  TrafficCredit reserve_traffic(std::uint64_t bandwidth_bytes,
                                std::uint64_t messages,
                                Clock::time_point now = Clock::now()) {
    const auto budget = budget_state();
    if (!budget) return {};
    std::uint64_t event_id = 0;
    if (!budget->reserve(0, bandwidth_bytes, messages, now, &event_id, false,
                         true))
      return {};
    return TrafficCredit(budget, bandwidth_bytes, messages, event_id);
  }

  MaintenanceGuard enter_maintenance() {
    const auto budget = budget_state();
    if (!budget || !budget->begin_maintenance()) return {};
    return MaintenanceGuard(budget);
  }

  BudgetSnapshot budget_snapshot(Clock::time_point now = Clock::now()) const {
    const auto budget = budget_state();
    return budget ? budget->snapshot(now) : BudgetSnapshot{};
  }

  // Rep admission follows the paper's current-slack rule for memory and
  // bandwidth. Message slack only has to cover this request's RDMA posts.
  bool budget_slack(std::uint64_t messages_needed = kTotalCopies) const {
    if (!initialized_.load(std::memory_order_acquire)) return false;
    if (messages_needed == kTotalCopies) {
      switch (budget_->slack.load(std::memory_order_acquire)) {
        case BudgetState::Slack::Available: return true;
        case BudgetState::Slack::MemoryTight: return false;
        case BudgetState::Slack::CheckWindow: break;
      }
    }
    return budget_slack(messages_needed, Clock::now());
  }

  // Maintenance can block a reservation without changing the behavior
  // group's budget signal or forcing additional Rep-to-EC conversions.
  bool replica_writes_paused() const {
    return initialized_.load(std::memory_order_acquire) &&
           budget_->paused.load(std::memory_order_acquire);
  }

  bool budget_slack(std::uint64_t messages_needed, Clock::time_point now) const {
    const auto snapshot = budget_snapshot(now);
    return snapshot.memory_limit_bytes != 0 &&
           snapshot.bandwidth_limit_bytes_per_sec != 0 &&
           snapshot.message_limit_per_sec != 0 &&
           snapshot.memory_free_bytes() >=
               BudgetState::half_capacity(snapshot.memory_limit_bytes) &&
           snapshot.bandwidth_free_bytes() >=
               BudgetState::half_capacity(snapshot.bandwidth_limit_bytes) &&
           snapshot.messages_free() >= messages_needed;
  }
  bool budget_slack(Clock::time_point now) const {
    return budget_slack(kTotalCopies, now);
  }

  // Copy ownership transfers only on nonzero return. Each copy names a distinct
  // failure domain; its address list is immutable for every returned Lease.
  Alias insert(GroupId group_id, std::uint32_t object_bytes,
               const CopyList &copies, const Cleanup &cleanup, Credit &&credit,
               RegionKey region_key = 0) {
    if (object_bytes == 0 || !cleanup || !valid_copy_list(copies) || !credit)
      return kInvalidAlias;
    const auto budget = budget_state();
    if (!budget || credit.budget_.get() != budget.get() ||
        credit.memory_bytes_ == 0 || credit.bandwidth_bytes_ == 0 ||
        credit.messages_ == 0 || !credit.transfer_started_ ||
        credit.actual_bytes_ == 0 || credit.actual_messages_ == 0)
      return kInvalidAlias;

    std::shared_ptr<MemoryCharge> charge;
    std::shared_ptr<State> state;
    try {
      charge = credit.transfer_memory_charge();
      state = std::make_shared<State>();
      state->kind = Kind::Replicated;
      state->group_id = group_id;
      state->region_key = region_key;
      state->object_bytes = object_bytes;
      state->copies = copies;
      state->memory_charge = std::move(charge);
      state->replica_cleanup = cleanup;
    } catch (...) {
      return kInvalidAlias;
    }

    std::unique_lock lock(mutex_);
    if (!initialized_ || budget_.get() != budget.get() ||
        next_alias_id_ == 0 || next_alias_id_ > kMaxAliasId)
      return kInvalidAlias;
    const Alias alias = kAliasTag | next_alias_id_++;
    state->alias = alias;
    Entry entry;
    entry.current = state;
    try {
      candidate_order_.push_back(alias);
      entry.candidate_position = std::prev(candidate_order_.end());
      entry.in_candidates = true;
      const auto inserted = entries_.emplace(alias, std::move(entry)).second;
      if (!inserted) {
        candidate_order_.erase(std::prev(candidate_order_.end()));
        return kInvalidAlias;
      }
    } catch (...) {
      if (!candidate_order_.empty() && candidate_order_.back() == alias)
        candidate_order_.pop_back();
      return kInvalidAlias;
    }
    if (candidate_order_.size() == 1) candidate_cursor_ = candidate_order_.begin();
    state->owns_replica_resources = true;
    credit.published();
    writes_succeeded_.fetch_add(1, std::memory_order_relaxed);
    return alias;
  }

  Lease find(Alias alias) const {
    if (!is_alias(alias)) return {};
    std::shared_lock lock(mutex_);
    const auto it = entries_.find(alias);
    if (it == entries_.end() || !it->second.current ||
        it->second.current->kind == Kind::Retired)
      return {};
    return Lease(it->second.current);
  }

  // Call only after EC durability. The EC cleanup becomes directory-owned only
  // on true return and runs after the final lease for this state is released.
  bool publish_ec(Alias alias, const Lease &expected, std::uint64_t ec_address,
                  const EcCleanup &cleanup) {
    if (!expected || expected.alias() != alias ||
        expected.kind() != Kind::Replicated || ec_address == kInvalidAddress ||
        is_alias_reserved_range(ec_address) || !cleanup)
      return false;
    std::shared_ptr<State> next;
    try {
      next = std::make_shared<State>();
      next->kind = Kind::ErasureCoded;
      next->alias = alias;
      next->group_id = expected.group_id();
      next->region_key = expected.region_key();
      next->object_bytes = expected.object_bytes();
      next->ec_address = ec_address;
      next->generation = expected.generation() + 1;
      next->ec_cleanup = cleanup;
    } catch (...) {
      return false;
    }

    std::shared_ptr<const State> previous;
    {
      std::unique_lock lock(mutex_);
      const auto it = entries_.find(alias);
      if (it == entries_.end() || !it->second.current ||
          it->second.current.get() != expected.state_.get() ||
          it->second.current->kind != Kind::Replicated) {
        stale_publications_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      next->owns_ec_resource = true;
      previous = std::move(it->second.current);
      it->second.current = next;
      remove_candidate_locked(it->second);
    }
    note_reclaimed(expected.object_bytes(), expected.copies().size());
    return true;
  }

  // The durable group can already have acquired independent 2PC members.
  // Always give back just this member on a lost publication, even when
  // every original alias of the conversion batch was invalidated.
  bool publish_durable_member(const Lease &expected, std::uint64_t address,
                              const EcCleanup &release) {
    if (publish_ec(expected.alias(), expected, address, release)) return true;
    release(address);
    return false;
  }

  // Install a new generation only after every replacement write completes.
  // Ownership follows each address, independently of lease release order.
  bool publish_repaired_replicas(Alias alias, const Lease &expected,
                                 const CopyList &copies) {
    if (!expected || expected.alias() != alias ||
        expected.kind() != Kind::Replicated || !valid_copy_list(copies))
      return false;
    std::array<std::size_t, kTotalCopies> inherited{};
    inherited.fill(kTotalCopies);
    for (std::size_t i = 0; i < copies.size(); ++i) {
      for (std::size_t j = 0; j < copies.size(); ++j) {
        if (copies[i].address != expected.copies()[j].address) continue;
        if (copies[i].domain != expected.copies()[j].domain) return false;
        inherited[i] = j;
        break;
      }
    }
    const std::size_t replaced =
        std::count(inherited.begin(), inherited.end(), kTotalCopies);
    if (!replaced) return false;

    // Allocate before locking. Unarmed owners never release the caller's
    // slots if an allocation fails or another publisher wins the race.
    std::shared_ptr<State> next;
    std::unique_ptr<SlotOwners> initial;
    try {
      next = std::make_shared<State>();
      next->kind = Kind::Replicated;
      next->alias = alias;
      next->group_id = expected.group_id();
      next->region_key = expected.region_key();
      next->object_bytes = expected.object_bytes();
      next->copies = copies;
      next->generation = expected.generation() + 1;
      next->memory_charge = expected.state_->memory_charge;
      next->replica_cleanup = expected.state_->replica_cleanup;

      const auto owner = [&] {
        return std::make_shared<SlotOwner>(next->group_id, next->replica_cleanup);
      };
      if (expected.generation() == 0) {
        initial = std::make_unique<SlotOwners>();
        for (auto &slot : *initial) slot = owner();
      }
      next->slot_owners = std::make_unique<SlotOwners>();
      for (std::size_t i = 0; i < copies.size(); ++i)
        if (inherited[i] == kTotalCopies) (*next->slot_owners)[i] = owner();
    } catch (...) {
      return false;
    }

    {
      std::unique_lock lock(mutex_);
      const auto it = entries_.find(alias);
      if (it == entries_.end() || !it->second.current ||
          it->second.current.get() != expected.state_.get() ||
          it->second.current->kind != Kind::Replicated) {
        stale_publications_.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      // Readers only inspect the immutable copy list. The expected lease
      // retains the previous state until after the directory lock is released.
      auto &current = it->second.current;
      if (initial) {
        for (std::size_t i = 0; i < copies.size(); ++i)
          (*initial)[i]->copy = current->copies[i];
        current->slot_owners = std::move(initial);
      }
      for (std::size_t i = 0; i < copies.size(); ++i) {
        auto &owner = (*next->slot_owners)[i];
        if (inherited[i] == kTotalCopies)
          owner->copy = copies[i];
        else
          owner = (*current->slot_owners)[inherited[i]];
      }
      current = std::move(next);
      it->second.retry_after = Clock::now() + std::chrono::milliseconds(50);
    }
    repairs_succeeded_.fetch_add(1, std::memory_order_relaxed);
    note_reclaimed(expected.object_bytes(), replaced, false);
    return true;
  }

  // Back off a failed repair/conversion without removing the alias from the
  // round-robin candidate set.
  void defer_candidate(const Lease &expected,
                      std::chrono::milliseconds delay) {
    if (!expected || delay <= std::chrono::milliseconds::zero()) return;
    std::unique_lock lock(mutex_);
    const auto it = entries_.find(expected.alias());
    if (it != entries_.end() && it->second.current &&
        it->second.current.get() == expected.state_.get() &&
        it->second.current->kind == Kind::Replicated) {
      it->second.retry_after = std::max(it->second.retry_after,
                                        Clock::now() + delay);
    }
  }

  // Bounded round-robin scan. Each examined entry is O(1); returned leases pin
  // immutable replica metadata and its cleanup/quota ownership.
  std::size_t candidates(Lease *out, std::size_t capacity) {
    if (!out || capacity == 0) return 0;
    std::array<Lease, kMaxCandidateScan> selected;
    std::size_t count = 0;
    {
      std::unique_lock lock(mutex_);
      if (candidate_order_.empty()) return 0;
      const std::size_t scan_limit =
          std::min({capacity, selected.size(), candidate_order_.size()});
      auto it = candidate_cursor_ == candidate_order_.end()
                    ? candidate_order_.begin()
                    : candidate_cursor_;
      const auto now = Clock::now();
      for (std::size_t scanned = 0; scanned < scan_limit; ++scanned) {
        const Alias alias = *it;
        ++it;
        if (it == candidate_order_.end()) it = candidate_order_.begin();
        const auto entry = entries_.find(alias);
        if (entry != entries_.end() && entry->second.current &&
            entry->second.current->kind == Kind::Replicated &&
            now >= entry->second.retry_after)
          selected[count++] = Lease(entry->second.current);
      }
      candidate_cursor_ = it;
    }
    // Replacing an output lease can run its cleanup; keep that outside the
    // directory mutex just like erase() and publish_ec().
    for (std::size_t i = 0; i < count; ++i) out[i] = std::move(selected[i]);
    return count;
  }

  // Keep the alias mapped through conversion; erase only at object deallocation.
  bool erase(Alias alias) {
    std::shared_ptr<const State> retired;
    {
      std::unique_lock lock(mutex_);
      const auto it = entries_.find(alias);
      if (it == entries_.end()) return false;
      retired = std::move(it->second.current);
      remove_candidate_locked(it->second);
      entries_.erase(it);
    }
    if (retired && retired->kind == Kind::Replicated)
      note_reclaimed(retired->object_bytes, retired->copies.size());
    return true;
  }

  // Drop map ownership before backing allocators are destroyed. Active leases
  // keep their own state alive and run cleanup only after their final release.
  void clear() {
    std::unordered_map<Alias, Entry> retired_entries;
    std::list<Alias> retired_candidates;
    {
      std::unique_lock lock(mutex_);
      for (const auto &entry : entries_) {
        const auto &state = entry.second.current;
        if (state && state->kind == Kind::Replicated)
          note_reclaimed(state->object_bytes, state->copies.size());
      }
      entries_.swap(retired_entries);
      candidate_order_.swap(retired_candidates);
      candidate_cursor_ = candidate_order_.end();
    }
    retired_entries.clear();
    retired_candidates.clear();
  }

  void note_write_fallback() noexcept {
    writes_fallback_.fetch_add(1, std::memory_order_relaxed);
  }
  void note_surviving_read() noexcept {
    surviving_reads_.fetch_add(1, std::memory_order_relaxed);
  }
  void note_repair_failure() noexcept {
    repairs_failed_.fetch_add(1, std::memory_order_relaxed);
  }
  void note_conversion_failure(ConversionFailure kind) noexcept {
    conversion_errors_[static_cast<size_t>(kind)].fetch_add(
        1, std::memory_order_relaxed);
  }
  void note_conversion_whole_objects(std::size_t count) noexcept {
    conversions_whole_objects_.fetch_add(count, std::memory_order_relaxed);
  }
  void note_conversion_packed(std::size_t objects,
                              std::size_t groups = 1) noexcept {
    conversions_packed_objects_.fetch_add(objects, std::memory_order_relaxed);
    conversions_packed_groups_.fetch_add(groups, std::memory_order_relaxed);
  }
  void note_conversion_split_objects(std::size_t count) noexcept {
    conversions_split_objects_.fetch_add(count, std::memory_order_relaxed);
  }
  void note_reclaimed(std::uint64_t object_bytes, std::size_t copies,
                      bool retired_object = true) noexcept {
    if (copies == 0) return;
    reclaimed_copies_.fetch_add(copies, std::memory_order_relaxed);
    const auto max = std::numeric_limits<std::uint64_t>::max();
    const auto bytes = object_bytes > max / copies
                           ? max
                           : object_bytes * static_cast<std::uint64_t>(copies);
    reclaimed_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    if (retired_object && copies == kTotalCopies)
      reclaimed_objects_.fetch_add(1, std::memory_order_relaxed);
  }

  StatsSnapshot stats_snapshot(
      Clock::time_point now = Clock::now()) const {
    StatsSnapshot result;
    result.budget = budget_snapshot(now);
    {
      std::shared_lock lock(mutex_);
      result.active_aliases = entries_.size();
    }
    result.writes_succeeded = writes_succeeded_.load(std::memory_order_relaxed);
    result.writes_fallback = writes_fallback_.load(std::memory_order_relaxed);
    result.surviving_reads = surviving_reads_.load(std::memory_order_relaxed);
    result.repairs_succeeded =
        repairs_succeeded_.load(std::memory_order_relaxed);
    result.repairs_failed = repairs_failed_.load(std::memory_order_relaxed);
    result.conversions_whole_objects =
        conversions_whole_objects_.load(std::memory_order_relaxed);
    result.conversions_packed_groups =
        conversions_packed_groups_.load(std::memory_order_relaxed);
    result.conversions_packed_objects =
        conversions_packed_objects_.load(std::memory_order_relaxed);
    result.conversions_split_objects =
        conversions_split_objects_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < kFailureKinds; ++i) {
      result.conversion_errors[i] =
          conversion_errors_[i].load(std::memory_order_relaxed);
      result.conversion_failures += result.conversion_errors[i];
    }
    result.reclaimed_objects =
        reclaimed_objects_.load(std::memory_order_relaxed);
    result.reclaimed_copies =
        reclaimed_copies_.load(std::memory_order_relaxed);
    result.reclaimed_bytes =
        reclaimed_bytes_.load(std::memory_order_relaxed);
    result.stale_publications =
        stale_publications_.load(std::memory_order_relaxed);
    return result;
  }

  void print_stats(std::ostream &out) const {
    const auto stats = stats_snapshot();
    out << "INFO: temporary_replica"
        << " writes_succeeded=" << stats.writes_succeeded
        << " writes_fallback=" << stats.writes_fallback
        << " surviving_reads=" << stats.surviving_reads
        << " repairs_succeeded=" << stats.repairs_succeeded
        << " repairs_failed=" << stats.repairs_failed
        << " conversions_whole_objects=" << stats.conversions_whole_objects
        << " conversions_packed_groups=" << stats.conversions_packed_groups
        << " conversions_packed_objects=" << stats.conversions_packed_objects
        << " conversions_split_objects=" << stats.conversions_split_objects
        << " conversion_failures=" << stats.conversion_failures;
    constexpr const char *names[] = {"capacity", "scratch", "read", "encode",
                                     "write", "publication", "layout", "shutdown"};
    static_assert(sizeof(names) / sizeof(*names) == kFailureKinds);
    for (size_t i = 0; i < kFailureKinds; ++i)
      out << " conversion_" << names[i] << "_failures=" << stats.conversion_errors[i];
    out
        << " reclaimed_objects=" << stats.reclaimed_objects
        << " reclaimed_copies=" << stats.reclaimed_copies
        << " reclaimed_bytes=" << stats.reclaimed_bytes
        << " stale_publications=" << stats.stale_publications
        << " active_aliases=" << stats.active_aliases
        << " memory_used_bytes=" << stats.budget.memory_used_bytes
        << "/" << stats.budget.memory_limit_bytes
        << " peak_memory_used_bytes="
        << stats.budget.peak_memory_used_bytes
        << " bandwidth_used_bytes="
        << stats.budget.bandwidth_used_bytes
        << "/" << stats.budget.bandwidth_limit_bytes_per_sec
        << " bandwidth_inflight_bytes="
        << stats.budget.bandwidth_inflight_bytes
        << " peak_bandwidth_used_bytes="
        << stats.budget.peak_bandwidth_used_bytes
        << " messages_used=" << stats.budget.messages_used
        << "/" << stats.budget.message_limit_per_sec
        << " messages_inflight=" << stats.budget.messages_inflight
        << " peak_messages_used=" << stats.budget.peak_messages_used
        << std::endl;
  }

  // Estimate heap metadata owned by the alias directory; payload buffers and
  // remote slots are accounted separately.
  std::size_t metadata_bytes() const {
    std::size_t bytes = sizeof(*this);
    std::shared_ptr<BudgetState> budget;
    {
      std::shared_lock lock(mutex_);
      budget = budget_;
      bytes += entries_.size() *
               (sizeof(Alias) + sizeof(Entry) + sizeof(State) +
                sizeof(MemoryCharge));
      if (repairs_succeeded_.load(std::memory_order_relaxed) != 0) {
        for (const auto &[alias, entry] : entries_)
          if (entry.current->slot_owners)
            bytes += sizeof(SlotOwners) + kTotalCopies * sizeof(SlotOwner);
      }
      bytes += candidate_order_.size() * sizeof(Alias);
      bytes += entries_.bucket_count() * sizeof(void *);
    }
    if (budget) {
      std::lock_guard lock(budget->mutex);
      bytes += (budget->pending_events.size() +
                budget->rolling_events.size()) * sizeof(BandwidthEvent);
      bytes += budget->pending_index.size() *
               (sizeof(std::uint64_t) + 2 * sizeof(void *));
    }
    return bytes;
  }

  static constexpr bool is_alias_address(std::uint64_t address) noexcept {
    return is_alias(address);
  }

 private:
  std::shared_ptr<BudgetState> budget_state() const {
    return initialized_.load(std::memory_order_acquire) ? budget_ : nullptr;
  }

  static bool valid_copy_list(const CopyList &copies) {
    for (std::size_t i = 0; i < copies.size(); ++i) {
      if (copies[i].address == kInvalidAddress ||
          is_alias_reserved_range(copies[i].address))
        return false;
      for (std::size_t j = 0; j < i; ++j)
        if (copies[i].domain == copies[j].domain ||
            copies[i].address == copies[j].address) return false;
    }
    return true;
  }

  void remove_candidate_locked(Entry &entry) {
    if (!entry.in_candidates) return;
    const auto position = entry.candidate_position;
    auto next = std::next(position);
    if (next == candidate_order_.end() && candidate_order_.size() > 1)
      next = candidate_order_.begin();
    const bool removing_cursor = candidate_cursor_ == position;
    candidate_order_.erase(position);
    entry.in_candidates = false;
    if (candidate_order_.empty()) {
      candidate_cursor_ = candidate_order_.end();
    } else if (removing_cursor) {
      candidate_cursor_ = next == candidate_order_.end()
                              ? candidate_order_.begin()
                              : next;
    }
  }

  mutable std::shared_mutex mutex_;
  std::atomic<bool> initialized_{false};
  std::shared_ptr<BudgetState> budget_;
  std::unordered_map<Alias, Entry> entries_;
  std::list<Alias> candidate_order_;
  std::list<Alias>::iterator candidate_cursor_ = candidate_order_.end();
  Alias next_alias_id_ = 1;
  std::atomic<std::uint64_t> writes_succeeded_{0};
  std::atomic<std::uint64_t> writes_fallback_{0};
  std::atomic<std::uint64_t> surviving_reads_{0};
  std::atomic<std::uint64_t> repairs_succeeded_{0};
  std::atomic<std::uint64_t> repairs_failed_{0};
  std::atomic<std::uint64_t> conversions_whole_objects_{0};
  std::atomic<std::uint64_t> conversions_packed_groups_{0};
  std::atomic<std::uint64_t> conversions_packed_objects_{0};
  std::atomic<std::uint64_t> conversions_split_objects_{0};
  std::array<std::atomic<std::uint64_t>, kFailureKinds> conversion_errors_{};
  std::atomic<std::uint64_t> reclaimed_objects_{0};
  std::atomic<std::uint64_t> reclaimed_copies_{0};
  std::atomic<std::uint64_t> reclaimed_bytes_{0};
  std::atomic<std::uint64_t> stale_publications_{0};
};

}  // namespace starfish::cache::design2::temporary_replica
