#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

namespace starfish::cache::design2::temporary_replica {

using Alias = std::uint64_t;
using GroupId = std::uint64_t;
using DomainId = std::uint32_t;
using Clock = std::chrono::steady_clock;
inline constexpr std::size_t kTotalCopiesForEc42 = 3;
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
using CopyList = std::array<ReplicaCopy, kTotalCopiesForEc42>;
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

struct BudgetSnapshot {
  std::uint64_t memory_limit_bytes = 0;
  std::uint64_t memory_used_bytes = 0;
  std::uint64_t bandwidth_limit_bytes = 0;
  std::uint64_t bandwidth_used_bytes = 0;
  std::chrono::milliseconds rolling_window{0};

  std::uint64_t memory_free_bytes() const noexcept {
    return memory_limit_bytes - std::min(memory_limit_bytes, memory_used_bytes);
  }
  std::uint64_t bandwidth_free_bytes() const noexcept {
    return bandwidth_limit_bytes -
           std::min(bandwidth_limit_bytes, bandwidth_used_bytes);
  }
};

class Directory {
 private:
  struct BandwidthEvent {
    std::uint64_t id = 0;
    std::uint64_t bytes = 0;
    bool transfer_started = false;
    Clock::time_point finished{};
  };

  struct BudgetState {
    BudgetState(std::uint64_t memory_limit, std::uint64_t bandwidth_limit,
                std::chrono::milliseconds window)
        : memory_limit_bytes(memory_limit),
          bandwidth_limit_bytes(bandwidth_limit),
          rolling_window(window) {}

    void prune_locked(Clock::time_point now) {
      while (!rolling_events.empty() && now >= rolling_events.front().finished &&
             now - rolling_events.front().finished >= rolling_window) {
        bandwidth_used_bytes -= rolling_events.front().bytes;
        rolling_events.pop_front();
      }
    }

    bool reserve(std::uint64_t memory_bytes, std::uint64_t bandwidth_bytes,
                 Clock::time_point now, std::uint64_t *event_id_out) {
      if (!event_id_out || memory_bytes == 0 || bandwidth_bytes == 0)
        return false;
      std::lock_guard lock(mutex);
      prune_locked(now);
      const auto memory_free = memory_limit_bytes - memory_used_bytes;
      const auto bandwidth_free = bandwidth_limit_bytes - bandwidth_used_bytes;
      if (memory_free < half_capacity(memory_limit_bytes) ||
          bandwidth_free < half_capacity(bandwidth_limit_bytes) ||
          memory_bytes > memory_free || bandwidth_bytes > bandwidth_free)
        return false;
      const auto id = next_event_id++;
      if (id == 0) return false;
      try {
        pending_events.push_back({id, bandwidth_bytes, false, {}});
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
      *event_id_out = id;
      return true;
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
      bandwidth_used_bytes -= it->second->bytes;
      pending_events.erase(it->second);
      pending_index.erase(it);
    }

    bool finish_transfer(std::uint64_t id, bool require_started) noexcept {
      std::lock_guard lock(mutex);
      const auto it = pending_index.find(id);
      if (it == pending_index.end() ||
          (require_started && !it->second->transfer_started))
        return false;
      // The node was allocated at reserve time. Splicing it into the rolling
      // list cannot allocate or lose the reserved charge on a terminal path.
      it->second->finished = Clock::now();
      rolling_events.splice(rolling_events.end(), pending_events, it->second);
      pending_index.erase(it);
      return true;
    }

    void release_memory(std::uint64_t bytes) noexcept {
      std::lock_guard lock(mutex);
      memory_used_bytes -= std::min(memory_used_bytes, bytes);
    }

    BudgetSnapshot snapshot(Clock::time_point now) {
      std::lock_guard lock(mutex);
      prune_locked(now);
      return {memory_limit_bytes, memory_used_bytes, bandwidth_limit_bytes,
              bandwidth_used_bytes, rolling_window};
    }

    static constexpr std::uint64_t half_capacity(std::uint64_t capacity) {
      return capacity / 2 + capacity % 2;
    }

    const std::uint64_t memory_limit_bytes;
    const std::uint64_t bandwidth_limit_bytes;
    const std::chrono::milliseconds rolling_window;
    std::mutex mutex;
    std::uint64_t memory_used_bytes = 0;
    std::uint64_t bandwidth_used_bytes = 0;
    std::uint64_t next_event_id = 1;
    std::list<BandwidthEvent> pending_events;
    std::unordered_map<std::uint64_t,
                       std::list<BandwidthEvent>::iterator> pending_index;
    std::list<BandwidthEvent> rolling_events;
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

  struct State {
    Kind kind = Kind::Retired;
    Alias alias = kInvalidAlias;
    GroupId group_id = 0;
    std::uint32_t object_bytes = 0;
    CopyList copies{};
    std::uint64_t ec_address = kInvalidAddress;
    std::uint64_t generation = 0;
    std::shared_ptr<MemoryCharge> memory_charge;
    Cleanup replica_cleanup;
    EcCleanup ec_cleanup;
    bool owns_replica_resources = false;
    bool owns_ec_resource = false;

    ~State() {
      try {
        if (owns_replica_resources && replica_cleanup)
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
    std::shared_ptr<const State> current;
    std::list<Alias>::iterator candidate_position{};
    bool in_candidates = false;
  };

 public:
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
      return budget_ != nullptr && event_id_ != 0 &&
             memory_bytes_ != 0 && bandwidth_bytes_ != 0;
    }
    std::uint64_t memory_bytes() const noexcept { return memory_bytes_; }
    std::uint64_t bandwidth_bytes() const noexcept {
      return bandwidth_bytes_;
    }
    bool mark_transfer_started() {
      if (!*this || transfer_started_) return false;
      transfer_started_ = budget_->mark_started(event_id_);
      return transfer_started_;
    }
    bool finish_transfer() {
      if (!*this || !transfer_started_) return false;
      if (!budget_->finish_transfer(event_id_, true)) return false;
      event_id_ = 0;
      bandwidth_bytes_ = 0;
      transfer_started_ = false;
      return true;
    }

   private:
    friend class Directory;
    Credit(std::shared_ptr<BudgetState> budget, std::uint64_t memory_bytes,
           std::uint64_t bandwidth_bytes, std::uint64_t event_id)
        : budget_(std::move(budget)),
          memory_bytes_(memory_bytes),
          bandwidth_bytes_(bandwidth_bytes),
          event_id_(event_id) {}

    std::shared_ptr<MemoryCharge> transfer_memory_charge() {
      auto charge = std::make_shared<MemoryCharge>(budget_, memory_bytes_);
      memory_bytes_ = 0;
      return charge;
    }
    void published() noexcept {
      if (event_id_ != 0) {
        (void)budget_->finish_transfer(event_id_, false);
        event_id_ = 0;
        bandwidth_bytes_ = 0;
      }
      budget_.reset();
      transfer_started_ = false;
    }
    void reset() noexcept {
      if (!budget_) return;
      if (memory_bytes_ != 0) budget_->release_memory(memory_bytes_);
      if (event_id_ != 0) {
        if (transfer_started_)
          (void)budget_->finish_transfer(event_id_, true);
        else
          budget_->cancel_unsubmitted(event_id_);
      }
      budget_.reset();
      memory_bytes_ = 0;
      bandwidth_bytes_ = 0;
      event_id_ = 0;
      transfer_started_ = false;
    }
    void move_from(Credit &&other) noexcept {
      budget_ = std::move(other.budget_);
      memory_bytes_ = std::exchange(other.memory_bytes_, 0);
      bandwidth_bytes_ = std::exchange(other.bandwidth_bytes_, 0);
      event_id_ = std::exchange(other.event_id_, 0);
      transfer_started_ = std::exchange(other.transfer_started_, false);
    }

    std::shared_ptr<BudgetState> budget_;
    std::uint64_t memory_bytes_ = 0;
    std::uint64_t bandwidth_bytes_ = 0;
    std::uint64_t event_id_ = 0;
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
                  std::uint64_t bandwidth_limit_bytes,
                  std::chrono::milliseconds rolling_window =
                      std::chrono::milliseconds{1000}) {
    if (memory_limit_bytes == 0 || bandwidth_limit_bytes == 0 ||
        rolling_window <= std::chrono::milliseconds::zero())
      return false;
    std::unique_lock lock(mutex_);
    if (initialized_) return false;
    try {
      budget_ = std::make_shared<BudgetState>(memory_limit_bytes,
                                              bandwidth_limit_bytes,
                                              rolling_window);
    } catch (...) {
      return false;
    }
    initialized_ = true;
    return true;
  }

  Credit reserve(std::uint64_t memory_bytes, std::uint64_t bandwidth_bytes,
                 Clock::time_point now = Clock::now()) {
    const auto budget = budget_state();
    if (!budget) return {};
    std::uint64_t event_id = 0;
    if (!budget->reserve(memory_bytes, bandwidth_bytes, now, &event_id))
      return {};
    return Credit(budget, memory_bytes, bandwidth_bytes, event_id);
  }

  BudgetSnapshot budget_snapshot(Clock::time_point now = Clock::now()) const {
    const auto budget = budget_state();
    return budget ? budget->snapshot(now) : BudgetSnapshot{};
  }

  // Both resources must have at least half their capacity free before admission.
  bool budget_slack(Clock::time_point now = Clock::now()) const {
    const auto snapshot = budget_snapshot(now);
    return snapshot.memory_limit_bytes != 0 &&
           snapshot.bandwidth_limit_bytes != 0 &&
           snapshot.memory_free_bytes() >=
               BudgetState::half_capacity(snapshot.memory_limit_bytes) &&
           snapshot.bandwidth_free_bytes() >=
               BudgetState::half_capacity(snapshot.bandwidth_limit_bytes);
  }

  // Copy ownership transfers only on nonzero return. Each copy names a distinct
  // failure domain; its address list is immutable for every returned Lease.
  Alias insert(GroupId group_id, std::uint32_t object_bytes,
               const CopyList &copies, const Cleanup &cleanup, Credit &&credit) {
    if (object_bytes == 0 || !cleanup || !valid_copy_list(copies) || !credit)
      return kInvalidAlias;
    const auto budget = budget_state();
    if (!budget || credit.budget_.get() != budget.get() ||
        credit.memory_bytes_ == 0 || credit.bandwidth_bytes_ == 0)
      return kInvalidAlias;

    std::shared_ptr<MemoryCharge> charge;
    std::shared_ptr<State> state;
    try {
      charge = credit.transfer_memory_charge();
      state = std::make_shared<State>();
      state->kind = Kind::Replicated;
      state->group_id = group_id;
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
          it->second.current->kind != Kind::Replicated)
        return false;
      next->owns_ec_resource = true;
      previous = std::move(it->second.current);
      it->second.current = next;
      remove_candidate_locked(it->second);
    }
    return true;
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
      for (std::size_t scanned = 0; scanned < scan_limit; ++scanned) {
        const Alias alias = *it;
        ++it;
        if (it == candidate_order_.end()) it = candidate_order_.begin();
        const auto entry = entries_.find(alias);
        if (entry != entries_.end() && entry->second.current &&
            entry->second.current->kind == Kind::Replicated)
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
    return true;
  }

  // Drop map ownership before backing allocators are destroyed. Active leases
  // keep their own state alive and run cleanup only after their final release.
  void clear() {
    std::unordered_map<Alias, Entry> retired_entries;
    std::list<Alias> retired_candidates;
    {
      std::unique_lock lock(mutex_);
      entries_.swap(retired_entries);
      candidate_order_.swap(retired_candidates);
      candidate_cursor_ = candidate_order_.end();
    }
    retired_entries.clear();
    retired_candidates.clear();
  }

  static constexpr bool is_alias_address(std::uint64_t address) noexcept {
    return is_alias(address);
  }

 private:
  std::shared_ptr<BudgetState> budget_state() const {
    std::shared_lock lock(mutex_);
    return budget_;
  }

  static bool valid_copy_list(const CopyList &copies) {
    for (std::size_t i = 0; i < copies.size(); ++i) {
      if (copies[i].address == kInvalidAddress ||
          is_alias_reserved_range(copies[i].address))
        return false;
      for (std::size_t j = 0; j < i; ++j)
        if (copies[i].domain == copies[j].domain) return false;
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
  bool initialized_ = false;
  std::shared_ptr<BudgetState> budget_;
  std::unordered_map<Alias, Entry> entries_;
  std::list<Alias> candidate_order_;
  std::list<Alias>::iterator candidate_cursor_ = candidate_order_.end();
  Alias next_alias_id_ = 1;
};

}  // namespace starfish::cache::design2::temporary_replica
