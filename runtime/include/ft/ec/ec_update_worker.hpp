#pragma once
#include "ft/ec/small_object_stripe.hpp"
#include "ft/ec/ec_update_protocol.hpp"
#include "ft/policy/behavior_group_policy.hpp"
#include "transport/rdma/ec/ec_update_client.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>
#include <ostream>
#include <vector>

namespace starfish::cache::ec_update_runtime {
// A worker can have groups open for several behaviors and granularities at
// once. Seeing a different stream does not flush those groups. Estimate each
// stream separately, but forget a sparse stream after one transaction window
// without a matching candidate. This hint never holds an object or a slot.
class BatchCost {
  using Kind = design2::behavior_group::EcGranularity;
  static constexpr size_t kGroups = design2::behavior_group::kBehaviorClassCount;
  static constexpr size_t kKinds = static_cast<size_t>(Kind::CoarsePacked);
  struct Run {
    uint64_t last = 0;
    uint32_t stride = 0;
    uint32_t members = 0;
  };
  using Runs = std::array<Run, kGroups>;
  std::array<Runs, kKinds> copies_{};
  Runs scans_{};
  uint64_t observed_ = 0;

 public:
  void reset_copy() { copies_ = {}; }
  void reset_scan() { scans_ = {}; }
  void reset() {
    reset_copy();
    reset_scan();
    observed_ = 0;
  }

  bool prefer_fresh(uint32_t group, Kind kind, size_t stride,
                    size_t slot_bytes, size_t per_shard, bool scan = false) {
    const auto id = static_cast<size_t>(kind);
    if (group >= kGroups || id == 0 || id > kKinds ||
        (scan && kind != Kind::Fine) || !stride || stride > UINT32_MAX ||
        !slot_bytes || !per_shard || per_shard > UINT32_MAX / ec_geometry::kData)
      return false;
    auto &run = scan ? scans_[group] : copies_[id - 1][group];
    if (++observed_ - run.last > rdma::ec_update::kSlots ||
        run.stride != stride) {
      run.stride = static_cast<uint32_t>(stride);
      run.members = 0;
    }
    run.last = observed_;
    if (run.members < ec_geometry::kData * per_shard) ++run.members;
    // Compare complete delta transactions with one full stripe, including
    // parity, padding and protocol headers. An isolated change tries a hole.
    return run.members > 1 &&
           run.members * rdma::ec_update::incremental_2pc_cost_bytes(stride) >=
               rdma::ec_update::full_group_write_cost_bytes(slot_bytes);
  }
};

// Built once per phase, in transaction/participant order. A stripe has
// distinct endpoints, so an endpoint receives at most one SEND per slot.
// The worker allocates these lists at startup, never on the fibre stack.
class PhaseBatches {
  using Exchange = rdma::ec_update::ClientTransport::Exchange;
  struct Batch {
    size_t drained = 0, posted = 0, count = 0;
    bool packet_peer = false;
    bool delta_checked = false;
    bool delta_peer = false;
    std::array<Exchange *, rdma::ec_update::kSlots> items{};
  };
  std::vector<Batch> batches_;
  size_t unsent_ = 0;

 public:
  explicit PhaseBatches(size_t endpoints) : batches_(endpoints) {}

  // Capability is per endpoint and survives ordinary phase resets.
  void note_capable(size_t ep) { batches_[ep].packet_peer = true; }
  bool can_pack(size_t ep) const { return batches_[ep].packet_peer; }
  bool offer_delta(size_t ep) const { return !batches_[ep].delta_checked; }
  bool can_narrow(size_t ep) const { return batches_[ep].delta_peer; }
  void note_reply(size_t ep, const rdma::ec_update::Message &m) {
    using namespace rdma::ec_update;
    if (m.status != Status::Ok) return;
    auto &b = batches_[ep];
    b.delta_checked = true;
    if (m.version == kVersion && m.reserved == delta::kCapable)
      b.delta_peer = true;
    if (m.reserved == packet::kCapable || b.delta_peer) b.packet_peer = true;
  }

  void reset() {
    for (auto &b : batches_) b.drained = b.posted = b.count = 0;
    unsent_ = 0;
  }

  void add(size_t ep, Exchange &x) {
    ASSERT(ep < batches_.size());
    auto &b = batches_[ep];
    ASSERT(b.count < b.items.size());
    b.items[b.count++] = &x;
    ++unsent_;
  }

  template <class Dead, class Post>
  void submit(Dead &&dead, Post &&post) {
    if (!unsent_) return;
    for (size_t ep = 0; ep < batches_.size(); ++ep) {
      auto &b = batches_[ep];
      if (b.posted == b.count || dead(ep)) continue;
      const size_t n = b.count - b.posted;
      const size_t accepted = post(ep, b.items.data() + b.posted, n);
      ASSERT(accepted <= n);
      b.posted += accepted;
      unsent_ -= accepted;
    }
  }

  struct Pending {
    bool live = false;
    bool dead_sends = false;
    bool done() const { return !live && !dead_sends; }
  };

  template <class Dead>
  Pending progress(Dead &&dead) {
    Pending pending;
    for (size_t ep = 0; ep < batches_.size(); ++ep) {
      auto &b = batches_[ep];
      if (b.drained == b.count) continue;
      const bool failed = dead(ep);
      if (failed && b.count != b.posted) {
        // Only the never-submitted suffix can relinquish SEND ownership
        // here. Every accepted SEND must still produce its own CQE.
        unsent_ -= b.count - b.posted;
        while (b.count != b.posted)
          b.items[--b.count]->send_done.store(true, std::memory_order_release);
      }
      // Ready flags stay set until the next phase and failures are monotone.
      // Completion order need not be FIFO: stop at the first unfinished item,
      // then resume there after polling the shared CQ again.
      while (b.drained < b.posted) {
        auto &x = *b.items[b.drained];
        if (!x.send_done.load(std::memory_order_acquire) ||
            (!failed && x.response_state.load(std::memory_order_acquire) != 3))
          break;
        ++b.drained;
      }
      if (b.drained == b.count) continue;
      // For a dead endpoint the unsent suffix was dropped above and
      // replies are optional. Only a real, accepted SEND can remain.
      if (failed) pending.dead_sends = true;
      else pending.live = true;
    }
    return pending;
  }

  template <class Dead>
  bool complete(Dead &&dead) {
    return progress(dead).done();
  }
};

// Do not hide a COMMIT rejection behind a later endpoint failure. Once
// SEND ownership drains, either consume the matching reply, or, only for
// a fenced endpoint, close a still-empty mailbox against the CQ poller.
// Use the same ticket as normal rearming. The status flag alone does
// not arbitrate ownership against a delayed CQ poller.
template <class Dead, class Record>
bool confirm_commit(rdma::ec_update::ClientTransport::Exchange &x, size_t ep,
                    Dead dead, Record record) {
  ASSERT(x.send_done.load(std::memory_order_acquire));
  auto state = x.response_state.load(std::memory_order_acquire);
  if (state != 3) {
    if (!dead(ep)) return false;
    if (rdma::ec_update::ClientTransport::close_reply(x)) return true;
    if (x.response_state.load(std::memory_order_acquire) != 3) return false;
  }
  record(x.reply);
  return x.reply.status == rdma::ec_update::Status::Ok;
}

struct Transaction {
  SmallObjectStripeManager::EcUpdateReservation reservation;
  void *source = nullptr;
  uint64_t generation = 0;
  uint32_t logical_behavior = 0;
  bool fine_delta = false;
  bool prepared = false;
  uint8_t prepared_mask = 0;

  bool participates(rdma::ec_update::Op op, size_t p) const {
    using rdma::ec_update::Op;
    switch (op) {
      case Op::DataPrepare: return p == 0;
      case Op::ParityPrepare: return p != 0 && prepared_mask == 1;
      case Op::Abort: return !prepared && (prepared_mask & (1u << p));
      case Op::Commit: return prepared;
    }
    return false;
  }
};

// Owner-local counters. A poll may serve both halves, so phase stalls are
// observations of unfinished halves, not independent time measurements.
struct OverlapDiagnostics {
  uint64_t single = 0, dual = 0, polls = 0, dual_polls = 0, mixed_polls = 0;
  uint64_t no_transition = 0, posts = 0, short_posts = 0, fences = 0;
  uint64_t dead_drains = 0;
  uint64_t ahead = 0, scan_polls = 0, scan_completions = 0, queued = 0;
  uint64_t before_wait = 0, cancelled = 0;
  uint64_t partial_wait_batches = 0, partial_wait_objects = 0;
  std::array<uint64_t, 4> starts{}, stalls{};

  OverlapDiagnostics &operator+=(const OverlapDiagnostics &other) {
    single += other.single;
    dual += other.dual;
    polls += other.polls;
    dual_polls += other.dual_polls;
    mixed_polls += other.mixed_polls;
    no_transition += other.no_transition;
    posts += other.posts;
    short_posts += other.short_posts;
    fences += other.fences;
    dead_drains += other.dead_drains;
    ahead += other.ahead;
    scan_polls += other.scan_polls;
    scan_completions += other.scan_completions;
    queued += other.queued;
    before_wait += other.before_wait;
    partial_wait_batches += other.partial_wait_batches;
    partial_wait_objects += other.partial_wait_objects;
    cancelled += other.cancelled;
    for (size_t i = 0; i < starts.size(); ++i) {
      starts[i] += other.starts[i];
      stalls[i] += other.stalls[i];
    }
    return *this;
  }

  friend std::ostream &operator<<(std::ostream &os, const OverlapDiagnostics &s) {
    os << "ec_update_overlap_work basis=batch_start single=" << s.single
       << " dual=" << s.dual << " polls=" << s.polls
       << " dual_polls=" << s.dual_polls << " mixed_polls=" << s.mixed_polls
       << " no_transition=" << s.no_transition << " posts=" << s.posts
       << " short_posts=" << s.short_posts << " fence_passes=" << s.fences
       << " dead_drains=" << s.dead_drains << " ahead=" << s.ahead
       << " scan_polls=" << s.scan_polls
       << " scan_completions=" << s.scan_completions
       << " queued_at_retire=" << s.queued << " before_wait=" << s.before_wait
       << " cancelled_unsent=" << s.cancelled
       << " partial_wait_batches=" << s.partial_wait_batches
       << " partial_wait_objects=" << s.partial_wait_objects;
    constexpr const char *names[] = {"data", "parity", "commit", "abort"};
    for (size_t i = 0; i < s.starts.size(); ++i)
      os << ' ' << names[i] << "_starts=" << s.starts[i] << ' '
         << names[i] << "_stalls=" << s.stalls[i];
    return os;
  }
};

// Two disjoint ranges of the SAME owner's exchange bank. There is no new
// transport identity, scheduler yield, or transaction left in flight across
// a flush boundary. The owner alone advances the protocol. CQ pollers still
// only publish matching replies and release accepted SEND ownership.
class UpdatePipeline {
  using Op = rdma::ec_update::Op;
  using Clock = std::chrono::steady_clock;
  static constexpr size_t kSlots = rdma::ec_update::kSlots;
  static constexpr size_t kParticipants = rdma::ec_update::kParticipantCount;
  static constexpr size_t kWidth = kSlots / 2;
  static_assert(kSlots == 2 * kWidth && kWidth > 0);

 public:
  struct Window {
    PhaseBatches batch;
    size_t first = 0, limit = 0;
    Op op = Op::DataPrepare;
    bool done = true;
    Clock::time_point deadline{}, drain_until{};
    explicit Window(size_t endpoints) : batch(endpoints) {}

    void start_deadline(Clock::time_point now) {
      deadline = now + std::chrono::seconds(30);
      drain_until = Clock::time_point::min();
    }

    // One bounded grace per phase, regardless of who fenced the QP.
    // Never move the deadline for live participants. Even if first
    // observed late, the final limit is at most phase start + 60s.
    bool observe_dead_send(Clock::time_point now) {
      if (drain_until != Clock::time_point::min()) return false;
      drain_until = (now < deadline ? now : deadline) + std::chrono::seconds(30);
      return true;
    }

    bool may_drain(Clock::time_point now) const { return now < drain_until; }
  };

 private:
  Window windows_[2];
  size_t remaining_ = 0;
  size_t running_count_ = 0;

 public:
  explicit UpdatePipeline(size_t endpoints)
      : windows_{Window(endpoints), Window(endpoints)} {}

  // Negotiation belongs to the endpoint, not the half which saw its ACK.
  void note_capable(size_t ep) { windows_[0].batch.note_capable(ep); }
  bool can_pack(size_t ep) const { return windows_[0].batch.can_pack(ep); }
  bool offer_delta(size_t ep) const { return windows_[0].batch.offer_delta(ep); }
  bool can_narrow(size_t ep) const { return windows_[0].batch.can_narrow(ep); }
  void note_reply(size_t ep, const rdma::ec_update::Message &m) {
    windows_[0].batch.note_reply(ep, m);
  }

  // The transport-specific callbacks use absolute physical slot indices.
  // ack() accepts a fenced participant only when resolving ABORT. COMMIT
  // validation and publication stay in the caller after BOTH halves drain.
  struct NoObserver {
    void operator()() const noexcept {}
  };
  template <class Dead, class Arm, class Post, class Poll, class Fence,
            class Ack, class Encode, class Now, class Observer = NoObserver>
  // A zero budget issues the initial sends. A bounded call preserves both
  // windows, including accepted prefixes and the original deadlines. Only
  // this logical owner may resume the same transaction bank. No callback
  // or stack address survives a call.
  bool drain(std::array<Transaction, kSlots> &tx, size_t count,
             OverlapDiagnostics &stats, Dead dead, Arm arm, Post post,
             Poll poll, Fence fence, Ack ack, Encode encode, Now now,
             size_t polls_left = std::numeric_limits<size_t>::max(),
             Observer on_transition = {}) {
    ASSERT(count <= kSlots && (!remaining_ || count == running_count_));
    if (!count) return true;
    const size_t used = count > kWidth ? 2 : 1;

    auto submit = [&](Window &w) {
      w.batch.submit(dead, [&](size_t ep, auto **pending, size_t n) {
        const size_t accepted = post(ep, pending, n);
        ++stats.posts;
        stats.short_posts += accepted != n;
        return accepted;
      });
    };
    auto start = [&](Window &w, Op op) {
      w.op = op;
      w.batch.reset();
      for (size_t i = w.first; i < w.limit; ++i)
        for (size_t p = 0; p < kParticipants; ++p)
          if (tx[i].participates(op, p)) arm(w, i, p);
      ++stats.starts[static_cast<size_t>(op) - 1];
      w.start_deadline(now());
      on_transition();
      submit(w);  // Do not wait for the other half to construct requests.
    };

    if (!remaining_) {
      if (used == 2) ++stats.dual;
      else ++stats.single;
      remaining_ = used;
      running_count_ = count;
      for (size_t j = 0; j < used; ++j) {
        auto &w = windows_[j];
        w.first = j * kWidth;
        w.limit = j + 1 == used ? count : kWidth;
        w.done = false;
        start(w, Op::DataPrepare);
      }
    }
    while (remaining_) {
      if (!polls_left) return false;
      --polls_left;
      poll();
      ++stats.polls;
      if (remaining_ == 2) {
        ++stats.dual_polls;
        stats.mixed_polls += windows_[0].op != windows_[1].op;
      }
      bool advanced = false;
      const auto timestamp = now();
      for (size_t j = 0; j < used; ++j) {
        auto &w = windows_[j];
        if (w.done) continue;
        auto pending = w.batch.progress(dead);
        if (!pending.done()) {
          ++stats.stalls[static_cast<size_t>(w.op) - 1];
          if (pending.dead_sends && w.observe_dead_send(timestamp)) {
            ++stats.dead_drains;
            on_transition();
          }
          if (timestamp < w.deadline) {
            if (pending.live) submit(w);  // Retry only the unposted suffix.
            continue;
          }
          if (pending.live) {
            // The live deadline expired. This phase must finish, enter
            // bounded CQ drain or fail after this single fence attempt.
            on_transition();
            if (fence(w)) ++stats.fences;
            // The final ACK or an external fence can race the timeout scan.
            pending = w.batch.progress(dead);
            if (pending.dead_sends && w.observe_dead_send(timestamp)) {
              ++stats.dead_drains;
              on_transition();
            }
          }
          if (!pending.done()) {
            if (pending.live || !w.may_drain(timestamp))
              ERROR("ec_update: fenced QP failed to drain");
            continue;
          }
        }
        advanced = true;
        if (w.op == Op::DataPrepare) {
          for (size_t i = w.first; i < w.limit; ++i)
            if (ack(i, 0, w.op)) tx[i].prepared_mask = 1;
          encode(w.first, w.limit);
          start(w, Op::ParityPrepare);
        } else if (w.op == Op::ParityPrepare) {
          bool abort_needed = false;
          for (size_t i = w.first; i < w.limit; ++i) {
            auto &t = tx[i];
            if (!(t.prepared_mask & 1)) continue;
            for (size_t p = 1; p < kParticipants; ++p)
              if (ack(i, p, w.op)) t.prepared_mask |= 1u << p;
            t.prepared = t.prepared_mask == ((1u << kParticipants) - 1u);
            abort_needed |= !t.prepared;
          }
          start(w, abort_needed ? Op::Abort : Op::Commit);
        } else if (w.op == Op::Abort) {
          for (size_t i = w.first; i < w.limit; ++i)
            for (size_t p = 0; p < kParticipants; ++p)
              if (tx[i].participates(w.op, p) && !ack(i, p, w.op))
                ERROR("ec_update: prepared participant refused ABORT");
          start(w, Op::Commit);
        } else {
          // A COMMIT decision is irrevocable, including after peer loss.
          ASSERT(w.op == Op::Commit);
          w.done = true;
          --remaining_;
          on_transition();
        }
      }
      stats.no_transition += !advanced;
    }
    running_count_ = 0;
    return true;
  }
};

// One transport bank and one reservation-only bank per logical evacuator.
// Staging never writes a request, advances a transport generation or borrows
// another owner's bank. A queued transaction already owns its group pending
// bit and source. Promotion does not copy or reacquire either resource.
class ReservationQueue {
  static constexpr size_t kSize = rdma::ec_update::kSlots;
  using Batch = std::array<Transaction, kSize>;
  Batch banks_[2]{};
  std::array<uint64_t, kSize> generations_{};
  const void *staging_source_ = nullptr;
  size_t active_ = 0, queued_ = 0;
  unsigned front_ = 0;
  unsigned until_poll_ = 0;

 public:
  size_t active() const { return active_; }
  size_t queued() const { return queued_; }
  size_t pending() const { return active_ + queued_; }
  bool full() const { return queued_ == kSize; }
  Batch &transactions() { return banks_[front_]; }

  // During try_evict a borrowed direct, split or replica source can
  // block behind this queue before it acquires its own reservation.
  void set_staging_source(const void *data) { staging_source_ = data; }

  // Inspected by the owner only, while both banks are stable.
  bool holds(const void *source) const {
    if (!source) return false;
    if (staging_source_ == source) return true;
    for (size_t i = 0; i < active_; ++i)
      if (banks_[front_][i].source == source) return true;
    for (size_t i = 0; i < queued_; ++i)
      if (banks_[1 - front_][i].source == source) return true;
    return false;
  }
  Transaction &append() {
    ASSERT(!full());
    return banks_[1 - front_][queued_++];
  }

  void promote() {
    ASSERT(!active_ && queued_);
    front_ = 1 - front_;
    active_ = queued_;
    queued_ = 0;
    until_poll_ = 8;
    for (size_t i = 0; i < active_; ++i) {
      if (++generations_[i] == 0)
        ERROR("ec_update: transaction generation exhausted");
      transactions()[i].generation = generations_[i];
    }
  }
  // Called after an unlocked object visit, including misses and clean
  // objects. A sparse run therefore cannot starve a previous full batch.
  bool poll_due() {
    if (!active_ || --until_poll_) return false;
    until_poll_ = 8;
    return true;
  }
  // Exceptional path. All active reservations have already reached a
  // terminal decision. Cancel only the NOT-YET-SENT reservations before any
  // fresh writer can wait for space. No source borrow is dropped by cancel.
  template <class Cancel, class Restage>
  void fallback(Cancel cancel, Restage restage) {
    auto &waiting = banks_[1 - front_];
    for (size_t i = 0; i < queued_; ++i) cancel(waiting[i]);
    for (size_t i = 0; i < active_; ++i) {
      auto &tx = transactions()[i];
      if (!tx.source) continue;  // committed and published
      ASSERT(!tx.prepared);
      restage(tx);
      tx = {};
    }
    for (size_t i = 0; i < queued_; ++i) {
      restage(waiting[i]);
      waiting[i] = {};
    }
    queued_ = 0;
  }
  // At a blocking boundary the owner must finish BOTH banks. The first
  // callback can cancel and restage the waiting bank on failure, so test
  // queued() after it returns, not from a snapshot taken beforehand.
  template <class Drive>
  void drain_all(Drive drive) {
    if (active_) drive();
    if (queued_) drive();
    ASSERT(!pending());
  }
  void retire() {
    ASSERT(active_);
    active_ = 0;
  }
};

struct Flight {
  size_t client = 0, qp = 0;
  uint64_t bytes_before = 0, replies = 0;
  size_t fine_count = 0;
  bool in_work = false;
  OverlapDiagnostics sample{};
};

// Polling the CQ at the deadline may itself release a borrowed source.
// Recheck only on expiry. This neither extends the deadline nor clears a pin.
template <class Borrowed>
bool source_wait_expired(std::chrono::steady_clock::time_point now,
                         std::chrono::steady_clock::time_point deadline,
                         Borrowed borrowed) {
  return now >= deadline && borrowed();
}

// Only a mutator blocked on a borrow registers a stack waiter. The
// owner does not publish pointers into its transaction arrays. Both halves
// and the queued bank retire in order, so a phase transition is progress
// for every dependent source. Repeated polls, short posts, new reservations
// and other owners cannot refresh the watchdog.
class SourceWaiters {
  using Clock = std::chrono::steady_clock;
  static constexpr auto kTimeout = std::chrono::seconds(30);

 public:
  class Wait {
    friend class SourceWaiters;
    SourceWaiters *set_;
    const void *source_;
    Wait *next_{};
    Clock::time_point last_;      // protected by the registry mutex
    Clock::time_point deadline_;  // read and written by this waiter alone

   public:
    Wait(SourceWaiters *set, const void *source,
         Clock::time_point now = Clock::now())
        : set_(set), source_(source), last_(now), deadline_(now + kTimeout) {
      if (!set_) return;
      std::lock_guard lock(set_->mutex_);
      next_ = set_->first_;
      set_->first_ = this;
      set_->active_.store(true, std::memory_order_release);
    }
    Wait(const Wait &) = delete;
    Wait &operator=(const Wait &) = delete;
    ~Wait() {
      if (!set_) return;
      std::lock_guard lock(set_->mutex_);
      auto **p = &set_->first_;
      while (*p != this) p = &(*p)->next_;
      *p = next_;
      if (!set_->first_) set_->active_.store(false, std::memory_order_release);
    }

    template <class Borrowed>
    bool expired(Clock::time_point now, Borrowed borrowed) {
      if (now < deadline_) return false;
      if (!set_) return borrowed();
      // Use the owner's actual event time, never the time when a
      // descheduled waiter finally noticed it. Recheck the borrow after
      // polling: that poll could itself have completed publication.
      std::lock_guard lock(set_->mutex_);
      deadline_ = last_ + kTimeout;
      return source_wait_expired(now, deadline_, borrowed);
    }
  };

  template <class Now>
  void transition(const ReservationQueue &queue, Now now) {
    transition(queue, now, [](const void *) { return false; });
  }

  template <class Now, class Unposted>
  void transition(const ReservationQueue &queue, Now now, Unposted unposted) {
    if (!active_.load(std::memory_order_acquire)) return;
    const auto event = now();
    // No I/O, yield or allocator entry while holding this mutex.
    std::lock_guard lock(mutex_);
    for (auto *w = first_; w; w = w->next_)
      if (event > w->last_ &&
          (queue.holds(w->source_) || unposted(w->source_)))
        w->last_ = event;
  }

 private:
  std::mutex mutex_;
  Wait *first_ = nullptr;
  std::atomic<bool> active_{false};
};

// Heap-allocated once per logical evacuator. No global assembly queue, per-
// object allocation, shared candidate pool, or new scheduler yield is needed.
struct Worker {
  UpdatePipeline pipeline{static_cast<size_t>(::starfish::get_config().server_count)};
  OverlapDiagnostics overlap;
  ReservationQueue queue;
  Flight flight;
  bool scanning = false;
  bool driving = false;
  uint64_t committed = 0, aborted = 0, payload_bytes = 0;
  uint64_t request_bytes = 0, phases = 0;
  uint64_t work_request_bytes = 0, work_response_bytes = 0;
  uint64_t work_commits = 0, work_batches = 0, work_fine_deltas = 0;
  uint64_t work_reassigned = 0;
  uint64_t work_short_data = 0, work_unchanged_data = 0;
  uint64_t work_short_parity = 0;
  uint64_t work_data_saved = 0, work_parity_saved = 0;
  SmallObjectStripeManager::WholeProbeStats whole_probes{};
  uint64_t batched_fresh = 0, pressure_probes = 0;

  // A split object may have spent part of its own retry budget before
  // blocking behind a prior update. Exclude just that owner's actual drain,
  // including any fault handling. Never restart the split timeout on retry.
  template <class Drive, class Now>
  void settle_before_wait(std::chrono::steady_clock::time_point *split_deadline,
                          Drive drive, Now now) {
    if (driving || !scanning || !queue.pending()) return;
    if (!split_deadline) return queue.drain_all(drive);
    const auto before = now();
    queue.drain_all(drive);
    *split_deadline += now() - before;
  }

  // A probing writer returns false only on a capacity refusal *before*
  // consumption. Under pressure try a hole once, then let the ordinary
  // fresh writer drive completions and handle its normal backpressure.
  template <class Fresh, class Update>
  bool stage_batched(Fresh &&fresh, Update &&update, bool dense = true) {
    if (fresh(/*allow_rejection=*/true)) {
      if (dense) ++batched_fresh;
      return true;
    }
    ++pressure_probes;
    return update(/*pressure=*/true) || fresh(/*allow_rejection=*/false);
  }
};
}  // namespace starfish::cache::ec_update_runtime
