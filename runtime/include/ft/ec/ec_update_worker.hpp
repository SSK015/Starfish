#pragma once
#include "ft/ec/small_object_stripe.hpp"
#include "ft/ec/ec_update_protocol.hpp"
#include "ft/policy/behavior_group_policy.hpp"
#include "transport/rdma/ec/ec_update_client.hpp"
#include <array>
#include <atomic>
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
    std::array<Exchange *, rdma::ec_update::kSlots> items{};
  };
  std::vector<Batch> batches_;
  size_t unsent_ = 0;

 public:
  explicit PhaseBatches(size_t endpoints) : batches_(endpoints) {}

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

  template <class Dead>
  bool complete(Dead &&dead) {
    bool done = true;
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
      if (b.drained != b.count) done = false;
    }
    return done;
  }
};

struct Transaction {
  SmallObjectStripeManager::EcUpdateReservation reservation;
  void *source = nullptr;
  uint64_t generation = 0;
  bool prepared = false;
  uint8_t prepared_mask = 0;
};
// Heap-allocated once per logical evacuator. No global assembly queue, per-
// object allocation, shared candidate pool, or new scheduler yield is needed.
struct Worker {
  PhaseBatches phase{static_cast<size_t>(::starfish::get_config().server_count)};
  std::array<Transaction, rdma::ec_update::kSlots> transactions{};
  std::array<uint64_t, rdma::ec_update::kSlots> generations{};
  size_t count = 0;
  uint64_t committed = 0, aborted = 0, payload_bytes = 0;
  uint64_t request_bytes = 0, phases = 0;
  uint64_t batched_fresh = 0, pressure_probes = 0;

  // A probing writer returns false only on a capacity refusal *before*
  // consumption. Under pressure try a hole once, then let the ordinary
  // fresh writer drive completions and handle its normal backpressure.
  template <class Fresh, class Update>
  bool stage_batched(Fresh &&fresh, Update &&update) {
    if (fresh(/*allow_rejection=*/true)) {
      ++batched_fresh;
      return true;
    }
    ++pressure_probes;
    return update(/*pressure=*/true) || fresh(/*allow_rejection=*/false);
  }
};
}  // namespace starfish::cache::ec_update_runtime
