#pragma once

#include <atomic>
#include <cstdint>

namespace starfish::cache::detail {

// One legacy owned-batch round. Only the eviction master opens and closes
// the window, and the marking side can join it once, after the epoch flip.
// The winner of close vs. claim determines whether there is a tail to join.
class OwnedBatchHandoff {
  enum class State : uint8_t { Starting, Open, Claimed, Closed };
  std::atomic<State> state_{State::Starting};

 public:
  std::atomic_bool stop{false};

  void offer() { state_.store(State::Open, std::memory_order_release); }

  bool claim() {
    State expected = State::Open;
    return state_.compare_exchange_strong(expected, State::Claimed,
                                          std::memory_order_acq_rel);
  }

  bool close() {
    stop.store(true, std::memory_order_release);
    return state_.exchange(State::Closed, std::memory_order_acq_rel) ==
           State::Claimed;
  }
};

}  // namespace starfish::cache::detail
