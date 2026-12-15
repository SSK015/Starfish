#pragma once

#include <boost/lockfree/spsc_queue.hpp>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>

namespace kvs_validation {

// Each synchronous lane has one generator and one service fibre. Copy the
// descriptor (including its references) out before making the slot reusable.
// The request is not assignable because it refers to the independent oracle.
template<class Request, std::size_t Capacity>
class alignas(64) SyncQueue {
    using Slot = std::optional<Request>;
    boost::lockfree::spsc_queue<Slot, boost::lockfree::capacity<Capacity>> queue_;

public:
    bool push(const Request& request) { return queue_.push(request); }
    bool empty() { return queue_.empty(); }
    bool pop(Slot& out) {
        auto copy = [&](const Slot& slot) { out.emplace(*slot); };
        return queue_.consume_one(copy);
    }
};

// The producer owns [first, end). A failed push does not consume a
// request or its sequence number. Try each lane once before yielding on
// synchronous queues, even when the first attempted lane is not 'first'.
// Non-synchronous servers preserve their per-attempt scheduling point.
template<class Send, class Expired, class Yield>
bool submit_round_robin(std::size_t& next, std::size_t first, std::size_t end,
                        bool synchronous, Send send, Expired expired, Yield yield) {
    const auto start = next;
    for (;;) {
        const bool sent = send(next);
        next = next + 1 == end ? first : next + 1;
        if (sent) return true;
        if (expired()) return false;
        if (!synchronous || next == start) {
            yield();
            if (expired()) return false;
        }
    }
}

// One counter per service queue. The caller supplies a shared lock stripe
// selected by key, so both the table operation and its independent host
// reference have the same ordering across all queues. Enter the cache
// scope only after acquiring the stripe. A lock holder may be waiting
// for eviction, which needs all old scopes (including waiters) to exit.
template<class Scope>
struct Receipt {
    uint64_t gets = 0;
    uint64_t puts = 0;

    template<class Lock, class Value, class Read>
    bool get(Lock& lock, const Value& expected, Read read) {
        std::lock_guard guard(lock);
        Value actual;
        Scope scope;
        if (!read(actual, scope) || !(actual == expected)) return false;
        ++gets;
        return true;
    }

    template<class Lock, class Value, class Update, class Write>
    bool put(Lock& lock, Value& expected, Update update, Write write) {
        std::lock_guard guard(lock);
        Value next = update(expected);
        Scope scope;
        if (!write(next, scope)) return false;
        expected = next;
        ++puts;
        return true;
    }
};

}  // namespace kvs_validation
