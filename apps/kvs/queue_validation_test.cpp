#include "queue_validation.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <latch>
#include <thread>

namespace {
struct TestScope {
    static inline std::atomic<unsigned> live{0};
    TestScope() { ++live; }
    ~TestScope() { --live; }
};

using Receipt = kvs_validation::Receipt<TestScope>;
using Value = std::array<uint64_t, 3>;

// Hold the stripe until the eviction barrier has observed no old scopes.
// A waiter that entered first would prevent the holder from making progress.
struct HeldStripe {
    std::latch waiting{1};
    std::latch release{1};
    void lock() {
        waiting.count_down();
        release.wait();
    }
    void unlock() { assert(TestScope::live == 0); }
};

struct Descriptor {
    const unsigned& key;
    Value& expected;
    uint64_t version;
    std::size_t lane;
    uint64_t started;
};

void test_retry_schedule() {
    // Begin in lane 4 rather than at the start of the producer's range.
    // One complete miss, followed by a retry accepted in the other lane.
    std::size_t next = 4;
    unsigned attempts = 0, yields = 0;
    auto send = [&](std::size_t lane) {
        assert(lane == 4 - attempts % 2);
        return ++attempts == 4;
    };
    assert(kvs_validation::submit_round_robin(next, 3, 5, true, send,
        [] { return false; }, [&] { ++yields; }));
    assert(next == 4 && attempts == 4 && yields == 1);

    attempts = yields = 0;
    assert(kvs_validation::submit_round_robin(next, 3, 5, false, send,
        [] { return false; }, [&] { ++yields; }));
    assert(next == 4 && attempts == 4 && yields == 3);

    // Expiry applies even between two attempts in a single round.
    attempts = yields = 0;
    assert(!kvs_validation::submit_round_robin(next, 3, 5, true, send,
        [] { return true; }, [&] { ++yields; }));
    assert(next == 3 && attempts == 1 && yields == 0);

    assert(kvs_validation::submit_round_robin(next, 3, 4, true,
        [&](std::size_t lane) { assert(lane == 3); return ++attempts == 4; },
        [] { return false; }, [&] { ++yields; }));
    assert(next == 3 && attempts == 4 && yields == 2);

    bool expired = false;
    attempts = 0;
    assert(!kvs_validation::submit_round_robin(next, 3, 4, true,
        [&](std::size_t) { return ++attempts == 2; },
        [&] { return expired; }, [&] { expired = true; }));
    assert(expired && attempts == 1);
}

void test_sync_queue() {
    using Queue = kvs_validation::SyncQueue<Descriptor, 64>;
    Queue a, b;
    unsigned key = 42;
    Value expected{};
    Descriptor generated{key, expected, 0, 0, 0};
    std::optional<Descriptor> serving, next;
    assert(a.empty() && !a.pop(serving));
    for (unsigned i = 0; i < 64; ++i) {
        generated.version = i;
        generated.started = 100 + i;
        assert(a.push(generated));
    }
    generated.version = 64;
    generated.started = 164;
    assert(!a.push(generated));
    generated.lane = 1;
    generated.started = 165;
    assert(b.push(generated));  // Same operation, next queue, new timestamp.
    assert(a.pop(serving));
    generated.lane = 0;
    generated.version = 65;
    generated.started = 166;
    assert(a.push(generated));  // The in-service request holds no ring slot.
    for (unsigned i = 1; i < 64; ++i) {
        assert(a.pop(next) && next->version == i && next->lane == 0);
        assert(next->started == 100 + i && &next->key == &key);
    }
    assert(a.pop(next) && next->version == 65 && next->started == 166 && a.empty());
    assert(b.pop(next) && next->version == 64 && next->lane == 1 &&
           next->started == 165 && b.empty());
    // Overwrite every ring position while the first descriptor remains live.
    for (unsigned i = 0; i < 256; ++i) {
        generated.version = 66 + i;
        assert(a.push(generated) && a.pop(next) && next->version == 66 + i);
    }
    assert(serving->version == 0 && serving->started == 100);
    assert(&serving->expected == &expected && &serving->key == &key);
    serving->expected[0] = 99;
    assert(next->expected[0] == 99);

    // Reuse the producer's stack immediately after each successful push.
    std::thread producer([&] {
        for (unsigned i = 0; i < 8192; ++i) {
            Descriptor item{key, expected, i, 0, 2 * i};
            while (!a.push(item)) std::this_thread::yield();
        }
    });
    for (unsigned i = 0; i < 8192; ++i) {
        while (!a.pop(next)) std::this_thread::yield();
        assert(next->version == i && next->started == 2 * i);
        assert(&next->key == &key && &next->expected == &expected);
    }
    producer.join();
    assert(a.empty());

    std::atomic_bool producer_active{true};
    std::thread final_push([&] {
        Descriptor last{key, expected, 8192, 0, 16384};
        assert(a.push(last));
        producer_active.store(false, std::memory_order_release);
    });
    while (producer_active.load(std::memory_order_acquire)) std::this_thread::yield();
    assert(!a.empty() && a.pop(next) && next->version == 8192);
    assert(a.empty());
    final_push.join();
}
}  // namespace

int main() {
    test_retry_schedule();
    test_sync_queue();
    Receipt counts;
    std::mutex lock;
    Value reference{1, 10, 77};
    Value stored = reference;
    auto read = [&](Value& out, TestScope&) {
        assert(TestScope::live == 1);
        out = stored;
        return true;
    };
    auto next = [](Value current) { ++current[0]; return current; };
    auto write = [&](const Value& in, TestScope&) {
        assert(TestScope::live == 1);
        stored = in;
        return true;
    };
    for (bool put : {false, true}) {
        HeldStripe stripe;
        Receipt waiting;
        std::thread service([&] {
            if (put) assert(waiting.put(stripe, reference, next, write));
            else assert(waiting.get(stripe, reference, read));
        });
        stripe.waiting.wait();
        assert(TestScope::live == 0);
        stripe.release.count_down();
        service.join();
        assert(TestScope::live == 0);
        assert(waiting.gets == !put && waiting.puts == put);
    }
    stored = reference = Value{1, 10, 77};
    assert(counts.get(lock, reference, read));
    assert(!counts.get(lock, reference, [](Value&, TestScope&) { return false; }));
    assert(!counts.put(lock, reference, next, [](const Value&, TestScope&) { return false; }));
    assert(reference[0] == 1 && counts.puts == 0);
    assert(counts.put(lock, reference, next, write));
    assert(reference[0] == 2 && reference == stored);
    assert(TestScope::live == 0);
    stored[0] = 1;  // well-formed but stale
    assert(!counts.get(lock, reference, read));
    stored = reference;
    stored[2] ^= 1;  // corrupt payload
    assert(!counts.get(lock, reference, read));
    assert(counts.gets == 1 && counts.puts == 1);
    stored = reference;
    std::array<Receipt, 2> receipts{};
    auto serve = [&](int id) {
        for (int i = 0; i < 10000; ++i) {
            assert(receipts[id].put(lock, reference, next, write));
            assert(receipts[id].get(lock, reference, read));
        }
    };
    std::thread a(serve, 0);
    std::thread b(serve, 1);
    a.join();
    b.join();
    assert(TestScope::live == 0);
    assert(reference == stored && stored[0] == 20002);
    for (const auto& r : receipts) assert(r.gets == 10000 && r.puts == 10000);
}
