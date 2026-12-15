#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>
#include "test/fixed_size_string.hpp"
#include "profiling/wc_object_diag.hpp"
#include "data_structure/concurrent_hashmap.hpp"

// Keep the local-only table in a separate binary from the RDMA cache
// types. A single-threaded local operation cannot miss or wait on a lock.
namespace starfish::profile {
bool working = false;
ThreadLocalProfileData &get_tlpd() { std::abort(); }
}  // namespace starfish::profile

namespace {
struct Key {
    uint32_t id;
    uint16_t home;
    uint16_t tag;
    bool operator==(const Key &) const = default;
};
struct Hash {
    size_t operator()(Key key) const noexcept {
        return (size_t{key.tag} << (sizeof(size_t) * 8 - 16)) | key.home;
    }
};
using Map = starfish::ConcurrentHashMap<Key, uint32_t, Hash>;
using Scope = starfish::RootDereferenceScope;

struct FrameContext {
    Map *map;
    Key key;
    bool accepted = false;
    const Key *get_key() const { return &key; }
    uint32_t get_value() const { return key.id; }
    Map *get_hash_map() const { return map; }
    void make_result(bool ok) { accepted = ok; }
};

void check_initial_input(unsigned seed) {
    using K = starfish::FixedSizeString<32>;
    using V = starfish::FixedSizeString<478>;
    std::srand(seed);
    std::vector<std::pair<K, V>> reference;
    for (size_t i = 0; i < 1024; ++i) {
        auto key = K::random();
        reference.emplace_back(key, V::random());
    }
    std::srand(seed);
    starfish::InitialDataRandom stream;
    for (auto& [key, value] : reference) {
        assert(K::random(stream) == key);
        assert(V::random(stream) == value);
    }
#if defined(__GLIBC__) && defined(__USE_MISC)
    assert(stream.local() == (seed == 1));
#else
    assert(!stream.local());
#endif
}

void check_insert_and_relocation(auto insert) {
    Map map(6);
    Scope scope;
    ON_MISS_BEGIN
    ON_MISS_END
    auto check = [&](Key key, uint32_t want) {
        uint32_t got = 0;
        assert(map.get(key, &got, __on_miss__, scope, true) && got == want);
        assert(map.get(key, &got, scope) && got == want);
    };
    auto first = [](uint16_t i) -> Key {
        return {i + 1u, i, static_cast<uint16_t>(0xaa00 + i)};
    };
    // Slots 0..31 are full. A second entry with home 0 must displace
    // home 1's original entry to slot 32, at the edge of its neighborhood.
    for (uint16_t i = 0; i < 32; ++i) insert(map, first(i), scope);
    Key second{100, 0, 0xbb00};
    insert(map, second, scope);
    for (uint16_t i = 0; i < 32; ++i) check(first(i), i + 1);
    uint32_t got = 0;
    Map::reset_deref_counts();
    assert(!map.get({99, 0, 0xcc00}, &got, __on_miss__, scope, true));
    assert(Map::local_deref_count() == 0);
    assert(map.get(second, &got, __on_miss__, scope, true) && got == 100);
    assert(Map::local_deref_count() == 1);
    Map::reset_deref_counts();
    assert(map.update_known_present(second, 200, __on_miss__, scope));
    assert(Map::local_deref_count() == 1);
    check(second, 200);
    assert(map.update_known_present(first(1), 201, __on_miss__, scope));
    check(first(1), 201);
    // Same hash, different key. Both must be independently updatable.
    Key collision{101, 0, second.tag};
    insert(map, collision, scope);
    Map::reset_deref_counts();
    assert(map.update_known_present(collision, 203, __on_miss__, scope));
    assert(Map::local_deref_count() == 3);
    check(second, 200);
    check(collision, 203);
    assert(map.put(collision, 202, scope));
    check(second, 200);
    check(collision, 202);
    assert(map.size == 34);
    assert(map.remove(second, scope));
    Key reuse{102, 0, 0};
    insert(map, reuse, scope);
    check(reuse, 102);
    assert(map.update_known_present(reuse, 204, __on_miss__, scope));
    check(reuse, 204);
    assert(!map.get(second, &got, __on_miss__, scope, true));
    check(collision, 202);
    assert(map.size == 34);
}
}  // namespace

int main() {
    check_initial_input(1);
    check_initial_input(919);
    assert(setenv("FARLIB_HASHMAP_DEREF_STATS", "1", 1) == 0);
    check_insert_and_relocation([](Map &map, Key key, Scope &scope) {
        assert(map.put(key, key.id, scope));
    });
    check_insert_and_relocation([](Map &map, Key key, Scope &scope) {
        Map::PutFrame<FrameContext> frame{};
        frame.map = &map;
        frame.key = key;
        frame.init();
        assert(frame.run(scope) && frame.accepted);
    });
    check_insert_and_relocation([](Map &map, Key key, Scope &scope) {
        Map::PutContext<> context(&map, key, key.id);
        assert(context.run(scope));
    });
}
