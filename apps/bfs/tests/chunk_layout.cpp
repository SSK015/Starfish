#include "data_structure/chunked_graph.hpp"

#include <cassert>
#include <cstddef>
#include <limits>
#include <new>

int main() {
    using G = starfish::ChunkedGraph<false>;
    using List = G::EdgeList;
    using Header = G::EdgeListChunkHeader;
    constexpr unsigned first = sizeof(Header);
    constexpr unsigned second = first + sizeof(List) + sizeof(G::edge_t);
    constexpr unsigned end = second + sizeof(List);
    alignas(Header) std::byte storage[end]{};
    auto* h = new (storage) Header;
    h->count = 2;
    h->size_in_bytes = end;
    auto* a = new (storage + first) List{1, 1};
    auto* b = new (storage + second) List{2, 0};
    std::vector<G::EdgeListRef> refs{{0, first, 0}, {1, first, 1},
                                     {1, second, 0}, {2, first, 1}};
    auto valid = [&] { return G::valid_chunk_layout(1, 3, h, end, refs); };
    assert(valid());
    assert(!G::valid_chunk_layout(0, 3, h, end, refs));
    assert(!G::valid_chunk_layout(1, 3, h, end - 1, refs));
    b->vertex_id = 1;
    assert(!valid());
    b->vertex_id = 2;
    h->count = 1;
    h->size_in_bytes = second;
    assert(!valid());  // Silent truncation, including an isolated vertex.
    h->count = 2;
    h->size_in_bytes = end;
    refs[2].offset++;
    assert(!valid());
    refs[2].offset--;
    a->degree = refs[1].degree = std::numeric_limits<G::degree_t>::max();
    assert(!valid());
    a->degree = refs[1].degree = 1;
    refs.pop_back();
    assert(G::valid_chunk_layout(1, 2, h, end, refs));

    // A high-degree vertex zero requires a larger first allocation, not
    // an empty leading chunk followed by the real list at index one.
    constexpr unsigned degree = 1024;
    constexpr unsigned large_bytes = first + sizeof(List) + degree * sizeof(G::edge_t);
    alignas(Header) std::byte large_storage[large_bytes]{};
    auto* large = new (large_storage) Header;
    new (large_storage + first) List{0, degree};
    large->size_in_bytes = large_bytes;
    large->count = 1;
    std::vector<G::EdgeListRef> single{{0, first, degree}};
    assert(G::valid_chunk_layout(0, 1, large, large_bytes, single));
    single[0].chunk_idx = 1;
    assert(!G::valid_chunk_layout(1, 2, large, large_bytes, single));
    Header empty;
    assert(!G::valid_chunk_layout(0, 2, &empty, sizeof(empty), single));
}
