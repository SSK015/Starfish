#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nq_layout {

// The runtime fills its resident regions in allocation order. For uniform
// starts on an undirected graph, a degree-d vertex is read as a neighbor
// d times as often as a degree-one vertex. Use that property only when
// ordering allocations. The cache still decides the actual placement.
struct Layout {
    std::size_t resident_min = 0;
    std::size_t tail_min = 0;
};

// Estimate the two cutoffs from physical block sizes. A whole degree class
// crosses a cutoff together, so the number of resident bytes is not a promise.
// There is no vertex permutation or degree cache left in the query loop.
template <class Graph, class BlockBytes>
Layout plan(const Graph& graph, std::size_t resident_bytes,
            std::size_t local_bytes, BlockBytes block_bytes) {
    if (!resident_bytes || resident_bytes >= local_bytes) return {};
    std::vector<std::size_t> counts;
    for (const auto& list : graph) {
        const auto degree = list.size();
        if (degree >= counts.size()) counts.resize(degree + 1);
        ++counts[degree];
    }
    Layout layout;
    std::size_t used = 0;
    for (std::size_t d = counts.size(); d-- > 0;) {
        if (!counts[d]) continue;
        const auto bytes = block_bytes(d);
        if (!bytes) throw std::invalid_argument("zero adjacency footprint");
        // Saturate at the local budget without overflowing a product.
        if (counts[d] > (local_bytes - used) / bytes)
            used = local_bytes;
        else
            used += counts[d] * bytes;
        if (!layout.resident_min && used >= resident_bytes)
            layout.resident_min = d;
        if (used >= local_bytes) {
            layout.tail_min = d;
            break;
        }
    }
    return layout;
}

// Stable within each band, with the original vertex IDs. Build small lists
// before the largest remaining streaming lists to avoid leaving millions
// of small dirty objects for the first eviction round of the query phase.
template <class Graph, class Emit>
void visit(const Graph& graph, Layout layout, Emit emit) {
    if (!layout.resident_min) {
        for (std::size_t i = 0; i < graph.size(); ++i) emit(i);
        return;
    }
    for (std::size_t i = 0; i < graph.size(); ++i)
        if (graph[i].size() >= layout.resident_min) emit(i);
    for (std::size_t i = 0; i < graph.size(); ++i)
        if (graph[i].size() < layout.tail_min) emit(i);
    for (std::size_t i = 0; i < graph.size(); ++i) {
        const auto d = graph[i].size();
        if (layout.tail_min <= d && d < layout.resident_min) emit(i);
    }
}

}  // namespace nq_layout
