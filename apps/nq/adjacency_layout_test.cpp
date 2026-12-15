#include "adjacency_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using Ids = std::vector<std::size_t>;
using Graph = std::vector<Ids>;

Ids order(const Graph& g, nq_layout::Layout layout) {
    Ids result;
    nq_layout::visit(g, layout, [&](std::size_t v) { result.push_back(v); });
    return result;
}

std::uint64_t query(const Graph& g, std::size_t start) {
    std::uint64_t sum = g[start].size();
    for (auto v : g[start]) sum += g[v].size();
    return sum;
}

void test_layout() {
    // Repeated edges, self loops, empty vertices and the extra sentinel.
    const Graph g{{1}, {0, 3, 3, 1, 5}, {}, {1, 1, 0}, {4}, {1, 2, 3}, {}};
    const auto cost = [](std::size_t degree) { return (degree + 1) * 8; };
    const auto layout = nq_layout::plan(g, 48, 96, cost);
    assert(layout.resident_min == 5 && layout.tail_min == 3);
    assert(order(g, layout) == Ids({1, 0, 2, 4, 6, 3, 5}));
    const auto tied = nq_layout::plan(g, 50, 72, cost);
    assert(tied.resident_min == 3 && tied.tail_min == 3);
    assert(order(g, tied) == Ids({1, 3, 5, 0, 2, 4, 6}));
    Ids original(g.size());
    std::iota(original.begin(), original.end(), 0);
    assert(order(g, nq_layout::plan(g, 0, 64, cost)) == original);
    assert(order(g, nq_layout::plan(g, 128, 128, cost)) == original);
    assert(order(g, nq_layout::plan(g, 256, 512, cost)) == original);
    assert(order({}, nq_layout::plan(Graph{}, 8, 16, cost)).empty());
    for (std::size_t budget = 1; budget <= 180; ++budget) {
        Graph stored(g.size());
        Ids counts(g.size());
        const auto current = nq_layout::plan(g, budget, budget + 33, cost);
        assert(current.tail_min <= current.resident_min);
        nq_layout::visit(g, current, [&](std::size_t v) {
            ++counts.at(v);
            stored[v] = g[v];
        });
        assert(stored == g);
        for (std::size_t i = 0; i < g.size(); ++i) {
            assert(counts[i] == 1);
            assert(query(stored, i) == query(g, i));
        }
    }
    try {
        (void)nq_layout::plan(g, 8, 16, [](std::size_t) { return 0u; });
        assert(false && "an invalid size class should be rejected");
    } catch (const std::invalid_argument&) {
    }
    const auto huge = nq_layout::plan(Graph{{0}, {1}}, 8, 64,
        [](std::size_t) { return std::numeric_limits<std::size_t>::max(); });
    assert(huge.resident_min == 1 && huge.tail_min == 1);
}
}  // namespace

int main() { test_layout(); }
