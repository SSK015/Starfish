#include "../graph_input/graph_loader.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {
using Graph = std::vector<std::vector<std::uint64_t>>;

struct TestAffinity {
    void apply(const char*, std::size_t, bool) const {}
    void report_phase(const char*, std::size_t, std::size_t, int) const {}
};

void check_runs(std::size_t count) {
    std::vector<graph_input::SortedShard> runs(count);
    std::set<std::uint64_t> seen;
    for (std::size_t i = 0; i < count; ++i) {
        if (i % 3 == 1) continue;
        runs[i].vertices = {0, i + 1, std::numeric_limits<std::uint64_t>::max()};
        seen.insert(runs[i].vertices.begin(), runs[i].vertices.end());
        runs[i].edges.push_back({i + 1, 0});
    }
    const auto ids = graph_input::merge_vertices(runs, [](const auto&, const auto&) {});
    assert(std::equal(ids.begin(), ids.end(), seen.begin(), seen.end()));
    for (std::size_t i = 0; i < count; ++i) {
        assert(runs[i].vertices.empty());
        if (i % 3 == 1) continue;
        assert(runs[i].edges.size() == 1);
        assert(runs[i].edges.front().source == i + 1);
    }
}

void check_loader() {
    namespace fs = std::filesystem;
    char dirname[] = "nq-input-XXXXXX";
    const char* created = ::mkdtemp(dirname);
    assert(created != nullptr);
    const fs::path dir(created);
    const std::vector<std::string> shards{
        "# parallel edges\n10 20\n42 42\n", "", "20 900\n10 20\n",
        "900 10\n", "18446744073709551615 900\n"};
    std::ofstream(dir / "shard-count") << shards.size() << '\n';
    for (std::size_t i = 0; i < shards.size(); ++i)
        std::ofstream(dir / ("edges." + std::to_string(i))) << shards[i];

    const Graph expected{{1, 1, 3}, {0, 0, 3}, {2, 2}, {0, 1, 4}, {3}, {}};
    TestAffinity affinity;
    for (const auto& path : {dir, dir / "edges.0"}) {
        std::uint64_t a = 0, b = 0;
        Graph original, compact;
        assert(graph_input::read_graph(path.string(), original, a, affinity, false));
        const bool ok = graph_input::read_graph<TestAffinity, graph_input::SortedShard>(
            path.string(), compact, b, affinity, false);
        assert(ok && a == b && compact.size() == b + 1);
        for (auto* graph : {&original, &compact})
            for (auto& row : *graph) std::sort(row.begin(), row.end());
        assert(compact == original);
        if (path == dir) assert(compact == expected);
    }

    std::ofstream(dir / "edges.1") << "42 invalid\n";
    std::uint64_t count = 5;
    Graph graph = expected;
    const bool ok = graph_input::read_graph<TestAffinity, graph_input::SortedShard>(
        dir.string(), graph, count, affinity, false);
    assert(!ok && count == 0 && graph.empty());

    // The last shard must still be processed after the initial worker set.
    constexpr std::size_t count_with_tail = 33;
    std::ofstream(dir / "shard-count") << count_with_tail << '\n';
    for (std::size_t i = 0; i < count_with_tail; ++i)
        std::ofstream(dir / ("edges." + std::to_string(i))) << "# empty\n";
    const auto last = dir / ("edges." + std::to_string(count_with_tail - 1));
    std::ofstream(last) << "99 0\n";
    const bool tail_ok = graph_input::read_graph<TestAffinity, graph_input::SortedShard>(
        dir.string(), graph, count, affinity, false);
    const Graph tail_expected{{1}, {0}, {}};
    assert(tail_ok && count == 2 && graph == tail_expected);

    std::ofstream(last) << "# also empty\n";
    const bool empty_ok = graph_input::read_graph<TestAffinity, graph_input::SortedShard>(
        dir.string(), graph, count, affinity, false);
    assert(!empty_ok && count == 0 && graph.empty());

    for (std::size_t i = 0; i < count_with_tail; ++i)
        fs::remove(dir / ("edges." + std::to_string(i)));
    fs::remove(dir / "shard-count");
    fs::remove(dir);
}
}  // namespace

int main() {
    for (std::size_t n : {0, 1, 2, 3, 5, 31, 32, 33}) check_runs(n);
    check_loader();
}
