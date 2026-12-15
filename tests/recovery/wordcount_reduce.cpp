#include <algorithm>
#include <array>
#include <memory>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "../../apps/wordcount/wordcount_reduce.hpp"
#include "data_structure/concurrent_hashmap.hpp"

static void test_window_retirement() {
    namespace rt = starfish::recompute;
    using Map = starfish::ConcurrentHashMap<int, int>;
    struct Bucket {
        struct Ptr {
            int value = 0;
            rt::Inputs inputs;
            bool is_null() const { return value == 0; }
        } ptr;
        uint32_t bits = 0;
        uint32_t load_bitmap() const { return bits; }
    };
    // A displaced row can live in another home or even outside the primary
    // bucket array. Neither a partial final window nor an exception may
    // leave the bitmap pointing at a retired row.
    for (size_t window : {1u, 2u, 3u, 8u, 32u}) {
        // Bind a real partition recipe to the simulated source slots. Its
        // first-insertion order deliberately differs from the drain order.
        auto map = std::make_shared<Map>(2);
        rt::PartitionRecipes plans(2, 1, 2);
        auto inputs = Map::prepare_recomputable<Map::DefaultRecipeTable>(
            plans, 0, map, std::array{5, 1, 4, 2, 3, 3, 5},
            [](auto &table, const auto &keys) {
                for (int key : keys) ++table[key];
            }, 5);
        assert(inputs.valid());
        std::array<Bucket, 36> buckets{};
        auto insert = [&](size_t i, unsigned offset, int value) {
            buckets[i].bits |= 1u << offset;
            buckets[i + offset].ptr = {value, inputs};
        };
        insert(0, 0, 1);
        insert(0, 2, 2);
        insert(1, 0, 3);
        insert(2, 3, 4);
        insert(3, 31, 5);
        inputs.reset();
        bool replay = false;
        std::array<int, 32> copied{};
        std::vector<int> values;
        auto scan = [&](bool consume, int stop) {
            starfish::detail::visit_hash_windows<32>(
                buckets.data(), 4, window,
                [&](Bucket *const *items, size_t n) {
                    assert(n && n <= window);
                    for (size_t j = 0; j < n; ++j) {
                        const auto &row = items[j]->ptr;
                        if (!replay) {
                            copied[j] = row.value;
                            continue;
                        }
                        auto *plan = row.inputs.input_state()->plan_for(
                            &rt::PartitionRecipes::replay);
                        assert(plan && plan->on_loss);
                        plan->on_loss(plan->context.get(), 0);
                        constexpr int ordinal[] = {1, 3, 4, 2, 0};
                        struct { int key, count; } image{};
                        assert(plan->invoke(&image, sizeof(image),
                                            ordinal[row.value - 1]));
                        assert(image.key == row.value);
                        assert(image.count == (row.value == 4 ? 1 : 2));
                        copied[j] = image.key;
                    }
                },
                [&](size_t j) {
                    if (copied[j] == stop) throw std::runtime_error("stop");
                    values.push_back(copied[j]);
                },
                [&](Bucket *home, Bucket *row) {
                    if (!consume) return;
                    const auto mask = 1u << (row - home);
                    assert((home->bits & mask) && row->ptr.value == values.back());
                    home->bits &= ~mask;
                    row->ptr = {};
                });
        };
        scan(false, -1);
        const auto expected = std::vector<int>{1, 2, 3, 4, 5};
        assert(values == expected);
        values.clear();
        try {
            scan(true, 3);
            assert(false);
        } catch (const std::runtime_error &) {}
        assert((values == std::vector<int>{1, 2}));
        assert(!buckets[0].bits && buckets[1].ptr.value == 3);
        // Release both retired bindings before reporting the endpoint loss.
        assert(!buckets[0].ptr.inputs.valid() && !buckets[2].ptr.inputs.valid());
        replay = true;
        scan(true, -1);
        scan(true, -1);
        assert(values == expected);
        for (const auto &b : buckets)
            assert(!b.bits && b.ptr.is_null() && !b.ptr.inputs.valid());
    }
}

int main() {
    using namespace starfish::wordcount;
    using Rows = std::vector<std::pair<std::string, uint64_t>>;
    starfish::uthread::runtime_init(3);
    test_window_retirement();
    Rows rows;
    order_wordcount_keys(rows, 0, 3);
    // Odd run count, uneven tail, non-inline strings and many rank ties.
    for (size_t i = 3 * 65536 + 7; i > 0; --i)
        rows.emplace_back(std::string(30, 'z') + std::to_string(i), i % 11);
    auto expected = rows;
    std::sort(expected.begin(), expected.end());
    order_wordcount_keys(rows, expected.size(), 3);
    assert(rows == expected);

    std::vector<std::pair<std::string_view, uint64_t>> rank;
    for (const auto &row : rows) rank.emplace_back(row.first, row.second);
    auto by_count = [](const auto &a, const auto &b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    };
    std::sort(expected.begin(), expected.end(), by_count);
    sort_wordcount_rows(rank, 3, by_count);
    for (size_t i = 0; i < rows.size(); ++i) {
        assert(rank[i].first == expected[i].first);
        assert(rank[i].second == expected[i].second);
    }
    auto rejects = [](Rows values, size_t expected_count) {
        try {
            order_wordcount_keys(values, expected_count, 1);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };
    assert(rejects({{"z", 1}, {"z", 2}}, 2));
    assert(rejects({{"a", 1}}, 2));
    const Rows repeated{{"a", 7}, {"b", 3}};
    verify_wordcount_total(repeated, 10);
    verify_wordcount_total(Rows{}, 0);
    for (const auto total : {9, 11}) {
        bool detected = false;
        try {
            verify_wordcount_total(repeated, total);
        } catch (const std::runtime_error &) {
            detected = true;
        }
        assert(detected);
    }
    starfish::uthread::runtime_destroy();
}
