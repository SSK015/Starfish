#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "async/fork_join.hpp"

namespace starfish::wordcount {

// Sort complete runs on the application pool, then merge disjoint pairs.
// String views for ranking are formed only after the owner rows stop moving.
template <class Rows, class Less>
void sort_wordcount_rows(Rows &rows, size_t workers, Less less) {
    constexpr size_t min_rows = 65536;
    const size_t n = rows.size();
    const size_t parts = std::min(workers, n / min_rows);
    if (parts < 2) {
        std::sort(rows.begin(), rows.end(), less);
        return;
    }
    const size_t stride = (n + parts - 1) / parts;
    auto at = [&](size_t offset) {
        return rows.begin() + std::min(offset, n);
    };
    uthread::fork_join(parts, [&](size_t part) {
        std::sort(at(part * stride), at((part + 1) * stride), less);
    });
    for (size_t width = stride; width < n; width *= 2) {
        const size_t pairs = (n + 2 * width - 1) / (2 * width);
        uthread::fork_join(pairs, [&](size_t pair) {
            const size_t first = pair * 2 * width;
            if (first + width < n) {
                std::inplace_merge(at(first), at(first + width),
                                   at(first + 2 * width), less);
            }
        });
    }
}

template <class Rows>
void order_wordcount_keys(Rows &rows, size_t expected, size_t workers) {
    if (rows.size() != expected)
        throw std::runtime_error("Wordcount global map scan size mismatch");
    sort_wordcount_rows(rows, workers, [](const auto &a, const auto &b) {
        return a.first < b.first;
    });
    const auto same_key = [](const auto &a, const auto &b) {
        return a.first == b.first;
    };
    if (std::adjacent_find(rows.begin(), rows.end(), same_key) != rows.end())
        throw std::runtime_error("Wordcount duplicate global key");
}

// Count conservation catches a lost contribution to an existing key
// even when the final row count and the set of words both look correct.
template <class Rows>
void verify_wordcount_total(const Rows &rows, uint64_t expected) {
    for (const auto &row : rows) {
        if (row.second > expected)
            throw std::runtime_error("Wordcount global count exceeds input");
        expected -= row.second;
    }
    if (expected != 0)
        throw std::runtime_error("Wordcount global count below input");
}

}  // namespace starfish::wordcount
