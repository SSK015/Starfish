#pragma once

#include <algorithm>
#include <cstddef>

namespace starfish::llama {

// The caller holds the first group in current and keeps it pinned across
// scope changes. Fetch may call consume while the next read is in flight.
// Both paths use the same arithmetic, including rows spanning many groups.
template <std::size_t GroupSize, class Accessor, class Fetch>
inline void grouped_matmul(float* out, const float* x, std::size_t begin,
                           std::size_t end, std::size_t width,
                           Accessor& current, Fetch&& fetch) {
    static_assert(GroupSize > 0);
    std::size_t remaining = std::min(end - begin, GroupSize - begin % GroupSize);
    std::size_t column = 0;
    float sum = 0.0f;
    auto consume = [&] {
        const float* w = current.as_ptr();
        while (remaining != 0) {
            const auto count = std::min(remaining, width - column);
            for (std::size_t j = 0; j < count; ++j) {
                sum += w[j] * x[column + j];
            }
            w += count;
            remaining -= count;
            column += count;
            if (column == width) {
                *out++ = sum;
                sum = 0.0f;
                column = 0;
            }
        }
    };

    std::size_t next = begin + remaining;
    while (next < end) {
        auto incoming = fetch(next, consume);
        if (remaining != 0) consume();  // Cache hit, no callback.
        current = incoming;
        remaining = std::min(end - next, GroupSize);
        next += remaining;
    }
    consume();
}

}  // namespace starfish::llama
