#include "../grouped_matmul.hpp"

#include <bit>
#include <cassert>
#include <cstdint>
#include <vector>

namespace {

constexpr std::size_t kGroupSize = 1018;

struct Group {
    const float* ptr;
    const float* as_ptr() const { return ptr; }
};

void check(std::size_t begin, std::size_t width, std::size_t rows, int pattern) {
    const auto end = begin + width * rows;
    std::vector<float> weights(end), input(width), out(rows + 2, -42.0f);
    for (std::size_t i = 0; i < end; ++i)
        weights[i] = (static_cast<int>((i * 7) % 43) - 21) / 31.0f;
    for (std::size_t i = 0; i < width; ++i)
        input[i] = (static_cast<int>((i * 29) % 67) - 33) / 47.0f;

    Group current{weights.data() + begin};
    std::size_t next_group = begin / kGroupSize + 1;
    starfish::llama::grouped_matmul<kGroupSize>(
        out.data() + 1, input.data(), begin, end, width, current,
        [&](std::size_t next, auto& consume) {
            assert(next == next_group * kGroupSize && next < end);
            if (pattern == 1 || (pattern == 2 && (next_group & 1))) consume();
            ++next_group;
            return Group{weights.data() + next};
        });
    assert(next_group == (end + kGroupSize - 1) / kGroupSize);
    assert(out.front() == -42.0f && out.back() == -42.0f);
    for (std::size_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (std::size_t j = 0; j < width; ++j)
            sum += weights[begin + r * width + j] * input[j];
        assert(std::bit_cast<std::uint32_t>(out[r + 1]) ==
               std::bit_cast<std::uint32_t>(sum));
    }
}

}  // namespace

int main() {
    for (int pattern : {0, 1, 2}) {
        for (auto start : {0, 1, 509, 1017, 1018, 2037}) {
            for (auto width : {1, 17, 509, 1018, 1019, 4096, 11008})
                check(start, width, 7, pattern);
        }
    }
}
