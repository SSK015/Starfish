#ifndef FIXED_SIZE_STRING
#define FIXED_SIZE_STRING

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string_view>

namespace starfish {

// Single-producer input generation only. On glibc the legacy rand()
// sequence starts at seed 1 and uses the 128-byte random() generator.
// Compare raw draws before switching to private state. A pre-seeded
// process or another libc keeps consuming its original stream, including
// the prefix already emitted. The request generators are independent.
class InitialDataRandom {
#if defined(__GLIBC__) && defined(__USE_MISC)
    alignas(int32_t) char state_[128]{};
    struct random_data generator_{};
    bool local_ = false;
    size_t prefix_left_ = 64;
#endif

public:
    InitialDataRandom() {
#if defined(__GLIBC__) && defined(__USE_MISC)
        local_ = ::initstate_r(1, state_, sizeof(state_), &generator_) == 0;
#endif
    }
    InitialDataRandom(const InitialDataRandom&) = delete;
    InitialDataRandom& operator=(const InitialDataRandom&) = delete;
    bool local() const {
#if defined(__GLIBC__) && defined(__USE_MISC)
        return local_ && !prefix_left_;
#else
        return false;
#endif
    }

    int operator()() {
#if defined(__GLIBC__) && defined(__USE_MISC)
        if (local_) {
            int32_t value;
            if (::random_r(&generator_, &value) != 0) std::abort();
            if (!prefix_left_) return value;
            --prefix_left_;
            const int original = std::rand();
            if (value != original) local_ = false;
            return original;
        }
#endif
        return std::rand();
    }
};

template <size_t Size>
struct FixedSizeString {
    std::array<char, Size + 1> str;

    FixedSizeString() = default;
    FixedSizeString(std::string_view s) {
        assert(s.size() <= Size);
        str.fill('\0');
        std::memcpy(str.data(), s.data(), s.length());
    }
    FixedSizeString& operator=(std::string_view s) {
        assert(s.size() <= Size);
        str.fill('\0');
        std::memcpy(str.data(), s.data(), s.length());
        return *this;
    }

    static FixedSizeString random() {
        return random([] { return std::rand(); });
    }

    template <class Next>
    static FixedSizeString random(Next&& next) {
        FixedSizeString rand_str;
        for (size_t i = 0; i < Size; i++) {
            rand_str.str[i] = next() % 0xFF;
        }
        rand_str.str[Size] = '\0';
        return rand_str;
    }

    char& operator[](size_t i) { return str[i]; }

    bool operator==(const FixedSizeString<Size>& other) const {
        return std::memcmp(str.data(), other.str.data(), str.size()) == 0;
    }

    std::string_view view() const { return {str.data(), str.size()}; }
};

}  // namespace starfish

template <size_t Size>
struct std::hash<starfish::FixedSizeString<Size>> {
    std::size_t operator()(
        const starfish::FixedSizeString<Size>& str) const noexcept {
        return std::hash<std::string_view>{}(
            std::string_view(str.str.begin(), str.str.end()));
    }
};

#endif
