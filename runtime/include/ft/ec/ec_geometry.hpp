#pragma once

#include <cstddef>
#include <cstdint>

#ifndef STARFISH_EC_DATA_SHARDS
#define STARFISH_EC_DATA_SHARDS 4
#endif
#ifndef STARFISH_EC_PARITY_SHARDS
#define STARFISH_EC_PARITY_SHARDS 2
#endif

namespace starfish::ec_geometry {
// The layout is part of the registered buffer and on-wire protocol ABI.
// Build the client and all participants with the same geometry.
inline constexpr std::size_t kData = STARFISH_EC_DATA_SHARDS;
inline constexpr std::size_t kParity = STARFISH_EC_PARITY_SHARDS;
inline constexpr std::size_t kTotal = kData + kParity;
inline constexpr bool kDefault = kData == 4 && kParity == 2;
static_assert(kDefault || (kData == 4 && kParity == 1) ||
              (kData == 6 && kParity == 2));
static_assert(kTotal <= 8);
inline constexpr std::uint8_t kDataMask = (1u << kData) - 1;
inline constexpr std::uint8_t kAllMask = (1u << kTotal) - 1;
}  // namespace starfish::ec_geometry
