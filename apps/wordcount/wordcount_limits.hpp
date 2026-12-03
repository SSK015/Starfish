#pragma once

#include <cstddef>

namespace starfish::wordcount {

// Keep the native reference aligned with Starfish's fixed-size map key.
inline constexpr std::size_t kMaxWordBytes = 512;

}  // namespace starfish::wordcount
