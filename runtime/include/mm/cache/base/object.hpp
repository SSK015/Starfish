#pragma once

#include <bit>
#include <cstdint>
#include <functional>  // for std::hash
#include <stdexcept>

typedef uint64_t obj_id_t;
namespace starfish {

namespace cache {

class FarObjectEntry;

struct FarObject {
  // A 48-bit entry address is always 8-byte aligned. Keeping only its
  // significant bits leaves room for full byte counts, including 64 KiB.
  // The token is local to the compute process. It is not an RDMA address.
  static constexpr unsigned kAlignmentShift = 3;
  static constexpr uint64_t kMaxSize = (1ULL << 19) - 1;
  uint64_t size : 19;
  obj_id_t obj_id : 45;

  static obj_id_t entry_id(const FarObjectEntry *entry) {
    const auto raw = reinterpret_cast<uintptr_t>(entry);
    if ((raw >> 48) != 0 || (raw & ((1u << kAlignmentShift) - 1)) != 0)
        [[unlikely]] {
      throw std::invalid_argument("unaligned or unrepresentable far object entry");
    }
    return raw >> kAlignmentShift;
  }

  static FarObject for_entry(const FarObjectEntry *entry, uint64_t bytes) {
    if (!entry && bytes != 0) [[unlikely]]
      throw std::invalid_argument("nonempty far object requires an entry");
    if (bytes > kMaxSize) [[unlikely]]
      throw std::length_error("far object size exceeds token capacity");
    return {.size = bytes, .obj_id = entry_id(entry)};
  }

  bool operator==(const FarObject &other) const {
    return size == other.size && obj_id == other.obj_id;
  }

  static FarObject null() {
    return FarObject{
        .size = 0,
        .obj_id = 0,
    };
  }

  bool is_null() const { return size == 0 && obj_id == 0; }

  uint64_t to_uint64_t() const {
    return std::bit_cast<uint64_t>(*this);
  }

  static FarObject from_uint64_t(uint64_t v) {
    return std::bit_cast<FarObject>(v);
  }

  FarObjectEntry *get_entry_ptr() const {
    return reinterpret_cast<FarObjectEntry *>(obj_id << kAlignmentShift);
  }
};

static_assert(sizeof(FarObject) == sizeof(uint64_t));
typedef FarObject far_obj_t;

}  // namespace cache

}  // namespace starfish

namespace std {
template <>
struct hash<starfish::cache::far_obj_t> {
  std::size_t operator()(const starfish::cache::far_obj_t &far_obj) const {
    return std::hash<uint64_t>{}(far_obj.obj_id);
  }
};
}  // namespace std
