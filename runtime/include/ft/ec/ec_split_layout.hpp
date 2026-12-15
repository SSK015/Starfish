#pragma once

// CPU-side layout and codec helpers for one large object represented as the
// build-selected EC group. Small objects continue to use the ec_batch path;
// this header handles a large-object byte string and its configured segments.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "ft/ec/ec_batch_staging.hpp"
#include "ft/ec/ec_geometry.hpp"
#include "ft/ec/small_object_stripe_codec.hpp"
#include "ft/policy/fine_ec_budget.hpp"
#include "profiling/evict_breakdown.hpp"

namespace starfish::cache::ec_split {

inline constexpr size_t kDataSlots = ::starfish::ec_geometry::kData;
inline constexpr size_t kParitySlots = ::starfish::ec_geometry::kParity;
inline constexpr size_t kSegments = ::starfish::ec_geometry::kTotal;
inline constexpr size_t kSplitObjectCutoff = 4096;
inline constexpr size_t kMaxObjectBytes = 256 * 1024;
inline constexpr size_t kMaxFragmentBytes =
    (kMaxObjectBytes + kDataSlots - 1) / kDataSlots;

// The configured logical fragments have equal length. The last fragment is
// zero-padded by encode(); expressing the calculation without bytes + data-1 also
// keeps size_t overflow from turning an invalid request into a small one.
inline constexpr size_t fragment_size(size_t object_bytes) noexcept {
  return object_bytes / kDataSlots + (object_bytes % kDataSlots == 0 ? 0 : 1);
}

// Direct-access policies apply to any configured EC-split object layout.
inline bool direct_read_enabled() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("FARLIB_EC_SPLIT_DIRECT_READ");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

// Direct split WRITE is deliberately narrower than the general split layout:
// every data fragment must have the same logical length, so the original object
// can be used as data-shard RDMA sources without reading beyond its end.
inline bool direct_write_enabled() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("FARLIB_EC_SPLIT_DIRECT_WRITE");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

inline bool direct_write_shape(size_t object_bytes) noexcept {
  return object_bytes != 0 && object_bytes <= kMaxObjectBytes &&
         object_bytes % kDataSlots == 0 &&
         fragment_size(object_bytes) <= kMaxFragmentBytes;
}

struct DirectReadFragment {
  size_t offset = 0;
  size_t bytes = 0;
};

// Return the exact logical byte range for one direct healthy-split READ.
// The final data fragment is short when bytes are not divisible by kDataSlots;
// must use this range rather than the padded fragment extent.  Keeping the
// validation here makes the RDMA path and CPU canary tests share the same
// overflow-safe boundary rules.
inline bool direct_read_fragment(size_t object_bytes, size_t fragment,
                                 DirectReadFragment *out) noexcept {
  if (out == nullptr || object_bytes == 0 || object_bytes > kMaxObjectBytes ||
      fragment >= kDataSlots) {
    return false;
  }
  const size_t logical = fragment_size(object_bytes);
  if (logical == 0 || logical > kMaxFragmentBytes) return false;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  if (fragment != 0 && logical > kMax / fragment) return false;
  const size_t offset = fragment * logical;
  if (offset >= object_bytes) return false;
  const size_t bytes = std::min(logical, object_bytes - offset);
  if (bytes == 0) return false;
  *out = {offset, bytes};
  return true;
}

// Test whether [address, address + bytes) is wholly contained in the
// registered client-MR interval [region, region + region_bytes).  Do all
// endpoint arithmetic as integers so malformed allocator addresses cannot
// wrap around and accidentally pass the direct-read gate.
inline bool address_range_within(const void *address, size_t bytes,
                                 const void *region,
                                 size_t region_bytes) noexcept {
  if (address == nullptr || region == nullptr || bytes == 0 ||
      region_bytes == 0) {
    return false;
  }
  constexpr uintptr_t kMax = std::numeric_limits<uintptr_t>::max();
  const uintptr_t begin = reinterpret_cast<uintptr_t>(address);
  const uintptr_t region_begin = reinterpret_cast<uintptr_t>(region);
  if (bytes > kMax - begin || region_bytes > kMax - region_begin) {
    return false;
  }
  const uintptr_t end = begin + bytes;
  const uintptr_t region_end = region_begin + region_bytes;
  return begin >= region_begin && end <= region_end;
}

namespace detail {

inline bool valid_scratch(const ec_batch::EcStagingGroupSlot &scratch) {
  if (scratch.slot_size == 0 || scratch.slot_size < fragment_size(1) ||
      scratch.data[0] == nullptr || scratch.parity[0] == nullptr) {
    return false;
  }
  for (size_t i = 0; i < kDataSlots; ++i) {
    if (scratch.data[i] == nullptr) return false;
  }
  for (size_t i = 0; i < kParitySlots; ++i) {
    if (scratch.parity[i] == nullptr) return false;
  }
  return true;
}

inline const void *segment(const ec_batch::EcStagingGroupSlot &scratch,
                           uint8_t index) {
  if (index < kDataSlots) return scratch.data[index];
  return scratch.parity[index - kDataSlots];
}

inline void *data_segment(const ec_batch::EcStagingGroupSlot &scratch,
                          uint8_t index) {
  return scratch.data[index];
}

}  // namespace detail

// Copy and zero-pad one object into kData equal logical data fragments, then
// encode both parity fragments over the complete allocator slot.  `scratch`
// must be a live registered lease; ownership/registration validation remains
// the responsibility of the pool that issued it.
inline bool encode(const void *object, size_t bytes,
                   const ec_batch::EcStagingGroupSlot &scratch,
                   design2::FineEcBudget *fine_budget = nullptr) {
  if (!detail::valid_scratch(scratch)) return false;
  if (bytes > kMaxObjectBytes) return false;
  const size_t logical = fragment_size(bytes);
  if (logical > scratch.slot_size) return false;
  if (bytes != 0 && object == nullptr) return false;

  const auto *source = static_cast<const uint8_t *>(object);
  for (size_t i = 0; i < kDataSlots; ++i) {
    auto *dst = static_cast<uint8_t *>(scratch.data[i]);
    // Zero the complete bin-rounded slot.  This covers both the final
    // logical fragment's padding and allocator-bin tail bytes before the
    // parity codec consumes the full slot_size window.
    std::memset(dst, 0, scratch.slot_size);
    const size_t offset = i * logical;
    if (offset >= bytes) continue;
    const size_t count = std::min(logical, bytes - offset);
    if (count != 0) std::memcpy(dst, source + offset, count);
  }

  const void *data[kDataSlots]{};
  void *parity[kParitySlots]{};
  for (size_t i = 0; i < kDataSlots; ++i) data[i] = scratch.data[i];
  for (size_t i = 0; i < kParitySlots; ++i) parity[i] = scratch.parity[i];
  design2::FineEcBudget::EncodeCharge charge(fine_budget);
  return small_object_stripe_encode_shards(data, parity, scratch.slot_size);
}

// Encode parity directly from equal-length slices for all data shards of the original
// object.  The data slices stay in the client MR; only parity is materialized
// in the registered split lease.  This is valid only for direct_write_shape()
// objects, where no short final fragment needs a source-side zero pad.
inline bool encode_direct(
    const void *data[kDataSlots], size_t bytes,
    const ec_batch::EcStagingGroupSlot &scratch,
    profile::evict_breakdown::Worker *breakdown = nullptr,
    design2::FineEcBudget *fine_budget = nullptr) {
  if (!detail::valid_scratch(scratch) || bytes == 0 ||
      bytes > scratch.slot_size || bytes > kMaxFragmentBytes) {
    return false;
  }
  for (size_t i = 0; i < kDataSlots; ++i) {
    if (data[i] == nullptr) return false;
  }
  void *parity[kParitySlots]{};
  for (size_t i = 0; i < kParitySlots; ++i) parity[i] = scratch.parity[i];
  profile::evict_breakdown::Scope encode_scope(
      breakdown, profile::evict_breakdown::Stage::Encode);
  design2::FineEcBudget::EncodeCharge charge(fine_budget);
  return small_object_stripe_encode_shards(data, parity, bytes);
}

// Reconstruct an object from exactly kData selected survivors. Bits set in
// `selected_mask` identify the readable data/parity segments (data-mask bits first
// are data, following bits are parity). Missing data segments are rebuilt in place
// in their existing scratch.data[i] buffers using only those survivors;
// no newly rebuilt segment is reused as a survivor and parity holes are
// never fetched or rebuilt.  Only the original `bytes` are copied to `out`.
inline bool reconstruct(uint8_t selected_mask,
                        const ec_batch::EcStagingGroupSlot &scratch, void *out,
                        size_t bytes) {
  if (!detail::valid_scratch(scratch)) return false;
  if (bytes > kMaxObjectBytes) return false;
  if (bytes != 0 && out == nullptr) return false;
  const uint8_t all_mask = ::starfish::ec_geometry::kAllMask;
  if ((selected_mask & static_cast<uint8_t>(~all_mask)) != 0 ||
      __builtin_popcount(static_cast<unsigned>(selected_mask)) != kDataSlots) {
    return false;
  }

  const size_t logical = fragment_size(bytes);
  if (logical > scratch.slot_size) return false;

  const uint8_t selected_data_mask = static_cast<uint8_t>(
      selected_mask & ::starfish::ec_geometry::kDataMask);
  std::array<uint8_t, kDataSlots> survivor_idx{};
  std::array<const void *, kDataSlots> survivor_ptrs{};
  size_t survivor_count = 0;
  for (uint8_t segment = 0; segment < kSegments; ++segment) {
    if ((selected_mask & static_cast<uint8_t>(1u << segment)) == 0) {
      continue;
    }
    survivor_idx[survivor_count] = segment;
    survivor_ptrs[survivor_count] = detail::segment(scratch, segment);
    ++survivor_count;
  }
  if (survivor_count != kDataSlots) return false;

  // Rebuild every missing data segment independently from the four original
  // survivors.  For a multiple data failures, the first reconstruction is not
  // added to survivor_ptrs, preserving the exact-kData-read contract.
  for (uint8_t data = 0; data < kDataSlots; ++data) {
    if ((selected_data_mask & static_cast<uint8_t>(1u << data)) != 0) {
      continue;
    }
    if (!small_object_stripe_rebuild_one(
            data, survivor_idx.data(), survivor_ptrs.data(),
            detail::data_segment(scratch, data), logical)) {
      return false;
    }
  }

  auto *destination = static_cast<uint8_t *>(out);
  for (size_t data = 0; data < kDataSlots; ++data) {
    const size_t offset = data * logical;
    if (offset >= bytes) continue;
    const size_t count = std::min(logical, bytes - offset);
    if (count != 0) {
      std::memcpy(destination + offset, scratch.data[data], count);
    }
  }
  return true;
}

}  // namespace starfish::cache::ec_split
