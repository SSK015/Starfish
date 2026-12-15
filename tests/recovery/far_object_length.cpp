#include "mm/cache/entry.hpp"

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {

using namespace starfish::cache;

constexpr std::size_t kTestSizes[] = {
    65'535, 65'536, 65'537, 131'072, 229'352,
};

void check_far_object(const FarObjectEntry& entry, std::size_t bytes) {
  const FarObject object = FarObject::for_entry(&entry, bytes);
  assert(object.size == bytes);
  const auto raw_entry = reinterpret_cast<std::uintptr_t>(&entry);
  assert(object.obj_id == FarObject::entry_id(&entry));
  assert(object.obj_id == (raw_entry >> FarObject::kAlignmentShift));
  assert(object.get_entry_ptr() == &entry);
  assert(!object.is_null());

  const std::uint64_t packed = object.to_uint64_t();
  const FarObject decoded = FarObject::from_uint64_t(packed);
  assert(decoded == object);
  assert(std::bit_cast<std::uint64_t>(decoded) == packed);
  assert(decoded.size == bytes);
  assert(decoded.get_entry_ptr() == &entry);
}

void check_entry_length(std::size_t bytes) {
  static_assert(sizeof(FarObject) == 8);
  static_assert(sizeof(EntryStateBits) == 4);
  static_assert(sizeof(FarObjectEntry) == 48);
  static_assert(std::atomic<EntryStateBits>::is_always_lock_free);
  EntryStateBits ref_count_probe{};
  ref_count_probe.ref_cnt = std::numeric_limits<std::uint8_t>::max();
  assert(ref_count_probe.ref_cnt == 255);
  static_assert(alignof(FarObjectEntry) >= (1u << FarObject::kAlignmentShift));

  FarObjectEntry source;
  FarObjectEntry moved;
  const auto invalid_remote = FarObjectEntry::RemoteAddrInvalid48;
  auto* local = reinterpret_cast<void*>(0x1000);

  source.reset<true>(local, invalid_remote, bytes, true);
  EntryStateBits snapshot = source.load_state();
  assert(snapshot.size_low == static_cast<std::uint16_t>(bytes));
  assert(source.size_bytes(snapshot) == bytes);
  assert(source.size_bytes() == bytes);
  check_far_object(source, bytes);

  // State-only updates preserve the high size bits paired with the snapshot.
  snapshot.dirty = 0;
  source.set_state(snapshot);
  snapshot = source.load_state();
  assert(source.size_bytes(snapshot) == bytes);

  moved.set_moved_state(snapshot, source);
  const EntryStateBits moved_snapshot = moved.load_state();
  assert(moved_snapshot.size_low == static_cast<std::uint16_t>(bytes));
  assert(moved.size_bytes(moved_snapshot) == bytes);
  assert(moved.size_bytes() == bytes);

  // A moved FarObject keeps the same byte length and points at the new entry.
  FarObject moved_object = FarObject::for_entry(&source, bytes);
  moved_object.obj_id = FarObject::entry_id(&moved);
  assert(moved_object.size == bytes);
  assert(moved_object.get_entry_ptr() == &moved);
  assert(FarObject::from_uint64_t(moved_object.to_uint64_t()) ==
         moved_object);

  // Reusing the source entry must overwrite its extension without changing
  // the already moved entry's length.
  source.set_free();
  assert(source.size_bytes() == 0);
  source.reset<true>(local, invalid_remote, 4);
  assert(source.size_bytes() == 4);
  assert(moved.size_bytes() == bytes);
  check_far_object(source, 4);
}

}  // namespace

int main() {
  using namespace starfish::cache;

  for (const std::size_t bytes : kTestSizes) check_entry_length(bytes);

  // Exercise the top representable token size even though it is larger than
  // the allocator's current single-region payload ceiling.
  FarObjectEntry maximum;
  maximum.reset<true>(reinterpret_cast<void*>(0x2000),
                      FarObjectEntry::RemoteAddrInvalid48,
                      FarObject::kMaxSize);
  assert(maximum.size_bytes() == FarObject::kMaxSize);
  check_far_object(maximum, FarObject::kMaxSize);

  bool token_overflow_rejected = false;
  try {
    (void)FarObject::for_entry(&maximum, FarObject::kMaxSize + 1);
  } catch (const std::length_error&) {
    token_overflow_rejected = true;
  }
  assert(token_overflow_rejected);

  FarObjectEntry oversized;
  bool entry_overflow_rejected = false;
  try {
    oversized.reset<true>(reinterpret_cast<void*>(0x3000),
                          FarObjectEntry::RemoteAddrInvalid48,
                          FarObject::kMaxSize + 1);
  } catch (const std::length_error&) {
    entry_overflow_rejected = true;
  }
  assert(entry_overflow_rejected);
  assert(oversized.load_state().state == FREE);
  assert(oversized.size_bytes() == 0);

  assert(FarObject::for_entry(nullptr, 0).is_null());
  bool invalid_null_rejected = false;
  try {
    (void)FarObject::for_entry(nullptr, 65536);
  } catch (const std::invalid_argument&) {
    invalid_null_rejected = true;
  }
  assert(invalid_null_rejected);

  bool unaligned_entry_rejected = false;
  try {
    const auto raw = reinterpret_cast<std::uintptr_t>(&maximum);
    (void)FarObject::entry_id(
        reinterpret_cast<const FarObjectEntry*>(raw + 1));
  } catch (const std::invalid_argument&) {
    unaligned_entry_rejected = true;
  }
  assert(unaligned_entry_rejected);

  std::puts("FAR_OBJECT_LENGTH_PASS size=8 entry=48 ref_cnt=8");
  return 0;
}
