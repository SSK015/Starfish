#pragma once

#include "ft/ec/ec_geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace starfish::rdma::ec_update {

// One compute process coordinates a transaction over one data slot and all
// parity slots. PREPARE never modifies visible registered memory.
// A COMMIT decision is irrevocable; all surviving participants must acknowledge
// it before the allocator exposes the replacement. Compute-process restart is
// outside this in-memory protocol's failure model.
inline constexpr uint32_t kMagic = 0x53553250;
inline constexpr uint16_t kVersion = 1;
inline constexpr size_t kMaxBytes = 4096;
inline constexpr size_t kSlots = 64;
inline constexpr size_t kReceiveDepth = 64;
inline constexpr size_t kParticipantCount =
    ::starfish::ec_geometry::kParity + 1;
static_assert(kParticipantCount <= 8);

enum class Op : uint8_t {
  DataPrepare = 1,
  ParityPrepare = 2,
  Commit = 3,
  Abort = 4
};
enum class Status : uint8_t { Ok = 0, Invalid = 1, Conflict = 2, Stale = 3 };

struct Message {
  uint32_t magic = kMagic;
  uint16_t version = kVersion;
  Op op = Op::DataPrepare;
  Status status = Status::Ok;
  uint64_t generation = 0;
  uint64_t offset = 0;
  uint32_t owner = 0;  // logical Evict worker; survives fibre migration
  uint16_t slot = 0;   // worker-private transaction position
  uint16_t bytes = 0;
  uint8_t participant = 0;  // 0=data, then parity shards in order
  uint8_t response = 0;
  uint16_t reserved = 0;
  uint8_t payload[kMaxBytes]{};
};

inline constexpr size_t kHeaderBytes = offsetof(Message, payload);

// Estimate wire cost for one data prepare/delta response, one parity prepare
// per parity shard, and prepare/commit acknowledgements from every
// participant. Full-group publication writes every EC shard image.
// Fixed headers keep tiny packed members from being selected only by payload.
inline constexpr uint64_t incremental_2pc_cost_bytes(size_t update_bytes) {
  constexpr uint64_t parity = ::starfish::ec_geometry::kParity;
  constexpr uint64_t participants = kParticipantCount;
  return static_cast<uint64_t>(update_bytes) * (2 + parity) +
         static_cast<uint64_t>(kHeaderBytes) *
             (2 + 2 * parity + 2 * participants);
}
inline constexpr uint64_t full_group_write_cost_bytes(size_t group_bytes) {
  constexpr uint64_t total = ::starfish::ec_geometry::kTotal;
  return static_cast<uint64_t>(group_bytes) * total +
         static_cast<uint64_t>(kHeaderBytes) * total;
}
inline constexpr bool incremental_2pc_is_cheaper(size_t update_bytes,
                                                  size_t group_bytes) {
  return update_bytes != 0 && group_bytes != 0 &&
         incremental_2pc_cost_bytes(update_bytes) <
             full_group_write_cost_bytes(group_bytes);
}
inline constexpr bool reclaim_dead_ratio_met(uint32_t dead_slots,
                                            uint32_t capacity_slots,
                                            uint32_t threshold_bp) {
  return capacity_slots != 0 &&
         static_cast<uint64_t>(dead_slots) * 10000 >=
             static_cast<uint64_t>(threshold_bp) * capacity_slots;
}
inline bool carries_payload(const Message &m) {
  return (!m.response &&
          (m.op == Op::DataPrepare || m.op == Op::ParityPrepare)) ||
         (m.response && m.op == Op::DataPrepare && m.status == Status::Ok);
}

// Negotiation uses one ordinary v1 request. An old peer ignores kOffer.
// A v2 data request still carries the whole replacement, and opts in to
// a narrow reply. Only a successful data reply or a parity request may
// carry the prefix. The physical offset and bytes always span the full
// transaction, including for an all-zero delta.
namespace delta {
inline constexpr uint16_t kVersion = 2;
inline constexpr uint16_t kOffer = 0x5400, kCapable = 0x5401;
struct Span {
  uint16_t start;
  uint16_t length;
};
inline constexpr size_t kPrefixBytes = 2 * sizeof(uint16_t);
static_assert(sizeof(Span) == kPrefixBytes);

inline bool eligible(const Message &m) {
  return m.status == Status::Ok &&
         ((m.response == 1 && m.op == Op::DataPrepare && m.participant == 0) ||
          (!m.response && m.op == Op::ParityPrepare && m.participant > 0 &&
           m.participant < kParticipantCount));
}
inline bool narrow(const Message &m) {
  return m.version == kVersion && eligible(m);
}

// Same native byte order as Message. Packed frames can be unaligned.
inline Span prefix(const uint8_t *payload) {
  Span s;
  std::memcpy(&s, payload, sizeof(s));
  return s;
}
// These accessors expect a locally constructed or already validated frame.
inline Span span(const Message &m) {
  return narrow(m) ? prefix(m.payload) : Span{0, m.bytes};
}
inline const uint8_t *literal(const Message &m) {
  return m.payload + (narrow(m) ? kPrefixBytes : 0);
}

inline bool valid_span(Span s, size_t width, const uint8_t *payload,
                       size_t available) {
  if (width > kMaxBytes || kPrefixBytes + s.length >= width ||
      kPrefixBytes + s.length > available || s.start > width ||
      s.length > width - s.start)
    return false;
  if (!s.length) return s.start == 0;
  // Canonical first/last nonzero range. Interior zeros stay on the wire.
  return payload[kPrefixBytes] && payload[kPrefixBytes + s.length - 1];
}

inline bool zero_word(const uint8_t *p) {
  uint64_t value;
  std::memcpy(&value, p, sizeof(value));
  return !value;
}

// Trim only zero runs at the edges, and only for a strict wire saving.
inline bool compact(Message &m) {
  const size_t width = m.bytes;
  if (m.version != ::starfish::rdma::ec_update::kVersion || !eligible(m) ||
      width <= kPrefixBytes || width > kMaxBytes ||
      (m.payload[0] && m.payload[width - 1]))
    return false;
  constexpr size_t word = sizeof(uint64_t);
  size_t first = 0, last = width;
  while (last - first >= word && zero_word(m.payload + first)) first += word;
  while (first < last && !m.payload[first]) ++first;
  while (last - first >= word && zero_word(m.payload + last - word)) last -= word;
  while (last > first && !m.payload[last - 1]) --last;
  const size_t length = last - first;
  if (kPrefixBytes + length >= width) return false;
  const Span s{static_cast<uint16_t>(length ? first : 0),
               static_cast<uint16_t>(length)};
  if (length) std::memmove(m.payload + kPrefixBytes, m.payload + first, length);
  std::memcpy(m.payload, &s, kPrefixBytes);
  m.version = kVersion;
  return true;
}

// The caller has validated the prefix and the actual receive length.
// Move the literal before zeroing its old location for in-place expansion.
inline void expand_into(uint8_t *dst, size_t width, const uint8_t *payload) {
  const auto s = prefix(payload);
  if (s.length) std::memmove(dst + s.start, payload + kPrefixBytes, s.length);
  std::memset(dst, 0, s.start);
  const size_t end = s.start + s.length;
  if (end < width) std::memset(dst + end, 0, width - end);
}
inline bool expand(Message &m) {
  if (!narrow(m) || !valid_span(prefix(m.payload), m.bytes, m.payload, kMaxBytes))
    return false;
  expand_into(m.payload, m.bytes, m.payload);
  m.version = ::starfish::rdma::ec_update::kVersion;
  return true;
}
}  // namespace delta

inline size_t wire_bytes(const Message &m) {
  if (delta::narrow(m))
    return kHeaderBytes + delta::kPrefixBytes + delta::prefix(m.payload).length;
  return kHeaderBytes + (carries_payload(m) ? m.bytes : 0);
}

namespace packet {
inline constexpr uint16_t kOffer = 0x5300, kCapable = 0x5301;
inline constexpr size_t kCapacity = kHeaderBytes + kMaxBytes;
static_assert(kSlots <= UINT8_MAX && kCapacity <= UINT16_MAX);
}  // namespace packet

// Parse one frame, bounded by the remaining bytes of the CQE. In a packet
// only the header was copied into m. Never inspect its stale payload.
inline size_t checked_frame_bytes(const Message &m, const uint8_t *payload,
                                  size_t available) {
  if (available < kHeaderBytes || m.magic != kMagic || !m.generation ||
      m.slot >= kSlots || m.participant >= kParticipantCount ||
      m.response > 1 || m.op < Op::DataPrepare || m.op > Op::Abort ||
      !m.bytes || m.bytes > kMaxBytes)
    return 0;
  if (m.version == delta::kVersion) {
    // Negotiation is scalar v1 only. Upgraded frames still use the
    // original packet markers; interior frames have a zero reserved field.
    if (m.reserved && m.reserved != (m.response ? packet::kCapable
                                                : packet::kOffer) &&
        !(m.reserved > packet::kCapable &&
          m.reserved <= packet::kOffer + kSlots))
      return 0;
    if (delta::narrow(m)) {
      if (available - kHeaderBytes < delta::kPrefixBytes) return 0;
      const auto s = delta::prefix(payload);
      if (!delta::valid_span(s, m.bytes, payload, available - kHeaderBytes))
        return 0;
      return kHeaderBytes + delta::kPrefixBytes + s.length;
    }
    if (m.response || m.op != Op::DataPrepare || m.status != Status::Ok ||
        m.participant != 0)
      return 0;
  } else if (m.version != kVersion) {
    return 0;
  }
  const auto length = kHeaderBytes + (carries_payload(m) ? m.bytes : 0);
  return length <= available ? length : 0;
}

inline bool valid(const Message &m, size_t wire_size) {
  return wire_size >= kHeaderBytes &&
         checked_frame_bytes(m, m.payload, wire_size) == wire_size;
}

// Pack same-phase messages for one participant endpoint. The first frame
// keeps the fixed header, with a record count in the reserved field.
// An unmodified peer ignores the offer and never enables packing. No extra
// bytes, transaction identities, CQ or registered receive space are needed.
namespace packet {

inline bool multiple(const Message &m) {
  return m.reserved > kCapable && (m.reserved & 0xff00u) == kOffer;
}

class Writer {
  Message &wire_;
  size_t length_ = 0;
  uint16_t count_ = 0;

 public:
  explicit Writer(Message &wire) : wire_(wire) {}

  // A response never exceeds its request's length. Only successful data
  // prepares carry a payload in both directions.
  bool append(const Message &m) {
    const auto bytes = wire_bytes(m);
    if (count_ >= kSlots || bytes > kCapacity - length_ ||
        (m.version != kVersion && !valid(m, bytes))) return false;
    if (count_ && (m.owner != wire_.owner || m.op != wire_.op ||
                   m.response != wire_.response)) return false;
    if (&wire_ != &m) {
      auto *dst = reinterpret_cast<unsigned char *>(&wire_) + length_;
      std::memcpy(dst, &m, bytes);
    } else if (count_) {
      return false;
    }
    ++count_;
    wire_.reserved = count_ > 1 ? kOffer + count_ :
                     (m.response ? kCapable : kOffer);
    length_ += bytes;
    return true;
  }

  size_t bytes() const { return length_; }
};

// Frame starts need not be aligned. Copy a header before inspecting it,
// and validate the complete packet before executing any subtransaction.
class View {
  std::array<uint16_t, kSlots + 1> offsets_;
  uint16_t count_ = 0;

 public:
  bool parse(const Message &wire, size_t bytes, bool response, Message &scratch) {
    count_ = 0;
    if (bytes < kHeaderBytes || bytes > kCapacity || !multiple(wire))
      return false;
    const uint16_t count = wire.reserved - kOffer;
    if (count > kSlots) return false;
    const auto *base = reinterpret_cast<const unsigned char *>(&wire);
    size_t offset = 0;
    uint64_t seen = 0;
    static_assert(kSlots <= 64);
    for (uint16_t i = 0; i < count; ++i) {
      if (bytes - offset < kHeaderBytes) return false;
      offsets_[i] = static_cast<uint16_t>(offset);
      std::memcpy(static_cast<void *>(&scratch), base + offset, kHeaderBytes);
      const auto len = checked_frame_bytes(
          scratch, base + offset + kHeaderBytes, bytes - offset);
      if (!len ||
          scratch.response != response || scratch.owner != wire.owner ||
          scratch.op != wire.op || (i && scratch.reserved != 0) ||
          scratch.status > Status::Stale ||
          (!response && scratch.status != Status::Ok)) return false;
      // Each stripe assigns all participants to distinct endpoints.
      const uint64_t bit = uint64_t{1} << scratch.slot;
      if (seen & bit) return false;
      seen |= bit;
      offset += len;
    }
    if (offset != bytes) return false;
    offsets_[count] = static_cast<uint16_t>(offset);
    count_ = count;
    return true;
  }

  uint16_t count() const { return count_; }
  size_t length(size_t i) const {
    return i < count_ ? offsets_[i + 1] - offsets_[i] : 0;
  }
  size_t read(const Message &wire, size_t i, Message &value) const {
    if (i >= count_) return 0;
    const auto *base = reinterpret_cast<const unsigned char *>(&wire);
    const size_t len = length(i);
    std::memcpy(&value, base + offsets_[i], len);
    value.reserved = 0;
    return len;
  }
};
}  // namespace packet

}  // namespace starfish::rdma::ec_update
