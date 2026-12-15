#pragma once

#include "ft/ec/ec_geometry.hpp"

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
inline size_t wire_bytes(const Message &m) {
  return kHeaderBytes + (carries_payload(m) ? m.bytes : 0);
}
inline bool valid(const Message &m, size_t wire_size) {
  return m.magic == kMagic && m.version == kVersion && m.generation != 0 &&
         m.slot < kSlots && m.participant < kParticipantCount &&
         m.response <= 1 &&
         m.op >= Op::DataPrepare && m.op <= Op::Abort && m.bytes > 0 &&
         m.bytes <= kMaxBytes && wire_size == wire_bytes(m);
}

}  // namespace starfish::rdma::ec_update
