#pragma once

#include "ft/ec/ec_update_protocol.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>

namespace starfish::rdma::ec_update {

// The participant is deliberately single-threaded.  The owner of the data
// receive CQ calls handle() and is also the only code that touches the
// prepared-image table or the registered server memory through this class.
// The table stores images rather than pointers into an incoming SEND buffer;
// a client may reuse its SEND slot as soon as the response is received.
class Participant {
 public:
  enum class State : uint8_t { Prepared = 1, Committed = 2, Aborted = 3 };

 private:
  struct Entry {
    uint64_t generation = 0;
    uint64_t offset = 0;
    uint16_t bytes = 0;
    uint16_t capacity = 0;
    uint8_t participant = 0;
    State state = State::Aborted;
    // Only linked while prepared. The predecessor link points into a
    // stable entry or the fixed bucket array, never a receive buffer.
    Entry *next = nullptr;
    Entry **link = nullptr;
    // The first half is the original PREPARE payload for replay checks.
    // The second is visible bytes XOR that payload. For data, commit the
    // first half and replay the second as the delta. For parity, commit
    // the second half, retaining the incoming delta in the first.
    std::unique_ptr<uint8_t[]> storage;

    const uint8_t *derived() const { return storage.get() + capacity; }
  };

  uint8_t *memory_ = nullptr;
  size_t capacity_ = 0;
  size_t owner_limit_ = 0;

  // A packet's frames all name the same owner. Keep one lazily allocated
  // row per observed owner, with a zero generation for unused slots.
  // Terminal images remain addressable for replay. Rehashing the map does
  // not invalidate any row pointers, and no rows are ever erased.
  using Row = std::array<Entry, kSlots>;
  std::unordered_map<uint32_t, Row> rows_;
  Row *cached_row_ = nullptr;
  uint32_t cached_owner_ = 0;
  size_t entry_count_ = 0;

  // One small index per participant, independent of remote memory size
  // and the configured owner limit. Collisions only lengthen a chain.
  static constexpr size_t kBuckets = std::bit_ceil(8 * kSlots);
  std::unique_ptr<Entry *[]> prepared_ = std::make_unique<Entry *[]>(kBuckets);
  Message scratch_in_{}, scratch_out_{};

  bool valid_request(const Message &request, size_t wire_size,
                     const uint8_t *payload) const {
    if (wire_size < kHeaderBytes ||
        checked_frame_bytes(request, payload, wire_size) != wire_size ||
        request.response != 0 ||
        memory_ == nullptr || request.owner >= owner_limit_ ||
        request.offset > capacity_ ||
        static_cast<size_t>(request.bytes) > capacity_ - request.offset) {
      return false;
    }

    if (request.op == Op::DataPrepare) {
      if (request.participant != 0) return false;
    } else if (request.op == Op::ParityPrepare) {
      if (request.participant == 0) return false;
    } else if (request.op == Op::Commit || request.op == Op::Abort) {
      // Commit and abort carry only the fixed header.  bytes remains in
      // the header so that the participant can fence a slot identity.
      if (wire_size != kHeaderBytes) return false;
    } else {
      return false;
    }
    return true;
  }

  static void init_response(const Message &request, Message &response) {
    // The registered SEND slot may contain a prior response. Initialize
    // every header field. Only a successful DataPrepare sends payload,
    // and both new and replayed prepares overwrite its full wire length.
    response.magic = kMagic;
    response.version = kVersion;
    response.reserved = 0;
    response.op =
        (static_cast<uint8_t>(request.op) >=
             static_cast<uint8_t>(Op::DataPrepare) &&
         static_cast<uint8_t>(request.op) <= static_cast<uint8_t>(Op::Abort))
            ? request.op
            : Op::DataPrepare;
    response.status = Status::Invalid;
    response.generation = request.generation;
    response.offset = request.offset;
    response.owner = request.owner;
    response.slot = request.slot;
    response.bytes =
        request.bytes == 0
            ? 1
            : static_cast<uint16_t>(request.bytes > kMaxBytes ? kMaxBytes
                                                              : request.bytes);
    response.participant = request.participant < kParticipantCount
                                ? request.participant
                                : 0;
    response.response = 1;
  }

  Entry *lookup(const Message &request, bool create = false) {
    if (cached_row_ == nullptr || cached_owner_ != request.owner) {
      const auto row = create ? rows_.try_emplace(request.owner).first
                              : rows_.find(request.owner);
      if (row == rows_.end()) return nullptr;
      cached_owner_ = request.owner;
      cached_row_ = &row->second;
    }
    auto &entry = (*cached_row_)[request.slot];  // valid_request checked slot
    return create || entry.generation ? &entry : nullptr;
  }

  static size_t bucket(uint64_t page) {
    // Mix high address bits as equal offsets on consecutive shards are
    // common. Hash equality alone never establishes an overlap.
    return (page * 0x9e3779b97f4a7c15ULL) >>
           (64 - std::countr_zero(kBuckets));
  }

  bool overlaps_prepared(const Message &request) const {
    // Every nonempty range is at most kMaxBytes. An overlapping range must
    // start in a page touched by this request or in its predecessor. Check
    // exact half-open byte ranges, including unaligned two-page requests.
    const uint64_t end = request.offset + request.bytes;  // validated
    const uint64_t first = request.offset / kMaxBytes;
    const uint64_t last = (end - 1) / kMaxBytes;
    for (uint64_t page = first ? first - 1 : 0; page <= last; ++page) {
      for (auto *e = prepared_[bucket(page)]; e; e = e->next)
        if (e->offset < end && request.offset < e->offset + e->bytes)
          return true;
    }
    return false;
  }

  void link_prepared(Entry &entry) {
    auto &head = prepared_[bucket(entry.offset / kMaxBytes)];
    entry.next = head;
    entry.link = &head;
    if (head) head->link = &entry.next;
    head = &entry;
  }

  static void release_prepared(Entry &entry) {
    *entry.link = entry.next;
    if (entry.next) entry.next->link = entry.link;
    entry.link = nullptr;
    entry.next = nullptr;
  }

  Status prepare(const Message &request, const uint8_t *payload,
                 Message &response) {
    Entry *found = lookup(request);
    if (found) {
      Entry &entry = *found;
      if (request.generation < entry.generation) {
        response.status = Status::Stale;
        return response.status;
      }
      if (request.generation == entry.generation) {
        // An ABORT can fence a generation without receiving its payload.
        // In that case storage may still belong to a smaller, older image.
        if (entry.state == State::Aborted ||
            entry.participant != request.participant ||
            entry.offset != request.offset || entry.bytes != request.bytes ||
            std::memcmp(entry.storage.get(), payload, entry.bytes) !=
                0) {
          response.status = Status::Conflict;
          return response.status;
        }
        response.status = Status::Ok;
        if (request.op == Op::DataPrepare)
          std::memcpy(response.payload, entry.derived(), entry.bytes);
        return response.status;
      }
      if (entry.state == State::Prepared) {
        // A slot cannot be reused while its previous prepare is
        // undecided.  The coordinator must COMMIT or ABORT first.
        response.status = Status::Conflict;
        return response.status;
      }
    }

    if (overlaps_prepared(request)) {
      response.status = Status::Conflict;
      return response.status;
    }

    // Only overwrite a terminal entry after all conflict checks pass.  A
    // rejected newer generation must leave the previous generation fence
    // intact so a delayed old COMMIT remains stale.
    Entry &entry = found ? *found : *lookup(request, true);
    // Finish any allocations before replacing a terminal generation.
    std::unique_ptr<uint8_t[]> larger;
    if (entry.capacity < request.bytes)
      larger = std::make_unique<uint8_t[]>(2 * request.bytes);
    if (larger) {
      entry.storage = std::move(larger);
      entry.capacity = request.bytes;
    }
    if (!found) ++entry_count_;
    entry.generation = request.generation;
    entry.offset = request.offset;
    entry.bytes = request.bytes;
    entry.participant = request.participant;
    entry.state = State::Prepared;
    link_prepared(entry);
    std::memcpy(entry.storage.get(), payload, entry.bytes);
    const auto *current = memory_ + entry.offset;
    auto *derived = entry.storage.get() + entry.capacity;
    for (size_t i = 0; i < entry.bytes; ++i)
      derived[i] = current[i] ^ payload[i];
    if (request.op == Op::DataPrepare)
      std::memcpy(response.payload, derived, entry.bytes);

    response.status = Status::Ok;
    return response.status;
  }

  Status commit(const Message &request, Message &response) {
    Entry *found = lookup(request);
    if (!found) {
      response.status = Status::Invalid;
      return response.status;
    }
    Entry &entry = *found;
    if (request.generation < entry.generation) {
      response.status = Status::Stale;
      return response.status;
    }
    if (request.generation > entry.generation) {
      response.status = Status::Invalid;
      return response.status;
    }
    if (entry.participant != request.participant ||
        entry.offset != request.offset || entry.bytes != request.bytes) {
      response.status = Status::Conflict;
      return response.status;
    }
    if (entry.state == State::Committed) {
      response.status = Status::Ok;
      return response.status;
    }
    if (entry.state == State::Aborted || entry.storage == nullptr) {
      response.status = Status::Conflict;
      return response.status;
    }

    const uint8_t *image =
        entry.participant == 0 ? entry.storage.get() : entry.derived();
    std::memcpy(memory_ + entry.offset, image, entry.bytes);
    release_prepared(entry);
    entry.state = State::Committed;
    response.status = Status::Ok;
    return response.status;
  }

  Status abort(const Message &request, Message &response) {
    Entry *found = lookup(request);
    if (found) {
      Entry &entry = *found;
      if (request.generation < entry.generation) {
        response.status = Status::Stale;
        return response.status;
      }
      if (request.generation == entry.generation) {
        if (entry.participant != request.participant ||
            entry.offset != request.offset || entry.bytes != request.bytes) {
          response.status = Status::Conflict;
          return response.status;
        }
        if (entry.state == State::Committed) {
          // A commit decision is irrevocable; do not overwrite the
          // committed image with a compensating write.
          response.status = Status::Conflict;
          return response.status;
        }
        if (entry.state == State::Aborted) {
          response.status = Status::Ok;
          return response.status;
        }
        release_prepared(entry);
        entry.state = State::Aborted;
        response.status = Status::Ok;
        return response.status;
      }
      if (entry.state == State::Prepared) {
        response.status = Status::Conflict;
        return response.status;
      }
    }

    // Record an abort even when PREPARE never reached this participant.
    // That prevents a delayed PREPARE of the same generation from
    // resurrecting a transaction after the coordinator decided to abort.
    if (overlaps_prepared(request)) {
      response.status = Status::Conflict;
      return response.status;
    }
    Entry &entry = found ? *found : *lookup(request, true);
    if (!found) ++entry_count_;
    entry.generation = request.generation;
    entry.offset = request.offset;
    entry.bytes = request.bytes;
    entry.participant = request.participant;
    entry.state = State::Aborted;
    response.status = Status::Ok;
    return response.status;
  }

 public:
  Participant(void *memory, size_t capacity, size_t owner_limit)
      : memory_(static_cast<uint8_t *>(memory)),
        capacity_(capacity),
        owner_limit_(owner_limit) {}

  Participant(const Participant &) = delete;
  Participant &operator=(const Participant &) = delete;

  // Returns the status placed in response.  wire_size must be the exact
  // byte length reported by the receive CQE; malformed requests still get a
  // fixed-header INVALID response so the client can release its SEND slot.
  Status handle(const Message &request, size_t wire_size, Message &response) {
    return handle_frame(request, wire_size, request.payload, response);
  }

 private:
  Status handle_frame(const Message &request, size_t wire_size,
                      const uint8_t *payload, Message &response) {
    init_response(request, response);
    if (!valid_request(request, wire_size, payload)) return response.status;

    if (request.op == Op::DataPrepare) {
      const auto status = prepare(request, payload, response);
      // Both initial and replayed replies come from the full saved delta.
      if (request.version == delta::kVersion && status == Status::Ok)
        delta::compact(response);
      return status;
    }
    if (request.op == Op::ParityPrepare) {
      // Normalize before conflict detection and replay comparison. Prepared
      // images retain the original full range and no pointer into this frame.
      if (request.version == delta::kVersion) {
        delta::expand_into(scratch_in_.payload, request.bytes, payload);
        payload = scratch_in_.payload;
      }
      return prepare(request, payload, response);
    }
    if (request.op == Op::Commit) return commit(request, response);
    if (request.op == Op::Abort) return abort(request, response);
    return response.status;
  }

 public:
  // This participant is single-threaded. Scratch buffers are reused
  // across all QPs; only the registered output survives this call.
  size_t handle_packet(const Message &in, size_t bytes, Message &out) {
    if (bytes >= kHeaderBytes && packet::multiple(in)) {
      packet::View frames;
      if (!frames.parse(in, bytes, false, scratch_in_)) {
        init_response(in, out);
        return kHeaderBytes;
      }
      packet::Writer replies(out);
      // parse() validated every frame before any operation can take
      // effect. Copy only the potentially unaligned fixed header. PREPARE
      // consumes the payload synchronously and saves its own replay image.
      const auto *frame = reinterpret_cast<const uint8_t *>(&in);
      for (size_t i = 0; i < frames.count(); ++i) {
        std::memcpy(static_cast<void *>(&scratch_in_), frame, kHeaderBytes);
        scratch_in_.reserved = 0;
        const size_t length = frames.length(i);
        handle_frame(scratch_in_, length, frame + kHeaderBytes, scratch_out_);
        frame += length;
        if (!replies.append(scratch_out_)) std::abort();
      }
      return replies.bytes();
    }
    handle(in, bytes, out);
    if (bytes >= kHeaderBytes && out.status == Status::Ok) {
      if (in.version == kVersion && in.reserved == delta::kOffer)
        out.reserved = delta::kCapable;
      else if (in.reserved == packet::kOffer)
        out.reserved = packet::kCapable;
    }
    return wire_bytes(out);
  }

  size_t prepared_entry_count() const { return entry_count_; }
};

}  // namespace starfish::rdma::ec_update
