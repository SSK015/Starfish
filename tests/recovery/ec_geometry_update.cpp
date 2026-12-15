#include "ft/ec/ec_update_participant.hpp"
#include "ft/replication/temporary_replica.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <tuple>
#include <utility>

namespace {

namespace geometry = ::starfish::ec_geometry;
namespace protocol = ::starfish::rdma::ec_update;
namespace replica = ::starfish::cache::design2::temporary_replica;

static_assert((geometry::kData == 4 && geometry::kParity == 1) ||
              (geometry::kData == 4 && geometry::kParity == 2) ||
              (geometry::kData == 6 && geometry::kParity == 2));
static_assert(geometry::kTotal == geometry::kData + geometry::kParity);
static_assert(geometry::kData == STARFISH_EC_DATA_SHARDS);
static_assert(geometry::kParity == STARFISH_EC_PARITY_SHARDS);
static_assert(geometry::kDataMask == ((1u << geometry::kData) - 1));
static_assert(geometry::kAllMask == ((1u << geometry::kTotal) - 1));
static_assert(geometry::kDefault ==
              (geometry::kData == 4 && geometry::kParity == 2));
static_assert(protocol::kParticipantCount == geometry::kParity + 1);
static_assert(replica::kTotalCopies == geometry::kParity + 1);
static_assert(replica::kTotalCopiesForEc42 == replica::kTotalCopies);
static_assert(std::tuple_size_v<replica::CopyList> == replica::kTotalCopies);

int failures = 0;

void check(bool value, const char *what) {
  if (value) return;
  ++failures;
  std::cerr << "FAIL: " << what << '\n';
}

protocol::Message make_prepare(std::uint8_t participant, std::uint16_t slot,
                               protocol::Op op) {
  protocol::Message message{};
  message.op = op;
  message.generation = 1;
  message.owner = 0;
  message.slot = slot;
  message.participant = participant;
  message.offset = 16;
  message.bytes = 32;
  for (std::size_t i = 0; i < message.bytes; ++i)
    message.payload[i] = static_cast<std::uint8_t>(0x21 + i + participant);
  return message;
}

bool test_each_participant() {
  for (std::uint8_t participant = 0;
       participant < protocol::kParticipantCount; ++participant) {
    std::array<std::uint8_t, 128> memory{};
    for (std::size_t i = 0; i < memory.size(); ++i)
      memory[i] = static_cast<std::uint8_t>(0x80 + i);
    const auto before = memory;
    protocol::Participant server(memory.data(), memory.size(), 1);
    const auto op = participant == 0 ? protocol::Op::DataPrepare
                                     : protocol::Op::ParityPrepare;
    auto prepare = make_prepare(participant, participant, op);
    protocol::Message response{};
    check(server.handle(prepare, protocol::wire_bytes(prepare), response) ==
              protocol::Status::Ok,
          "geometry participant accepts PREPARE");
    check(protocol::valid(response, protocol::wire_bytes(response)),
          "geometry participant returns a valid response");
    check(memory == before, "PREPARE leaves registered memory unchanged");

    auto commit = prepare;
    commit.op = protocol::Op::Commit;
    std::memset(commit.payload, 0, sizeof(commit.payload));
    check(server.handle(commit, protocol::wire_bytes(commit), response) ==
              protocol::Status::Ok,
          "geometry participant accepts COMMIT");
    for (std::size_t i = 0; i < prepare.bytes; ++i) {
      const auto offset = static_cast<std::size_t>(prepare.offset) + i;
      const auto expected = participant == 0
                                ? prepare.payload[i]
                                : static_cast<std::uint8_t>(
                                      before[offset] ^ prepare.payload[i]);
      check(memory[offset] == expected,
            "COMMIT installs the participant's prepared image");
    }

    auto abort_prepare = make_prepare(
        participant, static_cast<std::uint16_t>(participant + 16), op);
    abort_prepare.offset = 64;
    const auto before_abort = memory;
    check(server.handle(abort_prepare,
                        protocol::wire_bytes(abort_prepare), response) ==
              protocol::Status::Ok,
          "geometry participant accepts a second PREPARE");
    auto abort = abort_prepare;
    abort.op = protocol::Op::Abort;
    std::memset(abort.payload, 0, sizeof(abort.payload));
    check(server.handle(abort, protocol::wire_bytes(abort), response) ==
              protocol::Status::Ok,
          "geometry participant accepts ABORT");
    check(memory == before_abort, "ABORT preserves visible memory");
  }
  return failures == 0;
}

bool test_participant_bounds_and_wire_cost() {
  protocol::Message message{};
  message.op = protocol::Op::ParityPrepare;
  message.generation = 1;
  message.slot = 0;
  message.bytes = 8;
  message.participant =
      static_cast<std::uint8_t>(protocol::kParticipantCount - 1);
  check(protocol::valid(message, protocol::wire_bytes(message)),
        "last configured participant is accepted");
  message.participant = static_cast<std::uint8_t>(protocol::kParticipantCount);
  check(!protocol::valid(message, protocol::wire_bytes(message)),
        "participant outside configured geometry is rejected");

  constexpr std::uint64_t parity = geometry::kParity;
  constexpr std::uint64_t participants = protocol::kParticipantCount;
  check(protocol::incremental_2pc_cost_bytes(64) ==
            64 * (2 + parity) + protocol::kHeaderBytes *
                                      (2 + 2 * parity + 2 * participants),
        "incremental cost scales with parity participant count");
  check(protocol::full_group_write_cost_bytes(64) ==
            64 * geometry::kTotal + protocol::kHeaderBytes * geometry::kTotal,
        "full-group cost scales with total shard count");
  return failures == 0;
}

bool test_replica_copy_count() {
  replica::Directory directory;
  check(directory.initialize(1u << 20, 1u << 20, 1u << 20),
        "replica directory initializes");
  auto credit = directory.reserve(replica::kTotalCopies * 64,
                                  replica::kTotalCopies * 64,
                                  replica::kTotalCopies);
  check(static_cast<bool>(credit), "aggregate Rep credit reserves all copies");
  check(credit.mark_transfer_started(), "aggregate Rep transfer is recorded");

  replica::CopyList copies{};
  for (std::size_t i = 0; i < copies.size(); ++i)
    copies[i] = {static_cast<replica::DomainId>(i), 0x10000 + i * 0x1000};
  const auto alias = directory.insert(
      7, 64, copies,
      [](replica::GroupId, const replica::CopyList &) {}, std::move(credit));
  check(alias != replica::kInvalidAlias,
        "directory publishes one copy for each configured parity plus spare");
  const auto lease = directory.find(alias);
  check(lease && lease.copies().size() == geometry::kParity + 1,
        "published Rep lease carries geometry-sized copy list");
  return failures == 0;
}

}  // namespace

int main() {
  (void)test_each_participant();
  (void)test_participant_bounds_and_wire_cost();
  (void)test_replica_copy_count();
  if (failures != 0) return 1;
  std::cout << "EC_GEOMETRY_UPDATE data=" << geometry::kData
            << " parity=" << geometry::kParity
            << " copies=" << replica::kTotalCopies << " ok\n";
  return 0;
}
