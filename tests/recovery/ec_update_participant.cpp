#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ft/ec/small_object_stripe_codec.hpp"
#include "ft/ec/ec_update_participant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using starfish::cache::small_object_stripe_encode_parity_delta;
using starfish::cache::small_object_stripe_encode_shards;
using starfish::cache::small_object_stripe_initialize_encoder;
using starfish::cache::small_object_stripe_rebuild_shards;
using starfish::rdma::ec_update::Message;
using starfish::rdma::ec_update::Op;
using starfish::rdma::ec_update::Participant;
using starfish::rdma::ec_update::Status;

Message make_request(Op op, uint64_t generation, uint32_t owner, uint16_t slot,
                     uint8_t participant, uint64_t offset, uint16_t bytes) {
  Message message{};
  message.op = op;
  message.generation = generation;
  message.owner = owner;
  message.slot = slot;
  message.participant = participant;
  message.offset = offset;
  message.bytes = bytes;
  return message;
}

Status submit(Participant &participant, const Message &message,
              Message &response) {
  return participant.handle(
      message, starfish::rdma::ec_update::wire_bytes(message), response);
}

void fill_payload(Message &message, uint8_t seed) {
  for (size_t i = 0; i < message.bytes; ++i)
    message.payload[i] = static_cast<uint8_t>(seed + 3u * i);
}

void test_normal_replay_abort_and_fences() {
  std::array<uint8_t, 128> memory{};
  for (size_t i = 0; i < memory.size(); ++i)
    memory[i] = static_cast<uint8_t>(0x20u + i);
  const auto before = memory;
  Participant participant(memory.data(), memory.size(), 2);
  Message response{};

  Message data = make_request(Op::DataPrepare, 1, 0, 0, 0, 8, 16);
  fill_payload(data, 0xa0);
  assert(submit(participant, data, response) == Status::Ok);
  for (size_t i = 0; i < data.bytes; ++i)
    assert(response.payload[i] == (before[data.offset + i] ^ data.payload[i]));
  assert(memory == before);

  Message replay{};
  assert(submit(participant, data, replay) == Status::Ok);
  assert(std::memcmp(replay.payload, response.payload, data.bytes) == 0);
  assert(memory == before);

  Message conflicting = data;
  conflicting.payload[0] ^= 1;
  assert(submit(participant, conflicting, response) == Status::Conflict);
  assert(memory == before);

  Message commit = data;
  commit.op = Op::Commit;
  std::memset(commit.payload, 0, sizeof(commit.payload));
  assert(submit(participant, commit, response) == Status::Ok);
  for (size_t i = 0; i < data.bytes; ++i)
    assert(memory[data.offset + i] == static_cast<uint8_t>(0xa0u + 3u * i));
  const auto committed = memory;
  assert(submit(participant, commit, response) == Status::Ok);
  assert(memory == committed);

  // The same logical owner/slot may change endpoint role only at a newer
  // generation.  A delayed old role is stale, not a fresh transaction.
  Message changed_role = make_request(Op::ParityPrepare, 2, 0, 0, 1, 80, 16);
  fill_payload(changed_role, 0x31);
  assert(submit(participant, changed_role, response) == Status::Ok);
  Message old_commit = commit;
  assert(submit(participant, old_commit, response) == Status::Stale);
  Message role_commit = changed_role;
  role_commit.op = Op::Commit;
  std::memset(role_commit.payload, 0, sizeof(role_commit.payload));
  assert(submit(participant, role_commit, response) == Status::Ok);
  Message forbidden_abort = role_commit;
  forbidden_abort.op = Op::Abort;
  assert(submit(participant, forbidden_abort, response) == Status::Conflict);

  Message aborted = make_request(Op::DataPrepare, 3, 0, 0, 0, 8, 16);
  fill_payload(aborted, 0x44);
  assert(submit(participant, aborted, response) == Status::Ok);
  const auto before_abort = memory;
  Message abort = aborted;
  abort.op = Op::Abort;
  std::memset(abort.payload, 0, sizeof(abort.payload));
  assert(submit(participant, abort, response) == Status::Ok);
  assert(submit(participant, abort, response) == Status::Ok);
  assert(memory == before_abort);
  assert(submit(participant, aborted, response) == Status::Conflict);

  // A newer abort fences an old late phase, while a newer prepare may reuse
  // the slot after the terminal abort.
  Message abort_newer = make_request(Op::Abort, 4, 0, 0, 0, 8, 16);
  assert(submit(participant, abort_newer, response) == Status::Ok);
  Message stale_abort = abort_newer;
  stale_abort.generation = 3;
  assert(submit(participant, stale_abort, response) == Status::Stale);
  Message reuse = make_request(Op::DataPrepare, 5, 0, 0, 0, 8, 16);
  fill_payload(reuse, 0x55);
  assert(submit(participant, reuse, response) == Status::Ok);
  Message reuse_abort = reuse;
  reuse_abort.op = Op::Abort;
  assert(submit(participant, reuse_abort, response) == Status::Ok);
}

void test_overlap_and_failure_paths() {
  std::array<uint8_t, 64> memory{};
  Participant participant(memory.data(), memory.size(), 2);
  Message response{};

  Message first = make_request(Op::DataPrepare, 3, 0, 2, 0, 4, 16);
  fill_payload(first, 0x11);
  assert(submit(participant, first, response) == Status::Ok);

  Message overlap = make_request(Op::DataPrepare, 1, 1, 3, 0, 12, 16);
  fill_payload(overlap, 0x22);
  assert(submit(participant, overlap, response) == Status::Conflict);

  // A failed second participant must not cause a speculative image write.
  Message missing_commit = make_request(Op::Commit, 9, 1, 3, 0, 12, 16);
  assert(submit(participant, missing_commit, response) == Status::Invalid);
  for (uint8_t byte : memory) assert(byte == 0);

  Message stale = first;
  stale.generation = 2;
  assert(submit(participant, stale, response) == Status::Stale);

  Message out_of_bounds = make_request(Op::DataPrepare, 1, 0, 4, 0, 60, 8);
  fill_payload(out_of_bounds, 0x33);
  assert(submit(participant, out_of_bounds, response) == Status::Invalid);

  Message bad_owner = first;
  bad_owner.owner = 2;
  assert(submit(participant, bad_owner, response) == Status::Invalid);
}

void test_out_of_order_range_release() {
  using starfish::rdma::ec_update::kSlots;
  constexpr size_t count = 2 * kSlots;
  std::array<uint8_t, 32 * count> memory{};
  Participant participant(memory.data(), memory.size(), 2);
  Message response{};
  auto request = [](size_t i, Op op) {
    auto msg = make_request(op, 1, i / kSlots, i % kSlots, 0, 32 * i, 16);
    fill_payload(msg, 0x30);
    return msg;
  };

  // Fill two history rows and remove reservations out of order.
  // Surviving ranges must still exclude writers.
  for (size_t i = 0; i < count; ++i)
    assert(submit(participant, request(i, Op::DataPrepare), response) ==
           Status::Ok);
  assert(submit(participant, request(0, Op::Commit), response) == Status::Ok);
  assert(submit(participant, request(1, Op::Abort), response) == Status::Ok);
  auto last = request(count - 1, Op::Commit);
  auto bad = last;
  ++bad.offset;
  assert(submit(participant, bad, response) == Status::Conflict);
  auto probe = make_request(Op::DataPrepare, 2, 0, 0, 0, last.offset, 16);
  for (auto start : {last.offset, last.offset - 15, last.offset + 15}) {
    probe.offset = start;
    assert(submit(participant, probe, response) == Status::Conflict);
    probe.op = Op::Abort;
    assert(submit(participant, probe, response) == Status::Conflict);
    probe.op = Op::DataPrepare;
  }
  // A rejected generation did not replace the older terminal fence.
  assert(submit(participant, request(0, Op::Commit), response) == Status::Ok);
  probe.offset = last.offset + last.bytes;
  assert(submit(participant, probe, response) == Status::Ok);
  assert(submit(participant, request(0, Op::Commit), response) == Status::Stale);
  assert(submit(participant, last, response) == Status::Ok);
  auto reuse = make_request(Op::DataPrepare, 2, 0, 1, 0, last.offset, 16);
  assert(submit(participant, reuse, response) == Status::Ok);
  assert(submit(participant, last, response) == Status::Ok);
  for (size_t i = count - 2; i >= 2; --i)
    assert(submit(participant, request(i, Op::Abort), response) == Status::Ok);
  probe.op = Op::Abort;
  reuse.op = Op::Commit;
  assert(submit(participant, probe, response) == Status::Ok);
  assert(submit(participant, reuse, response) == Status::Ok);
  // Every byte should now be available for a single overlapping reservation.
  auto all = make_request(Op::DataPrepare, 3, 0, 0, 0, 0, memory.size());
  assert(submit(participant, all, response) == Status::Ok);
  all.op = Op::Abort;
  assert(submit(participant, all, response) == Status::Ok);
  assert(participant.prepared_entry_count() == count);
}

void test_page_boundaries_and_sparse_owners() {
  using namespace starfish::rdma::ec_update;
  constexpr size_t page = kMaxBytes;
  constexpr uint32_t limit = std::numeric_limits<uint32_t>::max();
  std::vector<uint8_t> bytes(4 * page, 0x5a);
  Participant peer(bytes.data(), bytes.size(), limit);
  Message reply{};
  auto span = make_request(Op::DataPrepare, 7, limit - 1, kSlots - 1, 0,
                           page - 1, page);
  fill_payload(span, 23);
  assert(submit(peer, span, reply) == Status::Ok);

  // Overlap one byte in the predecessor's page, or from the other side
  // of a page boundary. A rejected first ABORT must not create a fence.
  auto probe = make_request(Op::Abort, 1, 0, 1, 0, 2 * page - 2, 2);
  assert(submit(peer, probe, reply) == Status::Conflict);
  probe.op = Op::DataPrepare;
  probe.offset = 0;
  probe.bytes = page;
  assert(submit(peer, probe, reply) == Status::Conflict);
  assert(peer.prepared_entry_count() == 1);
  --probe.bytes;
  assert(submit(peer, probe, reply) == Status::Ok);  // adjacent on the left
  auto right = make_request(Op::ParityPrepare, 1, 2, 1, 1, 2 * page - 1, page);
  fill_payload(right, 47);
  assert(submit(peer, right, reply) == Status::Ok);
  span.op = Op::Abort;
  assert(submit(peer, span, reply) == Status::Ok);
  span.op = Op::DataPrepare;
  assert(submit(peer, span, reply) == Status::Conflict);
  ++span.generation;
  ++span.offset;  // its last byte now overlaps the next start page
  assert(submit(peer, span, reply) == Status::Conflict);
  --span.offset;
  assert(submit(peer, span, reply) == Status::Ok);
  auto unseen = make_request(Op::Commit, 1, limit - 1, 0, 0, 0, 1);
  assert(submit(peer, unseen, reply) == Status::Invalid);
  unseen.owner = limit;
  assert(submit(peer, unseen, reply) == Status::Invalid);
  assert(peer.prepared_entry_count() == 3);
  for (auto *item : {&probe, &right, &span}) {
    item->op = Op::Commit;
    assert(submit(peer, *item, reply) == Status::Ok);
    assert(submit(peer, *item, reply) == Status::Ok);
  }
  assert(!std::memcmp(bytes.data() + span.offset, span.payload, span.bytes));
  for (size_t i = 0; i < right.bytes; ++i)
    assert(bytes[right.offset + i] == (0x5a ^ right.payload[i]));
}

void test_distinct_pages_and_rehash() {
  using namespace starfish::rdma::ec_update;
  // More disjoint pages than index heads. Hash collisions must not reserve
  // the intervening bytes. Force owner-table growth while entries are linked.
  constexpr size_t count = 8 * kSlots + 1;
  std::vector<uint8_t> bytes((count + 1) * kMaxBytes);
  Participant peer(bytes.data(), bytes.size(), count + 1);
  Message reply{};
  auto request = [](size_t i, Op op) {
    auto row = make_request(op, 1, i, i % kSlots, 0, (i + 1) * kMaxBytes, 1);
    row.payload[0] = static_cast<uint8_t>(i + 1);
    return row;
  };
  for (size_t i = 0; i < count; ++i)
    assert(submit(peer, request(i, Op::DataPrepare), reply) == Status::Ok);
  for (size_t n = 0; n < count; ++n) {
    const size_t i = n % 2 ? count - 1 - n / 2 : n / 2;
    const uint64_t offset = (i + 1) * kMaxBytes;
    auto check = make_request(Op::Abort, n + 1, count, 0, 0, offset - 1, 2);
    assert(submit(peer, check, reply) == Status::Conflict);
    auto decision = request(i, i % 2 ? Op::Abort : Op::Commit);
    assert(submit(peer, decision, reply) == Status::Ok);
    assert(submit(peer, check, reply) == Status::Ok);
    assert(bytes[offset] == (i % 2 ? 0 : decision.payload[0]));
  }
  assert(peer.prepared_entry_count() == count + 1);
}

void test_reused_response_and_replay_images() {
  using starfish::rdma::ec_update::kHeaderBytes;
  using starfish::rdma::ec_update::wire_bytes;
  std::array<uint8_t, 256> memory{};
  memory.fill(0xa5);
  Participant participant(memory.data(), memory.size(), 2);
  Message response{};
  response.magic = 0;
  response.version = 0;
  response.reserved = 1;
  auto data = make_request(Op::DataPrepare, 1, 0, 0, 0, 0, 8);
  fill_payload(data, 0x11);
  assert(submit(participant, data, response) == Status::Ok);
  assert(response.magic == data.magic && response.version == data.version);
  assert(response.reserved == 0 && response.response == 1);
  assert(wire_bytes(response) == kHeaderBytes + data.bytes);
  for (size_t i = 0; i < data.bytes; ++i)
    assert(response.payload[i] == (0xa5 ^ data.payload[i]));
  auto commit = data;
  commit.op = Op::Commit;
  assert(submit(participant, commit, response) == Status::Ok);
  assert(wire_bytes(response) == kHeaderBytes);

  // A different owner has since changed the same bytes. Neither a
  // replayed delta nor an irrevocable decision may use the newer image.
  auto parity = make_request(Op::ParityPrepare, 1, 1, 0, 1, 0, 8);
  fill_payload(parity, 0x71);
  assert(submit(participant, parity, response) == Status::Ok);
  assert(wire_bytes(response) == kHeaderBytes);
  auto parity_commit = parity;
  parity_commit.op = Op::Commit;
  assert(submit(participant, parity_commit, response) == Status::Ok);
  const auto changed = memory;
  for (size_t i = 0; i < data.bytes; ++i)
    assert(changed[i] == (data.payload[i] ^ parity.payload[i]));
  std::memset(response.payload, 0, sizeof(response.payload));
  assert(submit(participant, data, response) == Status::Ok);
  for (size_t i = 0; i < data.bytes; ++i)
    assert(response.payload[i] == (0xa5 ^ data.payload[i]));
  assert(submit(participant, commit, response) == Status::Ok);
  parity.payload[0] ^= 1;
  assert(submit(participant, parity, response) == Status::Conflict);
  assert(wire_bytes(response) == kHeaderBytes && memory == changed);

  // Abort-before-prepare does not provision a larger payload. Even a
  // matching prefix cannot authorize reading beyond the older allocation.
  auto late = data;
  late.generation = 2;
  late.bytes = memory.size();
  late.op = Op::Abort;
  assert(submit(participant, late, response) == Status::Ok);
  late.op = Op::DataPrepare;
  assert(submit(participant, late, response) == Status::Conflict);
  assert(submit(participant, commit, response) == Status::Stale);
  ++late.generation;
  assert(participant.handle(late, kHeaderBytes, response) == Status::Invalid);
  assert(wire_bytes(response) == kHeaderBytes && memory == changed);
  assert(submit(participant, late, response) == Status::Ok);
  for (size_t i = 0; i < late.bytes; ++i)
    assert(response.payload[i] == (changed[i] ^ late.payload[i]));
  late.op = Op::Abort;
  assert(submit(participant, late, response) == Status::Ok);
  assert(memory == changed);
}

void assert_rebuilds_all_single_and_double_losses(
    const std::array<std::vector<uint8_t>, 6> &expected, size_t bytes) {
  for (uint8_t alive = 0; alive < 64; ++alive) {
    const unsigned missing = 6u - std::popcount(static_cast<unsigned>(alive));
    if (missing == 0 || missing > 2) continue;

    std::array<std::vector<uint8_t>, 6> recovered = expected;
    std::array<void *, 6> shard_ptrs{};
    for (size_t shard = 0; shard < 6; ++shard) {
      if ((alive & (1u << shard)) == 0)
        std::fill(recovered[shard].begin(), recovered[shard].end(), 0);
      shard_ptrs[shard] = recovered[shard].data();
    }
    assert(small_object_stripe_rebuild_shards(alive, shard_ptrs.data(), bytes));
    for (size_t shard = 0; shard < 6; ++shard)
      assert(recovered[shard] == expected[shard]);
  }
}

void test_delta_full_encode_and_commit_orders(bool narrow) {
  using namespace starfish::rdma::ec_update;
  constexpr std::array<size_t, 5> kSizes{{8, 24, 64, 512, 4096}};

  for (size_t bytes : kSizes) {
    for (uint8_t data_idx = 0; data_idx < 4; ++data_idx) {
      for (size_t order_seed = 0; order_seed < 6; ++order_seed) {
        std::array<std::vector<uint8_t>, 6> shards;
        for (auto &shard : shards) shard.resize(bytes);
        for (size_t shard = 0; shard < 4; ++shard)
          for (size_t i = 0; i < bytes; ++i)
            shards[shard][i] =
                static_cast<uint8_t>(0x10u + 13u * shard + 7u * i + order_seed);

        const void *data_ptrs[4] = {shards[0].data(), shards[1].data(),
                                    shards[2].data(), shards[3].data()};
        void *parity_ptrs[2] = {shards[4].data(), shards[5].data()};
        assert(
            small_object_stripe_encode_shards(data_ptrs, parity_ptrs, bytes));
        const auto initial = shards;

        std::array<std::vector<uint8_t>, 6> expected = initial;
        const size_t first = (order_seed + data_idx) % (bytes - 2);
        if (narrow) {
          expected[data_idx][first] ^= 0x5d;
          expected[data_idx][first + 2] ^= 0x81;
        } else {
          for (size_t i = 0; i < bytes; ++i)
            expected[data_idx][i] ^= static_cast<uint8_t>(0x5du + i);
        }
        const void *expected_data[4] = {expected[0].data(), expected[1].data(),
                                        expected[2].data(), expected[3].data()};
        std::array<std::vector<uint8_t>, 2> expected_parity;
        expected_parity[0].resize(bytes);
        expected_parity[1].resize(bytes);
        void *expected_parity_ptrs[2] = {expected_parity[0].data(),
                                         expected_parity[1].data()};
        assert(small_object_stripe_encode_shards(expected_data,
                                                 expected_parity_ptrs, bytes));

        Participant data_part(shards[data_idx].data(), bytes, 1);
        Participant p0_part(shards[4].data(), bytes, 1);
        Participant p1_part(shards[5].data(), bytes, 1);
        Message data = make_request(Op::DataPrepare, 1, 0, 0, 0, 0,
                                    static_cast<uint16_t>(bytes));
        std::memcpy(data.payload, expected[data_idx].data(), bytes);
        if (narrow) data.version = delta::kVersion;
        Message response{};
        assert(submit(data_part, data, response) == Status::Ok);
        if (narrow) {
          assert(delta::narrow(response) && delta::span(response).start == first);
          assert(delta::span(response).length == 3 && delta::expand(response));
        }
        const auto data_delta = response;
        std::array<uint8_t, 4096> p0_delta{}, p1_delta{};
        assert(small_object_stripe_encode_parity_delta(
            data_idx, data_delta.payload, bytes, p0_delta.data(),
            p1_delta.data()));
        Message p0 = make_request(Op::ParityPrepare, 1, 0, 0, 1, 0,
                                  static_cast<uint16_t>(bytes));
        Message p1 = make_request(Op::ParityPrepare, 1, 0, 0, 2, 0,
                                  static_cast<uint16_t>(bytes));
        std::memcpy(p0.payload, p0_delta.data(), bytes);
        std::memcpy(p1.payload, p1_delta.data(), bytes);
        if (narrow) {
          assert(delta::compact(p0));
          if (order_seed % 2 == 0) assert(delta::compact(p1));  // mixed peers
        }
        assert(submit(p0_part, p0, response) == Status::Ok);
        assert(response.version == kVersion && wire_bytes(response) == kHeaderBytes);
        assert(submit(p1_part, p1, response) == Status::Ok);
        assert(response.version == kVersion && wire_bytes(response) == kHeaderBytes);
        assert(shards[data_idx] == initial[data_idx]);
        assert(shards[4] == initial[4]);
        assert(shards[5] == initial[5]);

        Message duplicate{};
        assert(submit(data_part, data, duplicate) == Status::Ok);
        if (narrow) assert(delta::expand(duplicate));
        assert(std::memcmp(duplicate.payload, data_delta.payload, bytes) == 0);
        assert(submit(p0_part, p0, duplicate) == Status::Ok);
        assert(submit(p1_part, p1, duplicate) == Status::Ok);

        std::array<size_t, 3> order{{0, 1, 2}};
        for (size_t i = 0; i < order_seed; ++i)
          std::next_permutation(order.begin(), order.end());
        Participant *participants[3] = {&data_part, &p0_part, &p1_part};
        Message commits[3] = {data, p0, p1};
        for (size_t position : order) {
          commits[position].op = Op::Commit;
          commits[position].version = kVersion;
          std::memset(commits[position].payload, 0,
                      sizeof(commits[position].payload));
          assert(submit(*participants[position], commits[position], response) ==
                 Status::Ok);
        }
        assert(submit(data_part, commits[0], response) == Status::Ok);
        assert(submit(p0_part, commits[1], response) == Status::Ok);
        assert(submit(p1_part, commits[2], response) == Status::Ok);

        std::array<std::vector<uint8_t>, 6> live;
        live[0] = expected[0];
        live[1] = expected[1];
        live[2] = expected[2];
        live[3] = expected[3];
        live[4] = expected_parity[0];
        live[5] = expected_parity[1];
        assert(shards[data_idx] == live[data_idx]);
        assert(shards[4] == live[4]);
        assert(shards[5] == live[5]);
        assert_rebuilds_all_single_and_double_losses(live, bytes);
      }
    }
  }
}

void test_packed_member_range_prepare_and_delta() {
  constexpr size_t kShardBytes = 2048;
  constexpr size_t kOffset = 512;
  constexpr size_t kSpan = 256;
  constexpr uint8_t kDataShard = 2;
  std::array<std::vector<uint8_t>, 6> shards;
  for (auto &shard : shards) shard.resize(kShardBytes);
  for (size_t shard = 0; shard < 4; ++shard)
    for (size_t i = 0; i < kShardBytes; ++i)
      shards[shard][i] =
          static_cast<uint8_t>(0x21u + shard * 19u + i * 7u);
  const void *data[4] = {shards[0].data(), shards[1].data(),
                         shards[2].data(), shards[3].data()};
  void *parity[2] = {shards[4].data(), shards[5].data()};
  assert(small_object_stripe_encode_shards(data, parity, kShardBytes));
  const auto initial = shards;

  auto expected = initial;
  Message data_prepare = make_request(
      Op::DataPrepare, 11, 0, 0, 0, kOffset, static_cast<uint16_t>(kSpan));
  for (size_t i = 0; i < kSpan; ++i)
    data_prepare.payload[i] = static_cast<uint8_t>(0xd1u + i * 3u);
  std::memcpy(expected[kDataShard].data() + kOffset, data_prepare.payload,
              kSpan);
  const void *next_data[4] = {expected[0].data(), expected[1].data(),
                              expected[2].data(), expected[3].data()};
  void *next_parity[2] = {expected[4].data(), expected[5].data()};
  assert(small_object_stripe_encode_shards(next_data, next_parity,
                                           kShardBytes));

  Participant data_part(shards[kDataShard].data(), kShardBytes, 2);
  Participant p0_part(shards[4].data(), kShardBytes, 2);
  Participant p1_part(shards[5].data(), kShardBytes, 2);
  Message response{};
  assert(submit(data_part, data_prepare, response) == Status::Ok);
  for (size_t i = 0; i < kSpan; ++i) {
    assert(response.payload[i] ==
           (initial[kDataShard][kOffset + i] ^ data_prepare.payload[i]));
  }
  assert(shards == initial);
  const Message old_data_delta = response;

  Message overlapping =
      make_request(Op::DataPrepare, 1, 1, 0, 0, kOffset + 64, 64);
  fill_payload(overlapping, 0x47);
  assert(submit(data_part, overlapping, response) == Status::Conflict);

  std::array<uint8_t, kSpan> p0_delta{}, p1_delta{};
  assert(small_object_stripe_encode_parity_delta(
      kDataShard, old_data_delta.payload, kSpan, p0_delta.data(),
      p1_delta.data()));
  Message p0 = make_request(Op::ParityPrepare, 11, 0, 0, 1, kOffset,
                            static_cast<uint16_t>(kSpan));
  Message p1 = make_request(Op::ParityPrepare, 11, 0, 0, 2, kOffset,
                            static_cast<uint16_t>(kSpan));
  std::memcpy(p0.payload, p0_delta.data(), kSpan);
  std::memcpy(p1.payload, p1_delta.data(), kSpan);
  assert(submit(p0_part, p0, response) == Status::Ok);
  assert(submit(p1_part, p1, response) == Status::Ok);
  assert(shards == initial);

  Message commit = data_prepare;
  commit.op = Op::Commit;
  assert(submit(data_part, commit, response) == Status::Ok);
  commit = p0;
  commit.op = Op::Commit;
  assert(submit(p0_part, commit, response) == Status::Ok);
  commit = p1;
  commit.op = Op::Commit;
  assert(submit(p1_part, commit, response) == Status::Ok);
  assert(shards == expected);
}

void test_incremental_cost_gate() {
  using namespace starfish::rdma::ec_update;
  assert(incremental_2pc_is_cheaper(256, 4096));
  assert(!incremental_2pc_is_cheaper(8, 8));
  assert(reclaim_dead_ratio_met(1, 4, 2500));
  assert(!reclaim_dead_ratio_met(1, 8, 2500));
  assert(!reclaim_dead_ratio_met(0, 0, 2500));
  assert(incremental_2pc_cost_bytes(256) ==
         4u * 256u + 12u * kHeaderBytes);
  assert(full_group_write_cost_bytes(4096) ==
         6u * 4096u + 6u * kHeaderBytes);
}

// Model a memory endpoint disappearing after the COMMIT decision but before
// its image was installed (or after installation with its ACK lost). Only
// surviving participants are required to finish; recovery must match a fresh
// full encode, even when failed nodes still physically contain OLD bytes.
void test_failure_during_commit() {
  for (size_t bytes : {size_t{64}, size_t{4096}}) {
    for (uint8_t target = 0; target < 4; ++target) {
      for (uint8_t alive = 0; alive < 64; ++alive) {
        const auto survivors = std::popcount(static_cast<unsigned>(alive));
        if (survivors != 4 && survivors != 5) continue;
        std::array<std::vector<uint8_t>, 6> shards;
        for (size_t s = 0; s < 6; ++s) shards[s].resize(bytes);
        for (size_t s = 0; s < 4; ++s)
          for (size_t b = 0; b < bytes; ++b)
            shards[s][b] = static_cast<uint8_t>(s * 17 + b * 3);
        const void *data[4] = {shards[0].data(), shards[1].data(),
                               shards[2].data(), shards[3].data()};
        void *parity[2] = {shards[4].data(), shards[5].data()};
        assert(small_object_stripe_encode_shards(data, parity, bytes));
        auto expected = shards;
        for (auto &byte : expected[target]) byte ^= 0x7b;
        const void *next_data[4] = {expected[0].data(), expected[1].data(),
                                    expected[2].data(), expected[3].data()};
        void *next_parity[2] = {expected[4].data(), expected[5].data()};
        assert(
            small_object_stripe_encode_shards(next_data, next_parity, bytes));

        Participant d(shards[target].data(), bytes, 1);
        Participant p0(shards[4].data(), bytes, 1);
        Participant p1(shards[5].data(), bytes, 1);
        Participant *participants[3] = {&d, &p0, &p1};
        const uint8_t positions[3] = {target, 4, 5};
        Message requests[3] = {
            make_request(Op::DataPrepare, 1, 0, 0, 0, 0, bytes),
            make_request(Op::ParityPrepare, 1, 0, 0, 1, 0, bytes),
            make_request(Op::ParityPrepare, 1, 0, 0, 2, 0, bytes)};
        std::memcpy(requests[0].payload, expected[target].data(), bytes);
        Message response{};
        assert(submit(d, requests[0], response) == Status::Ok);
        assert(small_object_stripe_encode_parity_delta(
            target, response.payload, bytes, requests[1].payload,
            requests[2].payload));
        assert(submit(p0, requests[1], response) == Status::Ok);
        assert(submit(p1, requests[2], response) == Status::Ok);
        for (size_t p = 0; p < 3; ++p) {
          requests[p].op = Op::Commit;
          if (!(alive & (1u << positions[p]))) continue;
          assert(submit(*participants[p], requests[p], response) == Status::Ok);
          // An ACK can be lost; retry must not apply a delta twice.
          assert(submit(*participants[p], requests[p], response) == Status::Ok);
        }
        void *rebuild[6];
        for (size_t s = 0; s < 6; ++s) {
          if (!(alive & (1u << s)))
            std::fill(shards[s].begin(), shards[s].end(), 0);
          rebuild[s] = shards[s].data();
        }
        assert(small_object_stripe_rebuild_shards(alive, rebuild, bytes));
        assert(shards == expected);
      }
    }
  }
}

void test_transport_packets() {
  using namespace starfish::rdma::ec_update;
  std::vector<uint8_t> bytes(8192, 0x63);
  Participant peer(bytes.data(), bytes.size(), 2);
  Message input{}, output{}, scratch{};
  auto row = [](size_t slot, Op op, uint8_t lane = 0) {
    auto x = make_request(op, 32 + slot, 1, static_cast<uint16_t>(slot), lane,
                          100 * slot, static_cast<uint16_t>(37 + slot % 7));
    std::memset(x.payload, static_cast<int>(slot + 5), x.bytes);
    return x;
  };
  // Scalar compatibility and negotiation: a v1 peer ignores the offer.
  input = row(0, Op::DataPrepare);
  packet::Writer offer(input);
  assert(offer.append(input) && input.reserved == packet::kOffer);
  assert(peer.handle(input, offer.bytes(), output) == Status::Ok);
  assert(output.reserved == 0 && output.payload[0] == (0x63 ^ 5));
  assert(peer.handle_packet(input, offer.bytes(), output) == offer.bytes());
  assert(output.reserved == packet::kCapable);

  packet::Writer data(input);
  for (size_t i = 0; i < 19; ++i) assert(data.append(row(i, Op::DataPrepare)));
  assert(!data.append(row(20, Op::Abort)));
  const auto before = bytes;
  const auto previous = peer.prepared_entry_count();
  // Reject a truncated tail or duplicated position before executing any
  // prefix. Position zero already exists; no others should appear yet.
  assert(peer.handle_packet(input, data.bytes() - 1, output) == kHeaderBytes);
  assert(output.status == Status::Invalid && peer.prepared_entry_count() == previous);
  auto duplicate = input;
  const uint16_t zero = 0;
  std::memcpy(reinterpret_cast<uint8_t *>(&duplicate) + kHeaderBytes + 37 +
                  offsetof(Message, slot), &zero, sizeof(zero));
  assert(peer.handle_packet(duplicate, data.bytes(), output) == kHeaderBytes);
  assert(output.status == Status::Invalid && peer.prepared_entry_count() == previous);
  auto size = peer.handle_packet(input, data.bytes(), output);
  packet::View view;
  assert(size == data.bytes() && view.parse(output, size, true, scratch));
  assert(view.count() == 19 && bytes == before);
  for (size_t i = 0; i < view.count(); ++i) {
    const auto expected = row(i, Op::DataPrepare);
    assert(view.read(output, i, scratch) == wire_bytes(expected));
    assert(scratch.status == Status::Ok && scratch.op == expected.op &&
           scratch.generation == expected.generation && scratch.slot == i);
    for (size_t j = 0; j < expected.bytes; ++j)
      assert(scratch.payload[j] == (expected.payload[j] ^ 0x63));
  }
  // Each operation has its own decision. Replaying COMMIT never repeats
  // a parity XOR, and a mixed-status reply cannot acknowledge a wrong key.
  for (const auto op : {Op::Abort, Op::Commit, Op::Commit}) {
    packet::Writer command(input);
    for (size_t i = (op == Op::Abort); i < 19; i += 2)
      assert(command.append(row(i, op)));
    size = peer.handle_packet(input, command.bytes(), output);
    assert(view.parse(output, size, true, scratch));
    for (size_t i = 0; i < view.count(); ++i) {
      assert(view.read(output, i, scratch) == kHeaderBytes);
      assert(scratch.op == op && scratch.status == Status::Ok);
    }
  }
  for (size_t i = 0; i < 19; ++i) {
    auto x = row(i, Op::DataPrepare);
    for (size_t j = 0; j < x.bytes; ++j)
      assert(bytes[x.offset + j] == (i % 2 ? 0x63 : x.payload[j]));
  }
  packet::Writer replay(input);
  for (size_t i = 0; i < 19; ++i) assert(replay.append(row(i, Op::DataPrepare)));
  size = peer.handle_packet(input, replay.bytes(), output);
  assert(size < replay.bytes() && view.parse(output, size, true, scratch));
  for (size_t i = 0; i < view.count(); ++i) {
    const auto length = view.read(output, i, scratch);
    assert(scratch.status == (i % 2 ? Status::Conflict : Status::Ok));
    assert(length == kHeaderBytes + (i % 2 ? 0 : scratch.bytes));
  }
  packet::Writer acknowledgements(input);
  for (size_t i = 0; i < kSlots; ++i)
    assert(acknowledgements.append(row(i, Op::Commit)));
  assert(!acknowledgements.append(row(0, Op::Commit)));
  assert(view.parse(input, acknowledgements.bytes(), false, scratch));
  assert(view.count() == kSlots);
  input = make_request(Op::DataPrepare, 1, 0, 0, 0, 0, kMaxBytes);
  packet::Writer largest(input);
  assert(largest.append(input) && !largest.append(row(1, Op::DataPrepare)));
}

void test_packet_parity_images_survive_input_reuse() {
  using namespace starfish::rdma::ec_update;
  std::array<uint8_t, 512> bytes{};
  bytes.fill(0x31);
  Participant peer(bytes.data(), bytes.size(), 2);
  auto a = make_request(Op::ParityPrepare, 2, 1, 0, 1, 0, 107);
  auto b = make_request(Op::ParityPrepare, 8, 1, 1, 1, 107, 131);
  fill_payload(a, 0x41);
  fill_payload(b, 0x89);
  Message in{}, out{}, scratch{};
  auto exchange = [&](Status last) {
    packet::Writer writer(in);
    assert(writer.append(a) && writer.append(b));
    const auto size = peer.handle_packet(in, writer.bytes(), out);
    // The next receive may overwrite the whole bank before commit.
    in = Message{};
    packet::View view;
    assert(view.parse(out, size, true, scratch) && view.count() == 2);
    assert(view.read(out, 0, scratch) == kHeaderBytes &&
           scratch.status == Status::Ok);
    assert(view.read(out, 1, scratch) == kHeaderBytes &&
           scratch.status == last);
  };
  exchange(Status::Ok);
  b.payload[b.bytes - 1] ^= 1;
  exchange(Status::Conflict);
  b.payload[b.bytes - 1] ^= 1;
  for (auto byte : bytes) assert(byte == 0x31);
  a.op = b.op = Op::Commit;
  exchange(Status::Ok);
  exchange(Status::Ok);
  a.op = b.op = Op::ParityPrepare;
  exchange(Status::Ok);
  for (const auto *item : {&a, &b})
    for (size_t i = 0; i < item->bytes; ++i)
      assert(bytes[item->offset + i] == (0x31 ^ item->payload[i]));
}

void test_delta_framing_and_compatibility() {
  using namespace starfish::rdma::ec_update;
  for (size_t width : std::array<size_t, 8>{1, 4, 5, 6, 11, 63, 513, kMaxBytes}) {
    for (size_t pos : {size_t{0}, width / 2, width - 1, width}) {
      auto r = make_request(Op::DataPrepare, 1, 0, 0, 0, 15, width);
      r.response = 1;
      if (pos != width) r.payload[pos] = 0xa9;
      const auto original = r;
      const size_t n = pos == width ? 0 : 1;
      const bool saved = delta::compact(r);
      assert(saved == (delta::kPrefixBytes + n < width));
      assert(valid(r, wire_bytes(r)) && r.bytes == width && r.offset == 15);
      if (saved) {
        assert(!delta::compact(r));
        const auto span = delta::span(r);
        assert(span.length == n && span.start == (n ? pos : 0));
        assert(!n || delta::literal(r)[0] == 0xa9);
        assert(wire_bytes(r) == kHeaderBytes + delta::kPrefixBytes + n);
        for (size_t len = kHeaderBytes; len < wire_bytes(r); ++len)
          assert(!valid(r, len));
        assert(!valid(r, wire_bytes(r) + 1));
      }
      assert(delta::expand(r) == saved);
      assert(r.version == kVersion && wire_bytes(r) == kHeaderBytes + width);
      assert(!std::memcmp(r.payload, original.payload, width));
    }
  }
  std::array<uint8_t, 512> bytes{};
  bytes.fill(0x53);
  Participant peer(bytes.data(), bytes.size(), 2);
  auto data = make_request(Op::DataPrepare, 1, 0, 0, 0, 0, 129);
  std::memset(data.payload, 0x53, data.bytes);
  data.payload[87] ^= 0x2a;
  Message reply{};
  // A v1 offer is a real full-width operation even if the delta is sparse.
  data.reserved = delta::kOffer;
  assert(!packet::multiple(data));
  assert(peer.handle_packet(data, wire_bytes(data), reply) == wire_bytes(data));
  assert(reply.status == Status::Ok && reply.version == kVersion &&
         reply.reserved == delta::kCapable && !packet::multiple(reply));
  data.reserved = 0;
  data.version = delta::kVersion;
  assert(!delta::narrow(data) && !delta::compact(data));
  auto reoffer = data;
  reoffer.reserved = delta::kOffer;
  assert(!valid(reoffer, wire_bytes(reoffer)));
  assert(peer.handle_packet(data, wire_bytes(data), reply) ==
         kHeaderBytes + delta::kPrefixBytes + 1);
  assert(reply.offset == 0 && reply.bytes == data.bytes &&
         delta::span(reply).start == 87 && delta::literal(reply)[0] == 0x2a);
  auto decision = data;
  decision.op = Op::Commit;
  assert(submit(peer, decision, reply) == Status::Invalid);  // decisions stay v1
  assert(reply.version == kVersion && wire_bytes(reply) == kHeaderBytes);
  decision.version = kVersion;
  assert(submit(peer, decision, reply) == Status::Ok);
  // Another transaction changes the visible image before a late replay.
  auto newer = make_request(Op::DataPrepare, 3, 1, 0, 0, 0, data.bytes);
  newer.version = delta::kVersion;
  assert(submit(peer, newer, reply) == Status::Ok);
  assert(reply.version == kVersion && wire_bytes(reply) == wire_bytes(newer));
  newer.version = kVersion;
  newer.op = Op::Commit;
  assert(submit(peer, newer, reply) == Status::Ok);
  assert(submit(peer, data, reply) == Status::Ok && delta::narrow(reply));
  assert(delta::span(reply).start == 87 && delta::literal(reply)[0] == 0x2a);
  data.payload[0] ^= 1;
  assert(submit(peer, data, reply) == Status::Conflict);
  assert(reply.version == kVersion && wire_bytes(reply) == kHeaderBytes);
  assert(bytes[0] == 0 && bytes[87] == 0);

  // Old and new frames coexist in one packet. The first response is
  // header + four bytes for an all-zero delta, the second stays full.
  auto zero = make_request(Op::DataPrepare, 4, 0, 1, 0, 0, 31);
  zero.version = delta::kVersion;
  auto full = make_request(Op::DataPrepare, 4, 0, 2, 0, 32, 39);
  Message in{}, scratch{};
  packet::Writer writer(in);
  assert(writer.append(zero) && writer.append(full));
  const auto received = peer.handle_packet(in, writer.bytes(), reply);
  packet::View view;
  assert(view.parse(reply, received, true, scratch) && view.count() == 2);
  assert(view.length(0) == kHeaderBytes + delta::kPrefixBytes);
  assert(view.length(1) == wire_bytes(full) && !view.length(2));
  assert(view.read(reply, 0, scratch) && delta::narrow(scratch));
  assert(delta::span(scratch).length == 0 && delta::expand(scratch));
  for (size_t i = 0; i < zero.bytes; ++i) assert(scratch.payload[i] == 0);
  assert(view.read(reply, 1, scratch) && scratch.version == kVersion);
}

void test_delta_packet_validation_and_full_reservations() {
  using namespace starfish::rdma::ec_update;
  std::array<uint8_t, 512> bytes{};
  bytes.fill(0x55);
  Participant peer(bytes.data(), bytes.size(), 2);
  auto a = make_request(Op::ParityPrepare, 2, 0, 0, 1, 0, 65);
  auto b = make_request(Op::ParityPrepare, 3, 0, 1, 1, 65, 69);
  a.payload[9] = 0x41;
  b.payload[26] = 0x11;
  b.payload[28] = 0x22;
  const auto wide = a;
  assert(delta::compact(a) && delta::compact(b));
  Message in{}, reply{}, scratch{};
  packet::Writer writer(in);
  assert(writer.append(a) && writer.append(b));
  const auto tail = wire_bytes(a);
  assert(tail % 2 == 1);
  auto invalid = [&](const Message &m, size_t size) {
    assert(peer.handle_packet(m, size, reply) == kHeaderBytes);
    assert(reply.version == kVersion && reply.status == Status::Invalid);
    assert(peer.prepared_entry_count() == 0);
  };
  invalid(in, tail + kHeaderBytes + 3);  // truncated prefix
  invalid(in, writer.bytes() - 1);
  for (const auto span : {delta::Span{68, 3}, delta::Span{1, 0},
                          delta::Span{0, 69}, delta::Span{0, UINT16_MAX}}) {
    auto bad = in;
    std::memcpy(reinterpret_cast<uint8_t *>(&bad) + tail + kHeaderBytes,
                &span, sizeof(span));
    invalid(bad, writer.bytes());
  }
  auto noncanonical = in;
  reinterpret_cast<uint8_t *>(&noncanonical)[writer.bytes() - 1] = 0;
  invalid(noncanonical, writer.bytes());
  assert(peer.handle_packet(in, writer.bytes(), reply) == 2 * kHeaderBytes);
  packet::View view;
  assert(view.parse(reply, 2 * kHeaderBytes, true, scratch));
  for (size_t i = 0; i < 2; ++i) {
    assert(view.read(reply, i, scratch) == kHeaderBytes);
    assert(scratch.status == Status::Ok && scratch.version == kVersion);
  }
  assert(peer.prepared_entry_count() == 2);
  // No nonzero literal touches this offset. Both full ranges still exclude it.
  auto probe = make_request(Op::DataPrepare, 4, 1, 0, 0, 64, 2);
  assert(submit(peer, probe, reply) == Status::Conflict);
  assert(submit(peer, wide, reply) == Status::Ok);  // equivalent dense replay
  auto changed = wide;
  changed.payload[0] = 1;
  assert(submit(peer, changed, reply) == Status::Conflict);
  for (auto byte : bytes) assert(byte == 0x55);
  auto cmd = wide;
  cmd.op = Op::Commit;
  assert(submit(peer, cmd, reply) == Status::Ok);
  assert(submit(peer, a, reply) == Status::Ok);
  assert(submit(peer, cmd, reply) == Status::Ok);
  cmd = b;
  cmd.op = Op::Abort;
  cmd.version = kVersion;
  assert(submit(peer, cmd, reply) == Status::Ok);
  assert(submit(peer, b, reply) == Status::Conflict);
  auto unchanged = make_request(Op::ParityPrepare, 4, 0, 1, 1, 65, 69);
  assert(delta::compact(unchanged) && delta::span(unchanged).length == 0);
  assert(submit(peer, unchanged, reply) == Status::Ok);
  assert(submit(peer, probe, reply) == Status::Conflict);
  unchanged.op = Op::Commit;
  unchanged.version = kVersion;
  assert(submit(peer, unchanged, reply) == Status::Ok);
  for (size_t i = 0; i < bytes.size(); ++i)
    assert(bytes[i] == (i == 9 ? (0x55 ^ 0x41) : 0x55));
}

}  // namespace

int main() {
  test_transport_packets();
  test_delta_framing_and_compatibility();
  test_delta_packet_validation_and_full_reservations();
  test_packet_parity_images_survive_input_reuse();
  test_page_boundaries_and_sparse_owners();
  test_distinct_pages_and_rehash();
  small_object_stripe_initialize_encoder();
  test_normal_replay_abort_and_fences();
  test_overlap_and_failure_paths();
  test_out_of_order_range_release();
  test_reused_response_and_replay_images();
  test_delta_full_encode_and_commit_orders(false);
  test_delta_full_encode_and_commit_orders(true);
  test_packed_member_range_prepare_and_delta();
  test_incremental_cost_gate();
  test_failure_during_commit();
  return 0;
}
