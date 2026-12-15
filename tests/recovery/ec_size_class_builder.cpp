// CPU contract for the whole-object, semantic-group EC builder.
//
// This test uses the real SmallObjectStripeManager and real ISA-L codec, while
// BufferPools receives malloc-backed fake registration callbacks.  It stops
// before RDMA posting and checks the exact record/staging boundary consumed by
// the runtime sender.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#if __has_include(<infiniband/verbs.h>)

#include "ft/ec/ec_size_class_builder.hpp"
#include "ft/ec/ec_update_worker.hpp"
#include "ft/ec/small_object_stripe.hpp"
#include "ft/ec/small_object_stripe_codec.hpp"
#include "transport/rdma/config.hpp"

namespace starfish {
static rdma::Configure g_ec_size_class_config;
const rdma::Configure &get_config() { return g_ec_size_class_config; }
}  // namespace starfish

namespace starfish::allocator::remote {
RemoteGlobalHeap remote_global_heap;
}  // namespace starfish::allocator::remote

namespace {

using starfish::cache::SmallObjectStripeManager;
using starfish::cache::ec_batch::EcBatchStatus;
using starfish::cache::ec_batch::EcSizeClassBuilder;
using starfish::cache::ec_split::BufferPools;
using starfish::cache::ec_read_recovery::RecoveryScratchChunk;

struct Checks {
  int count = 0;
  int failures = 0;

  void check(bool value, const char *what) {
    ++count;
    if (value) {
      std::printf("  ok   %s\n", what);
    } else {
      ++failures;
      std::printf("  FAIL %s\n", what);
    }
  }

  template <typename T, typename U>
  void equal(T got, U want, const char *what) {
    ++count;
    if (got == want) {
      std::printf("  ok   %s\n", what);
      return;
    }
    ++failures;
    std::printf("  FAIL %s (got=%llu want=%llu)\n", what,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(want));
  }
};

struct Registration {
  uint32_t lkey = 0;
};

struct RegistrationContext {
  std::mutex mutex;
  std::vector<std::pair<void *, Registration *>> allocations;
  uint32_t next_lkey = 0x5000;
};

bool allocate_chunk(void *opaque, size_t bytes, RecoveryScratchChunk *out) {
  if (out == nullptr) return false;
  auto &context = *static_cast<RegistrationContext *>(opaque);
  void *base = std::malloc(bytes);
  if (base == nullptr) return false;
  auto *registration = new (std::nothrow) Registration{context.next_lkey++};
  if (registration == nullptr) {
    std::free(base);
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(context.mutex);
    context.allocations.push_back({base, registration});
  }
  *out = {base, registration->lkey, registration};
  return true;
}

void release_chunk(void *opaque, RecoveryScratchChunk chunk) {
  auto &context = *static_cast<RegistrationContext *>(opaque);
  std::lock_guard<std::mutex> lock(context.mutex);
  for (auto it = context.allocations.begin(); it != context.allocations.end();
       ++it) {
    if (it->first != chunk.base || it->second != chunk.registration) {
      continue;
    }
    std::free(it->first);
    delete it->second;
    context.allocations.erase(it);
    return;
  }
  assert(false && "unknown fake registered chunk");
}

bool configure_fixture() {
  auto &config = starfish::g_ec_size_class_config;
  const size_t shard_size = starfish::rdma::Configure::ft_ec_shard_size_bytes;
  config.server_count =
      static_cast<int>(starfish::rdma::Configure::ft_ec_batch_endpoint_count);
  // Enough remote stripe capacity for the explicit 64-open-group bound.
  config.server_buffer_size = 64ull * 1024 * 1024;
  config.client_buffer_size = 4ull * 1024 * 1024;
  config.remote_total =
      config.server_buffer_size * static_cast<size_t>(config.server_count);
  config.mapping_type = starfish::rdma::Configure::MAPPING_RANGE;
  config.ft_method_type = starfish::rdma::Configure::FT_EC_BATCH;
  config.ft_method = "ec_batch";
  config.exclusive_cache = true;
  config.ft_ec_data_shards = 4;
  config.ft_ec_parity_shards = 2;
  config.ft_small_object_cutoff = 4096;
  config.ft_small_stripe_shard_size_bytes = shard_size;
  ::starfish::allocator::remote::remote_global_heap.register_remote(
      config.remote_total);
  return config.is_ec_batch_mode();
}

size_t bin_for_size(size_t size) {
  return ::starfish::allocator::bin_from_wsize(
      ::starfish::allocator::wsize_from_size(size));
}

std::array<std::vector<uint8_t>, 6> copy_record_shards(
    const EcSizeClassBuilder::SealedGroup &record) {
  std::array<std::vector<uint8_t>, 6> shards;
  for (size_t i = 0; i < 4; ++i) {
    const auto *src = static_cast<const uint8_t *>(record.staging.data[i]);
    shards[i].assign(src, src + record.slot_size);
  }
  for (size_t i = 0; i < 2; ++i) {
    const auto *src = static_cast<const uint8_t *>(record.staging.parity[i]);
    shards[4 + i].assign(src, src + record.slot_size);
  }
  return shards;
}

bool recover_all_single_and_double_losses(
    const std::array<std::vector<uint8_t>, 6> &encoded, size_t slot_size) {
  for (uint8_t missing = 1; missing < (1u << 6); ++missing) {
    const unsigned count = __builtin_popcount(static_cast<unsigned>(missing));
    if (count != 1 && count != 2) continue;
    auto recovered = encoded;
    std::array<void *, 6> shards{};
    for (size_t i = 0; i < shards.size(); ++i) {
      shards[i] = recovered[i].data();
      if ((missing & static_cast<uint8_t>(1u << i)) != 0) {
        std::memset(shards[i], 0xcd, slot_size);
      }
    }
    const uint8_t alive = static_cast<uint8_t>(~missing) & 0x3fu;
    if (!starfish::cache::small_object_stripe_rebuild_shards(
            alive, shards.data(), slot_size, 0)) {
      return false;
    }
    if (recovered != encoded) return false;
  }
  return true;
}

bool cleanup_group(SmallObjectStripeManager &manager,
                   EcSizeClassBuilder &builder,
                   const EcSizeClassBuilder::SealedGroup &record) {
  return builder.commit_pending(record.sequence) &&
         builder.release_sent(record) &&
         manager.mark_dead_group(record.group.id);
}

std::array<size_t, 4> lengths_for_bin(size_t requested) {
  const size_t bin = bin_for_size(requested);
  const size_t slot_size = ::starfish::allocator::get_bin_size(bin);
  const size_t lower =
      bin == 0 ? size_t{1} : ::starfish::allocator::get_bin_size(bin - 1) + 1;
  return {slot_size, slot_size - 1,
          slot_size > lower + 7 ? slot_size - 7 : lower, lower};
}

void run_full_case(Checks &checks, SmallObjectStripeManager &manager,
                   BufferPools &pools, size_t requested, uint32_t behavior,
                   size_t owner) {
  const auto lengths = lengths_for_bin(requested);
  std::array<std::vector<uint8_t>, 4> objects;
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i].resize(lengths[i]);
    for (size_t j = 0; j < objects[i].size(); ++j) {
      objects[i][j] =
          static_cast<uint8_t>((j * 17u + i * 53u + requested) & 0xffu);
    }
  }

  EcSizeClassBuilder builder(&manager, &pools, owner);
  checks.check(builder.valid(), "size-class builder is valid");
  std::array<uint64_t, 4> addresses{};
  for (size_t i = 0; i < objects.size(); ++i) {
    const auto status = builder.add_object(
        objects[i].data(), objects[i].size(), &addresses[i], behavior,
        starfish::cache::design2::behavior_group::EcGranularity::Fine);
    checks.check(status == EcBatchStatus::kOk,
                 "whole object staged/sealed with ISA-L backend");
  }
  checks.check(builder.pending_count() == 1,
               "full size-class group is pending");

  EcSizeClassBuilder::SealedGroup record;
  checks.check(builder.peek_pending(&record), "whole group is peekable");
  checks.equal(record.behavior_group, behavior,
               "record preserves semantic behavior key");
  checks.equal(record.live_mask, uint8_t{0xf},
               "whole group has four live slots");
  checks.check(!record.split_object && record.size_class_staging,
               "record is whole-object size-class staging");
  checks.check(record.slot_size ==
                   ::starfish::allocator::get_bin_size(bin_for_size(requested)),
               "record slot size is the exact allocator bin");
  for (size_t i = 0; i < objects.size(); ++i) {
    checks.check(
        addresses[i] == record.group.segments[i].addr &&
            addresses[i] != ::starfish::allocator::remote::InvalidRemoteAddr,
        "object address is published before pending post");
    checks.equal(record.object_sizes[i],
                 static_cast<uint32_t>(objects[i].size()),
                 "record keeps exact object payload size");
  }

  const auto encoded = copy_record_shards(record);
  for (size_t i = 0; i < objects.size(); ++i) {
    const auto *data = static_cast<const uint8_t *>(record.staging.data[i]);
    bool contents_ok = true;
    for (size_t j = 0; j < objects[i].size(); ++j) {
      if (data[j] != objects[i][j]) contents_ok = false;
    }
    for (size_t j = objects[i].size(); j < record.slot_size; ++j) {
      if (data[j] != 0) contents_ok = false;
    }
    checks.check(contents_ok, "data shard copies and zero-pads payload");
  }
  checks.check(recover_all_single_and_double_losses(encoded, record.slot_size),
               "ISA-L RS(4,2) recovers every single/double shard loss");
  checks.check(cleanup_group(manager, builder, record),
               "whole group commits, releases staging, and retires");
}

void run_hole_case(Checks &checks, SmallObjectStripeManager &manager,
                   BufferPools &pools) {
  const auto lengths = lengths_for_bin(128);
  std::array<std::vector<uint8_t>, 2> objects;
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i].resize(lengths[i]);
    std::memset(objects[i].data(), static_cast<int>(0x70 + i),
                objects[i].size());
  }
  EcSizeClassBuilder builder(&manager, &pools, 77);
  uint64_t ignored = 0;
  checks.check(builder.add_object(objects[0].data(), objects[0].size(),
                                  &ignored, 2) == EcBatchStatus::kOk,
               "hole group object zero staged");
  checks.check(builder.add_object(objects[1].data(), objects[1].size(),
                                  &ignored, 2) == EcBatchStatus::kOk,
               "hole group object one staged");
  checks.check(builder.flush() == EcBatchStatus::kOk,
               "flush seals a partial group with holes");

  EcSizeClassBuilder::SealedGroup record;
  checks.check(builder.peek_pending(&record), "partial group is peekable");
  checks.equal(record.live_mask, uint8_t{0x1},
               "two size-class members share one live data shard");
  checks.equal(record.live_count, uint8_t{1},
               "live-count metadata follows occupied data shards");
  checks.equal(record.object_sizes[2], uint32_t{0},
               "hole payload size is zero");
  const auto encoded = copy_record_shards(record);
  bool holes_zero = true;
  for (size_t shard = 1; shard < 4; ++shard) {
    for (uint8_t byte : encoded[shard]) {
      if (byte != 0) holes_zero = false;
    }
  }
  checks.check(holes_zero, "partial group zero-fills unused data shards");
  checks.check(recover_all_single_and_double_losses(encoded, record.slot_size),
               "ISA-L recovery covers every loss mask with holes");
  checks.check(cleanup_group(manager, builder, record),
               "partial group commits and retires cleanly");
}

using EcGranularity =
    starfish::cache::design2::behavior_group::EcGranularity;

void test_batch_cost(Checks &checks) {
  using starfish::cache::ec_update_runtime::BatchCost;
  using Kind = EcGranularity;
  BatchCost cost;
  auto fine = [&](uint32_t group, bool scan = false, size_t bytes = 512) {
    return cost.prefer_fresh(group, Kind::Fine, bytes, bytes, 1, scan);
  };
  checks.check(!fine(1) && !fine(2) && fine(1) && fine(2),
               "interleaved behaviors amortize only their own deltas");
  checks.check(!fine(1, true) && fine(1) && fine(1, true),
               "region scans preserve but do not share copy evidence");
  cost.reset_scan();
  checks.check(!fine(1, true) && fine(1) && fine(1, true),
               "new region restarts only the scan estimate");
  cost.reset_copy();
  checks.check(!fine(1) && fine(1, true),
               "copy backpressure forgets only the copied groups");
  checks.check(!fine(1, false, 4096) && fine(1, false, 4096),
               "two 4K deltas exceed one RS(4,2) write");
  for (unsigned i = 0; i < 20; ++i)
    checks.check(fine(1, false, 4096), "dense run remains amortized");
  checks.check(!fine(1), "different bins cannot share estimates");
  checks.check(!fine(3) && fine(3), "first slot considers 2PC");
  auto packed = [&](Kind kind) {
    const size_t count = kind == Kind::CoarsePacked ? 8 : 2;
    return cost.prefer_fresh(3, kind, 512, 512 * count, count);
  };
  for (int i = 1; i <= 10; ++i) {
    checks.check(packed(Kind::SizeClassPacked) == (i >= 3),
                 "regular occupancy follows two members per shard");
    checks.check(packed(Kind::CoarsePacked) == (i >= 10),
                 "coarse occupancy includes all eight members per shard");
    checks.check(fine(3), "fine copy estimate survives packed traffic");
  }
  // Even a long run cannot amortize more members than a stripe holds.
  // Model a padded 4K shard with room for just one 512B change.
  for (int i = 0; i < 20; ++i)
    checks.check(!cost.prefer_fresh(4, Kind::SizeClassPacked, 512, 4096, 1),
                 "occupancy saturates at the physical stripe capacity");
  BatchCost other;
  checks.check(!other.prefer_fresh(3, Kind::Fine, 512, 512, 1),
               "independent workers never borrow occupancy");
  constexpr size_t window = starfish::rdma::ec_update::kSlots;
  cost.reset();
  (void)fine(3);
  for (size_t i = 1; i < window; ++i) (void)fine(2);
  checks.check(fine(3), "last matching candidate still within one window");
  for (size_t i = 0; i < window; ++i) (void)fine(2);
  checks.check(!fine(3), "sparse streams age out after a transaction window");
  cost.reset();
  for (size_t i = 0; i < window; ++i) (void)fine(1, true);
  cost.reset();
  checks.check(!fine(1, true), "full window with no tail restarts sparse");
  (void)fine(2);
  (void)fine(3);
  for (int i = 0; i < 10; ++i) (void)packed(Kind::CoarsePacked);
  cost.reset();
  checks.check(!fine(2) && !fine(3) && !fine(1, true) &&
                   !packed(Kind::CoarsePacked),
               "flush forgets all streams");
  checks.check(!fine(6) &&
                   !cost.prefer_fresh(0, Kind::NotApplicable, 512, 512, 1) &&
                   !cost.prefer_fresh(0, Kind::CoarsePacked, 512, 4096, 8, true),
               "invalid stream identities cannot alias active estimates");
}

void test_phase_batches() {
  using namespace starfish::rdma::ec_update;
  using Exchange = ClientTransport::Exchange;
  constexpr size_t last = kSlots + 3;  // Sparse endpoint IDs beyond one word.
  starfish::cache::ec_update_runtime::PhaseBatches phase(last + 1);
  auto items = std::make_unique<Exchange[]>(kSlots + 1);
  auto arm = [](Exchange &x) {
    x.posted = false;
    x.send_done.store(false);
    x.response_state.store(1);
  };
  auto live = [](size_t) { return false; };
  auto unexpected = [](size_t, Exchange **, size_t) -> size_t {
    assert(false);
    return 0;
  };
  phase.reset();
  phase.submit(live, unexpected);
  assert(phase.complete(live));
  auto &other = items[kSlots];
  arm(other);
  for (size_t i = 0; i < kSlots; ++i) {
    arm(items[i]);
    phase.add(last, items[i]);
    if (i == 1) phase.add(1, other);
  }
  // Interleaved slots are grouped in endpoint order. Accept a prefix,
  // experience backpressure, and finally accept exactly the same suffix.
  size_t calls = 0;
  auto post = [&](size_t ep, Exchange **list, size_t count) -> size_t {
    ++calls;
    if (calls == 1) {
      assert(ep == 1 && count == 1 && list[0] == &other);
      other.posted = true;
      return 1;
    }
    const size_t begin = calls == 2 ? 0 : 3;
    assert(ep == last && count == kSlots - begin);
    for (size_t i = 0; i < count; ++i)
      assert(list[i] == &items[begin + i] && !list[i]->posted);
    const size_t accepted = calls == 2 ? 3 : calls == 3 ? 0 : count;
    for (size_t i = 0; i < accepted; ++i) list[i]->posted = true;
    return accepted;
  };
  phase.submit(live, post);
  assert(calls == 2 && !phase.complete(live));
  other.send_done.store(true);
  other.response_state.store(3);
  for (size_t i = 0; i < 3; ++i) {
    items[i].send_done.store(true);
    items[i].response_state.store(3);
  }
  phase.submit(live, post);
  assert(calls == 3 && !phase.complete(live));  // Unsent suffix remains.
  phase.submit(live, post);
  assert(calls == 4);
  phase.submit(live, unexpected);
  for (size_t i = kSlots; i-- > 3;) {
    items[i].send_done.store(i != 3);
    items[i].response_state.store(i == 4 ? 2 : 3);
  }
  assert(!phase.complete(live));  // Reply without SEND completion.
  items[3].send_done.store(true);
  assert(!phase.complete(live));  // CQ poller still copying the reply.
  items[4].response_state.store(1);
  assert(!phase.complete(live));  // An unmatched reply is not an ACK.
  items[4].response_state.store(3);
  assert(phase.complete(live));

  // Reuse the same exchange addresses for a new phase. One endpoint dies
  // before posting, one after a partial post. A survivor still needs an ACK.
  phase.reset();
  for (size_t i = 0; i < 4; ++i) arm(items[i]);
  phase.add(0, items[0]);
  phase.add(1, items[1]);
  phase.add(1, items[2]);
  phase.add(last, items[3]);
  auto failed = [](size_t ep) { return ep <= 1; };
  phase.submit([](size_t ep) { return ep == 0; },
               [&](size_t ep, Exchange **list, size_t n) -> size_t {
                 assert((ep == 1 && n == 2) || (ep == last && n == 1));
                 list[0]->posted = true;
                 return 1;
               });
  phase.submit(failed, unexpected);
  assert(!phase.complete(failed));
  assert(items[0].send_done && items[2].send_done && !items[1].send_done);
  items[3].send_done.store(true);
  assert(!phase.complete(failed));
  items[3].response_state.store(3);
  assert(!phase.complete(failed));  // Failed endpoint retains its posted SEND.
  items[1].send_done.store(true);
  assert(phase.complete(failed));

  // Last ACK arrives after the initial completion check, before the
  // deadline scan finds a participant to fence.
  phase.reset();
  arm(other);
  phase.add(1, other);
  phase.submit(live, [&](size_t ep, Exchange **list, size_t count) {
    assert(ep == 1 && count == 1 && list[0] == &other);
    other.posted = true;
    return size_t{1};
  });
  other.send_done.store(true);
  assert(!phase.complete(live));
  other.response_state.store(3);
  assert(phase.complete(live));

  // An endpoint lost before any post has no outstanding transport owner.
  phase.reset();
  arm(other);
  phase.add(1, other);
  assert(!phase.complete(live));
  assert(phase.complete([](size_t ep) { return ep == 1; }));
  assert(other.send_done.load() && !other.posted);
  phase.reset();
  phase.submit(live, unexpected);
  assert(phase.complete(live));
}

void test_batch_capacity_retry(Checks &checks, BufferPools &pools) {
  starfish::cache::ec_update_runtime::Worker worker;
  // A real builder without a manager cannot allocate. Its refusal must
  // leave the source and output address available to the alternate path.
  EcSizeClassBuilder unavailable(nullptr, &pools, 0);
  std::array<uint8_t, 4072> data{};
  for (int mode = 0; mode < 3; ++mode) {
    int probes = 0, updates = 0, blocking = 0, consumed = 0;
    auto fresh = [&](bool probe) {
      checks.check(consumed == 0, "fresh writer sees an unconsumed source");
      if (!probe) {
        ++blocking;
        ++consumed;
        return true;
      }
      ++probes;
      if (mode == 0) {
        ++consumed;
        return true;
      }
      uint64_t address = starfish::allocator::remote::InvalidRemoteAddr;
      const auto status = unavailable.add_object(
          data.data(), data.size(), &address, 1, EcGranularity::SizeClassPacked);
      checks.check(status == EcBatchStatus::kManagerRejected &&
                       address == starfish::allocator::remote::InvalidRemoteAddr,
                   "capacity refusal leaves no published address");
      return false;
    };
    auto hole = [&](bool pressure) {
      checks.check(pressure && consumed == 0 && probes == 1,
                   "pressure reuse retains sole ownership of the source");
      ++updates;
      if (mode != 1) return false;
      ++consumed;
      return true;
    };
    checks.check(worker.stage_batched(fresh, hole) && consumed == 1 &&
                     probes == 1 && updates == (mode != 0) &&
                     blocking == (mode == 2),
                 "exactly one writer accepts every batch outcome");
  }
  checks.check(worker.batched_fresh == 1 && worker.pressure_probes == 2,
               "successful writes and capacity refusals counted separately");
}

void run_granularity_case(Checks &checks, SmallObjectStripeManager &manager,
                          BufferPools &pools, size_t requested,
                          uint32_t behavior, size_t owner,
                          EcGranularity granularity, bool expect_packed) {
  const size_t member_stride =
      ::starfish::allocator::get_bin_size(bin_for_size(requested));
  const bool size_class_packed =
      granularity == EcGranularity::SizeClassPacked &&
      member_stride <= starfish::cache::ec_batch::kEcSizeClassMaxSlotSize / 2;
  const bool coarse_packed =
      granularity == EcGranularity::CoarsePacked &&
      member_stride <= starfish::cache::ec_batch::kEcSizeClassMaxSlotSize / 4;
  const bool physical_packed = size_class_packed || coarse_packed;
  const uint32_t members_per_shard =
      size_class_packed
          ? 2
          : coarse_packed
                ? static_cast<uint32_t>(std::max<size_t>(
                      4, std::bit_ceil(std::max<size_t>(
                             4096, 4 * member_stride)) /
                             member_stride))
                : 1;
  const size_t requested_fragment =
      physical_packed ? static_cast<size_t>(members_per_shard) * member_stride
                      : member_stride;
  const size_t expected_slot_size =
      ::starfish::allocator::get_bin_size(
          bin_for_size(requested_fragment));
  EcSizeClassBuilder::Layout layout;
  checks.check(EcSizeClassBuilder::describe_layout(requested, granularity,
                                                   &layout) &&
                   layout.member_stride == member_stride &&
                   layout.slot_size == expected_slot_size &&
                   layout.slot_bin == bin_for_size(requested_fragment) &&
                   layout.members_per_shard == members_per_shard,
               "update cost uses the encoder's rounded fragment geometry");
  std::array<std::vector<uint8_t>, 3> objects;
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i].resize(requested);
    std::memset(objects[i].data(), static_cast<int>(0x31 + i),
                objects[i].size());
  }

  EcSizeClassBuilder builder(&manager, &pools, owner);
  checks.check(builder.valid(), "granularity builder is valid");
  std::array<uint64_t, 3> addresses{};
  for (size_t i = 0; i < objects.size(); ++i) {
    checks.check(builder.add_object(objects[i].data(), objects[i].size(),
                                    &addresses[i], behavior, granularity) ==
                     EcBatchStatus::kOk,
                 "granularity route stages object");
  }
  checks.check(builder.flush() == EcBatchStatus::kOk,
               "granularity route seals partial group");

  EcSizeClassBuilder::SealedGroup record;
  const bool has_record = builder.peek_pending(&record);
  checks.check(has_record, "granularity record is pending");
  if (!has_record) {
    (void)builder.drop_partial();
    return;
  }
  checks.equal(record.behavior_group, behavior,
               "granularity record preserves behavior key");
  checks.equal(record.slot_size, static_cast<uint32_t>(expected_slot_size),
               "granularity uses its physical fragment stride");
  checks.check(physical_packed == expect_packed,
               "test expectation matches selected physical granularity");
  checks.check((record.packed_objects != nullptr) == physical_packed,
               "packed source list matches physical layout mode");

  bool contents_ok = true;
  if (physical_packed && record.packed_objects == nullptr) {
    (void)cleanup_group(manager, builder, record);
    return;
  }
  if (physical_packed) {
    checks.equal(record.packed_objects->size(), objects.size(),
                 "packed record retains every member source");
    for (size_t i = 0; i < objects.size(); ++i) {
      checks.check(record.packed_objects->at(i).object == objects[i].data() &&
                       record.packed_objects->at(i).size == requested,
                   "packed record preserves each source identity and size");
      const size_t shard = i / members_per_shard;
      const size_t offset = (i % members_per_shard) * member_stride;
      checks.check(addresses[i] ==
                       record.group.segments[shard].addr + offset,
                   "packed member address matches its data-fragment offset");
      const auto *data =
          static_cast<const uint8_t *>(record.staging.data[shard]);
      for (size_t j = 0; j < objects[i].size(); ++j)
        if (data[offset + j] != objects[i][j]) contents_ok = false;
      for (size_t j = objects[i].size(); j < member_stride; ++j)
        if (data[offset + j] != 0) contents_ok = false;
    }
    const size_t occupied_shards =
        (objects.size() + members_per_shard - 1) / members_per_shard;
    const uint8_t expected_mask =
        static_cast<uint8_t>((1u << occupied_shards) - 1u);
    checks.equal(record.live_mask, expected_mask,
                 "packed live mask names only occupied data fragments");
  } else {
    checks.check(record.packed_objects == nullptr,
                 "Fine layout has one whole object per data shard");
    checks.check(addresses[0] == record.group.segments[0].addr &&
                     addresses[1] == record.group.segments[1].addr &&
                     addresses[2] == record.group.segments[2].addr,
                 "Fine objects retain one data shard each");
    checks.equal(record.live_mask, uint8_t{0x7},
                 "Fine layout records three live data shards");
    for (size_t shard = 0; shard < objects.size(); ++shard) {
      const auto *data =
          static_cast<const uint8_t *>(record.staging.data[shard]);
      for (size_t i = 0; i < objects[shard].size(); ++i)
        if (data[i] != objects[shard][i]) contents_ok = false;
      for (size_t i = objects[shard].size(); i < member_stride; ++i)
        if (data[i] != 0) contents_ok = false;
    }
  }
  checks.check(contents_ok,
               "physical data fragments contain payloads and zero padding");
  const auto encoded = copy_record_shards(record);
  checks.check(recover_all_single_and_double_losses(encoded, record.slot_size),
               "physical layout survives every single/double shard loss");
  checks.check(cleanup_group(manager, builder, record),
               "granularity group releases after completion");
}

void run_granularity_interleave_case(Checks &checks,
                                     SmallObjectStripeManager &manager,
                                     BufferPools &pools,
                                     bool size_class_first, size_t owner,
                                     size_t requested) {
  constexpr uint32_t behavior = 2;
  const size_t pool_baseline = pools.in_use();
  const size_t bin = bin_for_size(requested);
  const size_t stride = ::starfish::allocator::get_bin_size(bin);
  const size_t max_slot = starfish::cache::ec_batch::kEcSizeClassMaxSlotSize;
  const size_t packed_bytes = 2 * stride;
  const size_t packed_slot =
      ::starfish::allocator::get_bin_size(bin_for_size(packed_bytes));
  checks.check(stride <= max_slot / 2 && stride > max_slot / 4 &&
                   packed_slot <= max_slot,
               "size-class fits two objects where coarse falls back to one");

  std::array<std::vector<uint8_t>, 4> objects;
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i].resize(requested);
    std::memset(objects[i].data(), static_cast<int>(0x21 + i), requested);
  }
  const std::array<size_t, 4> order =
      size_class_first ? std::array<size_t, 4>{0, 2, 1, 3}
                       : std::array<size_t, 4>{2, 0, 3, 1};
  EcSizeClassBuilder builder(&manager, &pools, owner);
  std::array<uint64_t, 4> addresses{};
  addresses.fill(::starfish::allocator::remote::InvalidRemoteAddr);
  for (size_t object : order) {
    const auto mode = object < 2 ? EcGranularity::SizeClassPacked
                                 : EcGranularity::CoarsePacked;
    checks.check(builder.add_object(objects[object].data(), requested,
                                    &addresses[object], behavior, mode) ==
                     EcBatchStatus::kOk &&
                     addresses[object] !=
                         ::starfish::allocator::remote::InvalidRemoteAddr,
                 "interleaved semantic keys stage and publish independently");
  }
  checks.equal(builder.open_group_count(), size_t{2},
               "same behavior/bin retain separate granularity groups");
  checks.equal(builder.staged_count(behavior, bin), objects.size(),
               "staged count includes both layouts");
  checks.check(builder.flush() == EcBatchStatus::kOk,
               "both interleaved groups flush");
  checks.equal(builder.pending_count(), size_t{2},
               "interleaving yields two physical records");
  checks.equal(builder.sealed_count_for_key(behavior, static_cast<uint32_t>(bin)),
               uint64_t{2}, "records retain their shared behavior/bin key");
  for (size_t i = 0; i < addresses.size(); ++i)
    for (size_t j = i + 1; j < addresses.size(); ++j)
      checks.check(addresses[i] != addresses[j],
                   "interleaved members have distinct addresses");

  auto zero = [](const uint8_t *data, size_t size) {
    return std::all_of(data, data + size, [](uint8_t byte) { return byte == 0; });
  };
  auto member_ok = [&](const uint8_t *data, size_t offset, size_t object) {
    return std::memcmp(data + offset, objects[object].data(), requested) == 0 &&
           zero(data + offset + requested, stride - requested);
  };
  size_t records_seen = 0;
  while (builder.pending_count() != 0 && records_seen < 2) {
    EcSizeClassBuilder::SealedGroup record{};
    const bool has_record = builder.peek_pending(&record);
    checks.check(has_record, "sealed record is readable");
    if (!has_record) break;
    const bool packed = record.packed_objects != nullptr;
    checks.check(record.behavior_group == behavior &&
                     record.slot_size == (packed ? packed_slot : stride) &&
                     record.live_mask == (packed ? 1 : 3) &&
                     record.live_count == (packed ? 1 : 2) &&
                     (!packed || record.packed_objects->size() == 2),
                 "record keeps the selected physical layout and live set");
    bool data_ok = true;
    for (size_t member = 0; member < 2; ++member) {
      const size_t object = packed ? member : member + 2;
      const size_t shard = packed ? 0 : member;
      const size_t offset = packed ? member * stride : 0;
      const uint64_t expected = record.group.segments[shard].addr + offset;
      const bool metadata_ok = packed
          ? record.packed_objects->at(member).object == objects[object].data() &&
                record.packed_objects->at(member).size == requested
          : record.object_sizes[member] == requested;
      checks.check(metadata_ok && addresses[object] == expected,
                   "record preserves each member's source and address");
      data_ok = data_ok && member_ok(
          static_cast<const uint8_t *>(record.staging.data[shard]), offset,
          object);
    }
    const size_t first_unused = packed ? 1 : 2;
    for (size_t shard = first_unused; shard < 4; ++shard) {
      const auto *data = static_cast<const uint8_t *>(record.staging.data[shard]);
      data_ok = data_ok && zero(data, record.slot_size);
    }
    if (packed) {
      const auto *data = static_cast<const uint8_t *>(record.staging.data[0]);
      data_ok = data_ok && zero(data + packed_bytes, record.slot_size - packed_bytes);
    }
    checks.check(data_ok, "records isolate payloads and zero unused bytes");
    const auto id = record.group.id;
    checks.check(cleanup_group(manager, builder, record),
                 "record commits and releases staging");
    SmallObjectStripeManager::SlotGroupState state{};
    uint8_t live_mask = 0xff;
    checks.check(manager.get_slot_group_state(id, &state, &live_mask) &&
                     state == SmallObjectStripeManager::kSlotGroupDead &&
                     live_mask == 0,
                 "reclaimed group clears its live metadata");
    ++records_seen;
    checks.equal(pools.in_use(), pool_baseline + builder.pending_count(),
                 "each record returns one staging lease");
  }
  checks.equal(records_seen, size_t{2}, "both physical records are consumed");
  checks.equal(builder.pending_count(), size_t{0}, "record ring is empty");
  EcSizeClassBuilder::SealedGroup empty{};
  checks.check(!builder.peek_pending(&empty), "consumed record is cleared");
  if (builder.pending_count() != 0 || builder.open_group_count() != 0) {
    (void)builder.abandon_unposted([&](const auto &record) {
      (void)manager.mark_dead_group(record.group.id);
    });
  }
  checks.equal(builder.staging_in_use(), pool_baseline,
               "interleaved staging leases are reclaimed");
}

void run_backpressure_case(Checks &checks, SmallObjectStripeManager &manager,
                           BufferPools &pools) {
  std::array<uint8_t, 128> object{};
  std::memset(object.data(), 0x5a, object.size());
  EcSizeClassBuilder builder(&manager, &pools, 88, 1);
  uint64_t address_a = 0;
  for (size_t i = 0; i < 4; ++i) {
    checks.check(builder.add_object(
                     object.data(), object.size(), &address_a, 0,
                     EcGranularity::Fine) == EcBatchStatus::kOk,
                 "first pending-capacity group stages");
  }
  EcSizeClassBuilder::SealedGroup first;
  checks.check(builder.peek_pending(&first),
               "first group fills pending capacity");

  uint64_t address_b = 0;
  EcBatchStatus final_status = EcBatchStatus::kOk;
  for (size_t i = 0; i < 4; ++i) {
    final_status = builder.add_object(
        object.data(), object.size(), &address_b, 1, EcGranularity::Fine);
  }
  checks.check(final_status == EcBatchStatus::kPendingQueueFull,
               "fourth object reports pending backpressure after consumption");
  checks.check(address_b != ::starfish::allocator::remote::InvalidRemoteAddr,
               "backpressured fourth object retains published address");
  checks.check(builder.group_open() && builder.pending_count() == 1,
               "full backpressured group remains open for retry");

  checks.check(cleanup_group(manager, builder, first),
               "first pending group drains and retires");
  checks.check(builder.flush() == EcBatchStatus::kOk,
               "retained full group seals after pending drain");
  EcSizeClassBuilder::SealedGroup second;
  checks.check(builder.peek_pending(&second), "retained group is sealed once");
  checks.equal(second.behavior_group, uint32_t{1},
               "retained group keeps behavior identity");
  checks.check(cleanup_group(manager, builder, second),
               "retained group commits and retires");
  checks.equal(builder.pending_count(), size_t{0},
               "backpressure pending queue is empty");
}

void run_rejection_case(Checks &checks, SmallObjectStripeManager &manager,
                        BufferPools &pools) {
  EcSizeClassBuilder builder(&manager, &pools, 99);
  std::array<uint8_t, 65537> large{};
  std::array<uint8_t, 64> small{};
  checks.check(builder.add_object(nullptr, small.size(), nullptr, 0) ==
                   EcBatchStatus::kInvalidArgument,
               "null object is rejected");
  checks.check(builder.add_object(small.data(), 0, nullptr, 0) ==
                   EcBatchStatus::kInvalidArgument,
               "zero-sized object is rejected");
  checks.check(builder.add_object(large.data(), 4097, nullptr, 0) ==
                   EcBatchStatus::kObjectTooLarge,
               "legacy size-class route retains the 4 KiB cutoff");
  checks.check(builder.add_object(large.data(), large.size(), nullptr, 0,
                                  EcGranularity::SizeClassPacked) ==
                   EcBatchStatus::kObjectTooLarge,
               "adaptive route rejects objects above the 64 KiB ceiling");
  checks.check(builder.add_object(small.data(), small.size(), nullptr, 6) ==
                   EcBatchStatus::kInvalidArgument,
               "invalid behavior key is rejected");
  checks.check(!builder.group_open() && builder.pending_count() == 0 &&
                   builder.staging_in_use() == 0,
               "rejections do not allocate remote groups or staging");
}

void run_open_limit_case(Checks &checks, SmallObjectStripeManager &manager,
                         BufferPools &pools) {
  EcSizeClassBuilder builder(&manager, &pools, 111);
  std::vector<std::vector<uint8_t>> objects;
  objects.reserve(64);
  // Low allocator IDs are not all canonical request classes: for wsize <= 8
  // bin_from_wsize() rounds several neighboring BinSize entries to the same
  // odd-word class.  Enumerate canonical bins instead of accidentally
  // reusing one (behavior,bin) key and mistaking allocator aliasing for the
  // builder's 64-open-group bound.
  std::array<size_t, 12> canonical_bins{};
  size_t canonical_count = 0;
  for (size_t bin = 0;
       bin < ::starfish::allocator::RegionBinCount && canonical_count < 12;
       ++bin) {
    const size_t size = ::starfish::allocator::get_bin_size(bin);
    if (size > starfish::cache::ec_batch::kEcSizeClassMaxSlotSize) break;
    if (bin_for_size(size) == bin) {
      canonical_bins[canonical_count++] = bin;
    }
  }
  checks.equal(canonical_count, size_t{12},
               "open-limit fixture found 12 canonical bins");
  if (canonical_count != 12) return;
  size_t added = 0;
  bool all_staged = true;
  for (uint32_t behavior = 0; behavior < 6 && added < 64; ++behavior) {
    for (size_t canonical = 0; canonical < 11; ++canonical) {
      if (added == 64) break;
      const size_t bin = canonical_bins[canonical];
      const size_t size = ::starfish::allocator::get_bin_size(bin);
      objects.emplace_back(size, static_cast<uint8_t>(behavior + bin));
      uint64_t address = 0;
      if (builder.add_object(objects.back().data(), size, &address, behavior) !=
          EcBatchStatus::kOk) {
        all_staged = false;
        break;
      }
      ++added;
    }
  }
  checks.check(all_staged && added == 64 && builder.open_group_count() == 64,
               "builder admits exactly 64 bounded open groups");
  const size_t overflow_bin = canonical_bins[11];
  std::vector<uint8_t> overflow(
      ::starfish::allocator::get_bin_size(overflow_bin), 0x3c);
  uint64_t overflow_address = 0;
  checks.check(
      builder.add_object(overflow.data(), overflow.size(), &overflow_address,
                         5) == EcBatchStatus::kStagingExhausted,
      "65th distinct open key is bounded without allocation");
  checks.check(builder.drop_partial() == EcBatchStatus::kOk &&
                   builder.open_group_count() == 0 &&
                   builder.staging_in_use() == 0,
               "bounded open groups release on partial teardown");
}

int run() {
  Checks checks;
  test_batch_cost(checks);
  test_phase_batches();
  checks.check(configure_fixture(), "size-class EC fixture configured");
  const auto &config = starfish::g_ec_size_class_config;
  SmallObjectStripeManager manager;
  manager.init(config.remote_total,
               starfish::rdma::Configure::ft_ec_shard_size_bytes);
  checks.check(manager.enabled(), "real stripe manager initialized");

  RegistrationContext registration;
  BufferPools pools;
  checks.check(pools.init(&registration, allocate_chunk, release_chunk),
               "fake registered BufferPools initialized");
  checks.check(pools.valid(), "fake registered BufferPools valid");
  test_batch_capacity_retry(checks, pools);

  for (const auto requested :
       {size_t{64}, size_t{128}, size_t{512}, size_t{4080}, size_t{4096}}) {
    run_full_case(checks, manager, pools, requested,
                  static_cast<uint32_t>(requested == 4096 ? 5 : 2),
                  requested + 1);
  }
  run_granularity_case(checks, manager, pools, 777, 2, 701,
                       EcGranularity::SizeClassPacked, true);
  run_granularity_case(checks, manager, pools, 4096, 2, 702,
                       EcGranularity::SizeClassPacked, true);
  run_granularity_case(checks, manager, pools, 777, 2, 703,
                       EcGranularity::CoarsePacked, true);
  run_granularity_case(checks, manager, pools, 4096, 2, 704,
                       EcGranularity::CoarsePacked, true);
  run_granularity_case(checks, manager, pools, 32768, 2, 705,
                       EcGranularity::CoarsePacked, false);
  run_granularity_case(checks, manager, pools, 777, 3, 706,
                       EcGranularity::Fine, false);
  run_granularity_case(checks, manager, pools, 65536, 3, 707,
                       EcGranularity::CoarsePacked, false);
  // Largest Friendster adjacency (two 8-byte headers + 5214 neighbors)
  // and a larger bin where the paired shard reaches its exact limit.
  for (const size_t bytes : {16u + 5214u * 4u, 30u * 1024u}) {
    run_granularity_interleave_case(checks, manager, pools, true, 708, bytes);
    run_granularity_interleave_case(checks, manager, pools, false, 709, bytes);
  }
  run_hole_case(checks, manager, pools);
  run_backpressure_case(checks, manager, pools);
  run_rejection_case(checks, manager, pools);
  run_open_limit_case(checks, manager, pools);

  checks.equal(pools.in_use(), size_t{0},
               "all size-class staging leases are returned");
  std::printf("EC_SIZE_CLASS_BUILDER checks=%d failures=%d\n", checks.count,
              checks.failures);
  if (checks.failures == 0) std::puts("EC_SIZE_CLASS_BUILDER_PASS");
  return checks.failures == 0 ? 0 : 1;
}

}  // namespace

#endif  // __has_include(<infiniband/verbs.h>)

int main() {
#if __has_include(<infiniband/verbs.h>)
  return run();
#else
  std::puts("EC_SIZE_CLASS_BUILDER_SKIP_NO_VERBS");
  return 0;
#endif
}
