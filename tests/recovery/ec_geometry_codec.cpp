// Geometry-parametric CPU regression coverage for the small-object RS codec.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ft/ec/ec_direct_codec.hpp"
#include "ft/ec/small_object_stripe_codec.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#if __has_include(<infiniband/verbs.h>)
#include "ft/ec/small_object_stripe.hpp"
#include "transport/rdma/config.hpp"

namespace starfish {
static rdma::Configure g_ec_geometry_config;
const rdma::Configure &get_config() { return g_ec_geometry_config; }
}  // namespace starfish

namespace starfish::allocator::remote {
RemoteGlobalHeap remote_global_heap;
}  // namespace starfish::allocator::remote
#endif

namespace {
namespace geometry = ::starfish::ec_geometry;

constexpr size_t kData = geometry::kData;
constexpr size_t kParity = geometry::kParity;
constexpr size_t kTotal = geometry::kTotal;
constexpr size_t kBytes = 257;

uint8_t gf_mul(uint8_t a, uint8_t b) {
  uint8_t result = 0;
  while (b != 0) {
    if ((b & 1u) != 0) result ^= a;
    const bool carry = (a & 0x80u) != 0;
    a = static_cast<uint8_t>(a << 1);
    if (carry) a ^= 0x1d;
    b = static_cast<uint8_t>(b >> 1);
  }
  return result;
}

uint8_t gf_pow(uint8_t base, size_t exponent) {
  uint8_t value = 1;
  for (size_t i = 0; i < exponent; ++i) value = gf_mul(value, base);
  return value;
}

uint8_t coefficient(size_t parity, size_t data) {
  return gf_pow(static_cast<uint8_t>(parity + 1), data);
}

uint8_t test_byte(size_t shard, size_t offset) {
  return static_cast<uint8_t>(0x31u + 47u * shard + 19u * offset +
                              ((shard + 3u) * (offset + 1u) >> 1));
}

size_t popcount(uint8_t value) {
  size_t count = 0;
  for (size_t i = 0; i < kTotal; ++i) {
    count += (value & static_cast<uint8_t>(1u << i)) != 0;
  }
  return count;
}

void test_encode_delta_and_update() {
  std::array<std::vector<uint8_t>, kTotal> encoded;
  for (size_t shard = 0; shard < kData; ++shard) {
    encoded[shard].resize(kBytes);
    for (size_t byte = 0; byte < kBytes; ++byte)
      encoded[shard][byte] = test_byte(shard, byte);
  }
  for (size_t shard = kData; shard < kTotal; ++shard)
    encoded[shard].assign(kBytes, 0);

  std::array<const void *, kData> data{};
  std::array<void *, kParity> parity{};
  for (size_t i = 0; i < kData; ++i) data[i] = encoded[i].data();
  for (size_t i = 0; i < kParity; ++i) parity[i] = encoded[kData + i].data();
  assert(::starfish::cache::small_object_stripe_encode_shards(
      data.data(), parity.data(), kBytes));

  for (size_t p = 0; p < kParity; ++p) {
    for (size_t byte = 0; byte < kBytes; ++byte) {
      uint8_t expected = 0;
      for (size_t d = 0; d < kData; ++d)
        expected ^= gf_mul(coefficient(p, d), encoded[d][byte]);
      assert(encoded[kData + p][byte] == expected);
    }
  }

  constexpr size_t kDeltaBytes = 113;
  std::array<uint8_t, kDeltaBytes> delta{};
  for (size_t i = 0; i < delta.size(); ++i) delta[i] = test_byte(9, i);
  for (size_t data_index = 0; data_index < kData; ++data_index) {
    std::array<std::array<uint8_t, kDeltaBytes>, kParity> parity_delta{};
    for (auto &shard : parity_delta) shard.fill(0xa7);
    uint8_t *last_delta =
        kParity > 1 ? parity_delta.back().data() : nullptr;
    assert(::starfish::cache::small_object_stripe_encode_parity_delta(
        static_cast<uint8_t>(data_index), delta.data(), delta.size(),
        parity_delta[0].data(), last_delta));
    for (size_t p = 0; p < kParity; ++p) {
      for (size_t byte = 0; byte < kDeltaBytes; ++byte) {
        assert(parity_delta[p][byte] ==
               gf_mul(coefficient(p, data_index), delta[byte]));
      }
    }
    if (kParity > 1) {
      const auto before = parity_delta;
      assert(!::starfish::cache::small_object_stripe_encode_parity_delta(
          static_cast<uint8_t>(data_index), delta.data(), delta.size(),
          parity_delta[0].data(), nullptr));
      assert(parity_delta == before);
    }

    std::array<std::array<uint8_t, kDeltaBytes>, kParity> accumulated{};
    for (size_t p = 0; p < kParity; ++p) accumulated[p].fill(0x5c);
    uint8_t *last_accumulated =
        kParity > 1 ? accumulated.back().data() : nullptr;
    assert(::starfish::cache::small_object_stripe_update_parity(
        static_cast<uint8_t>(data_index), delta.data(), delta.size(),
        accumulated[0].data(), last_accumulated));
    for (size_t p = 0; p < kParity; ++p) {
      for (size_t byte = 0; byte < kDeltaBytes; ++byte) {
        assert(accumulated[p][byte] ==
               static_cast<uint8_t>(0x5c ^ parity_delta[p][byte]));
      }
    }
  }
}

void test_direct_variable_length_encode() {
  constexpr size_t kSlot = 192;
  std::array<std::vector<uint8_t>, kData> objects;
  std::array<uint32_t, kData> sizes{};
  std::array<const void *, kData> data{};
  std::array<std::vector<uint8_t>, kParity> parity_storage;
  std::array<void *, kParity> parity{};
  std::array<uint8_t, kSlot> zero_pad{};

  for (size_t d = 0; d < kData; ++d) {
    sizes[d] = static_cast<uint32_t>(d % 3 == 0 ? 0 : kSlot - 17 * (d % 5 + 1));
    if (sizes[d] != 0) {
      objects[d].resize(sizes[d]);
      for (size_t byte = 0; byte < sizes[d]; ++byte)
        objects[d][byte] = test_byte(d + 2, byte);
      data[d] = objects[d].data();
    }
  }
  for (size_t p = 0; p < kParity; ++p) {
    parity_storage[p].assign(kSlot, 0xcc);
    parity[p] = parity_storage[p].data();
  }

  assert(::starfish::cache::encode_direct_shards(
      data.data(), sizes.data(), parity.data(), kSlot, zero_pad.data()));
  for (size_t p = 0; p < kParity; ++p) {
    for (size_t byte = 0; byte < kSlot; ++byte) {
      uint8_t expected = 0;
      for (size_t d = 0; d < kData; ++d) {
        const uint8_t source = byte < sizes[d] ? objects[d][byte] : 0;
        expected ^= gf_mul(coefficient(p, d), source);
      }
      assert(parity_storage[p][byte] == expected);
    }
  }
}

void test_every_supported_erasure_set() {
  std::array<std::vector<uint8_t>, kTotal> original;
  for (size_t shard = 0; shard < kData; ++shard) {
    original[shard].resize(kBytes);
    for (size_t byte = 0; byte < kBytes; ++byte)
      original[shard][byte] = test_byte(shard + 4, byte);
  }
  for (size_t shard = kData; shard < kTotal; ++shard)
    original[shard].assign(kBytes, 0);
  std::array<const void *, kData> data{};
  std::array<void *, kParity> parity{};
  for (size_t i = 0; i < kData; ++i) data[i] = original[i].data();
  for (size_t i = 0; i < kParity; ++i) parity[i] = original[kData + i].data();
  assert(::starfish::cache::small_object_stripe_encode_shards(
      data.data(), parity.data(), kBytes));

  for (uint16_t raw_mask = 1; raw_mask <= geometry::kAllMask; ++raw_mask) {
    const uint8_t missing = static_cast<uint8_t>(raw_mask);
    if (popcount(missing) > kParity) continue;
    auto recovered = original;
    std::array<void *, kTotal> shards{};
    for (size_t i = 0; i < kTotal; ++i) {
      shards[i] = recovered[i].data();
      if ((missing & static_cast<uint8_t>(1u << i)) != 0)
        std::fill(recovered[i].begin(), recovered[i].end(),
                  static_cast<uint8_t>(0xe0u + i));
    }
    const uint8_t alive = static_cast<uint8_t>(~missing) & geometry::kAllMask;
    assert(::starfish::cache::small_object_stripe_rebuild_shards(
        alive, shards.data(), kBytes));
    for (size_t i = 0; i < kTotal; ++i) assert(recovered[i] == original[i]);
  }

  // Exercise single-target repair with a deliberately unsorted survivor list.
  // In 6+2 this supplies six of the seven surviving shards.
  for (size_t missing = 0; missing < kTotal; ++missing) {
    auto recovered = original;
    std::fill(recovered[missing].begin(), recovered[missing].end(), 0xed);
    std::array<uint8_t, kData> survivor_idx{};
    std::array<const void *, kData> survivors{};
    size_t out = 0;
    for (size_t i = kTotal; i-- > 0 && out < kData;) {
      if (i == missing) continue;
      survivor_idx[out] = static_cast<uint8_t>(i);
      survivors[out] = recovered[i].data();
      ++out;
    }
    assert(out == kData);
    assert(::starfish::cache::small_object_stripe_rebuild_one(
        static_cast<uint8_t>(missing), survivor_idx.data(), survivors.data(),
        recovered[missing].data(), kBytes));
    assert(recovered[missing] == original[missing]);
  }

  if (kParity < kTotal) {
    const uint8_t too_many = static_cast<uint8_t>((1u << (kParity + 1)) - 1u);
    auto unchanged = original;
    std::array<void *, kTotal> shards{};
    for (size_t i = 0; i < kTotal; ++i) shards[i] = unchanged[i].data();
    const uint8_t alive = static_cast<uint8_t>(~too_many) & geometry::kAllMask;
    assert(!::starfish::cache::small_object_stripe_rebuild_shards(
        alive, shards.data(), kBytes));
    assert(unchanged == original);
  }
}

#if __has_include(<infiniband/verbs.h>)
void test_manager_geometry_and_metadata() {
  auto &config = ::starfish::g_ec_geometry_config;
  const size_t shard_bytes = ::starfish::rdma::Configure::ft_ec_shard_size_bytes;
  config.server_count = static_cast<int>(kTotal);
  config.server_buffer_size = 4ull * 1024 * 1024;
  config.client_buffer_size = 4ull * 1024 * 1024;
  config.remote_total = config.server_buffer_size * kTotal;
  config.mapping_type = ::starfish::rdma::Configure::MAPPING_RANGE;
  config.ft_method_type = ::starfish::rdma::Configure::FT_EC_BATCH;
  config.ft_method = "ec_batch";
  config.exclusive_cache = true;
  config.ft_ec_data_shards = static_cast<uint8_t>(kData);
  config.ft_ec_parity_shards = static_cast<uint8_t>(kParity);
  config.ft_small_object_cutoff = 4096;
  config.ft_small_stripe_shard_size_bytes = shard_bytes;
  ::starfish::allocator::remote::remote_global_heap.register_remote(
      config.remote_total);

  ::starfish::cache::SmallObjectStripeManager manager;
  manager.init(config.remote_total, shard_bytes);
  assert(manager.enabled());
  ::starfish::cache::SmallObjectStripeManager::SlotGroupHandle group;
  assert(manager.allocate_slot_group(64, &group));
  assert(group.segments.size() == kTotal);
  for (size_t i = 0; i < kTotal; ++i) {
    assert(group.segments[i].shard_idx == i);
    assert(group.segments[i].addr !=
           ::starfish::allocator::remote::InvalidRemoteAddr);
  }

  const uint8_t live_bit = static_cast<uint8_t>(1u << (kData - 1));
  const uint8_t invalid_mask = static_cast<uint8_t>(1u << kData);
  assert(!manager.seal_slot_group(group.id, invalid_mask));
  ::starfish::cache::SmallObjectStripeManager::SlotGroupState state{};
  uint8_t live_mask = 0xff;
  assert(manager.get_slot_group_state(group.id, &state, &live_mask));
  assert(state == ::starfish::cache::SmallObjectStripeManager::kSlotGroupInProgress);
  assert(live_mask == 0);
  std::array<uint32_t, kData> sizes{};
  sizes[kData - 1] = 64;
  assert(manager.seal_slot_group(group.id, live_bit, sizes.data()));
  assert(manager.get_slot_group_state(group.id, &state, &live_mask));
  assert(state == ::starfish::cache::SmallObjectStripeManager::kSlotGroupSealed);
  assert(live_mask == live_bit);

  uint32_t live_objects = 0;
  assert(manager.get_slot_group_object_count(group.id, &live_objects));
  assert(live_objects == 1);
  ::starfish::cache::SmallObjectStripeManager::SlotLayout layout{};
  assert(manager.get_slot_layout(group.segments[kData - 1].addr, &layout));
  assert(layout.parity_addr.size() == kParity);
  for (size_t p = 0; p < kParity; ++p) {
    assert(layout.parity_shard_idx[p] == kData + p);
    assert(layout.parity_addr[p] == group.segments[kData + p].addr);
  }
  const auto metadata = manager.metadata_usage();
  assert(metadata.mapping_bytes != 0 || metadata.region_bytes != 0);
  assert(manager.mark_dead_group(group.id));

  // The packed member and tombstone tables appear for the lifetime of the
  // group. The underlying stripe and hash buckets can remain after release.
  assert(manager.allocate_packed_group(1024, 256, 0, &group, 4));
  const auto packed = manager.metadata_usage();
  assert(manager.mark_dead_group(group.id));
  const auto retired = manager.metadata_usage();
  assert(packed.group_bytes >= retired.group_bytes +
         2 * kData * 4 * sizeof(uint32_t));
}
#endif

}  // namespace

int main() {
  static_assert(kData == ::starfish::cache::kStripeCodecDataShards);
  static_assert(kParity == ::starfish::cache::kStripeCodecParityShards);
  static_assert(kTotal == ::starfish::cache::kStripeCodecShardCount);
  test_encode_delta_and_update();
  test_direct_variable_length_encode();
  test_every_supported_erasure_set();
#if __has_include(<infiniband/verbs.h>)
  test_manager_geometry_and_metadata();
#endif
  std::cout << "EC_GEOMETRY_CODEC_PASS data=" << kData
            << " parity=" << kParity << '\n';
  return 0;
}
