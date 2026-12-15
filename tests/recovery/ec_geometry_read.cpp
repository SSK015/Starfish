#include "ft/recovery/ec_background_rebuild.hpp"
#include "ft/recovery/ec_read_context.hpp"
#include "transport/rdma/rdma.hpp"
#include <array>
#include <cassert>
#include <bit>
#include <iostream>

int main() {
  using namespace starfish;
  using namespace starfish::cache::ec_read_recovery;
  namespace g = starfish::ec_geometry;
  static_assert(kEcReadSegmentCount == g::kTotal);
  static_assert(cache::ec_background::kOpsPerJob == g::kData + 1);
  static_assert(cache::ec_background::kDualOpsPerJob == g::kData + 2);
  rdma::Configure cfg;
  assert(cfg.ft_ec_data_shards == g::kData);
  assert(cfg.ft_ec_parity_shards == g::kParity);
  auto sequence = rdma::protocol_tag(cfg) | 0x123456u;
  assert((sequence & rdma::kPsnMask) == 0x123456u);
  assert(rdma::matching_protocol(sequence, cfg));
  assert(!rdma::matching_protocol(sequence ^ (1u << 24), cfg));
  cfg.ft_incremental_update = true;
  assert(!rdma::matching_protocol(sequence, cfg));
  assert(rdma::matching_protocol(0x123456u | rdma::protocol_tag(cfg), cfg));

  EcReadContextPool pool(1, 0);
  for (unsigned alive = 1; alive <= g::kAllMask; ++alive) {
    const auto plan = make_ec_read_plan(alive, 0);
    const unsigned population = std::popcount(alive);
    assert(plan.usable == (population >= g::kData));
    assert((plan.read_mask & ~alive) == 0);
    if (!plan.usable) continue;
    assert(std::popcount(plan.read_mask) == g::kData);
    // Exercise all bits of the completion state, including indices 6 and
    // 7, in reverse order with one failed CQE and late duplicate events.
    for (unsigned failed = 0; failed <= g::kTotal; ++failed) {
      uint64_t token = 0;
      EcReadContext *context = nullptr;
      cache::ec_batch::EcStagingGroupSlot scratch;
      assert(pool.acquire(0, 0x100000, 0x200000, 512, alive, 0, scratch,
                          &token, &context));
      for (unsigned i = g::kTotal; i-- > 0;) {
        if (!(alive & (1u << i))) continue;
        assert(pool.mark_segment_posted(token, i));
        auto result = pool.complete_segment_event(token, i, i != failed);
        assert(result.kind == EcReadTokenEventKind::kPending);
      }
      const auto final = pool.finish_posting(token);
      const bool lost = (alive & (1u << failed)) != 0;
      assert(final.kind == (lost ? EcReadTokenEventKind::kRelease
                                 : EcReadTokenEventKind::kWinner));
      assert(final.context == context);
      assert(pool.release(token));
      assert(pool.complete_segment_event(token, 0, true).kind ==
             EcReadTokenEventKind::kIgnored);
    }
  }
  std::cout << "EC_GEOMETRY_READ_PASS k=" << g::kData
            << " m=" << g::kParity << '\n';
}
