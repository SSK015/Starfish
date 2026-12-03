#include "mm/placement/backup_policy.hpp"

#include <iostream>

namespace {

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::cerr << "check failed: " << #condition << " at " << __FILE__ << ':' \
                << __LINE__ << '\n';                                         \
      return false;                                                            \
    }                                                                          \
  } while (false)

using starfish::cache::design1::backup_benefit_score_q16;
using starfish::cache::design1::kBackupBenefitScoreOneQ16;
using starfish::cache::design1::should_reclaim_for_higher_benefit;

bool test_byte_and_request_cost() {
  constexpr uint64_t request_descriptor_bytes = 64;
  const auto small_ec =
      backup_benefit_score_q16(100, 100, 4096, 6144, 6,
                               request_descriptor_bytes);
  const auto large_ec =
      backup_benefit_score_q16(100, 100, 16384, 24576, 6,
                               request_descriptor_bytes);
  const auto small_plain =
      backup_benefit_score_q16(100, 100, 4096, 4096, 1,
                               request_descriptor_bytes);
  CHECK(small_ec == 104448);  // (6144 + 6*64) / 4096 in Q16.
  CHECK(large_ec == 99840);   // Same EC payload ratio, fewer requests/byte.
  CHECK(small_plain == 66560);  // One ordinary write plus one request.
  CHECK(small_ec > large_ec);
  CHECK(small_plain < small_ec);
  return true;
}

bool test_probability_and_ordering() {
  const auto high = backup_benefit_score_q16(90, 80, 4096, 6144, 6, 64);
  const auto medium = backup_benefit_score_q16(60, 80, 4096, 6144, 6, 64);
  CHECK(high > medium);
  CHECK(should_reclaim_for_higher_benefit(medium, high));
  CHECK(!should_reclaim_for_higher_benefit(high, high));
  CHECK(!should_reclaim_for_higher_benefit(high, medium));
  CHECK(backup_benefit_score_q16(0, 100, 4096, 6144, 6, 64) == 0);
  CHECK(backup_benefit_score_q16(100, 100, 0, 6144, 6, 64) == 0);
  CHECK(backup_benefit_score_q16(150, 200, 4096, 6144, 6, 64) ==
        backup_benefit_score_q16(100, 100, 4096, 6144, 6, 64));
  CHECK(kBackupBenefitScoreOneQ16 == 65536);
  return true;
}

}  // namespace

int main() {
  if (!test_byte_and_request_cost() || !test_probability_and_ordering())
    return 1;
  std::cout << "DESIGN1_BACKUP_RANKING_POLICY_TEST_OK cost=bytes_plus_WR_SGE\n";
  return 0;
}
