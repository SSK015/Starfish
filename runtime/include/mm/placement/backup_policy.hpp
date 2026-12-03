#pragma once

#include <cstdint>

namespace starfish::cache::design1 {

using BackupBenefitScoreQ16 = uint32_t;
inline constexpr BackupBenefitScoreQ16 kBackupBenefitScoreOneQ16 = 1u << 16;

// Scores expected avoided remote-write work per retained payload byte.
// The request_cost_bytes term models one posted RDMA work request plus its
// scatter/gather descriptor as byte-equivalent host work; callers supply the
// concrete transport descriptor size. EC write_bytes/requests include parity.
constexpr BackupBenefitScoreQ16 backup_benefit_score_q16(
    uint32_t clean_pct, uint32_t refetch_pct, uint64_t retained_bytes,
    uint64_t write_bytes, uint64_t write_requests,
    uint64_t request_cost_bytes) {
  if (retained_bytes == 0) return 0;
  const uint64_t clean = clean_pct > 100 ? 100 : clean_pct;
  const uint64_t refetch = refetch_pct > 100 ? 100 : refetch_pct;
  const uint64_t expected_work_bytes =
      write_bytes + write_requests * request_cost_bytes;
  const uint64_t probability_product = clean * refetch;
  const uint64_t work_per_retained_byte_q16 =
      expected_work_bytes * kBackupBenefitScoreOneQ16 / retained_bytes;
  return static_cast<BackupBenefitScoreQ16>(
      probability_product * work_per_retained_byte_q16 / 10000);
}

// Stable deterministic ranking; strict inequality preserves equal-score
// backups instead of churning them under a full budget.
constexpr bool should_reclaim_for_higher_benefit(
    BackupBenefitScoreQ16 victim, BackupBenefitScoreQ16 incoming) {
  return victim < incoming;
}

}  // namespace starfish::cache::design1
