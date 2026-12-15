#pragma once

namespace starfish::cache {

inline size_t ConcurrentArrayCache::ranked_backup_profile_index(
    const FarObjectEntry &entry, size_t size) const {
  const uint32_t owner_id = entry.logical_owner_id();
  size_t base;
  if (owner_id != 0) {
    ASSERT(owner_id < kMaxLogicalObjectCount);
    base = kBackupBehaviorGroupCount + owner_id;
  } else {
    base = backup_behavior_group_for_size(size);
  }
  const auto &config = ::starfish::get_config();
  const bool ec_write = config.is_ec_batch_mode() && !entry.is_recomputable();
  return base + (ec_write ? 0 : kRankedBackupBaseProfileCount);
}

inline void ConcurrentArrayCache::erase_ranked_backup_candidate_locked(
    RankedBackupCandidateRegistry &registry, RankedBackupCandidateShard &shard,
    size_t index) {
  FarObjectEntry *entry = shard.entries[index];
  FarObjectEntry *tail = shard.entries.back();
  shard.entries[index] = tail;
  shard.entries.pop_back();
  const auto found = shard.indices.find(entry);
  ASSERT(found != shard.indices.end());
  const auto profile_index = found->second.profile_index;
  shard.indices.erase(found);
  if (tail != entry) shard.indices[tail].index = index;
  shard.scan_cursor =
      shard.entries.empty() ? 0 : shard.scan_cursor % shard.entries.size();
  remove_ranked_backup_profile_locked(registry, shard, profile_index);
}

inline size_t ConcurrentArrayCache::ranked_backup_candidate_shard(
    const FarObjectEntry *entry) const {
  return (reinterpret_cast<uintptr_t>(entry) >> 3) %
         kRankedBackupCandidateShardCount;
}

inline size_t ConcurrentArrayCache::ranked_backup_candidate_sample_shift() const {
  return ranked_backup_candidate_sample_shift_value;
}

inline bool ConcurrentArrayCache::ranked_backup_candidate_selected(
    const FarObjectEntry *entry) const {
  if (!ranked_backup_policy_enabled() || entry == nullptr) return false;
  const size_t shift = ranked_backup_candidate_sample_shift();
  if (shift == 0) return true;
  uint64_t hash = reinterpret_cast<uintptr_t>(entry) >> 3;
  hash ^= hash >> 30;
  hash *= 0xbf58476d1ce4e5b9ULL;
  hash ^= hash >> 27;
  hash *= 0x94d049bb133111ebULL;
  hash ^= hash >> 31;
  return (hash & ((uint64_t{1} << shift) - 1)) == 0;
}

inline void ConcurrentArrayCache::add_ranked_backup_profile_locked(
    RankedBackupCandidateRegistry &registry,
    RankedBackupCandidateShard &shard, size_t profile_index) {
  auto &count = shard.profile_counts[profile_index];
  if (count++ == 0) {
    const uint32_t previous =
        registry.active_profile_shards[profile_index].fetch_add(
            1, std::memory_order_relaxed);
    if (previous == 0)
      registry.active_profile_count.fetch_add(1, std::memory_order_relaxed);
  }
}

inline void ConcurrentArrayCache::remove_ranked_backup_profile_locked(
    RankedBackupCandidateRegistry &registry,
    RankedBackupCandidateShard &shard, size_t profile_index) {
  auto it = shard.profile_counts.find(profile_index);
  ASSERT(it != shard.profile_counts.end() && it->second != 0);
  if (--it->second != 0) return;
  shard.profile_counts.erase(it);
  const uint32_t previous =
      registry.active_profile_shards[profile_index].fetch_sub(
          1, std::memory_order_relaxed);
  ASSERT(previous != 0);
  if (previous == 1)
    registry.active_profile_count.fetch_sub(1, std::memory_order_relaxed);
}

inline void ConcurrentArrayCache::register_ranked_backup_candidate(FarObjectEntry *entry, size_t size) {
  if (!ranked_backup_candidate_selected(entry)) return;
  auto &registry = *ranked_backup_candidates;
  auto &shard = registry.shards[ranked_backup_candidate_shard(entry)];
  std::lock_guard<std::mutex> lock(shard.mutex);
  if (shard.indices.find(entry) != shard.indices.end()) return;
  const size_t profile_index = ranked_backup_profile_index(*entry, size);
  const uint64_t generation = shard.next_generation++;
  auto [it, inserted] = shard.indices.emplace(
      entry, RankedBackupCandidateRecord{shard.entries.size(), profile_index,
                                         generation});
  if (inserted) {
    shard.entries.push_back(entry);
    add_ranked_backup_profile_locked(registry, shard, profile_index);
  }
}

inline void ConcurrentArrayCache::unregister_ranked_backup_candidate(FarObjectEntry *entry) {
  if (!ranked_backup_candidate_selected(entry)) return;
  auto &registry = *ranked_backup_candidates;
  auto &shard = registry.shards[ranked_backup_candidate_shard(entry)];
  std::lock_guard<std::mutex> lock(shard.mutex);
  auto it = shard.indices.find(entry);
  if (it == shard.indices.end()) return;
  erase_ranked_backup_candidate_locked(registry, shard, it->second.index);
}

inline void ConcurrentArrayCache::move_ranked_backup_candidate(FarObjectEntry *from,
                                  FarObjectEntry *to) {
  if (!ranked_backup_policy_enabled() || from == nullptr || to == nullptr ||
      from == to ||
      (!from->has_remote_backup_reservation() &&
       !to->has_remote_backup_reservation()))
    return;
  // An unsampled source provides no record to transfer. The destination
  // may already be unpinned, so wait for its next reservation to register it.
  if (!ranked_backup_candidate_selected(from)) return;
  if (!ranked_backup_candidate_selected(to)) {
    unregister_ranked_backup_candidate(from);
    return;
  }
  auto &registry = *ranked_backup_candidates;
  const size_t from_index = ranked_backup_candidate_shard(from);
  const size_t to_index = ranked_backup_candidate_shard(to);
  auto &source = registry.shards[from_index];
  auto &destination = registry.shards[to_index];
  auto move_locked = [&](RankedBackupCandidateShard &src,
                         RankedBackupCandidateShard &dst) {
    auto it = src.indices.find(from);
    if (it == src.indices.end()) return;
    const auto record = it->second;
    if (dst.indices.find(to) != dst.indices.end()) {
      erase_ranked_backup_candidate_locked(registry, src, record.index);
      return;
    }
    if (&src == &dst) {
      src.entries[record.index] = to;
      src.indices.erase(it);
      src.indices[to] = RankedBackupCandidateRecord{
          record.index, record.profile_index, src.next_generation++};
      return;
    }

    const uint64_t generation = dst.next_generation++;
    dst.indices.emplace(to, RankedBackupCandidateRecord{
                                 dst.entries.size(), record.profile_index,
                                 generation});
    dst.entries.push_back(to);
    add_ranked_backup_profile_locked(registry, dst, record.profile_index);
    erase_ranked_backup_candidate_locked(registry, src, record.index);
  };
  if (&source == &destination) {
    std::lock_guard<std::mutex> lock(source.mutex);
    move_locked(source, destination);
    return;
  }
  auto &first = from_index < to_index ? source : destination;
  auto &second = from_index < to_index ? destination : source;
  std::lock(first.mutex, second.mutex);
  std::lock_guard<std::mutex> first_lock(first.mutex, std::adopt_lock);
  std::lock_guard<std::mutex> second_lock(second.mutex, std::adopt_lock);
  move_locked(source, destination);
}

inline bool ConcurrentArrayCache::has_candidate_from_other_profile(size_t profile_index) const {
  if (!ranked_backup_candidates) return false;
  const auto &registry = *ranked_backup_candidates;
  const uint64_t active_profiles =
      registry.active_profile_count.load(std::memory_order_relaxed);
  const bool same_profile_active =
      registry.active_profile_shards[profile_index].load(
          std::memory_order_relaxed) != 0;
  return active_profiles > (same_profile_active ? 1u : 0u);
}

inline void ConcurrentArrayCache::collect_ranked_backup_candidates(
    uint32_t incoming_score,
    std::vector<RankedBackupCandidateSnapshot> &candidates) {
  if (!ranked_backup_candidates) return;
  auto &registry = *ranked_backup_candidates;
  const size_t first =
      ranked_backup_scan_start_shard.fetch_add(1, std::memory_order_relaxed) %
      kRankedBackupCandidateShardCount;
  size_t scanned = 0;
  for (size_t offset = 0;
       offset < kRankedBackupCandidateShardCount &&
       scanned < kRankedBackupCandidatesPerScan;
       ++offset) {
    auto &shard = registry.shards[(first + offset) %
                                  kRankedBackupCandidateShardCount];
    std::lock_guard<std::mutex> lock(shard.mutex);
    size_t local_scans = 0;
    while (!shard.entries.empty() &&
           local_scans < kRankedBackupCandidatesPerShard &&
           scanned < kRankedBackupCandidatesPerScan) {
      if (shard.scan_cursor >= shard.entries.size()) shard.scan_cursor = 0;
      const size_t index = shard.scan_cursor;
      FarObjectEntry *entry = shard.entries[index];
      ++local_scans;
      ++scanned;
      if (entry->has_remote_backup_reservation()) {
        const auto record = shard.indices.find(entry);
        ASSERT(record != shard.indices.end());
        RankedBackupCandidateSnapshot snapshot{};
        if (snapshot_ranked_backup_candidate(*entry, record->second, snapshot) &&
            design1::should_reclaim_for_higher_benefit(snapshot.score_q16,
                                                       incoming_score)) {
          candidates.push_back(snapshot);
        }
        if (entry->has_remote_backup_reservation()) {
          shard.scan_cursor = (index + 1) % shard.entries.size();
          continue;
        }
      }
      erase_ranked_backup_candidate_locked(registry, shard, index);
    }
  }
  ranked_backup_scan_entries.fetch_add(scanned, std::memory_order_relaxed);
}

inline const ConcurrentArrayCache::BackupBehaviorGroupProfile &
ConcurrentArrayCache::ranked_backup_profile_for(
    const FarObjectEntry &entry, size_t size) const {
  const uint32_t owner_id = entry.logical_owner_id();
  if (owner_id != 0) {
    ASSERT(owner_id < logical_object_profiles.size());
    return logical_object_profiles[owner_id];
  }
  return backup_behavior_groups[backup_behavior_group_for_size(size)];
}

inline size_t ConcurrentArrayCache::ranked_backup_representative_payload_bytes(
    const FarObjectEntry &entry, size_t size) const {
  const uint32_t owner_id = entry.logical_owner_id();
  if (owner_id != 0) {
    const auto &profile = logical_object_profiles[owner_id];
    const uint64_t objects =
        profile.allocated_objects.load(std::memory_order_relaxed);
    const uint64_t bytes =
        profile.allocated_bytes.load(std::memory_order_relaxed);
    if (objects != 0 && bytes != 0)
      return static_cast<size_t>(std::max<uint64_t>(1, bytes / objects));
  }
  const size_t bin = backup_behavior_group_for_size(size);
  const size_t block_bytes = ::starfish::allocator::get_bin_size(bin);
  return block_bytes > sizeof(::starfish::allocator::BlockHead)
             ? block_bytes - sizeof(::starfish::allocator::BlockHead)
             : size;
}

inline design1::BackupBenefitScoreQ16
ConcurrentArrayCache::ranked_backup_benefit_score_q16(
    const FarObjectEntry &entry, size_t size) const {
  const auto &profile = ranked_backup_profile_for(entry, size);
  if (profile.published_samples.load(std::memory_order_acquire) == 0)
    return 0;
  const auto &config = ::starfish::get_config();
  const bool ec_write = config.is_ec_batch_mode() && !entry.is_recomputable();
  const uint64_t data_shards = ec_write ? kSmallObjectStripeDataShards : 1;
  const uint64_t total_shards = ec_write ? kSmallObjectStripeShardCount : 1;
  const uint64_t representative_bytes =
      ranked_backup_representative_payload_bytes(entry, size);
  const uint64_t write_bytes =
      (representative_bytes * total_shards + data_shards - 1) /
      data_shards;
  return design1::backup_benefit_score_q16(
      profile.published_clean_pct.load(std::memory_order_acquire),
      profile.published_refetch_pct.load(std::memory_order_acquire),
      representative_bytes, write_bytes, total_shards,
      kBackupWorkRequestDescriptorBytes);
}

inline bool ConcurrentArrayCache::try_claim_ranked_backup_scan() {
  const uint64_t now = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  uint64_t next =
      ranked_backup_next_scan_ns.load(std::memory_order_relaxed);
  while (now >= next) {
    if (ranked_backup_next_scan_ns.compare_exchange_weak(
            next, now + kRankedBackupReclaimIntervalNs,
            std::memory_order_relaxed, std::memory_order_relaxed))
      return true;
  }
  return false;
}

inline void ConcurrentArrayCache::publish_ranked_backup_candidate_state(
    FarObjectEntry &entry, EntryStateBits locked, EntryStateBits next) {
  next.invalid = 0;
  ASSERT(entry.cas_state_strong(locked, next));
}

// Returns the object with its entry move lock held, or null with no lock held.
inline far_obj_t ConcurrentArrayCache::lock_ranked_backup_candidate(
    FarObjectEntry &entry, EntryStateBits &locked) {
  if (!ranked_backup_policy_enabled() || entry.is_resident_local())
    return far_obj_t::null();
  auto current = entry.load_state(std::memory_order_acquire);
  if (current.invalid || current.dirty ||
      (current.state != LOCAL && current.state != MARKED) ||
      !entry.has_remote() || !entry.has_remote_backup_reservation())
    return far_obj_t::null();
  locked = current;
  locked.invalid = 1;
  if (!entry.cas_state_weak(current, locked)) return far_obj_t::null();

  if (entry.has_remote() && entry.has_remote_backup_reservation() &&
      !entry.is_resident_local()) {
    const auto *local = entry.local_addr();
    const auto *block = local
        ? static_cast<const ::starfish::allocator::BlockHead *>(local) - 1
        : nullptr;
    if (block && !::starfish::allocator::block_has_completion_owner(block)) {
      const auto object = block->obj_meta_data.load(std::memory_order_acquire);
      if (!object.is_null() && object.size != 0) return object;
    }
  }
  publish_ranked_backup_candidate_state(entry, locked, locked);
  return far_obj_t::null();
}

inline bool ConcurrentArrayCache::snapshot_ranked_backup_candidate(
    FarObjectEntry &entry, const RankedBackupCandidateRecord &record,
    RankedBackupCandidateSnapshot &snapshot) {
  EntryStateBits locked;
  const auto object = lock_ranked_backup_candidate(entry, locked);
  if (object.is_null()) return false;
  snapshot = {
      .entry = &entry,
      .shard_index = ranked_backup_candidate_shard(&entry),
      .profile_index = record.profile_index,
      .generation = record.generation,
      .score_q16 = ranked_backup_benefit_score_q16(entry, object.size),
  };
  publish_ranked_backup_candidate_state(entry, locked, locked);
  return true;
}

inline bool ConcurrentArrayCache::try_reclaim_ranked_backup(
    FarObjectEntry &entry, uint32_t incoming_score_q16,
    RetiredRankedBackup &retired) {
  EntryStateBits locked;
  const auto object = lock_ranked_backup_candidate(entry, locked);
  if (object.is_null()) return false;

  const uint32_t victim_score =
      ranked_backup_benefit_score_q16(entry, object.size);
  const uint64_t old_remote = entry.remote_addr();
  if (!design1::should_reclaim_for_higher_benefit(victim_score,
                                                 incoming_score_q16) ||
      old_remote == FarObjectEntry::RemoteAddrInvalid48) {
    publish_ranked_backup_candidate_state(entry, locked, locked);
    return false;
  }

  entry.set_remote_invalid();
  if (::starfish::behavior_group_runtime::enabled()) {
    protection_profiles_.note_invalidation(
        current_behavior_group(entry), reinterpret_cast<uintptr_t>(&entry),
        object.size, profile_region_for_entry(entry));
  }
  entry.set_remote_backup_reservation(false);
  auto next = locked;
  next.dirty = 1;
  if (next.state == MARKED) next.state = LOCAL;
  publish_ranked_backup_candidate_state(entry, locked, next);

  release_remote_backup_budget(object.size);
  profile::count_remote_backup_invalidated(object.size);
  ranked_backup_reclaim_count.fetch_add(1, std::memory_order_relaxed);
  ranked_backup_reclaim_bytes.fetch_add(object.size,
                                       std::memory_order_relaxed);
  ranked_backup_reclaim_score_sum_q16.fetch_add(victim_score,
                                               std::memory_order_relaxed);
  retired = {.remote_address = old_remote, .size = object.size};
  return true;
}

inline uint64_t ConcurrentArrayCache::reclaim_lower_benefit_backups(
    size_t needed_bytes, uint32_t incoming_score) {
  if (incoming_score == 0 || needed_bytes == 0) return 0;
  ranked_backup_scan_count.fetch_add(1, std::memory_order_relaxed);
  std::vector<RankedBackupCandidateSnapshot> candidates;
  candidates.reserve(kRankedBackupCandidatesPerScan);
  collect_ranked_backup_candidates(incoming_score, candidates);
  std::sort(candidates.begin(), candidates.end(),
            [](const auto &left, const auto &right) {
              if (left.score_q16 != right.score_q16)
                return left.score_q16 < right.score_q16;
              return reinterpret_cast<uintptr_t>(left.entry) <
                     reinterpret_cast<uintptr_t>(right.entry);
            });

  std::vector<uint64_t> remote_slots;
  remote_slots.reserve(candidates.size());
  uint64_t reclaimed = 0;
  for (const auto &candidate : candidates) {
    if (reclaimed >= needed_bytes) break;
    RetiredRankedBackup old_slot{};
    {
      auto &registry = *ranked_backup_candidates;
      auto &shard = registry.shards[candidate.shard_index];
      std::lock_guard<std::mutex> lock(shard.mutex);
      auto it = shard.indices.find(candidate.entry);
      if (it == shard.indices.end() ||
          it->second.profile_index != candidate.profile_index ||
          it->second.generation != candidate.generation)
        continue;
      if (!try_reclaim_ranked_backup(*candidate.entry, incoming_score, old_slot))
        continue;
      erase_ranked_backup_candidate_locked(registry, shard, it->second.index);
    }
    reclaimed += old_slot.size;
    remote_slots.push_back(old_slot.remote_address);
  }
  // Free remote slots after releasing the registry shard locks.
  for (const auto slot : remote_slots) remote_allocator.deallocate(slot);
  return reclaimed;
}

}  // namespace starfish::cache
