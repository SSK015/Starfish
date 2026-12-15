#pragma once

#include <cerrno>

namespace starfish::cache {
namespace design2::temporary_replica {

static_assert(kTotalCopies == ::starfish::ec_geometry::kParity + 1);

// Distinct from the normal READ/WRITE, RMW, rebuild and EC WR IDs.
inline constexpr uint64_t kIoTag = uint64_t{1} << 59;
inline constexpr uint64_t kIoPointerMask = (uint64_t{1} << 48) - 1;

struct IoCompletion {
  enum Status { Pending, Success, Failed };
  std::atomic<Status> status{Pending};
};

}  // namespace design2::temporary_replica

inline bool ConcurrentArrayCache::handle_temporary_replica_complete(
    const ibv_wc &wc) {
  using namespace design2::temporary_replica;
  if ((wc.wr_id & ~kIoPointerMask) != kIoTag) return false;
  const bool success = wc.status == IBV_WC_SUCCESS;
  if (!success) note_ec_recovery_error_wc(wc);
  auto *completion =
      reinterpret_cast<IoCompletion *>(wc.wr_id & kIoPointerMask);
  // Last access: the posting fibre may now return its stack and MR lease.
  completion->status.store(success ? IoCompletion::Success
                                   : IoCompletion::Failed,
                           std::memory_order_release);
  return true;
}

inline bool ConcurrentArrayCache::temporary_replica_io(
    bool write, uint64_t address, void *buffer, size_t bytes,
    size_t client_idx, uint32_t lkey) {
  using namespace design2::temporary_replica;
  const auto &config = ::starfish::get_config();
  if (!config.validate_mapping(address, bytes))
    ERROR("temporary replica I/O has an invalid remote extent");
  const auto [endpoint, offset] = config.map_remote_addr(address);
  auto *client = rdma::get_client(client_idx);
  const size_t qp_idx = client->get_qp_idx();
  auto *qp = client->get_endpoint_data_qp_local(endpoint, qp_idx);
  if (qp == nullptr || ec_recovery_endpoint_is_dead(endpoint)) return false;

  IoCompletion completion;
  const auto pointer = reinterpret_cast<uintptr_t>(&completion);
  ASSERT((pointer & ~kIoPointerMask) == 0);
  ibv_sge sge{};
  ibv_send_wr wr{}, *bad = nullptr;
  client->build_send_wr(
      wr, sge, offset, buffer, bytes, kIoTag | pointer, true,
      write ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ, endpoint);
  if (lkey != 0) sge.lkey = lkey;

  using Clock = std::chrono::steady_clock;
  const auto posting_deadline = Clock::now() + std::chrono::seconds(30);
  for (;;) {
    const int rc = ibv_post_send(qp->queue_pair, &wr, &bad);
    if (rc == 0) break;
    if (rc != ENOMEM || ec_recovery_endpoint_is_dead(endpoint) ||
        Clock::now() >= posting_deadline)
      return false;
    (void)poll_cq_idx_with_client_idx_endpoint_no_flush(qp_idx, client_idx, endpoint);
    uthread::yield();
  }

  if (write) {
    profile::count_rdma_write_post(bytes);
  } else {
    client->record_immediate_read_generated(bytes);
    profile::count_rdma_read_post(bytes);
  }
  const auto completion_deadline = Clock::now() + std::chrono::seconds(30);
  bool fenced = false;
  auto status = completion.status.load(std::memory_order_acquire);
  while (status == IoCompletion::Pending) {
    (void)poll_cq_idx_with_client_idx_endpoint_no_flush(qp_idx, client_idx, endpoint);
    status = completion.status.load(std::memory_order_acquire);
    if (status != IoCompletion::Pending) break;
    if (!fenced && Clock::now() >= completion_deadline) {
      // An accepted WR still owns its storage. Fence the endpoint, then
      // keep polling until the HCA discharges that ownership with a CQE.
      rdma::ClientControl::get_default()->fence_ec_update_endpoint(endpoint);
      fenced = true;
    }
    uthread::yield();
  }
  return status == IoCompletion::Success;
}

inline size_t ConcurrentArrayCache::fetch_poll_endpoint(uint64_t remote_addr) {
  const auto &config = ::starfish::get_config();
  if (remote_addr == FarObjectEntry::RemoteAddrInvalid48 ||
      (config.temporary_replication_enabled() &&
       design2::temporary_replica::Directory::is_alias_address(remote_addr))) {
    return 0;
  }
  return config.map_remote_addr(remote_addr).first;
}

inline bool ConcurrentArrayCache::wants_temporary_replica(
    uint32_t group, size_t size, uintptr_t region) {
  using namespace design2::behavior_group;
  const auto &config = ::starfish::get_config();
  if (!config.temporary_replication_enabled() || size == 0 ||
      size > ec_split::kMaxObjectBytes)
    return false;
  auto &directory = remote_allocator.temporary_replicas();
  const bool slack = directory.budget_slack(design2::temporary_replica::kTotalCopies);
  const bool fine_available = fine_ec_budget_.allows_fine();
  const auto predicates =
      protection_profiles_.predicates(group, size, region, slack,
                                      fine_available);
  return choose_protection(predicates).method == ProtectionMethod::Replication;
}

inline bool ConcurrentArrayCache::stage_temporary_replica(
    void *local_addr, size_t size, FarObjectEntry *entry, uint32_t group) {
  using namespace design2::temporary_replica;
  const auto &config = ::starfish::get_config();
  auto &directory = remote_allocator.temporary_replicas();
  auto &slots = remote_allocator.replica_slots();
  auto *block = static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;
  const auto *region = ::starfish::allocator::block_to_region(block);
  const RegionKey region_key = reinterpret_cast<RegionKey>(region);
  if (!wants_temporary_replica(group, size, region_key)) {
    directory.note_write_fallback();
    return false;
  }

  const size_t charge = SlotPool::slot_size(size);
  if (charge == 0 ||
      charge > std::numeric_limits<std::uint64_t>::max() /
                   kTotalCopies ||
      size > std::numeric_limits<std::uint64_t>::max() /
                 kTotalCopies) {
    directory.note_write_fallback();
    return false;
  }
  auto credit = directory.reserve(
      kTotalCopies * charge, kTotalCopies * size,
      kTotalCopies);
  if (!credit) {
    directory.note_write_fallback();
    return false;
  }

  CopyList copies{};
  size_t count = 0;
  const size_t endpoints = static_cast<size_t>(config.server_count);
  const size_t client_idx = rdma::thread_info.thread_id;
  auto &heap = ::starfish::allocator::remote::remote_global_heap;
  for (size_t i = 0; i < endpoints && count < copies.size(); ++i) {
    const size_t endpoint = (client_idx + group + i) % endpoints;
    if (!heap.endpoint_is_eligible_for_allocation(endpoint) ||
        ec_recovery_endpoint_is_dead(endpoint))
      continue;
    const uint64_t address = slots.allocate(endpoint, size);
    if (address != ::starfish::allocator::remote::InvalidRemoteAddr) {
      // Configuration validates a one-to-one endpoint/domain mapping.
      copies[count++] = {static_cast<DomainId>(endpoint), address};
    }
  }
  bool durable = count == copies.size() && credit.mark_transfer_started();
  if (durable) {
    for (const auto &copy : copies) {
      if (!temporary_replica_io(true, copy.address, local_addr, size, client_idx)) {
        durable = false;
        break;
      }
    }
  }
  if (durable) {
    const auto alias = directory.insert(
        group, static_cast<uint32_t>(size), copies,
        [pool = &slots](GroupId, const CopyList &retired) {
          for (const auto &copy : retired)
            if (copy.address != kInvalidAddress) pool->release(copy.address);
        },
        std::move(credit), region_key);
    if (alias != 0) {
      entry->set_remote_addr(alias);
      return true;
    }
  }
  for (size_t i = 0; i < count; ++i) slots.release(copies[i].address);
  directory.note_write_fallback();
  return false;
}

inline void ConcurrentArrayCache::read_temporary_replica(
    far_obj_t obj, size_t client_idx, void *local_addr, uint64_t alias) {
  using namespace design2::temporary_replica;
  auto *block = static_cast<::starfish::allocator::BlockHead *>(local_addr) - 1;
  const auto generation = ::starfish::allocator::acquire_normal_read_pin(block);
  if (generation == 0)
    ERROR("temporary replica fetch started without a local block pin");
  auto lease = remote_allocator.temporary_replicas().find(alias);
  bool read = false;
  if (lease && lease.kind() == Kind::Replicated) {
    const auto &copies = lease.copies();
    for (size_t i = 0; i < copies.size(); ++i) {
      if (temporary_replica_io(false, copies[i].address, local_addr, obj.size,
                               client_idx)) {
        read = true;
        if (i != 0)
          remote_allocator.temporary_replicas().note_surviving_read();
        break;
      }
    }
  } else if (lease && lease.kind() == Kind::ErasureCoded) {
    read = read_converted_replica(lease.ec_address(), local_addr, obj.size,
                                  client_idx);
  }
  if (!read) ERROR("temporary replica fetch has no readable protected backing");

  ibv_wc wc{};
  wc.status = IBV_WC_SUCCESS;
  wc.opcode = IBV_WC_RDMA_READ;
  wc.wr_id = ::starfish::allocator::encode_normal_read_wr_id(local_addr,
                                                           generation);
  wc.byte_len = obj.size;
  handle_rdma_read_complete(wc, true);
}

inline bool ConcurrentArrayCache::temporary_replica_has_failed_backing(
    uint64_t alias) {
  using namespace design2::temporary_replica;
  const auto lease = remote_allocator.temporary_replicas().find(alias);
  if (!lease) return true;
  if (lease.kind() == Kind::Replicated) {
    for (const auto &copy : lease.copies()) {
      if (ec_recovery_endpoint_is_dead(copy.domain)) return true;
    }
    return false;
  }

  auto &manager = remote_allocator.small_object_stripe_manager();
  SmallObjectStripeManager::SlotLayout layout;
  SmallObjectStripeManager::SlotGroupHandle group;
  if (!manager.get_slot_layout(lease.ec_address(), &layout) ||
      !manager.get_slot_group_layout({layout.stripe_id, layout.slot_id}, &group))
    return true;
  const auto &config = ::starfish::get_config();
  for (const auto &segment : group.segments) {
    const auto physical = manager.resolve_rebuilt_addr(
        group.id.stripe_id, segment.shard_idx, segment.addr);
    if (ec_recovery_endpoint_is_dead(config.map_remote_addr(physical).first))
      return true;
  }
  return false;
}

namespace design2::temporary_replica {

struct ScratchLease {
  ec_split::BufferPools &pool;
  ec_batch::EcStagingGroupSlot slot;
  ~ScratchLease() {
    if (slot.valid()) (void)pool.release(slot);
  }

  void *segment(size_t index) const {
    if (index < ec_batch::kEcBatchDataSlots) return slot.data[index];
    return slot.parity[index - ec_batch::kEcBatchDataSlots];
  }
};

}  // namespace design2::temporary_replica

inline bool ConcurrentArrayCache::read_converted_replica(
    uint64_t address, void *buffer, size_t bytes, size_t client_idx) {
  using design2::temporary_replica::ScratchLease;
  if (bytes == 0 || bytes > std::numeric_limits<uint32_t>::max()) return false;
  auto &manager = remote_allocator.small_object_stripe_manager();
  SmallObjectStripeManager::SlotLayout layout;
  SmallObjectStripeManager::SlotGroupHandle group;
  if (!manager.get_slot_layout(address, &layout) ||
      !manager.get_slot_group_layout({layout.stripe_id, layout.slot_id}, &group) ||
      manager.slot_group_addr_is_settled(address))
    return false;

  const auto &config = ::starfish::get_config();
  if (manager.slot_group_is_split(address)) {
    if (layout.data_shard_idx != 0) return false;
    const size_t length = ec_split::fragment_size(bytes);
    if (length == 0 || length > group.slot_size) return false;

    const auto scratch_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    ScratchLease scratch{ec_split_buffers_, {}};
    while (!scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot)) {
      if (std::chrono::steady_clock::now() >= scratch_deadline) return false;
      uthread::yield();
    }

    uint8_t fetched = 0;
    size_t count = 0;
    for (uint8_t shard = 0; shard < ::starfish::ec_geometry::kTotal; ++shard) {
      const uint64_t source = manager.resolve_rebuilt_addr(
          group.id.stripe_id, shard, group.segments[shard].addr);
      if (ec_recovery_endpoint_is_dead(config.map_remote_addr(source).first))
        continue;
      if (!temporary_replica_io(false, source, scratch.segment(shard), length,
                                client_idx, scratch.slot.lkey))
        continue;
      fetched |= static_cast<uint8_t>(1u << shard);
      if (++count == ::starfish::ec_geometry::kData)
        return ec_split::reconstruct(fetched, scratch.slot, buffer, bytes);
    }
    return false;
  }

  const uint8_t own_shard = layout.data_shard_idx;
  if (own_shard >= ::starfish::ec_geometry::kData ||
      (layout.packed_object_size != 0 && layout.packed_object_size != bytes))
    return false;
  const auto &own_segment = group.segments[own_shard];
  if (address < own_segment.addr) return false;
  const uint64_t object_offset = address - own_segment.addr;
  if (object_offset > own_segment.slot_size ||
      bytes > own_segment.slot_size - object_offset)
    return false;

  const uint64_t own_physical = manager.resolve_rebuilt_addr(
      group.id.stripe_id, own_shard, own_segment.addr);
  const uint64_t own_address = own_physical + object_offset;
  const size_t own_endpoint = config.map_remote_addr(own_address).first;
  if (!ec_recovery_endpoint_is_dead(own_endpoint) &&
      temporary_replica_io(false, own_address, buffer, bytes, client_idx))
    return true;

  const auto scratch_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  ScratchLease scratch{ec_split_buffers_, {}};
  while (!scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot)) {
    if (std::chrono::steady_clock::now() >= scratch_deadline) return false;
    uthread::yield();
  }

  // A stable generation is a short read lease: updates advance the
  // generation when they reserve their slot and keep the pending bit set
  // through COMMIT/ABORT. Check it on both sides of the survivor round so
  // reads spanning a complete 2PC transaction are discarded too.
  auto *client = rdma::get_client(client_idx);
  if (client == nullptr) return false;
  const size_t qp_idx = client->get_qp_idx();
  auto generation = manager.stable_slot_group_generation(group.id);
  while (!generation &&
         std::chrono::steady_clock::now() < scratch_deadline) {
    (void)check_cq_idx_with_client_idx(qp_idx, client_idx);
    uthread::yield();
    generation = manager.stable_slot_group_generation(group.id);
  }

  while (generation &&
         std::chrono::steady_clock::now() < scratch_deadline) {
    std::array<uint8_t, ::starfish::ec_geometry::kData> survivor_idx{};
    std::array<const void *, ::starfish::ec_geometry::kData> survivors{};
    size_t survivor_count = 0;
    for (uint8_t shard = 0;
         shard < ::starfish::ec_geometry::kTotal &&
         survivor_count < ::starfish::ec_geometry::kData;
         ++shard) {
      const uint64_t physical = manager.resolve_rebuilt_addr(
          group.id.stripe_id, shard, group.segments[shard].addr);
      const uint64_t source = physical + object_offset;
      if (ec_recovery_endpoint_is_dead(config.map_remote_addr(source).first))
        continue;
      if (!temporary_replica_io(false, source, scratch.segment(shard), bytes,
                                client_idx, scratch.slot.lkey))
        continue;
      survivor_idx[survivor_count] = shard;
      survivors[survivor_count] = scratch.segment(shard);
      ++survivor_count;
    }

    const auto after = manager.stable_slot_group_generation(group.id);
    if (after && *after == *generation &&
        survivor_count == ::starfish::ec_geometry::kData) {
      return ec_read_recovery::restore_object_slice(
          own_shard, survivor_idx.data(), survivors.data(), buffer, bytes);
    }

    // A changed generation or pending bit invalidates every segment already
    // read. Start a fresh round after the group returns to a stable state.
    generation = after;
    if (!generation) {
      while (!generation &&
             std::chrono::steady_clock::now() < scratch_deadline) {
        (void)check_cq_idx_with_client_idx(qp_idx, client_idx);
        uthread::yield();
        generation = manager.stable_slot_group_generation(group.id);
      }
    } else if (survivor_count < ::starfish::ec_geometry::kData) {
      size_t live_segments = 0;
      for (uint8_t shard = 0; shard < ::starfish::ec_geometry::kTotal; ++shard) {
        const uint64_t physical = manager.resolve_rebuilt_addr(
            group.id.stripe_id, shard, group.segments[shard].addr);
        if (!ec_recovery_endpoint_is_dead(
                config.map_remote_addr(physical).first))
          ++live_segments;
      }
      if (live_segments < ::starfish::ec_geometry::kData) return false;
      (void)check_cq_idx_with_client_idx(qp_idx, client_idx);
      uthread::yield();
    }
  }
  return false;
}

inline void ConcurrentArrayCache::start_temporary_replica_conversion() {
  if (!::starfish::get_config().temporary_replication_enabled()) return;
  auto run = +[](ConcurrentArrayCache *cache) {
    cache->convert_temporary_replicas();
  };
  if (background_cluster_ != nullptr) {
    temporary_replica_converter_ =
        uthread::create_on<true>(*background_cluster_, run, this,
                                 "temporary replica conversion");
  } else {
    temporary_replica_converter_ =
        uthread::create<true>(run, this, "temporary replica conversion");
  }
}

inline void ConcurrentArrayCache::stop_temporary_replica_conversion() {
  if (!temporary_replica_converter_) return;
  stop_temporary_replica_converter_.store(true, std::memory_order_release);
  uthread::join(std::move(temporary_replica_converter_));
}

inline void ConcurrentArrayCache::convert_temporary_replicas() {
  using namespace design2::temporary_replica;
  using Lease = Directory::Lease;
  using TrafficCredit = Directory::TrafficCredit;
  using design2::behavior_group::EcGranularity;
  using design2::behavior_group::ObjectLayout;
  using design2::behavior_group::ProtectionDecision;
  auto &directory = remote_allocator.temporary_replicas();
  auto &manager = remote_allocator.small_object_stripe_manager();
  auto &slots = remote_allocator.replica_slots();
  const auto &config = ::starfish::get_config();
  const auto stopping = [&] {
    return stop_temporary_replica_converter_.load(std::memory_order_acquire);
  };

  using Failure = Directory::ConversionFailure;
  const auto conversion_failed = [&](Failure reason) {
    directory.note_conversion_failure(stopping() ? Failure::Shutdown : reason);
  };

  // Conversion and repair use the shared message/byte rate budget in bounded
  // chunks. The maintenance guard gives this work progress when new Rep
  // admissions are blocked by a tight budget.
  const auto budgeted_io = [&](bool write, uint64_t address, void *buffer,
                               size_t bytes, size_t client_idx,
                               uint32_t lkey) {
    if (bytes == 0) return true;
    const auto snapshot = directory.budget_snapshot();
    if (snapshot.bandwidth_limit_bytes == 0 || snapshot.message_limit == 0)
      return false;
    const size_t chunk_cap =
        snapshot.bandwidth_limit_bytes >
                std::numeric_limits<size_t>::max()
            ? std::numeric_limits<size_t>::max()
            : static_cast<size_t>(snapshot.bandwidth_limit_bytes);
    if (chunk_cap == 0) return false;

    auto *local = static_cast<uint8_t *>(buffer);
    size_t offset = 0;
    while (offset < bytes) {
      if (stopping()) return false;
      const size_t chunk = std::min(bytes - offset, chunk_cap);
      TrafficCredit credit;
      while (!stopping() && !credit) {
        credit = directory.reserve_traffic(chunk, 1);
        if (!credit) uthread::yield();
      }
      if (stopping()) return false;
      // Reserve the whole bounded RDMA message conservatively before posting;
      // a failed completion may still have transferred a prefix remotely.
      if (!credit.note_transfer_posted(chunk, 1)) {
        (void)credit.finish_transfer();
        return false;
      }
      const bool ok = temporary_replica_io(
          write, address + offset, local + offset, chunk, client_idx, lkey);
      (void)credit.finish_transfer();
      if (!ok) return false;
      offset += chunk;
    }
    return true;
  };

  const auto read_replica = [&](const Lease &lease, void *buffer,
                                size_t client_idx, uint32_t lkey) {
    const auto &copies = lease.copies();
    for (size_t i = 0; i < copies.size(); ++i) {
      if (ec_recovery_endpoint_is_dead(copies[i].domain)) continue;
      if (budgeted_io(false, copies[i].address, buffer, lease.object_bytes(),
                      client_idx, lkey)) {
        if (i != 0) directory.note_surviving_read();
        return true;
      }
    }
    return false;
  };

  const auto has_failed_replica = [&](const Lease &lease) {
    if (!lease || lease.kind() != Kind::Replicated) return true;
    for (const auto &copy : lease.copies())
      if (ec_recovery_endpoint_is_dead(copy.domain)) return true;
    return false;
  };
  const auto has_live_replica = [&](const Lease &lease) {
    if (!lease || lease.kind() != Kind::Replicated) return false;
    for (const auto &copy : lease.copies())
      if (!ec_recovery_endpoint_is_dead(copy.domain)) return true;
    return false;
  };

  const auto repair_replicas = [&](const Lease &lease,
                                   size_t client_idx) -> bool {
    auto maintenance = directory.enter_maintenance();
    if (!maintenance) return false;
    const size_t endpoints = static_cast<size_t>(config.server_count);
    if (endpoints == 0 || lease.object_bytes() == 0) {
      directory.note_repair_failure();
      directory.defer_candidate(lease, std::chrono::milliseconds(100));
      return false;
    }

    CopyList replacement = lease.copies();
    if (!has_live_replica(lease)) {
      directory.note_repair_failure();
      directory.defer_candidate(lease, std::chrono::milliseconds(500));
      return false;
    }
    ScratchLease scratch{ec_split_buffers_, {}};
    const size_t scratch_bytes =
        std::max<size_t>(64, std::min<size_t>(lease.object_bytes(), 64 * 1024));
    const auto scratch_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!scratch.pool.acquire(scratch_bytes, client_idx, &scratch.slot)) {
      if (stopping() ||
          std::chrono::steady_clock::now() >= scratch_deadline) {
        directory.note_repair_failure();
        directory.defer_candidate(lease, std::chrono::milliseconds(100));
        return false;
      }
      uthread::yield();
    }
    if (!scratch.slot.valid() || scratch.slot.slot_size == 0) {
      directory.note_repair_failure();
      directory.defer_candidate(lease, std::chrono::milliseconds(100));
      return false;
    }

    auto release_new_copies = [&] {
      for (const auto &copy : replacement) {
        bool was_old = false;
        for (const auto &old_copy : lease.copies())
          if (copy.address == old_copy.address) was_old = true;
        if (!was_old && copy.address != kInvalidAddress)
          slots.release(copy.address);
      }
    };

    size_t repair_attempts = 0;
    while (repair_attempts < endpoints * kTotalCopies) {
      size_t missing = replacement.size();
      for (size_t i = 0; i < replacement.size(); ++i) {
        if (ec_recovery_endpoint_is_dead(replacement[i].domain)) {
          missing = i;
          break;
        }
      }
      if (missing == replacement.size()) break;
      ++repair_attempts;

      bool repaired = false;
      std::vector<bool> attempted(endpoints, false);
      for (size_t target_step = 0; target_step < endpoints && !repaired;
           ++target_step) {
        const size_t endpoint =
            (client_idx + static_cast<size_t>(lease.group_id()) +
             repair_attempts + target_step) % endpoints;
        if (attempted[endpoint]) continue;
        attempted[endpoint] = true;
        auto &heap = ::starfish::allocator::remote::remote_global_heap;
        if (!heap.endpoint_is_eligible_for_allocation(endpoint) ||
            ec_recovery_endpoint_is_dead(endpoint))
          continue;
        const DomainId domain = static_cast<DomainId>(endpoint);
        bool domain_used = false;
        for (size_t i = 0; i < replacement.size(); ++i) {
          if (i != missing && replacement[i].domain == domain) {
            domain_used = true;
            break;
          }
        }
        if (domain_used) continue;

        const uint64_t address = slots.allocate(endpoint, lease.object_bytes());
        if (address == ::starfish::allocator::remote::InvalidRemoteAddr)
          continue;

        bool copied = false;
        for (size_t source_idx = 0; source_idx < replacement.size();
             ++source_idx) {
          const auto source = replacement[source_idx];
          if (source_idx == missing ||
              ec_recovery_endpoint_is_dead(source.domain))
            continue;
          bool source_ok = true;
          size_t offset = 0;
          while (offset < lease.object_bytes()) {
            const size_t length = std::min<size_t>(
                static_cast<size_t>(lease.object_bytes()) - offset,
                scratch.slot.slot_size);
            if (!budgeted_io(false, source.address + offset,
                             scratch.slot.data[0], length, client_idx,
                             scratch.slot.lkey) ||
                !budgeted_io(true, address + offset, scratch.slot.data[0],
                             length, client_idx, scratch.slot.lkey)) {
              source_ok = false;
              break;
            }
            offset += length;
          }
          if (source_ok) {
            copied = true;
            if (source_idx != 0) directory.note_surviving_read();
            break;
          }
        }

        if (copied) {
          replacement[missing] = {domain, address};
          repaired = true;
        } else {
          slots.release(address);
        }
      }

      if (!repaired) {
        release_new_copies();
        directory.note_repair_failure();
        directory.defer_candidate(lease, std::chrono::milliseconds(100));
        return false;
      }
    }

    bool all_live = true;
    for (const auto &copy : replacement)
      if (ec_recovery_endpoint_is_dead(copy.domain)) all_live = false;
    if (!all_live ||
        !directory.publish_repaired_replicas(lease.alias(), lease,
                                             replacement)) {
      release_new_copies();
      directory.note_repair_failure();
      directory.defer_candidate(lease, std::chrono::milliseconds(100));
      return false;
    }
    return true;
  };

  const auto convert_split = [&](const Lease &lease, size_t client_idx,
                                 bool fine_encoding) {
    auto maintenance = directory.enter_maintenance();
    if (!maintenance) return false;
    const size_t bytes = lease.object_bytes();
    const size_t fragment_bytes = ec_split::fragment_size(bytes);
    SmallObjectStripeManager::SlotGroupHandle group;
    if (fragment_bytes == 0 ||
        !manager.allocate_slot_group(fragment_bytes, &group)) {
      conversion_failed(Failure::Capacity);
      return false;
    }

    ScratchLease scratch{ec_split_buffers_, {}};
    if (!scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot) ||
        !scratch.slot.valid() || scratch.slot.slot_size < group.slot_size) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Scratch);
      return false;
    }
    for (size_t shard = 0; shard < ::starfish::ec_geometry::kData; ++shard)
      std::memset(scratch.slot.data[shard], 0, scratch.slot.slot_size);

    bool readable = false;
    const auto &copies = lease.copies();
    for (size_t copy_idx = 0; copy_idx < copies.size() && !readable;
         ++copy_idx) {
      if (ec_recovery_endpoint_is_dead(copies[copy_idx].domain)) continue;
      bool copy_ok = true;
      for (size_t shard = 0; shard < ::starfish::ec_geometry::kData; ++shard) {
        const size_t offset = shard * fragment_bytes;
        if (offset >= bytes) break;
        const size_t length = std::min(fragment_bytes, bytes - offset);
        if (!budgeted_io(false, copies[copy_idx].address + offset,
                         scratch.slot.data[shard], length, client_idx,
                         scratch.slot.lkey)) {
          copy_ok = false;
          break;
        }
      }
      if (copy_ok) {
        readable = true;
        if (copy_idx != 0) directory.note_surviving_read();
      }
    }
    if (!readable) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Read);
      return false;
    }

    std::array<const void *, ::starfish::ec_geometry::kData> data{};
    for (size_t shard = 0; shard < ::starfish::ec_geometry::kData; ++shard)
      data[shard] = scratch.slot.data[shard];
    bool encoded = false;
    // Admission already chose the layout. EncodeCharge waits for credit
    // if another worker spent the allowance during the source reads.
    {
      design2::FineEcBudget::EncodeCharge charge(
          fine_encoding ? &fine_ec_budget_ : nullptr);
      encoded = small_object_stripe_encode_shards(
          data.data(), scratch.slot.parity, scratch.slot.slot_size);
    }
    if (!encoded || !manager.seal_split_slot_group(
                        group.id, static_cast<uint32_t>(bytes))) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Encode);
      return false;
    }

    for (size_t shard = 0; shard < group.segments.size(); ++shard) {
      if (!budgeted_io(true, group.segments[shard].addr,
                       scratch.segment(shard), group.slot_size, client_idx,
                       scratch.slot.lkey)) {
        (void)manager.mark_dead_group(group.id);
        conversion_failed(Failure::Write);
        return false;
      }
    }
    manager.mark_slot_group_durable(group.id);
    if (!directory.publish_ec(
            lease.alias(), lease, group.segments[0].addr,
            [allocator = &remote_allocator](uint64_t address) {
              allocator->deallocate(address);
            })) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Publication);
      return false;
    }
    directory.note_conversion_split_objects(1);
    return true;
  };

  struct ConvertedMember {
    size_t candidate_index = 0;
    uint64_t address = kInvalidAddress;
    uint8_t shard = 0;
  };

  const auto convert_whole_batch = [&](const std::array<Lease, 32> &candidates,
                                       const std::vector<size_t> &indices,
                                       bool packed, size_t member_stride,
                                       size_t fragment_stride, bool fine,
                                       size_t client_idx) -> size_t {
    auto maintenance = directory.enter_maintenance();
    if (!maintenance || indices.empty()) return 0;
    const uint32_t behavior_group =
        candidates[indices.front()].group_id() <=
                std::numeric_limits<uint32_t>::max()
            ? static_cast<uint32_t>(candidates[indices.front()].group_id())
            : std::numeric_limits<uint32_t>::max();
    if (behavior_group >= ec_batch::kEcBatchBehaviorGroupCount) {
      conversion_failed(Failure::Layout);
      return 0;
    }

    SmallObjectStripeManager::SlotGroupHandle group;
    const bool allocated =
        packed ? manager.allocate_packed_group(
                     static_cast<uint32_t>(fragment_stride),
                     static_cast<uint32_t>(member_stride), behavior_group,
                     &group)
               : manager.allocate_slot_group(member_stride, &group);
    if (!allocated) {
      conversion_failed(Failure::Capacity);
      return 0;
    }
    const size_t expected_stride = packed ? fragment_stride : member_stride;
    if (group.slot_size != expected_stride ||
        group.slot_size > ec_batch::kEcSizeClassMaxSlotSize) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Layout);
      return 0;
    }

    ScratchLease scratch{ec_split_buffers_, {}};
    if (!scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot) ||
        !scratch.slot.valid() || scratch.slot.slot_size < group.slot_size) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Scratch);
      return 0;
    }
    for (size_t shard = 0; shard < ::starfish::ec_geometry::kData; ++shard)
      std::memset(scratch.slot.data[shard], 0, scratch.slot.slot_size);

    const size_t packed_per_shard =
        packed ? group.slot_size / member_stride : 1;
    const size_t packed_capacity =
        packed ? ::starfish::ec_geometry::kData * packed_per_shard
               : ::starfish::ec_geometry::kData;
    const size_t take = std::min(indices.size(), packed_capacity);
    std::array<uint32_t, ::starfish::ec_geometry::kData> object_sizes{};
    uint8_t live_mask = 0;
    std::array<ConvertedMember, 32> members{};
    size_t staged = 0;
    for (size_t item = 0; item < take; ++item) {
      const size_t candidate_index = indices[item];
      const auto &lease = candidates[candidate_index];
      const size_t bytes = lease.object_bytes();
      if (bytes == 0 || bytes > member_stride) {
        conversion_failed(Failure::Layout);
        continue;
      }

      uint64_t address = kInvalidAddress;
      uint8_t shard = 0;
      if (packed) {
        // Use parity[0] as a temporary registered source buffer. It is
        // overwritten by the encoder after every readable member is copied.
        if (!read_replica(lease, scratch.slot.parity[0], client_idx,
                          scratch.slot.lkey)) {
          conversion_failed(Failure::Read);
          continue;
        }
        if (!manager.reserve_packed_slot(
                group.id, static_cast<uint32_t>(staged),
                static_cast<uint32_t>(bytes), &address)) {
          conversion_failed(Failure::Layout);
          continue;
        }
        shard = static_cast<uint8_t>(staged / packed_per_shard);
        const size_t offset =
            (staged % packed_per_shard) * member_stride;
        std::memcpy(static_cast<uint8_t *>(scratch.slot.data[shard]) + offset,
                    scratch.slot.parity[0], bytes);
      } else {
        shard = static_cast<uint8_t>(staged);
        if (!read_replica(lease, scratch.slot.data[shard], client_idx,
                          scratch.slot.lkey)) {
          conversion_failed(Failure::Read);
          continue;
        }
        address = group.segments[shard].addr;
        object_sizes[shard] = static_cast<uint32_t>(bytes);
        live_mask |= static_cast<uint8_t>(1u << shard);
      }
      members[staged++] = {candidate_index, address, shard};
    }

    if (staged == 0) {
      (void)manager.mark_dead_group(group.id);
      return 0;
    }


    std::array<const void *, ::starfish::ec_geometry::kData> data{};
    for (size_t shard = 0; shard < ::starfish::ec_geometry::kData; ++shard)
      data[shard] = scratch.slot.data[shard];
    bool encoded = false;
    {
      design2::FineEcBudget::EncodeCharge charge(
          fine ? &fine_ec_budget_ : nullptr);
      encoded = small_object_stripe_encode_shards(
          data.data(), scratch.slot.parity, scratch.slot.slot_size);
    }
    const bool sealed =
        encoded && (packed ? manager.seal_packed_group(group.id)
                           : manager.seal_slot_group(
                                 group.id, live_mask, object_sizes.data(),
                                 behavior_group));
    if (!sealed) {
      (void)manager.mark_dead_group(group.id);
      conversion_failed(Failure::Encode);
      return 0;
    }

    for (size_t shard = 0; shard < group.segments.size(); ++shard) {
      if (!budgeted_io(true, group.segments[shard].addr,
                       scratch.segment(shard), group.slot_size, client_idx,
                       scratch.slot.lkey)) {
        (void)manager.mark_dead_group(group.id);
        conversion_failed(Failure::Write);
        return 0;
      }
    }
    manager.mark_slot_group_durable(group.id);

    size_t published_count = 0;
    for (size_t item = 0; item < staged; ++item) {
      const auto &member = members[item];
      if (directory.publish_durable_member(
              candidates[member.candidate_index], member.address,
              [allocator = &remote_allocator](uint64_t address) {
                allocator->deallocate(address);
              }))
        ++published_count;
    }
    if (published_count == 0) return 0;
    if (packed)
      directory.note_conversion_packed(published_count, 1);
    else
      directory.note_conversion_whole_objects(published_count);
    return published_count;
  };

  while (!stopping()) {
    std::array<Lease, 32> candidates{};
    const size_t count = directory.candidates(candidates.data(), candidates.size());
    if (count == 0) {
      Fibre::usleep(50'000);
      continue;
    }

    std::array<ProtectionDecision, 32> decisions{};
    std::array<bool, 32> eligible{};
    std::array<bool, 32> failed_backing{};
    std::array<bool, 32> live_backing{};
    std::array<bool, 32> processed{};
    const bool replication_slack =
        directory.budget_slack(kTotalCopies);
    const bool fine_available = fine_ec_budget_.allows_fine();
    for (size_t i = 0; i < count; ++i) {
      const auto &lease = candidates[i];
      if (!lease || lease.kind() != Kind::Replicated) continue;
      failed_backing[i] = has_failed_replica(lease);
      live_backing[i] = has_live_replica(lease);
      const auto predicates = protection_profiles_.predicates(
          static_cast<uint32_t>(lease.group_id()), lease.object_bytes(),
          lease.region_key(), replication_slack, fine_available);
      if (!failed_backing[i] && predicates.transient &&
          !predicates.stable_cold && replication_slack)
        continue;
      eligible[i] = true;
      decisions[i] = design2::behavior_group::choose_ec_protection(
          predicates, fine_available,
          lease.object_bytes() <= ec_batch::kEcSizeClassMaxSlotSize);
    }

    for (size_t i = 0; i < count && !stopping(); ++i) {
      if (!eligible[i] || !failed_backing[i]) continue;
      if (!live_backing[i]) {
        directory.note_repair_failure();
        directory.defer_candidate(candidates[i],
                                  std::chrono::milliseconds(500));
        processed[i] = true;
        continue;
      }
      if (repair_replicas(candidates[i], rdma::thread_info.thread_id) ||
          !has_live_replica(candidates[i]))
        processed[i] = true;
    }

    for (size_t i = 0; i < count && !stopping(); ++i) {
      if (!eligible[i] || processed[i]) continue;
      const auto &lease = candidates[i];
      if (decisions[i].object_layout == ObjectLayout::Split) {
        if (!convert_split(lease, rdma::thread_info.thread_id,
                           decisions[i].ec_granularity == EcGranularity::Fine))
          directory.defer_candidate(lease, std::chrono::milliseconds(100));
        processed[i] = true;
        continue;
      }

      const size_t bin = ::starfish::allocator::bin_from_wsize(
          ::starfish::allocator::wsize_from_size(lease.object_bytes()));
      std::vector<size_t> all_matches;
      std::vector<size_t> region_matches;
      for (size_t j = i; j < count; ++j) {
        if (!eligible[j] || processed[j] ||
            decisions[j] != decisions[i] ||
            candidates[j].group_id() != lease.group_id() ||
            ::starfish::allocator::bin_from_wsize(
                ::starfish::allocator::wsize_from_size(
                    candidates[j].object_bytes())) != bin)
          continue;
        all_matches.push_back(j);
        if (lease.region_key() != 0 &&
            candidates[j].region_key() == lease.region_key())
          region_matches.push_back(j);
      }
      const auto &matches =
          region_matches.size() >= 2 ? region_matches : all_matches;
      const size_t member_stride =
          ::starfish::allocator::get_bin_size(bin);
      if (member_stride == 0 ||
          member_stride > ec_batch::kEcSizeClassMaxSlotSize) {
        conversion_failed(Failure::Layout);
        directory.defer_candidate(lease, std::chrono::milliseconds(100));
        processed[i] = true;
        continue;
      }

      const bool coarse =
          decisions[i].ec_granularity == EcGranularity::CoarsePacked;
      bool packed =
          decisions[i].ec_granularity != EcGranularity::Fine &&
          member_stride <= ec_batch::kEcSizeClassMaxSlotSize / 2;
      size_t fragment_stride = member_stride;
      size_t take = std::min(matches.size(), ::starfish::ec_geometry::kData);
      if (packed) {
        const size_t minimum_members_per_shard =
            coarse && member_stride <=
                          ec_batch::kEcSizeClassMaxSlotSize / 4
                ? 4
                : 2;
        const size_t per_shard_needed = std::max(
            minimum_members_per_shard,
            (matches.size() + ::starfish::ec_geometry::kData - 1) /
                ::starfish::ec_geometry::kData);
        const size_t requested = per_shard_needed * member_stride;
        fragment_stride = 64;
        while (fragment_stride < requested &&
               fragment_stride < ec_batch::kEcSizeClassMaxSlotSize)
          fragment_stride <<= 1;
        fragment_stride =
            std::min(fragment_stride, ec_batch::kEcSizeClassMaxSlotSize);
        const size_t capacity =
            ::starfish::ec_geometry::kData * (fragment_stride / member_stride);
        take = std::min(matches.size(), capacity);
      }

      std::vector<size_t> batch(matches.begin(), matches.begin() + take);
      const size_t converted = convert_whole_batch(
          candidates, batch, packed, member_stride, fragment_stride,
          decisions[i].ec_granularity == EcGranularity::Fine,
          rdma::thread_info.thread_id);
      for (const size_t index : batch) {
        processed[index] = true;
        if (!directory.find(candidates[index].alias()))
          continue;
        const auto current = directory.find(candidates[index].alias());
        if (current && current.kind() == Kind::Replicated)
          directory.defer_candidate(candidates[index],
                                   std::chrono::milliseconds(100));
      }
      if (converted == 0) {
        for (const size_t index : batch)
          directory.defer_candidate(candidates[index],
                                    std::chrono::milliseconds(100));
      }
    }
    Fibre::usleep(10'000);
  }
}

}  // namespace starfish::cache
