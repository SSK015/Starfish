#pragma once

#include <cerrno>

namespace starfish::cache {
namespace design2::temporary_replica {

static_assert(kTotalCopiesForEc42 == kStripeCodecParityShards + 1);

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

inline bool ConcurrentArrayCache::wants_temporary_replica(uint32_t group,
                                                         size_t size) {
  using namespace design2::behavior_group;
  const auto &config = ::starfish::get_config();
  if (!config.temporary_replication_enabled() || size == 0 ||
      size > ec_split::kMaxObjectBytes)
    return false;
  auto predicates = protection_profiles_.predicates(group, size);
  predicates.replication_budget_slack =
      predicates.transient &&
      remote_allocator.temporary_replicas().budget_slack();
  return choose_protection(predicates).method == ProtectionMethod::Replication;
}

inline bool ConcurrentArrayCache::stage_temporary_replica(
    void *local_addr, size_t size, FarObjectEntry *entry, uint32_t group) {
  using namespace design2::temporary_replica;
  const auto &config = ::starfish::get_config();
  auto &directory = remote_allocator.temporary_replicas();
  auto &slots = remote_allocator.replica_slots();
  if (!wants_temporary_replica(group, size)) return false;
  const size_t charge = SlotPool::slot_size(size);
  if (charge == 0) return false;
  auto credit = directory.reserve(kTotalCopiesForEc42 * charge,
                                  kTotalCopiesForEc42 * size);
  if (!credit) return false;

  CopyList copies{};
  size_t count = 0;
  const size_t endpoints = static_cast<size_t>(config.server_count);
  const size_t client_idx = rdma::thread_info.thread_id;
  for (size_t i = 0; i < endpoints && count < copies.size(); ++i) {
    const size_t endpoint = (client_idx + group + i) % endpoints;
    if (static_cast<int>(endpoint) == config.ft_standby_endpoint ||
        ec_recovery_endpoint_is_dead(endpoint))
      continue;
    const uint64_t address = slots.allocate(endpoint, size);
    if (address != ::starfish::allocator::remote::InvalidRemoteAddr) {
      // Configuration guarantees a one-to-one endpoint/domain mapping.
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
        group, size, copies,
        [pool = &slots](GroupId, const CopyList &retired) {
          for (const auto &copy : retired) pool->release(copy.address);
        },
        std::move(credit));
    if (alias != 0) {
      entry->set_remote_addr(alias);
      return true;
    }
  }
  for (size_t i = 0; i < count; ++i) slots.release(copies[i].address);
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
    read = read_any_replica(lease.copies(), [&](const ReplicaCopy &copy) {
      return temporary_replica_io(false, copy.address, local_addr, obj.size,
                                  client_idx);
    });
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
  auto &manager = remote_allocator.small_object_stripe_manager();
  SmallObjectStripeManager::SlotLayout layout;
  SmallObjectStripeManager::SlotGroupHandle group;
  if (!manager.get_slot_layout(address, &layout) || layout.data_shard_idx != 0 ||
      !manager.get_slot_group_layout({layout.stripe_id, layout.slot_id}, &group))
    return false;
  if (!manager.slot_group_is_split(address)) return false;

  const auto scratch_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  ScratchLease scratch{ec_split_buffers_, {}};
  while (!scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot)) {
    if (std::chrono::steady_clock::now() >= scratch_deadline) return false;
    uthread::yield();
  }
  const auto &config = ::starfish::get_config();
  const size_t length = ec_split::fragment_size(bytes);
  uint8_t fetched = 0;
  size_t count = 0;
  for (uint8_t shard = 0; shard < ec_split::kSegments; ++shard) {
    const uint64_t source = manager.resolve_rebuilt_addr(
        group.id.stripe_id, shard, group.segments[shard].addr);
    if (ec_recovery_endpoint_is_dead(config.map_remote_addr(source).first))
      continue;
    if (!temporary_replica_io(false, source, scratch.segment(shard), length,
                              client_idx, scratch.slot.lkey))
      continue;
    fetched |= 1u << shard;
    if (++count == ec_split::kDataSlots)
      return ec_split::reconstruct(fetched, scratch.slot, buffer, bytes);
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
  auto &directory = remote_allocator.temporary_replicas();
  auto &manager = remote_allocator.small_object_stripe_manager();
  const auto stopping = [&] {
    return stop_temporary_replica_converter_.load(std::memory_order_acquire);
  };
  const auto convert = [&](const Directory::Lease &lease, size_t client_idx) {
    if (!fine_ec_budget_.allows_fine()) return;
    const size_t bytes = lease.object_bytes();
    // An individual conversion can reclaim capacity immediately by encoding
    // four fragments. A whole-object group with just one occupied slot would
    // use six full slots and consume more space than the three replicas.
    const size_t fragment_bytes = ec_split::fragment_size(bytes);
    SmallObjectStripeManager::SlotGroupHandle group;
    if (!manager.allocate_slot_group(fragment_bytes, &group)) return;

    ScratchLease scratch{ec_split_buffers_, {}};
    bool durable = scratch.pool.acquire(group.slot_size, client_idx, &scratch.slot);
    if (durable) {
      auto &slot = scratch.slot;
      for (size_t shard = 0; shard < ec_split::kDataSlots; ++shard)
        std::memset(slot.data[shard], 0, slot.slot_size);
      durable = read_any_replica(lease.copies(), [&](const ReplicaCopy &copy) {
        for (size_t shard = 0; shard < ec_split::kDataSlots; ++shard) {
          const size_t offset = shard * fragment_bytes;
          if (offset >= bytes) break;
          const size_t length = std::min(fragment_bytes, bytes - offset);
          if (!temporary_replica_io(false, copy.address + offset, slot.data[shard],
                                    length, client_idx, slot.lkey))
            return false;
        }
        return true;
      });
      if (durable) {
        const void *data[] = {slot.data[0], slot.data[1],
                              slot.data[2], slot.data[3]};
        design2::FineEcBudget::EncodeCharge charge(&fine_ec_budget_);
        durable =
            small_object_stripe_encode_shards(data, slot.parity, slot.slot_size);
      }
      if (durable)
        durable = manager.seal_split_slot_group(group.id, bytes);
      for (size_t shard = 0; durable && shard < group.segments.size(); ++shard) {
        durable = temporary_replica_io(
            true, group.segments[shard].addr, scratch.segment(shard),
            group.slot_size, client_idx, slot.lkey);
      }
    }
    if (durable) {
      manager.mark_slot_group_durable(group.id);
      if (directory.publish_ec(lease.alias(), lease, group.segments[0].addr,
                               [allocator = &remote_allocator](uint64_t address) {
                                 allocator->deallocate(address);
                               }))
        return;
    }
    // All accepted writes have a terminal CQE even if a later shard failed.
    // The directory still owns the replicas unless the application freed it.
    (void)manager.mark_dead_group(group.id);
  };

  while (!stopping()) {
    std::array<Directory::Lease, 32> candidates{};
    const size_t count = directory.candidates(candidates.data(), candidates.size());
    for (size_t i = 0; i < count && !stopping(); ++i) {
      auto lease = std::move(candidates[i]);
      const auto predicates =
          protection_profiles_.predicates(lease.group_id(), lease.object_bytes());
      if (!predicates.transient || predicates.stable_cold ||
          !directory.budget_slack()) {
        convert(lease, rdma::thread_info.thread_id);
      }
    }
    Fibre::usleep(10'000);
  }
}

}  // namespace starfish::cache
