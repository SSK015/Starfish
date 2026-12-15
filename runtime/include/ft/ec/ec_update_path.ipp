#pragma once
#include "mm/cache/concurrent_cache.hpp"

namespace starfish::cache {

bool ConcurrentArrayCache::handle_ec_incremental_complete(const ibv_wc &wc) {
  if (!::starfish::get_config().ft_incremental_update) return false;
  auto *transport = rdma::ClientControl::get_default()->ec_update_transport();
  if (!transport || !transport->handle(wc)) return false;
  if (wc.status != IBV_WC_SUCCESS) note_ec_recovery_error_wc(wc);
  return true;
}

bool ConcurrentArrayCache::stage_ec_incremental_object(EvictBufferSet &buffers,
                                                       void *source,
                                                       size_t size,
                                                       FarObjectEntry *entry,
                                                       uint32_t behavior,
                                                       bool fresh_rejected,
                                                       uint32_t members_per_shard,
                                                       bool fine_delta,
                                                       uint64_t preferred_addr) {
  if (!::starfish::get_config().ft_incremental_update ||
      !ec_update_workers_ || !buffers.direct_builder ||
      ec_batch_uses_split(size))
    return false;
  auto *block = static_cast<::starfish::allocator::BlockHead *>(source) - 1;
  if (!::starfish::allocator::ec_write_source_borrowed(block)) return false;
  // Failure is monotone in this runtime. Once degraded reads can exist, do
  // not start new in-place updates; use the existing fresh-group writer.
  for (size_t ep = 0; ep < ec_recovery_endpoint_count(); ++ep)
    if (ec_recovery_endpoint_is_dead(ep)) return false;
  auto &worker = ec_update_workers_[buffers.direct_owner];
  ASSERT(!worker.driving && !worker.queue.full());
  auto &manager = remote_allocator.small_object_stripe_manager();
  SmallObjectStripeManager::EcUpdateReservation reservation;
  {
    profile::evict_breakdown::Scope timer(
        buffers.breakdown, profile::evict_breakdown::Stage::GroupAllocate);
    const bool reserved = members_per_shard
        ? manager.try_reuse_ec_capacity(
              size, behavior, members_per_shard,
              ::starfish::get_config().ft_reclaim_dead_ratio_bp, &reservation,
              &worker.whole_probes, preferred_addr)
        : manager.begin_ec_update_reuse_fast(size, behavior, &reservation);
    if (!reserved &&
        !(fresh_rejected && fine_delta &&
          manager.try_whole_under_pressure(size, behavior, &reservation)))
      return false;
  }
  const auto &config = ::starfish::get_config();
  const bool dead_ratio_triggered =
      rdma::ec_update::reclaim_dead_ratio_met(
          reservation.dead_slots, reservation.capacity_slots,
          config.ft_reclaim_dead_ratio_bp);
  const bool region_slot_pressure = fresh_rejected ||
      (!dead_ratio_triggered &&
       !manager.has_unallocated_group_slot(reservation.group.bin));
  const bool update_fits_protocol =
      reservation.write_bytes <= rdma::ec_update::kMaxBytes;
  const bool update_is_cheaper =
      rdma::ec_update::incremental_2pc_is_cheaper(
          reservation.write_bytes, reservation.group.slot_size);
  if ((!dead_ratio_triggered && !region_slot_pressure) ||
      !update_fits_protocol || !update_is_cheaper) {
    if (!manager.abort_ec_update_reuse(reservation))
      ERROR("ec_update: failed to release rejected reservation");
    return false;
  }
  auto &transaction = worker.queue.append();
  transaction.reservation = reservation;
  transaction.source = source;
  transaction.fine_delta = fine_delta;
  transaction.logical_behavior = behavior;
  transaction.prepared = false;
  transaction.prepared_mask = 0;
  // Only a reservation is visible here, not a REMOTE object. EVICTING's write
  // ref and the borrowed source prevent free/mutation until COMMIT finishes.
  entry->set_remote_addr(
      reservation.group.segments[reservation.data_shard].addr +
      reservation.byte_offset);
  if (worker.queue.full()) {
    const auto client = rdma::thread_info.thread_id;
    if (!worker.scanning) {
      flush_ec_incremental_objects(buffers, client);
    } else {
      // At most one physical Exchange bank. Finish the preceding batch
      // before touching a single request or generation of the next one.
      if (worker.queue.active()) drive_ec_updates(buffers, client);
      // A failed predecessor may already have restaged the waiting sources.
      if (worker.queue.full())
        drive_ec_updates(buffers, rdma::thread_info.thread_id, 0);
    }
  }
  return true;
}

void ConcurrentArrayCache::flush_ec_incremental_objects(EvictBufferSet &buffers,
                                                        size_t client_idx) {
  if (!ec_update_workers_ || !buffers.direct_builder) return;
  auto &worker = ec_update_workers_[buffers.direct_owner];
  ASSERT(!worker.driving);
  worker.queue.drain_all([&] { drive_ec_updates(buffers, client_idx); });
}

// Only at unlocked boundaries, never inside an outstanding WR-list post.
// An aborted update can restage into the direct writer below. Its own
// backpressure must not recursively enter this owner's publication loop.
void ConcurrentArrayCache::settle_ec_before_wait(
    EvictBufferSet &buffers,
    std::chrono::steady_clock::time_point *split_deadline) {
  if (!ec_update_workers_ || !buffers.direct_builder) return;
  auto &worker = ec_update_workers_[buffers.direct_owner];
  worker.settle_before_wait(
      split_deadline,
      [&] {
        drive_ec_updates(buffers, rdma::thread_info.thread_id,
                         std::numeric_limits<size_t>::max(), /*before_wait=*/true);
      },
      [] { return std::chrono::steady_clock::now(); });
}

void ConcurrentArrayCache::drive_ec_updates(EvictBufferSet &buffers,
                                            size_t client_idx,
                                            size_t poll_budget,
                                            bool before_wait) {
  using namespace rdma::ec_update;
  const size_t owner = buffers.direct_owner;
  auto &worker = ec_update_workers_[owner];
  auto &queue = worker.queue;
  // This owner drains updates before posting its partial direct and split
  // groups. Only visit the private builders for an actual conflicting PUT.
  const auto holds_unposted = [&](const void *source) {
    return (buffers.direct_builder &&
            buffers.direct_builder->holds_unposted(source)) ||
           (buffers.ec_split_builder &&
            buffers.ec_split_builder->holds_unposted(source));
  };
  ASSERT(!worker.driving && queue.pending());
  worker.driving = true;
  struct DrivingGuard {
    bool &driving;
    ~DrivingGuard() { driving = false; }
  } guard{worker.driving};
  auto &flight = worker.flight;
  const bool starting = !queue.active();
  if (starting) {
    ASSERT(poll_budget != 1);
    queue.promote();
    flight = {};
    flight.client = client_idx;
    flight.bytes_before = worker.request_bytes;
    flight.in_work = profile::work_phase_active.load(std::memory_order_acquire);
  }
  // Fibre migration must not change the QP of a partial post, the CQs
  // being polled, or the QP whose failure is reported on a timeout.
  client_idx = flight.client;
  auto &transactions = queue.transactions();
  profile::evict_breakdown::Scope update_scope(
      buffers.breakdown, profile::evict_breakdown::Stage::IncrementalUpdate);
  auto *control = rdma::ClientControl::get_default();
  auto *transport = control->ec_update_transport();
  auto *client = rdma::get_client(client_idx);
  if (!transport || !client) ERROR("ec_update: missing transport/client");
  if (starting) flight.qp = client->get_qp_idx();
  const size_t qp_idx = flight.qp;
  const auto &config = ::starfish::get_config();
  auto &manager = remote_allocator.small_object_stripe_manager();
  auto segment =
      [&](size_t i,
          size_t p) -> const SmallObjectStripeManager::SlotGroupSegment & {
    const auto &r = transactions[i].reservation;
    return r.group.segments[
        p == 0 ? r.data_shard
               : ::starfish::ec_geometry::kData + p - 1];
  };
  // Attribute a whole batch at its admission to the transport. These
  // SENDs and replies are absent from the RDMA read/write byte counters.
  const bool in_work = flight.in_work;
  auto &reply_bytes = flight.replies;
  using Window = ec_update_runtime::UpdatePipeline::Window;
  auto dead = [&](size_t ep) { return ec_recovery_endpoint_is_dead(ep); };
  auto arm = [&](Window &w, size_t i, size_t p) {
    const auto op = w.op;
    auto &t = transactions[i];
    auto &x = transport->get(owner, i, p);
    // Parity payloads already acquired exclusive construction rights
    // before encoding. Do not reacquire them for the same request.
    if (op != Op::ParityPrepare) transport->begin(x);
    auto &m = x.request;
    m.magic = kMagic;
    m.version = kVersion;
    m.op = op;
    m.status = Status::Ok;
    m.generation = t.generation;
    m.owner = owner;
    m.slot = i;
    m.participant = p;
    m.response = 0;
    m.reserved = 0;
    m.offset = config
                   .map_remote_addr(segment(i, p).addr +
                                    t.reservation.byte_offset)
                   .second;
    m.bytes = static_cast<uint16_t>(t.reservation.write_bytes);
    const auto ep = segment(i, p).endpoint_idx;
    if (op == Op::DataPrepare) {
      if (worker.pipeline.can_narrow(ep)) m.version = delta::kVersion;
      std::memcpy(m.payload, t.source, t.reservation.size);
      std::memset(m.payload + t.reservation.size, 0,
                  static_cast<size_t>(m.bytes) - t.reservation.size);
    } else if (op == Op::ParityPrepare && worker.pipeline.can_narrow(ep)) {
      (void)delta::compact(m);
    }
    transport->arm(x);
    w.batch.add(ep, x);
  };
  auto post = [&](size_t ep, ClientTransport::Exchange **pending, size_t count) {
    profile::evict_breakdown::Scope timer(
        buffers.breakdown, profile::evict_breakdown::Stage::PostSend);
    const size_t accepted = transport->post(
        pending, count,
        client->get_endpoint_data_qp_local(ep, qp_idx)->queue_pair,
        worker.pipeline.can_pack(ep), worker.pipeline.offer_delta(ep),
        &worker.request_bytes);
    // Only successful WQEs count. A fenced or retried suffix has not
    // saved any transmitted bytes until the transport accepts it.
    if (in_work && accepted && pending[0]->request.op == Op::ParityPrepare) {
      for (size_t j = 0; j < accepted; ++j) {
        const auto &m = pending[j]->request;
        if (!delta::narrow(m)) continue;
        ++worker.work_short_parity;
        worker.work_parity_saved += kHeaderBytes + m.bytes - wire_bytes(m);
      }
    }
    return accepted;
  };
  auto poll = [&] {
    profile::evict_breakdown::Scope timer(
        buffers.breakdown, profile::evict_breakdown::Stage::CqProcess);
    (void)check_cq_idx_with_client_idx(qp_idx, client_idx);
  };
  auto fence = [&](const Window &w) {
    // A SEND CQE only proves transport delivery, not participant
    // execution. Fence an unresponsive endpoint before excluding
    // it, and drain flushed SENDs before recycling local storage.
    bool fenced = false;
    for (size_t i = w.first; i < w.limit; ++i)
      for (size_t p = 0; p < kParticipantCount; ++p) {
        if (!transactions[i].participates(w.op, p)) continue;
        auto &x = transport->get(owner, i, p);
        const size_t ep = segment(i, p).endpoint_idx;
        if (ec_recovery_endpoint_is_dead(ep) ||
            (x.send_done.load(std::memory_order_acquire) &&
             x.response_state.load(std::memory_order_acquire) == 3))
          continue;
        control->fence_ec_update_endpoint(ep);
        ibv_wc failure{};
        failure.status = IBV_WC_RETRY_EXC_ERR;
        failure.qp_num = client->get_endpoint_data_qp_local(ep, qp_idx)
                             ->queue_pair->qp_num;
        note_ec_recovery_error_wc(failure);
        fenced = true;
      }
    return fenced;
  };
  auto ok = [&](size_t i, size_t p, Op op) {
    auto &x = transport->get(owner, i, p);
    const auto ep = segment(i, p).endpoint_idx;
    auto record = [&](const Message &reply) {
      worker.pipeline.note_reply(ep, reply);
      reply_bytes += x.received_bytes;
    };
    if (op == Op::Commit)
      return ec_update_runtime::confirm_commit(x, ep, dead, record);
    const bool failed = dead(ep);
    const bool received = x.response_state.load(std::memory_order_acquire) == 3;
    if (received) record(x.reply);
    if (failed) return op == Op::Abort;
    if (!received) return false;
    // Always derive parity from the exact full delta, including the
    // zero prefix/suffix. The prepared address range never shrinks.
    if (delta::narrow(x.reply)) {
      if (in_work) {
        ++worker.work_short_data;
        worker.work_unchanged_data += delta::span(x.reply).length == 0;
        worker.work_data_saved += kHeaderBytes + x.reply.bytes - x.received_bytes;
      }
      if (op != Op::DataPrepare || !delta::expand(x.reply))
        ERROR("ec_update: invalid data prepare delta");
    }
    return x.reply.status == Status::Ok;
  };

  // Charge fine parity computation once per bounded batch. Never hold an
  // encoding permit while waiting for a CQ or an entry lock.
  auto &fine_count = flight.fine_count;
  auto encode = [&](size_t i) {
    const auto &r = transactions[i].reservation;
    auto *p0 = transport->get(owner, i, 1).request.payload;
    uint8_t *p1 = nullptr;
    if constexpr (::starfish::ec_geometry::kParity > 1)
      p1 = transport->get(owner, i, 2).request.payload;
    profile::evict_breakdown::Scope timer(
        buffers.breakdown, profile::evict_breakdown::Stage::Encode);
    if (!small_object_stripe_encode_parity_delta(
            r.data_shard, transport->get(owner, i, 0).reply.payload,
            r.write_bytes, p0, p1))
      ERROR("ec_update: ISA-L delta encode rejected");
  };
  auto encode_window = [&](size_t first, size_t limit) {
    std::array<uint8_t, kSlots> fine_positions;
    size_t n = 0;
    for (size_t i = first; i < limit; ++i) {
      auto &t = transactions[i];
      if (!(t.prepared_mask & 1)) continue;
      for (size_t p = 1; p < kParticipantCount; ++p)
        transport->begin(transport->get(owner, i, p));
      if (t.fine_delta)
        fine_positions[n++] = static_cast<uint8_t>(i);
      else
        encode(i);
    }
    if (n) {
      design2::FineEcBudget::EncodeCharge charge(&fine_ec_budget_);
      for (size_t j = 0; j < n; ++j) encode(fine_positions[j]);
    }
    fine_count += n;
  };

  auto &sample = flight.sample;
  if (before_wait) {
    ++sample.before_wait;
    if (starting && queue.active() < kSlots) {
      ++sample.partial_wait_batches;
      sample.partial_wait_objects += queue.active();
    }
  }
  // No PREPARE was sent for a reservation-only batch. If its predecessor
  // observed a failure, stage it fresh via the normal abort path. Never
  // abandon a started phase: surviving ACKs and accepted SENDs still own it.
  bool issue = true;
  if (starting && worker.scanning) {
    for (size_t ep = 0; ep < ec_recovery_endpoint_count(); ++ep)
      if (dead(ep)) issue = false;
  }
  if (issue) {
    if (starting) sample.ahead = poll_budget == 0;
    const bool scan_step = poll_budget == 1;
    sample.scan_polls += scan_step;
    if (!worker.pipeline.drain(transactions, queue.active(), sample, dead,
                               arm, post, poll, fence, ok, encode_window,
                               [] { return std::chrono::steady_clock::now(); },
                               poll_budget, [&] {
                                 ec_source_waiters_.transition(
                                     queue, std::chrono::steady_clock::now,
                                     holds_unposted);
                               }))
      return;
    sample.scan_completions += scan_step;
  }
  sample.queued += queue.queued();
  for (auto n : sample.starts) worker.phases += n;
  // Finish every manager decision before a fallback writer can block.
  // In particular, a refused PREPARE must not hold up an irrevocable
  // sibling COMMIT on this same owner.
  bool fallback = false;
  for (size_t i = 0; i < queue.active(); ++i) {
    auto &t = transactions[i];
    if (t.prepared) {
      for (size_t p = 0; p < kParticipantCount; ++p)
        if (!ok(i, p, Op::Commit))
          ERROR("ec_update: participant refused irrevocable COMMIT");
      // An endpoint may have failed while collecting the terminal ACKs.
      unsigned survivors = 0;
      for (const auto &s : t.reservation.group.segments)
        survivors += !ec_recovery_endpoint_is_dead(s.endpoint_idx);
      if (survivors < ::starfish::ec_geometry::kData)
        ERROR("ec_update: fewer than k data shards remain coherent");
      if (!manager.commit_ec_update_reuse(t.reservation))
        ERROR("ec_update: stale commit reservation");
      ++worker.committed;
      if (in_work) {
        ++worker.work_commits;
        if (t.logical_behavior != t.reservation.behavior_group)
          ++worker.work_reassigned;
      }
      worker.payload_bytes += t.reservation.size;
      auto *block =
          static_cast<::starfish::allocator::BlockHead *>(t.source) - 1;
      ::starfish::allocator::release_ec_write_source(block);
      complete_evict_writeback(t.source);
    } else {
      if (!manager.abort_ec_update_reuse(t.reservation))
        ERROR("ec_update: stale abort reservation");
      if (issue) ++worker.aborted;
      else ++sample.cancelled;
      fallback = true;
      continue;  // keep this source borrowed through restaging
    }
    t = {};
  }
  if (fallback) {
    auto cancel = [&](const ec_update_runtime::Transaction &t) {
      if (!manager.abort_ec_update_reuse(t.reservation))
        ERROR("ec_update: stale queued reservation");
      ++sample.cancelled;
    };
    auto restage = [&](const ec_update_runtime::Transaction &t) {
      auto *block =
          static_cast<::starfish::allocator::BlockHead *>(t.source) - 1;
      const auto object = block->obj_meta_data.load(std::memory_order_acquire);
      if (object.is_null())
        ERROR("ec_update: source lost while write ref held");
      auto &entry = get_entry_of(object);
      // Keep the same borrowed source/write reference. Only the failed
      // reservation is retired; the immutable fresh-group path finishes
      // this eviction and publishes its replacement exactly once.
      stage_ec_direct_object(buffers, t.source, t.reservation.size, &entry,
                             t.logical_behavior, false, false,
                             t.fine_delta ? &fine_ec_budget_ : nullptr);
    };
    queue.fallback(cancel, restage);
  }
  if (in_work) {
    worker.overlap += sample;
    worker.work_batches += issue;
    worker.work_request_bytes += worker.request_bytes - flight.bytes_before;
    worker.work_response_bytes += reply_bytes;
    worker.work_fine_deltas += fine_count;
  }
  queue.retire();
}
}  // namespace starfish::cache
