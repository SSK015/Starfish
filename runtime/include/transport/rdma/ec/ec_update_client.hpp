#pragma once
#include "ft/ec/ec_update_protocol.hpp"
#include "lib/debug.hpp"
#include <infiniband/verbs.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>

namespace starfish::rdma::ec_update {

// SEND/RECV use the evacuator's existing data QP/CQ, not an application CQ or
// the shared control CQ. The logical worker owns request construction; any CQ
// poller may deliver completion through the two release/acquire flags.
class ClientTransport {
 public:
  struct alignas(64) Exchange {
    Message request{}, reply{};
    ibv_send_wr wr{};
    ibv_sge sge{};
    std::atomic<uint8_t> response_state{0};  // idle, waiting, writing, ready
    std::atomic<bool> send_done{true};
    std::atomic<bool> send_failed{false};
    bool posted = false;  // logical worker only
    // Published with response_state == ready. Equal to the received
    // frame length, including the header and any narrow prefix.
    uint16_t received_bytes = 0;
    std::atomic<Exchange *> next_in_send{nullptr};

    // A delayed poller must never reserve the response buffer just to
    // discover that it belongs to a newer request. Copy the identity into
    // atomics so it can be compared even while the owner rearms the slot.
    // get() already selects the exact (owner, slot, participant).
    static constexpr uint64_t kClosed = 0, kWriting = 1;
    uint64_t sequence = kWriting;  // logical owner only, unique per arm
    std::atomic<uint64_t> ticket{kClosed};
    std::atomic<uint64_t> generation{0}, offset{0};
    std::atomic<uint32_t> operation{0};

    static uint32_t operation_id(const Message &m) {
      return (static_cast<uint32_t>(m.op) << 16) | m.bytes;
    }
  };

 private:
  struct alignas(64) Receive {
    Message message{};
    ibv_qp *qp = nullptr;
  };
  size_t owners_ = 0, exchange_count_ = 0, receive_count_ = 0;
  std::unique_ptr<Exchange[]> exchanges_;
  std::unique_ptr<Receive[]> receives_;
  ibv_mr *send_mr_ = nullptr, *recv_mr_ = nullptr;

  template <class T>
  static T *owned(uint64_t id, T *base, size_t count) {
    const auto start = reinterpret_cast<uintptr_t>(base);
    if (!base || id < start || id - start >= count * sizeof(T) ||
        (id - start) % sizeof(T))
      return nullptr;
    return base + (id - start) / sizeof(T);
  }
  bool repost(Receive &r) {
    ibv_sge sge{reinterpret_cast<uint64_t>(&r.message), sizeof(Message),
                recv_mr_->lkey};
    ibv_recv_wr wr{};
    wr.wr_id = reinterpret_cast<uint64_t>(&r);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    ibv_recv_wr *bad = nullptr;
    return ibv_post_recv(r.qp, &wr, &bad) == 0;
  }

 public:
  // The owner MUST destroy/stop its data QPs before destroying this object;
  // receive buffers remain posted for the whole connection lifetime.
  ~ClientTransport() {
    if (recv_mr_) CHECK_ERR(ibv_dereg_mr(recv_mr_));
    if (send_mr_) CHECK_ERR(ibv_dereg_mr(send_mr_));
  }
  void init(ibv_pd *pd, size_t owners, const std::vector<ibv_qp *> &qps) {
    owners_ = owners;
    exchange_count_ = owners * kSlots * kParticipantCount;
    receive_count_ = qps.size() * kReceiveDepth;
    exchanges_.reset(new Exchange[exchange_count_]);
    receives_.reset(new Receive[receive_count_]);
    send_mr_ =
        ibv_reg_mr(pd, exchanges_.get(), exchange_count_ * sizeof(Exchange),
                   IBV_ACCESS_LOCAL_WRITE);
    recv_mr_ = ibv_reg_mr(pd, receives_.get(), receive_count_ * sizeof(Receive),
                          IBV_ACCESS_LOCAL_WRITE);
    if (!send_mr_ || !recv_mr_)
      ERROR("ec_update: register client RPC bank failed");
    for (size_t lane = 0; lane < qps.size(); ++lane)
      for (size_t i = 0; i < kReceiveDepth; ++i) {
        auto &r = receives_[lane * kReceiveDepth + i];
        r.qp = qps[lane];
        if (!repost(r)) ERROR("ec_update: post client reply receive failed");
      }
  }
  Exchange &get(size_t owner, size_t slot, size_t participant) {
    ASSERT(owner < owners_ && slot < kSlots &&
           participant < kParticipantCount);
    return exchanges_[(owner * kSlots + slot) * kParticipantCount +
                      participant];
  }
  // True only for cancellation of a real, unclaimed arm. After a
  // poller has acquired the ticket no one may reuse its reply buffer
  // or classify it as missing until that local writer has finished.
  static bool close_reply(Exchange &x) {
    ASSERT(x.send_done.load(std::memory_order_acquire));
    // Usually closed already. On a failed endpoint cancel the pending
    // ticket, or wait only for the single successful bounded memcpy. No
    // further poller can claim this arm once either operation wins.
    auto ticket = x.ticket.load(std::memory_order_acquire);
    while (ticket != Exchange::kClosed) {
      if (ticket == Exchange::kWriting) {
        using Clock = std::chrono::steady_clock;
        const auto end = Clock::now() + std::chrono::seconds(30);
        do {
          if (Clock::now() >= end)
            ERROR("ec_update: local reply writer failed to drain");
          ticket = x.ticket.load(std::memory_order_acquire);
        } while (ticket == Exchange::kWriting);
      } else if (x.ticket.compare_exchange_strong(
                     ticket, Exchange::kClosed, std::memory_order_acq_rel)) {
        x.response_state.store(0, std::memory_order_release);
        return true;
      }
    }
    return false;
  }
  static void begin(Exchange &x) {
    if (!close_reply(x)) x.response_state.store(0, std::memory_order_release);
  }
  static void arm(Exchange &x) {
    // Previous SEND ownership must have drained before request reuse.
    ASSERT(x.send_done.load(std::memory_order_acquire));
    x.posted = false;
    x.send_failed.store(false, std::memory_order_relaxed);
    x.send_done.store(false, std::memory_order_relaxed);
    if (++x.sequence == Exchange::kClosed)
      ERROR("ec_update: exhausted exchange tickets");
    x.generation.store(x.request.generation, std::memory_order_relaxed);
    x.offset.store(x.request.offset, std::memory_order_relaxed);
    x.operation.store(Exchange::operation_id(x.request), std::memory_order_relaxed);
    x.response_state.store(1, std::memory_order_release);
    x.ticket.store(x.sequence, std::memory_order_release);
  }

  // The CQ owner keeps the validated frame immutable until publish returns.
  // A poller never waits for another poller. Even a matching frame can lose
  // its ticket to a duplicate or to begin() before reaching the CAS.
  class PendingReply {
    Exchange &x_;
    const Message &message_;
    size_t bytes_;
    uint64_t ticket_;

   public:
    PendingReply(Exchange &x, const Message &m, size_t bytes)
        : x_(x), message_(m), bytes_(bytes),
          ticket_(x.ticket.load(std::memory_order_acquire)) {
      if (ticket_ <= Exchange::kWriting || bytes < kHeaderBytes ||
          bytes > packet::kCapacity ||
          x.generation.load(std::memory_order_relaxed) != m.generation ||
          x.offset.load(std::memory_order_relaxed) != m.offset ||
          x.operation.load(std::memory_order_relaxed) != Exchange::operation_id(m))
        ticket_ = Exchange::kClosed;
    }

    bool publish() const {
      auto expected = ticket_;
      if (expected == Exchange::kClosed ||
          !x_.ticket.compare_exchange_strong(
              expected, Exchange::kWriting, std::memory_order_acq_rel))
        return false;
      x_.response_state.store(2, std::memory_order_relaxed);
      std::memcpy(&x_.reply, &message_, bytes_);
      x_.received_bytes = static_cast<uint16_t>(bytes_);
      x_.response_state.store(3, std::memory_order_release);
      x_.ticket.store(Exchange::kClosed, std::memory_order_release);
      return true;
    }
  };

  // One verbs submission per endpoint batch. On SQ pressure only the accepted
  // prefix becomes posted; the caller polls and resubmits the remaining tail.
  size_t post(Exchange **list, size_t count, ibv_qp *qp, bool pack = false,
              bool offer_delta = false, uint64_t *sent_bytes = nullptr) {
    if (!count) return 0;
    return post_packets(list, count, pack, send_mr_->lkey,
                        [qp](ibv_send_wr *head, ibv_send_wr **bad) {
                          return ibv_post_send(qp, head, bad);
                        }, offer_delta, sent_bytes);
  }

  template <typename Post>
  static size_t post_packets(Exchange **list, size_t count, bool pack,
                             uint32_t lkey, Post &&submit,
                             bool offer_delta = false,
                             uint64_t *sent_bytes = nullptr) {
    if (!count) return 0;
    ASSERT(count <= kSlots);
    ibv_send_wr *tail = nullptr;
    for (size_t i = 0; i < count;) {
      auto &x = *list[i];
      packet::Writer frame(x.request);
      if (!frame.append(x.request)) ERROR("ec_update: oversized message");
      size_t end = i + 1;
      while (pack && end < count) {
        auto &next = *list[end];
        next.request.reserved = 0;  // May be a retried, unposted head.
        if (!frame.append(next.request)) break;
        ++end;
      }
      // A scalar v1 request doubles as the capability probe. A legacy
      // peer ignores the tag. On its next request try packet negotiation.
      if (offer_delta && !pack && x.request.version == kVersion)
        x.request.reserved = delta::kOffer;
      // Publish the whole chain before the head can complete. A failed
      // post never owns any exchange in the unaccepted suffix.
      Exchange *next = nullptr;
      for (size_t j = end; j > i;) {
        auto *member = list[--j];
        member->next_in_send.store(next, std::memory_order_release);
        next = member;
      }
      x.sge = {reinterpret_cast<uint64_t>(&x.request),
               static_cast<uint32_t>(frame.bytes()), lkey};
      x.wr = {};
      x.wr.wr_id = reinterpret_cast<uint64_t>(&x);
      x.wr.sg_list = &x.sge;
      x.wr.num_sge = 1;
      x.wr.opcode = IBV_WR_SEND;
      x.wr.send_flags = IBV_SEND_SIGNALED;
      if (tail) tail->next = &x.wr;
      tail = &x.wr;
      i = end;
    }
    ibv_send_wr *bad = nullptr;
    const int rc = submit(&list[0]->wr, &bad);
    size_t accepted = count;
    if (rc) {
      accepted = 0;
      while (accepted < count && &list[accepted]->wr != bad) ++accepted;
      if (!bad || accepted == count)
        ERROR("ec_update: invalid partial SEND result");
      if (rc != ENOMEM && rc != EAGAIN)
        ERROR("ec_update: SEND failed outside SQ backpressure");
    }
    // Sum accepted WQEs, not attempted frames. A partially posted tail
    // contributes only after a later successful submission.
    if (sent_bytes)
      for (auto *w = &list[0]->wr; w && (!rc || w != bad); w = w->next)
        *sent_bytes += w->sg_list->length;
    for (size_t i = 0; i < accepted; ++i) list[i]->posted = true;
    return accepted;
  }

  // A signalled SEND completion owns all logical operations in the WQE.
  static void retire_send(Exchange *x, bool failed) {
    while (x) {
      auto *next = x->next_in_send.load(std::memory_order_acquire);
      x->send_failed.store(failed, std::memory_order_relaxed);
      x->send_done.store(true, std::memory_order_release);
      x = next;
    }
  }

  bool handle(const ibv_wc &wc) {
    if (auto *x = owned(wc.wr_id, exchanges_.get(), exchange_count_)) {
      retire_send(x, wc.status != IBV_WC_SUCCESS);
      return true;
    }
    auto *r = owned(wc.wr_id, receives_.get(), receive_count_);
    if (!r) return false;
    if (wc.status != IBV_WC_SUCCESS) return true;
    const auto &message = r->message;
    if (wc.byte_len >= kHeaderBytes && packet::multiple(message)) {
      // CQ polling is concurrent across OS threads; a poller consumes
      // all replies synchronously before returning its receive buffer.
      // Keep the 4 KiB decode buffer off both the fibre stack and
      // static TLS. Small pthread stacks must still fit the TLS image.
      static thread_local auto scratch = std::make_unique<Message>();
      packet::View frames;
      if (!frames.parse(message, wc.byte_len, true, *scratch) ||
          message.owner >= owners_)
        ERROR("ec_update: malformed participant response packet");
      for (size_t i = 0; i < frames.count(); ++i) {
        const auto bytes = frames.read(message, i, *scratch);
        publish_reply(*scratch, bytes);
      }
    } else {
      if (!valid(message, wc.byte_len) || !message.response ||
          message.owner >= owners_)
        ERROR("ec_update: malformed participant response");
      publish_reply(message, wc.byte_len);
    }
    if (!repost(*r)) ERROR("ec_update: repost participant response failed");
    return true;
  }

 private:
  void publish_reply(const Message &m, size_t bytes) {
    auto &x = get(m.owner, m.slot, m.participant);
    PendingReply(x, m, bytes).publish();
  }
};
}  // namespace starfish::rdma::ec_update
