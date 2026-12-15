/**
 * RAII style structures to initialize RDMA connection
 */

#pragma once
#include <infiniband/verbs.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "transport/rdma/config.hpp"
#include "lib/debug.hpp"

namespace starfish {

namespace rdma {
enum RequestType {
  RQ_STOP = 0,
};

// PSNs use the low 24 bits. Exchange the layout and update protocol in
// the spare high byte and strip it before giving the PSN to libibverbs.
// The original one-sided RS(4,2) connection keeps its all-zero tag.
inline constexpr uint32_t kPsnMask = 0x00ffffffu;
inline uint32_t protocol_tag(const Configure &config) {
  constexpr uint32_t geometry = ec_geometry::kDefault
      ? 0 : (ec_geometry::kData << 4) | ec_geometry::kParity;
  const bool two_phase = config.ft_incremental_update &&
                         !config.ft_incremental_one_sided;
  return (geometry | (two_phase ? 0x80u : 0u)) << 24;
}

inline bool matching_protocol(uint32_t remote_psn, const Configure &config) {
  return (remote_psn & ~kPsnMask) == protocol_tag(config);
}

struct __attribute__((packed)) ClientConnectionInfo {
  size_t server_buffer_size;  // in byte
  uint32_t psn;               // Packet Sequence Number
  uint16_t lid;               // Local IDentifier
  uint16_t qp_count;          // QP Count
  uint8_t max_rd_atomic;      // max_rd_atomic & max_dest_rd_atomic
  int mtu;                    // ibv_mtu
  uint32_t qpn[0];            // QP Numbers
};

static_assert(offsetof(ClientConnectionInfo, qpn) ==
              sizeof(ClientConnectionInfo));

struct __attribute__((packed)) ServerConnectionInfo {
  uint32_t psn;       // Packet Sequence Number
  uint16_t lid;       // Local IDentifier
  uint16_t qp_count;  // QP Count
  uint32_t rkey;
  uint64_t addr;
  uint32_t qpn[0];  // QP Numbers
};

static_assert(offsetof(ServerConnectionInfo, qpn) ==
              sizeof(ServerConnectionInfo));

struct __attribute__((packed)) ServerPeerConnectionInfo {
  uint32_t psn;
  uint16_t lid;
  uint16_t endpoint_idx;
  uint16_t qp_count;
  uint32_t qpn[0];
};

static_assert(offsetof(ServerPeerConnectionInfo, qpn) ==
              sizeof(ServerPeerConnectionInfo));

// use RAII to manage resources
struct Context {
  ibv_context *context;
  uint32_t max_sge = 0;

  Context(const Configure &config) {
    int num_devices;
    ibv_device **dev_list = ibv_get_device_list(&num_devices);
    ASSERT(dev_list && num_devices > 0);

    ibv_device *device = nullptr;

    // 1. Try configured device name first
    if (!config.ib_device_name.empty()) {
      for (int i = 0; i < num_devices; ++i) {
        if (config.ib_device_name == ibv_get_device_name(dev_list[i])) {
          device = dev_list[i];
          break;
        }
      }
    }

    // 2. Auto-detect: find the first device with an ACTIVE port
    if (!device) {
      for (int i = 0; i < num_devices; ++i) {
        ibv_context *tmp_ctx = ibv_open_device(dev_list[i]);
        if (!tmp_ctx) continue;
        ibv_port_attr port_attr;
        if (ibv_query_port(tmp_ctx, config.ib_port, &port_attr) == 0 &&
            port_attr.state == IBV_PORT_ACTIVE) {
          device = dev_list[i];
          ibv_close_device(tmp_ctx);
          break;
        }
        ibv_close_device(tmp_ctx);
      }
    }

    if (!device) {
      std::cerr << "Error: No ACTIVE RDMA device found" << std::endl;
      std::abort();
    }

    // open device
    context = ibv_open_device(device);
    std::cout << "INFO: RDMA context initialized using device: "
              << ibv_get_device_name(device) << std::endl;
    ibv_free_device_list(dev_list);
    ASSERT(context);
    ibv_device_attr limits{};
    CHECK_ERR(ibv_query_device(context, &limits));
    ASSERT(limits.max_sge > 0);
    max_sge = static_cast<uint32_t>(limits.max_sge);
    if (config.qp_max_send_sge > max_sge || config.qp_max_recv_sge > max_sge)
      std::cout << "INFO: capping QP scatter/gather entries at device limit "
                << max_sge << std::endl;
  }

  Context(const Context &) = delete;
  Context(Context &&) = delete;

  ~Context() { CHECK_ERR(ibv_close_device(context)); }
};

struct ProtectionDomain {
  ibv_pd *protection_domain;

  explicit ProtectionDomain(Context &ctx) {
    protection_domain = ibv_alloc_pd(ctx.context);
    ASSERT(protection_domain);
  }

  ProtectionDomain(const ProtectionDomain &) = delete;
  ProtectionDomain(ProtectionDomain &&) = delete;

  ~ProtectionDomain() { CHECK_ERR(ibv_dealloc_pd(protection_domain)); }
};

struct MemoryRegion {
  ibv_mr *memory_region;

  MemoryRegion(ProtectionDomain &pd, void *buffer, size_t buffer_size) {
    int access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                       IBV_ACCESS_REMOTE_WRITE;
    ASSERT(buffer != nullptr);
    memory_region =
        ibv_reg_mr(pd.protection_domain, buffer, buffer_size, access_flags);
    ASSERT(memory_region);
  }

  MemoryRegion(const MemoryRegion &) = delete;
  MemoryRegion(MemoryRegion &&other) {
    memory_region = other.memory_region;
    other.memory_region = nullptr;
  }

  ~MemoryRegion() {
    if (memory_region != nullptr) {
      CHECK_ERR(ibv_dereg_mr(memory_region));
    }
  }
};

struct CompleteChannel {
  ibv_comp_channel *channel;
  CompleteChannel(const CompleteChannel &) = delete;
  CompleteChannel(CompleteChannel &&) = delete;

  CompleteChannel(Context &ctx) {
    channel = ibv_create_comp_channel(ctx.context);
    ASSERT(channel != nullptr);
  }
  ~CompleteChannel() { CHECK_ERR(ibv_destroy_comp_channel(channel)); }

  void wait_cq_event() {
    ibv_cq *ev_cq;
    void *ev_ctx;
    CHECK_ERR(ibv_get_cq_event(channel, &ev_cq, &ev_ctx));
    ibv_ack_cq_events(ev_cq, 1);
  }
};

struct CompleteQueue {
  ibv_cq *complete_queue;

  CompleteQueue(const CompleteQueue &) = delete;
  CompleteQueue(CompleteQueue &&) = delete;

  CompleteQueue(Context &ctx, const Configure &config) {
    complete_queue =
        ibv_create_cq(ctx.context, config.cq_entries, nullptr, nullptr, 0);
    ASSERT(complete_queue);
  }

  CompleteQueue(Context &ctx, const Configure &config,
                const CompleteChannel &channel) {
    complete_queue = ibv_create_cq(ctx.context, config.cq_entries, nullptr,
                                   channel.channel, 0);
    ASSERT(complete_queue);
  }

  ~CompleteQueue() { CHECK_ERR(ibv_destroy_cq(complete_queue)); }

  void req_notify(bool solicited_only) {
    CHECK_ERR(ibv_req_notify_cq(complete_queue, solicited_only));
  }
};

struct QueuePair {
  ibv_qp *queue_pair;

  QueuePair() = default;

  QueuePair(Context &ctx, CompleteQueue &cq, ProtectionDomain &pd,
            const Configure &config) {
    init(ctx, cq, pd, config);
  }

  QueuePair(Context &ctx, CompleteQueue &send_cq, CompleteQueue &recv_cq,
            ProtectionDomain &pd, const Configure &config) {
    init(ctx, send_cq, recv_cq, pd, config);
  }

  QueuePair(const QueuePair &) = delete;
  QueuePair(QueuePair &&other) {
    queue_pair = other.queue_pair;
    other.queue_pair = nullptr;
  }

  ~QueuePair() {
    if (queue_pair != nullptr) {
      CHECK_ERR(ibv_destroy_qp(queue_pair));
    }
  }

  void init(Context &ctx, CompleteQueue &cq, ProtectionDomain &pd,
            const Configure &config) {
    init(ctx, cq, cq, pd, config);
  }

  void init(Context &ctx, CompleteQueue &send_cq, CompleteQueue &recv_cq,
            ProtectionDomain &pd, const Configure &config) {
    ibv_qp_cap qp_cap = {
        .max_send_wr = config.qp_send_cap,
        .max_recv_wr = config.qp_recv_cap,
        .max_send_sge = std::min(config.qp_max_send_sge, ctx.max_sge),
        .max_recv_sge = std::min(config.qp_max_recv_sge, ctx.max_sge),
        .max_inline_data = 0,
    };
    ibv_qp_init_attr qp_init_attr = {
        .qp_context = ctx.context,
        .send_cq = send_cq.complete_queue,
        .recv_cq = recv_cq.complete_queue,
        .srq = nullptr,
        .cap = qp_cap,
        .qp_type = IBV_QPT_RC,
        .sq_sig_all = 0,  // will NOT submit work completion for all requests
    };
    queue_pair = ibv_create_qp(pd.protection_domain, &qp_init_attr);
    if (!queue_pair) {
      std::perror("ibv_create_qp");
      ERROR("failed to create RDMA queue pair");
    }
    int attr_mask =
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    ibv_qp_attr qp_attr = {
        .qp_state = IBV_QPS_INIT,
        .qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                           IBV_ACCESS_REMOTE_ATOMIC,
        .pkey_index = 0,
        .port_num = config.ib_port,
    };
    CHECK_ERR(ibv_modify_qp(queue_pair, &qp_attr, attr_mask));
  }

  void ready_to_recv(uint16_t lid, uint32_t psn, uint32_t qpn,
                     const Configure &config) {
    int attr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                    IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                    IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    ibv_ah_attr ah_attr = {
        .dlid = lid,
        .sl = 0,  // service level
        .src_path_bits = 0,
        .is_global = 0,
        .port_num = config.ib_port,
    };
    ibv_qp_attr qp_attr = {
        .qp_state = IBV_QPS_RTR,
        .path_mtu = static_cast<ibv_mtu>(config.qp_mtu),
        .rq_psn = psn,
        .dest_qp_num = qpn,
        .ah_attr = ah_attr,
        .max_dest_rd_atomic = config.qp_max_rd_atomic,
        .min_rnr_timer = config.qp_min_rnr_timer,
    };
    CHECK_ERR(ibv_modify_qp(queue_pair, &qp_attr, attr_mask));
  }

  void ready_to_send(uint32_t psn, const Configure &config) {
    int attr_mask = IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                    IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                    IBV_QP_MAX_QP_RD_ATOMIC;
    ibv_qp_attr qp_attr = {
        .qp_state = IBV_QPS_RTS,
        .sq_psn = psn,
        .max_rd_atomic = config.qp_max_rd_atomic,
        .timeout = config.qp_timeout,
        .retry_cnt = config.qp_retry_cnt,
        .rnr_retry = config.qp_rnr_retry,
    };
    CHECK_ERR(ibv_modify_qp(queue_pair, &qp_attr, attr_mask));
    // Startup-only, opt-in evidence for failure experiments. Never change
    // timeout/retry policy while measuring a recovery curve.
    const char *diagnostics = std::getenv("FARLIB_RDMA_QP_DIAGNOSTICS");
    if (diagnostics && std::strcmp(diagnostics, "1") == 0) {
      ibv_qp_attr actual{};
      ibv_qp_init_attr initial{};
      CHECK_ERR(ibv_query_qp(queue_pair, &actual,
                             IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                 IBV_QP_RNR_RETRY | IBV_QP_MIN_RNR_TIMER,
                             &initial));
      std::fprintf(
          stderr,
          "rdma_qp_diagnostic qpn=%u requested_timeout=%u actual_timeout=%u requested_retry=%u actual_retry=%u actual_rnr_retry=%u actual_min_rnr_timer=%u\n",
          queue_pair->qp_num, unsigned(config.qp_timeout),
          unsigned(actual.timeout), unsigned(config.qp_retry_cnt),
          unsigned(actual.retry_cnt), unsigned(actual.rnr_retry),
          unsigned(actual.min_rnr_timer));
    }
  }
};

}  // namespace rdma

}  // namespace starfish
