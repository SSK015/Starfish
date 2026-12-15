/**
 * RDMA Configuration
 */
#pragma once

#include <infiniband/verbs.h>

#include <arpa/inet.h>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "lib/debug.hpp"

namespace starfish {

// Basic parameters, not configurable
constexpr size_t PAGE_SIZE = 4096;

namespace rdma {

namespace detail {

template <typename T>
bool read_config_value(std::istream &input, T &value) {
  return static_cast<bool>(input >> value);
}

// uint8_t is commonly an unsigned char, so operator>> would consume one
// character instead of a decimal value. Validate the token and range first.
inline bool read_config_value(std::istream &input, uint8_t &value) {
  std::string token;
  if (!(input >> token)) return false;
  for (const char character : token) {
    if (character < '0' || character > '9') {
      input.setstate(std::ios::failbit);
      return false;
    }
  }
  unsigned int parsed = 0;
  const char *first = token.data();
  const char *last = first + token.size();
  const auto result = std::from_chars(first, last, parsed, 10);
  if (result.ec != std::errc{} || result.ptr != last ||
      parsed > static_cast<unsigned int>(std::numeric_limits<uint8_t>::max())) {
    input.setstate(std::ios::failbit);
    return false;
  }
  value = static_cast<uint8_t>(parsed);
  return true;
}


inline bool read_config_value(std::istream &input,
                              std::vector<size_t> &value) {
  std::string token;
  if (!(input >> token)) return false;
  value.clear();
  if (token == "-" || token == "none") return true;
  size_t begin = 0;
  while (begin < token.size()) {
    const size_t comma = token.find(',', begin);
    const size_t end = comma == std::string::npos ? token.size() : comma;
    if (end == begin) {
      input.setstate(std::ios::failbit);
      return false;
    }
    size_t parsed = 0;
    const auto result =
        std::from_chars(token.data() + begin, token.data() + end, parsed, 10);
    if (result.ec != std::errc{} || result.ptr != token.data() + end) {
      input.setstate(std::ios::failbit);
      return false;
    }
    value.push_back(parsed);
    if (comma == std::string::npos) return true;
    begin = comma + 1;
  }
  input.setstate(std::ios::failbit);
  return false;
}

}  // namespace detail

struct Configure {
#define CONFIG(TYPE, VAR, DEFAULT) TYPE VAR = DEFAULT;
#include "transport/rdma/config.def"
#undef CONFIG
  static constexpr uint8_t MODE_ENABLE_CACHE = 0x01;
  static constexpr uint8_t MODE_ENABLE_UTHREAD = 0x02;

  // Derived values
  size_t remote_total = 0;  // server_count * server_buffer_size

  bool selective_backup_requested() const {
    return exclusive_cache && enable_selective_backup &&
           (remote_backup_budget_bytes != 0 || remote_backup_budget_pct != 0);
  }

  // Parsed endpoint addresses (populated after from_file)
  std::vector<std::string> server_addr_list;
  std::vector<std::string> server_port_list;

  // Mapping type enum
  enum MappingType { MAPPING_RANGE, MAPPING_STRIPE };
  MappingType mapping_type = MAPPING_RANGE;

  // Configured write method. behavior_group selects the size-class EC path
  // independently; is_ec_batch_mode() includes both forms of batched EC.
  enum FaultToleranceMethod { FT_NONE, FT_SPONGE, FT_EC_BATCH };
  FaultToleranceMethod ft_method_type = FT_NONE;

  // Endpoints one ec_batch group needs: 4 data + 2 parity segments, each on
  // its own endpoint.  Kept next to the enum because is_ec_batch_mode()'s
  // server_count check is derived from it.
  static constexpr size_t ft_ec_batch_endpoint_count = 6;
  // A configured standby needs one additional endpoint beyond the six
  // endpoints occupied by a group.  The standby remains connected and
  // registered, but allocation excludes it until a failure is reported.
  static constexpr size_t ft_ec_batch_standby_server_count =
      ft_ec_batch_endpoint_count + 1;

  // Canonical EC shard size.  This must stay equal to the library's region
  // size; ft/ec/small_object_stripe.hpp static_asserts that it matches
  // ::starfish::allocator::RegionSize, so the two cannot drift apart.
  static constexpr size_t ft_ec_shard_size_bytes = 256 * 1024;
  static constexpr size_t behavior_group_max_whole_object_bytes = 4096;

  // Derived profiling flags
  bool profiling_enabled = false;
  bool profiling_object_access_enabled = false;
  bool profiling_dereference_enabled = false;

  void from_file(const char *filename) {
    std::ifstream ifs(filename);
    if (!ifs.is_open()) {
      std::cerr << "Error: can not open configuration file: " << filename
                << std::endl;
      std::abort();
    }
    std::string name;
    while (ifs >> name) {
      if (name.size() > 0 && name[0] == '#') {
        while (true) {
          int ch = ifs.get();
          if (ch == '\n' || ch == EOF) break;
        }
        continue;
      }
      if (name == "include") {
        std::string include_filename;
        if (!(ifs >> include_filename)) {
          std::cerr << "Error: 'include' directive requires a filename"
                    << std::endl;
          std::abort();
        }
        // Handle relative paths for include
        std::string full_include_path = include_filename;
        if (include_filename[0] != '/') {
          std::string dir = "";
          std::string s_filename = filename;
          size_t last_slash = s_filename.find_last_of('/');
          if (last_slash != std::string::npos) {
            dir = s_filename.substr(0, last_slash + 1);
          }
          full_include_path = dir + include_filename;
        }
        from_file(full_include_path.c_str());
        continue;
      }
#define CONFIG(TYPE, VAR, DEFAULT)                                      \
    if (name == #VAR) {                                                 \
        if (!detail::read_config_value(ifs, this->VAR)) {               \
            std::cerr << "Error when reading configuration of " << name \
                      << ". Expected type is " << #TYPE << std::endl;   \
            std::abort();                                               \
        }                                                               \
        continue;                                                       \
    }
#include "transport/rdma/config.def"
#undef CONFIG
      std::cerr << "Unknown configuration name: " << name
                << " in file: " << filename << std::endl;
      std::abort();
    }

    // Post-processing for multi-endpoint configuration
    post_process_config();
    if (ft_incremental_one_sided && !ft_incremental_update) {
      config_error("ft_incremental_one_sided requires ft_incremental_update=1");
    }
  }

  void post_process_config() {
    if (ft_reclaim_dead_ratio_bp > 10000)
      config_error("ft_reclaim_dead_ratio_bp must be in [0,10000]");
    if (profiling_method == "fine-grained") {
      profiling_method = "fine_grained";
    } else if (profiling_method == "coarse-grained" ||
               profiling_method == "coars-grained" ||
               profiling_method == "coars_grained") {
      profiling_method = "coarse_grained";
    }
    if (reference_heat_split_mode == "access-weighted" ||
        reference_heat_split_mode == "weighted" ||
        reference_heat_split_mode == "ema_weighted") {
      reference_heat_split_mode = "access_weighted";
    } else if (reference_heat_split_mode == "object-count" ||
               reference_heat_split_mode == "count") {
      reference_heat_split_mode = "object_count";
    }
    // Calculate remote_total first - now server_buffer_size means per-server capacity
    // Only do this once to avoid repeated division if called multiple times
    // Align server_buffer_size to RegionSize (512KB)
    const size_t RegionSize = 512 * 1024;
    if (server_buffer_size >
        std::numeric_limits<size_t>::max() - (RegionSize - 1)) {
      config_error("server_buffer_size overflows while aligning to RegionSize");
    }
    server_buffer_size =
        (server_buffer_size + RegionSize - 1) / RegionSize * RegionSize;

    constexpr uint64_t kRemoteSpanLimit = uint64_t{1} << 47;
    const uint64_t per_server_bytes =
        static_cast<uint64_t>(server_buffer_size);
    const uint64_t span_servers =
        server_count > 0 ? static_cast<uint64_t>(server_count) : 1;
    if (temporary_replication_configured() &&
        (per_server_bytes >= kRemoteSpanLimit ||
         (per_server_bytes != 0 &&
          span_servers > (kRemoteSpanLimit - 1) / per_server_bytes))) {
      config_error("temporary replication requires remote span < 2^47 bytes");
    }
    if (server_count > 0) {
      const size_t endpoint_count = static_cast<size_t>(server_count);
      if (server_buffer_size >
          std::numeric_limits<size_t>::max() / endpoint_count) {
        config_error("remote_total overflows size_t");
      }
      remote_total = server_buffer_size * endpoint_count;
    } else {
      remote_total = server_buffer_size;
    }

    // Parse server addresses and ports
    if (server_count > 1) {
      // Multi-endpoint mode: require server_addrs and server_ports
      if (server_addrs.empty() || server_ports.empty()) {
        std::cerr
            << "Error: server_count > 1 requires server_addrs and server_ports"
            << std::endl;
        std::abort();
      }
      server_addr_list = parse_string_list(server_addrs);
      server_port_list = parse_string_list(server_ports);
      if (server_addr_list.size() != static_cast<size_t>(server_count) ||
          server_port_list.size() != static_cast<size_t>(server_count)) {
        std::cerr
            << "Error: server_addrs/server_ports count must match server_count"
            << std::endl;
        std::abort();
      }

      // Allow SERVER_PORT env to override: find matching port in the list
      const char *env_port = std::getenv("SERVER_PORT");
      if (env_port != nullptr) {
        bool found = false;
        for (size_t i = 0; i < server_port_list.size(); i++) {
          if (server_port_list[i] == env_port) {
            // Save the matching address before clearing
            std::string matching_addr = server_addr_list[i];
            // Use only this port for this server instance
            server_port_list.clear();
            server_port_list.push_back(env_port);
            server_addr_list.clear();
            server_addr_list.push_back(matching_addr);
            // Also update the singular server_addr for backward compatibility
            server_addr = matching_addr;
            server_port = env_port;
            server_count = 1;
            found = true;
            break;
          }
        }
        if (!found) {
          std::cerr << "Error: SERVER_PORT=" << env_port
                    << " not found in server_ports=" << server_ports
                    << std::endl;
          std::abort();
        }
      }
    } else {
      // Backward compatible: use single server_addr/server_port
      server_addr_list = {server_addr};
      server_port_list = {server_port};
    }

    // Parse mapping type
    if (remote_mapping == "stripe") {
      mapping_type = MAPPING_STRIPE;
    } else {
      mapping_type = MAPPING_RANGE;  // default
    }

    // Parse ft_method: none | sponge | ec_batch.  Anything else is a hard
    // error; the supported-method and parameter checks live in
    // self_check().
    if (ft_method == "none" || ft_method.empty()) {
      ft_method_type = FT_NONE;
    } else if (ft_method == "sponge") {
      ft_method_type = FT_SPONGE;
    } else if (ft_method == "ec_batch") {
      ft_method_type = FT_EC_BATCH;
    } else {
      config_error(
          std::string(
              "ft_method must be one of none, sponge, ec_batch (got \"") +
          ft_method + "\")");
    }

    if (selective_backup_requested() && remote_backup_budget_bytes == 0 &&
        remote_backup_budget_pct > 100) {
      config_error("remote_backup_budget_pct must be <= 100");
    }

    profiling_enabled = profiling_method != "disabled";
    profiling_object_access_enabled = profiling_method == "coarse_grained";
    profiling_dereference_enabled = profiling_method == "fine_grained";
  }

  // Report a configuration error and stop immediately, without a core dump.
  // (The pre-existing checks below use std::abort(); the new ft_* checks use
  // this helper so that an invalid run fails fast with a clear message and a
  // normal non-zero exit status.)
  [[noreturn]] static void config_error(const std::string &message) {
    std::cerr << "Error: " << message << std::endl;
    std::cerr.flush();
    std::exit(2);
  }

  void validate_temporary_replication_config() const {
    if (!temporary_replication_configured()) return;
    if (!temporary_replication_enabled()) {
      config_error(
          "temporary replication requires both replica memory and bandwidth budgets");
    }
    if (!behavior_group || ft_incremental_one_sided)
      config_error("temporary replication requires behavior_group=1 and "
                   "fresh EC or two-phase updates");
    if (!ft_replica_message_budget_per_sec)
      config_error("temporary replication requires a positive message budget");
    if (server_count < 1 ||
        ft_replica_failure_domains.size() !=
            static_cast<size_t>(server_count)) {
      config_error(
          "ft_replica_failure_domains must map every configured endpoint");
    }
    for (size_t i = 0; i < ft_replica_failure_domains.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (ft_replica_failure_domains[i] ==
            ft_replica_failure_domains[j]) {
          config_error(
              "ft_replica_failure_domains must contain unique domain IDs");
        }
      }
    }

    const size_t endpoint_count = static_cast<size_t>(server_count);
    const size_t standby_count = ft_standby_endpoint < 0 ? 0 :
        (ft_background_rebuild && ft_background_rebuild_failures == 2 ? 2 : 1);
    if (endpoint_count < standby_count ||
        endpoint_count - standby_count < ft_ec_batch_endpoint_count) {
      config_error(
          "temporary replication requires at least six active failure domains");
    }
    if (server_addr_list.size() != endpoint_count) {
      config_error(
          "temporary replication requires explicit per-endpoint failure-domain mapping");
    }
    // The explicit map is authoritative for hostnames; duplicate IPv4
    // literals can never be assigned separate failure domains.
    for (size_t i = 0; i < server_addr_list.size(); ++i) {
      in_addr ipv4_i{};
      const bool is_ipv4_i =
          inet_pton(AF_INET, server_addr_list[i].c_str(), &ipv4_i) == 1;
      for (size_t j = 0; j < i; ++j) {
        if (server_addr_list[i] == server_addr_list[j]) {
          config_error(
              "duplicate server address cannot be a separate failure domain");
        }
        if (!is_ipv4_i) continue;
        in_addr ipv4_j{};
        if (inet_pton(AF_INET, server_addr_list[j].c_str(), &ipv4_j) == 1 &&
            ipv4_i.s_addr == ipv4_j.s_addr) {
          config_error(
              "duplicate server IPv4 address cannot be a separate failure domain");
        }
      }
    }
  }

  bool ft_enabled() const {
    return behavior_group || ft_method_type != FT_NONE;
  }

  // ft_method=ec_batch: the batched four-object group write path (staging +
  // local RS(4,2) encode + six single-sided writes).  Every ec_batch-only
  // code path must be guarded by this predicate so that ft_method=none (and
  // sponge) keep their behaviour unchanged.
  bool is_ec_batch_mode() const {
    return behavior_group || ft_method_type == FT_EC_BATCH;
  }

  bool temporary_replication_enabled() const {
    return ft_replica_memory_budget_bytes != 0 &&
           ft_replica_bandwidth_budget_bytes_per_sec != 0;
  }

  bool temporary_replication_configured() const {
    return ft_replica_memory_budget_bytes != 0 ||
           ft_replica_bandwidth_budget_bytes_per_sec != 0 ||
           !ft_replica_failure_domains.empty();
  }
  bool supports_partition_recipes() const {
    return exclusive_cache && is_ec_batch_mode();
  }

  void require_partition_recipe_support() const {
    if (!supports_partition_recipes())
      throw std::invalid_argument(
          "partition recipes require exclusive_cache=1 and EC-batch mode");
  }

  // ft_method=sponge only: the sponge commit path (control CQ ACKs) is the
  // only user of check_sponge_ack_cq_ft(); ec_batch never commits through it,
  // so polling must stay off for ec_batch and none.
  bool is_sponge_mode() const {
    return !behavior_group && ft_method_type == FT_SPONGE;
  }

  // True for objects that the EC stripe layout takes over.
  bool ft_small_object(size_t size) const {
    if (behavior_group) return size <= behavior_group_max_whole_object_bytes;
    return ft_enabled() && size < ft_small_object_cutoff;
  }

  bool ec_object_uses_split(size_t size) const {
    if (behavior_group) return size > behavior_group_max_whole_object_bytes;
    return size > behavior_group_max_whole_object_bytes ||
           !ft_small_object(size);
  }

  std::vector<std::string> parse_string_list(const std::string &s) {
    std::vector<std::string> result;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
      // Trim whitespace
      size_t start = item.find_first_not_of(" \t");
      size_t end = item.find_last_not_of(" \t");
      if (start != std::string::npos) {
        result.push_back(item.substr(start, end - start + 1));
      }
    }
    return result;
  }

  // Get endpoint address and port by index
  std::pair<std::string, std::string> get_endpoint(size_t idx) const {
    if (idx >= server_addr_list.size()) {
      std::cerr << "Error: endpoint index out of range" << std::endl;
      std::abort();
    }
    return {server_addr_list[idx], server_port_list[idx]};
  }

  // Mapping functions: remote_addr -> (endpoint_idx, offset)
  // Range mapping: endpoint = addr / server_buffer_size, offset = addr % server_buffer_size
  std::pair<size_t, size_t> map_range(uint64_t remote_addr) const {
    size_t endpoint = remote_addr / server_buffer_size;
    size_t offset = remote_addr % server_buffer_size;
    return {endpoint, offset};
  }

  // Stripe mapping: stripe = addr / stripe_size, endpoint = stripe % server_count
  // offset = (stripe / server_count) * stripe_size + (addr % stripe_size)
  std::pair<size_t, size_t> map_stripe(uint64_t remote_addr) const {
    if (stripe_size_bytes == 0) {
      std::cerr << "Error: stripe_size_bytes must be set for stripe mapping"
                << std::endl;
      std::abort();
    }
    uint64_t stripe = remote_addr / stripe_size_bytes;
    size_t endpoint = stripe % server_count;
    uint64_t stripe_idx = stripe / server_count;
    size_t offset =
        stripe_idx * stripe_size_bytes + (remote_addr % stripe_size_bytes);
    return {endpoint, offset};
  }

  // Main mapping function based on configured mapping type
  std::pair<size_t, size_t> map_remote_addr(uint64_t remote_addr) const {
    if (mapping_type == MAPPING_STRIPE) {
      return map_stripe(remote_addr);
    }
    return map_range(remote_addr);
  }

  // Validate mapping invariants
  bool validate_mapping(uint64_t remote_addr, size_t size) const {
    auto [endpoint, offset] = map_remote_addr(remote_addr);
    // I1: endpoint < server_count
    if (endpoint >= static_cast<size_t>(server_count)) {
      return false;
    }
    // I2: offset + size <= server_buffer_size
    if (offset + size > server_buffer_size) {
      return false;
    }
    return true;
  }

  void self_check() {
    post_process_config();
    if (ft_incremental_update && (!behavior_group || !exclusive_cache ||
                                  qp_recv_cap < 64 || qp_send_cap < 64)) {
      config_error(
          "ft_incremental_update requires behavior_group=1, exclusive_cache=1 and QP send/recv capacities>=64");
    }
    if (behavior_group && ft_method_type == FT_SPONGE) {
      config_error(
          "behavior_group cannot be combined with legacy ft_method=sponge");
    }
    // ASSERT(cq_entries >= max_thread_cnt * qp_count * qp_send_cap);
    // ASSERT(server_buffer_size >= client_buffer_size);
    std::cout << "cq_entries " << cq_entries << std::endl;
    ASSERT(PAGE_SIZE <= this->server_buffer_size);
    ASSERT(this->check_cq_batch_size <= this->cq_entries);

    // Validate server_count
    if (server_count < 1) {
      std::cerr << "Error: server_count must be >= 1" << std::endl;
      std::abort();
    }
    if (mark_thread_cnt > evacuate_thread_cnt) {
      std::cerr << "Error: mark_thread_cnt must be <= evacuate_thread_cnt"
                << std::endl;
      std::abort();
    }
    if (optimized_evacuator &&
        (mark_thread_cnt == 0 || mark_thread_cnt >= evacuate_thread_cnt)) {
      std::cerr
          << "Error: optimized_evacuator requires 0 < mark_thread_cnt < evacuate_thread_cnt"
          << std::endl;
      std::abort();
    }
    if (hybrid_profile_local_fast_path_sample_shift > 20) {
      std::cerr
          << "Error: hybrid_profile_local_fast_path_sample_shift must be <= 20"
          << std::endl;
      std::abort();
    }
    if (profiling_method != "disabled" && profiling_method != "fine_grained" &&
        profiling_method != "coarse_grained") {
      std::cerr
          << "Error: profiling_method must be one of disabled, fine_grained, coarse_grained"
          << std::endl;
      std::abort();
    }
    if (reference_heat_split_mode != "object_count" &&
        reference_heat_split_mode != "access_weighted") {
      std::cerr
          << "Error: reference_heat_split_mode must be one of object_count, access_weighted"
          << std::endl;
      std::abort();
    }
    if (hybrid_profile_frequency_ema_shift == 0 ||
        hybrid_profile_frequency_ema_shift > 31) {
      std::cerr
          << "Error: hybrid_profile_frequency_ema_shift must be in [1, 31]"
          << std::endl;
      std::abort();
    }
    if (hybrid_profile_frequency_ema_mark_interval == 0) {
      std::cerr
          << "Error: hybrid_profile_frequency_ema_mark_interval must be >= 1"
          << std::endl;
      std::abort();
    }
    if (full_population_frequency_scan_period_ms == 0) {
      std::cerr
          << "Error: full_population_frequency_scan_period_ms must be >= 1"
          << std::endl;
      std::abort();
    }

    // Fault-tolerance / EC layout validation.  Everything below only runs
    // when ft_method != none, so the default path is untouched.
    if (ft_background_rebuild &&
        (!is_ec_batch_mode() || !exclusive_cache || !enable_eager_evict ||
         ft_standby_endpoint < 0 || ft_rebuild_bandwidth_mbps == 0 ||
         ft_rebuild_bandwidth_mbps > 1000000)) {
      config_error(
          "ft_background_rebuild requires exclusive ec_batch, "
          "eager eviction, a standby, and bandwidth in 1..1000000 MB/s");
    }
    if (ft_background_rebuild) {
      if (ft_background_rebuild_failures < 1 ||
          ft_background_rebuild_failures > 2)
        config_error("ft_background_rebuild_failures must be 1 or 2");
      if (ft_background_rebuild_failures == 2 &&
          (server_count < 8 || server_count > 64))
        config_error(
            "dual background rebuild requires 8..64 endpoints (at least six survivors)");
      const char *pool = std::getenv("FARLIB_SEPARATE_BACKGROUND_CLUSTER");
      if (!pool || std::string(pool) != "1")
        config_error(
            "ft_background_rebuild requires FARLIB_SEPARATE_BACKGROUND_CLUSTER=1");
    }
    if (ft_enabled()) {
      const size_t ec_shard_count = ft_ec_data_shards + ft_ec_parity_shards;
      if (ft_standby_endpoint < -1) {
        config_error(
            "ft_standby_endpoint must be -1 (disabled) or a "
            "non-negative endpoint index, got " +
            std::to_string(ft_standby_endpoint));
      }
      if (!exclusive_cache) {
        config_error("ft_method=" + ft_method + " requires exclusive_cache=1");
      }

      // ec_batch needs one endpoint per segment: the four data and two
      // parity segments of a group are written to six *distinct*
      // endpoints.  Checked before the generic per-shard check so an
      // ec_batch run reports its own requirement, not a stripe one.
      if (is_ec_batch_mode() &&
          server_count < static_cast<int>(ft_ec_batch_endpoint_count)) {
        config_error("ft_method=" + ft_method + " requires server_count >= " +
                     std::to_string(ft_ec_batch_endpoint_count) +
                     " (the 4 data + 2 parity segments of one group must land "
                     "on 6 distinct endpoints), got " +
                     std::to_string(server_count));
      }
      if (server_count < static_cast<int>(ec_shard_count)) {
        config_error("ft_method=" + ft_method + " requires server_count >= " +
                     std::to_string(ec_shard_count) +
                     " (one memory server per EC shard), got " +
                     std::to_string(server_count));
      }
      // The standby is an ordinary configured/connected endpoint.  It
      // only changes allocation placement for ec_batch, where one
      // additional endpoint is required beyond the six group slots.
      // Keep ft_method=none (and the existing sponge/no-standby path)
      // byte-for-byte compatible when the option is left at -1.
      if (is_ec_batch_mode() && ft_standby_endpoint >= 0) {
        if (server_count < static_cast<int>(ft_ec_batch_standby_server_count)) {
          config_error("ft_method=" + ft_method +
                       " with ft_standby_endpoint requires server_count >= " +
                       std::to_string(ft_ec_batch_standby_server_count) +
                       " (six active endpoints plus one standby), got " +
                       std::to_string(server_count));
        }
        if (ft_standby_endpoint >= server_count) {
          config_error(
              "ft_standby_endpoint must be in [0, server_count), got " +
              std::to_string(ft_standby_endpoint) +
              " for server_count=" + std::to_string(server_count));
        }
      }
      if (ft_ec_data_shards != 4 || ft_ec_parity_shards != 2) {
        config_error("ft_method=" + ft_method +
                     " supports only a 4+2 EC layout, got " +
                     std::to_string(ft_ec_data_shards) + "+" +
                     std::to_string(ft_ec_parity_shards));
      }
      if (ft_small_object_cutoff == 0) {
        config_error("ft_small_object_cutoff must be > 0");
      }
      if (ft_small_stripe_shard_size_bytes != ft_ec_shard_size_bytes) {
        config_error(
            "ft_small_stripe_shard_size_bytes must equal the region "
            "size (" +
            std::to_string(ft_ec_shard_size_bytes) + "), got " +
            std::to_string(ft_small_stripe_shard_size_bytes));
      }
      if (behavior_group) {
        std::cout << "behavior_group enabled=1 classes=6"
                     " small=whole_size_class max_whole_bytes=4096"
                     " large=split4 codec=isa-l layout=4+2"
                     " incremental_server_parity="
                  << (ft_incremental_update && !ft_incremental_one_sided)
                  << " incremental_worker_rmw=" << ft_incremental_one_sided
                  << std::endl;
      }
    }

    validate_temporary_replication_config();

    // Validate remote_total
    if (remote_total == 0) {
      std::cerr << "Error: remote_total not computed" << std::endl;
      std::abort();
    }

    // Validate stripe_size for stripe mapping
    if (mapping_type == MAPPING_STRIPE && stripe_size_bytes == 0) {
      std::cerr << "Error: stripe_size_bytes must be set for stripe mapping"
                << std::endl;
      std::abort();
    }

    // Print mapping info
    std::cout << "server_count: " << server_count << std::endl;
    std::cout << "server_buffer_size: " << server_buffer_size << std::endl;
    std::cout << "remote_total: " << remote_total << std::endl;
    std::cout << "remote_mapping: "
              << (mapping_type == MAPPING_RANGE ? "range" : "stripe")
              << std::endl;
    std::cout << "ft_method: " << (ft_method.empty() ? "none" : ft_method)
              << std::endl;
    std::cout << "behavior_group: " << behavior_group
              << " effective_ec=" << is_ec_batch_mode() << std::endl;
    std::cout << "ft_incremental_update: " << ft_incremental_update
              << " protocol="
              << (ft_incremental_one_sided ? "one-sided-rmw" : "prepare-commit")
              << " reclaim_dead_ratio_bp=" << ft_reclaim_dead_ratio_bp
              << " dead_slot_only=1" << std::endl;
    std::cout << "ft_incremental_one_sided: " << ft_incremental_one_sided
              << " worker_private=1" << std::endl;
    if (temporary_replication_enabled()) {
      std::cout << "temporary_replication: "
                << temporary_replication_enabled()
                << " memory_budget_bytes=" << ft_replica_memory_budget_bytes
                << " bandwidth_budget_bytes_per_sec="
                << ft_replica_bandwidth_budget_bytes_per_sec
                << " message_budget_per_sec=" << ft_replica_message_budget_per_sec
                << " failure_domains=";
      for (size_t i = 0; i < ft_replica_failure_domains.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << ft_replica_failure_domains[i];
      }
      std::cout << std::endl;
    }
  }

  // Fast mapping self-check for verification
  void verify_mapping() const {
    std::cout << "=== Mapping Self-Check ===" << std::endl;

    // Test range mapping
    if (mapping_type == MAPPING_RANGE) {
      for (size_t ep = 0; ep < server_count; ep++) {
        uint64_t base = ep * server_buffer_size;
        uint64_t end = (ep + 1) * server_buffer_size - 1;

        auto [mapped_ep, offset] = map_range(base);
        ASSERT(mapped_ep == ep && offset == 0);

        auto [mapped_ep2, offset2] = map_range(end);
        ASSERT(mapped_ep2 == ep && offset2 == server_buffer_size - 1);
      }
      std::cout << "Range mapping check: PASSED" << std::endl;
    }

    // Test stripe mapping if enabled
    if (mapping_type == MAPPING_STRIPE && stripe_size_bytes > 0) {
      // Test stripe boundaries
      for (uint64_t addr = 0; addr < remote_total; addr += stripe_size_bytes) {
        auto [ep, offset] = map_stripe(addr);
        ASSERT(ep < server_count);
        ASSERT(offset < server_buffer_size);
      }
      std::cout << "Stripe mapping check: PASSED" << std::endl;
    }

    // Verify invariants I1-I3
    // I1: endpoint < server_count for all valid addresses
    for (uint64_t addr = 0; addr < remote_total; addr += 4096) {
      auto [ep, offset] = map_remote_addr(addr);
      ASSERT(ep < static_cast<size_t>(server_count));
      // I2: offset < server_buffer_size (offset is always within per-server buffer)
      ASSERT(offset < server_buffer_size);
    }
    std::cout << "Invariant checks: PASSED" << std::endl;
    std::cout << "=========================" << std::endl;
  }
};

}  // namespace rdma
}  // namespace starfish
