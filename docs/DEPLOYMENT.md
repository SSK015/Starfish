# Hardware and deployment

## Minimum setup

Running Starfish requires **at least two physical Linux x86-64 machines connected
by InfiniBand**:

- One compute machine runs the application and Starfish runtime.
- At least one separate memory machine runs the memory-server processes.

Both sides need active RDMA-capable NICs, matching drivers/userspace verbs support,
and a working InfiniBand fabric or direct connection. The configured memory-server
TCP addresses and ports must also be reachable for connection setup; that control
connection can use a separate management network. A build machine does not need
an active InfiniBand link just to compile the code.

The AE used 100 Gb/s InfiniBand; this is a reference configuration, not a minimum
link-speed requirement. Required CPU count and RAM depend on the workload, local
cache, worker counts, and remote capacity. There is no single RAM minimum that
fits all bundled applications.

## One memory machine, multiple processes

The minimum two-machine setup can run several memory-server processes on its one
memory machine. Give each process its own listening port and server configuration.
The client treats each unique address/port pair as a separate logical endpoint.

For example, these are three logical memory servers on one physical host:

| Endpoint index | Physical host | TCP address | TCP port |
| --- | --- | --- | --- |
| 0 | memory-host-A | 192.0.2.10 | 1893 |
| 1 | memory-host-A | 192.0.2.10 | 1894 |
| 2 | memory-host-A | 192.0.2.10 | 1895 |

The addresses above are documentation examples; replace them with reachable
addresses in your deployment. For a multi-endpoint client configuration,
`server_count` is the number of processes/endpoints, not the number of physical
hosts. Set `server_addrs` and `server_ports` to comma-separated lists of that
length, in matching order. Do not repeat an identical address/port pair.

On the memory machine, set `MEMORY_ADDRESS` to its reachable address,
`PORT` to a free listening port, `REMOTE_BYTES` to the capacity of this
endpoint in bytes, and `IB_DEVICE` and `IB_PORT` to the local active InfiniBand
device and port. Generate a single-endpoint config and start the service.

```bash
mkdir -p run
config="run/server-${PORT}.config"
cat > "$config" <<EOF
server_count 1
server_addr ${MEMORY_ADDRESS}
server_port ${PORT}
server_buffer_size ${REMOTE_BYTES}
ib_device_name ${IB_DEVICE}
ib_port ${IB_PORT}
EOF
./build/server "$config"
```

Repeat in a separate session with a different `PORT` for each additional
endpoint.

The executable accepts one configuration-file argument; there is no positional
port argument. Use a different config file for each process. This also avoids
ambiguity in the optional `SERVER_PORT` environment override, which matches only
the port when given a multi-endpoint config.

## Multiple physical memory machines

Memory endpoints may instead be spread across several physical machines, or use
multiple processes on each machine. Add each process's address and port to the
same ordered client lists. The compute machine connects to every listed endpoint;
there is no requirement that they share an IP address.

**Co-located processes are not independent physical failure domains.** They are
useful for basic deployment and process-failure checks, but a failed physical
memory machine loses all processes on it together. Testing physical-machine
fault tolerance requires placing the protected replicas/erasure-code fragments
across independent physical memory machines, with enough endpoints and placement
for the selected protection scheme. The two-machine minimum alone does not
demonstrate tolerance of the only memory machine failing.

Build on each host, or share binaries only after checking CPU instruction-set,
runtime-library, and dependency compatibility. A new CPU or software environment
may require rebuilding locally.

## Memory, permissions, and NIC selection

- Reserve enough **2 MiB HugePages on the compute machine** for the runtime's
  registered client buffers. Also leave RAM for the local cache, application
  inputs, and the OS.
- `server_buffer_size` is the allocation **per memory-server process**, aligned
  by the runtime to 512 KiB. With a uniform configuration, remote capacity is
  `server_buffer_size * server_count`. Add together all process allocations
  on each physical memory host and leave headroom for the OS and RDMA resources.
- The memory server allocates ordinary aligned memory and registers it for RDMA;
  it does not require the compute-side HugePages allocation for that buffer.
  Ensure the process has sufficient locked-memory permission for registration.
- Set `ib_device_name` and `ib_port` for each host's active InfiniBand interface.
  These select the RDMA device/port, not the TCP address/port used for bootstrap.
- For performance work, record CPU/NUMA placement, NIC locality, worker counts,
  cache size, process placement, and other traffic on the fabric. Logical endpoint
  count alone does not describe the physical deployment.

## Remote backup ranking

Exclusive caching defaults to ranked backups. The default budget is 10% of
the workload's all-local memory requirement. Supply `workload_memory_bytes`
to use a measured footprint, or leave it at 0 for an online estimate from
the peak total size of simultaneously live far allocations. Set
`remote_backup_budget_pct` to choose a different integer percentage.
A positive `remote_backup_budget_bytes` overrides the percentage.
Set `enable_selective_backup 0` to disable backups regardless of budget,
or use 0% with no byte override. Remote capacity bounds the effective budget.

Ranked mode fills available capacity and uses the expected avoided protection
work per backup byte to choose among competing fetches. Under pressure it
samples retained candidates. Exact profiling (`logical_object_profile_sample_shift 0`)
or a budget ceiling of at most 64 MiB uses a complete candidate index.
For an estimated workload, the index uses the remote capacity as its ceiling
so its sampling rate stays fixed throughout the run. Set
`FARLIB_RUNTIME_DIAGNOSTICS=1` to report the budget, peak reserved bytes,
and admission and reclaim counters at shutdown.

`test_backup_ranking_rdma` is a manual RDMA regression. Build it with
`-DSTARFISH_BUILD_TESTS=ON`, then run it with a live memory endpoint, FT
disabled, a 16 MiB client cache, and a 16 KiB backup budget. Leave the
Resident budget at zero and region-based placement disabled. Set
`logical_object_profile_sample_shift 0` and
`remote_backup_profile_window_events 1`. The regression checks that a
higher-ranked fetch takes budget from an existing lower-ranked backup,
then verifies both payloads after another eviction.

## Behavior-guided protection and incremental updates

For six active memory servers on independent hosts, configure the client
with six distinct addresses in `server_addrs`, six entries in `server_ports`,
and these settings.

```text
server_count 6
remote_mapping range
exclusive_cache 1
enable_eager_evict 1
ft_method ec_batch
behavior_group 1
enable_region_resident_placement 1
region_placement_bind_groups 0
ft_incremental_update 1
ft_incremental_one_sided 0
ft_reclaim_dead_ratio_bp 2500
qp_send_cap 128
qp_recv_cap 128
cq_entries 16384
ft_replica_memory_budget_bytes 1073741824
ft_replica_bandwidth_budget_bytes_per_sec 2147483648
ft_replica_message_budget_per_sec 1000000
ft_replica_failure_domains 0,1,2,3,4,5
```

Each server needs its own address, device and port, a matching buffer size,
`ft_incremental_update 1`, and the same QP and CQ settings. The server
participates in the prepare and commit protocol. A server configured only
for one-sided traffic cannot acknowledge these requests. Leave
`FARLIB_EC_BENCHMARK_PHASED` unset and keep behavior routing enabled.

The dead-slot threshold is in basis points. The default 2500 means 25%.
An eviction may reuse a hole in a durable group when the threshold is met
or the corresponding size class needs space. Each evacuator estimates
how many consecutive objects can share a fresh group using their behavior,
size class and encoding granularity. The estimate resets at a flush and is
capped at the group capacity. When a fresh group slot is available and its
wire cost is no higher than the estimated batch of partial updates, the
writer skips the hole search. If that allocation fails before the writer
consumes the object, it retries with the original source through the usual
per-hole cost comparison and two-phase commit. The `ec_update`
counters `batched_fresh` and
`pressure_probes` distinguish these two outcomes for dense runs.
Other live members retain their addresses. Admission stops after an endpoint
failure. Use `FARLIB_RUNTIME_DIAGNOSTICS=1` to inspect dispatch counters,
committed updates, profile refinements and replica statistics on exit.

### Temporary replicas

Temporary replication is optional. Omit all replica options to use EC alone.
Assign a different physical failure-domain ID to every endpoint, including
each standby, in the same order as `server_addrs`. The IDs describe deployment
topology. Two addresses on a single machine cannot provide independent
failure domains.

The memory cap accounts for rounded replica slots. A transient group can
use temporary copies while at least half the memory and bandwidth budgets
remain and the message budget can cover the writes. Replica maintenance
shares the transfer budgets. These are replica-specific budgets. They
do not limit total NIC traffic. A background worker repairs lost copies
and converts temporary protection to EC when the group stabilizes or the
budgets tighten. Conversion requires a healthy endpoint per shard and
enough space for the replacement group. Existing readers retain the previous
placement until their leases end.

### External servers

Copy `scripts/reproduce.design2.site.example.json` into a site file and
replace the documentation-only IPv4 addresses and device names. For the
default layout, use six physical hosts in the order of `memory.servers`. Each entry accepts its own
`device` and `ib_port` overrides. The full profile requests 16 GiB per host.
The command below prints the client plan and the six server configurations
without launching a process.

```sh
python3 scripts/reproduce.py --site site.json --profile full --design2 --app mg --dry-run
```

On each memory host, unset `SERVER_PORT` to preserve the endpoint mapping.
Start the server built from the same revision with its corresponding
configuration. Then run the client without `--dry-run`. The operator owns
the lifetime of the external servers. Use `--runtime-diagnostics` for the
policy counters. A full Wordcount run uses recipes by default.

The full profile accepts `wordcount`, `mg`, `llama`, `bfs`, `nq`, `kvb`, `kva`
and `kvs`. NQ uses the same 32 Friendster shards as BFS. It runs 2,000,000
queries and checks 4,096 answers against the original adjacency lists.
The KV workloads initialize 50,331,648 records of 512 bytes each and issue
1,000,000,000 operations at Zipf 0.99. Update shares are 5% for KV-B, 50% for
KV-A and 95% for KV-S. Reproduction sets `FARLIB_KVS_VERIFY_LATEST=1` in queue
mode. The driver checks each GET against the latest acknowledged value in a
host reference, checks every PUT result and validates 4,096 stored values
after draining the queues. It compares generated, accepted, completed and
checked counts by operation. The timed run includes the checks and key-based
locking that orders a table operation with its reference update. Use a
multiple of three application workers for KV. NQ requires a worker count
that divides 48 query fibres.

```sh
python3 scripts/reproduce.py --site site.json --profile full --design2 --app nq --runtime-diagnostics
python3 scripts/reproduce.py --site site.json --profile full --design2 --app kvb --runtime-diagnostics
```

### Hardware acceptance test

Build `test_design2_rdma` with tests enabled. Run the client with
`FARLIB_SEPARATE_BACKGROUND_CLUSTER=1`, separate application and evacuation
CPUs, and an empty control directory. Use a 16 MiB client cache and at
least 256 MiB per server for the fixture. Set `ft_background_rebuild 1`.
For one failure, use seven endpoints and standby index 6. For two failures,
use eight endpoints, standby index 7 and `ft_background_rebuild_failures 2`.
Dual mode also reserves the last remaining endpoint before the first failure.
Expand the domain list to match the deployment.

```sh
build/tests/design2/test_design2_rdma "$CLIENT_CONFIG" "$CONTROL_DIR" ec
```

The test creates `request` containing zero-based endpoint indices. The
external controller must stop only the dedicated test server processes at
those indices and create `injected` in the same directory. The test checks
foreground recovery, background progress, redirected reads and the payload
of every live object. Repeat with `rep` to exercise surviving-copy reads and
conversion. With two failures and `rep`, the first request lists one
endpoint. Once a previously exposed alias converts to EC, stop the second
server named in `request2` and create `injected2`. This exercises recovery of
that exact converted alias after its data endpoint fails. The `ec` case
requests both failures together.

To test ordinary EC durability, disable incremental updates on
both sides and omit replica options. Use a new control directory for each
attempt. Hardware tests are separate from CPU-only CTest runs.

For an exact closed-loop NQ workload, set `NHOP_QUERY_COUNT=2000000`. This
also compares 4096 queries with answers computed from the input graph
outside the timed query phase.

### RS layouts

The default build uses RS(4,2). Choose a separate build directory for each
layout. Build the server and compute program from the same checkout. For
example, the following command builds the server and Llama for RS(6,2).

```sh
bash scripts/build.sh --build-dir build-62 --targets server,run_chat_far -- -DSTARFISH_EC_LAYOUT=6+2
```

| Build option and site `design2.ec_layout` | Active domains | Copies for temporary protection | Recoverable domain losses |
| --- | ---: | ---: | ---: |
| `4+1` | 5 | 2 | 1 |
| `4+2` | 6 | 3 | 2 |
| `6+2` | 8 | 3 | 2 |

Set the site layout to a string from the table and supply that many active
servers. When writing configs by hand, `ft_ec_data_shards` and
`ft_ec_parity_shards` must match the binary. A connection checks the EC
layout and whether the server participates in two-phase updates. Rebuild
both sides before using 2PC with a new release. Alternate layouts support
the batched writer, 2PC and temporary replicas. The legacy sponge and
one-sided RMW benchmarks require the default build.

For hardware recovery tests, add one spare for each expected loss and use
the final endpoint as the configured standby. For example, RS(6,2) needs
nine servers to test one failure with full repair. These extra servers are
only needed for rebuilding to full redundancy after a fault.

## Full paper experiments

This maintained repository contains the runtime and applications, not the
paper-level orchestration or input datasets. Use the preserved
[AE installation guide](https://github.com/ICTPLSys/Starfish/blob/main/artifact-evaluation/docs/INSTALL.md)
and [multi-server guide](https://github.com/ICTPLSys/Starfish/blob/main/artifact-evaluation/docs/MULTI-SERVER.md)
for site configuration, inputs, and the full experiment workflow. Check paths
when adapting those instructions to this standalone repository.

The build script only configures and compiles. A successful build does not
establish RDMA connectivity, workload correctness, or reproduction of paper results.
