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

## Full paper experiments

This maintained repository contains the runtime and applications, not the
paper-level orchestration or input datasets. Use the preserved
[AE installation guide](https://github.com/ICTPLSys/Starfish/blob/main/artifact-evaluation/docs/INSTALL.md)
and [multi-server guide](https://github.com/ICTPLSys/Starfish/blob/main/artifact-evaluation/docs/MULTI-SERVER.md)
for site configuration, inputs, and the full experiment workflow. Check paths
when adapting those instructions to this standalone repository.

The build script only configures and compiles. A successful build does not
establish RDMA connectivity, workload correctness, or reproduction of paper results.
