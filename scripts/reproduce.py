#!/usr/bin/env python3
"""Prepare and run one Starfish workload across a compute and memory host."""

import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
import ipaddress
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "bandwidth_microbenchmark"))
from demo import check_memory
from demo_topology import choose_worker_pools, get_port

MIB = 1024**2
GIB = 1024 * MIB
TARGETS = {
    "wordcount": ("wordcount_far", "mapreduce/wordcount_far"),
    "mg": ("mg", "mg/mg"),
    "bfs": ("gapbs_bfs_chunked", "microbenchmarks/gapbs_bfs_chunked"),
    "llama": ("run_chat_far", "llama/run_chat_far"),
    "nq": ("nhop_graph", "microbenchmarks/nhop_graph"),
    "kva": ("kvs_throughput", "kvs/kvs_throughput"),
    "kvb": ("kvs_throughput", "kvs/kvs_throughput"),
    "kvs": ("kvs_throughput", "kvs/kvs_throughput"),
}
DESIGN2_ONLY_APPS = frozenset(("nq", "kva", "kvb", "kvs"))
KVS_APPS = frozenset(("kva", "kvb", "kvs"))
KVS_PUT_RATIOS = {"kvb": 0.05, "kva": 0.50, "kvs": 0.95}
KVS_INITIAL_DATA_COUNT = 50_331_648
KVS_REQUEST_COUNT = 1_000_000_000
NQ_QUERY_COUNT = 2_000_000
EC_LAYOUTS = {"4+1": (4, 1), "4+2": (4, 2), "6+2": (6, 2)}
DEFAULT_EC_LAYOUT = "4+2"
# Client bytes, remote bytes per endpoint, application/background/mark workers.
SIZES = {
    "smoke": {
        "wordcount": (64 * MIB, 256 * MIB, (4, 2, 1)),
        "mg": (2 * GIB, 32 * GIB, (16, 6, 2)),
        "bfs": (16 * MIB, 256 * MIB, (4, 2, 1)),
        "llama": (16 * MIB, 256 * MIB, (4, 2, 1)),
    },
    "full": {
        "wordcount": (10 * GIB, 8 * GIB, (24, 6, 2)),
        "mg": (8 * GIB, 40 * GIB, (24, 6, 2)),
        "bfs": (8 * GIB, 48 * GIB, (24, 6, 2)),
        "llama": (6 * GIB, 40 * GIB, (24, 6, 2)),
        "nq": (8 * GIB, 48 * GIB, (16, 4, 2)),
        "kva": (6 * GIB, 40 * GIB, (15, 5, 2)),
        "kvb": (6 * GIB, 40 * GIB, (15, 5, 2)),
        "kvs": (6 * GIB, 40 * GIB, (15, 5, 2)),
    },
}


# Reference footprints for the published full workloads, in bytes.
# Other inputs use the runtime's observed live allocation high-water mark.
WORKLOAD_MEMORY_BYTES = {
    ("full", "bfs"): 17_520_802_816,
    ("full", "mg"): 28_520_742_912,
    ("full", "llama"): 26_954_711_068,
    ("full", "nq"): 2691 * GIB // 100,
    ("full", "kva"): 24 * GIB,
    ("full", "kvb"): 24 * GIB,
    ("full", "kvs"): 24 * GIB,
}


def config_text(fields):
    for value in fields.values():
        if not str(value) or any(c.isspace() for c in str(value)):
            raise ValueError(f"invalid runtime configuration value {value!r}")
    return "".join(f"{key} {value}\n" for key, value in fields.items())


def design2_settings_from_site(site, memory, recipes):
    if memory.get("mode") != "external":
        raise ValueError("--design2 requires memory.mode='external'")
    settings = site.get("design2")
    if not isinstance(settings, dict):
        raise ValueError("set a design2 object in the site file")
    ec_layout = settings.get("ec_layout", DEFAULT_EC_LAYOUT)
    if not isinstance(ec_layout, str) or ec_layout not in EC_LAYOUTS:
        raise ValueError("design2.ec_layout must be one of '4+1', '4+2', or '6+2'")
    ec_data_shards, ec_parity_shards = EC_LAYOUTS[ec_layout]
    endpoint_count = ec_data_shards + ec_parity_shards
    servers = memory.get("servers")
    count_name = {5: "five", 6: "six", 8: "eight"}[endpoint_count]
    if not isinstance(servers, list) or len(servers) != endpoint_count:
        raise ValueError(
            f"Design2 {ec_layout} requires exactly {count_name} memory.servers")
    normalized_servers = []
    seen_addresses, seen_ports, seen_domains = set(), set(), set()
    for index, item in enumerate(servers):
        if not isinstance(item, dict):
            raise ValueError(f"memory.servers[{index}] must be an object")
        try:
            raw_address = item["address"]
            if not isinstance(raw_address, str):
                raise TypeError("address must be a string")
            address = ipaddress.IPv4Address(raw_address)
        except (KeyError, TypeError, ipaddress.AddressValueError) as error:
            raise ValueError(
                f"memory.servers[{index}].address must be an IPv4 address") from error
        if (address.is_loopback or address.is_multicast or address.is_unspecified
                or int(address) == 2**32 - 1):
            raise ValueError(f"memory.servers[{index}].address must be unicast")
        port = item.get("port")
        domain = item.get("failure_domain")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"memory.servers[{index}].port must be in [1,65535]")
        if type(domain) is not int or not 0 <= domain <= 2**64 - 1:
            raise ValueError(
                f"memory.servers[{index}].failure_domain must be uint64")
        device = item.get("device", memory.get("device"))
        ib_port = item.get("ib_port", memory.get("ib_port", 1))
        if not isinstance(device, str) or not device or any(c.isspace() for c in device):
            raise ValueError(
                f"memory.servers[{index}].device or memory.device is required")
        if type(ib_port) is not int or not 1 <= ib_port <= 255:
            raise ValueError(
                f"memory.servers[{index}].ib_port must be in [1,255]")
        address_text = str(address)
        if address_text in seen_addresses:
            raise ValueError(
                f"Design2 needs {endpoint_count} distinct server IPv4 addresses")
        if (address_text, port) in seen_ports:
            raise ValueError("Design2 server endpoints must be unique")
        if domain in seen_domains:
            raise ValueError("Design2 failure_domain values must be unique")
        seen_addresses.add(address_text)
        seen_ports.add((address_text, port))
        seen_domains.add(domain)
        normalized_servers.append({
            "address": address_text, "port": port, "failure_domain": domain,
            "device": device, "ib_port": ib_port,
        })

    if type(settings.get("algorithm", 1)) is not int or settings.get("algorithm", 1) != 1:
        raise ValueError("only Design2 algorithm=1 is supported by this entry point")
    if settings.get("update_protocol", "2pc") != "2pc":
        raise ValueError("Design2 algorithm=1 requires update_protocol='2pc'")
    budgets = {}
    for key in (
        "ft_replica_memory_budget_bytes",
        "ft_replica_bandwidth_budget_bytes_per_sec",
        "ft_replica_message_budget_per_sec",
    ):
        value = settings.get(key)
        if type(value) is not int or not 1 <= value <= 2**64 - 1:
            raise ValueError(f"design2.{key} must be a positive uint64")
        budgets[key] = value
    reclaim_ratio = settings.get("ft_reclaim_dead_ratio_bp", 2500)
    if type(reclaim_ratio) is not int or not 0 <= reclaim_ratio <= 10000:
        raise ValueError("design2.ft_reclaim_dead_ratio_bp must be in [0,10000]")
    return {
        "algorithm": 1,
        "update_protocol": "2pc",
        "recipes": bool(recipes),
        "ec_layout": ec_layout,
        "ec_data_shards": ec_data_shards,
        "ec_parity_shards": ec_parity_shards,
        "server_count": endpoint_count,
        "servers": normalized_servers,
        "failure_domains": [server["failure_domain"] for server in normalized_servers],
        "ft_reclaim_dead_ratio_bp": reclaim_ratio,
        **budgets,
    }


def design2_with_workers(settings, background, marks):
    # The memory-side 2PC participant uses evacuate_thread_cnt as the
    # exclusive upper bound on logical owner IDs, including after migration.
    if (type(background) is not int or type(marks) is not int or
            not 0 < marks < background):
        raise ValueError("need 0 < mark workers < background workers")
    return dict(settings, evacuate_thread_cnt=background, mark_thread_cnt=marks)


def design2_runtime_fields(settings):
    servers = settings["servers"]
    return {
        "server_count": settings["server_count"],
        "server_addr": servers[0]["address"],
        "server_port": servers[0]["port"],
        "server_addrs": ",".join(server["address"] for server in servers),
        "server_ports": ",".join(str(server["port"]) for server in servers),
        "remote_mapping": "range",
        "ft_method": "ec_batch",
        "behavior_group": 1,
        "enable_region_hotness_placement": 1,
        "enable_region_resident_placement": 1,
        "region_placement_bind_groups": 0,
        "local_resident_budget_bytes": settings["local_resident_budget_bytes"],
        "exclusive_cache": 1,
        "cq_entries": 16384,
        "ft_incremental_update": 1,
        "evacuate_thread_cnt": settings["evacuate_thread_cnt"],
        "mark_thread_cnt": settings["mark_thread_cnt"],
        "ft_incremental_one_sided": 0,
        "ft_reclaim_dead_ratio_bp": settings["ft_reclaim_dead_ratio_bp"],
        "ft_replica_memory_budget_bytes":
            settings["ft_replica_memory_budget_bytes"],
        "ft_replica_bandwidth_budget_bytes_per_sec":
            settings["ft_replica_bandwidth_budget_bytes_per_sec"],
        "ft_replica_message_budget_per_sec":
            settings["ft_replica_message_budget_per_sec"],
        "ft_replica_failure_domains":
            ",".join(map(str, settings["failure_domains"])),
        "ft_standby_endpoint": -1,
        "ft_ec_data_shards": settings["ec_data_shards"],
        "ft_ec_parity_shards": settings["ec_parity_shards"],
        "ft_small_object_cutoff": 4096,
        "ft_small_stripe_shard_size_bytes": 262144,
        "qp_send_cap": 128,
        "qp_recv_cap": 128,
    }


def design2_server_runtime_fields(settings, server, bytes_per_server):
    fields = design2_runtime_fields(settings)
    fields.update(
        server_addr=server["address"],
        server_port=server["port"],
        server_buffer_size=bytes_per_server,
        client_buffer_size=16 * MIB,
        ib_device_name=server["device"],
        ib_port=server["ib_port"],
    )
    return fields


def validate_application_mode(app, profile, design2):
    if app not in TARGETS:
        raise ValueError(f"unsupported app: {app}")
    if app in DESIGN2_ONLY_APPS:
        if not design2:
            raise ValueError(f"{app} is supported only with --design2")
        if profile != "full":
            raise ValueError(f"{app} supports only --profile full --design2")


def read_site(path, app, profile, *, design2=False):
    validate_application_mode(app, profile, design2)
    site = json.loads(path.read_text())
    compute, memory, paths = (site[key] for key in ("compute", "memory", "paths"))
    tuning = site.get("profiles", {}).get(profile, {}).get(app, {})
    local, remote, workers = SIZES[profile][app]
    local = int(tuning.get("client_bytes", local))
    remote = int(tuning.get("server_bytes", remote))
    resident_budget = None
    if design2:
        resident_budget = tuning.get("local_resident_budget_bytes", local * 4 // 5)
        if (type(resident_budget) is not int or
                not 1 <= resident_budget <= local):
            raise ValueError(
                "local_resident_budget_bytes must be a positive integer no larger "
                "than the client buffer")
    recipes = tuning.get("recipes", app == "wordcount" and profile == "full")
    if recipes and app != "wordcount":
        raise ValueError("recipes only apply to Wordcount")
    design2_settings = None
    if design2:
        design2_settings = design2_settings_from_site(
            site, memory, recipes)
        design2_settings["local_resident_budget_bytes"] = resident_budget
        # A dry run has no hardware probe. Use the explicit pool size or
        # its reference upper bound until the topology is resolved.
        _, ref_background, ref_marks = workers
        background = compute.get("background_cores")
        marks = compute.get("mark_cores")
        if any(n is not None and (type(n) is not int or n <= 0)
               for n in (background, marks)):
            raise ValueError("background_cores and mark_cores must be positive integers")
        if background is None:
            background = max(ref_background, (marks or 0) + 1)
        if marks is None:
            marks = max(1, min(background - 1,
                               round(background * ref_marks / ref_background)))
        design2_settings = design2_with_workers(design2_settings, background, marks)
        endpoint_count = design2_settings["server_count"]
        port = design2_settings["servers"][0]["port"]
        memory = dict(memory, address=design2_settings["servers"][0]["address"])
    else:
        for key in ("ssh", "address", "server_binary", "device"):
            if not memory.get(key):
                raise ValueError(f"set memory.{key} in {path}")
        if not memory["server_binary"].startswith("/"):
            raise ValueError("memory.server_binary must be an absolute path on the memory host")
        if memory["ssh"].startswith("-"):
            raise ValueError("memory.ssh must be a host or SSH alias")
        endpoint_count = 7 if recipes else 1
        port = int(memory.get("base_port", 19400))
        if not 1 <= port <= 65536 - endpoint_count:
            raise ValueError("invalid TCP port range")
        if (memory.get("numa_node") is not None and int(memory["numa_node"]) < 0
                or int(memory.get("ib_port", 1)) <= 0):
            raise ValueError("invalid memory NUMA node or InfiniBand port")
    if min(local, remote) < MIB:
        raise ValueError("client/server buffers must be at least one MiB")
    pct = tuning.get("remote_backup_budget_pct", site.get("remote_backup_budget_pct", 10))
    footprint = tuning.get("workload_memory_bytes", WORKLOAD_MEMORY_BYTES.get((profile, app), 0))
    if type(pct) is not int or not 0 <= pct <= 100:
        raise ValueError("remote_backup_budget_pct must be an integer from 0 to 100")
    if type(footprint) is not int or not 0 <= footprint <= 2**64 - 1:
        raise ValueError("workload_memory_bytes must be an unsigned 64-bit integer")
    backup = {
        "enable_selective_backup": int(pct > 0), "remote_backup_mode": "ranked",
        "remote_backup_budget_pct": pct, "remote_backup_budget_bytes": 0,
        "workload_memory_bytes": footprint,
    }
    return (compute, memory, paths, local, remote, workers, recipes, port,
            backup, design2_settings)



def ssh_args(host, command):
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=yes", host, command]


def remote(host, command, input_text=None, check=True):
    result = subprocess.run(ssh_args(host, command), input=input_text, text=True,
                            capture_output=True, timeout=20)
    if check and result.returncode:
        raise ValueError(f"SSH command on {host} failed: {result.stderr.strip() or result.returncode}")
    return result


def listeners(host, port, count):
    end = port + count - 1
    return remote(host, f"ss -H -ltn 'sport >= :{port} and sport <= :{end}'").stdout.splitlines()


def memory_node(memory, bytes_per_server):
    host = memory["ssh"]
    nic = shlex.quote(f"/sys/class/infiniband/{memory['device']}")
    ib_port = int(memory.get("ib_port", 1))
    query = (f'cat {nic}/device/numa_node {nic}/ports/{ib_port}/state '
             f'{nic}/ports/{ib_port}/link_layer && ulimit -l')
    node_text, state, link, locked = remote(host, query).stdout.splitlines()
    detected = int(node_text)
    requested = memory.get("numa_node")
    node = detected if requested is None else int(requested)
    if node < 0 or (detected >= 0 and node != detected):
        raise ValueError("set memory.numa_node to the memory NIC's NUMA node")
    if not state.startswith("4:") or link != "InfiniBand":
        raise ValueError(f"memory InfiniBand port is inactive on {host}")
    if locked != "unlimited" and int(locked) * 1024 < bytes_per_server:
        raise ValueError("memory server needs a larger per-process locked-memory limit")
    return node


@contextmanager
def server_group(memory, port, count, bytes_per_server, run):
    host = memory["ssh"]
    binary = shlex.quote(memory["server_binary"])
    binary_path = remote(host, f"test -x {binary} && readlink -f -- {binary}").stdout.strip()
    node = memory_node(memory, bytes_per_server)
    if listeners(host, port, count):
        raise ValueError("one or more requested memory-server ports are already listening")
    directory = remote(host, "umask 077; mktemp -d /tmp/starfish-reproduce.XXXXXXXX").stdout.strip()
    if not directory.startswith("/tmp/starfish-reproduce."):
        raise ValueError(f"unexpected server run directory {directory!r}")
    server_config = {
        "server_count": 1, "server_addr": memory["address"],
        "server_buffer_size": bytes_per_server, "ib_device_name": memory["device"],
        "ib_port": int(memory.get("ib_port", 1)),
    }
    tasks = []
    try:
        for index in range(count):
            config = config_text(dict(server_config, server_port=port + index))
            (run / f"server-{index}.config").write_text(config)
            workdir = shlex.quote(f"{directory}/{index}")
            remote(host, f"umask 077; mkdir {workdir} && cat > {workdir}/server.config", config)
            log = run / f"server-{index}.log"
            launch = (f"cd {workdir} && "
                      f"printf '%s\\n' $$ > server.pid && ulimit -c 0 && "
                      f"exec numactl --membind={node} --cpunodebind={node} {binary} server.config")
            with log.open("w") as stream:
                process = subprocess.Popen(ssh_args(host, launch), stdout=stream, stderr=subprocess.STDOUT)
            tasks.append((workdir, process, log))
        deadline = time.monotonic() + 180
        while len(listeners(host, port, count)) != count:
            if any(process.poll() is not None for _, process, _ in tasks):
                raise ValueError(f"a memory server exited during startup; see {run}/server-*.log")
            if time.monotonic() >= deadline:
                raise ValueError("memory server startup timed out")
            time.sleep(1)
        if any(process.poll() is not None for _, process, _ in tasks):
            raise ValueError(f"a memory server failed to start; see {run}/server-*.log")
        yield
    finally:
        problems = []
        for workdir, process, log in tasks:
            stop = (
                f"if test -s {workdir}/server.pid; then "
                f'p=$(cat {workdir}/server.pid); '
                'case "$p" in ""|*[!0-9]*) exit 2;; esac; '
                f'if test "$(readlink /proc/$p/exe)" = {shlex.quote(binary_path)} && '
                f'test "$(readlink /proc/$p/cwd)" = {workdir}; then kill -TERM "$p"; fi; fi'
            )
            try:
                remote(host, stop)
                process.wait(timeout=8)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                problems.append(f"{log.name}: {error}")
        if listeners(host, port, count):
            problems.append("one or more test ports are still listening")
        if problems:
            raise RuntimeError(f"memory server cleanup incomplete in {directory}: " + "; ".join(problems))
        # This directory is created and owned by this run. Server logs are local.
        files = " ".join(shlex.quote(f"{directory}/{i}/{f}") for i in range(count)
                         for f in ("server.config", "server.pid"))
        dirs = " ".join(shlex.quote(f"{directory}/{i}") for i in range(count))
        remote(host, f"rm -f -- {files} && rmdir -- {dirs} {shlex.quote(directory)}", check=False)


def paths_for_input(app, data, profile):
    paths = {
        "wordcount": ("wordcount.txt",),
        "bfs": ("graph",),
        "nq": ("graph",),
        "llama": ("model.bin", "tokenizer.bin"),
        "mg": (),
        "kva": (),
        "kvb": (),
        "kvs": (),
    }
    return [data / profile / name for name in paths[app]]


def input_fetch_app(app):
    # NQ consumes the same pinned Friendster shards fetched for full BFS.
    return "bfs" if app == "nq" else app


def input_is_ready(app, path):
    if not path.exists():
        return False
    if app == "nq":
        try:
            if (path / "shard-count").read_text().strip() != "32":
                return False
            return all((path / f"edges.{index}").is_file() for index in range(32))
        except OSError:
            return False
    return True


def workload_timeout_seconds(site_path, app, profile, design2):
    legacy = 300 if profile == "smoke" else 3600
    if app not in DESIGN2_ONLY_APPS:
        return legacy
    if not design2:
        raise ValueError(f"{app} is supported only with --design2")
    site = json.loads(Path(site_path).read_text())
    tuning = site.get("profiles", {}).get(profile, {}).get(app, {})
    if not isinstance(tuning, dict):
        raise ValueError(f"profiles.{profile}.{app} must be an object")
    default = 6 * 3600 if app in KVS_APPS else 3600
    timeout = tuning.get("timeout_seconds", default)
    minimum = 121 if app in KVS_APPS else 60
    if type(timeout) is not int or not minimum <= timeout <= 7 * 24 * 3600:
        raise ValueError(
            f"profiles.{profile}.{app}.timeout_seconds must be an integer "
            f"from {minimum} to 604800")
    return timeout


def design2_workload_arguments(app, inputs, local_bytes):
    if app == "nq":
        return list(inputs)
    if app in KVS_APPS:
        return [local_bytes // GIB]
    return []


def design2_workload_environment(app, timeout_seconds, app_workers=None):
    if app == "nq":
        workers = 16 if app_workers is None else app_workers
        if type(workers) is not int or workers < 1 or 48 % workers:
            raise ValueError("full NQ requires an application worker count that divides 48")
        return {
            "NHOP_UTHREAD_FACTOR": str(48 // workers),
            "NHOP_QUERY_COUNT": str(NQ_QUERY_COUNT),
            "NHOP_PRINT_SIZE_DISTRIBUTION": "0",
            "NHOP_WORK_PROGRESS": "1",
        }
    if app in KVS_APPS:
        if (app_workers is not None and
                (type(app_workers) is not int or app_workers < 3 or app_workers % 3)):
            raise ValueError("full KVS requires an application worker count divisible by 3")
        return {
            "FARLIB_KVS_EXECUTION_MODE": "queue",
            "FARLIB_KVS_INITIAL_DATA_COUNT": str(KVS_INITIAL_DATA_COUNT),
            "FARLIB_KVS_MAX_RUNTIME_MS": str((timeout_seconds - 120) * 1000),
            "FARLIB_KVS_MAX_SERVE_COUNT": str(KVS_REQUEST_COUNT),
            "FARLIB_KVS_PUT_RATIO": str(KVS_PUT_RATIOS[app]),
            "FARLIB_KVS_REMOVE_RATIO": "0",
            "FARLIB_KVS_ZIPFIAN_CONSTANT": "0.99",
            "FARLIB_KVS_RANDOM_SEED": "20260917",
            "FARLIB_KVS_FIXED_REQUEST_COUNT": "1",
            "FARLIB_KVS_MUTATING_VALUES": "1",
            "FARLIB_KVS_VERIFY_LATEST": "1",
            "FARLIB_KVS_POST_VERIFY_SAMPLES": "4096",
            "FARLIB_KVS_DRAIN_ALL_REQUESTS": "1",
            "FARLIB_KVS_DRAIN_TIMEOUT_MS": "30000",
        }
    return {}


def performance_preset(name, app, profile, settings, local_bytes):
    """Expand an opt-in client profile, without changing the site or workload."""
    if name is None:
        return None
    if (name != "throughput-v1" or not settings or profile != "full" or
            app not in DESIGN2_ONLY_APPS | {"wordcount"}):
        raise ValueError("throughput-v1 is for full Design 2 Wordcount, NQ or KV runs")
    environment = {
        "FARLIB_EC_BEHAVIOR_ROUTING": "1",
        "FARLIB_RDMA_READ_BATCH": "1",
        "FARLIB_RDMA_READ_BATCH_ATTRIBUTION": "none",
        "FARLIB_EXCLUSIVE_OWNED_BATCH": "1",
        "FARLIB_OPT_LEGACY_EXCLUSIVE_PIPELINE": "1",
        "FARLIB_LEGACY_SCAN_CURSORS": "1",
        "FARLIB_FIBRE_HEAP": "1",
        "FARLIB_ALLOC_SCOPE_CHECKPOINT": "1",
        "FARLIB_ASYNC_FULL_RETURNS": "1",
        "FARLIB_THREAD_HEAP_FULL_RETURN_BATCH": "1",
        "FARLIB_REGION_LIST_YIELD_LOCK": "1",
        "FARLIB_REMOTE_USAGE_SHARDS": "1",
        "FARLIB_PLANNER_BUDGET_EARLY_EXIT": "1",
        "FARLIB_LOCK_WAIT_SCOPE_YIELD": "1",
        "FARLIB_SCOPE_COUNTER_SHARDS": "1",
    }
    if app == "wordcount":
        environment.update(
            FARLIB_WORDCOUNT_UTHREADS="48",
            FARLIB_WORDCOUNT_MERGE_WORKERS="24",
            FARLIB_WORDCOUNT_REDUCE_READERS="24",
            FARLIB_WORDCOUNT_MERGE_PREFETCH="8",
            FARLIB_WORDCOUNT_REDUCE_PREFETCH="8",
        )
    elif app == "nq":
        if not 0 < settings["local_resident_budget_bytes"] < local_bytes:
            raise ValueError("NQ degree layout requires a partial resident budget")
        environment.update(NHOP_DEGREE_LAYOUT="1", NHOP_COMPACT_LOAD="1",
                           NHOP_GRAPH_PROGRESS="1", NHOP_RANDOM_NUM="50",
                           FARLIB_RUNTIME_METADATA="1")
    else:
        environment.update(FARLIB_HASHMAP_DEREF_STATS="1", FARLIB_RUNTIME_METADATA="1")
    # Each client polls its own CQs. The memory-side CQs serve many QPs
    # and must retain their original capacity.
    return {"name": name, "client_fields": {"cq_entries": 1024},
            "environment": environment}


def build_command_for(build, targets, app, app_workers, design2_settings=None):
    command = [
        "bash", str(ROOT / "scripts/build.sh"), "--build-dir", str(build),
        "--targets", ",".join(targets),
    ]
    cmake_options = []
    if app == "mg":
        cmake_options.append(f"-DMG_UTHREAD_COUNT={app_workers}")
    if design2_settings is not None:
        cmake_options.append(
            f"-DSTARFISH_EC_LAYOUT={design2_settings['ec_layout']}")
    if cmake_options:
        command.extend(["--", *cmake_options])
    return command


def design2_workload_plan(app, profile, build, inputs, local_bytes,
                          timeout_seconds, data_dir, app_workers,
                          design2_settings):
    target, relative = TARGETS[app]
    arguments = design2_workload_arguments(app, inputs, local_bytes)
    fetch_command = None
    if inputs and any(not input_is_ready(app, path) for path in inputs):
        fetch_command = [
            sys.executable, str(ROOT / "scripts/fetch_inputs.py"),
            "--app", input_fetch_app(app), "--profile", profile,
            "--data-dir", str(data_dir),
        ]
    verification = {
        "nq": {
            "queries": NQ_QUERY_COUNT, "vertices": 65_608_366,
            "workers": 48, "post_verify_samples": 4096,
            "post_verify_failures": 0,
        },
    }
    if app in KVS_APPS:
        verification[app] = {
            "object_bytes": 512,
            "initial_data_count": KVS_INITIAL_DATA_COUNT,
            "requests": KVS_REQUEST_COUNT,
            "put_ratio": KVS_PUT_RATIOS[app],
            "remove_ratio": 0.0,
            "post_verify_samples": 4096,
            "post_verify_failures": 0,
        }
    client_arguments = ["<run-dir>/client.config", *map(str, arguments)]
    binary = str(build / "benchmark" / relative)
    return {
        "binary": binary,
        "command": [binary, *client_arguments],
        "ec_layout": design2_settings["ec_layout"],
        "server_count": design2_settings["server_count"],
        "ft_ec_data_shards": design2_settings["ec_data_shards"],
        "ft_ec_parity_shards": design2_settings["ec_parity_shards"],
        "build_command": build_command_for(
            build, [target], app, app_workers, design2_settings),
        "input_fetch_command": fetch_command,
        "app_arguments": client_arguments,
        "environment": design2_workload_environment(
            app, timeout_seconds, app_workers),
        "timeout_seconds": timeout_seconds,
        "verification": verification[app],
        "external_server_start": False,
    }


def log_excerpt(path, count=12):
    tail = deque(maxlen=count)
    key_error = None
    try:
        with path.open(errors="replace") as stream:
            for line in stream:
                line = line.rstrip("\r\n")
                tail.append(line)
                lowered = line.lstrip().casefold()
                if (lowered.startswith(("error:", "fatal:", "traceback "))
                        or " status=fail" in lowered
                        or "_error detail=" in lowered
                        or ("assertion " in lowered and " failed" in lowered)):
                    key_error = line
    except OSError:
        return "(log is not available)"
    if key_error and key_error not in tail:
        return "\n".join([key_error, *tail])
    return "\n".join(tail)


def run_logged(command, out, *, cwd, env=None, timeout=600, input_text=None):
    with out.open("w") as stream:
        try:
            result = subprocess.run(
                list(map(str, command)), cwd=cwd, env=env, input=input_text,
                text=True, stdout=stream, stderr=subprocess.STDOUT,
                timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            excerpt = log_excerpt(out)
            raise ValueError(
                f"{command[0]} timed out after {timeout}s. "
                f"Output excerpt from {out}:\n{excerpt}\nFull log: {out}")
    if result.returncode:
        excerpt = log_excerpt(out)
        raise ValueError(
            f"{command[0]} exited with status {result.returncode}. "
            f"Output excerpt from {out}:\n{excerpt}\nFull log: {out}")
    return out.read_text(errors="replace")


def mg_residuals(text):
    line = next((line for line in text.splitlines()
                 if line.startswith("FINAL_RESIDUAL ")), None)
    if line is None:
        raise ValueError("MG final residual is missing")
    fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
    try:
        return float(fields["rnm2"]), float(fields["rnmu"])
    except (KeyError, ValueError) as error:
        raise ValueError("MG final residual is malformed") from error


def record_fields(text, prefix, description):
    records = [line for line in text.splitlines() if line.startswith(prefix)]
    if len(records) != 1:
        raise ValueError(f"{description} must appear exactly once")
    fields = {}
    for token in records[0].split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def scalar_value(text, label):
    records = [line for line in text.splitlines()
               if line.startswith(label + ":")]
    if len(records) != 1:
        raise ValueError(f"{label} must appear exactly once")
    return records[0].split(":", 1)[1].strip().split()[0]


def verify_nq_result(text):
    result = record_fields(text, "nhop_graph_result ",
                           "NQ result receipt")
    expected = {
        "vertices": "65608366",
        "worker_count": "48",
        "queries": str(NQ_QUERY_COUNT),
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("NQ graph size, worker count, or query count mismatch")
    try:
        reported_result = int(result["result"])
        benchmark_result = int(scalar_value(text, "benchmark_lite_results"))
    except (KeyError, ValueError) as error:
        raise ValueError("NQ result checksum is missing or malformed") from error
    if reported_result != benchmark_result:
        raise ValueError("NQ result receipt disagrees with benchmark result")
    verification = record_fields(text, "nq_latency_post_verify ",
                                 "NQ post-verification receipt")
    if verification.get("checked") != "4096" or verification.get("failures") != "0":
        raise ValueError("NQ oracle post-verification failed")


def verify_kvs_result(app, text):
    expected_ratio = KVS_PUT_RATIOS[app]
    try:
        object_bytes = int(scalar_value(text, "kvs.object_bytes"))
        put_ratio = float(scalar_value(text, "kvs.put_ratio"))
        remove_ratio = float(scalar_value(text, "kvs.remove_ratio"))
        zipfian = float(scalar_value(text, "kvs.zipfian"))
        seed = int(scalar_value(text, "kvs.random_seed"))
    except (TypeError, ValueError) as error:
        raise ValueError("KVS workload configuration receipt is malformed") from error
    if (object_bytes != 512 or not math.isclose(put_ratio, expected_ratio,
                                                rel_tol=0.0, abs_tol=1e-9)
            or remove_ratio != 0.0 or zipfian != 0.99 or seed != 20260917):
        raise ValueError("KVS object size, ratio, Zipfian constant, or seed mismatch")
    for label in ("kvs.fixed_request_count", "kvs.drain_all_requests",
                  "kvs.mutating_values"):
        if scalar_value(text, label) not in ("1", "true"):
            raise ValueError(f"{label} must be enabled")
    receipt = record_fields(text, "kvs_receipt name=",
                            "KVS request receipt")
    if receipt.get("name") != "warm-up":
        raise ValueError("KVS fixed-count request receipt is missing")
    try:
        generated = sum(int(receipt[f"generated_{op}"])
                        for op in ("get", "put", "remove"))
        accepted = sum(int(receipt[f"accepted_{op}"])
                       for op in ("get", "put", "remove"))
        completed = sum(int(receipt[f"completed_{op}"])
                        for op in ("get", "put", "remove"))
    except (KeyError, ValueError) as error:
        raise ValueError("KVS request counts are missing or malformed") from error
    if (generated != KVS_REQUEST_COUNT or accepted != KVS_REQUEST_COUNT
            or completed != KVS_REQUEST_COUNT
            or receipt.get("accepted_equals_completed") not in ("1", "true")):
        raise ValueError("KVS did not generate, accept, and complete exactly 1e9 requests")
    # The queue driver emits one operation receipt. Histogram receipts
    # are specific to the direct driver, which uses a different workload.
    for op in ("get", "put", "remove"):
        values = [int(receipt[f"{phase}_{op}"])
                  for phase in ("generated", "accepted", "completed")]
        if len(set(values)) != 1 or values[0] < 0:
            raise ValueError(f"KVS {op} counts did not match through drain")
    observed = int(receipt["completed_put"]) / KVS_REQUEST_COUNT
    if int(receipt["completed_remove"]) or abs(observed - expected_ratio) > 0.001:
        raise ValueError("KVS operation mix does not match the selected workload")
    permutation = record_fields(text, "kvs_rank_permutation ", "KVS key set")
    if permutation.get("size") != str(KVS_INITIAL_DATA_COUNT):
        raise ValueError("KVS initial record count mismatch")
    checks = record_fields(text, "kvs_queue_verify ", "KVS online validation")
    if (checks.get("mode") != "latest_value" or checks.get("failures") != "0" or
            checks.get("checked_get") != receipt["completed_get"] or
            checks.get("checked_put") != receipt["completed_put"]):
        raise ValueError("KVS online validation did not cover all GETs and PUTs")
    verification = record_fields(text, "kvs_post_verify ",
                                 "KVS post-verification receipt")
    if verification.get("checked") != "4096" or verification.get("failures") != "0":
        raise ValueError("KVS mutated-value post-verification failed")


def result_summary(app, profile, text, transcript=None):
    if app == "wordcount":
        line = next(line for line in text.splitlines()
                    if line.startswith("wordcount_") and "checksum=" in line)
        fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
        return (f"words={fields['total_words']} unique={fields['unique_words']} "
                f"checksum={fields['checksum']}")
    if app == "mg":
        if profile == "smoke":
            return "NPB Class C verification successful"
        workload = next((line.strip() for line in text.splitlines()
                         if line.startswith(" MG workload")), "custom MG workload")
        rnm2, rnmu = mg_residuals(text)
        return (f"{workload}; residual rnm2={rnm2:.8e} rnmu={rnmu:.8e}; "
                "archive reference=match")
    if app == "bfs":
        line = next(line for line in text.splitlines()
                    if line.startswith("gapbs_bfs_verify "))
        fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
        return f"visited={fields['visited']} max_depth={fields['max_depth']} status={fields['status']}"
    if app == "nq":
        fields = record_fields(text, "nhop_graph_result ", "NQ result receipt")
        return f"vertices={fields['vertices']} queries={fields['queries']} result={fields['result']}"
    if app in KVS_APPS:
        receipt = record_fields(text, "kvs_receipt name=", "KVS request receipt")
        completed = sum(int(receipt[f"completed_{op}"])
                        for op in ("get", "put", "remove"))
        return (f"object_bytes=512 put_ratio={KVS_PUT_RATIOS[app]:.2f} "
                f"completed={completed}")
    if app != "llama":
        raise ValueError(f"unsupported result summary app: {app}")
    marker = "Once upon a time" if profile == "smoke" else "Assistant:"
    response = (transcript if transcript is not None
                else text.partition(marker)[2].partition("achieved tok/s:")[0])
    rate = next((line.split(":", 1)[1].strip() for line in text.splitlines()
                 if line.startswith("achieved tok/s:")), "reported")
    response = " ".join(response.split())[:96]
    return f"reply={response!r} speed={rate} tok/s"


def words_result(log):
    for line in log.splitlines():
        if line.startswith("wordcount_") and "checksum=" in line:
            stats = dict(field.split("=", 1) for field in line.split() if "=" in field)
            return tuple(stats[key] for key in ("total_words", "unique_words", "checksum"))
    raise ValueError("Wordcount result is missing")


def verify_result(app, profile, text, native=None):
    if app == "wordcount":
        actual = words_result(text)
        expected = (("160053", "18507", "0xc85ef735f21e9652") if profile == "smoke"
                    else ("1175519417", "17705440", "0xb32c941b68eb5640"))
        if actual != words_result(native) or actual != expected:
            raise ValueError("Wordcount disagrees with the reference counts or checksum")
    elif app == "mg":
        if profile == "smoke":
            if "VERIFICATION SUCCESSFUL" not in text or "VERIFICATION FAILED" in text:
                raise ValueError("MG NPB Class C verification failed")
        else:
            if ("Custom workload (class U)" not in text or
                    "NO VERIFICATION PERFORMED" not in text or
                    "VERIFICATION FAILED" in text):
                raise ValueError("MG full workload identification failed")
            actual = mg_residuals(text)
            expected = (1.53587137116806717e-05, 9.88992103639334819e-02)
            if not all(math.isclose(value, reference, rel_tol=1e-10, abs_tol=0.0)
                       for value, reference in zip(actual, expected)):
                raise ValueError(
                    "MG full residual mismatch: "
                    f"got rnm2={actual[0]:.17e} rnmu={actual[1]:.17e}; "
                    f"expected rnm2={expected[0]:.17e} rnmu={expected[1]:.17e}")
    elif app == "bfs":
        verification = record_fields(text, "gapbs_bfs_verify ", "BFS verification")
        if (verification.get("status") != "pass" or
                verification.get("parent_errors") != "0" or
                verification.get("edge_depth_errors") != "0"):
            raise ValueError("BFS parent/depth verification failed")
        visited = "4158" if profile == "smoke" else "65608366"
        if verification.get("visited") != visited:
            raise ValueError("unexpected BFS reachable vertex count")
        if profile == "full":
            runs = [line for line in text.splitlines()
                    if line.startswith("gapbs_bfs_result ")]
            if (len(runs) != 3 or verification.get("closed") != "1" or
                    verification.get("max_depth") != "23" or
                    verification.get("depth_checksum") != "14989852972215047"):
                raise ValueError("Friendster BFS repetitions or depth checksum mismatch")
            for i, line in enumerate(runs):
                fields = record_fields(line, "gapbs_bfs_result ", "BFS iteration")
                expected = dict(iteration=str(i), source="1", vertices="65608367",
                                edges="3612134270", visited=visited, max_depth="23")
                if any(fields.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Friendster BFS iteration {i} disagrees with reference")
        if scalar_value(text, "exact used bytes") != "0":
            raise ValueError("BFS retained remote allocations after teardown")
    elif app == "nq":
        verify_nq_result(text)
    elif app in KVS_APPS:
        verify_kvs_result(app, text)
    elif app == "llama":
        marker = "Assistant:" if profile == "full" else "Once upon a time"
        _, found, after = text.partition(marker)
        response, timed, _ = after.partition("achieved tok/s:")
        if not found or not timed or not response.strip():
            raise ValueError("LLaMA output is missing")
        item = next((line for line in text.splitlines() if line.startswith("profile rdma read bytes:")), "")
        if not item or int(item.rsplit(":", 1)[-1]) <= 0:
            raise ValueError("LLaMA did not report far-memory reads")
    else:
        raise ValueError(f"unsupported verification app: {app}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--app", choices=tuple(TARGETS), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--design2", action="store_true",
        help="use externally managed EC-layout-sized Design2 (Algorithm 1, 2PC, Rep)")
    parser.add_argument(
        "--performance-preset", choices=("throughput-v1",),
        help="enable the optimized full Design 2 client for Wordcount, NQ or KV")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-build", action="store_true",
        help=("use compatible binaries in build_dir; Design2 binaries must be "
              "built with the matching design2.ec_layout"))
    parser.add_argument("--runtime-diagnostics", action="store_true",
                        help="include detailed runtime teardown diagnostics")
    args = parser.parse_args()
    app, profile = args.app, args.profile
    validate_application_mode(app, profile, args.design2)
    (compute, memory, paths, local, remote_bytes, references, recipes, port,
     backup, design2_settings) = read_site(
        args.site, app, profile, design2=args.design2)
    preset = performance_preset(
        args.performance_preset, app, profile, design2_settings, local)
    build = Path(paths["build_dir"]).expanduser().resolve()
    data = (args.data_dir or Path(paths["data_dir"])).expanduser().resolve()
    output = Path(paths["output_dir"]).expanduser().resolve()
    count = (design2_settings["server_count"] if design2_settings
             else 7 if recipes else 1)
    inputs = paths_for_input(app, data, profile)
    target, relative = TARGETS[app]
    timeout = workload_timeout_seconds(args.site, app, profile, args.design2)
    workload_arguments = (design2_workload_arguments(app, inputs, local)
                          if app in DESIGN2_ONLY_APPS else [])
    planned_app_workers = compute.get("app_cores")
    if planned_app_workers is None:
        planned_app_workers = references[0]
    workload_environment = (design2_workload_environment(
        app, timeout, planned_app_workers)
        if app in DESIGN2_ONLY_APPS else {})
    if recipes:
        target, relative = "wordcount_recipes", "mapreduce/wordcount_recipes"
    targets = [target] + (["wordcount_native"] if app == "wordcount" else [])

    if args.dry_run:
        plan = {
            "app": app, "profile": profile, "target": target,
            "memory_host": None if design2_settings else memory["ssh"],
            "ports": ([server["port"] for server in design2_settings["servers"]]
                      if design2_settings else list(range(port, port + count))),
            "client_bytes": local, "bytes_per_server": remote_bytes, "backup": backup,
            "reference_workers": dict(zip(("app", "background", "mark"), references)),
            "inputs": [str(path) for path in inputs], "output_dir": str(output),
        }
        if app in DESIGN2_ONLY_APPS:
            plan["design2_workload"] = design2_workload_plan(
                app, profile, build, inputs, local, timeout, data,
                planned_app_workers, design2_settings)
        if design2_settings:
            plan["memory_mode"] = "external"
            plan["design2"] = {
                "build_command": build_command_for(
                    build, targets, app, planned_app_workers, design2_settings),
                **design2_settings,
                "runtime_fields": design2_runtime_fields(design2_settings),
                "server_runtime_fields": [
                    design2_server_runtime_fields(
                        design2_settings, server, remote_bytes)
                    for server in design2_settings["servers"]
                ],
                "server_environment": (
                    {"FARLIB_RUNTIME_DIAGNOSTICS": "1"}
                    if args.runtime_diagnostics else {}
                ),
                "runtime_diagnostics": args.runtime_diagnostics,
                "server_environment_unset": ["SERVER_PORT"],
            }
        if preset:
            plan["performance_preset"] = preset
            plan["design2"]["runtime_fields"].update(preset["client_fields"])
            if "design2_workload" in plan:
                plan["design2_workload"]["environment"].update(preset["environment"])
        print(json.dumps(plan, indent=2))
        return

    device, ib_port, node, _ = get_port(compute.get("device"), compute.get("ib_port"))
    app_cpus, bg_cpus, marks = choose_worker_pools(
        node, compute.get("allow_cross_numa", False), app_count=compute.get("app_cores"),
        background_count=compute.get("background_cores"), mark_count=compute.get("mark_cores"),
        reference=references,
    )
    if app in DESIGN2_ONLY_APPS:
        workload_environment = design2_workload_environment(
            app, timeout, len(app_cpus))
    if design2_settings:
        # The allocator may shrink an automatic pool to fit the NIC socket.
        # Export exactly the same owner range to every external participant.
        design2_settings = design2_with_workers(design2_settings, len(bg_cpus), marks)
        address = memory["address"]
    else:
        address = socket.gethostbyname(memory["address"])
        ip = ipaddress.IPv4Address(address)
        if ip.is_loopback or ip.is_multicast or ip.is_unspecified or int(ip) == 2**32 - 1:
            raise ValueError("memory.address must resolve to a reachable unicast IPv4 address")
        if address != memory["address"]:
            memory = dict(memory, address=address)
    config = {
        "server_count": count, "server_addr": address, "server_port": port,
        "server_buffer_size": remote_bytes, "client_buffer_size": local,
        "ib_device_name": device, "ib_port": ib_port,
        "exclusive_cache": 1, "optimized_evacuator": 1, "enable_eager_evict": 1,
        "remote_mapping": "range", "qp_count": 1,
        "max_thread_cnt": len(app_cpus), "evacuate_thread_cnt": len(bg_cpus),
        "mark_thread_cnt": marks, "ft_method": "ec_batch" if recipes else "none",
    }
    if recipes:
        config.update(server_addrs=",".join([address] * count),
                      server_ports=",".join(str(i) for i in range(port, port + count)),
                      ft_ec_data_shards=4, ft_ec_parity_shards=2, ft_standby_endpoint=6,
                      ft_small_object_cutoff=4096, ft_small_stripe_shard_size_bytes=262144)
    if design2_settings:
        config.update(design2_runtime_fields(design2_settings))
    if app == "llama" and profile == "full":
        template = (ROOT / "apps/llama/demo.config").read_text().splitlines()
        config = {**dict(line.split() for line in template if line and not line.startswith("#")), **config}
        if not design2_settings:
            config["local_resident_budget_bytes"] = local * 4 // 5

    if preset:
        config.update(preset["client_fields"])
    config.update(backup)
    check_memory("client", node, config)
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{app}-{profile}-", dir=output))
    print(f"Running {app} ({profile}); logs: {run}", flush=True)
    fetch = None
    if inputs and any(not input_is_ready(app, path) for path in inputs):
        fetch = [sys.executable, str(ROOT / "scripts/fetch_inputs.py"),
                 "--app", input_fetch_app(app), "--profile", profile,
                 "--data-dir", str(data)]
        run_logged(fetch, run / "inputs.log", cwd=ROOT, timeout=3600)
    build_command = build_command_for(
        build, targets, app, len(app_cpus), design2_settings)
    if not args.skip_build:
        run_logged(build_command, run / "build.log", cwd=ROOT, timeout=3600)
    binary = build / "benchmark" / relative
    required = [binary]
    if app == "wordcount":
        required.append(build / "benchmark/mapreduce/wordcount_native")
    for executable in required:
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"build the executable first: {executable}")
    print(f"CPU pools: app={len(app_cpus)} background={len(bg_cpus)} "
          f"mark={marks} numa={node}", flush=True)
    conf = run / "client.config"
    conf.write_text(config_text(config))
    if design2_settings:
        (run / "design2.json").write_text(json.dumps({
            "algorithm": design2_settings["algorithm"],
            "update_protocol": design2_settings["update_protocol"],
            "ec_layout": design2_settings["ec_layout"],
            "ec_data_shards": design2_settings["ec_data_shards"],
            "ec_parity_shards": design2_settings["ec_parity_shards"],
            "server_count": design2_settings["server_count"],
            "build_command": build_command,
            "servers": design2_settings["servers"],
            "server_configs": [
                {
                    "index": index,
                    "path": f"server-{index}.config",
                    "fields": design2_server_runtime_fields(
                        design2_settings, server, remote_bytes),
                }
                for index, server in enumerate(design2_settings["servers"])
            ],
            "failure_domains": design2_settings["failure_domains"],
            "replica_budgets": {
                key: design2_settings[key] for key in (
                    "ft_replica_memory_budget_bytes",
                    "ft_replica_bandwidth_budget_bytes_per_sec",
                    "ft_replica_message_budget_per_sec",
                )
            },
            "runtime_diagnostics": args.runtime_diagnostics,
            "server_environment": (
                {"FARLIB_RUNTIME_DIAGNOSTICS": "1"}
                if args.runtime_diagnostics else {}
            ),
            "server_environment_unset": ["SERVER_PORT"],
        }, indent=2) + "\n")
        for index, server in enumerate(design2_settings["servers"]):
            fields = design2_server_runtime_fields(
                design2_settings, server, remote_bytes)
            (run / f"server-{index}.config").write_text(config_text(fields))
        print(
            f"External memory mode: controller-managed "
            f"{design2_settings['server_count']} servers; "
            "wrote matching server configs (Algorithm 1, 2PC, QP 128, CQ 16384).",
            flush=True)

    excluded_prefixes = ("FARLIB_", "Fibre", "GAPBS_", "WORDCOUNT_")
    if app == "nq":
        excluded_prefixes += ("NHOP_",)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(excluded_prefixes) and key != "SERVER_PORT"}
    env.update(FibreWorkerCount=str(len(app_cpus)), FibreCpuSet=",".join(map(str, app_cpus)),
               FARLIB_SEPARATE_BACKGROUND_CLUSTER="1", FARLIB_BACKGROUND_CPU_BASE=str(bg_cpus[0]),
               FARLIB_PIN_RDMA_THREAD="0", FARLIB_RDMA_DEVICE=device)
    if args.runtime_diagnostics:
        env["FARLIB_RUNTIME_DIAGNOSTICS"] = "1"
    env.update(workload_environment)
    if preset:
        env.update(preset["environment"])
        (run / "performance-preset.json").write_text(
            json.dumps(preset, indent=2) + "\n")
        print(f"Client preset {preset['name']} (CQ {config['cq_entries']})", flush=True)
    chat_capture = run / "chat-response.txt"
    if app == "llama" and profile == "full":
        env["FARLIB_CAPTURE_CHAT_OUTPUT"] = str(chat_capture)
    cpus = ",".join(map(str, app_cpus + bg_cpus))
    prefix = ["numactl", f"--membind={node}", f"--physcpubind={cpus}"]
    command = prefix + [binary, conf]
    input_text = None
    native = None
    if app == "bfs":
        command += inputs
        env.update(GAPBS_BFS_VERIFY="1", GAPBS_BFS_SOURCE="2" if profile == "smoke" else "1",
                   GAPBS_BFS_REPETITIONS="1" if profile == "smoke" else "3")
    elif app == "nq":
        command += workload_arguments
    elif app in KVS_APPS:
        command += workload_arguments
    elif app == "wordcount":
        if profile == "smoke":
            env.update(FARLIB_WORDCOUNT_LOCAL_MAP_SHIFT="14", FARLIB_WORDCOUNT_GLOBAL_MAP_SHIFT="16")
        command += inputs + [len(app_cpus), 0, 0]
        native = run_logged(prefix + [build / "benchmark/mapreduce/wordcount_native", *inputs,
                                      len(app_cpus), 0, 0], run / "native.log",
                            cwd=run, env=env, timeout=timeout)
    elif app == "mg":
        if profile == "smoke":
            command.append(ROOT / "apps/mg/config/class-c.input")
    else:
        command += [inputs[0], "-z", inputs[1], "-t", 0, "-s", 1]
        if profile == "smoke":
            command += ["-m", "generate", "-n", 16, "-i", "Once upon a time"]
        else:
            command += ["-m", "chat", "-n", 128, "-y", "Answer clearly and briefly.",
                        "-i", "What is two plus two? Answer in one sentence."]
            input_text = "<end>\n"
    (run / "command.json").write_text(json.dumps(list(map(str, command)), indent=2) + "\n")
    if app in DESIGN2_ONLY_APPS:
        workload = design2_workload_plan(
            app, profile, build, inputs, local, timeout, data,
            len(app_cpus), design2_settings)
        workload.update(
            app=app, profile=profile, inputs=list(map(str, inputs)),
            input_fetch_command=list(map(str, fetch)) if fetch else None,
            build_targets=[target], command=list(map(str, command)),
            environment={
                key: value for key, value in env.items()
                if key.startswith(("FARLIB_", "Fibre", "NHOP_"))
            },
        )
        (run / "workload.json").write_text(
            json.dumps(workload, indent=2) + "\n")
    server_context = (nullcontext() if design2_settings else
                      server_group(memory, port, count, remote_bytes, run))
    with server_context:
        text = run_logged(command, run / "client.log", cwd=run, env=env,
                          timeout=timeout, input_text=input_text)
        try:
            if app == "mg" and f"MG_PARALLELISM fibres={len(app_cpus)} " not in text:
                raise ValueError(f"build MG with -DMG_UTHREAD_COUNT={len(app_cpus)} for this site")
            verify_result(app, profile, text, native)
        except ValueError as error:
            client_log = run / "client.log"
            raise ValueError(
                f"{error}\nOutput excerpt from {client_log}:\n"
                f"{log_excerpt(client_log)}\nFull log: {client_log}") from error
    transcript = (chat_capture.read_text(errors="replace")
                  if chat_capture.is_file() else None)
    print(f"PASS {app} {profile}: "
          f"{result_summary(app, profile, text, transcript)}")


if __name__ == "__main__":
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"reproduce: {error}")
