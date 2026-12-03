"""InfiniBand port and physical CPU selection for the bandwidth demo."""

import os
from pathlib import Path
import re


def get_port(device=None, port=None):
    ib = Path("/sys/class/infiniband")
    active = []
    for entry in sorted(ib.glob("*/ports/[0-9]*")):
        name = entry.parent.parent.name
        index = int(entry.name)
        if (device is not None and name != device) or (port is not None and index != port):
            continue
        if (entry / "link_layer").read_text().strip() != "InfiniBand":
            continue
        if (entry / "state").read_text().split(":")[0].strip() == "4":
            active.append((name, index, entry))

    if not active:
        raise ValueError(f"no matching ACTIVE InfiniBand port (device={device}, port={port}); check ibstat")
    if len(active) > 1:
        ports = ", ".join(f"{name}:{i}" for name, i, _ in active)
        raise ValueError(f"multiple ACTIVE InfiniBand ports ({ports}); select --device and --ib-port")
    name, index, entry = active[0]
    rate_text = (entry / "rate").read_text().strip()
    rate = re.match(r"^(\d+(?:\.\d+)?)\s+Gb/sec\b", rate_text)
    if not rate or float(rate[1]) <= 0:
        raise ValueError(f"unknown negotiated rate for {name}:{index}: {rate_text}")
    node = int((ib / name / "device/numa_node").read_text())
    if node < 0:
        nodes = list(Path("/sys/devices/system/node").glob("node[0-9]*"))
        if len(nodes) != 1:
            raise ValueError(f"kernel reports no NIC NUMA node for {name} on this host")
        node = int(nodes[0].name[4:])
    return name, index, node, float(rate[1])


def _cpu_topology(numa_node, allow_cross_numa):
    cpus = Path("/sys/devices/system/cpu")
    local, other = [], []
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = cpus / f"cpu{cpu}"
        # All SMT siblings share the same kernel-provided list.
        cores[cpu] = (path / "topology/thread_siblings_list").read_text().strip()
        (local if (path / f"node{numa_node}").exists() else other).append(cpu)
    return local, local + (other if allow_cross_numa else []), cores


def _allocate_pools(local, app_candidates, cores, app_count, background_count):
    local_set = set(local)
    best = None
    for start in local:
        bg = list(range(start, start + background_count))
        if not local_set.issuperset(bg):
            continue
        used = {cores[c] for c in bg}
        if len(used) != len(bg):
            continue
        app = []
        for cpu in app_candidates:
            if cores[cpu] not in used:
                used.add(cores[cpu])
                app.append(cpu)
                if len(app) == app_count:
                    break
        if len(app) == app_count:
            rank = (sum(c not in local_set for c in app), app, start)
            if best is None or rank < best[0]:
                best = (rank, app, bg)
    return None if best is None else (best[1], best[2])


def choose_worker_pools(numa_node, allow_cross_numa=False, *, app_count=None,
                        background_count=None, mark_count=None, reference=(24, 10, 6)):
    """Size the pools within the allowed physical cores and the reference counts."""
    ref_app, ref_bg, ref_mark = reference
    local, candidates, cores = _cpu_topology(numa_node, allow_cross_numa)
    available = len({cores[c] for c in candidates})
    min_bg = max(2, (mark_count or 0) + 1)
    if (app_count is not None and app_count < 1
            or background_count is not None and background_count < min_bg
            or mark_count is not None and mark_count < 1):
        raise ValueError("need at least one application worker and "
                         "0 < mark workers < background workers")

    app_sizes = [app_count] if app_count is not None else range(1, min(available, ref_app) + 1)
    bg_sizes = ([background_count] if background_count is not None
                else range(min_bg, min(available, max(min_bg, ref_bg)) + 1))
    goal = min(ref_bg, max(min_bg, round(available * ref_bg / (ref_app + ref_bg))))
    sizes = [(app, bg) for app in app_sizes for bg in bg_sizes if app + bg <= available]
    # Use as many cores as the reference calls for and keep a similar pool
    # ratio when the process has a smaller affinity mask.
    sizes.sort(key=lambda counts: (-sum(counts), abs(counts[1] - goal), -counts[0]))
    for app_size, bg_size in sizes:
        pools = _allocate_pools(local, candidates, cores, app_size, bg_size)
        if pools is not None:
            marks = mark_count if mark_count is not None else max(
                1, min(bg_size - 1, round(bg_size * ref_mark / ref_bg)))
            return (*pools, marks)

    local_count = len({cores[c] for c in local})
    raise ValueError(f"cannot place worker pools with {available} allowed physical cores "
                     f"({local_count} on NIC NUMA node {numa_node}); "
                     "need disjoint application cores and consecutive NIC-local "
                     "background CPU IDs. Check affinity or adjust requested counts.")
