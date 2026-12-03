#!/usr/bin/env python3
"""Prepare and run one Starfish workload across a compute and memory host."""

import argparse
from contextlib import contextmanager
import ipaddress
import json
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
}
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
    },
}


def config_text(fields):
    for value in fields.values():
        if not str(value) or any(c.isspace() for c in str(value)):
            raise ValueError(f"invalid runtime configuration value {value!r}")
    return "".join(f"{key} {value}\n" for key, value in fields.items())


def read_site(path, app, profile):
    site = json.loads(path.read_text())
    compute, memory, paths = (site[key] for key in ("compute", "memory", "paths"))
    for key in ("ssh", "address", "server_binary", "device"):
        if not memory.get(key):
            raise ValueError(f"set memory.{key} in {path}")
    if not memory["server_binary"].startswith("/"):
        raise ValueError("memory.server_binary must be an absolute path on the memory host")
    if memory["ssh"].startswith("-"):
        raise ValueError("memory.ssh must be a host or SSH alias")
    tuning = site.get("profiles", {}).get(profile, {}).get(app, {})
    local, remote, workers = SIZES[profile][app]
    local = int(tuning.get("client_bytes", local))
    remote = int(tuning.get("server_bytes", remote))
    recipes = tuning.get("recipes", app == "wordcount" and profile == "full")
    endpoint_count = 7 if recipes else 1
    if recipes and app != "wordcount":
        raise ValueError("recipes only apply to Wordcount")
    port = int(memory.get("base_port", 19400))
    if not 1 <= port <= 65536 - endpoint_count or min(local, remote) < MIB:
        raise ValueError("invalid TCP port range or buffer sizes")
    if (memory.get("numa_node") is not None and int(memory["numa_node"]) < 0
            or int(memory.get("ib_port", 1)) <= 0):
        raise ValueError("invalid memory NUMA node or InfiniBand port")
    return compute, memory, paths, local, remote, workers, recipes, port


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
        "llama": ("model.bin", "tokenizer.bin"),
        "mg": (),
    }
    return [data / profile / name for name in paths[app]]


def launch(command, out, env, run, timeout, input_text=None):
    print(f"  {command[0]} → {out}", flush=True)
    with out.open("w") as stream:
        subprocess.run(list(map(str, command)), cwd=run, env=env, input=input_text,
                       text=True, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)
    return out.read_text(errors="replace")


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
        expected = "VERIFICATION SUCCESSFUL" if profile == "smoke" else "Custom workload (class U)"
        if expected not in text or "VERIFICATION FAILED" in text:
            raise ValueError("MG verification or workload check failed")
    elif app == "bfs":
        if "gapbs_bfs_verify status=pass " not in text:
            raise ValueError("BFS parent/depth verification failed")
        visited = 4158 if profile == "smoke" else 65608366
        if f"visited={visited} " not in text:
            raise ValueError("unexpected BFS reachable vertex count")
    else:
        marker = "Assistant:" if profile == "full" else "Once upon a time"
        _, found, after = text.partition(marker)
        response, timed, _ = after.partition("achieved tok/s:")
        if not found or not timed or not response.strip():
            raise ValueError("LLaMA output is missing")
        item = next((line for line in text.splitlines() if line.startswith("profile rdma read bytes:")), "")
        if not item or int(item.rsplit(":", 1)[-1]) <= 0:
            raise ValueError("LLaMA did not report far-memory reads")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--app", choices=tuple(TARGETS), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-build", action="store_true", help="use compatible binaries already in build_dir")
    args = parser.parse_args()
    app, profile = args.app, args.profile
    compute, memory, paths, local, remote_bytes, references, recipes, port = read_site(args.site, app, profile)
    build = Path(paths["build_dir"]).expanduser().resolve()
    data = (args.data_dir or Path(paths["data_dir"])).expanduser().resolve()
    output = Path(paths["output_dir"]).expanduser().resolve()
    count = 7 if recipes else 1
    inputs = paths_for_input(app, data, profile)
    target, relative = TARGETS[app]
    if recipes:
        target, relative = "wordcount_recipes", "mapreduce/wordcount_recipes"

    if args.dry_run:
        print(json.dumps({
            "app": app, "profile": profile, "target": target,
            "memory_host": memory["ssh"], "ports": list(range(port, port + count)),
            "client_bytes": local, "bytes_per_server": remote_bytes,
            "reference_workers": dict(zip(("app", "background", "mark"), references)),
            "inputs": [str(path) for path in inputs], "output_dir": str(output),
        }, indent=2))
        return

    device, ib_port, node, _ = get_port(compute.get("device"), compute.get("ib_port"))
    app_cpus, bg_cpus, marks = choose_worker_pools(
        node, compute.get("allow_cross_numa", False), app_count=compute.get("app_cores"),
        background_count=compute.get("background_cores"), mark_count=compute.get("mark_cores"),
        reference=references,
    )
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
        "remote_mapping": "range", "evict_batch_size": 65536, "qp_count": 1,
        "max_thread_cnt": len(app_cpus), "evacuate_thread_cnt": len(bg_cpus),
        "mark_thread_cnt": marks, "ft_method": "ec_batch" if recipes else "none",
    }
    if recipes:
        config.update(server_addrs=",".join([address] * count),
                      server_ports=",".join(str(i) for i in range(port, port + count)),
                      ft_ec_data_shards=4, ft_ec_parity_shards=2, ft_standby_endpoint=6,
                      ft_small_object_cutoff=4096, ft_small_stripe_shard_size_bytes=262144)
    if app == "llama" and profile == "full":
        template = (ROOT / "apps/llama/demo.config").read_text().splitlines()
        config = {**dict(line.split() for line in template if line and not line.startswith("#")), **config}
        config["local_resident_budget_bytes"] = local * 4 // 5

    check_memory("client", node, config)
    if any(not path.exists() for path in inputs):
        subprocess.run([sys.executable, str(ROOT / "scripts/fetch_inputs.py"), "--app", app,
                        "--profile", profile, "--data-dir", str(data)], check=True)
    targets = [target] + (["wordcount_native"] if app == "wordcount" else [])
    build_command = ["bash", str(ROOT / "scripts/build.sh"), "--build-dir", str(build),
                     "--targets", ",".join(targets)]
    if app == "mg":
        build_command.extend(["--", f"-DMG_UTHREAD_COUNT={len(app_cpus)}"])
    if not args.skip_build:
        subprocess.run(build_command, cwd=ROOT, check=True)
    binary = build / "benchmark" / relative
    required = [binary]
    if app == "wordcount":
        required.append(build / "benchmark/mapreduce/wordcount_native")
    for executable in required:
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"build the executable first: {executable}")
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{app}-{profile}-", dir=output))
    print(f"Logs and configs: {run}", flush=True)
    print(f"Application CPUs: {app_cpus}; background CPUs: {bg_cpus} ({marks} mark workers)", flush=True)
    conf = run / "client.config"
    conf.write_text(config_text(config))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("FARLIB_", "Fibre", "GAPBS_", "WORDCOUNT_")) and key != "SERVER_PORT"}
    env.update(FibreWorkerCount=str(len(app_cpus)), FibreCpuSet=",".join(map(str, app_cpus)),
               FARLIB_SEPARATE_BACKGROUND_CLUSTER="1", FARLIB_BACKGROUND_CPU_BASE=str(bg_cpus[0]),
               FARLIB_PIN_RDMA_THREAD="0", FARLIB_RDMA_DEVICE=device)
    cpus = ",".join(map(str, app_cpus + bg_cpus))
    prefix = ["numactl", f"--membind={node}", f"--physcpubind={cpus}"]
    command = prefix + [binary, conf]
    input_text = None
    timeout = 300 if profile == "smoke" else 3600
    native = None
    if app == "bfs":
        command += inputs
        env.update(GAPBS_BFS_VERIFY="1", GAPBS_BFS_SOURCE="2" if profile == "smoke" else "1",
                   GAPBS_BFS_REPETITIONS="1" if profile == "smoke" else "3")
    elif app == "wordcount":
        if profile == "smoke":
            env.update(FARLIB_WORDCOUNT_LOCAL_MAP_SHIFT="14", FARLIB_WORDCOUNT_GLOBAL_MAP_SHIFT="16")
        command += inputs + [len(app_cpus), 0, 0]
        native = launch(prefix + [build / "benchmark/mapreduce/wordcount_native", *inputs,
                                  len(app_cpus), 0, 0], run / "native.log", env, run, timeout)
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
    with server_group(memory, port, count, remote_bytes, run):
        text = launch(command, run / "client.log", env, run, timeout, input_text)
        if app == "mg" and f"MG_PARALLELISM fibres={len(app_cpus)} " not in text:
            raise ValueError(f"build MG with -DMG_UTHREAD_COUNT={len(app_cpus)} for this site")
        verify_result(app, profile, text, native)
    print(f"PASS {app} {profile}: {run / 'client.log'}")


if __name__ == "__main__":
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"reproduce: {error}")
