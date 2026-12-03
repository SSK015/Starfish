#!/usr/bin/env python3
"""Download and prepare versioned inputs for the Starfish reproducibility runner."""

import argparse
import bz2
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

from prepare_graph import prepare as prepare_graph

SOURCES = json.loads(Path(__file__).with_name("input_sources.json").read_text())
BLOCK_BYTES = 8 * 1024 * 1024


def digest(path, algorithm="sha256"):
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify(path, spec):
    if "size" in spec and path.stat().st_size != spec["size"]:
        raise ValueError(f"{path}: expected {spec['size']} bytes, found {path.stat().st_size}")
    for algorithm in ("sha256", "sha1", "md5"):
        if algorithm in spec and digest(path, algorithm) != spec[algorithm]:
            raise ValueError(f"{path}: {algorithm} checksum mismatch")


def download(spec, cache):
    path = cache / spec["filename"]
    if path.exists():
        verify(path, spec)
        return path
    part = path.with_name(path.name + ".part")
    if part.exists() and "size" not in spec:
        try:
            verify(part, spec)
        except ValueError:
            pass
        else:
            part.rename(path)
            return path
    if not part.exists() or "size" not in spec or part.stat().st_size < spec["size"]:
        # Keep .part after an interrupted transfer so a later call can resume.
        subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                        "--connect-timeout", "20", "--continue-at", "-",
                        "--output", str(part), spec["url"]], check=True)
    try:
        verify(part, spec)
    except ValueError:
        part.unlink()
        raise
    part.rename(path)
    return path


def copy_bytes(source, target, count):
    while count:
        block = source.read(min(count, BLOCK_BYTES))
        if not block:
            raise ValueError("Wikipedia XML ended before the selected slice")
        target.write(block)
        count -= len(block)


def prepare_wordcount(profile, output, cache, local_input, xml):
    spec = SOURCES["wikipedia"]
    expected = spec[profile]
    path = output / "wordcount.txt"
    if path.exists():
        verify(path, expected)
        return path
    if local_input is not None:
        local_input = local_input.resolve(strict=True)
        verify(local_input, expected)
        path.symlink_to(local_input)
        return path

    with tempfile.TemporaryDirectory(dir=output) as staging:
        prepared = Path(staging) / path.name
        if profile == "smoke" and xml is None:
            # Read the first 1 MiB of XML through a bounded compressed range.
            request = Request(spec["url"], headers={"Range": "bytes=0-8388607"})
            with urlopen(request, timeout=60) as response, bz2.BZ2File(response) as source:
                with prepared.open("wb") as target:
                    copy_bytes(source, target, expected["size"])
        else:
            if xml is None:
                xml = download(spec, cache)
            open_xml = bz2.open if xml.suffix == ".bz2" else open
            with open_xml(xml, "rb") as source, prepared.open("wb") as target:
                if profile == "smoke":
                    copy_bytes(source, target, expected["size"])
                else:
                    # The historical workload is 15 line-aligned 512 MiB slices
                    # from equal intervals in the 2019 dump, joined with newlines.
                    offsets = spec["offset_adjustments"]
                    interval = spec["xml_size"] // len(offsets)
                    for index, adjustment in enumerate(offsets):
                        source.seek(index * interval + adjustment)
                        copy_bytes(source, target, 512 * 1024 * 1024)
                        target.write(b"\n")
                    target.write(b"\n")
        verify(prepared, expected)
        prepared.rename(path)
    return path


def prepare_bfs(profile, output, cache):
    spec = SOURCES["graphs"][profile]
    path = output / "graph"
    if path.exists():
        count = (path / "shard-count").read_text().strip()
        if count != str(spec["shards"]) or any(
                not (path / f"edges.{index}").is_file() for index in range(spec["shards"])):
            raise ValueError(f"{path}: incomplete prepared graph")
        return path

    archive = download(spec, cache)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        prepared = Path(staging) / path.name
        rows = prepare_graph(archive, prepared, spec["shards"])
        if rows != spec["edge_rows"]:
            raise ValueError(f"{archive}: expected {spec['edge_rows']} edge rows, found {rows}")
        # SNAP does not expose a checksum for the full Friendster archive.
        metadata = {"source": spec["url"], "archive_sha256": spec.get("sha256") or digest(archive),
                    "edge_rows": rows, "shards": spec["shards"]}
        (prepared / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
        prepared.rename(path)
    return path


def full_model_files(staging, cache):
    spec = SOURCES["llama"]
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError
        import torch
        import sentencepiece
    except ImportError as error:
        raise ValueError("install huggingface_hub, PyTorch and sentencepiece for the full LLaMA profile") from error
    raw = cache / "llama-2-7b-chat"
    try:
        for filename in spec["weights"]:
            hf_hub_download(repo_id=spec["repo"], revision=spec["revision"],
                            filename=filename, local_dir=raw)
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        if status in (401, 403):
            raise ValueError("request access to Meta Llama 2 7B Chat, then run hf auth login") from error
        raise ValueError(f"could not fetch {filename} at the pinned Meta revision (HTTP {status})") from error

    # Meta publishes checksums with the original weight and tokenizer files.
    checksums = {}
    for manifest in ("checklist.chk", "tokenizer_checklist.chk"):
        for line in (raw / manifest).read_text().splitlines():
            checksum, filename = line.split()
            checksums[filename.lstrip("*")] = checksum.lower()
    for filename in ("consolidated.00.pth", "params.json", "tokenizer.model"):
        if filename not in checksums:
            raise ValueError(f"Meta checksum is missing for {filename}")
        verify(raw / filename, {"md5": checksums[filename]})

    exporter = cache / "llama2.c"
    exporter.mkdir(exist_ok=True)
    for filename in ("export.py", "model.py", "tokenizer.py"):
        download({"filename": filename, "url": spec["exporter"] + filename,
                  "sha256": spec["files"][filename]}, exporter)
    model = staging / "model.bin"
    subprocess.run([sys.executable, str(exporter / "export.py"), str(model),
                    "--meta-llama", str(raw), "--version", "0", "--dtype", "fp32"], check=True)
    tokenizer = staging / "tokenizer.model"
    shutil.copyfile(raw / tokenizer.name, tokenizer)
    subprocess.run([sys.executable, str(exporter / "tokenizer.py"),
                    "--tokenizer-model", str(tokenizer)], check=True)
    return model, staging / "tokenizer.bin"


def verify_llama(profile, model, tokenizer):
    expected = SOURCES["tiny_stories"] if profile == "smoke" else {"size": 26954711068}
    verify(model, expected)
    verify(tokenizer, {"sha256": SOURCES["llama"]["files"]["tokenizer.bin"]})
    if profile == "full":
        with model.open("rb") as stream:
            header = struct.unpack("<7i", stream.read(28))
        if header != (4096, 11008, 32, 32, 32, -32000, 2048):
            raise ValueError(f"{model}: expected the legacy FP32 Llama 2 7B layout")


def prepare_llama(profile, output, cache, local_model, local_tokenizer):
    model, tokenizer = (output / "model.bin", output / "tokenizer.bin")
    if model.exists():
        verify_llama(profile, model, tokenizer)
        return model, tokenizer
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        if local_model is not None:
            source = local_model.resolve(strict=True), local_tokenizer.resolve(strict=True)
        elif profile == "smoke":
            spec = SOURCES["llama"]
            source = download(SOURCES["tiny_stories"], cache), download(
                {"filename": tokenizer.name, "url": spec["exporter"] + tokenizer.name,
                 "sha256": spec["files"][tokenizer.name]}, cache)
        else:
            source = full_model_files(staging, cache)

        verify_llama(profile, *source)
        if profile == "full":
            spec = SOURCES["llama"]
            provenance = {
                "checkpoint_sha256": digest(source[0]),
                "tokenizer_sha256": spec["files"]["tokenizer.bin"],
                "source": "local import" if local_model else spec["repo"],
                "revision": None if local_model else spec["revision"],
                "exporter": None if local_model else spec["exporter"],
            }
            receipt = staging / "llama-source.json"
            receipt.write_text(json.dumps(provenance, indent=2) + "\n")
            receipt.replace(output / receipt.name)
        if tokenizer.exists():
            # An interrupted publication can leave the verified tokenizer.
            verify(tokenizer, {"sha256": SOURCES["llama"]["files"][tokenizer.name]})
        else:
            if source[1].parent == staging:
                source[1].rename(tokenizer)
            else:
                tokenizer.symlink_to(source[1])
        if source[0].parent == staging:
            source[0].rename(model)
        else:
            model.symlink_to(source[0])
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True, choices=("bfs", "wordcount", "llama", "mg", "bandwidth"))
    parser.add_argument("--profile", default="smoke", choices=("smoke", "full"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--input", type=Path, help="existing exact Wordcount corpus")
    parser.add_argument("--wiki-xml", type=Path, help="existing Wikimedia dump, XML or XML.BZ2")
    parser.add_argument("--model", type=Path, help="existing converted LLaMA model")
    parser.add_argument("--tokenizer", type=Path, help="matching existing tokenizer.bin")
    args = parser.parse_args()
    if (args.input or args.wiki_xml) and (args.app != "wordcount" or (args.input and args.wiki_xml)):
        parser.error("use at most one of --input and --wiki-xml with Wordcount")
    if (args.model or args.tokenizer) and not (args.app == "llama" and args.model and args.tokenizer):
        parser.error("--model and --tokenizer must be supplied together for LLaMA")
    if args.app in ("mg", "bandwidth"):
        print(f"{args.app}: no external input required")
        return

    root = args.data_dir.resolve()
    cache, output = root / ".downloads", root / args.profile
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.app == "wordcount":
            paths = (prepare_wordcount(args.profile, output, cache, args.input, args.wiki_xml),)
        elif args.app == "bfs":
            paths = (prepare_bfs(args.profile, output, cache),)
        else:
            paths = prepare_llama(args.profile, output, cache, args.model, args.tokenizer)
    for path in paths:
        print(path)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"fetch_inputs: {error}")
