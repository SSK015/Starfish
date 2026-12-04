# Reproduce the bundled applications

Run the commands from the Starfish checkout on the compute host. The
[deployment guide](DEPLOYMENT.md) covers InfiniBand connectivity, lockable
memory, HugePages and how to build a compatible server on the memory host.

## Download inputs

The downloader uses Python 3.8 or later and `curl`. By default it stores
inputs in `data/smoke` or `data/full` and caches downloads in
`data/.downloads`. Use `--data-dir DIR` to place the files on another disk.
Interrupted archive downloads can resume. Downloads and generated inputs
stay outside Git.

```sh
python3 scripts/fetch_inputs.py --app wordcount --profile smoke
python3 scripts/fetch_inputs.py --app bfs --profile smoke
python3 scripts/fetch_inputs.py --app llama --profile smoke
```

| Application | Smoke input | Full input |
| --- | --- | --- |
| Wordcount | First 1 MiB of the archived English Wikipedia XML. The downloader reads a bounded compressed HTTP range. | The historical 7.50 GiB input reconstructed from fifteen 512 MiB slices of the 2019-02-01 XML. |
| BFS | SNAP ca-GrQc graph. | SNAP Friendster, converted into 32 input shards. |
| LLaMA | TinyStories 15M checkpoint and matching tokenizer for an inference check. | Meta Llama 2 7B Chat weights and matching tokenizer, converted to the legacy FP32 format. |
| MG | The included NPB Class C input. | MG's historical custom 1024³ grid and five iterations, provided by the compiled defaults. |

[The input manifest](../scripts/input_sources.json) records source URLs,
sizes, available upstream checksums, and the full Wordcount output SHA-256.
The Wordcount downloader verifies the reconstructed output before publishing
it. The full MG runner checks both residuals against the archived default-workload
reference (`rnm2=1.53587137116806717e-05`, `rnmu=9.88992103639334819e-02`),
even though NPB labels this custom size as class U. For Friendster,
SNAP provides row counts and a download but does not
publish an archive checksum. The downloader checks the archive size and
edge row count and records the observed archive SHA-256 in
`graph/source.json`. The new Friendster shards use round-robin partitioning.

- Wordcount uses the 2019-02-01 Wikimedia dump archived by Internet Archive.
  The compressed download is about 15.8 GB. [Archive metadata](https://archive.org/metadata/enwiki-20190201)
- BFS uses the Stanford SNAP files. The full compressed graph is about
  9.4 GB, and preparation needs additional space for the text shards.
  [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) · [Friendster](https://snap.stanford.edu/data/com-Friendster.html)
- The public LLaMA smoke model is about 61 MB. It exercises the binary
  input format and generation path. [TinyStories checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)

### Convert the full LLaMA model

Accept the Llama 2 license and request access on the official model page.
After approval, authenticate in the environment you will use for
conversion. [Meta Llama 2 7B Chat](https://huggingface.co/meta-llama/Llama-2-7b-chat)

```sh
hf auth login
python3 scripts/fetch_inputs.py --app llama --profile full
```

The Python environment needs `huggingface_hub`, PyTorch, NumPy and
`sentencepiece`. Allow more than 40 GB of free disk space and enough
RAM for FP32 conversion. The script uses the authenticated Hub client,
verifies Meta's original checksum files, and runs the pinned
`llama2.c` exporter. [Converter source](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb)

If you already have the inputs, use a verified local file. Keep the
originals at the supplied paths because local imports use symbolic links.

```sh
python3 scripts/fetch_inputs.py --app wordcount --profile full --input "$CORPUS"
python3 scripts/fetch_inputs.py --app llama --profile full --model "$MODEL" --tokenizer "$TOKENIZER"
```

For an existing uncompressed or bzip2-compressed 2019-02-01 Wikipedia
dump, use `--wiki-xml "$DUMP"` to reconstruct the full corpus without
fetching the archive again.

## Run across two hosts

Copy the sample site config and fill in your memory host's SSH destination,
reachable IPv4 address, RDMA device, and path to its built `server`. The
compute host uses SSH to start and stop the services, so check that the memory
host allows batch SSH login before running the command. Reserve the HugePages
listed by the preflight on the compute NIC's NUMA node.

```sh
cp scripts/reproduce.site.example.json scripts/reproduce.site.json
python3 scripts/reproduce.py --site scripts/reproduce.site.json --app bfs --profile smoke --dry-run
python3 scripts/reproduce.py --site scripts/reproduce.site.json --app bfs --profile smoke
```

Choose `--app wordcount`, `--app mg`, `--app bfs` or `--app llama`. The
runner prepares missing inputs and saves the effective configs and client
and server logs in the printed run directory. It saves download/build output
in `inputs.log` and `build.log`, then prints a short result on success. On
failure it prints the last 12 lines, the latest error it recognizes, and
the full log path. Pass
`--runtime-diagnostics` to include detailed cache teardown diagnostics in
`client.log`. The smoke presets reserve 16 MiB of local cache for BFS
and LLaMA, 64 MiB for Wordcount, and 2 GiB for MG. Their remote allocations
are 256 MiB each for BFS, LLaMA, and Wordcount and 32 GiB for MG.

The default exclusive cache uses ranked Design 1 backups with a budget of 10%
of the workload's all-local memory requirement. Set `remote_backup_budget_pct`
in the site JSON to any integer from 0 (off) to 100. A value under
`profiles.<profile>.<app>` overrides the site value. Full BFS, MG and LLaMA
use the reference footprints for Friendster, the 1024³ grid and the 7B
checkpoint. Set
`profiles.<profile>.<app>.workload_memory_bytes` for a different input, or use
0 to estimate the footprint from the peak simultaneous live allocations, as
the other presets do. The memory server's capacity bounds the resulting budget.
Pass `--runtime-diagnostics` to see the effective budget and the peak bytes
actually reserved.

You can set `compute.app_cores`, `compute.background_cores` and
`compute.mark_cores` to override automatic core allocation. Override cache
and endpoint capacities with `profiles.<profile>.<app>.client_bytes` and
`server_bytes`. Full Wordcount uses recipes with six active endpoints and
one standby. Set `profiles.full.wordcount.recipes` to false to use the
ordinary job with one endpoint, and size that endpoint for the workload.
To use binaries you have already built, pass `--skip-build`. For MG, build
it with `-DMG_UTHREAD_COUNT=N` using the planned application worker count.

Configurations with several logical endpoints on one memory
host exercise the code paths used for multiple endpoints. Physical node
failure requires independent memory hosts for the protected fragments.

Use `--profile full` for the historical inputs and larger workloads. The
site config controls thread placement, cache sizes and memory capacity.
Reproducing a particular performance result also requires matching that
run's hardware, placement, and cache and backup settings.
