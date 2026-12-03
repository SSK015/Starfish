# MG

Build MG from the repository root. The compile-time worker count defaults
to 24. Set `MG_WORKERS` to match `max_thread_cnt` in your client config.

```sh
MG_WORKERS=8
bash scripts/build.sh --targets mg -- \
  -DSTARFISH_BUILD_MG=ON -DMG_UTHREAD_COUNT="$MG_WORKERS"
```

Use the same worker count for `FibreWorkerCount` when launching. The sample
above selects eight workers, and the existing value of your Starfish client
configuration should be set to match. Choose the count to suit the machine.

Set `CONFIG` to your Starfish client configuration. To run the standard NAS
Parallel Benchmarks Class C workload with reference verification, pass the
included input file.

```sh
build/benchmark/mg/mg "$CONFIG" apps/mg/config/class-c.input
```

Class C uses a `512 x 512 x 512` grid, 9 levels, and 20 iterations. The
benchmark prints `VERIFICATION SUCCESSFUL` when its final norm matches the
Class C reference within the benchmark's tolerance.

The optional second argument takes precedence over `./mg.input`. MG reports
a missing or invalid explicit input before starting the runtime. With neither
input, it runs Starfish's historical custom workload (`1024 x 1024 x 1024`,
10 levels, 5 iterations) and identifies it as class U before startup.
Class U workloads have no NPB reference verification.

An input contains the level count, the three grid dimensions on one line, the
iteration count, and eight debug integers. The bundled build supports grids up
to `1024 x 1024 x 1024` whose dimensions can be halved exactly at each level.

## EC split-object optimizations

For EC batch mode, compile with an object allocation size that uses split EC
storage. MG can use `-DMG_OBJECT_ALLOCATION_BYTES=8192` with the build wrapper.
Configure six active memory server endpoints for 4+2 EC and set the runtime
policies when launching the client.

```sh
FARLIB_EC_SPLIT_DIRECT_READ=1 FARLIB_EC_SPLIT_DIRECT_WRITE=1 \
FARLIB_EC_SPLIT_WRITE_BATCH=32 FARLIB_EC_SPLIT_GROUP_BATCH=8 \
  build/benchmark/mg/mg "$CONFIG" apps/mg/config/class-c.input
```

Direct access requires a compatible split object layout and registered client
memory. A healthy direct read fetches all four data fragments into the
destination. A direct write uses the registered object as the source for the
four data fragments. The runtime handles other layouts or degraded reads
through its existing paths.

## Embedded-server build

If MG is compiled with `STANDALONE`, it starts an embedded server using the
same explicit `CONFIG` file as the client. Supply a single-server configuration
whose server address points to this host, with its port and buffer sizes. The
regular command line remains `mg "$CONFIG" [mg.input]`.
