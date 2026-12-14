# Large-scale graph builds: out-of-core GPiPNN vs. CAGRA-ACE, CAGRA IVF-PQ and CPU DiskANN

Instructions for running the 100M- and 1B-row comparison on a single-GPU node with large host
memory. Graph quality is measured by the CPU DiskANN (Rust) `diskann-benchmark` search, as in the
"Vamana build CPU vs. GPU" study, so every builder's graph goes through one search path.

## What to measure

For each builder and configuration, at 100M rows and then at 1B rows of 768-d data:

- **Build time:** `build_s` on the `RESULT` line. It excludes reading the vectors and writing the
  graph.
- **Peak device memory** added by the build: `device_peak_added_gib`.
- **Peak host memory:** `host_rss_peak_gib`, which includes the dataset, and `host_added_gib`, the
  build's own allocations on top of it.
- **Search quality**, through `diskann-benchmark`:
  - recall@10 at each search width;
  - mean distance computations per query;
  - optionally QPS, measured on one socket.
- **The same for CPU DiskANN builds** of the same rows, built and searched with your existing
  DiskANN sweep tooling.

## 1. Code and build

The code is the `gpipnn_ooc_build` branch of `github.com/bkarsin/cuvs`. Out-of-core GPiPNN went
in at commit `56dadf296`, and the driver and this kit are the commit after it.

1. Build cuVS from that checkout as a CMake build tree (`<checkout>/cpp/build`). Do this the same
   way as for the Pareto kit, which uses the `gpipnn_core` branch, but use this branch instead.
   - For example, `./build.sh libcuvs -n` in the conda env from `conda/environments/`.
   - Build on the target GPU node so the native architecture is picked up, or pass
     `--gpu-arch=...`.
2. Compile the driver against that build tree, with the same conda env activated:

   ```bash
   export CUVS_REPO=/path/to/cuvs          # the checkout
   export BUILD_DIR=$CUVS_REPO/cpp/build   # its build tree
   $CUVS_REPO/cpp/bench/gpipnn/run_large_scale.sh build
   ```

   This reads the GPU architecture libcuvs was compiled for from `compile_commands.json`, so a
   mismatch can't happen silently. It produces `$BUILD_DIR/gpipnn_ooc_build`.

All the steps below go through `cpp/bench/gpipnn/run_large_scale.sh`. `run_large_scale.sh list`
prints the named configurations, and the header of the script documents every environment
variable.

## 2. Data

- **Base:** one file of 768-d vectors with an 8-byte header (uint32 rows, uint32 dim).
  - `.fbin` is fp32; it's converted to fp16 on load.
  - `.f16bin` or `.hbin` is fp16.
  - All builders receive the same fp16 rows.
  - `ROWS=100000000` takes the first 100M rows of a larger file, so one 1B file can serve both
    scales.
- **Queries:** a few thousand to 10,000 queries in the same layout (`.fbin` or `.f16bin`). They
  shouldn't be in the base, or else use `search_n 11`, as in the existing sweeps.
- **Ground truth:** if there's no published ground truth for exactly these rows, compute it here.
  The GPU brute-force kit tool can't hold 100M+ rows on the device, so this one streams the base
  through the GPU:

  ```bash
  BASE=... QUERIES=... ROWS=100000000 OUT_DIR=/scratch/.../ooc METRIC=l2 \
    run_large_scale.sh gt          # -> $OUT_DIR/100m/groundtruth.ibin, k = 100
  ```

  - It computes in fp32 and writes the Big-ANN layout: int32 (queries, k), then int32 ids, then
    float distances.
  - On Cohere-10M it reproduced the published ground truth exactly at top-10 (99.994% at top-100,
    where the differences are distance ties) in 6 s.
  - Expect a few minutes at 100M and under an hour at 1B. Reading the base file usually dominates.

## 3. Node requirements

Host memory is the binding constraint. The estimates below are per row:

- GPiPNN holds the fp16 data (1,536 B), its candidate reservoirs (10 B × `mc`) and the graph
  (4 B × degree), plus 1–2 GiB of fixed overhead.
- For `METRIC=cosine`, add another 1,536 B per row for the normalized copy.
- CAGRA's figures are rougher; record the measured peak.

| Configuration | Host RAM, 100M | Host RAM, 1B |
|---|---|---|
| `gp_r64`, `gp_r64_w8` (mc 96) | about 260 GiB | about 2.5 TiB |
| `gp_r128`, `gp_r128_w8`, `gp_r128_wide` (mc 192) | about 370 GiB | about 3.6 TiB |
| `ace_r64` / `ace_r128` (in memory) | about 170–240 GiB | about 1.7–2.3 TiB, or less with `ACE_DISK=1` |
| `ivfpq_r64` / `ivfpq_r128` | about 300–400 GiB | about 3–4 TiB, and very slow; optional |

- **Device:** any single GPU works. GPiPNN sizes its working set from the free device memory.
  `DEVCAP_GIB=<x>` emulates a smaller card.
- **Disk:**
  - The DiskANN loader needs an fp32 data file with the base rows plus one frozen point: 307 GB at
    100M, or 3.07 TB at 1B. It's written once per scale and shared by every index.
  - Each configuration writes its graph twice, as a DiskANN index and as a raw `.ibin`, at 4 B ×
    degree per row each: 26–51 GB at 100M and 256–512 GB at 1B.
  - ACE in disk mode needs scratch of about 2× the fp16 dataset on fast local disk (`ACE_DIR`).
    ACE also switches to disk mode by itself when its estimate exceeds 80% of available host
    memory, so set `ACE_DIR` even without `ACE_DISK=1`. The driver reads the graph back from
    there and deletes ACE's scratch files when it's done.
- **Search at 1B:** DiskANN holds the fp32 data and the graph in memory, which needs about 3.3–3.6
  TB. If your `diskann-benchmark` accepts fp16 data (`"data_type": "float16"`), an fp16 data file
  would halve that. The driver writes fp32 only, as the existing sweeps do.

Rough durations, for Slurm time limits:

| Step | 100M | 1B |
|---|---|---|
| Load base (fp32 file) | 3–10 min, disk-bound | 30–90 min |
| Data file, first build only | the same again | the same again |
| `gp_r64` / `gp_r128` build | 3–10 min (the `_w8` variants about 1.5× faster) | 40–120 min |
| `gp_r128_wide` build | about 3× `gp_r128` | 100M only |
| ACE build | 15–60 min | 2–8 h |
| IVF-PQ build | 15–60 min | many hours; optional |
| `CHECK=10000` | 1–3 min | 15–30 min; use `CHECK=2000` |
| Ground truth | a few min | under an hour |
| CPU DiskANN build, 112 cores | about 1.5 h (R64 L64), about 6–7 h (R128 L192) | days |

## 4. Runs

Run these in order, checking each step before starting the next.

1. **Smoke test on a 10M slice.** It takes about 10–20 minutes, and validates the build, the
   memory accounting, the index format and the search hookup before any big job.

   ```bash
   BASE=<the 100M or 1B file> OUT_DIR=/scratch/.../ooc run_large_scale.sh smoke
   ```

   - Results go to `$OUT_DIR/smoke/<cfg>/`, with a summary in `$OUT_DIR/smoke/results.txt`.
   - Search two or three of the indexes, using ground truth computed with `ROWS=10000000`.
   - If the data is Cohere-like, the GPiPNN configurations should land near their Cohere-10M
     recall at search width 128: about 0.95 for `gp_r64`, 0.99 for `gp_r128` and 0.995 for
     `gp_r128_wide`.
   - The `_w8` variants cap the prune's witnesses at 8. Out of core at 10M that made the build
     1.4× (R64) to 1.7× (R128) faster, because without the cap the staged prune dominates, and
     the gap grows with scale. Their recall isn't in the 10M sweep, so compare each with its
     uncapped version here. Earlier CAGRA-search checks on Cohere-10M showed a loss only at narrow
     widths (0.869 against 0.880 at width 32, none from width 64 up).

2. **100M, all configurations:**

   ```bash
   BASE=... ROWS=100000000 OUT_DIR=/scratch/.../ooc run_large_scale.sh run
   # or a subset, one job each:
   BASE=... ROWS=100000000 OUT_DIR=/scratch/.../ooc run_large_scale.sh run gp_r64 gp_r128
   ```

   - Each configuration skips itself if it has already been built (`FORCE=1` rebuilds), so a
     killed job can simply be resubmitted.
   - Give each builder its own job, or run them sequentially on an otherwise idle node. Concurrent
     builds distort both the times and the memory peaks.

3. **1B:** run `gp_r64_w8` first, then `gp_r128_w8` if the node has the memory, then
   `ace_r64` with `ACE_DISK=1`. The uncapped `gp_r64` and `gp_r128` are worth running if the
   smoke and 100M results show the witness cap costing recall. IVF-PQ at 1B is optional.

   ```bash
   BASE=... ROWS=1000000000 OUT_DIR=/scratch/.../ooc ACE_DISK=1 ACE_DIR=/local/nvme/ace \
     CHECK=2000 run_large_scale.sh run gp_r64_w8 gp_r128_w8 ace_r64
   ```

4. **CPU DiskANN** on the same rows, with your existing sweep tooling:
   - At 100M, the Cohere-10M winners: R64 L64 for about 0.95, and R128 L192 for about 0.99.
   - At 1B, only if the time budget allows: R64 L64.

## 5. Searching the GPU-built graphs

Every configuration directory has:

| File | Contents |
|---|---|
| `graph.diskann.index` | DiskANN in-memory index (see below) |
| `graph.diskann.index.data` | symlink to the shared fp32 data file (`$OUT_DIR/<scale>/base_frozen.fbin`) |
| `graph.diskann.index.build.json` | builder, rows, degree, `build_s`, memory peaks, medoid |
| `graph.graph.ibin` | raw fixed-degree graph: int32 rows, int32 degree, uint32 ids |
| `build.log` | full driver output: node info, the `RESULT`/`CHECK` lines, GPiPNN stage times |

The index layout is the one `gpipnn_vamana_build` writes for `gv_sweep.py`:

- the header holds `start = n` and one frozen point;
- the frozen point is a copy of the medoid row, appended as row n of the data file;
- its out-edges are the medoid itself plus the medoid's own edges;
- the medoid is computed exactly as that driver computes it, with ties going to the lower id.

So search them exactly as `gv_sweep.py search_one` does:

```json
{"source": {"index-source": "Load", "data_type": "float32", "distance": "squared_l2",
            "load_path": "<OUT_DIR>/<scale>/<cfg>/graph.diskann.index"},
 "search_phase": {"search-type": "topk", "queries": "...", "groundtruth": "...",
                  "reps": 3, "num_threads": [<all>],
                  "runs": [{"search_n": 10, "search_l": [<widths>], "recall_k": 10}]}}
```

- Use the same search widths, repetitions and threads as the CPU DiskANN sweep.
- Report recall@10 and mean distance computations per query at each width, as in the canvas.
- QPS needs socket-pinned runs to be meaningful.

## 6. What to report

One table per scale. Each row is a builder and configuration, with these columns:

- `build_s`;
- `device_peak_added_gib`;
- `host_rss_peak_gib`;
- the GPiPNN stage line, from `build.log`;
- recall@10 and distance computations per query at search widths 32, 64, 128 and 256;
- the node: CPU model and cores, RAM, GPU.

Also report CPU DiskANN's build time and peak RSS at the matching degree and build width.

Summarize as build time and host memory needed to reach recall@10 ≥ 0.95, 0.99 and 0.995 at
width 128, as in the canvas, and the speedup over CPU DiskANN at each target.

## 7. Notes and troubleshooting

- **`CHECK ... knn_recall@10`** is a searcher-free sanity check: the fraction of each sampled row's
  exact 10 nearest neighbours present in its graph list.
  - Pruned graphs drop near neighbours on purpose, and CAGRA's graphs keep fewer of them at
    degree 128 than at 64. So the value is not a quality ranking across builders.
  - Use it to catch a broken build (near 0), and to compare one configuration across scales (it
    shouldn't drop sharply from 10M to 100M).
- **`Raise max_leaders`** aborts a GPiPNN build right after round 0, before any long work. It means
  one top-level bucket is too big for the device: the data is skewed, with Cohere's largest
  bucket about 44× the mean. Rerun with `MAXLEADERS=2000`, or 4000. The script prints this hint.
  It's most likely at 1B or on smaller cards.
- **Graphs are deterministic:** for a given seed (`EXTRA="seed=<n>"`), GPiPNN gives the same
  graph whatever the device memory. That's tested against the in-core build, so `DEVCAP_GIB`
  runs need only be timed, not searched again.
- **Pinned memory:** GPiPNN pins a few GiB of host memory (`cudaHostAlloc`). If a container caps
  locked memory, raise it. Pinning stalls under heavy memory pressure, so don't run on a node
  whose page cache is being thrashed by another job.
- **`LD_PRELOAD` and `LD_LIBRARY_PATH`:** the driver finds libcuvs and RMM through its rpath. If
  an inherited `LD_PRELOAD` or `LD_LIBRARY_PATH` points at another RMM or cuVS build, symbol
  errors show up at startup. Unset those variables.
- **Extra GPiPNN parameters** pass through `EXTRA`, for example `EXTRA="witness=8 hb=14 alpha=1.2"`.
  The driver's full option list is at the top of `cpp/bench/gpipnn/ooc_build.cu`.
