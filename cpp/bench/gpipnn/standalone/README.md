# GPiPNN standalone benchmark

Build against an existing cuVS build from this checkout. Activate its build environment first
(`CONDA_PREFIX` and `PATH` must point to that environment), then run:

```bash
bash build.sh
bash test.sh
bash run.sh --dataset /data/gist --degree 64 --runs 3
bash run.sh --dataset /data/gist --runs 3 --skip-validation --nsys
```

`test.sh` generates a small float dataset and exact L2 ground truth, then checks host-input
construction, repeated builds, recall for both aligned and unaligned dimensions, and a larger
65,536-row build-only input to exercise repeated chunk transfers. The base stays in host memory
throughout construction; it is uploaded afterward for recall validation. The test needs Python 3
and a supported GPU. Pass benchmark arguments to `test.sh` to run your own dataset instead;
these runs also use `--host-data`.

Host input is the default in both the executable and runners. `--host-data` explicitly selects
the public host-input overload for out-of-core construction; `--device-data` selects the
device-resident builder. The console prints the selected input and NVTX build ranges name it.
Datasets no larger than `max_leaf_size` take the library's single-leaf device fallback; larger
datasets stream through host staging, with chunk counts determined by the library's planner.
The output graph stays on the GPU. Recall validation uploads the full base, reuses aligned rows,
and creates a padded CAGRA copy only when needed; both the dataset and graph must fit in GPU memory for validation. Use
`--skip-validation` to force build-only runs. If query or ground-truth files are missing,
validation is skipped automatically with an explanatory message.

Inputs are float `.fbin` matrices (two uint32 shape values followed by row-major float32 data)
or `.fvecs` matrices. A directory can contain `base.fbin`, `query.fbin`, and
`groundtruth.neighbors.ibin`; SIFT/GIST prefixed names and `.fvecs`/`.ivecs` companions are also
recognized. Ground truth uses int32 IDs and must match `--metric l2|cosine` (default: L2).

`bash run.sh --help` lists the current GPiPNN build controls and profiling options. Removed
worker/buffer-slot options are no longer passed. Build controls inherit the branch's
`gpipnn::index_params` defaults; if `--max-candidates` is omitted it is raised to the output degree
when needed. An explicit value is checked by GPiPNN.

Environment overrides:

| Variable | Default |
| --- | --- |
| `GPIPNN_REPO` | Checkout containing these scripts |
| `GPIPNN_BUILD_DIR` | `$GPIPNN_REPO/cpp/build` (existing cuVS build) |
| `GPIPNN_BIN` | `standalone/build/gpipnn_standalone` |
| `GPIPNN_NVCC` | Compiler recorded in the cuVS CMake cache, then environment/PATH |
| `GPIPNN_ARCH` | Native code flags from the cuVS compile database, then current GPU |

Run `bash gpipnn_env.sh` to check build prerequisites and print resolved settings.
`run.sh.bak` forwards to the current runner for compatibility.

With `--nsys`, capture starts at the `GPiPNN build` NVTX range and stops after all build
iterations. File loading, setup, and recall validation are excluded from the capture.
Look inside `GPiPNN host build iteration N` for the
worker streams' repeated host-to-device and device-to-host copies. The library does not add
named NVTX ranges for individual chunks.
