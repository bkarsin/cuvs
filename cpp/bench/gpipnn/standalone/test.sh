#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
# With arguments, run a real-data benchmark, e.g. bash test.sh --dataset /data/gist --nsys.
# All builds use a host-resident float dataset. Without arguments, generate exact L2 truth.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# > 0 )); then
  exec bash "${HERE}/run.sh" --host-data "$@"
fi

DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gpipnn-standalone.XXXXXXXX")"
trap 'rm -rf -- "${DATA_DIR}"' EXIT
python3 - "${DATA_DIR}" <<'PY'
from array import array
from pathlib import Path
import random
import struct
import sys

# Cover both already-aligned rows (32) and rows needing CAGRA padding (34).
for dim in (32, 34):
    root = Path(sys.argv[1]) / str(dim)
    root.mkdir()
    rng = random.Random(137)
    n, nq, k = 2048, 32, 10
    base = [array('f', (rng.gauss(0, 1) for _ in range(dim))) for _ in range(n)]
    queries = [array('f', (rng.gauss(0, 1) for _ in range(dim))) for _ in range(nq)]
    truth = []
    for query in queries:
        distances = [sum((x-y)**2 for x, y in zip(row, query)) for row in base]
        truth.append(sorted(range(n), key=distances.__getitem__)[:k])

    def write(name, rows, fmt):
        with (root / name).open('wb') as target:
            target.write(struct.pack('<II', len(rows), len(rows[0])))
            for row in rows:
                target.write(struct.pack('<' + fmt * len(row), *row))

    write('base.fbin', base, 'f')
    write('query.fbin', queries, 'f')
    write('groundtruth.neighbors.ibin', truth, 'i')

# Missing either companion (or both) must automatically select build-only mode.
for missing in ('query', 'truth', 'both'):
    root = Path(sys.argv[1]) / ('missing-' + missing)
    root.mkdir()
    source = Path(sys.argv[1]) / '32'
    for name in ('base.fbin', 'query.fbin', 'groundtruth.neighbors.ibin'):
        if name == 'query.fbin' and missing in ('query', 'both'):
            continue
        if name == 'groundtruth.neighbors.ibin' and missing in ('truth', 'both'):
            continue
        (root / name).symlink_to(source / name)

# A larger build-only input exercises repeated round-zero transfers on current GPUs.
root = Path(sys.argv[1]) / 'streaming'
root.mkdir()
n, dim = 65536, 64
with (root / 'base.fbin').open('wb') as target:
    target.write(struct.pack('<II', n, dim))
    for _ in range(n):
        array('f', (rng.uniform(-1, 1) for _ in range(dim))).tofile(target)
PY

# Keep the base in host memory throughout construction; upload only for recall validation.
for dim in 32 34; do
  bash "${HERE}/run.sh" --dataset "${DATA_DIR}/${dim}" --degree 32 --runs 2 \
    --itopk 256 --min-recall 0.9
done
for missing in query truth both; do
  output="$(bash "${HERE}/run.sh" --dataset "${DATA_DIR}/missing-${missing}" --degree 32)"
  printf '%s\n' "${output}"
  [[ "${output}" == *"validation: skipped"* ]]
  [[ "${output}" == *"run 1:"* ]]
done
# Exercise default host input with multiple chunks and no companion files.
bash "${HERE}/run.sh" --dataset "${DATA_DIR}/streaming/base.fbin" --degree 64 \
  --skip-validation
