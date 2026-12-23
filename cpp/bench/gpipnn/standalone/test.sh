#!/usr/bin/env bash

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:-/scratch/gist}"

for input in device host; do
  "${HERE}/run.sh" \
    --dataset "${DATASET}" \
    --input "${input}" \
    --degree 64 \
    --runs 3 \
    --nsys \
    --nsys-output "./gpipnn_${input}"
done
