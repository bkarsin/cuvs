#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=gpipnn_env.sh
source "${HERE}/gpipnn_env.sh"

BIN="${GPIPNN_BIN}"
usage() {
  cat <<EOF
usage: $0 --dataset <dataset.fbin|dataset_dir> [--degree N] [--runs N]
          [--k N] [--itopk N] [--min-recall R]
          [--host-data|--device-data] [--skip-validation] [--metric l2|cosine]
          [--max-candidates N] [--leaf-degree N] [--hash-bits N]
          [--min-leaf-size N] [--max-leaf-size N] [--max-leaders N]
          [--leader-fraction F] [--fanout-level0 N] [--fanout-level1 N]
          [--max-rounds N] [--alpha F] [--max-witnesses N]
          [--leaf-batch-mib N] [--dataset-max-abs F] [--seed N]
          [--nsys] [--nsys-output PREFIX] [--gpu-metrics-frequency HZ]

  Build parameters use this branch's gpipnn::index_params defaults, except
  --max-witnesses defaults to 8. Passing it explicitly overrides that value.
  --host-data                stream the base from host memory (default)
  --device-data              upload the full base before construction
  --skip-validation          build only; query/ground-truth files are not required
  Recall validation requires GPU space for the full dataset and graph.
  Validation is skipped automatically if query or ground-truth files are missing.
  Ground truth must match --metric (default: l2).
  --nsys                     profile with CUDA/NVTX tracing, GPU metrics, and GPU memory usage
                             capture only the GPiPNN build iterations
  --nsys-output PREFIX       report prefix (default: ./gpipnn_standalone_nsys)
  --gpu-metrics-frequency HZ GPU metric sampling rate (default: 10000)
EOF
}

USE_NSYS=0
NSYS_OUTPUT="${PWD}/gpipnn_standalone_nsys"
GPU_METRICS_FREQUENCY=10000
PROGRAM_ARGS=(--max-witnesses 8)
while (( $# > 0 )); do
  case "$1" in
    --nsys)
      USE_NSYS=1
      shift
      ;;
    --nsys-output)
      (( $# >= 2 )) || { echo "--nsys-output requires a value" >&2; exit 2; }
      NSYS_OUTPUT="$2"
      shift 2
      ;;
    --gpu-metrics-frequency)
      (( $# >= 2 )) || { echo "--gpu-metrics-frequency requires a value" >&2; exit 2; }
      GPU_METRICS_FREQUENCY="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      PROGRAM_ARGS+=("$1")
      shift
      ;;
  esac
done

[[ -x "${BIN}" ]] || {
  echo "missing ${BIN}; run ${HERE}/build.sh first" >&2
  exit 2
}

if (( USE_NSYS == 1 )); then
  command -v nsys >/dev/null 2>&1 || {
    echo "nsys is unavailable; install or load Nsight Systems" >&2
    exit 2
  }
  # Capture all build iterations, excluding file loading, setup, and recall validation.
  exec nsys profile \
    --capture-range=nvtx \
    --nvtx-capture="GPiPNN build" \
    --capture-range-end=stop \
    --cuda-memory-usage=true \
    --gpu-metrics-devices=cuda-visible \
    --gpu-metrics-frequency="${GPU_METRICS_FREQUENCY}" \
    --force-overwrite=true \
    --output="${NSYS_OUTPUT}" \
    "${BIN}" "${PROGRAM_ARGS[@]}"
    #--trace=cuda,nvtx \
    #--sample=none \
    #--cpuctxsw=none \
fi

exec "${BIN}" "${PROGRAM_ARGS[@]}"
