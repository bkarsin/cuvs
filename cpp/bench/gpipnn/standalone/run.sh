#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../portable/gpipnn_env.sh
source "${HERE}/gpipnn_env.sh"
gpipnn_check_env || exit 1

BIN="${GPIPNN_BUILD_DIR}/gpipnn_standalone"
[[ -x "${BIN}" ]] || {
  echo "missing ${BIN}; run ${HERE}/build.sh first" >&2
  exit 2
}

usage() {
  cat <<EOF
usage: $0 --dataset <dataset.fbin|dataset_dir> [--degree N] [--runs N]
          [--k N] [--itopk N] [--min-recall R]
          [--num-workers N] [--num-cpu-buffer-slots N]
          [--num-pinned-buffer-slots N] [--num-gpu-buffer-slots N]
          [--cpu-buffer-size BYTES] [--pinned-buffer-size BYTES]
          [--gpu-buffer-size BYTES]
          [--nsys] [--nsys-output PREFIX] [--gpu-metrics-frequency HZ]

  --num-workers N              CPU worker threads (default: 5)
  --num-cpu-buffer-slots N     pageable-host buffer slots (default: 5)
  --num-pinned-buffer-slots N  pinned-host buffer slots (default: 5)
  --num-gpu-buffer-slots N     device buffer slots (default: 3)
  --cpu-buffer-size BYTES      bytes per pageable-host slot (script default: 1 GiB)
  --pinned-buffer-size BYTES   bytes per pinned-host slot (script default: 512 MiB)
  --gpu-buffer-size BYTES      bytes per device slot (script default: 8 GiB)
  --nsys                     profile with CUDA/NVTX tracing, GPU metrics, and GPU memory usage
  --nsys-output PREFIX       report prefix (default: ./gpipnn_standalone_nsys)
  --gpu-metrics-frequency HZ GPU metric sampling rate (default: 10000)
EOF
}

USE_NSYS=0
NSYS_OUTPUT="${PWD}/gpipnn_standalone_nsys"
GPU_METRICS_FREQUENCY=10000
DEFAULT_PIPELINE_ARGS=(
  --num-workers 5
  --num-cpu-buffer-slots 5
  --num-pinned-buffer-slots 5
  --num-gpu-buffer-slots 3
  --cpu-buffer-size "$((2 ** 30))"
  --pinned-buffer-size "$((2 ** 29))"
  --gpu-buffer-size "$((2 ** 32))"
)
PROGRAM_ARGS=()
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
    --help)
      usage
      exit 0
      ;;
    *)
      PROGRAM_ARGS+=("$1")
      shift
      ;;
  esac
done

if (( USE_NSYS == 1 )); then
  command -v nsys >/dev/null 2>&1 || {
    echo "nsys is unavailable; install or load Nsight Systems" >&2
    exit 2
  }
  # OS-runtime tracing can initialize profiler TLS while a CPU worker holds the queue mutex,
  # delaying GPU submissions and introducing artificial gaps in the pipeline.
  exec nsys profile \
    --trace=cuda,nvtx \
    --cuda-memory-usage=true \
    --sample=none \
    --cpuctxsw=none \
    --gpu-metrics-devices=cuda-visible \
    --gpu-metrics-frequency="${GPU_METRICS_FREQUENCY}" \
    --force-overwrite=true \
    --output="${NSYS_OUTPUT}" \
    "${BIN}" "${DEFAULT_PIPELINE_ARGS[@]}" "${PROGRAM_ARGS[@]}"
fi

exec "${BIN}" "${DEFAULT_PIPELINE_ARGS[@]}" "${PROGRAM_ARGS[@]}"
