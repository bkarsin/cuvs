#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
# Source this file to resolve the checkout, existing cuVS build, and standalone executable.
# Override GPIPNN_REPO, GPIPNN_BUILD_DIR, GPIPNN_BIN, GPIPNN_NVCC or GPIPNN_ARCH as needed.

GPIPNN_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPIPNN_REPO="${GPIPNN_REPO:-$(cd "${GPIPNN_ENV_DIR}/../../../.." && pwd)}"
GPIPNN_BUILD_DIR="${GPIPNN_BUILD_DIR:-${GPIPNN_REPO}/cpp/build}"
GPIPNN_BIN="${GPIPNN_BIN:-${GPIPNN_ENV_DIR}/build/gpipnn_standalone}"
GPIPNN_DATASETS="${GPIPNN_DATASETS:-/scratch}"

gpipnn_die() {
  echo "gpipnn_env: $*" >&2
  return 1
}

# Match the library's compiler and architecture rather than whichever nvcc is on PATH.
gpipnn_detect_nvcc() {
  local key value
  if [[ -f "${GPIPNN_BUILD_DIR}/CMakeCache.txt" ]]; then
    while IFS='=' read -r key value; do
      if [[ "${key}" == CMAKE_CUDA_COMPILER:FILEPATH && -x "${value}" ]]; then
        printf '%s\n' "${value}"
        return
      fi
    done < "${GPIPNN_BUILD_DIR}/CMakeCache.txt"
  fi
  if [[ -x "${CONDA_PREFIX:-}/bin/nvcc" ]]; then
    printf '%s\n' "${CONDA_PREFIX}/bin/nvcc"
  else
    command -v nvcc
  fi
}

gpipnn_detect_arch() {
  local flag=""
  if [[ -f "${GPIPNN_BUILD_DIR}/compile_commands.json" ]] && command -v python3 >/dev/null 2>&1; then
    flag="$(python3 - "${GPIPNN_BUILD_DIR}/compile_commands.json" <<'PY'
import collections
import json
import shlex
import sys
try:
    with open(sys.argv[1]) as source:
        entries = json.load(source)
    counts = collections.Counter()
    for entry in entries:
        args = entry.get('arguments') or shlex.split(entry.get('command', ''))
        flags = [arg for arg in args if arg.startswith('--generate-code=') and 'sm_' in arg]
        if not flags:
            continue
        if 'gpipnn' in entry.get('file', ''):
            print(' '.join(dict.fromkeys(flags)))
            break
        counts.update(flags)
    else:
        if counts:
            print(counts.most_common(1)[0][0])
except (OSError, ValueError):
    pass
PY
)"
  fi
  if [[ -z "${flag}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    local cap major minor suffix=""
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')" || true
    if [[ "${cap}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      major="${BASH_REMATCH[1]}"
      minor="${BASH_REMATCH[2]}"
      if (( major >= 9 )); then suffix="a"; fi
      flag="--generate-code=arch=compute_${major}${minor}${suffix},code=[sm_${major}${minor}${suffix}]"
    fi
  fi
  [[ -n "${flag}" ]] || return 1
  printf '%s\n' "${flag}"
}

# Compilation needs development headers; running an already-built binary does not.
gpipnn_check_env() {
  local ok=0
  [[ -d "${CONDA_PREFIX:-}/include" ]] || { gpipnn_die "activate the cuVS build environment (CONDA_PREFIX)"; ok=1; }
  [[ -f "${GPIPNN_REPO}/cpp/include/cuvs/neighbors/gpipnn.hpp" ]] || { gpipnn_die "no GPiPNN public header under GPIPNN_REPO"; ok=1; }
  [[ -f "${GPIPNN_BUILD_DIR}/libcuvs.so" ]] || { gpipnn_die "build cuVS first, or set GPIPNN_BUILD_DIR"; ok=1; }
  if [[ ! -f "${GPIPNN_BUILD_DIR}/_deps/rmm-build/librmm.so" &&
        ! -f "${CONDA_PREFIX:-}/lib/librmm.so" ]]; then
    gpipnn_die "RMM library missing from the cuVS build and CONDA_PREFIX/lib"
    ok=1
  fi
  [[ -x "${GPIPNN_NVCC:-}" ]] || { gpipnn_die "nvcc unavailable; set GPIPNN_NVCC"; ok=1; }
  [[ -n "${GPIPNN_ARCH:-}" ]] || { gpipnn_die "set GPIPNN_ARCH to the library's --generate-code flag"; ok=1; }
  return "${ok}"
}

gpipnn_init_build_env() {
  GPIPNN_NVCC="${GPIPNN_NVCC:-$(gpipnn_detect_nvcc || true)}"
  GPIPNN_ARCH="${GPIPNN_ARCH:-$(gpipnn_detect_arch || true)}"
  gpipnn_check_env
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  gpipnn_init_build_env || exit 1
  printf 'repo:  %s\nbuild: %s\nbin:   %s\nnvcc:  %s\narch:  %s\n' \
    "${GPIPNN_REPO}" "${GPIPNN_BUILD_DIR}" "${GPIPNN_BIN}" "${GPIPNN_NVCC}" "${GPIPNN_ARCH}"
fi
