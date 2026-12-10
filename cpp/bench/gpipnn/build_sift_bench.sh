#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Compiles the standalone GPiPNN SIFT-1M benchmark against the in-tree libcuvs.so.
# The flags mirror what CMake uses for the gtest targets (cpp/build/compile_commands.json);
# nothing here touches the CMake build or the ctest suite.
#
# The `_deps/{rmm,raft}-*` paths all have to come before the conda ones, for both includes and
# libraries. The env ships its own RMM and RAFT and they are older than what CMake fetched:
#   - conda's RAFT lacks `raft::get_pointer_memory_info`, so `cuvs/neighbors/common.hpp` fails
#     to compile against it;
#   - RMM versions its symbols into an ABI namespace, so conda's headers emit `_RMM_26_10::`
#     calls while libcuvs.so exports `_RMM_26_12::`, and every one of them ends up undefined.
# The rmm-build rpath is also what spares the caller the `LD_PRELOAD` the gtest binaries need.
#
# Usage: [BUILD_DIR=...] [ARCH=...] cpp/bench/gpipnn/build_sift_bench.sh [source_stem]
#   source_stem defaults to sift_bench; scale_diag is the other program here.
# Output: cpp/build/gpipnn_<source_stem>

set -euo pipefail

STEM="${1:-sift_bench}"
# The GPU architecture to compile for, as in sm_<ARCH>; match what libcuvs was built for.
ARCH="${ARCH:-120a}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BUILD="${BUILD_DIR:-${REPO}/cpp/build}"
DEPS="${BUILD}/_deps"
CONDA_TARGETS="${CONDA_PREFIX}/targets/x86_64-linux/include"

# EXTRA_DEFS holds any number of flags, so it is left unquoted to split into them.
# shellcheck disable=SC2086
nvcc -forward-unknown-to-host-compiler \
  -DCCCL_DISABLE_PDL -DCUB_DISABLE_NAMESPACE_MAGIC -DCUB_IGNORE_NAMESPACE_MAGIC_ERROR \
  -DCUTLASS_NAMESPACE=cuvs_cutlass -DCUVS_BUILD_CAGRA_HNSWLIB -DCUVS_BUILD_MG_ALGOS \
  -DNVTX_ENABLED -DRAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO \
  -DRAFT_SYSTEM_LITTLE_ENDIAN=1 -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA \
  -DTHRUST_DISABLE_ABI_NAMESPACE -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP \
  -DTHRUST_IGNORE_ABI_NAMESPACE_ERROR -DRAFT_HIDE_DEPRECATION_WARNINGS \
  -DCUDA_API_PER_THREAD_DEFAULT_STREAM \
  -I"${REPO}/cpp/tests" \
  -I"${REPO}/cpp/src" \
  -I"${DEPS}/rmm-src/cpp/include" \
  -I"${DEPS}/rmm-build/include" \
  -I"${DEPS}/raft-src/cpp/include" \
  -I"${DEPS}/raft-build/include" \
  -I"${DEPS}/cccl-src/thrust" \
  -I"${DEPS}/cccl-src/libcudacxx/include" \
  -I"${DEPS}/cccl-src/cub" \
  -I"${DEPS}/hnswlib-src" \
  -I"${REPO}/cpp/include" \
  -I"${BUILD}/include" \
  -isystem "${CONDA_TARGETS}" \
  -isystem "${CONDA_TARGETS}/cccl" \
  -O3 -DNDEBUG -std=c++20 ${EXTRA_DEFS:-} \
  --generate-code=arch=compute_"${ARCH}",code=[sm_"${ARCH}"] \
  --expt-extended-lambda --expt-relaxed-constexpr \
  -Xcompiler=-Wno-deprecated-declarations -Xcompiler=-fopenmp -Xcompiler=-pthread \
  -x cu "${REPO}/cpp/bench/gpipnn/${STEM}.cu" \
  -L"${BUILD}" -lcuvs \
  -L"${DEPS}/rmm-build" -lrmm \
  -L"${CONDA_PREFIX}/lib" -lcublas -lcublasLt -lrapids_logger \
  -Wl,-rpath,"${BUILD}" -Wl,-rpath,"${DEPS}/rmm-build" -Wl,-rpath,"${CONDA_PREFIX}/lib" \
  -o "${BUILD}/gpipnn_${STEM}"

echo "built ${BUILD}/gpipnn_${STEM}"
