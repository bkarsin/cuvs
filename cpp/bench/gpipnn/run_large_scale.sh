#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Large-scale (100M / 1B rows) graph builds on one GPU from a host-resident dataset: out-of-core
# GPiPNN against CAGRA-ACE and CAGRA IVF-PQ, all through gpipnn_ooc_build (ooc_build.cu). Each
# build writes a DiskANN in-memory index that the Rust diskann-benchmark loads, so every graph is
# searched by the same CPU code as a DiskANN-built one. See LARGE_SCALE_RUNS.md.
#
# Usage: run_large_scale.sh <phase> [config ...]
#   build          compile gpipnn_ooc_build against the cuVS build tree
#   list           print the named configurations
#   gt             exact ground truth for $QUERIES over $BASE (first $ROWS rows) -> $GT_OUT
#   smoke          every named configuration on the first $SMOKE_ROWS rows, into $OUT_DIR/smoke
#   run [cfg ...]  the named configurations (default: all) at $ROWS rows, into $OUT_DIR/$SCALE
#
# Environment:
#   CUVS_REPO   the cuVS checkout (default: this script's checkout)
#   BUILD_DIR   its CMake build tree (default $CUVS_REPO/cpp/build)
#   ARCH        sm arch to compile for (default: what libcuvs's GPiPNN source was compiled for)
#   BASE        base vectors, .fbin (fp32) or .f16bin (fp16), header uint32 rows, uint32 dim
#   QUERIES     query vectors for `gt`, same layout
#   GT_OUT      ground-truth output for `gt` (default $OUT_DIR/$SCALE/groundtruth.ibin)
#   GT_K        ground-truth depth (default 100)
#   DATA_FILE   shared fp32 base + frozen-point file the DiskANN loader reads, created on the
#               first build and reused after (default $OUT_DIR/$SCALE/base_frozen.fbin)
#   OUT_DIR     results root (required for gt, smoke, run)
#   SCALE       label for this dataset size, e.g. 100m or 1b (default: derived from ROWS)
#   ROWS        rows of BASE to use (default: all)
#   SMOKE_ROWS  rows for `smoke` (default 10000000)
#   METRIC      l2 (default) or cosine
#   CHECK       rows sampled for the in-driver k-NN coverage check (default 10000; 0 = off)
#   MAXLEADERS  GPiPNN max_leaders override (default: library default 1000)
#   ACE_DISK    1 to let ACE spill partitions to $ACE_DIR (default 0; set 1 at 1B)
#   ACE_DIR     ACE scratch directory on fast local disk (default $OUT_DIR/$SCALE/ace_tmp)
#   DEVCAP_GIB  leave only this much device memory to the builder (default: all)
#   EXTRA       extra key=value arguments appended to every build
#   FORCE       1 to rebuild configurations that already have results

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUVS_REPO="${CUVS_REPO:-$(cd "${HERE}/../../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-${CUVS_REPO}/cpp/build}"
BIN="${BUILD_DIR}/gpipnn_ooc_build"
METRIC="${METRIC:-l2}"
CHECK="${CHECK:-10000}"
GT_K="${GT_K:-100}"
SMOKE_ROWS="${SMOKE_ROWS:-10000000}"
ACE_DISK="${ACE_DISK:-0}"

# name|arguments. GPiPNN configurations are the Cohere-10M sweep's best ones at search width 128
# (labels as in the sweep: R<degree> <fanout> lk<leafk> c<leaf>-<minleaf> mc<max_candidates>),
# so the same configuration's 10M recall is already known:
#   gp_r64        R64 4x8 lk2 c1024-64 mc96: recall 0.948 at 10M
#   gp_r128       R128 4x8 lk2 c1024-64 mc192: recall 0.990 at 10M
#   gp_r128_wide  R128 8x6 lk2 c4096-256 mc192: recall 0.995 at 10M, about 3x the build time
# The _w8 variants cap the prune's witnesses at 8 (max_witnesses). Out of core that made the 10M
# builds 1.4x (R64) and 1.7x (R128) faster, since without a cap the staged prune dominates; it
# cost Cohere-10M recall only at narrow search widths. Their recall is not in the 10M sweep.
# CAGRA uses an intermediate degree of 2x the output degree, its default.
CONFIGS=(
  "gp_r64|builder=gpipnn degree=64 fanout=4x8 leafk=2 leaf=1024 minleaf=64 mc=96"
  "gp_r64_w8|builder=gpipnn degree=64 fanout=4x8 leafk=2 leaf=1024 minleaf=64 mc=96 witness=8"
  "gp_r128|builder=gpipnn degree=128 fanout=4x8 leafk=2 leaf=1024 minleaf=64 mc=192"
  "gp_r128_w8|builder=gpipnn degree=128 fanout=4x8 leafk=2 leaf=1024 minleaf=64 mc=192 witness=8"
  "gp_r128_wide|builder=gpipnn degree=128 fanout=8x6 leafk=2 leaf=4096 minleaf=256 mc=192"
  "ace_r64|builder=ace degree=64 interdeg=128"
  "ace_r128|builder=ace degree=128 interdeg=256"
  "ivfpq_r64|builder=ivfpq degree=64 interdeg=128"
  "ivfpq_r128|builder=ivfpq degree=128 interdeg=256"
)

die() {
  echo "run_large_scale: $*" >&2
  exit 1
}

need() { [[ -n "${!1:-}" ]] || die "set $1"; }

config_args() {
  local want="$1" entry
  for entry in "${CONFIGS[@]}"; do
    if [[ "${entry%%|*}" == "${want}" ]]; then
      echo "${entry#*|}"
      return 0
    fi
  done
  die "unknown configuration ${want} (see: $0 list)"
}

scale_label() {
  if [[ -n "${SCALE:-}" ]]; then
    echo "${SCALE}"
  elif [[ -n "${ROWS:-}" ]]; then
    awk -v n="${ROWS}" 'BEGIN { if (n >= 1e9 && n % 1e9 == 0) printf "%db", n / 1e9;
                                else if (n >= 1e6) printf "%dm", n / 1e6; else printf "%d", n }'
  else
    echo "full"
  fi
}

detect_arch() {
  python3 - "${BUILD_DIR}/compile_commands.json" <<'EOF'
import json, re, sys
cmds = json.load(open(sys.argv[1]))
for c in cmds:
    if c["file"].endswith("gpipnn_build.cu"):
        m = re.search(r"arch=compute_(\w+),code=\[?sm_", c.get("command", ""))
        if m:
            print(m.group(1))
            break
EOF
}

host_info() {
  echo "host=$(hostname) date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cpu=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1) cores=$(nproc)"
  echo "mem_gib=$(free -g | awk '/^Mem:/ { print $2 }')"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/gpu=/'
  echo "cuvs=$(git -C "${CUVS_REPO}" rev-parse --short=12 HEAD)$(git -C "${CUVS_REPO}" diff --quiet || echo -dirty)"
}

# Runs one configuration into <root>/<name>/, appending its RESULT and CHECK lines to
# <root>/results.txt. Skips a configuration that already has an index unless FORCE=1.
run_config() {
  local root="$1" name="$2" rows="$3" args dir
  args="$(config_args "${name}")"
  dir="${root}/${name}"
  if [[ -f "${dir}/graph.diskann.index.build.json" && "${FORCE:-0}" != 1 ]]; then
    echo "${name}: already built (${dir}); FORCE=1 to rebuild"
    return 0
  fi
  mkdir -p "${dir}"
  local extra=()
  [[ -n "${rows}" ]] && extra+=("rows=${rows}")
  [[ -n "${DEVCAP_GIB:-}" ]] && extra+=("devcap_gib=${DEVCAP_GIB}")
  if [[ "${args}" == *builder=gpipnn* && -n "${MAXLEADERS:-}" ]]; then
    extra+=("maxleaders=${MAXLEADERS}")
  fi
  if [[ "${args}" == *builder=ace* ]]; then
    extra+=("ace_disk=${ACE_DISK}" "ace_dir=${ACE_DIR:-${root}/ace_tmp}/${name}")
  fi
  # EXTRA and the configuration's arguments are lists of key=value words.
  # shellcheck disable=SC2206
  extra+=(${EXTRA:-})
  echo "== ${name}: ${args} ${extra[*]}"
  local rc=0
  {
    host_info
    # shellcheck disable=SC2086
    "${BIN}" base="${BASE}" metric="${METRIC}" ${args} "${extra[@]}" check="${CHECK}" \
      out="${dir}/graph" format=diskann,ibin data="${DATA_FILE:-${root}/base_frozen.fbin}"
  } >"${dir}/build.log" 2>&1 || rc=$?
  grep -E "^(RESULT|CHECK|  stages|  groups)" "${dir}/build.log" || true
  {
    echo "# ${name} rc=${rc} $(head -1 "${dir}/build.log")"
    grep -E "^(RESULT|CHECK)" "${dir}/build.log" | sed "s/^/${name} /" || true
  } >>"${root}/results.txt"
  if [[ "${rc}" != 0 ]]; then
    echo "${name}: failed (rc ${rc}); last lines of ${dir}/build.log:"
    tail -5 "${dir}/build.log"
    if grep -q "Raise max_leaders" "${dir}/build.log"; then
      echo "${name}: a round-0 bucket is too large for the device; rerun with MAXLEADERS=2000 (or 4000)"
    fi
  fi
  return 0
}

phase="${1:-}"
shift || true
case "${phase}" in
  build)
    need CONDA_PREFIX
    ARCH="${ARCH:-$(detect_arch)}"
    [[ -n "${ARCH}" ]] || die "could not read the arch from ${BUILD_DIR}/compile_commands.json; set ARCH"
    echo "building gpipnn_ooc_build for sm_${ARCH} against ${BUILD_DIR}"
    BUILD_DIR="${BUILD_DIR}" ARCH="${ARCH}" "${HERE}/build_sift_bench.sh" ooc_build
    ;;
  list)
    for entry in "${CONFIGS[@]}"; do
      printf "%-14s %s\n" "${entry%%|*}" "${entry#*|}"
    done
    ;;
  gt)
    need BASE
    need QUERIES
    need OUT_DIR
    root="${OUT_DIR}/$(scale_label)"
    mkdir -p "${root}"
    rows_arg=()
    [[ -n "${ROWS:-}" ]] && rows_arg=("rows=${ROWS}")
    "${BIN}" base="${BASE}" "${rows_arg[@]}" builder=gt metric="${METRIC}" queries="${QUERIES}" \
      gt_out="${GT_OUT:-${root}/groundtruth.ibin}" gt_k="${GT_K}"
    ;;
  smoke)
    need BASE
    need OUT_DIR
    root="${OUT_DIR}/smoke"
    mkdir -p "${root}"
    [[ -x "${BIN}" ]] || die "${BIN} not built; run: $0 build"
    for entry in "${CONFIGS[@]}"; do
      DATA_FILE="${root}/base_frozen.fbin" run_config "${root}" "${entry%%|*}" "${SMOKE_ROWS}"
    done
    echo "results: ${root}/results.txt"
    ;;
  run)
    need BASE
    need OUT_DIR
    root="${OUT_DIR}/$(scale_label)"
    mkdir -p "${root}"
    [[ -x "${BIN}" ]] || die "${BIN} not built; run: $0 build"
    names=("$@")
    if [[ ${#names[@]} -eq 0 ]]; then
      for entry in "${CONFIGS[@]}"; do
        names+=("${entry%%|*}")
      done
    fi
    for name in "${names[@]}"; do
      run_config "${root}" "${name}" "${ROWS:-}"
    done
    echo "results: ${root}/results.txt"
    ;;
  *)
    sed -n '9,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
