/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Standalone real-data evaluation of the GPiPNN graph builder against CAGRA's NN-descent graph
 * at matched output degree, on SIFT-1M.
 *
 * This is deliberately not part of the ctest suite: it needs a dataset on disk and takes minutes.
 * Build it by hand against the in-tree libcuvs.so (paths mirror the flags CMake uses for the
 * gtest targets; see cpp/build/compile_commands.json):
 *
 *   nvcc -std=c++20 -O3 --expt-extended-lambda --expt-relaxed-constexpr \
 *        --generate-code=arch=compute_120a,code=[sm_120a] \
 *        -I cpp/include -I cpp/build/include -I cpp/tests \
 *        -I cpp/build/_deps/cccl-src/... \
 *        cpp/bench/gpipnn/sift_bench.cu -L cpp/build -lcuvs -o gpipnn_sift_bench
 *
 * Usage: gpipnn_sift_bench [dataset_dir] [scale] [key=value ...]
 *
 * The keys drive the prune ablation and the optional stage-level diagnostics:
 *
 *   mc=<n>          max_candidates, i.e. the HashPrune reservoir capacity (default 128)
 *   alpha=<f>       occlusion threshold (default 1.2)
 *   witness=<n>     max_witnesses, reservoirs DirectEdgePrune scans per row (default 0 = all)
 *   leafocc=<f>     leaf_occlusion_alpha, the in-leaf occlusion prune before HashPrune (0 = off)
 *   fanout=8x4,9x10 comma-separated list of (fanout_level0)x(fanout_level1) configs
 *   leaf=<n>        max_leaf_size (default 1024)
 *   rounds=<n>      max_rounds (default 4)
 *   hb=<n>          hash_bits, the LSH width HashPrune dedups directions with (default 12)
 *   leafk=<n>       leaf_degree, neighbours each leaf self-join keeps per member (default 4)
 *   metric=l2|cosine  distance metric for every builder and for search (default l2). The ground
 *                   truth on disk is L2, so cosine needs a cosine ground truth to score against
 *   cagra=0|1       also build and search the CAGRA NN-descent baseline (default 1)
 *   deep=0|1        also report carve stats, accumulator fill and pre-prune graph recall
 *   padcheck=0|1    report the built graph's ring padding (slots the prune had no candidate for)
 *   hostdata=0|1    build from a host copy of the base, through the host-dataset overload
 *   hosthalf=0|1    with hostdata, hold that host copy as fp16 instead of fp32, halving its host
 *                   memory; under L2 it is then the build's operand itself
 *   devcap_gib=<x>  leave only x GiB of device memory free to the build, by occupying the rest
 *                   with a raw allocation for its duration; a build that runs out is reported
 *                   and its search skipped
 *   public=0|1      build through the exported cuvs::neighbors::experimental::gpipnn::build_graph,
 * which ignores every prune knob above and uses the shipped defaults tile=<n>        repeat every
 * vector's components n times, taking the dimension to n*d. Every squared distance is scaled by n,
 * so the ground truth and every recall figure stay exactly valid and the dataset's geometry is
 * untouched. This is how the build's dimension scaling is measured past the highest dimension any
 * dataset on disk offers, without confounding it with a change of data. nnditer=<n>     the CAGRA
 * baseline's nn-descent max_iterations (default 20, the cuVS default). Sweeping it measures how
 * many iterations the build really runs, since nn-descent stops early and the time then flattens
 * against the cap. diag=0|1        run the graph diagnostics and search sweep (default 1). Turn off
 * to reach the highest tiled dimensions: the diagnostics' dense pairwise-distance call fails inside
 * cuVS past roughly dim 2000. limit=<n>       use only the first n base rows, for the scale ladder
 * (0 = all) degree=<n>      output graph degree, matched across GPiPNN and CAGRA (default 64)
 *   interdeg=<n>    CAGRA intermediate_graph_degree (default 128)
 *   vamana=0|1      build the graph with cuVS's GPU Vamana instead, then search it through
 *                   CAGRA (default 0). `degree` is Vamana's `graph_degree`, which it treats as
 *                   a ceiling rather than a width every row reaches.
 *   visited=<n>     Vamana visited_size, the L of the literature. Must exceed `degree`.
 *   vamiters=<f>    Vamana vamana_iters, the number of full re-insertion passes (default 1.0)
 *   maxfrac=<f>     Vamana max_fraction, the largest batch as a fraction of the dataset
 *                   (default 0.06). Larger is faster and lower quality.
 *   minleaf=<n>     min_leaf_size (default 64). Note that leaf size is targeted at
 *                   (minleaf + leaf) / 2, not at `leaf`, which is only the hard cap; the
 *                   default pair therefore aims at 544 rather than 1024.
 *   maxleaders=<n>  max_leaders, the hard cap on leaders per subproblem (default 1000). The cap
 *                   binds before leaderfrac does at any interesting scale -- with the default
 *                   fraction it is reached by 50k rows -- so every larger dataset gets exactly
 *                   this many top-level buckets and bucket size grows linearly with n.
 *   leaderfrac=<f>  leader_fraction, leaders sampled per subproblem as a fraction of its size
 *                   (default 0.02), capped by maxleaders.
 *   sample=<n>      base points sampled for the rank diagnostics (default 512). The dense
 *                   [sample, n_rows] distance matrix is live across the build, so at 11.16M
 *                   rows a 512-point sample costs 22.9 GiB and distorts peak memory; drop it
 *                   at large n.
 *   gdiag=0|1       rank-based graph diagnostics only (default 1). gdiag=0 keeps the search
 *                   sweep, i.e. recall and QPS, without paying for the rank context.
 *   selfskip=0|1    drop the query's own base id from results before scoring recall, for query
 *                   sets drawn from the base (default 0)
 *   selfoffset=<n>  query i is base row (selfoffset + i) (default 0)
 *   cagrabuild=nnd|ivfpq   CAGRA's graph build path for the baseline (default nnd)
 *   pqprobes=<n>    IVF-PQ n_probes for the CAGRA kNN graph search (0 = cuVS heuristic)
 *   pqrefine=<f>    IVF-PQ refinement_rate; above 1 re-ranks a wider candidate list with exact
 *                   distances (0 = cuVS heuristic, which is 1, i.e. no refinement)
 *   pqbits=<n>      IVF-PQ pq_bits (0 = cuVS heuristic)
 *   pqdim=<n>       IVF-PQ pq_dim (0 = cuVS heuristic)
 *   pqbatch=<n>     IVF-PQ max_internal_batch_size. 0 keeps the heuristic's 128Ki, except that with
 *                   refinement on it is capped so the refine step's fp32 copy of every candidate
 *                   (batch x interdeg x pqrefine x dim) stays within 16 GiB -- at 3072-d the
 *                   uncapped batch would need hundreds of GiB.
 *                   Any non-zero override is appended to the CAGRA row's `config` label.
 *   csv=<path>      append one row per config to this CSV, creating a header if absent
 *   label=<s>       value written into the CSV's `label` column (default "default")
 *
 * `scale` multiplies both the base and the query vectors by a constant (default 1.0). A uniform
 * scale cannot change any nearest-neighbour relationship, so the ground truth and every recall
 * number stay exactly valid. It exists because GPiPNN's fp16 scoring path treats any squared L2
 * distance at or above 65504 as "no candidate" (see score_kernel / scatter_results_kernel in
 * detail/gpipnn/segmented_topk.cuh), and SIFT's typical squared distance is ~1e5. Running at
 * scale = 1/16 divides squared distances by 256, which is lossless in fp16 for SIFT's integer
 * components and puts the whole dataset under that ceiling.
 * The directory must hold cuVS-Bench style binaries with a (uint32 n_rows, uint32 n_cols) header:
 *   sift_base.fbin  sift_query.fbin  sift_groundtruth.ibin
 * (falling back to base.fbin / query.fbin / groundtruth.neighbors.ibin).
 */

#include <neighbors/cagra_padded_build_helpers.cuh>

#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/gpipnn.hpp>
#include <cuvs/neighbors/vamana.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

namespace gp = cuvs::neighbors::experimental::gpipnn;

constexpr int64_t kK          = 10;   // 10@10 recall
constexpr int64_t kSample     = 512;  // default base points sampled for the graph diagnostics
constexpr int64_t kSearchReps = 3;

const std::vector<uint32_t> kItopkSweep = {32, 64, 128, 256, 512};

// ---------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------

struct fanout_config {
  std::string name;
  uint32_t level0;
  uint32_t level1;
};

struct options {
  std::string dir = "/media/data/datasets/sift/";
  float scale     = 1.0f;
  // Mirrored from the shipped defaults rather than restated, so that a run with no override
  // measures what the library actually ships. These drifted apart once already.
  uint32_t max_candidates = gp::index_params{}.max_candidates;
  uint32_t max_leaf_size  = gp::index_params{}.max_leaf_size;
  uint32_t max_rounds     = gp::index_params{}.max_rounds;
  uint32_t hash_bits      = gp::index_params{}.hash_bits;
  uint32_t leaf_degree    = gp::index_params{}.leaf_degree;
  float alpha             = gp::index_params{}.alpha;
  uint32_t max_witnesses  = gp::index_params{}.max_witnesses;
  float leaf_occlusion    = gp::index_params{}.leaf_occlusion_alpha;
  float dataset_max_abs   = gp::index_params{}.dataset_max_abs;
  uint32_t max_leaders    = gp::index_params{}.max_leaders;
  float leader_fraction   = gp::index_params{}.leader_fraction;
  /**
   * Distance metric for every builder and for the search index, so a run is internally
   * consistent rather than mixing a cosine graph with an L2 search.
   *
   * Note that the ground-truth files on disk are L2, so `metric=cosine` only produces meaningful
   * recall against a cosine ground truth. The cheap way to get one is to normalize the dataset
   * offline and regenerate: on unit vectors L2 and cosine induce the same ordering, so one
   * ground truth serves both and `metric=l2` over normalized rows measures the cosine geometry
   * exactly. `metric=cosine` exists to exercise each builder's own cosine path instead.
   */
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  std::vector<fanout_config> fanouts  = {{"GPiPNN 8x4", 8, 4}, {"GPiPNN 9x10", 9, 10}};
  bool with_cagra                     = true;
  /**
   * Build the GPiPNN configs at all. Turning it off leaves only the CAGRA baseline, which is
   * how the two are kept in separate processes on the scale ladder: a config that runs the card
   * out of memory then takes down only its own measurement.
   */
  bool with_gpipnn = true;
  /**
   * NN-descent's `max_iterations` for the baseline build. Sweeping it is how the number of
   * iterations the build *actually* runs is measured: NN-descent stops early once an iteration
   * inserts fewer than `termination_threshold` of the graph, so the build time stops growing at
   * the effective count even as the cap keeps rising. That count is what turns NN-descent's
   * per-node work into a total distance-computation figure.
   */
  uint32_t nnd_iters = 20;
  bool deep          = false;
  /** Count ring padding in the built graph even without the graph diagnostics. */
  bool padcheck   = false;
  bool use_public = false;
  /** Build from a host copy of the base through the host-dataset overload. */
  bool host_dataset = false;
  /** Hold that host copy as fp16. */
  bool host_half = false;
  /** Device memory, in GiB, left free to the build; 0 leaves the device as it is. */
  double devcap_gib = 0.0;
  /**
   * Run the graph diagnostics and the search sweep. Turning them off leaves only the build
   * times, which is the only way to reach the highest tiled dimensions: the diagnostics'
   * dense [kSample, n_rows] pairwise-distance call fails inside cuVS past roughly dim 2000.
   */
  bool diagnostics = true;
  /**
   * Also evaluate the graph after every zero-in-degree point has been given one incoming edge,
   * reported as a second `+rev` row per config. This measures what a post-prune reverse-edge
   * symmetrization can buy, without committing the builder to one.
   */
  bool reverse_repair = false;
  /**
   * Repeats every vector's components `tile` times, taking the dimension from d to `tile * d`.
   *
   * Every squared distance is multiplied by exactly `tile`, so no nearest-neighbour relation and
   * no ground-truth entry changes: the dataset's geometry, and therefore every leaf, every
   * candidate list and every recall figure, is the one at the original dimension. That is the
   * point -- it isolates how the build's cost scales with dimension from how its *structure*
   * changes with a genuinely higher-dimensional dataset, which is what a projection past the
   * available datasets needs.
   */
  int64_t tile = 1;
  /**
   * Use only the first `limit` base rows (0 = all). This is how the scale ladder is run: the
   * dataset's own prefix is a valid dataset in its own right, so build time and peak memory can
   * be measured against row count without needing a separate file per size.
   *
   * The ground truth belongs to the full base, so recall is only meaningful at limit = 0 (or
   * whatever size the ground truth was computed at). Runs below full scale are therefore for
   * build time and memory, and report recall against the full-base ground truth only when the
   * two agree.
   */
  int64_t limit = 0;
  /** Output graph degree, matched between GPiPNN and the CAGRA baseline. */
  int64_t degree = 64;
  /** CAGRA's intermediate_graph_degree, i.e. the NN-descent graph width before pruning. */
  int64_t intermediate_degree = 128;
  /** Base points sampled for the rank-based graph diagnostics. */
  int64_t sample         = kSample;
  uint32_t min_leaf_size = gp::index_params{}.min_leaf_size;
  /**
   * Rank-based graph diagnostics (graph recall, edge ranks, ring padding, in-degree).
   *
   * Separate from `diag` because the rank context holds a dense [sample, n_rows] distance
   * matrix that is live across the build: at 11.16M rows a 512-point sample is 22.9 GiB, which
   * both distorts the peak-memory measurement and competes with the build for the card. Turning
   * this off leaves the search sweep, which is what recall is read from.
   */
  bool graph_diagnostics = true;
  /**
   * Drop the query's own base id from returned results before scoring recall.
   *
   * Required whenever the queries are drawn from the base set, as they are for SIFT10M, where
   * the queries are the first 1000 base rows. The query is then its own exact nearest neighbour
   * at distance 0 and every method retrieves it at rank 0; the matching ground truth has that
   * self-match removed, so the result list must have it removed too or every recall figure
   * gains a free hit worth about 1/k. Search asks for kK+1 neighbours and the query's own id is
   * filtered out, leaving kK genuine ones.
   */
  bool self_skip = false;
  /** Query i corresponds to base row (self_offset + i). */
  int64_t self_offset = 0;
  /** CAGRA graph build path for the baseline: NN-descent or IVF-PQ. */
  enum class cagra_path { nn_descent, ivf_pq };
  cagra_path cagra_build = cagra_path::nn_descent;
  /** IVF-PQ overrides on top of the cuVS heuristic; 0 keeps the heuristic's value. */
  uint32_t pq_probes = 0;
  float pq_refine    = 0.0f;
  uint32_t pq_bits   = 0;
  uint32_t pq_dim    = 0;
  uint32_t pq_batch  = 0;
  /**
   * Third baseline: cuVS's GPU Vamana build, searched through CAGRA.
   *
   * The two are composable without touching the graph. Vamana leaves unfilled adjacency slots
   * at `raft::upper_bound<uint32_t>()`, which is bit-for-bit the `invalid_index` CAGRA's search
   * kernel already skips, so a genuinely variable-degree Vamana graph is navigable as-is. Note
   * that this makes `degree` mean something different here than on the other two arms: it is a
   * ceiling Vamana need not reach, not the width every row actually carries.
   */
  bool with_vamana = false;
  // Mirrored from the shipped defaults for the same reason the GPiPNN knobs above are.
  uint32_t vamana_visited   = cuvs::neighbors::vamana::index_params{}.visited_size;
  float vamana_iters        = cuvs::neighbors::vamana::index_params{}.vamana_iters;
  float vamana_max_fraction = cuvs::neighbors::vamana::index_params{}.max_fraction;
  std::string csv_path;
  std::string label = "default";
};

auto parse_fanouts(const std::string& spec) -> std::vector<fanout_config>
{
  std::vector<fanout_config> out;
  std::stringstream all(spec);
  std::string item;
  while (std::getline(all, item, ',')) {
    const auto x = item.find('x');
    if (x == std::string::npos) { throw std::runtime_error("bad fanout spec: " + item); }
    const auto l0 = static_cast<uint32_t>(std::stoul(item.substr(0, x)));
    const auto l1 = static_cast<uint32_t>(std::stoul(item.substr(x + 1)));
    out.push_back({"GPiPNN " + item, l0, l1});
  }
  if (out.empty()) { throw std::runtime_error("empty fanout spec"); }
  return out;
}

auto parse_options(int argc, char** argv) -> options
{
  options o;
  int positional = 0;
  for (int i = 1; i < argc; i++) {
    const std::string arg = argv[i];
    const auto eq         = arg.find('=');
    if (eq == std::string::npos) {
      if (positional == 0) {
        o.dir = arg;
      } else if (positional == 1) {
        o.scale = std::stof(arg);
      } else {
        throw std::runtime_error("unexpected positional argument: " + arg);
      }
      positional++;
      continue;
    }
    const std::string key = arg.substr(0, eq);
    const std::string val = arg.substr(eq + 1);
    auto as_bool          = [&] { return val != "0"; };
    if (key == "mc") {
      o.max_candidates = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "alpha") {
      o.alpha = std::stof(val);
    } else if (key == "witness") {
      o.max_witnesses = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "leafocc") {
      o.leaf_occlusion = std::stof(val);
    } else if (key == "fanout") {
      o.fanouts = parse_fanouts(val);
    } else if (key == "leaf") {
      o.max_leaf_size = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "rounds") {
      o.max_rounds = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "hb") {
      o.hash_bits = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "leafk") {
      o.leaf_degree = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "maxabs") {
      o.dataset_max_abs = std::stof(val);
    } else if (key == "metric") {
      if (val == "l2") {
        o.metric = cuvs::distance::DistanceType::L2Expanded;
      } else if (val == "cosine") {
        o.metric = cuvs::distance::DistanceType::CosineExpanded;
      } else {
        throw std::runtime_error("metric must be l2 or cosine");
      }
    } else if (key == "cagra") {
      o.with_cagra = as_bool();
    } else if (key == "gpipnn") {
      o.with_gpipnn = as_bool();
    } else if (key == "deep") {
      o.deep = as_bool();
    } else if (key == "padcheck") {
      o.padcheck = as_bool();
    } else if (key == "public") {
      o.use_public = as_bool();
    } else if (key == "hostdata") {
      o.host_dataset = as_bool();
    } else if (key == "hosthalf") {
      o.host_half = as_bool();
    } else if (key == "devcap_gib") {
      o.devcap_gib = std::stod(val);
    } else if (key == "nnditer") {
      o.nnd_iters = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "diag") {
      o.diagnostics = as_bool();
    } else if (key == "revrepair") {
      o.reverse_repair = as_bool();
    } else if (key == "tile") {
      o.tile = std::stoll(val);
    } else if (key == "limit") {
      o.limit = std::stoll(val);
    } else if (key == "degree") {
      o.degree = std::stoll(val);
    } else if (key == "interdeg") {
      o.intermediate_degree = std::stoll(val);
    } else if (key == "sample") {
      o.sample = std::stoll(val);
    } else if (key == "minleaf") {
      o.min_leaf_size = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "maxleaders") {
      o.max_leaders = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "leaderfrac") {
      o.leader_fraction = std::stof(val);
    } else if (key == "gdiag") {
      o.graph_diagnostics = as_bool();
    } else if (key == "selfskip") {
      o.self_skip = as_bool();
    } else if (key == "selfoffset") {
      o.self_offset = std::stoll(val);
    } else if (key == "cagrabuild") {
      if (val == "nnd") {
        o.cagra_build = options::cagra_path::nn_descent;
      } else if (val == "ivfpq") {
        o.cagra_build = options::cagra_path::ivf_pq;
      } else {
        throw std::runtime_error("cagrabuild must be nnd or ivfpq");
      }
    } else if (key == "pqprobes") {
      o.pq_probes = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "pqrefine") {
      o.pq_refine = std::stof(val);
    } else if (key == "pqbits") {
      o.pq_bits = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "pqdim") {
      o.pq_dim = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "pqbatch") {
      o.pq_batch = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "vamana") {
      o.with_vamana = as_bool();
    } else if (key == "visited") {
      o.vamana_visited = static_cast<uint32_t>(std::stoul(val));
    } else if (key == "vamiters") {
      o.vamana_iters = std::stof(val);
    } else if (key == "maxfrac") {
      o.vamana_max_fraction = std::stof(val);
    } else if (key == "csv") {
      o.csv_path = val;
    } else if (key == "label") {
      o.label = val;
    } else {
      throw std::runtime_error("unknown option: " + key);
    }
  }
  if (o.dir.back() != '/') { o.dir += '/'; }
  return o;
}

// ---------------------------------------------------------------------------------------------
// cuVS-Bench binary I/O
// ---------------------------------------------------------------------------------------------

template <typename T>
struct bin_matrix {
  int64_t n_rows{0};
  int64_t n_cols{0};
  std::vector<T> data;
};

/** Reads a .fbin/.ibin, optionally only its first `row_limit` rows (0 = all). */
template <typename T>
auto read_bin(const std::string& path, int64_t row_limit = 0) -> bin_matrix<T>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }

  uint32_t header[2] = {0, 0};
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!f) { throw std::runtime_error("truncated header in " + path); }

  bin_matrix<T> m;
  m.n_rows = header[0];
  m.n_cols = header[1];
  if (m.n_rows <= 0 || m.n_cols <= 0) { throw std::runtime_error("implausible shape in " + path); }
  if (row_limit > 0 && row_limit < m.n_rows) { m.n_rows = row_limit; }
  m.data.resize(static_cast<size_t>(m.n_rows) * static_cast<size_t>(m.n_cols));
  f.read(reinterpret_cast<char*>(m.data.data()),
         static_cast<std::streamsize>(m.data.size() * sizeof(T)));
  if (!f) { throw std::runtime_error("truncated body in " + path); }

  std::cout << "  loaded " << path << " [" << m.n_rows << " x " << m.n_cols << "]" << std::endl;
  return m;
}

/** The shape in a .fbin/.ibin header, without reading the body. */
inline auto read_bin_shape(const std::string& path, int64_t row_limit = 0)
  -> std::pair<int64_t, int64_t>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }

  uint32_t header[2] = {0, 0};
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!f) { throw std::runtime_error("truncated header in " + path); }

  int64_t n_rows       = header[0];
  const int64_t n_cols = header[1];
  if (n_rows <= 0 || n_cols <= 0) { throw std::runtime_error("implausible shape in " + path); }
  if (row_limit > 0 && row_limit < n_rows) { n_rows = row_limit; }
  return {n_rows, n_cols};
}

/**
 * Reads the first `n_rows x n_cols` elements of `path`'s body straight into device memory.
 *
 * `read_bin` followed by `update_device` makes three passes over the dataset: `resize`
 * zero-fills the host vector, the read overwrites it, and the transfer then runs out of
 * pageable memory at a fraction of the link rate. At 30 GiB that is ~26 s against ~3 s of
 * actual disk time, and it is paid once per process, so on a sweep it dominates the builds
 * being measured. Staging through a small pinned buffer drops the zero-fill and the full-size
 * host allocation, and the second buffer lets each read overlap the previous copy.
 *
 * Only the transfer is changed, not what is transferred, so timings stay comparable: the build
 * clocks start after this returns.
 */
template <typename T>
void read_bin_to_device(
  const std::string& path, int64_t n_rows, int64_t n_cols, T* dst, cudaStream_t stream)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  f.seekg(2 * sizeof(uint32_t), std::ios::beg);

  const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols);
  const size_t chunk = std::min(total, (size_t{128} << 20) / sizeof(T));

  auto check = [](cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
  };

  // Pinned staging and the events guarding its reuse, released on every exit path including a
  // short read.
  struct staging {
    T* buf[2]{nullptr, nullptr};
    cudaEvent_t ev[2]{nullptr, nullptr};
    ~staging()
    {
      for (int i = 0; i < 2; i++) {
        if (ev[i] != nullptr) { cudaEventDestroy(ev[i]); }
        if (buf[i] != nullptr) { cudaFreeHost(buf[i]); }
      }
    }
  } s;

  for (int i = 0; i < 2; i++) {
    check(cudaHostAlloc(&s.buf[i], chunk * sizeof(T), cudaHostAllocDefault), "cudaHostAlloc");
    check(cudaEventCreateWithFlags(&s.ev[i], cudaEventDisableTiming), "cudaEventCreate");
  }

  bool queued[2] = {false, false};
  size_t off     = 0;
  int b          = 0;
  while (off < total) {
    const size_t m = std::min(chunk, total - off);
    // The buffer's previous copy has to have landed before the next read overwrites it.
    if (queued[b]) { check(cudaEventSynchronize(s.ev[b]), "cudaEventSynchronize"); }
    f.read(reinterpret_cast<char*>(s.buf[b]), static_cast<std::streamsize>(m * sizeof(T)));
    if (!f) { throw std::runtime_error("truncated body in " + path); }
    check(cudaMemcpyAsync(dst + off, s.buf[b], m * sizeof(T), cudaMemcpyHostToDevice, stream),
          "cudaMemcpyAsync");
    check(cudaEventRecord(s.ev[b], stream), "cudaEventRecord");
    queued[b] = true;
    off += m;
    b ^= 1;
  }
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

  std::cout << "  loaded " << path << " [" << n_rows << " x " << n_cols << "] streamed to device"
            << std::endl;
}

// ---------------------------------------------------------------------------------------------
// Peak device memory
// ---------------------------------------------------------------------------------------------

/** Where a host-dataset build's time went, one stage per line. */
void print_host_build_stats(const gp::detail::host_build_stats& h)
{
  const auto& b  = h.bucket;
  const auto& hp = b.back.hash_prune;
  const auto& p  = b.back.prune;
  std::cout << std::fixed << std::setprecision(0) << "  host build " << h.wall_ms << " ms: round 0 "
            << h.round0_ms << ", bucket stage " << b.wall_ms << std::endl;
  std::cout << "    groups: " << b.n_groups << " in a " << std::setprecision(2)
            << static_cast<double>(b.budget_bytes) / (1 << 30) << " GiB budget, "
            << static_cast<double>(b.h2d_bytes) / 1e9 << " GB staged | plan "
            << std::setprecision(0) << b.plan_ms << ", wait for staging " << b.stage_wait_ms
            << ", carve " << b.carve_ms << ", leaf join + HashPrune feed " << b.join_ms
            << std::endl;
  std::cout << "    HashPrune pipeline " << hp.wall_ms << " (" << hp.device.n_batches
            << " batches): device blocked on merge " << hp.slot_wait_ms << ", host merge "
            << hp.merge_ms << ", merge idle " << hp.merge_idle_ms << ", reservoir alloc "
            << hp.alloc_ms << " (merge waited " << hp.alloc_wait_ms << "), prune order "
            << hp.order_ms << std::endl;
  if (p.n_batches == 0) {
    std::cout << "    prune skipped: reservoir rows copied to the graph " << p.wall_ms << std::endl;
    return;
  }
  std::cout << "    staged prune " << p.wall_ms << " (" << p.n_batches << " batches): gather "
            << p.gather_ms << ", plan wait " << p.plan_ms << ", device wait " << p.wait_ms
            << ", place " << p.place_ms << " | H2D " << p.h2d_ms << ", kernel " << p.kernel_ms
            << ", D2H " << p.d2h_ms << " | release " << b.back.release_ms << ", setup "
            << b.back.setup_ms << std::endl;
}

/**
 * Occupies all but `free_gib` of the device's free memory with one raw allocation for the
 * lifetime of the object, so a build sees a smaller device through every allocation path and
 * through `cudaMemGetInfo` alike. Does nothing for a non-positive `free_gib`.
 */
class device_ballast {
 public:
  explicit device_ballast(double free_gib)
  {
    if (free_gib <= 0.0) { return; }
    size_t free_bytes = 0;
    size_t total      = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total));
    const auto keep = static_cast<size_t>(free_gib * 1024.0 * 1024.0 * 1024.0);
    if (free_bytes <= keep) { return; }
    RAFT_CUDA_TRY(cudaMalloc(&ptr_, free_bytes - keep));
    RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total));
    std::cout << "  device capped: " << std::fixed << std::setprecision(2)
              << static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0)
              << " GiB left free to the build" << std::endl;
  }
  ~device_ballast()
  {
    if (ptr_ != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaFree(ptr_)); }
  }
  device_ballast(const device_ballast&)                    = delete;
  auto operator=(const device_ballast&) -> device_ballast& = delete;

 private:
  void* ptr_ = nullptr;
};

/**
 * Samples free device memory from the driver for the lifetime of the object.
 *
 * The build's peak sits inside HashPrune, which releases the candidate records before it
 * returns, so a single reading taken afterwards misses it by design. Polling is the cheapest
 * way to see the real high-water mark without instrumenting rmm. Valid only while the default
 * rmm resource is unpooled, which it is in this program.
 */
class memory_poller {
 public:
  memory_poller()
  {
    size_t free_bytes = 0;
    size_t total      = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) { return; }
    total_    = total;
    baseline_ = free_bytes;
    min_free_ = free_bytes;
    worker_   = std::thread([this] {
      while (!stop_.load(std::memory_order_relaxed)) {
        size_t f = 0;
        size_t t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
          size_t prev = min_free_.load(std::memory_order_relaxed);
          while (f < prev && !min_free_.compare_exchange_weak(prev, f)) {}
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
  }

  ~memory_poller()
  {
    stop_.store(true, std::memory_order_relaxed);
    if (worker_.joinable()) { worker_.join(); }
  }

  memory_poller(const memory_poller&)                    = delete;
  auto operator=(const memory_poller&) -> memory_poller& = delete;

  /** All device memory in use at the high-water mark, context and dataset included. */
  [[nodiscard]] auto peak_total_gib() const -> double
  {
    return static_cast<double>(total_ - min_free_.load()) / (1024.0 * 1024.0 * 1024.0);
  }

  /** Growth over what was already resident when the poller started. */
  [[nodiscard]] auto peak_delta_gib() const -> double
  {
    const size_t lo = min_free_.load();
    return lo >= baseline_ ? 0.0 : static_cast<double>(baseline_ - lo) / (1024.0 * 1024.0 * 1024.0);
  }

 private:
  size_t total_{0};
  size_t baseline_{0};
  std::atomic<size_t> min_free_{0};
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

auto first_existing(const std::string& dir, std::initializer_list<const char*> names) -> std::string
{
  for (const auto* n : names) {
    const std::string p = dir + n;
    std::ifstream f(p, std::ios::binary);
    if (f) { return p; }
  }
  throw std::runtime_error("none of the candidate files exist under " + dir);
}

// ---------------------------------------------------------------------------------------------
// Device helpers for the graph diagnostics
// ---------------------------------------------------------------------------------------------

/** Copies the rows named by `ids` into a dense [n_ids, dim] matrix. */
__global__ void gather_rows_kernel(const float* __restrict__ src,
                                   int64_t dim,
                                   const uint32_t* __restrict__ ids,
                                   float* __restrict__ dst)
{
  const int64_t i      = blockIdx.x;
  const float* src_row = src + static_cast<int64_t>(ids[i]) * dim;
  float* dst_row       = dst + i * dim;
  for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
    dst_row[j] = src_row[j];
  }
}

/**
 * Distance rank of every sampled edge: for edge (p, q) counts how many base points are strictly
 * closer to p than q is. `dists` is the dense [n_sample, n_rows] distance matrix from p's row to
 * the whole base, so rank 0 is p itself and its true i-th nearest neighbour has rank i.
 *
 * One block per edge; each block rescans one distance row. That is O(n_sample * degree * n_rows)
 * loads, which at the sample sizes here is a fraction of a second.
 */
__global__ void edge_rank_kernel(const float* __restrict__ dists,
                                 int64_t n_rows,
                                 const uint32_t* __restrict__ targets,
                                 int64_t degree,
                                 uint32_t* __restrict__ ranks)
{
  constexpr int32_t kThreads = 256;
  __shared__ uint32_t partial[kThreads];

  const int64_t edge     = blockIdx.x;
  const float* const row = dists + (edge / degree) * n_rows;
  const float threshold  = row[targets[edge]];

  uint32_t count = 0;
  for (int64_t x = threadIdx.x; x < n_rows; x += kThreads) {
    count += row[x] < threshold ? 1u : 0u;
  }
  partial[threadIdx.x] = count;
  __syncthreads();
  for (int32_t s = kThreads / 2; s > 0; s >>= 1) {
    if (static_cast<int32_t>(threadIdx.x) < s) { partial[threadIdx.x] += partial[threadIdx.x + s]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { ranks[edge] = partial[0]; }
}

// ---------------------------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------------------------

struct search_point {
  uint32_t itopk;
  double recall;
  double qps;
  double mean_latency_ms;
};

/**
 * In-degree of the delivered graph.
 *
 * A point with no in-edges cannot be reached by greedy search from anywhere, so it and only it
 * is lost from every result list - a per-point recall hole that aggregate recall hides. Ring
 * padding creates in-edges too, so the count is reported both over the graph as CAGRA sees it
 * and over the real edges alone.
 */
struct indegree_stats {
  int64_t zeros;
  int64_t zeros_real_edges_only;
  int64_t p1;
  int64_t p50;
  int64_t p99;
  int64_t max;
  double mean;
};

struct graph_diagnostics {
  double graph_recall_at_k;
  double ring_pad_fraction;
  double rows_with_any_padding;
  double frac_rank_over_100;
  double frac_rank_over_1000;
  int64_t rank_p50;
  int64_t rank_p90;
  int64_t rank_p99;
  int64_t rank_max;
  indegree_stats indegree;
};

struct config_result {
  std::string name;
  double build_seconds;
  graph_diagnostics diag;
  std::vector<search_point> sweep;
  double pre_prune_recall_at_k = -1.0;  // negative when the deep pass did not run
  double peak_gib              = 0.0;   // all device memory in use at the build's high-water mark
  double peak_delta_gib        = 0.0;   // growth over what was resident before the build
  int64_t out_degree           = 0;     // degree actually delivered, which CAGRA may reduce
};

/** Trailing run length of ring-padding slots in row `p`, as DirectEdgePrune writes it. */
auto ring_pad_run(const std::vector<uint32_t>& graph, int64_t p, int64_t n_rows, int64_t degree)
  -> int64_t
{
  int64_t i = degree - 1;
  for (; i >= 0; i--) {
    if (graph[p * degree + i] != static_cast<uint32_t>((p + i + 1) % n_rows)) { break; }
  }
  return degree - 1 - i;
}

/**
 * Gives every zero-in-degree point one incoming edge, by spending the last slot of one of its
 * own neighbours' rows.
 *
 * This is the cheap end of the reverse-edge repairs: the reference implementation rebuilds the
 * whole symmetric multigraph and re-truncates it, while this touches only the rows that have to
 * change. It exists to put an upper bound on what any such repair can buy. The donor is the
 * unreachable point's own nearest neighbour, so the edge added is the best reverse edge
 * available, and the slot spent is the row's farthest -- usually ring padding.
 *
 * A row is used as a donor at most once, so no repair can undo another.
 *
 * @return number of points repaired
 */
auto repair_reverse_edges(std::vector<uint32_t>& graph, int64_t n_rows, int64_t degree) -> int64_t
{
  std::vector<int64_t> deg(n_rows, 0);
  for (int64_t p = 0; p < n_rows; p++) {
    for (int64_t j = 0; j < degree; j++) {
      const uint32_t t = graph[p * degree + j];
      if (t < static_cast<uint32_t>(n_rows)) { deg[t]++; }
    }
  }

  std::unordered_set<uint32_t> donated;
  int64_t repaired = 0;
  for (int64_t x = 0; x < n_rows; x++) {
    if (deg[x] != 0) { continue; }
    // Walk x's own adjacency nearest-first for a row that has not already given up its slot.
    for (int64_t j = 0; j < degree; j++) {
      const uint32_t y = graph[x * degree + j];
      if (y >= static_cast<uint32_t>(n_rows) || y == static_cast<uint32_t>(x)) { continue; }
      if (donated.count(y) > 0) { continue; }
      graph[y * degree + degree - 1] = static_cast<uint32_t>(x);
      donated.insert(y);
      repaired++;
      break;
    }
  }
  return repaired;
}

auto measure_indegree(const std::vector<uint32_t>& graph, int64_t n_rows, int64_t degree)
  -> indegree_stats
{
  std::vector<int64_t> deg(n_rows, 0);
  std::vector<int64_t> deg_real(n_rows, 0);
  for (int64_t p = 0; p < n_rows; p++) {
    const int64_t real = degree - ring_pad_run(graph, p, n_rows, degree);
    for (int64_t j = 0; j < degree; j++) {
      const uint32_t t = graph[p * degree + j];
      if (t >= static_cast<uint32_t>(n_rows)) { continue; }
      deg[t]++;
      if (j < real) { deg_real[t]++; }
    }
  }
  indegree_stats s{};
  s.zeros                 = std::count(deg.begin(), deg.end(), int64_t{0});
  s.zeros_real_edges_only = std::count(deg_real.begin(), deg_real.end(), int64_t{0});
  s.mean = static_cast<double>(std::accumulate(deg.begin(), deg.end(), int64_t{0})) /
           static_cast<double>(n_rows);
  std::sort(deg.begin(), deg.end());
  auto pct = [&](double f) { return deg[static_cast<size_t>(f * (n_rows - 1))]; };
  s.p1     = pct(0.01);
  s.p50    = pct(0.5);
  s.p99    = pct(0.99);
  s.max    = deg.back();
  return s;
}

/**
 * Sampled base points and their dense distance rows against the whole base, so that several
 * different adjacency lists over the same points can be ranked without recomputing distances.
 */
struct rank_context {
  std::vector<uint32_t> sample_ids;
  rmm::device_uvector<float> dists;
  int64_t n_rows;

  [[nodiscard]] auto n_sample() const -> int64_t { return static_cast<int64_t>(sample_ids.size()); }
};

auto make_rank_context(raft::resources const& res,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> base,
                       int64_t n_sample_target,
                       cuvs::distance::DistanceType metric) -> rank_context
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = base.extent(0);
  const int64_t dim    = base.extent(1);

  const int64_t stride = std::max<int64_t>(1, n_rows / n_sample_target);
  std::vector<uint32_t> ids;
  for (int64_t p = 0; p < n_rows && static_cast<int64_t>(ids.size()) < n_sample_target;
       p += stride) {
    ids.push_back(static_cast<uint32_t>(p));
  }
  const int64_t n_sample = static_cast<int64_t>(ids.size());

  rmm::device_uvector<uint32_t> d_ids(n_sample, stream);
  raft::update_device(d_ids.data(), ids.data(), n_sample, stream);

  rmm::device_uvector<float> d_sample(static_cast<size_t>(n_sample) * dim, stream);
  gather_rows_kernel<<<n_sample, 128, 0, stream>>>(
    base.data_handle(), dim, d_ids.data(), d_sample.data());

  // Dense [n_sample, n_rows] distance rows. For L2 the unexpanded form keeps the ranking honest
  // at SIFT's magnitudes; the expanded form loses enough precision to reorder near-ties. Under
  // cosine the ranking has to be by cosine too, or these diagnostics rank the graph by a metric
  // it was not built for.
  const auto rank_metric = metric == cuvs::distance::DistanceType::L2Expanded
                             ? cuvs::distance::DistanceType::L2Unexpanded
                             : metric;
  rmm::device_uvector<float> d_dists(static_cast<size_t>(n_sample) * n_rows, stream);
  cuvs::distance::pairwise_distance(
    res,
    raft::make_device_matrix_view<const float, int64_t>(d_sample.data(), n_sample, dim),
    base,
    raft::make_device_matrix_view<float, int64_t>(d_dists.data(), n_sample, n_rows),
    rank_metric);
  raft::resource::sync_stream(res);

  return rank_context{std::move(ids), std::move(d_dists), n_rows};
}

/**
 * Distance rank of every slot of `h_targets`, a [n_sample, width] adjacency block laid out to
 * match the context's sample order. Slots holding an out-of-range id are replaced by the row's
 * own point, which ranks 0 and so counts as neither a recovered neighbour nor a far edge.
 */
auto edge_ranks(raft::resources const& res,
                const rank_context& ctx,
                std::vector<uint32_t> h_targets,
                int64_t width) -> std::vector<uint32_t>
{
  auto stream            = raft::resource::get_cuda_stream(res).get();
  const int64_t n_sample = ctx.n_sample();
  for (int64_t s = 0; s < n_sample; s++) {
    for (int64_t j = 0; j < width; j++) {
      auto& t = h_targets[s * width + j];
      if (t >= static_cast<uint32_t>(ctx.n_rows)) { t = ctx.sample_ids[s]; }
    }
  }

  rmm::device_uvector<uint32_t> d_targets(h_targets.size(), stream);
  raft::update_device(d_targets.data(), h_targets.data(), h_targets.size(), stream);
  rmm::device_uvector<uint32_t> d_ranks(h_targets.size(), stream);
  edge_rank_kernel<<<n_sample * width, 256, 0, stream>>>(
    ctx.dists.data(), ctx.n_rows, d_targets.data(), width, d_ranks.data());

  std::vector<uint32_t> ranks(d_ranks.size());
  raft::update_host(ranks.data(), d_ranks.data(), ranks.size(), stream);
  raft::resource::sync_stream(res);
  return ranks;
}

/**
 * Fraction of the sampled points' true kK nearest neighbours their adjacency holds.
 *
 * A point's true i-th nearest neighbour has rank i, so a slot holding a rank in [1, kK] is a
 * recovered true neighbour; counting distinct ranks per row avoids double-counting ties.
 */
auto recall_from_ranks(const std::vector<uint32_t>& ranks, int64_t n_sample, int64_t width)
  -> double
{
  int64_t recovered = 0;
  for (int64_t s = 0; s < n_sample; s++) {
    std::unordered_set<uint32_t> distinct;
    for (int64_t j = 0; j < width; j++) {
      const uint32_t r = ranks[s * width + j];
      if (r >= 1 && r <= static_cast<uint32_t>(kK)) { distinct.insert(r); }
    }
    recovered += static_cast<int64_t>(distinct.size());
  }
  return static_cast<double>(recovered) / static_cast<double>(n_sample * kK);
}

/**
 * Exact ring-padding count. DirectEdgePrune's backfill writes `(p + i + 1) % n_rows` into every
 * slot it could not fill, so padding is always a trailing run with a known pattern and can be
 * recognised slot by slot rather than inferred from edge length.
 */
auto measure_ring_padding(const std::vector<uint32_t>& graph, int64_t n_rows, int64_t degree)
  -> std::pair<double, double>
{
  int64_t padded_slots = 0;
  int64_t padded_rows  = 0;
  for (int64_t p = 0; p < n_rows; p++) {
    const int64_t run = ring_pad_run(graph, p, n_rows, degree);
    padded_slots += run;
    if (run > 0) { padded_rows++; }
  }
  return {static_cast<double>(padded_slots) / static_cast<double>(n_rows * degree),
          static_cast<double>(padded_rows) / static_cast<double>(n_rows)};
}

/**
 * 10@10 recall against the dataset's own ground truth, by id-set intersection.
 *
 * `found` is [n_queries, found_width] and only its first k usable entries per row are scored.
 * When `self_skip` is set, the entry equal to the query's own base id is passed over rather
 * than counted, which is what makes a base-drawn query set comparable to a ground truth that
 * had the same self-match removed. `found_width` is then kK+1 so that k genuine neighbours
 * remain after the removal.
 */
auto compute_recall(const std::vector<uint32_t>& found,
                    int64_t found_width,
                    const std::vector<int32_t>& ground_truth,
                    int64_t n_queries,
                    int64_t gt_cols,
                    int64_t k,
                    bool self_skip,
                    int64_t self_offset) -> double
{
  int64_t hits = 0;
  std::unordered_set<uint32_t> truth;
  for (int64_t q = 0; q < n_queries; q++) {
    truth.clear();
    for (int64_t j = 0; j < k; j++) {
      truth.insert(static_cast<uint32_t>(ground_truth[q * gt_cols + j]));
    }
    const auto self_id = static_cast<uint32_t>(self_offset + q);
    int64_t scored     = 0;
    for (int64_t j = 0; j < found_width && scored < k; j++) {
      const uint32_t id = found[q * found_width + j];
      if (self_skip && id == self_id) { continue; }
      if (truth.count(id) > 0) { hits++; }
      scored++;
    }
  }
  return static_cast<double>(hits) / static_cast<double>(n_queries * k);
}

template <typename IndexT>
auto run_search_sweep(raft::resources const& res,
                      const IndexT& index,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                      const std::vector<int32_t>& ground_truth,
                      int64_t gt_cols,
                      bool self_skip,
                      int64_t self_offset) -> std::vector<search_point>
{
  auto stream             = raft::resource::get_cuda_stream(res).get();
  const int64_t n_queries = queries.extent(0);
  // One extra slot when the self-match has to be discarded, so that k genuine neighbours are
  // still available after it goes.
  const int64_t width       = kK + (self_skip ? 1 : 0);
  const size_t results_size = static_cast<size_t>(n_queries) * width;

  rmm::device_uvector<uint32_t> d_neighbors(results_size, stream);
  rmm::device_uvector<float> d_distances(results_size, stream);
  std::vector<uint32_t> h_neighbors(results_size);

  std::vector<search_point> points;
  for (auto itopk : kItopkSweep) {
    cuvs::neighbors::cagra::search_params sp;
    sp.algo       = cuvs::neighbors::cagra::search_algo::AUTO;
    sp.team_size  = 0;
    sp.itopk_size = itopk;

    auto neighbors_view =
      raft::make_device_matrix_view<uint32_t, int64_t>(d_neighbors.data(), n_queries, width);
    auto distances_view =
      raft::make_device_matrix_view<float, int64_t>(d_distances.data(), n_queries, width);

    // Warm-up pass; also what we read the recall off.
    cuvs::neighbors::cagra::search(res, sp, index, queries, neighbors_view, distances_view);
    raft::update_host(h_neighbors.data(), d_neighbors.data(), results_size, stream);
    raft::resource::sync_stream(res);

    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t r = 0; r < kSearchReps; r++) {
      cuvs::neighbors::cagra::search(res, sp, index, queries, neighbors_view, distances_view);
    }
    raft::resource::sync_stream(res);
    const auto t1 = std::chrono::steady_clock::now();

    const double seconds = std::chrono::duration<double>(t1 - t0).count() / kSearchReps;
    search_point pt{
      itopk,
      compute_recall(
        h_neighbors, width, ground_truth, n_queries, gt_cols, kK, self_skip, self_offset),
      static_cast<double>(n_queries) / seconds,
      seconds * 1000.0 / static_cast<double>(n_queries)};
    std::cout << "    itopk " << std::setw(4) << itopk << ": recall@" << kK << " = " << std::fixed
              << std::setprecision(4) << pt.recall << "  " << std::setprecision(0) << pt.qps
              << " QPS" << std::endl;
    points.push_back(pt);
  }
  return points;
}

auto run_graph_diagnostics(raft::resources const& res,
                           const rank_context& ctx,
                           int64_t degree,
                           const std::vector<uint32_t>& h_graph) -> graph_diagnostics
{
  const int64_t n_rows   = ctx.n_rows;
  const int64_t n_sample = ctx.n_sample();

  graph_diagnostics d{};
  std::tie(d.ring_pad_fraction, d.rows_with_any_padding) =
    measure_ring_padding(h_graph, n_rows, degree);
  d.indegree = measure_indegree(h_graph, n_rows, degree);

  // Adjacency of the sampled rows, laid out to match the distance rows.
  std::vector<uint32_t> h_targets(static_cast<size_t>(n_sample) * degree);
  for (int64_t s = 0; s < n_sample; s++) {
    const int64_t p = ctx.sample_ids[s];
    std::copy_n(&h_graph[p * degree], degree, &h_targets[s * degree]);
  }
  auto ranks          = edge_ranks(res, ctx, std::move(h_targets), degree);
  d.graph_recall_at_k = recall_from_ranks(ranks, n_sample, degree);

  const auto total     = static_cast<double>(ranks.size());
  d.frac_rank_over_100 = static_cast<double>(std::count_if(
                           ranks.begin(), ranks.end(), [](uint32_t r) { return r > 100; })) /
                         total;
  d.frac_rank_over_1000 = static_cast<double>(std::count_if(
                            ranks.begin(), ranks.end(), [](uint32_t r) { return r > 1000; })) /
                          total;

  std::sort(ranks.begin(), ranks.end());
  auto pct = [&](double f) {
    return static_cast<int64_t>(ranks[static_cast<size_t>(f * (ranks.size() - 1))]);
  };
  d.rank_p50 = pct(0.5);
  d.rank_p90 = pct(0.9);
  d.rank_p99 = pct(0.99);
  d.rank_max = static_cast<int64_t>(ranks.back());

  std::cout << "    sampled " << n_sample << " base points, " << ranks.size() << " edges"
            << std::endl;
  std::cout << "    graph recall@" << kK << " = " << std::fixed << std::setprecision(4)
            << d.graph_recall_at_k << std::endl;
  std::cout << "    ring-pad slots = " << std::setprecision(4) << (100.0 * d.ring_pad_fraction)
            << "% of all slots, over " << (100.0 * d.rows_with_any_padding) << "% of rows"
            << std::endl;
  std::cout << "    edge ranks: p50=" << d.rank_p50 << " p90=" << d.rank_p90
            << " p99=" << d.rank_p99 << " max=" << d.rank_max << "  >100: " << std::setprecision(2)
            << (100.0 * d.frac_rank_over_100) << "%  >1000: " << (100.0 * d.frac_rank_over_1000)
            << "%" << std::endl;
  std::cout << "    in-degree: zeros " << d.indegree.zeros << " (" << std::setprecision(4)
            << (100.0 * static_cast<double>(d.indegree.zeros) / static_cast<double>(n_rows))
            << "%), zeros over real edges only " << d.indegree.zeros_real_edges_only << " ("
            << (100.0 * static_cast<double>(d.indegree.zeros_real_edges_only) /
                static_cast<double>(n_rows))
            << "%), mean " << std::setprecision(2) << d.indegree.mean << ", p1=" << d.indegree.p1
            << " p50=" << d.indegree.p50 << " p99=" << d.indegree.p99 << " max=" << d.indegree.max
            << std::endl;
  return d;
}

// ---------------------------------------------------------------------------------------------
// Stage-level diagnostics
// ---------------------------------------------------------------------------------------------

/**
 * Re-runs the build one stage at a time so the intermediate state can be measured: how often
 * ball carving had to fall back to position-slicing an oversized run, how deep the HashPrune
 * reservoirs got, and what fraction of the true neighbours those reservoirs held *before*
 * DirectEdgePrune ran. The last one is what says whether the prune stage does anything at all,
 * since the same measurement over the delivered graph is the post-prune figure.
 *
 * @return graph recall@kK of the raw accumulator
 */
/**
 * Whole-array HashPrune: sketch, allocate, merge once.
 *
 * `build_graph` runs the batched form instead, over one leaf range at a time. Merging a single
 * batch holding every record is by construction the same computation; `cpp/tests` keeps an
 * identical wrapper for the same reason.
 */
auto hash_prune_all(raft::resources const& res,
                    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                    gp::detail::edge_records& records,
                    const gp::index_params& params) -> gp::detail::accumulator
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = dataset.extent(0);
  const auto hash_bits = static_cast<int32_t>(params.hash_bits);

  auto acc      = gp::detail::make_accumulator(res, n_rows, params.max_candidates);
  auto sketches = gp::detail::compute_sketches(res, dataset, hash_bits, params.seed + 7);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);
  gp::detail::hash_prune_merge(
    res,
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits),
    records,
    params,
    row_begin,
    acc);
  acc.release_hashes(stream);
  return acc;
}

auto run_deep_diagnostics(raft::resources const& res,
                          raft::device_matrix_view<const float, int64_t, raft::row_major> base,
                          const rank_context& ctx,
                          const gp::index_params& params) -> double
{
  const auto leaf_k    = static_cast<int64_t>(params.leaf_degree);
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = base.extent(0);
  const int64_t dim    = base.extent(1);

  rmm::device_uvector<half> half_data(static_cast<size_t>(n_rows) * dim, stream);
  rmm::device_uvector<float> norms(n_rows, stream);
  {
    const int64_t total = n_rows * dim;
    gp::detail::cast_to_half(res, base.data_handle(), half_data.data(), total);
    gp::detail::row_norms(half_data.data(), n_rows, dim, norms.data(), stream);
  }
  auto scoring = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
    half_data.data(), n_rows, dim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  gp::detail::carve_stats stats;
  auto leaves = gp::detail::ball_carve(res, scoring, norms_view, params, stats);
  raft::resource::sync_stream(res);

  int64_t min_leaf = std::numeric_limits<int64_t>::max();
  int64_t max_leaf = 0;
  for (int64_t i = 0; i < leaves.count(); i++) {
    min_leaf = std::min(min_leaf, leaves.size_of(i));
    max_leaf = std::max(max_leaf, leaves.size_of(i));
  }
  std::cout << "    carve: " << leaves.count() << " leaves, " << leaves.total() << " memberships ("
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(leaves.total()) / static_cast<double>(n_rows))
            << "/point), size " << min_leaf << ".." << max_leaf << ", rounds " << stats.rounds_run
            << ", chopped_runs " << stats.chopped_runs << ", merged_runs " << stats.merged_runs
            << ", oversized_left " << stats.oversized_left << std::endl;

  auto records =
    gp::detail::leaf_pick_range(res, scoring, norms_view, leaves, leaf_k, 0, leaves.count());
  raft::resource::sync_stream(res);
  std::cout << "    leaf_pick: " << records.n_valid << " valid records (" << std::fixed
            << std::setprecision(2)
            << (static_cast<double>(records.n_valid) / static_cast<double>(n_rows))
            << "/point, k=" << leaf_k << ")" << std::endl;

  auto acc = hash_prune_all(res, scoring, records, params);
  raft::resource::sync_stream(res);

  const int64_t l_max = acc.l_max;
  std::vector<uint32_t> counts(n_rows);
  raft::update_host(counts.data(), acc.counts.data(), counts.size(), stream);
  raft::resource::sync_stream(res);
  int64_t total_fill = 0;
  int64_t short_rows = 0;
  int64_t full_rows  = 0;
  for (int64_t p = 0; p < n_rows; p++) {
    total_fill += counts[p];
    if (counts[p] < params.graph_degree) { short_rows++; }
    if (static_cast<int64_t>(counts[p]) >= l_max) { full_rows++; }
  }
  std::cout << "    accumulator: mean fill " << std::setprecision(2)
            << (static_cast<double>(total_fill) / static_cast<double>(n_rows)) << "/" << l_max
            << ", rows below degree " << short_rows << ", rows at capacity " << full_rows
            << std::endl;

  // Pre-prune graph recall: the accumulator rows treated as an adjacency of width l_max.
  const int64_t n_sample = ctx.n_sample();
  std::vector<uint32_t> h_acc(static_cast<size_t>(n_sample) * l_max);
  for (int64_t s = 0; s < n_sample; s++) {
    raft::update_host(&h_acc[s * l_max],
                      acc.ids.data() + static_cast<int64_t>(ctx.sample_ids[s]) * l_max,
                      l_max,
                      stream);
  }
  raft::resource::sync_stream(res);
  // Slots past a row's count still hold kInvalidId from the initial fill, which edge_ranks
  // folds onto the row's own point and therefore ignores.
  auto ranks       = edge_ranks(res, ctx, std::move(h_acc), l_max);
  const double pre = recall_from_ranks(ranks, n_sample, l_max);
  std::cout << "    pre-prune graph recall@" << kK << " = " << std::setprecision(4) << pre
            << std::endl;
  return pre;
}

}  // namespace

int main(int argc, char** argv)
{
  options opt;
  try {
    opt = parse_options(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "bad command line: " << e.what() << std::endl;
    return 2;
  }
  const std::string& dir = opt.dir;
  const float scale      = opt.scale;

  try {
    std::cout << "=== configuration ===" << std::endl;
    std::cout << "  max_candidates=" << opt.max_candidates << " alpha=" << opt.alpha
              << " leaf=" << opt.max_leaf_size << " rounds=" << opt.max_rounds
              << " hash_bits=" << opt.hash_bits << " leaf_degree=" << opt.leaf_degree
              << " witness=" << opt.max_witnesses << " leafocc=" << opt.leaf_occlusion
              << " public=" << opt.use_public << std::endl;
    std::cout << "  degree=" << opt.degree << " interdeg=" << opt.intermediate_degree
              << " min_leaf=" << opt.min_leaf_size << " max_leaders=" << opt.max_leaders
              << " leader_frac=" << opt.leader_fraction << " limit=" << opt.limit
              << " sample=" << opt.sample << " gdiag=" << opt.graph_diagnostics
              << " selfskip=" << opt.self_skip << " label=" << opt.label << std::endl;

    std::cout << "=== dataset ===" << std::endl;
    const auto base_path =
      first_existing(dir, {"sift10m_base.fbin", "sift_base.fbin", "gist_base.fbin", "base.fbin"});
    const auto query_path = first_existing(
      dir, {"sift10m_query.fbin", "sift_query.fbin", "gist_query.fbin", "query.fbin"});
    // Under cosine the L2 ground truth is simply the wrong answer, so the cosine file is required
    // rather than fallen back on: a missing one has to fail loudly instead of quietly scoring a
    // cosine graph against L2 neighbours and reporting the result as recall. Generate it with
    // `gpipnn_make_groundtruth <dir> metric=cosine`.
    const auto gt_path = opt.metric == cuvs::distance::DistanceType::CosineExpanded
                           ? first_existing(dir,
                                            {"sift10m_groundtruth_cosine.ibin",
                                             "sift_groundtruth_cosine.ibin",
                                             "gist_groundtruth_cosine.ibin",
                                             "groundtruth_cosine.ibin"})
                           : first_existing(dir,
                                            {"sift10m_groundtruth.ibin",
                                             "sift_groundtruth.ibin",
                                             "gist_groundtruth.ibin",
                                             "groundtruth.neighbors.ibin"});

    // `tile` and `scale` rewrite the vectors on the host before they reach the device, so they
    // need the dataset in host memory. Nothing else does, and at tens of GiB holding it there
    // costs more than the build, so the default path reads only the header here and streams the
    // body straight to the GPU below.
    const bool host_transform = opt.tile > 1 || scale != 1.0f;

    bin_matrix<float> base;
    if (host_transform) {
      base = read_bin<float>(base_path, opt.limit);
    } else {
      const auto shape = read_bin_shape(base_path, opt.limit);
      base.n_rows      = shape.first;
      base.n_cols      = shape.second;
    }
    auto queries = read_bin<float>(query_path);
    auto gt      = read_bin<int32_t>(gt_path);
    if (opt.limit > 0) {
      std::cout << "  limited to the first " << base.n_rows << " base rows" << std::endl;
    }

    if (base.n_cols != queries.n_cols) {
      throw std::runtime_error("base/query dimension mismatch");
    }
    if (gt.n_rows != queries.n_rows) {
      throw std::runtime_error("ground truth row count does not match the query count");
    }
    if (gt.n_cols < kK) { throw std::runtime_error("ground truth has fewer than k columns"); }
    if (base.n_cols % 2 != 0) { throw std::runtime_error("GPiPNN requires an even dimension"); }

    if (opt.tile > 1) {
      auto tile_cols = [&](bin_matrix<float>& m) {
        std::vector<float> out(static_cast<size_t>(m.n_rows) * m.n_cols * opt.tile);
        for (int64_t r = 0; r < m.n_rows; r++) {
          for (int64_t t = 0; t < opt.tile; t++) {
            std::copy_n(&m.data[r * m.n_cols], m.n_cols, &out[(r * opt.tile + t) * m.n_cols]);
          }
        }
        m.data   = std::move(out);
        m.n_cols = m.n_cols * opt.tile;
      };
      tile_cols(base);
      tile_cols(queries);
      std::cout << "  tiled columns " << opt.tile << "x to dim " << base.n_cols
                << " (every squared distance scales by " << opt.tile
                << ", so the ground truth is unchanged)" << std::endl;
    }

    if (scale != 1.0f) {
      std::cout << "  scaling base and queries by " << scale
                << " (L2 ranking and ground truth unaffected)" << std::endl;
      for (auto& v : base.data) {
        v *= scale;
      }
      for (auto& v : queries.data) {
        v *= scale;
      }
    }

    const int64_t n_rows    = base.n_rows;
    const int64_t dim       = base.n_cols;
    const int64_t n_queries = queries.n_rows;
    const int64_t degree    = opt.degree;

    // The ground truth names ids in the full base. Below full scale those ids may not exist in
    // the truncated index, so recall is not a comparable figure and is reported as such rather
    // than silently scored against neighbours the index cannot contain.
    bool gt_valid = true;
    if (opt.limit > 0) {
      for (const auto id : gt.data) {
        if (id >= static_cast<int32_t>(n_rows)) {
          gt_valid = false;
          break;
        }
      }
      if (!gt_valid) {
        std::cout << "  NOTE: the ground truth references base ids outside the first " << n_rows
                  << " rows, so recall at this scale is not comparable to full scale; build "
                     "time and peak memory are unaffected"
                  << std::endl;
      }
    }

    raft::resources res;
    auto stream = raft::resource::get_cuda_stream(res).get();

    rmm::device_uvector<float> d_base(static_cast<size_t>(n_rows) * dim, stream);
    rmm::device_uvector<float> d_queries(static_cast<size_t>(n_queries) * dim, stream);
    if (host_transform) {
      raft::update_device(d_base.data(), base.data.data(), base.data.size(), stream);
    } else {
      read_bin_to_device<float>(base_path, n_rows, dim, d_base.data(), stream);
    }
    raft::update_device(d_queries.data(), queries.data.data(), queries.data.size(), stream);
    raft::resource::sync_stream(res);
    base.data.clear();
    base.data.shrink_to_fit();
    queries.data.clear();
    queries.data.shrink_to_fit();

    auto base_view =
      raft::make_device_matrix_view<const float, int64_t>(d_base.data(), n_rows, dim);
    // The host-dataset build reads its own copy; the device one stays for search and diagnostics.
    const bool host_float = opt.host_dataset && !opt.host_half;
    std::vector<float> h_base(host_float ? static_cast<size_t>(n_rows) * dim : 0);
    std::vector<half> h_base_half(
      opt.host_dataset && opt.host_half ? static_cast<size_t>(n_rows) * dim : 0);
    if (opt.host_dataset && opt.host_half) {
      rmm::device_uvector<half> d_half(h_base_half.size(), stream);
      gp::detail::cast_to_half(
        res, d_base.data(), d_half.data(), static_cast<int64_t>(d_half.size()));
      raft::update_host(h_base_half.data(), d_half.data(), h_base_half.size(), stream);
      raft::resource::sync_stream(res);
    }
    auto host_half_view =
      raft::make_host_matrix_view<const half, int64_t>(h_base_half.data(), n_rows, dim);
    if (host_float) {
      raft::update_host(h_base.data(), d_base.data(), h_base.size(), stream);
      raft::resource::sync_stream(res);
    }
    auto host_base_view =
      raft::make_host_matrix_view<const float, int64_t>(h_base.data(), n_rows, dim);
    auto queries_view =
      raft::make_device_matrix_view<const float, int64_t>(d_queries.data(), n_queries, dim);

    // One padded dataset binding, shared by every index we search.
    cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(res, base_view);

    // Sampled points and their dense distance rows, shared by every diagnostic below.
    std::optional<rank_context> ranks_ctx;
    if (opt.diagnostics && opt.graph_diagnostics) {
      std::cout << "  rank context: " << opt.sample << " sampled points, dense distance rows "
                << std::fixed << std::setprecision(2)
                << (static_cast<double>(opt.sample) * static_cast<double>(n_rows) * 4.0 /
                    (1024.0 * 1024.0 * 1024.0))
                << " GiB" << std::endl;
      ranks_ctx = make_rank_context(res, base_view, opt.sample, opt.metric);
    }

    std::vector<config_result> results;
    // Only the rank diagnostics and the padding check need the graph on the host, and at 11.16M
    // rows by degree 64 that is 2.9 GiB, so it is not allocated unless it will be read.
    std::vector<uint32_t> h_graph((opt.diagnostics && opt.graph_diagnostics) || opt.padcheck
                                    ? static_cast<size_t>(n_rows) * degree
                                    : 0);

    // ----------------------------------------------------------------------------------------
    // GPiPNN
    // ----------------------------------------------------------------------------------------
    const std::vector<fanout_config> gpipnn_configs =
      opt.with_gpipnn ? opt.fanouts : std::vector<fanout_config>{};
    for (const auto& cfg : gpipnn_configs) {
      std::cout << "\n=== " << cfg.name << " (fanout_level0=" << cfg.level0
                << ", fanout_level1=" << cfg.level1 << ") ===" << std::endl;

      cuvs::neighbors::experimental::gpipnn::index_params params;
      params.metric               = opt.metric;
      params.graph_degree         = static_cast<uint32_t>(degree);
      params.max_candidates       = opt.max_candidates;
      params.max_leaf_size        = opt.max_leaf_size;
      params.max_rounds           = opt.max_rounds;
      params.hash_bits            = opt.hash_bits;
      params.leaf_degree          = opt.leaf_degree;
      params.alpha                = opt.alpha;
      params.max_witnesses        = opt.max_witnesses;
      params.leaf_occlusion_alpha = opt.leaf_occlusion;
      params.dataset_max_abs      = opt.dataset_max_abs;
      params.fanout_level0        = cfg.level0;
      params.fanout_level1        = cfg.level1;
      params.min_leaf_size        = opt.min_leaf_size;
      params.max_leaders          = opt.max_leaders;
      params.leader_fraction      = opt.leader_fraction;

      auto graph = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, degree);

      raft::resource::sync_stream(res);
      double build_seconds = 0.0;
      double peak_gib      = 0.0;
      double peak_delta    = 0.0;
      bool built           = true;
      {
        device_ballast ballast(opt.devcap_gib);
        gp::detail::host_build_stats host_stats;
        memory_poller mem;
        const auto t0 = std::chrono::steady_clock::now();
        try {
          if (opt.host_dataset && opt.host_half) {
            if (opt.use_public) {
              cuvs::neighbors::experimental::gpipnn::build_graph(
                res, params, host_half_view, graph.view());
            } else {
              gp::detail::build_graph<half>(res, params, host_half_view, graph.view(), &host_stats);
            }
          } else if (opt.host_dataset) {
            if (opt.use_public) {
              cuvs::neighbors::experimental::gpipnn::build_graph(
                res, params, host_base_view, graph.view());
            } else {
              gp::detail::build_graph<float>(
                res, params, host_base_view, graph.view(), &host_stats);
            }
          } else if (opt.use_public) {
            cuvs::neighbors::experimental::gpipnn::build_graph(
              res, params, base_view, graph.view());
          } else {
            // The same code, compiled into this binary, so the prune knobs are reachable without
            // an exported parameter.
            gp::detail::build_graph<float>(res, params, base_view, graph.view());
          }
          raft::resource::sync_stream(res);
        } catch (const std::exception& e) {
          if (opt.devcap_gib <= 0.0) { throw; }
          built = false;
          std::cout << "  build failed with " << opt.devcap_gib
                    << " GiB of device memory free: " << std::string(e.what()).substr(0, 300)
                    << std::endl;
        }
        const auto t1 = std::chrono::steady_clock::now();
        build_seconds = std::chrono::duration<double>(t1 - t0).count();
        peak_gib      = mem.peak_total_gib();
        peak_delta    = mem.peak_delta_gib();
        std::cout << "  build: " << std::fixed << std::setprecision(2) << build_seconds << " s"
                  << std::endl;
        std::cout << "  peak device memory: " << std::setprecision(2) << peak_gib
                  << " GiB resident, " << peak_delta << " GiB added by the build" << std::endl;
        if (built && opt.host_dataset && !opt.use_public) { print_host_build_stats(host_stats); }
      }
      if (!built) { continue; }
      if (opt.padcheck) {
        raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream);
        raft::resource::sync_stream(res);
        const auto [slots, rows] = measure_ring_padding(h_graph, n_rows, degree);
        std::cout << "  ring-pad slots = " << std::setprecision(4) << (100.0 * slots)
                  << "% of all slots, over " << (100.0 * rows) << "% of rows" << std::endl;
      }

      config_result r;
      r.name           = cfg.name;
      r.build_seconds  = build_seconds;
      r.peak_gib       = peak_gib;
      r.peak_delta_gib = peak_delta;
      r.out_degree     = degree;

      if (opt.diagnostics) {
        if (opt.graph_diagnostics) {
          raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream);
          raft::resource::sync_stream(res);
          r.diag = run_graph_diagnostics(res, *ranks_ctx, degree, h_graph);
          if (opt.deep) {
            r.pre_prune_recall_at_k = run_deep_diagnostics(res, base_view, *ranks_ctx, params);
          }
        }

        auto index = cuvs::neighbors::cagra::device_padded_index<float, uint32_t>(
          res, opt.metric, padded.view, raft::make_const_mdspan(graph.view()));
        r.sweep = run_search_sweep(
          res, index, queries_view, gt.data, gt.n_cols, opt.self_skip, opt.self_offset);
      }
      results.push_back(std::move(r));

      // The same graph, with every unreachable point given one incoming edge. Recall is now
      // bitwise reproducible, so any difference between these two rows is real rather than run
      // noise -- which is what makes this measurement worth anything.
      if (opt.diagnostics && opt.graph_diagnostics && opt.reverse_repair) {
        std::cout << "\n=== " << cfg.name << " + reverse-edge repair ===" << std::endl;
        auto repaired         = h_graph;
        const int64_t n_fixed = repair_reverse_edges(repaired, n_rows, degree);
        std::cout << "    repaired " << n_fixed << " zero-in-degree points" << std::endl;

        auto rgraph = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, degree);
        raft::update_device(rgraph.data_handle(), repaired.data(), repaired.size(), stream);
        raft::resource::sync_stream(res);

        config_result rr;
        rr.name           = cfg.name + " +rev";
        rr.build_seconds  = build_seconds;
        rr.peak_gib       = peak_gib;
        rr.peak_delta_gib = peak_delta;
        rr.out_degree     = degree;
        rr.diag           = run_graph_diagnostics(res, *ranks_ctx, degree, repaired);
        auto rindex       = cuvs::neighbors::cagra::device_padded_index<float, uint32_t>(
          res, opt.metric, padded.view, raft::make_const_mdspan(rgraph.view()));
        rr.sweep = run_search_sweep(
          res, rindex, queries_view, gt.data, gt.n_cols, opt.self_skip, opt.self_offset);
        results.push_back(std::move(rr));
      }
    }

    // ----------------------------------------------------------------------------------------
    // CAGRA / NN-descent baseline at matched degree
    // ----------------------------------------------------------------------------------------
    if (opt.with_cagra) {
      const bool ivfpq       = opt.cagra_build == options::cagra_path::ivf_pq;
      std::string cagra_name = ivfpq ? "CAGRA IVF-PQ" : "CAGRA NN-Descent";
      if (ivfpq) {
        std::ostringstream tag;
        if (opt.pq_probes > 0) { tag << " p" << opt.pq_probes; }
        if (opt.pq_refine > 0.0f) { tag << " r" << opt.pq_refine; }
        if (opt.pq_bits > 0) { tag << " b" << opt.pq_bits; }
        if (opt.pq_dim > 0) { tag << " d" << opt.pq_dim; }
        if (opt.pq_batch > 0) { tag << " q" << opt.pq_batch; }
        cagra_name += tag.str();
      }
      std::cout << "\n=== " << cagra_name << " (graph_degree=" << degree
                << ", intermediate=" << opt.intermediate_degree;
      if (!ivfpq) { std::cout << ", max_iterations=" << opt.nnd_iters; }
      std::cout << ") ===" << std::endl;

      cuvs::neighbors::cagra::index_params params;
      params.metric                    = opt.metric;
      params.graph_degree              = static_cast<size_t>(degree);
      params.intermediate_graph_degree = static_cast<size_t>(opt.intermediate_degree);
      if (ivfpq) {
        // The shipped heuristic for this dataset shape, so the variant measured by default is the
        // one a caller would actually get; the pq* options tune on top of it.
        auto pq = cuvs::neighbors::cagra::graph_build_params::ivf_pq_params(
          raft::matrix_extent<int64_t>{n_rows, dim}, params.metric);
        if (opt.pq_probes > 0) { pq.search_params.n_probes = opt.pq_probes; }
        if (opt.pq_refine > 0.0f) { pq.refinement_rate = opt.pq_refine; }
        if (opt.pq_bits > 0) { pq.build_params.pq_bits = opt.pq_bits; }
        if (opt.pq_dim > 0) { pq.build_params.pq_dim = opt.pq_dim; }
        if (opt.pq_batch > 0) {
          pq.search_params.max_internal_batch_size = opt.pq_batch;
        } else if (pq.refinement_rate > 1.0f) {
          const double per_query = static_cast<double>(opt.intermediate_degree) *
                                   pq.refinement_rate * static_cast<double>(dim) * sizeof(float);
          const auto cap =
            static_cast<uint32_t>(std::max(1024.0, (16.0 * (1ull << 30)) / per_query));
          pq.search_params.max_internal_batch_size =
            std::min(pq.search_params.max_internal_batch_size, cap);
        }
        std::cout << "  ivf-pq: n_lists=" << pq.build_params.n_lists
                  << " pq_dim=" << pq.build_params.pq_dim << " pq_bits=" << pq.build_params.pq_bits
                  << " n_probes=" << pq.search_params.n_probes
                  << " refinement_rate=" << pq.refinement_rate
                  << " batch=" << pq.search_params.max_internal_batch_size << std::endl;
        params.graph_build_params = pq;
      } else {
        auto nnd = cuvs::neighbors::cagra::graph_build_params::nn_descent_params(
          static_cast<size_t>(opt.intermediate_degree));
        nnd.max_iterations        = opt.nnd_iters;
        params.graph_build_params = nnd;
      }

      raft::resource::sync_stream(res);
      double build_seconds = 0.0;
      double peak_gib      = 0.0;
      double peak_delta    = 0.0;
      // The poller is heap-held rather than scoped, so that the index it measures can be
      // declared with `auto` and outlive it without naming its type.
      auto mem      = std::make_unique<memory_poller>();
      const auto t0 = std::chrono::steady_clock::now();
      auto index    = cuvs::neighbors::cagra::build(res, params, padded.view);
      raft::resource::sync_stream(res);
      const auto t1 = std::chrono::steady_clock::now();
      build_seconds = std::chrono::duration<double>(t1 - t0).count();
      peak_gib      = mem->peak_total_gib();
      peak_delta    = mem->peak_delta_gib();
      mem.reset();

      std::cout << "  build: " << std::fixed << std::setprecision(2) << build_seconds << " s"
                << std::endl;
      std::cout << "  peak device memory: " << std::setprecision(2) << peak_gib << " GiB resident, "
                << peak_delta << " GiB added by the build" << std::endl;

      auto graph = index.graph();
      if (graph.extent(1) != degree) {
        std::cout << "  note: CAGRA returned degree " << graph.extent(1) << std::endl;
      }

      config_result r;
      r.name           = cagra_name;
      r.build_seconds  = build_seconds;
      r.peak_gib       = peak_gib;
      r.peak_delta_gib = peak_delta;
      r.out_degree     = graph.extent(1);
      if (opt.diagnostics) {
        if (opt.graph_diagnostics) {
          std::vector<uint32_t> h_cagra(static_cast<size_t>(graph.extent(0)) * graph.extent(1));
          raft::update_host(h_cagra.data(), graph.data_handle(), h_cagra.size(), stream);
          raft::resource::sync_stream(res);
          r.diag = run_graph_diagnostics(res, *ranks_ctx, graph.extent(1), h_cagra);
        }
        r.sweep = run_search_sweep(
          res, index, queries_view, gt.data, gt.n_cols, opt.self_skip, opt.self_offset);
      }
      results.push_back(std::move(r));
    }

    // ----------------------------------------------------------------------------------------
    // cuVS Vamana build, searched through CAGRA
    // ----------------------------------------------------------------------------------------
    if (opt.with_vamana) {
      std::cout << "\n=== Vamana (graph_degree=" << degree << ", visited=" << opt.vamana_visited
                << ", iters=" << opt.vamana_iters << ", max_fraction=" << opt.vamana_max_fraction
                << ") ===" << std::endl;

      cuvs::neighbors::vamana::index_params params;
      params.metric       = opt.metric;
      params.graph_degree = static_cast<uint32_t>(degree);
      params.visited_size = opt.vamana_visited;
      params.vamana_iters = opt.vamana_iters;
      params.max_fraction = opt.vamana_max_fraction;

      raft::resource::sync_stream(res);
      auto mem      = std::make_unique<memory_poller>();
      const auto t0 = std::chrono::steady_clock::now();
      auto vindex   = cuvs::neighbors::vamana::build(res, params, base_view);
      raft::resource::sync_stream(res);
      const auto t1              = std::chrono::steady_clock::now();
      const double build_seconds = std::chrono::duration<double>(t1 - t0).count();
      const double peak_gib      = mem->peak_total_gib();
      const double peak_delta    = mem->peak_delta_gib();
      mem.reset();

      std::cout << "  build: " << std::fixed << std::setprecision(2) << build_seconds << " s"
                << std::endl;
      std::cout << "  peak device memory: " << std::setprecision(2) << peak_gib << " GiB resident, "
                << peak_delta << " GiB added by the build" << std::endl;

      auto graph = vindex.graph();

      config_result r;
      r.name           = "Vamana";
      r.build_seconds  = build_seconds;
      r.peak_gib       = peak_gib;
      r.peak_delta_gib = peak_delta;
      r.out_degree     = graph.extent(1);
      if (opt.diagnostics) {
        if (opt.graph_diagnostics) {
          std::vector<uint32_t> h_vam(static_cast<size_t>(graph.extent(0)) * graph.extent(1));
          raft::update_host(h_vam.data(), graph.data_handle(), h_vam.size(), stream);
          raft::resource::sync_stream(res);
          r.diag = run_graph_diagnostics(res, *ranks_ctx, graph.extent(1), h_vam);
        }
        // The dataset view is Vamana's own CAGRA-padded storage, so no second copy is made;
        // `vindex` owns it and must outlive the index built on top of it.
        auto index = cuvs::neighbors::cagra::device_padded_index<float, uint32_t>(
          res, opt.metric, vindex.data(), graph);
        r.sweep = run_search_sweep(
          res, index, queries_view, gt.data, gt.n_cols, opt.self_skip, opt.self_offset);
      }
      results.push_back(std::move(r));
    }

    // ----------------------------------------------------------------------------------------
    // Summary
    // ----------------------------------------------------------------------------------------
    std::cout << "\n\n================ SUMMARY (n=" << n_rows << ", dim=" << dim
              << ", degree=" << degree << ", " << n_queries
              << " queries) ================" << std::endl;

    std::cout << std::left << std::setw(20) << "config" << std::right << std::setw(11)
              << "build(s)";
    for (auto itopk : kItopkSweep) {
      std::cout << std::setw(11) << ("r@" + std::to_string(itopk));
    }
    std::cout << std::setw(13) << "graph_rec" << std::setw(11) << "pre_rec" << std::setw(11)
              << "ringpad%" << std::setw(11) << "rank>1k%" << std::setw(11) << "indeg=0"
              << std::setw(11) << "peak_GiB" << std::endl;

    for (const auto& r : results) {
      std::cout << std::left << std::setw(20) << r.name << std::right << std::setw(11) << std::fixed
                << std::setprecision(2) << r.build_seconds;
      for (const auto& p : r.sweep) {
        std::cout << std::setw(11) << std::setprecision(4) << p.recall;
      }
      std::cout << std::setw(13) << std::setprecision(4) << r.diag.graph_recall_at_k;
      if (r.pre_prune_recall_at_k >= 0.0) {
        std::cout << std::setw(11) << std::setprecision(4) << r.pre_prune_recall_at_k;
      } else {
        std::cout << std::setw(11) << "-";
      }
      std::cout << std::setw(11) << std::setprecision(2) << (100.0 * r.diag.ring_pad_fraction)
                << std::setw(11) << (100.0 * r.diag.frac_rank_over_1000) << std::setw(11)
                << r.diag.indegree.zeros << std::setw(11) << std::setprecision(2) << r.peak_gib
                << std::endl;
    }

    // ----------------------------------------------------------------------------------------
    // CSV, appended so that a sweep across several invocations lands in one artifact. Written
    // from the same structs the summary prints, so the two cannot disagree.
    // ----------------------------------------------------------------------------------------
    if (!opt.csv_path.empty()) {
      const bool fresh = !std::ifstream(opt.csv_path).good();
      std::ofstream csv(opt.csv_path, std::ios::app);
      if (!csv) { throw std::runtime_error("cannot append to " + opt.csv_path); }
      if (fresh) {
        csv << "label,config,n_rows,dim,degree,fanout0,fanout1,leaf_degree,hash_bits,"
               "max_candidates,max_leaf_size,min_leaf_size,max_leaders,leader_frac,alpha,"
               "interdeg,nnditer,visited,vamiters,maxfrac,build_s,peak_gib,peak_delta_gib";
        for (auto itopk : kItopkSweep) {
          csv << ",r" << itopk;
        }
        for (auto itopk : kItopkSweep) {
          csv << ",qps" << itopk;
        }
        csv << ",graph_recall,ringpad_pct,rank_gt1k_pct,indeg0,indeg0_real,indeg_mean,"
               "gt_comparable,self_skip\n";
      }
      for (const auto& r : results) {
        // Fanout is only meaningful for the GPiPNN rows; the CAGRA row leaves it blank rather
        // than reporting a number that does not apply to it.
        std::string f0;
        std::string f1;
        for (const auto& cfg : opt.fanouts) {
          if (r.name.rfind(cfg.name, 0) == 0) {
            f0 = std::to_string(cfg.level0);
            f1 = std::to_string(cfg.level1);
          }
        }
        csv << opt.label << ",\"" << r.name << "\"," << n_rows << ',' << dim << ',' << r.out_degree
            << ',' << f0 << ',' << f1 << ',' << opt.leaf_degree << ',' << opt.hash_bits << ','
            << opt.max_candidates << ',' << opt.max_leaf_size << ',' << opt.min_leaf_size << ','
            << opt.max_leaders << ',' << opt.leader_fraction << ',' << opt.alpha << ',';
        // CAGRA's two build knobs. Blank on the GPiPNN rows, which they do not apply to, for the
        // same reason fanout is blank on the CAGRA row.
        if (r.name.rfind("CAGRA", 0) == 0) {
          csv << opt.intermediate_degree << ',';
          // NN-descent only; IVF-PQ does not iterate.
          if (opt.cagra_build == options::cagra_path::nn_descent) { csv << opt.nnd_iters; }
        } else {
          csv << ',';
        }
        // Vamana's three build knobs, blank on the arms they do not apply to. Written with an
        // explicit precision rather than inheriting the stream's: the loop leaves `setprecision`
        // wherever the previous row's last field put it, which would round 0.06 to 0.
        csv << ',';
        if (r.name == "Vamana") {
          csv << opt.vamana_visited << ',' << std::fixed << std::setprecision(2) << opt.vamana_iters
              << ',' << std::setprecision(3) << opt.vamana_max_fraction;
        } else {
          csv << ",,";
        }
        csv << ',' << std::fixed << std::setprecision(3) << r.build_seconds << ',' << r.peak_gib
            << ',' << r.peak_delta_gib;
        for (size_t i = 0; i < kItopkSweep.size(); i++) {
          csv << ',';
          if (i < r.sweep.size()) { csv << std::setprecision(4) << r.sweep[i].recall; }
        }
        for (size_t i = 0; i < kItopkSweep.size(); i++) {
          csv << ',';
          if (i < r.sweep.size()) { csv << std::setprecision(0) << r.sweep[i].qps; }
        }
        if (opt.diagnostics && opt.graph_diagnostics) {
          csv << ',' << std::setprecision(4) << r.diag.graph_recall_at_k << ','
              << std::setprecision(3) << (100.0 * r.diag.ring_pad_fraction) << ','
              << (100.0 * r.diag.frac_rank_over_1000) << ',' << r.diag.indegree.zeros << ','
              << r.diag.indegree.zeros_real_edges_only << ',' << std::setprecision(2)
              << r.diag.indegree.mean;
        } else {
          // Six empty fields, one per diagnostic column above.
          csv << ",,,,,,";
        }
        csv << ',' << (gt_valid ? 1 : 0) << ',' << (opt.self_skip ? 1 : 0) << '\n';
      }
      std::cout << "\nappended " << results.size() << " row(s) to " << opt.csv_path << std::endl;
    }

    std::cout << "\nQPS (batch of " << n_queries << ", mean of " << kSearchReps << " reps)"
              << std::endl;
    std::cout << std::left << std::setw(20) << "config" << std::right;
    for (auto itopk : kItopkSweep) {
      std::cout << std::setw(11) << ("q@" + std::to_string(itopk));
    }
    std::cout << std::endl;
    for (const auto& r : results) {
      std::cout << std::left << std::setw(20) << r.name << std::right;
      for (const auto& p : r.sweep) {
        std::cout << std::setw(11) << std::fixed << std::setprecision(0) << p.qps;
      }
      std::cout << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "\nFAILED: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
