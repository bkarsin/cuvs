/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "hash_prune.cuh"
#include "leaf.cuh"
#include "out_of_core/back_half.cuh"
#include "out_of_core/bucket_batch.cuh"
#include "out_of_core/round0_carve.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <optional>
#include <type_traits>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * Everything `build_graph` does after ball carving: the leaf join and HashPrune over batches of
 * leaves, the prune order, and DirectEdgePrune, consuming `leaves`.
 *
 * Separate so that leaves carved some other way, such as from an out-of-core round 0, finish the
 * build exactly as carved ones do.
 */
inline void build_graph_from_leaves(
  raft::resources const& res,
  const index_params& params,
  raft::device_matrix_view<const half, int64_t, raft::row_major> scoring_view,
  raft::device_vector_view<const float, int64_t> norms_view,
  runs& leaves,
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = scoring_view.extent(0);

  // The paper picks top-2 while we use default of 4 which we found to be better empirically.
  const auto leaf_degree = static_cast<int64_t>(params.leaf_degree);
  const auto hash_bits   = static_cast<int32_t>(params.hash_bits);

  auto sketches = compute_sketches(res, scoring_view, hash_bits, params.seed + 7);
  auto sketches_view =
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
  auto acc = make_accumulator(res, n_rows, params.max_candidates);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);

  // Leaves are packed into ranges by member count, since that is what the record array is
  // proportional to. A single leaf always forms a range on its own if it has to, so the loop
  // makes progress whatever the budget.
  const int64_t max_members = leaf_batch_max_members(params, n_rows, leaf_degree);

  int64_t n_batches = 0;
  int64_t n_records = 0;
  for (int64_t lo = 0; lo < leaves.count();) {
    int64_t hi      = lo;
    int64_t members = 0;
    while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
      members += leaves.size_of(hi);
      hi++;
    }
    auto records = leaf_pick_range(
      res, scoring_view, norms_view, leaves, leaf_degree, lo, hi, params.leaf_occlusion_alpha);
    n_records += records.n_valid;
    hash_prune_merge(res, sketches_view, records, params, row_begin, acc);
    lo = hi;
    n_batches++;
  }
  RAFT_LOG_DEBUG("gpipnn: %ld candidate edge records over %ld leaf batches (<= %ld members each)",
                 n_records,
                 n_batches,
                 max_members);

  // The prune's row order is the last thing the partition is needed for. See `build_prune_order`
  // for details. A skipped prune only copies rows, so their order does not matter.
  auto prune_order = prune_skipped(params) ? rmm::device_uvector<id_t>(0, stream)
                                           : build_prune_order(res, leaves, n_rows);

  // Nothing below reads the partition, the sketches, the owner bounds or the per-entry hashes.
  leaves.members.resize(0, stream);
  leaves.members.shrink_to_fit(stream);
  sketches.resize(0, stream);
  sketches.shrink_to_fit(stream);
  row_begin.resize(0, stream);
  row_begin.shrink_to_fit(stream);
  acc.release_hashes(stream);

  direct_edge_prune(
    res,
    acc,
    params,
    graph,
    static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr);
}

/**
 * Builds a GPiPNN proximity graph.
 *
 * The four phases are strictly sequential, but the third does not wait for the second to finish:
 * the candidates are transient and HashPrune folds them into a fixed-size reservoir and
 * nothing downstream reads them again. So, the leaf join runs a range of leaves at a time and
 * each range's records are merged and released before the next is built. Peak memory is the
 * HashPrune reservoirs plus the batch budget, and batches has no impact on the resulting graph.
 *
 * See cuvs::neighbors::experimental::gpipnn::build_graph.
 */
template <typename DataT>
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                "gpipnn: only float, half, int8 and uint8 datasets are supported");

  const auto arch_problem = gpipnn_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  check_params(params, n_rows, dim, graph);

  auto stream = raft::resource::get_cuda_stream(res).get();

  // All scoring runs on half operands with fp32 accumulation and every other type is converted
  // here. A dataset whose magnitudes do not fit half is rescaled by one shared power of two
  // first, which preserves the neighbour ordering; see `half_cast_scale`.
  //
  // Cosine is also handled entirely here by scaling each row to unit norm as it is converted (see
  // `normalize_rows_to_half_kernel`), which bounds every element by 1 and needs no rescaling.
  const bool normalize = params.metric == cuvs::distance::DistanceType::CosineExpanded;
  rmm::device_uvector<half> half_storage(0, stream);
  const half* scoring_data = nullptr;
  if constexpr (std::is_same_v<DataT, half>) {
    if (!normalize) { scoring_data = dataset.data_handle(); }
  }
  if (scoring_data == nullptr) {
    half_storage.resize(n_rows * dim, stream);
    // Non-empty only on the float path below, and only when the peak was asserted rather than
    // measured, which is the one case where it can be wrong. A measured peak cannot overflow by
    // construction, since `half_cast_scale` lands it just under the top of the range.
    rmm::device_uvector<int> overflowed(0, stream);
    if (normalize) {
      raft::launch_kernel(res,
                          n_rows,
                          256,
                          normalize_rows_to_half_kernel<DataT, 256>,
                          dataset.data_handle(),
                          half_storage.data(),
                          n_rows,
                          dim);
    } else {
      // Only float can fall outside the range half represents: int8 and uint8 are bounded by
      // 255, and a half input is representable by definition.
      float scale = 1.0f;
      if constexpr (std::is_same_v<DataT, float>) {
        float max_abs = params.dataset_max_abs;
        if (max_abs > 0.0f) {
          overflowed.resize(1, stream);
          raft::matrix::fill(
            res, raft::make_device_vector_view<int, int64_t>(overflowed.data(), 1), 0);
        } else {
          max_abs = finite_max_abs(res, dataset.data_handle(), n_rows * dim);
        }
        scale = half_cast_scale(max_abs);
        if (scale != 1.0f) {
          RAFT_LOG_DEBUG(
            "gpipnn: dataset magnitudes peak at %g, outside the range half holds usefully; "
            "scaling by %g before conversion, which leaves the neighbour ordering unchanged",
            static_cast<double>(max_abs),
            static_cast<double>(scale));
        }
      }
      cast_to_half(res,
                   dataset.data_handle(),
                   half_storage.data(),
                   n_rows * dim,
                   scale,
                   overflowed.is_empty() ? nullptr : overflowed.data());
    }
    // Reading the flag back is skipped under dry run, where `overflowed` aliases the shared probe
    // buffer and holds nothing. It only decides whether to throw, never a size, so assuming no
    // overflow leaves the measured footprint exactly what it would have been.
    if (!overflowed.is_empty() && !raft::resource::get_dry_run_flag(res)) {
      // Costs a sync, but only on the path that skipped the one `finite_max_abs` does, so
      // asserting the peak still removes a pass over the dataset rather than trading for it.
      int flag = 0;
      raft::update_host(&flag, overflowed.data(), 1, stream);
      raft::resource::sync_stream(res);
      RAFT_EXPECTS(flag == 0,
                   "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
                   "conversion to half overflowed; every distance touching those elements would "
                   "be NaN. Raise it, or leave it at 0 to have the build measure it",
                   static_cast<double>(params.dataset_max_abs));
    }
    scoring_data = half_storage.data();
  }
  auto scoring_view =
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);

  rmm::device_uvector<float> norms(n_rows, stream);
  row_norms(scoring_data, n_rows, dim, norms.data(), stream);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  carve_stats stats;
  auto leaves = ball_carve(res, scoring_view, norms_view, params, stats);
  RAFT_LOG_DEBUG(
    "gpipnn: %ld leaves over %ld memberships after %ld rounds (%ld chopped, %ld merged, %ld still "
    "oversized)",
    leaves.count(),
    leaves.total(),
    stats.rounds_run,
    stats.chopped_runs,
    stats.merged_runs,
    stats.oversized_left);

  build_graph_from_leaves(res, params, scoring_view, norms_view, leaves, graph);
}

/**
 * Builds a GPiPNN proximity graph over a dataset in host memory, into a graph in host memory.
 *
 * Round 0 of ball carving streams the rows from the host a chunk at a time on out-of-core workers
 * (`ooc_round0`), converting each chunk to the fp16 scoring operand on the device and copying it
 * back to host memory. The rest of the carve and the leaf join then run a group of top-level
 * buckets at a time, staging only that group's rows (see `build_graph_bucket_batched`), and
 * HashPrune's reservoirs and the graph live in host memory. Nothing on the device is sized by the
 * dataset but the staged prune's per-point row map.
 *
 * Host memory holds the operand, `n_rows * dim * 2` bytes unless the dataset is half under L2 and
 * so is the operand already, besides the reservoirs and the graph.
 *
 * The graph is the one `build_graph` gives for the same rows on the device. Float rows under L2
 * are scaled chunk by chunk unless `dataset_max_abs` asserts the peak; either way the operand is
 * converted at the dataset's global scale, as `build_graph` converts it.
 */
/** Where a host-dataset build's time went. */
struct host_build_stats {
  double round0_ms = 0.0;
  bucket_batch_stats bucket;
  double wall_ms = 0.0;
};

template <typename DataT>
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                 raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                 host_build_stats* stats = nullptr)
{
  const auto wall_start = std::chrono::steady_clock::now();
  static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                "gpipnn: only float, half, int8 and uint8 datasets are supported");
  const auto arch_problem = gpipnn_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  check_params(params, n_rows, dim, graph);
  auto stream       = raft::resource::get_cuda_stream(res).get();
  const bool cosine = params.metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool dry    = raft::resource::get_dry_run_flag(res);

  // A dataset that fits in one leaf has no round 0 to stream; it is small enough to build whole on
  // the device.
  if (n_rows <= static_cast<int64_t>(params.max_leaf_size)) {
    rmm::device_uvector<DataT> on_device(n_rows * dim, stream);
    rmm::device_uvector<id_t> on_device_graph(n_rows * graph.extent(1), stream);
    if (!dry) {
      raft::update_device(on_device.data(), dataset.data_handle(), n_rows * dim, stream);
    }
    detail::build_graph<DataT>(res,
                               params,
                               raft::make_device_matrix_view<const DataT, int64_t, raft::row_major>(
                                 on_device.data(), n_rows, dim),
                               raft::make_device_matrix_view<id_t, int64_t, raft::row_major>(
                                 on_device_graph.data(), n_rows, graph.extent(1)));
    if (!dry) {
      raft::update_host(
        graph.data_handle(), on_device_graph.data(), on_device_graph.size(), stream);
      raft::resource::sync_stream(res);
    }
    return;
  }

  // Pinning the back half's staging and touching its host reservoirs take seconds, and neither
  // depends on anything before HashPrune, so both start now, behind round 0 and the carve. Leaves
  // are rarely larger than `max_leaf_size`; if one is, HashPrune pins its own staging.
  //
  // The reservoirs are touched by half the host's threads: enough to have them ready before the
  // first merge, while leaving round 0 and the first group's staging the rest. With the prune
  // skipped and as many reservoir slots as graph slots, the reservoir ids are the graph, so they
  // are kept in the graph's own memory and the build ends without copying them.
  //
  // The device budget the bucket groups are planned into is taken now, before anything is on the
  // device, since it also sizes the pinned block: the largest group bounds the leaf join's batches.
  const int64_t budget = default_bucket_budget_bytes();
  std::optional<pinned_arena> arena;
  std::optional<host_accumulator_prefetch> reservoirs;
  if (!dry) {
    arena.emplace(ooc_back_half_pinned_bytes(
      params, n_rows, params.max_leaf_size, bucket_batch_rows(budget, dim, n_rows)));
    const bool ids_in_graph =
      prune_skipped(params) && static_cast<int64_t>(params.max_candidates) == graph.extent(1);
    reservoirs.emplace(n_rows,
                       params.max_candidates,
                       std::max(1, default_host_threads() / 2),
                       ids_in_graph ? graph.data_handle() : nullptr);
  }
  // The fp16 operand stays in host memory, and the device only ever holds a group of buckets'
  // rows of it. A half dataset under L2 already is the operand; otherwise round 0 converts each
  // chunk on the device and copies it back.
  const bool input_is_operand = std::is_same_v<DataT, half> && !cosine;
  host_vector<half> host_operand(input_is_operand || dry ? 0 : n_rows * dim);
  const half* operand =
    input_is_operand ? reinterpret_cast<const half*>(dataset.data_handle()) : host_operand.data();
  cpu_runs round0;
  const auto round0_start = std::chrono::steady_clock::now();
  {
    // Round 0's workers share half of what is free; everything they hold is released before the
    // bucket groups are planned into what is free then.
    size_t free_bytes = 0, total_bytes = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    constexpr int64_t kWorkers = 3;
    const auto sizing          = size_round0(
      params, n_rows, dim, sizeof(DataT), static_cast<int64_t>(free_bytes / 2), kWorkers);
    auto workers = make_ooc_workers(res, sizing.n_workers, sizing.pool_bytes * sizing.n_workers);
    round0_workspace ws(sizing.plan, workers, sizeof(DataT), !input_is_operand);
    round0_host_source<DataT> src{dataset.data_handle(), cosine, params.dataset_max_abs, true};
    if (!input_is_operand) { src.host_operand_out = host_operand.data(); }
    const auto scaling = ooc_round0(params, sizing.plan, src, workers, ws, round0);
    if (scaling.scale != 1.0f) {
      RAFT_LOG_DEBUG(
        "gpipnn: dataset magnitudes peak at %g, outside the range half holds usefully; "
        "scaled by %g on the way in, which leaves the neighbour ordering unchanged",
        static_cast<double>(scaling.peak),
        static_cast<double>(scaling.scale));
    }
  }

  const auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  if (stats != nullptr) { stats->round0_ms += ms_since(round0_start); }

  build_graph_bucket_batched(res,
                             params,
                             operand,
                             n_rows,
                             dim,
                             round0,
                             graph,
                             arena.has_value() ? &*arena : nullptr,
                             reservoirs.has_value() ? &*reservoirs : nullptr,
                             budget,
                             stats != nullptr ? &stats->bucket : nullptr);
  if (stats != nullptr) { stats->wall_ms += ms_since(wall_start); }
}

/**
 * The host-dataset build into a device graph: built into host memory as the host-graph overload
 * builds it, then uploaded.
 */
template <typename DataT>
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                 host_build_stats* stats = nullptr)
{
  check_params(params, dataset.extent(0), dataset.extent(1), graph);
  const bool dry = raft::resource::get_dry_run_flag(res);
  host_vector<id_t> h_graph(dry ? 0 : graph.size());
  detail::build_graph<DataT>(res,
                             params,
                             dataset,
                             raft::make_host_matrix_view<id_t, int64_t, raft::row_major>(
                               dry ? nullptr : h_graph.data(), graph.extent(0), graph.extent(1)),
                             stats);
  if (dry) { return; }
  auto stream = raft::resource::get_cuda_stream(res).get();
  raft::update_device(graph.data_handle(), h_graph.data(), h_graph.size(), stream);
  raft::resource::sync_stream(res);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
