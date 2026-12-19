/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "build_jobs.cuh"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "hash_prune.cuh"
#include "out_of_core/worker_managers.cuh"
#include "partition.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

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
  // ****************************************************************************************************
  // // Setup workers and work queues
  // ****************************************************************************************************
  // //
  const auto build_start = std::chrono::steady_clock::now();
  auto gpu_alloc_stream  = raft::resource::get_cuda_stream(res);
  auto workspace_mr      = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<half> half_storage(0, gpu_alloc_stream, workspace_mr);
  rmm::device_uvector<float> norms(0, gpu_alloc_stream, workspace_mr);
  const half* scoring_data = nullptr;  // TODO(sdickman): get rid of raw pointer here

  auto& pinned_host_pool =
    get_pinned_pool(res, static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots));
  gpu_buffer device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res};

  // job.synchronize() must be called after the last job is added to the queues
  compute_job_synchronizer job_synchronizer;
  gpipnn_host_manager host_manager{static_cast<std::ptrdiff_t>(params.num_workers)};
  gpipnn_dev_manager dev_manager{res};

  // ****************************************************************************************************
  // // Initial setup: cast half storage and calculate norms
  // ****************************************************************************************************
  // //
  dev_manager.push_job(std::make_unique<gpipnn_setup_gpu_job<DataT>>(
    job_synchronizer, params, dataset, graph, half_storage, norms, scoring_data));

  job_synchronizer.synchronize();

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  auto scoring_view =
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  // ****************************************************************************************************
  // // Single-Stage Ball Carve
  // ****************************************************************************************************
  // //
  const int64_t init_chunks = 10;
  const int64_t chunk_size  = n_rows / init_chunks;
  const int64_t remainder   = n_rows % init_chunks;
  std::vector<runs> initial_runs;
  initial_runs.reserve(init_chunks);
  int64_t begin = 0;
  for (int64_t chunk_idx = 0; chunk_idx < init_chunks; ++chunk_idx) {
    // Give the first chunk the remainder.
    const int64_t size = chunk_size + (chunk_idx == 0 ? remainder : 0);
    auto& chunk        = initial_runs.emplace_back(gpu_alloc_stream, workspace_mr);
    chunk.members.resize(size, gpu_alloc_stream);
    raft::linalg::map_offset(
      res,
      raft::make_device_vector_view<id_t, int64_t>(chunk.members.data(), size),
      [begin] __device__(int64_t offset) { return static_cast<id_t>(begin + offset); });
    set_layout(res, chunk, std::vector<int64_t>{0, size}, std::vector<int64_t>{chunk_idx}, false);
    begin += size;
  }

  // Round 0's leader count: sized by rate, floored at the fanout and capped by `max_leaders`.
  // The cap is what keeps the top level from widening, since round 0 scores every point against
  // every leader and so costs `n_rows * n_leaders * dim`.
  const int64_t n_leaders =
    std::clamp<int64_t>(static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
                        params.fanout_level0,
                        std::min<int64_t>(params.max_leaders, n_rows));

  // A global leader sample, carving the dataset into the top-level buckets.
  round_config config{.fanout                        = static_cast<int64_t>(params.fanout_level0),
                      /* split_above */ .split_above = params.max_leaf_size,
                      /* target_size */ .target_size =
                        std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
                      /* max_leaders */ .max_leaders = n_leaders};

  rmm::device_uvector<id_t> leaders(n_leaders, gpu_alloc_stream, workspace_mr);
  {
    const run_plan plan{.member_begin = 0,
                        .member_count = n_rows,
                        .slot_begin   = 0,
                        .slot_count   = n_leaders,
                        .is_split     = true,
                        .seed         = run_sampling_seed(params.seed, 0, 0)};
    rmm::device_uvector<run_plan> d_plan(1, gpu_alloc_stream, workspace_mr);
    raft::update_device(d_plan.data(), &plan, 1, gpu_alloc_stream);
    // Global row IDs are the identity membership, so no full-size members array is needed.
    raft::launch_kernel(res,
                        1,
                        128,
                        sample_leaders_kernel,
                        static_cast<const id_t*>(nullptr),
                        d_plan.data(),
                        int64_t{1},
                        leaders.data());
    // Finish the plan upload and sampling before releasing the plan or submitting jobs that
    // consume the leaders on the worker's compute stream.
    raft::resource::sync_stream(res);
  }
  auto leaders_view = raft::make_device_vector_view<const id_t, int64_t>(leaders.data(), n_leaders);

  for (auto& chunk : initial_runs) {
    dev_manager.push_job(
      std::make_unique<single_stage_ball_carve>(single_stage_ball_carve_context{chunk,
                                                                                leaders_view,
                                                                                config,
                                                                                scoring_view,
                                                                                norms_view,
                                                                                params,
                                                                                device_buffer,
                                                                                pinned_host_pool},
                                                job_synchronizer,
                                                host_manager));
  }
  job_synchronizer.synchronize();

  // ****************************************************************************************************
  // // Remaining work
  // ****************************************************************************************************
  // //
  auto acc = make_accumulator(res, n_rows, params.max_candidates);
  runs leaves{gpu_alloc_stream, workspace_mr};
  dev_manager.push_job(
    std::make_unique<ball_carve_hash_prune_gpu_job<decltype(scoring_view), decltype(norms_view)>>(
      job_synchronizer, params, scoring_view, norms_view, acc, leaves));
  job_synchronizer.synchronize();

  auto prune_order = build_prune_order(res, leaves, n_rows);
  leaves.members.resize(0, gpu_alloc_stream);
  leaves.members.shrink_to_fit(gpu_alloc_stream);
  raft::resource::sync_stream(res);

  const auto elapsed_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - build_start).count();
  log_message(
    "", "GPiPNN work before direct edge prune completed in ", elapsed_seconds, " seconds");

  direct_edge_prune(
    res,
    acc,
    params,
    graph,
    static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
