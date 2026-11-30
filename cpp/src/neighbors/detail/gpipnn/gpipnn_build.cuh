/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "build_jobs.cuh"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "hash_prune.cuh"
#include "partition.cuh"
#include "work_pipelining.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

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
  // **************************************************************************************************** //
  // Setup workers and work queues
  // **************************************************************************************************** //
  const auto build_start = std::chrono::steady_clock::now();
  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<half> half_storage(0, stream);
  rmm::device_uvector<float> norms(0, stream);
  const half* scoring_data = nullptr; // TODO(sdickman): get rid of raw pointer here

  constexpr std::ptrdiff_t kNumWorkers = 5;
  constexpr std::ptrdiff_t kNumCPUBufferSlots = 5; // will be calculated
  constexpr std::ptrdiff_t kNumPinnedBufferSlots = 5; // will be calculated
  constexpr std::ptrdiff_t kNumGPUBufferSlots = 3; // supports pipeline parallelism between h2d, kernel, d2h for single worker
  constexpr std::size_t kCPUBufferSize = std::size_t{1} << 20; // will be calculate
  constexpr std::size_t kPinnedBufferSize = std::size_t{1} << 10; // will be calculate
  constexpr std::size_t kGPUBufferSize = std::size_t{1} << 10; // will be calculate

  // define buffers first so they are destroyed last
  auto gpu_alloc_stream =raft::resource::get_cuda_stream(res);
  pageable_buffer host_buffer{kNumCPUBufferSlots, kCPUBufferSize};
  pinned_buffer pinned_host_buffer{kNumPinnedBufferSlots, kPinnedBufferSize};
  gpu_buffer device_buffer{kNumGPUBufferSlots, kGPUBufferSize, gpu_alloc_stream};

  // job.synchronize() must be called after the last job is added to the queues
  compute_job_synchronizer job_synchronizer; // used in construction of jobs
  cpu_work_queue cpu_queue; // Jobs are NOT executed in serial order (multiple cpu workers)
  gpu_work_queue gpu_queue; // Jobs are exectuded in serial order (one gpu worker)

  gpipnn_host_manager host_manager{kNumWorkers, cpu_queue};
  gpipnn_dev_manager dev_manager{res, gpu_queue};

  // **************************************************************************************************** //
  // Initial setup: cast half storage and calculate norms
  // **************************************************************************************************** //
  gpu_queue.push_job(std::make_unique<gpipnn_setup_gpu_job<DataT>>(
    job_synchronizer, params, dataset, graph, half_storage, norms, scoring_data));

  job_synchronizer.synchronize();

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  auto scoring_view =
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  // **************************************************************************************************** //
  // Temporary
  // **************************************************************************************************** //
  constexpr std::size_t kNumTestJobs = 10;
  rmm::device_uvector<id_t> placeholder_leaders(0, stream);
  auto placeholder_leaders_view =
    raft::make_device_vector_view<id_t>(placeholder_leaders.data(), 0);
  const round_config placeholder_config{
    .fanout = 1, .split_above = 0, .target_size = 1, .max_leaders = 1};
  for (std::size_t job = 0; job < kNumTestJobs; ++job) {
    gpu_queue.push_job(std::make_unique<single_stage_ball_carve>(
      std::make_unique<runs>(stream),
      placeholder_leaders_view,
      placeholder_config,
      scoring_view,
      norms_view,
      params,
      job_synchronizer,
      device_buffer,
      host_buffer,
      pinned_host_buffer,
      cpu_queue));
  }
  job_synchronizer.synchronize();

  // **************************************************************************************************** //
  // Remaining work
  // **************************************************************************************************** //
  auto acc = make_accumulator(res, n_rows, params.max_candidates);
  runs leaves{stream};
  gpu_queue.push_job(
    std::make_unique<ball_carve_hash_prune_gpu_job<decltype(scoring_view), decltype(norms_view)>>(
      job_synchronizer, params, scoring_view, norms_view, acc, leaves));
  job_synchronizer.synchronize();

  auto prune_order = build_prune_order(res, leaves, n_rows);
  leaves.members.resize(0, stream);
  leaves.members.shrink_to_fit(stream);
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
