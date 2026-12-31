/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "fused_leaf_topk.cuh"
#include "hash_prune.cuh"
#include "host_ball_accumulator.cuh"
#include "leaf.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"
#include "partition.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class launch_gpipnn_build final : public gpu_job {
 public:
  explicit launch_gpipnn_build(compute_job_synchronizer& synchronizer) : gpu_job{synchronizer}
  {
  }

 private:
  void execute_impl(raft::resources const&, cuda::stream_ref, cuda::stream_ref) override
  {
    log_message("Launched gpipnn build!");
  }
};

class pipnn_completion_job final : public gpu_job {
 public:
  pipnn_completion_job(compute_job_synchronizer& synchronizer,
                        std::shared_ptr<const host_ball_accumulator> input_acc,
                        const index_params& params,
                        raft::device_matrix_view<const half, int64_t, raft::row_major> scoring_view,
                        raft::device_vector_view<const float, int64_t> norms_view,
                        raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                        std::chrono::steady_clock::time_point build_start)
    : gpu_job{synchronizer},
      input_acc_{std::move(input_acc)},
      params_{params},
      scoring_view_{scoring_view},
      norms_view_{norms_view},
      graph_{graph},
      build_start_{build_start}
  {
  }

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref,
                    cuda::stream_ref) override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> completion_range(
      "gpipnn::pipnn_completion_job");
    auto stream          = raft::resource::get_cuda_stream(compute_res).get();
    const int64_t n_rows = scoring_view_.extent(0);
    // The leaf join merges candidate records into HashPrune's reservoir in batches.
    auto acc = make_accumulator(compute_res, n_rows, params_.max_candidates);

    carve_stats stats;
    auto leaves =
      ball_carve(compute_res, scoring_view_, norms_view_, params_, stats, input_acc_.get());
    RAFT_LOG_DEBUG(
      "gpipnn: %ld leaves over %ld memberships after %ld rounds (%ld chopped, %ld merged, %ld "
      "still oversized)",
      leaves.count(),
      leaves.total(),
      stats.rounds_run,
      stats.chopped_runs,
      stats.merged_runs,
      stats.oversized_left);

    const auto leaf_degree = static_cast<int64_t>(params_.leaf_degree);
    const auto hash_bits   = static_cast<int32_t>(params_.hash_bits);

    auto sketches = compute_sketches(compute_res, scoring_view_, hash_bits, params_.seed + 7);
    auto sketches_view =
      raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
    rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);

    constexpr int64_t kAutoLeafBatchBytesPerRow = 256;
    constexpr int64_t kMinLeafBatchBytes        = int64_t{512} << 20;
    constexpr int64_t kMaxLeafBatchBytes        = int64_t{6} << 30;
    const int64_t budget =
      params_.leaf_batch_mib > 0
        ? static_cast<int64_t>(params_.leaf_batch_mib) << 20
        : std::clamp(n_rows * kAutoLeafBatchBytesPerRow, kMinLeafBatchBytes, kMaxLeafBatchBytes);
    const int64_t per_member =
      leaf_degree * 2 * static_cast<int64_t>(sizeof(uint64_t) + sizeof(id_t)) * 2;
    const int64_t max_members = std::max<int64_t>(1, budget / per_member);

    int64_t n_batches = 0;
    int64_t n_records = 0;
    for (int64_t lo = 0; lo < leaves.count();) {
      int64_t hi      = lo;
      int64_t members = 0;
      while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
        members += leaves.size_of(hi);
        hi++;
      }
      auto records =
        leaf_pick_range(compute_res, scoring_view_, norms_view_, leaves, leaf_degree, lo, hi);
      n_records += records.n_valid;
      hash_prune_merge(compute_res, sketches_view, records, params_, row_begin, acc);
      lo = hi;
      n_batches++;
    }
    RAFT_LOG_DEBUG("gpipnn: %ld candidate edge records over %ld leaf batches (<= %ld members each)",
                   n_records,
                   n_batches,
                   max_members);

    sketches.resize(0, stream);
    sketches.shrink_to_fit(stream);
    row_begin.resize(0, stream);
    row_begin.shrink_to_fit(stream);
    acc.release_hashes(stream);

    auto prune_order = build_prune_order(compute_res, leaves, n_rows);
    leaves.members.resize(0, stream);
    leaves.members.shrink_to_fit(stream);
    raft::resource::sync_stream(compute_res);

    const auto elapsed_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - build_start_).count();
    log_message("GPiPNN work before direct edge prune completed in ", elapsed_seconds, " seconds");

    const auto* order =
      static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr;
    direct_edge_prune(compute_res, acc, params_, graph_, order);
    raft::resource::sync_stream(compute_res);
  }

  std::shared_ptr<const host_ball_accumulator> input_acc_;
  const index_params& params_;
  raft::device_matrix_view<const half, int64_t, raft::row_major> scoring_view_;
  raft::device_vector_view<const float, int64_t> norms_view_;
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph_;
  std::chrono::steady_clock::time_point build_start_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
