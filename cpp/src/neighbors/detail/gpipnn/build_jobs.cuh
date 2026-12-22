/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../cuda_event.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "fused_leaf_topk.cuh"
#include "hash_prune.cuh"
#include "host_ball_accumulator.cuh"
#include "leaf.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"
#include "partition.cuh"

#include <driver_types.h>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

struct round0_member_id_op {
  int64_t begin;

  __host__ __device__ auto operator()(int64_t offset) const -> id_t
  {
    return static_cast<id_t>(begin + offset);
  }
};

template <typename DataT>
class gpipnn_setup_gpu_job final : public gpu_job {
 public:
  gpipnn_setup_gpu_job(compute_job_synchronizer& synchronizer,
                       const index_params& params,
                       raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                       build_workspace& workspace)
    : gpu_job{synchronizer}, params_{params}, dataset_{dataset}, workspace_{workspace}
  {
  }

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref,
                    cuda::stream_ref d2h_copy_stream) override
  {
    const auto compute_stream = raft::resource::get_cuda_stream(compute_res).get();
    try {
      prepare_workspace(compute_res, compute_stream, d2h_copy_stream);
    } catch (...) {
      // Report allocation and setup errors to the builder. It owns the workspace.
      workspace_.setup_failure = std::current_exception();
      RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(compute_stream));
      RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(d2h_copy_stream.get()));
    }
  }

  void prepare_workspace(raft::resources const& compute_res,
                         cudaStream_t compute_stream,
                         cuda::stream_ref d2h_copy_stream)
  {
    static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                    std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                  "gpipnn: only float, half, int8 and uint8 datasets are supported");

    const auto arch_problem = gpipnn_arch_problem();
    RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

    const int64_t n_rows = dataset_.extent(0);
    const int64_t dim    = dataset_.extent(1);
    check_params(params_, n_rows, dim, workspace_.graph);

    auto mr            = raft::resource::get_workspace_resource_ref(compute_res);
    auto& storage      = workspace_.storage.emplace(compute_res, params_, compute_stream, mr);
    auto& half_storage = storage.half_storage;
    auto& norms        = storage.norms;

    const bool normalize     = params_.metric == cuvs::distance::DistanceType::CosineExpanded;
    const half* scoring_data = nullptr;
    if constexpr (std::is_same_v<DataT, half>) {
      if (!normalize) { scoring_data = dataset_.data_handle(); }
    }
    if (scoring_data == nullptr) {
      half_storage.resize(n_rows * dim, compute_stream);
      rmm::device_uvector<int> overflowed(0, compute_stream, mr);
      if (normalize) {
        raft::launch_kernel(compute_res,
                            n_rows,
                            256,
                            normalize_rows_to_half_kernel<DataT, 256>,
                            dataset_.data_handle(),
                            half_storage.data(),
                            n_rows,
                            dim);
      } else {
        float scale = 1.0f;
        if constexpr (std::is_same_v<DataT, float>) {
          float max_abs = params_.dataset_max_abs;
          if (max_abs > 0.0f) {
            overflowed.resize(1, compute_stream);
            raft::matrix::fill(
              compute_res, raft::make_device_vector_view<int, int64_t>(overflowed.data(), 1), 0);
          } else {
            max_abs = finite_max_abs(compute_res, dataset_.data_handle(), n_rows * dim);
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
        cast_to_half(compute_res,
                     dataset_.data_handle(),
                     half_storage.data(),
                     n_rows * dim,
                     scale,
                     overflowed.is_empty() ? nullptr : overflowed.data());
      }
      if (!overflowed.is_empty() && !raft::resource::get_dry_run_flag(compute_res)) {
        cuda_event overflow_ready;
        RAFT_CUDA_TRY(cudaEventRecord(overflow_ready.value(), compute_stream));
        RAFT_CUDA_TRY(
          cudaStreamWaitEvent(d2h_copy_stream.get(), overflow_ready.value(), cudaEventWaitDefault));
        int flag = 0;
        raft::update_host(&flag, overflowed.data(), 1, d2h_copy_stream.get());
        RAFT_CUDA_TRY(cudaStreamSynchronize(d2h_copy_stream.get()));
        RAFT_EXPECTS(flag == 0,
                     "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
                     "conversion to half overflowed; every distance touching those elements would "
                     "be NaN. Raise it, or leave it at 0 to have the build measure it",
                     static_cast<double>(params_.dataset_max_abs));
      }
      scoring_data = half_storage.data();
    }

    norms.resize(n_rows, compute_stream);
    row_norms(scoring_data, n_rows, dim, norms.data(), compute_stream);
    workspace_.scoring_view =
      raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);
    workspace_.norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

    prepare_round0(compute_res, compute_stream, mr, storage.leaders, n_rows);
  }

  void prepare_round0(raft::resources const& compute_res,
                      cudaStream_t stream,
                      cuda::mr::device_resource_ref mr,
                      rmm::device_uvector<id_t>& leaders,
                      int64_t n_rows)
  {
    // The staged jobs will take ownership of these chunks.
    constexpr int64_t kInitChunks = 10;
    const int64_t chunk_size      = n_rows / kInitChunks;
    const int64_t remainder       = n_rows % kInitChunks;
    auto& initial_runs            = workspace_.initial_runs;
    initial_runs.reserve(kInitChunks);
    int64_t begin = 0;
    for (int64_t chunk_idx = 0; chunk_idx < kInitChunks; ++chunk_idx) {
      // Give the first chunk the remainder.
      const int64_t size = chunk_size + (chunk_idx == 0 ? remainder : 0);
      if (size == 0) { break; }
      auto& chunk = initial_runs.emplace_back(stream, mr);
      chunk.members.resize(size, stream);
      raft::linalg::map_offset(
        compute_res,
        raft::make_device_vector_view<id_t, int64_t>(chunk.members.data(), size),
        round0_member_id_op{begin});
      set_layout(
        compute_res, chunk, std::vector<int64_t>{0, size}, std::vector<int64_t>{chunk_idx}, false);
      begin += size;
    }

    // Round 0 uses a global leader sample. The cap bounds the cost of scoring each row against
    // every leader: n_rows * n_leaders * dim.
    const auto leader_cap   = std::min<int64_t>(params_.max_leaders, n_rows);
    const auto leader_floor = std::min<int64_t>(params_.fanout_level0, leader_cap);
    const auto requested_leaders =
      static_cast<int64_t>(params_.leader_fraction * static_cast<float>(n_rows));
    const auto n_leaders = std::clamp(requested_leaders, leader_floor, leader_cap);
    // NVCC can miss uses inside the designated initializers below (diagnostic 177).
#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__)
#pragma nv_diagnostic push
#pragma nv_diag_suppress 177
#endif
    const int64_t target_leaf_size =
      (static_cast<int64_t>(params_.min_leaf_size) + params_.max_leaf_size) / 2;
#if defined(__NVCC_DIAG_PRAGMA_SUPPORT__)
#pragma nv_diagnostic pop
#endif
    workspace_.round_configs = {
      {.fanout      = static_cast<int64_t>(params_.fanout_level0),
       .split_above = params_.max_leaf_size,
       .target_size = std::max<int64_t>(1, n_rows * params_.fanout_level0 / n_leaders),
       .max_leaders = n_leaders},
      {.fanout      = static_cast<int64_t>(params_.fanout_level1),
       .split_above = target_leaf_size,
       .target_size = target_leaf_size,
       .max_leaders = params_.max_leaders}};
    workspace_.default_round_config = {.fanout      = 1,
                                        .split_above = params_.max_leaf_size,
                                        .target_size = target_leaf_size,
                                        .max_leaders = params_.max_leaders};

    leaders.resize(n_leaders, stream);
    const run_plan plan{.member_begin = 0,
                        .member_count = n_rows,
                        .slot_begin   = 0,
                        .slot_count   = n_leaders,
                        .is_split     = true,
                        .seed         = run_sampling_seed(params_.seed, 0, 0)};
    rmm::device_uvector<run_plan> d_plan(1, stream, mr);
    raft::update_device(d_plan.data(), &plan, 1, stream);
    // Global row IDs are the identity membership, so no full-size members array is needed.
    raft::launch_kernel(compute_res,
                        1,
                        128,
                        sample_leaders_kernel,
                        static_cast<const id_t*>(nullptr),
                        d_plan.data(),
                        int64_t{1},
                        leaders.data());
    // Finish all setup copies and kernels before releasing the plan or publishing the workspace.
    raft::resource::sync_stream(compute_res);
  }

  const index_params& params_;
  raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset_;
  build_workspace& workspace_;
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
