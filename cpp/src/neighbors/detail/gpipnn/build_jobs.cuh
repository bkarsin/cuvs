/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../cuda_event.hpp"
#include "common.cuh"
#include "fused_leaf_topk.cuh"
#include "hash_prune.cuh"
#include "leaf.cuh"
#include "out_of_core/jobs_common.cuh"
#include "partition.cuh"

#include <driver_types.h>
#include <raft/core/device_mdspan.hpp>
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
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

template <typename DataT>
class gpipnn_setup_gpu_job final : public gpu_job {
 public:
  gpipnn_setup_gpu_job(compute_job_synchronizer& synchronizer,
                       const index_params& params,
                       raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                       raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                       rmm::device_uvector<half>& half_storage,
                       rmm::device_uvector<float>& norms,
                       const half*& scoring_data)
    : gpu_job{synchronizer},
      params_{params},
      dataset_{dataset},
      graph_{graph},
      half_storage_{half_storage},
      norms_{norms},
      scoring_data_{scoring_data}
  {
  }

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref,
                    cuda::stream_ref d2h_copy_stream) override
  {
    static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                    std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                  "gpipnn: only float, half, int8 and uint8 datasets are supported");

    const auto arch_problem = gpipnn_arch_problem();
    RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

    const int64_t n_rows = dataset_.extent(0);
    const int64_t dim    = dataset_.extent(1);
    check_params(params_, n_rows, dim, graph_);

    auto compute_stream  = raft::resource::get_cuda_stream(compute_res).get();
    const bool normalize = params_.metric == cuvs::distance::DistanceType::CosineExpanded;
    scoring_data_        = nullptr;
    if constexpr (std::is_same_v<DataT, half>) {
      if (!normalize) { scoring_data_ = dataset_.data_handle(); }
    }
    if (scoring_data_ == nullptr) {
      half_storage_.resize(n_rows * dim, compute_stream);
      rmm::device_uvector<int> overflowed(
        0, compute_stream, raft::resource::get_workspace_resource_ref(compute_res));
      if (normalize) {
        raft::launch_kernel(compute_res,
                            n_rows,
                            256,
                            normalize_rows_to_half_kernel<DataT, 256>,
                            dataset_.data_handle(),
                            half_storage_.data(),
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
                     half_storage_.data(),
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
      scoring_data_ = half_storage_.data();
    }

    norms_.resize(n_rows, compute_stream);
    row_norms(scoring_data_, n_rows, dim, norms_.data(), compute_stream);
    raft::resource::sync_stream(compute_res);
  }

  const index_params& params_;
  raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset_;
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph_;
  rmm::device_uvector<half>& half_storage_;
  rmm::device_uvector<float>& norms_;
  const half*& scoring_data_;
};

template <typename ScoringViewT, typename NormsViewT>
class ball_carve_hash_prune_gpu_job final : public gpu_job {
 public:
  ball_carve_hash_prune_gpu_job(compute_job_synchronizer& synchronizer,
                                const ball_carve_round& input_round,
                                const index_params& params,
                                ScoringViewT scoring_view,
                                NormsViewT norms_view,
                                accumulator& acc,
                                runs& leaves)
    : gpu_job{synchronizer},
      input_round_{input_round},
      params_{params},
      scoring_view_{scoring_view},
      norms_view_{norms_view},
      acc_{acc},
      leaves_{leaves}
  {
  }

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref,
                    cuda::stream_ref) override
  {
    auto stream          = raft::resource::get_cuda_stream(compute_res).get();
    const int64_t n_rows = scoring_view_.extent(0);

    // Keep the full carve until the staged finalizer populates input_round_.
    carve_stats stats;
    leaves_ = ball_carve(compute_res, scoring_view_, norms_view_, params_, stats);
    RAFT_LOG_DEBUG(
      "gpipnn: %ld leaves over %ld memberships after %ld rounds (%ld chopped, %ld merged, %ld "
      "still oversized)",
      leaves_.count(),
      leaves_.total(),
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
    for (int64_t lo = 0; lo < leaves_.count();) {
      int64_t hi      = lo;
      int64_t members = 0;
      while (hi < leaves_.count() && (hi == lo || members + leaves_.size_of(hi) <= max_members)) {
        members += leaves_.size_of(hi);
        hi++;
      }
      auto records =
        leaf_pick_range(compute_res, scoring_view_, norms_view_, leaves_, leaf_degree, lo, hi);
      n_records += records.n_valid;
      hash_prune_merge(compute_res, sketches_view, records, params_, row_begin, acc_);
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
    acc_.release_hashes(stream);

    raft::resource::sync_stream(compute_res);
  }

  const ball_carve_round& input_round_;
  const index_params& params_;
  ScoringViewT scoring_view_;
  NormsViewT norms_view_;
  accumulator& acc_;
  runs& leaves_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
