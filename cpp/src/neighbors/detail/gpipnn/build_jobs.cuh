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
#include "work_pipelining.cuh"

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
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace cuvs::neighbors::experimental::gpipnn::detail {

// used for std::visit with std::variant in single stage ball carve (can take cpu or gpu leaves)
template<typename ... Ts>                                                 
struct overload : Ts ... { 
    using Ts::operator() ...;
};

class test_cpu_job final : public cpu_job {
public:
  test_cpu_job(compute_job_synchronizer& synchronizer,
               std::size_t dependency_id,
               pageable_buffer::cpu_buffer_slot pageable_buffer_slot,
               pinned_buffer::cpu_buffer_slot pinned_buffer_slot,
               cuda_event dependency_event)
    : cpu_job{synchronizer},
      dependency_id_{dependency_id},
      pageable_buffer_slot_{std::move(pageable_buffer_slot)},
      pinned_buffer_slot_{std::move(pinned_buffer_slot)},
      dependency_event_{std::move(dependency_event)}
  {
  }

private:
  void execute_impl(std::string_view log_prefix) override
  {
    RAFT_CUDA_TRY(cudaEventSynchronize(dependency_event_.value()));
    log_message(log_prefix,
                "Executing test CPU job ",
                id_,
                " after dependency ",
                dependency_id_,
                " with pageable buffer ",
                pageable_buffer_slot_.data(),
                " and pinned buffer ",
                pinned_buffer_slot_.data());
  }

  std::size_t dependency_id_;
  pageable_buffer::cpu_buffer_slot pageable_buffer_slot_;
  pinned_buffer::cpu_buffer_slot pinned_buffer_slot_;
  cuda_event dependency_event_;
};

class test_gpu_job final : public gpu_job {
public:
  test_gpu_job(compute_job_synchronizer& synchronizer,
               gpu_buffer& gpu_buffer,
               pageable_buffer& pageable_buffer,
               pinned_buffer& pinned_buffer,
               cpu_work_queue& cpu_work_queue)
    : gpu_job{synchronizer},
      gpu_buffer_{gpu_buffer},
      pageable_buffer_{pageable_buffer},
      pinned_buffer_{pinned_buffer},
      cpu_work_queue_{cpu_work_queue}
  {
  }

private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream,
                    std::string_view log_prefix) override
  {
    auto cpu_buffer_slot    = pageable_buffer_.get_slot();
    auto pinned_buffer_slot = pinned_buffer_.get_slot();
    auto& gpu_buffer_slot   = gpu_buffer_.get_slot();

    log_message(log_prefix,
                "Executing test GPU job ",
                id_,
                " with GPU buffer ",
                gpu_buffer_slot.data(),
                " and CPU buffer ",
                cpu_buffer_slot.data(),
                " and pinned buffer ",
                pinned_buffer_slot.data());
    cuda_event completion_event;
    RAFT_CUDA_TRY(cudaEventRecord(completion_event.value(), d2h_copy_stream.get()));
    gpu_buffer_slot.event_record(d2h_copy_stream);
    cpu_work_queue_.push_job(std::make_unique<test_cpu_job>(synchronizer_,
                                                           id_,
                                                           std::move(cpu_buffer_slot),
                                                           std::move(pinned_buffer_slot),
                                                           std::move(completion_event)));
  }

  gpu_buffer& gpu_buffer_;
  pageable_buffer& pageable_buffer_;
  pinned_buffer& pinned_buffer_;
  cpu_work_queue& cpu_work_queue_;
};

template <typename DataT>
class gpipnn_setup_gpu_job final : public gpu_job {
public:
  gpipnn_setup_gpu_job(
    compute_job_synchronizer& synchronizer,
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
                    cuda::stream_ref d2h_copy_stream,
                    std::string_view) override
  {
    static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                    std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                  "gpipnn: only float, half, int8 and uint8 datasets are supported");

    const auto arch_problem = gpipnn_arch_problem();
    RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

    const int64_t n_rows = dataset_.extent(0);
    const int64_t dim    = dataset_.extent(1);
    check_params(params_, n_rows, dim, graph_);

    auto compute_stream = raft::resource::get_cuda_stream(compute_res).get();
    const bool normalize = params_.metric == cuvs::distance::DistanceType::CosineExpanded;
    scoring_data_        = nullptr;
    if constexpr (std::is_same_v<DataT, half>) {
      if (!normalize) { scoring_data_ = dataset_.data_handle(); }
    }
    if (scoring_data_ == nullptr) {
      half_storage_.resize(n_rows * dim, compute_stream);
      rmm::device_uvector<int> overflowed(0, compute_stream);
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
              compute_res,
              raft::make_device_vector_view<int, int64_t>(overflowed.data(), 1),
              0);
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
        RAFT_CUDA_TRY(cudaStreamWaitEvent(
          d2h_copy_stream.get(), overflow_ready.value(), cudaEventWaitDefault));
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

class single_stage_ball_carve final : public gpu_job {
public:
  template <typename Runs>
    requires(std::is_same_v<Runs, cpu_runs> || std::is_same_v<Runs, runs>)
  single_stage_ball_carve(std::unique_ptr<Runs> leaves,
    raft::device_vector_view<id_t> leaders,
    round_config config,
    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
    raft::device_vector_view<const float, int64_t> norms,
    const index_params& params,
    compute_job_synchronizer& synchronizer,
    gpu_buffer& gpu_buffer,
    pageable_buffer& pageable_buffer,
    pinned_buffer& pinned_buffer,
    cpu_work_queue& cpu_work_queue) 
    : gpu_job{synchronizer},
      leaves_{std::move(leaves)},
      leaders_{leaders},
      config_{config},
      dataset_{dataset},
      norms_{norms},
      params_{params},
      gpu_buffer_{gpu_buffer},
      pageable_buffer_{pageable_buffer},
      pinned_buffer_{pinned_buffer},
      cpu_work_queue_{cpu_work_queue}
    {
    }

private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream,
                    std::string_view log_prefix) override
  {
    auto& gpu_buffer_slot   = gpu_buffer_.get_slot();

    // If leaves are on CPU, copy them to the GPU  
    auto device_leaves = std::make_shared<gpu_runs>();
    std::visit(overload{
      [&](std::shared_ptr<runs>& leaves) {
        device_leaves->members = leaves->members.data();
        device_leaves->offsets = leaves->offsets.data();
      },
      [&](std::shared_ptr<cpu_runs>& leaves) {
        device_leaves->members = reinterpret_cast<id_t*>(
          gpu_buffer_slot.allocate(leaves->members.size() * sizeof(id_t), alignof(id_t)));
        device_leaves->offsets = reinterpret_cast<int64_t*>(
          gpu_buffer_slot.allocate(leaves->offsets.size() * sizeof(int64_t), alignof(int64_t)));
        raft::update_device(device_leaves->members,
                            leaves->members.data(),
                            leaves->members.size(),
                            h2d_copy_stream);
        raft::update_device(device_leaves->offsets,
                            leaves->offsets.data(),
                            leaves->offsets.size(),
                            h2d_copy_stream);
      }
    }, leaves_);

    // Call segmented top-k
    // Emit pairs
    // Group into runs
    // Reserve a pinned buffer slot and copy to it
    // Launch a CPU gather job that waits on the copy

    auto pageable_buffer_slot = pageable_buffer_.get_slot();
    auto pinned_buffer_slot = pinned_buffer_.get_slot();

    log_message(log_prefix,
                "Executing single_stage_ball_carve job ",
                id_,
                " with GPU buffer ",
                gpu_buffer_slot.data(),
                " and pageable buffer ",
                pageable_buffer_slot.data(),
                " and pinned buffer ",
                pinned_buffer_slot.data());
    cuda_event completion_event;
    RAFT_CUDA_TRY(cudaEventRecord(completion_event.value(), d2h_copy_stream.get()));
    gpu_buffer_slot.event_record(d2h_copy_stream);
    cpu_work_queue_.push_job(std::make_unique<test_cpu_job>(synchronizer_,
                                                           id_,
                                                           std::move(pageable_buffer_slot),
                                                           std::move(pinned_buffer_slot),
                                                           std::move(completion_event)));
}
  
  std::variant<std::shared_ptr<cpu_runs>, std::shared_ptr<runs>> leaves_;
  raft::device_vector_view<id_t> leaders_;
  round_config config_;
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset_;
  raft::device_vector_view<const float, int64_t> norms_;
  const index_params& params_;
  gpu_buffer& gpu_buffer_;
  pageable_buffer& pageable_buffer_;
  pinned_buffer& pinned_buffer_;
  cpu_work_queue& cpu_work_queue_;
};

template <typename ScoringViewT, typename NormsViewT>
class ball_carve_hash_prune_gpu_job final : public gpu_job {
public:
  ball_carve_hash_prune_gpu_job(
    compute_job_synchronizer& synchronizer,
    const index_params& params,
    ScoringViewT scoring_view,
    NormsViewT norms_view,
    accumulator& acc,
    runs& leaves)
    : gpu_job{synchronizer},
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
                    cuda::stream_ref,
                    std::string_view) override
  {
    auto stream          = raft::resource::get_cuda_stream(compute_res).get();
    const int64_t n_rows = scoring_view_.extent(0);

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
        : std::clamp(
            n_rows * kAutoLeafBatchBytesPerRow, kMinLeafBatchBytes, kMaxLeafBatchBytes);
    const int64_t per_member =
      leaf_degree * 2 * static_cast<int64_t>(sizeof(uint64_t) + sizeof(id_t)) * 2;
    const int64_t max_members = std::max<int64_t>(1, budget / per_member);

    int64_t n_batches = 0;
    int64_t n_records = 0;
    for (int64_t lo = 0; lo < leaves_.count();) {
      int64_t hi      = lo;
      int64_t members = 0;
      while (hi < leaves_.count() &&
             (hi == lo || members + leaves_.size_of(hi) <= max_members)) {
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
    RAFT_LOG_DEBUG(
      "gpipnn: %ld candidate edge records over %ld leaf batches (<= %ld members each)",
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

  const index_params& params_;
  ScoringViewT scoring_view_;
  NormsViewT norms_view_;
  accumulator& acc_;
  runs& leaves_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
