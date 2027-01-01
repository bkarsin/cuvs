/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../cuda_event.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "host_dataset_staging.cuh"
#include "out_of_core/jobs_common.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

struct staged_carve_input {
  staged_carve_input(raft::resources const& res,
                     cuda::stream_ref metadata_stream,
                     const ball_carve_round_context& carve,
                     bool should_split,
                     raft::device_vector_view<const id_t, int64_t> leaders,
                     scoring_chunk queries,
                     scoring_chunk candidates)
    : members(queries.dataset.extent(0),
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      plan(1, metadata_stream, raft::resource::get_workspace_resource_ref(res)),
      descriptors(0, metadata_stream, raft::resource::get_workspace_resource_ref(res)),
      slot_count{should_split ? leaders.extent(0) : 1},
      host_plan(std::make_unique<run_plan>(run_plan{.member_begin = 0,
                                                    .member_count = queries.dataset.extent(0),
                                                    .slot_begin   = 0,
                                                    .slot_count   = slot_count,
                                                    .is_split     = should_split,
                                                    .seed         = 0}))
  {
    const auto stream = raft::resource::get_cuda_stream(res);
    raft::linalg::map_offset(
      res,
      raft::make_device_vector_view<id_t, int64_t>(members.data(), members.size()),
      raft::compose_op(raft::cast_op<id_t>{}, raft::add_const_op<int64_t>{queries.row_begin}));
    raft::update_device(plan.data(), host_plan.get(), 1, metadata_stream);

    if (should_split) {
      const auto rows = static_cast<int64_t>(members.size());
      const auto max_chunk =
        std::min(max_query_chunk(l2_cache_bytes(), slot_count, queries.dataset.extent(1)), rows);
      for (int64_t q = 0; q < rows; q += max_chunk) {
        segments.push_back(segment{.query_begin = q,
                                   .query_count = std::min(max_chunk, rows - q),
                                   .cand_begin  = 0,
                                   .cand_count  = slot_count});
      }
    }
    scoring.emplace(
      segments,
      raft::make_device_vector_view<const id_t, int64_t>(members.data(), members.size()),
      leaders,
      candidates.dataset,
      candidates.norms,
      descriptors,
      carve.get_config().fanout,
      std::nullopt,
      metadata_stream,
      queries);

    cuda_event ready;
    RAFT_CUDA_TRY(cudaEventRecord(ready.value(), metadata_stream.get()));
    RAFT_CUDA_TRY(cudaStreamWaitEvent(stream.get(), ready.value(), cudaEventWaitDefault));
    plan.set_stream(stream);
    descriptors.set_stream(stream);
  }

  rmm::device_uvector<id_t> members;
  rmm::device_uvector<run_plan> plan;
  rmm::device_uvector<segment_dev> descriptors;
  int64_t slot_count;
  std::unique_ptr<run_plan> host_plan;
  std::vector<segment> segments;
  std::optional<segmented_topk_context> scoring;
};

template <typename DataT>
class stage_dev_ball_carve_round final : public gpu_job {
  friend class build_executor<DataT>;

 public:
  stage_dev_ball_carve_round(compute_job_synchronizer& synchronizer,
                             build_workspace<DataT>& workspace,
                             const index_params& params,
                             int64_t chunk,
                             ball_carve_round_context&& carve_round,
                             std::shared_ptr<host_ball_accumulator> output_acc,
                             typename host_chunk_buffers<DataT>::input_handle transfer = {},
                             host_chunk_buffers<DataT>* host_buffers              = nullptr,
                             std::optional<cuda::stream_ref> upload_stream         = std::nullopt)
    : gpu_job{synchronizer},
      workspace_{workspace},
      params_{params},
      chunk_{chunk},
      carve_round_{std::move(carve_round)},
      output_acc_{std::move(output_acc)},
      transfer_{std::move(transfer)},
      host_buffers_{host_buffers},
      upload_stream_{upload_stream}
  {
  }

  void accept(build_job_visitor& executor) override;

 private:
  void execute_impl(raft::resources const& res,
                    cuda::stream_ref,
                    cuda::stream_ref d2h_copy_stream) override
  {
    auto& workspace         = workspace_;
    const auto [begin, size] = workspace.chunk_bounds(chunk_);
    if (workspace.host_dataset) {
      if (size == 0) {
        host_ready_ = true;
      } else {
        stage_host_input(res, begin, size);
      }
      return;
    }
    if constexpr (std::is_same_v<DataT, float>) {
      if (params_.metric == cuvs::distance::DistanceType::L2Expanded &&
          !(params_.dataset_max_abs > 0.0f) &&
          workspace.pending_dataset_peaks.load(std::memory_order_acquire) != 0) {
        if (!peak_submitted_) {
          if (size == 0) {
            workspace.record_dataset_peak(0.0f);
          } else {
            copy_chunk_peak(res, d2h_copy_stream, begin, size);
          }
          peak_submitted_ = true;
        }
        return;
      }
    }

    std::scoped_lock lock(workspace.dataset_mutex);
    auto& dataset = workspace.dataset_chunks[chunk_];
    auto& norms   = workspace.norm_chunks[chunk_];
    if (!dataset || !norms) {
      const auto stream = raft::resource::get_cuda_stream(res).get();
      const auto mr     = raft::resource::get_workspace_resource_ref(res);
      if (!dataset) {
        if (!workspace.half_storage) {
          workspace.half_storage.emplace(workspace.n_rows * workspace.dim, stream, mr);
        }
        auto* dst = workspace.half_storage->data() + begin * workspace.dim;
        if (size > 0) { cast_chunk(res, begin, size, dst); }
        dataset = raft::make_device_matrix_view<const half, int64_t>(dst, size, workspace.dim);
      }
      if (!norms) {
        if (!workspace.norm_storage) { workspace.norm_storage.emplace(workspace.n_rows, stream, mr); }
        auto* dst = workspace.norm_storage->data() + begin;
        if (size > 0) { row_norms(dataset->data_handle(), size, workspace.dim, dst, stream); }
        norms = raft::make_device_vector_view<const float, int64_t>(dst, size);
      }
    }
    out_views_.emplace(scoring_chunk{dataset.value(), norms.value(), begin});
  }

  void stage_host_input(raft::resources const& res, int64_t begin, int64_t rows)
  {
    const auto stream = raft::resource::get_cuda_stream(res).get();
    const auto upload = upload_stream_.value();
    const auto mr     = raft::resource::get_workspace_resource_ref(res);
    const auto dim    = workspace_.dim;
    if (raw_ == nullptr) {
      raw_ = workspace_.try_acquire_upload_slot();
      if (raw_ == nullptr) { return; }
      cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
        "gpipnn::stage_dev_ball_carve_round H2D");
      raft::update_device(raw_->data.data(), transfer_->data(), rows * dim, upload);
      RAFT_CUDA_TRY(cudaEventRecord(raw_->upload_done.value(), upload.get()));
      return;
    }

    if (transfer_) {
      const auto status = cudaEventQuery(raw_->upload_done.value());
      if (status == cudaErrorNotReady) { return; }
      RAFT_CUDA_TRY(status);
      transfer_.reset();
    }
    write_back_ = host_buffers_->try_acquire_output();
    if (!write_back_) { return; }
    RAFT_CUDA_TRY(cudaStreamWaitEvent(stream, raw_->upload_done.value(), cudaEventWaitDefault));
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
      "gpipnn::stage_dev_ball_carve_round cast and norms");
    const auto leaders = static_cast<int64_t>(workspace_.leaders.size());
    scoring_           = std::make_shared<host_chunk_scoring>(rows, leaders, dim, stream, mr);

    std::optional<rmm::device_uvector<float>> peak;
    const float* scale = nullptr;
    if constexpr (std::is_same_v<DataT, float>) {
      if (params_.metric == cuvs::distance::DistanceType::L2Expanded) {
        peak.emplace(2, stream, mr);
        auto* chunk_peak        = peak->data();
        const auto* leader_peak = workspace_.packed_leader_peak->data();
        finite_max_abs(res, raw_->data.data(), rows * dim, chunk_peak);
        // Queries and candidates must use the same scale within this carve.
        raft::linalg::map_offset(res,
                                 raft::make_device_vector_view<float, int64_t>(chunk_peak + 1, 1),
                                 peak_to_half_scale{chunk_peak, leader_peak});
        scale = chunk_peak + 1;
      }
    }
    cast_host_scoring(res, params_, raw_->data.data(), scoring_->dataset.data(), rows, dim, scale);
    // Only the query cast uses this raw input. Later work reads the separate scoring buffers.
    raw_->record_cast_done(cuda::stream_ref{stream});
    raw_ = nullptr;
    cast_host_scoring(res,
                      params_,
                      workspace_.packed_leaders->data(),
                      scoring_->candidates.data(),
                      leaders,
                      dim,
                      scale);
    row_norms(scoring_->dataset.data(), rows, dim, scoring_->norms.data(), stream);
    row_norms(scoring_->candidates.data(), leaders, dim, scoring_->candidate_norms.data(), stream);

    out_views_.emplace(scoring_chunk{
      raft::make_device_matrix_view<const half, int64_t>(scoring_->dataset.data(), rows, dim),
      raft::make_device_vector_view<const float, int64_t>(scoring_->norms.data(), rows),
      begin});
    scoring_ready_.emplace();
    RAFT_CUDA_TRY(cudaEventRecord(scoring_ready_->value(), stream));
    host_ready_ = true;
  }

  auto prepare_carve(raft::resources const& res, cuda::stream_ref metadata_stream)
    -> std::unique_ptr<staged_carve_input>
  {
    if (!out_views_ || out_views_->dataset.extent(0) == 0) { return {}; }
    auto& ws         = workspace_;
    const auto count = static_cast<int64_t>(ws.leaders.size());
    const auto leaders =
      raft::make_device_vector_view<const id_t, int64_t>(ws.leaders.data(), count);
    std::scoped_lock lock(ws.dataset_mutex);
    const auto candidates   = scoring_
                                ? scoring_chunk{raft::make_device_matrix_view<const half, int64_t>(
                                                scoring_->candidates.data(), count, ws.dim),
                                              raft::make_device_vector_view<const float, int64_t>(
                                                scoring_->candidate_norms.data(), count),
                                              0}
                                : scoring_chunk{ws.scoring_view(), ws.norms_view(), 0};
    const auto& config      = carve_round_.get_config();
    const bool should_split = ws.n_rows > config.split_above && count >= config.fanout;
    return std::make_unique<staged_carve_input>(
      res, metadata_stream, carve_round_, should_split, leaders, *out_views_, candidates);
  }

  void copy_chunk_peak(raft::resources const& res,
                       cuda::stream_ref d2h_copy_stream,
                       int64_t begin,
                       int64_t size)
  {
    auto& workspace = workspace_;
    if (!workspace.dataset_peak_slots) {
      auto& lease = workspace.dataset_peak_lease.emplace(workspace.pinned_staging_pool.resource());
      workspace.dataset_peak_slots.emplace(kDatasetChunks, d2h_copy_stream, lease.get());
    }

    const auto stream = raft::resource::get_cuda_stream(res).get();
    const auto mr     = raft::resource::get_workspace_resource_ref(res);
    const auto dim    = workspace.dim;
    const auto* src   = workspace.device_dataset.value().data_handle() + begin * dim;
    rmm::device_uvector<float> peak(1, stream, mr);
    finite_max_abs(res, src, size * dim, peak.data());

    cuda_event peak_ready;
    RAFT_CUDA_TRY(cudaEventRecord(peak_ready.value(), stream));
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(d2h_copy_stream.get(), peak_ready.value(), cudaEventWaitDefault));
    peak.set_stream(d2h_copy_stream);
    auto* slot = workspace.dataset_peak_slots->data() + chunk_;
    raft::update_host(slot, peak.data(), 1, d2h_copy_stream);
    pending_peak_callback_ = slot;
  }

  void cast_chunk(raft::resources const& res, int64_t begin, int64_t size, half* dst)
  {
    const auto& input = workspace_.device_dataset.value();
    const auto dim    = workspace_.dim;
    const auto* src   = input.data_handle() + begin * dim;
    if (params_.metric == cuvs::distance::DistanceType::CosineExpanded) {
      raft::launch_kernel(
        res, size, 256, normalize_rows_to_half_kernel<DataT, 256>, src, dst, size, dim);
      return;
    }

    float scale = 1.0f;
    bool check_overflow = false;
    if constexpr (std::is_same_v<DataT, float>) {
      const auto hint = params_.dataset_max_abs;
      check_overflow = hint > 0.0f;
      if (!workspace_.cast_scale) {
        // The cast scale is shared by every chunk so rows stay comparable across chunks.
        const auto max_abs =
          check_overflow ? hint : workspace_.dataset_max_abs.load(std::memory_order_relaxed);
        workspace_.cast_scale = half_cast_scale(max_abs);
        if (*workspace_.cast_scale != 1.0f) {
          RAFT_LOG_DEBUG("gpipnn: scaling float dataset with peak %g by %g before conversion to half",
                         static_cast<double>(max_abs),
                         static_cast<double>(*workspace_.cast_scale));
        }
      }
      scale = *workspace_.cast_scale;
    }
    if (!check_overflow) {
      cast_to_half(res, src, dst, size * dim, scale);
      return;
    }

    const auto stream = raft::resource::get_cuda_stream(res).get();
    const auto mr     = raft::resource::get_workspace_resource_ref(res);
    rmm::device_uvector<int> overflowed(1, stream, mr);
    raft::matrix::fill(res, raft::make_device_vector_view<int, int64_t>(overflowed.data(), 1), 0);
    cast_to_half(res, src, dst, size * dim, scale, overflowed.data());
    if (!raft::resource::get_dry_run_flag(res)) {
      int flag = 0;
      raft::update_host(&flag, overflowed.data(), 1, stream);
      raft::resource::sync_stream(res);
      RAFT_EXPECTS(flag == 0,
                   "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
                   "conversion to half overflowed; every distance touching those elements would "
                   "be NaN. Raise it, or leave it at 0 to have the build measure it",
                   static_cast<double>(params_.dataset_max_abs));
    }
  }

  build_workspace<DataT>& workspace_;
  const index_params& params_;
  int64_t chunk_;
  ball_carve_round_context carve_round_;
  std::shared_ptr<host_ball_accumulator> output_acc_;
  typename host_chunk_buffers<DataT>::input_handle transfer_;
  host_chunk_buffers<DataT>* host_buffers_;
  typename host_chunk_buffers<DataT>::output_handle write_back_;
  std::optional<cuda::stream_ref> upload_stream_;
  raw_upload_slot<DataT>* raw_ = nullptr;
  std::optional<cuda_event> scoring_ready_;
  std::shared_ptr<host_chunk_scoring> scoring_;
  bool host_ready_ = false;
  std::optional<scoring_chunk> out_views_;
  bool peak_submitted_                = false;
  const float* pending_peak_callback_ = nullptr;
};

class ball_carve_round final : public gpu_job {
  template <typename DataT>
  friend class build_executor;

 public:
  ball_carve_round(compute_job_synchronizer& synchronizer,
                   ball_carve_round_context&& carve_round,
                   std::shared_ptr<host_ball_accumulator> output_acc,
                   std::unique_ptr<staged_carve_input> input,
                   gpu_buffer& device_buffer,
                   pinned_pool& pinned_comp_pool)
    : gpu_job{synchronizer},
      carve_round_{std::move(carve_round)},
      output_acc_{std::move(output_acc)},
      input_{std::move(input)},
      device_buffer_{device_buffer},
      pinned_comp_pool_{pinned_comp_pool}
  {
  }

  void accept(build_job_visitor& executor) override;

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref,
                    cuda::stream_ref d2h_copy_stream) override
  {
    if (!input_) { return; }
    auto compute_stream = raft::resource::get_cuda_stream(compute_res);
    const auto fanout      = carve_round_.get_config().fanout;
    const auto n_rows      = static_cast<int64_t>(input_->members.size());
    const auto total_slots = input_->slot_count;
    const int64_t n_runs   = 1;
    const auto* members    = input_->members.data();

    auto& gpu_buffer_slot = device_buffer_.get_slot(compute_stream);
    const auto pool_mr    = gpu_buffer_slot.get();
    const auto pinned_mr  = out_pinned_resource_.emplace(pinned_comp_pool_.resource()).get();

    // Selection results are indexed by the query's position in `in.members`, so rows belonging to
    // pass-through runs are never written and never read. Only the assigned slot matters, so no
    // distances are needed.
    const int64_t n_total = n_rows * fanout;
    rmm::device_uvector<id_t> keys(n_total, compute_stream, pool_mr);
    rmm::device_uvector<id_t> vals(n_total, compute_stream, pool_mr);

    {
      rmm::device_uvector<id_t> sel_ids(n_total, compute_stream, pool_mr);
      rmm::device_uvector<id_t> sel_slots(n_total, compute_stream, pool_mr);

      segmented_topk(std::move(*input_->scoring),
                     compute_res,
                     input_->segments,
                     fanout,
                     false,
                     raft::make_device_matrix_view<id_t, int64_t>(sel_ids.data(), n_rows, fanout),
                     std::nullopt,
                     raft::make_device_matrix_view<id_t, int64_t>(sel_slots.data(), n_rows, fanout),
                     pool_mr);

      // The id half is never consulted, so it is released before the sort to reduce peak memory
      // usage.
      // Unnecessary release for now
      // sel_ids.resize(0, compute_stream);
      // sel_ids.shrink_to_fit(compute_stream);

      // Slices per run, so a round with too few runs to fill the device still gets a full grid. The
      // 65535 cap on `gridDim.y` is why the kernel keeps a grid-stride loop.
      int device = 0;
      RAFT_CUDA_TRY(cudaGetDevice(&device));
      int sms = 0;
      RAFT_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
      const int64_t want_blocks = (sms > 0 ? static_cast<int64_t>(sms) : 64) * 32;
      const int64_t slices =
        std::clamp<int64_t>(want_blocks / std::max<int64_t>(1, n_runs), 1, 65535);
      const dim3 emit_grid(static_cast<unsigned>(n_runs), static_cast<unsigned>(slices));
      raft::launch_kernel(compute_res,
                          emit_grid,
                          128,
                          emit_pairs_kernel,
                          members,
                          input_->plan.data(),
                          sel_slots.data(),
                          n_runs,
                          fanout,
                          keys.data(),
                          vals.data());
    }

    // TODO(sdickman): optimize for the n_valid = 0 case. This regresses from the original version
    // by always running the radix sort.
    // Real slots are below `n_slots`, so only those bits can separate two keys; `kInvalidId` keeps
    // its all-ones value and still sorts last.
    radix_sort_pairs_inplace(
      compute_stream.get(), keys, vals, n_total, std::max(1, key_bits(total_slots)), pool_mr);

    // Binary-search every slot boundary in the sorted keys. Searching the full range is valid
    // because kInvalidId sorts after every real slot; slot_begin[total_slots] is therefore n_valid.
    rmm::device_uvector<int64_t> d_slot_begin(total_slots + 1, compute_stream, pool_mr);
    thrust::lower_bound(raft::resource::get_thrust_policy(compute_res),
                        keys.data(),
                        keys.data() + n_total,
                        thrust::counting_iterator<id_t>(0),
                        thrust::counting_iterator<id_t>(static_cast<id_t>(total_slots + 1)),
                        d_slot_begin.data());

    // ********** COMPLETE GPU WORK ********** //
    cuda_event compute_event;
    RAFT_CUDA_TRY(cudaEventRecord(compute_event.value(), compute_stream.get()));
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(d2h_copy_stream.get(), compute_event.value(), cudaEventWaitDefault));

    // **************************************** //

    auto& slot_begin = out_slot_begin_.emplace(
      static_cast<std::size_t>(total_slots + 1), d2h_copy_stream, pinned_mr);
    auto& host_values =
      out_host_values_.emplace(static_cast<std::size_t>(n_total), d2h_copy_stream, pinned_mr);
    raft::update_host(slot_begin.data(), d_slot_begin.data(), total_slots + 1, d2h_copy_stream);
    raft::update_host(host_values.data(), vals.data(), n_total, d2h_copy_stream);

    // ********** COMPLETE D2H COPY ********** //
    gpu_buffer_slot.event_record(d2h_copy_stream);
    RAFT_CUDA_TRY(cudaEventRecord(completion_event_.value(), d2h_copy_stream.get()));
    // Only offsets and values need to survive the D2H copies. Keys stay on the compute stream.
    d_slot_begin.set_stream(d2h_copy_stream);
    vals.set_stream(d2h_copy_stream);
    // **************************************** //
  }

  ball_carve_round_context carve_round_;
  std::shared_ptr<host_ball_accumulator> output_acc_;  // Transferred to the CPU finalizer.
  std::unique_ptr<staged_carve_input> input_;
  gpu_buffer& device_buffer_;
  pinned_pool& pinned_comp_pool_;

  // Declare the lease before the buffers so it outlives them. // TODO(sdickman): check if this is still needed
  std::optional<resource_lease> out_pinned_resource_;
  std::optional<rmm::device_uvector<id_t>> out_host_values_;
  std::optional<rmm::device_uvector<int64_t>> out_slot_begin_;
  cuda_event completion_event_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
