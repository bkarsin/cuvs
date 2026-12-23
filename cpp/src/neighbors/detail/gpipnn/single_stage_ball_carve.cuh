/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../cuda_event.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

class host_ball_accumulator;

class single_stage_ball_carve final : public gpu_job {
  friend class build_executor;

 public:
  // NVCC's launch stub must be able to name the functor.
  struct id_offset_op {
    int64_t start;

    __host__ __device__ auto operator()(int64_t offset) const -> id_t
    {
      return static_cast<id_t>(start + offset);
    }
  };

  struct input_views {
    raft::device_vector_view<const id_t, int64_t> leaders;
    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset;
    raft::device_vector_view<const float, int64_t> norms;
    gpu_buffer& device_buffer;
    pinned_pool& pinned_host_pool;
  };

  single_stage_ball_carve(compute_job_synchronizer& synchronizer,
                          ball_carve_round carve_round,
                          std::shared_ptr<host_ball_accumulator> output_acc)
    : gpu_job{synchronizer},
      carve_round_{std::move(carve_round)},
      output_acc_{std::move(output_acc)}
  {
  }

  void set_ball_carve_data(ball_carve_round::leaves_type leaves, input_views inputs)
  {
    carve_round_.leaves.emplace(std::move(leaves));
    inputs_.emplace(inputs);
  }

  void set_round0_chunk(build_workspace& workspace, std::size_t chunk) noexcept
  {
    workspace_ = &workspace;
    chunk_     = chunk;
  }

  void set_cached_host_data(std::unique_ptr<staged_host_chunk> data)
  {
    cached_host_data_ = std::move(data);
  }

  void set_cast_host_data(std::shared_ptr<cast_host_chunk> data)
  {
    data->add_reference();
    cast_host_data_ = std::move(data);
  }

  void accept(build_executor& executor) override;

 private:
  void execute_impl(raft::resources const& compute_res, pipeline_streams streams) override
  {
    // Keep a host chunk's metadata immediately behind its scoring upload. The next upload
    // can then start as soon as this carve has all its inputs, regardless of compute progress.
    const auto h2d_copy_stream =
      workspace_ != nullptr && workspace_->host_source ? streams.upload : streams.h2d;
    const auto d2h_copy_stream = streams.d2h;
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
      "gpipnn::single_stage_ball_carve");
    const auto compute_stream = raft::resource::get_cuda_stream(compute_res);
    gpu_buffer::gpu_buffer_slot* host_slot{nullptr};
    std::optional<split_scoring_input> split_scoring;
    if (workspace_ != nullptr) {
      auto& storage      = *workspace_->storage;
      const auto rows    = workspace_->range(chunk_);
      const auto dim     = workspace_->dim;
      const auto leaders = raft::make_device_vector_view<const id_t, int64_t>(
        storage.leaders.data(), workspace_->n_leaders);
      if (workspace_->host_source) {
        if (!cast_host_data_) {
          RAFT_EXPECTS(cached_host_data_, "gpipnn: host carve requires staged scoring data");
          host_slot                = &storage.device_buffer->get_slot(h2d_copy_stream,
                                                       workspace_->host_chunks[chunk_].device_slot);
          writeback_missing_norms_ = !cached_host_data_->has_norms;
          set_cast_host_data(std::make_shared<cast_host_chunk>(std::move(cached_host_data_),
                                                               host_slot,
                                                               h2d_copy_stream,
                                                               host_slot->get_upload_resource()));
          cast_host_data_->upload_scoring(dim, h2d_copy_stream, compute_stream);
        }
        // For uncached input the caster already queued conversion on this compute stream.
        host_slot            = cast_host_data_->slot;
        out_pinned_resource_ = cast_host_data_->staging->lease;
        inputs_.emplace(input_views{leaders,
                                    raft::make_device_matrix_view<const half, int64_t>(
                                      cast_host_data_->data.data(), rows.size, dim),
                                    raft::make_device_vector_view<const float, int64_t>(
                                      cast_host_data_->norms.data(), rows.size),
                                    *storage.device_buffer,
                                    storage.pinned_host_pool});
        const auto& sample = *storage.leader_scoring;
        split_scoring.emplace(
          split_scoring_input{rows.begin,
                              raft::make_device_matrix_view<const half, int64_t>(
                                sample.data.data(), workspace_->n_leaders, dim),
                              raft::make_device_vector_view<const float, int64_t>(
                                sample.norms.data(), workspace_->n_leaders)});
      } else {
        inputs_.emplace(input_views{leaders,
                                    *workspace_->scoring_view,
                                    *workspace_->norms_view,
                                    *storage.device_buffer,
                                    storage.pinned_host_pool});
      }
      auto mr = host_slot != nullptr ? host_slot->get()
                                     : raft::resource::get_workspace_resource_ref(compute_res);
      runs leaves(compute_stream, mr);
      leaves.h_offsets = {0, rows.size};
      leaves.members.resize(static_cast<std::size_t>(rows.size), compute_stream);
      raft::linalg::map_offset(
        compute_res,
        raft::make_device_vector_view<id_t, int64_t>(leaves.members.data(), rows.size),
        id_offset_op{rows.begin});
      carve_round_.leaves.emplace(std::move(leaves));
    }

    RAFT_EXPECTS(inputs_.has_value() && carve_round_.leaves.has_value(),
                 "gpipnn: single-stage ball carve requires staged inputs");
    const auto& inputs  = *inputs_;
    const auto& config  = carve_round_.get_config();
    auto& input_leaves  = *carve_round_.leaves;
    const auto& leaves =
      std::visit([](const auto& leaves) -> const run_layout& { return leaves; },
                 input_leaves);  // TODO(sdickman): make this handling of staged_runs / runs clearer
    const int64_t n_runs = leaves.count(); // TODO(sdickman): further specialize to a single leaf
    const int64_t n_rows = leaves.total();
    const auto fanout    = config.fanout;

    if (n_runs == 0 || n_rows == 0) {
      // No GPU work to record; the executor will enqueue an empty finalizer.
      return;
    }

    auto& gpu_buffer_slot =
      host_slot != nullptr ? *host_slot : inputs.device_buffer.get_slot(h2d_copy_stream);
    auto pool_mr          = gpu_buffer_slot.get();
    auto metadata_mr      = host_slot != nullptr ? host_slot->get_upload_resource() : pool_mr;

    // If leaves are on CPU, copy them to the GPU.
    rmm::device_uvector<id_t> d_members_copy{0, h2d_copy_stream, pool_mr};  // for use in CPU copy

    const id_t* members = nullptr;
    auto* gpu_leaves    = std::get_if<runs>(&input_leaves);
    if (gpu_leaves != nullptr) {
      members = gpu_leaves->members.data();
      gpu_leaves->members.set_stream(compute_stream);
    } else {
      const auto& h_members = std::get<staged_runs>(input_leaves).h_members;
      d_members_copy.resize(h_members.size(), h2d_copy_stream);
      raft::update_device(d_members_copy.data(), h_members.data(), h_members.size(), h2d_copy_stream);
      members = d_members_copy.data();
    }

    // Every query range uses the same leaders and writes into the same slots. If the dataset
    // passes through, all ranges instead go to the single output slot.
    const int64_t n_leaders = inputs.leaders.extent(0);
    const auto dataset_rows = workspace_ != nullptr ? workspace_->n_rows : inputs.dataset.extent(0);
    const bool should_split = dataset_rows > config.split_above && n_leaders >= fanout;
    const int64_t total_slots = should_split ? n_leaders : 1;
    RAFT_EXPECTS(total_slots < static_cast<int64_t>(kInvalidId),
                 "gpipnn: partition produced too many buckets to address with a 32-bit id");

    std::vector<run_plan> h_plan(static_cast<std::size_t>(n_runs));
    for (int64_t r = 0; r < n_runs; ++r) {
      h_plan[r] = run_plan{.member_begin = leaves.h_offsets[r],
                           .member_count = leaves.size_of(r),
                           .slot_begin   = 0,
                           .slot_count   = total_slots,
                           .is_split     = should_split,
                           .seed         = 0};
    }

    if (!out_pinned_resource_) {
      out_pinned_resource_ = std::make_shared<resource_lease>(inputs.pinned_host_pool.resource());
    }
    auto pinned_mr                 = out_pinned_resource_->get();
    const auto pinned_alloc_stream = inputs.pinned_host_pool.allocation_stream();

    rmm::device_uvector<run_plan> run_plan_buffer{
      static_cast<std::size_t>(n_runs), pinned_alloc_stream, pinned_mr};
    RAFT_CUDA_TRY(cudaStreamSynchronize(pinned_alloc_stream.get()));
    std::copy(h_plan.begin(), h_plan.end(), run_plan_buffer.data());
    run_plan_buffer.set_stream(h2d_copy_stream);
    auto& metadata = metadata_.emplace(
      carve_metadata{rmm::device_uvector<run_plan>(n_runs, h2d_copy_stream, metadata_mr),
                     rmm::device_uvector<segment_dev>(0, h2d_copy_stream, metadata_mr)});
    auto& d_plan = metadata.plan;
    auto& d_segs = metadata.segments;
    raft::update_device(d_plan.data(), run_plan_buffer.data(), n_runs, h2d_copy_stream);

    // Chunk the queries so no segment's working set overruns the L2 cache budget.
    const int64_t budget = l2_cache_bytes();
    const int64_t dim    = inputs.dataset.extent(1);
    std::vector<segment> segments;
    for (int64_t r = 0; r < n_runs; ++r) {
      const auto& p = h_plan[r];
      if (!p.is_split) { continue; }
      const int64_t max_chunk =
        std::min(max_query_chunk(budget, p.slot_count, dim), p.member_count);
      for (int64_t q = 0; q < p.member_count; q += max_chunk) {
        segments.push_back(segment{.query_begin = p.member_begin + q,
                                   .query_count = std::min(max_chunk, p.member_count - q),
                                   .cand_begin  = p.slot_begin,
                                   .cand_count  = p.slot_count});
      }
    }

    auto query_ids = raft::make_device_vector_view<const id_t, int64_t>(members, n_rows);
    segmented_topk_context ctx{segments,
                               query_ids,
                               inputs.leaders,
                               inputs.dataset,
                               inputs.norms,
                               d_segs,
                               fanout,
                               pinned_mr,
                               h2d_copy_stream,
                               split_scoring,
                               pinned_alloc_stream};

    // ********** COMPLETE H2D SETUP ********** //
    cuda_event h2d_copy_event;
    RAFT_CUDA_TRY(cudaEventRecord(h2d_copy_event.value(), h2d_copy_stream.get()));
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(compute_stream.get(), h2d_copy_event.value(), cudaEventWaitDefault));
    d_members_copy.set_stream(compute_stream);
    if (host_slot == nullptr) {
      d_plan.set_stream(compute_stream);
      d_segs.set_stream(compute_stream);
    }
    // **************************************** //

    // Selection results are indexed by the query's position in `in.members`, so rows belonging to
    // pass-through runs are never written and never read. Only the assigned slot matters, so no
    // distances are needed.
    const int64_t n_total = n_rows * fanout;
    rmm::device_uvector<id_t> keys(n_total, compute_stream, pool_mr);
    rmm::device_uvector<id_t> vals(n_total, compute_stream, pool_mr);

    {
      rmm::device_uvector<id_t> sel_ids(n_total, compute_stream, pool_mr);
      rmm::device_uvector<id_t> sel_slots(n_total, compute_stream, pool_mr);

      segmented_topk(std::move(ctx),
                     compute_res,
                     segments,
                     fanout,
                     false,
                     raft::make_device_matrix_view<id_t, int64_t>(sel_ids.data(), n_rows, fanout),
                     std::nullopt,
                     raft::make_device_matrix_view<id_t, int64_t>(sel_slots.data(), n_rows, fanout),
                     pool_mr);

      if (cast_host_data_) {
        // Pair emission, sorting, and the result copies do not read the scoring operand.
        RAFT_CUDA_TRY(cudaEventRecord(cast_host_data_->readers_done.value(), compute_stream.get()));
      }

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
                          d_plan.data(),
                          sel_slots.data(),
                          n_runs,
                          fanout,
                          keys.data(),
                          vals.data());
    }

    if (gpu_leaves != nullptr) {
      // The returned buffers are destroyed here on the GPU worker. Members are freed in
      // compute-stream order; the unused device offsets keep their original stream.
      (void)gpu_leaves->members.release();
      (void)gpu_leaves->offsets.release();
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
    // Only offsets and values need to survive the D2H copies. Keys stay on the compute stream.
    d_slot_begin.set_stream(d2h_copy_stream);
    vals.set_stream(d2h_copy_stream);
    raft::update_host(slot_begin.data(), d_slot_begin.data(), total_slots + 1, d2h_copy_stream);
    raft::update_host(host_values.data(), vals.data(), n_total, d2h_copy_stream);

    // ********** COMPLETE D2H COPY ********** //
    gpu_buffer_slot.event_record(d2h_copy_stream);
    RAFT_CUDA_TRY(cudaEventRecord(completion_event_.value(), d2h_copy_stream.get()));
    // **************************************** //
  }

  ball_carve_round carve_round_;
  std::shared_ptr<host_ball_accumulator> output_acc_;  // Transferred to the CPU finalizer.
  std::optional<input_views> inputs_;
  build_workspace* workspace_{nullptr};
  std::size_t chunk_{0};
  std::unique_ptr<staged_host_chunk> cached_host_data_;
  std::shared_ptr<cast_host_chunk> cast_host_data_;
  std::optional<carve_metadata> metadata_;
  bool writeback_missing_norms_{false};

  // The lease outlives the buffers and is shared with any upload and writeback from this chunk.
  std::shared_ptr<resource_lease> out_pinned_resource_;
  std::optional<rmm::device_uvector<id_t>> out_host_values_;
  std::optional<rmm::device_uvector<int64_t>> out_slot_begin_;
  cuda_event completion_event_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
