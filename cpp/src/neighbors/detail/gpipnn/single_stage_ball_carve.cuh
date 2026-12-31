/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../cuda_event.hpp"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

class host_ball_accumulator;

// template <typename DataT>
// class stage_ball_carve_round : public data_staging_job<DataT> {
//   friend class build_executor<DataT>;
//
//  public:
//   stage_ball_carve_round(compute_job_synchronizer& synchronizer,
//                         build_workspace<DataT>& workspace,
//                         ball_carve_round_context&& carve_round,
//                         std::shared_ptr<host_ball_accumulator> output_acc)
//     : data_staging_job<DataT>{synchronizer, workspace},
//       carve_round_{std::move(carve_round)},
//       output_acc_{std::move(output_acc)}
//   {
//   }
//
//   void accept(build_executor<DataT>& executor) override;
//
//  private:
//   using data_staging_job<DataT>::accept;
//
//   void execute_impl() override { std::cout << "Staging data for ball carve\n"; }
//
//   ball_carve_round_context carve_round_;
//   std::shared_ptr<host_ball_accumulator> output_acc_;
// };

class ball_carve_round final : public gpu_job {
  template <typename DataT>
  friend class build_executor;

 public:
  ball_carve_round(compute_job_synchronizer& synchronizer,
                   ball_carve_round_context&& carve_round,
                   std::shared_ptr<host_ball_accumulator> output_acc,
                   raft::device_vector_view<const id_t, int64_t> leaders,
                   raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                   raft::device_vector_view<const float, int64_t> norms,
                   gpu_buffer& device_buffer,
                   pinned_pool& pinned_comp_pool)
    : gpu_job{synchronizer},
      carve_round_{std::move(carve_round)},
      output_acc_{std::move(output_acc)},
      leaders_{leaders},
      dataset_{dataset},
      norms_{norms},
      device_buffer_{device_buffer},
      pinned_comp_pool_{pinned_comp_pool}
  {
  }

  void accept(build_job_visitor& executor) override;

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream) override
  {
    auto compute_stream = raft::resource::get_cuda_stream(compute_res);
    const auto& config  = carve_round_.get_config();
    const auto& leaves  = std::visit(
      [](const auto& leaves) -> const run_layout& { return leaves; }, carve_round_.leaves);
    const int64_t n_runs = leaves.count(); // TODO(sdickman): further specialize to a single leaf
    const int64_t n_rows = leaves.total();
    const auto fanout    = config.fanout;

    if (n_runs == 0 || n_rows == 0) {
      // No GPU work to record; the executor will enqueue an empty finalizer.
      return;
    }

    auto& gpu_buffer_slot = device_buffer_.get_slot(h2d_copy_stream);
    auto pool_mr          = gpu_buffer_slot.get();

    // If leaves are on CPU, copy them to the GPU.
    rmm::device_uvector<id_t> d_members_copy{0, h2d_copy_stream, pool_mr};  // for use in CPU copy

    // TODO(sdickman): optionally cast dataset to fp16 and at the end write back to host
    const id_t* members = nullptr;
    auto* gpu_leaves    = std::get_if<runs>(&carve_round_.leaves);
    if (gpu_leaves != nullptr) {
      members = gpu_leaves->members.data();
      gpu_leaves->members.set_stream(compute_stream);
    } else {
      const auto& h_members = std::get<staged_runs>(carve_round_.leaves).h_members;
      d_members_copy.resize(h_members.size(), h2d_copy_stream);
      raft::update_device(d_members_copy.data(), h_members.data(), h_members.size(), h2d_copy_stream);
      members = d_members_copy.data();
    }

    // Every query range uses the same leaders and writes into the same slots. If the dataset
    // passes through, all ranges instead go to the single output slot.
    const int64_t n_leaders = leaders_.extent(0);
    const bool should_split = dataset_.extent(0) > config.split_above && n_leaders >= fanout;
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

    auto pinned_mr = out_pinned_resource_.emplace(pinned_comp_pool_.resource()).get();

    rmm::device_uvector<run_plan> run_plan_buffer{
      static_cast<std::size_t>(n_runs), h2d_copy_stream, pinned_mr};
    raft::copy(run_plan_buffer.data(), h_plan.data(), h_plan.size(), h2d_copy_stream);
    rmm::device_uvector<run_plan> d_plan{static_cast<size_t>(n_runs), h2d_copy_stream, pool_mr};
    raft::update_device(d_plan.data(), run_plan_buffer.data(), n_runs, h2d_copy_stream);

    // Chunk the queries so no segment's working set overruns the L2 cache budget.
    const int64_t budget = l2_cache_bytes();
    const int64_t dim    = dataset_.extent(1);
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
    rmm::device_uvector<segment_dev> d_segs(0, h2d_copy_stream, pool_mr);
    segmented_topk_context ctx{
      segments, query_ids, leaders_, dataset_, norms_, d_segs, fanout, pinned_mr, h2d_copy_stream};

    // ********** COMPLETE H2D SETUP ********** //
    cuda_event h2d_copy_event;
    RAFT_CUDA_TRY(cudaEventRecord(h2d_copy_event.value(), h2d_copy_stream.get()));
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(compute_stream.get(), h2d_copy_event.value(), cudaEventWaitDefault));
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

    // Ensure we deallocate after data consumption
    d_members_copy.set_stream(compute_stream);
    d_plan.set_stream(compute_stream);
    d_segs.set_stream(compute_stream);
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
  raft::device_vector_view<const id_t, int64_t> leaders_;
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset_;
  raft::device_vector_view<const float, int64_t> norms_;
  gpu_buffer& device_buffer_;
  pinned_pool& pinned_comp_pool_;

  // Declare the lease before the buffers so it outlives them. // TODO(sdickman): check if this is still needed
  std::optional<resource_lease> out_pinned_resource_;
  std::optional<rmm::device_uvector<id_t>> out_host_values_;
  std::optional<rmm::device_uvector<int64_t>> out_slot_begin_;
  cuda_event completion_event_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
