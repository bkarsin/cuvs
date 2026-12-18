/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../cuda_event.hpp"
#include "common.cuh"
#include "out_of_core/worker_managers.cuh"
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
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

struct ball_carve_context {
  resource_lease pinned_resource;
  std::vector<run_plan> host_run_plan;
  rmm::device_uvector<id_t> keys;
  rmm::device_uvector<id_t> values;
  rmm::device_uvector<int64_t> slot_begin;
  rmm::device_uvector<int64_t> slot_bucket;
  std::vector<int64_t> host_slot_bucket;
  run_layout& leaves;
  int64_t n_slots;
  int64_t n_total;

  ball_carve_context(resource_lease pinned_resource,
                     std::vector<run_plan> host_run_plan,
                     rmm::device_uvector<id_t> keys,
                     rmm::device_uvector<id_t> values,
                     rmm::device_uvector<int64_t> slot_begin,
                     rmm::device_uvector<int64_t> slot_bucket,
                     std::vector<int64_t> host_slot_bucket,
                     run_layout& leaves,
                     int64_t n_slots,
                     int64_t n_total)
    : pinned_resource{std::move(pinned_resource)},
      host_run_plan{std::move(host_run_plan)},
      keys{std::move(keys)},
      values{std::move(values)},
      slot_begin{std::move(slot_begin)},
      slot_bucket{std::move(slot_bucket)},
      host_slot_bucket{std::move(host_slot_bucket)},
      leaves{leaves},
      n_slots{n_slots},
      n_total{n_total}
  {
  }

  ball_carve_context(ball_carve_context&&) noexcept = default;
  ~ball_carve_context() { release_pinned_memory(); }

  void release_pinned_memory()
  {
    auto release_allocation = [](auto& allocation) {
      allocation.resize(0, allocation.stream());
      allocation.shrink_to_fit(allocation.stream());
    };
    release_allocation(keys);
    release_allocation(values);
    release_allocation(slot_begin);
    release_allocation(slot_bucket);
    pinned_resource.release();
  }
};

class ball_gather_finalize final : public cpu_job {
 public:
  ball_gather_finalize(compute_job_synchronizer& synchronizer,
                       std::size_t dependency_id,
                       ball_carve_context context)
    : cpu_job{synchronizer}, dependency_id_{dependency_id}, context_{std::move(context)}
  {
  }

 private:
  void execute_impl(std::string_view log_prefix) override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> finalize_range(
      "gpipnn::ball_gather_finalize CPU work (job=%zu)", dependency_id_);
    const auto n_valid = context_.slot_begin.data()[context_.n_slots];
    if (n_valid == 0) {
      // No candidates are valid so do no work
      return;
    }
  }

  std::size_t dependency_id_;
  ball_carve_context context_;
};

struct single_stage_ball_carve_context {
  run_layout& leaves;
  cpu_runs* cpu_leaves{nullptr};
  runs* gpu_leaves{nullptr};
  raft::device_vector_view<const id_t, int64_t> leaders;
  round_config config;
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset;
  raft::device_vector_view<const float, int64_t> norms;
  const index_params& params;
  device_pool& pool_dev;
  pinned_pool& pinned_host_pool;

  template <typename Runs>
    requires(std::is_same_v<Runs, cpu_runs> || std::is_same_v<Runs, runs>)
  single_stage_ball_carve_context(
    Runs& leaves,
    raft::device_vector_view<const id_t, int64_t> leaders,
    round_config config,
    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
    raft::device_vector_view<const float, int64_t> norms,
    const index_params& params,
    device_pool& pool_dev,
    pinned_pool& pinned_host_pool)
    : leaves{leaves},
      leaders{leaders},
      config{config},
      dataset{dataset},
      norms{norms},
      params{params},
      pool_dev{pool_dev},
      pinned_host_pool{pinned_host_pool}
  {
    if constexpr (std::is_same_v<Runs,
                                 cpu_runs>) {  // TODO(sdickman): this is a TEMPORARY hacky solution
      cpu_leaves = &leaves;
    } else {
      gpu_leaves = &leaves;
    }
  }
};

class single_stage_ball_carve final : public gpu_job {
 public:
  single_stage_ball_carve(single_stage_ball_carve_context context,
                          compute_job_synchronizer& synchronizer,
                          gpipnn_host_manager& host_manager)
    : gpu_job{synchronizer}, context_{std::move(context)}, host_manager_{host_manager}
  {
  }

 private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream,
                    cuda::stream_ref host_callback_stream,
                    std::string_view log_prefix) override
  {
    auto compute_stream = raft::resource::get_cuda_stream(compute_res);
    // TODO(sdickman): consider using inheritance on run_layout to make this logic less janky
    const int64_t n_runs = context_.leaves.count();
    const int64_t n_rows = context_.leaves.total();
    const auto fanout    = context_.config.fanout;
    const auto seed      = context_.params.seed;

    if (n_runs == 0) {
      // No CPU job pushed and no GPU work recorded as a result
      return;
    }

    auto pool_resource = context_.pool_dev.resource();
    auto pool_mr       = pool_resource.get();

    // If leaves are on CPU, copy them to the GPU
    const auto& h_bucket = context_.leaves.h_bucket;

    rmm::device_uvector<id_t> d_members_copy{0, h2d_copy_stream, pool_mr};  // for use in CPU copy

    // TODO(sdickman): optionally cast dataset to fp16 and at the end write back to host
    id_t* members = nullptr;
    if (context_.gpu_leaves != nullptr) {
      members = context_.gpu_leaves->members.data();  // TODO(sdickman): keep in mind data lifetime
    } else {
      auto& leaves = *context_.cpu_leaves;
      d_members_copy.resize(leaves.h_members.size(), h2d_copy_stream);
      raft::update_device(
        d_members_copy.data(), leaves.h_members.data(), leaves.h_members.size(), h2d_copy_stream);
      members = d_members_copy.data();
    }

    // Reserve slots: one per pass-through run, `n_sub` per run being subdivided. A slot inherits
    // its run's bucket, which is how the top-level grouping survives a round.
    std::vector<run_plan> h_plan(static_cast<std::size_t>(n_runs));
    int64_t total_slots = 0;
    // `h_bucket` is non-decreasing, so a run's rank within its bucket is a running count that
    // resets at each boundary.
    int64_t rank_in_bucket = 0;
    for (int64_t r = 0; r < n_runs; r++) {
      const int64_t bucket = h_bucket[r];
      if (r > 0 && bucket != h_bucket[r - 1]) { rank_in_bucket = 0; }
      const int64_t size = context_.leaves.size_of(r);
      run_plan& p        = h_plan[r];
      p.member_begin     = context_.leaves.h_offsets[r];
      p.member_count     = size;
      p.slot_begin       = total_slots;
      p.seed             = run_sampling_seed(seed, bucket, rank_in_bucket);
      rank_in_bucket++;
      // A run must offer at least `fanout` leaders, so
      // one too small to do that passes through even if it exceeds the size threshold.
      const int64_t max_sub = std::min(context_.config.max_leaders, size);
      if (size <= context_.config.split_above || max_sub < fanout) {
        p.is_split   = false;
        p.slot_count = 1;
        total_slots += 1;
        continue;
      }
      const int64_t n_leaders = context_.leaders.extent(0);
      p.is_split              = true;
      p.slot_count            = n_leaders;
      total_slots += n_leaders;
    }
    RAFT_EXPECTS(total_slots < static_cast<int64_t>(kInvalidId),
                 "gpipnn: partition produced too many buckets to address with a 32-bit id");

    std::vector<int64_t> host_slot_bucket(static_cast<std::size_t>(total_slots));
    for (int64_t r = 0; r < n_runs; ++r) {
      std::fill_n(
        host_slot_bucket.data() + h_plan[r].slot_begin, h_plan[r].slot_count, h_bucket[r]);
    }
    auto pinned_resource = context_.pinned_host_pool.resource();
    auto pinned_mr       = pinned_resource.get();
    rmm::device_uvector<int64_t> slot_bucket{
      static_cast<std::size_t>(total_slots), h2d_copy_stream, pinned_mr};
    raft::copy(
      slot_bucket.data(), host_slot_bucket.data(), host_slot_bucket.size(), h2d_copy_stream);

    rmm::device_uvector<run_plan> run_plan_buffer{
      static_cast<std::size_t>(n_runs), h2d_copy_stream, pinned_mr};
    raft::copy(run_plan_buffer.data(), h_plan.data(), h_plan.size(), h2d_copy_stream);
    rmm::device_uvector<run_plan> d_plan{static_cast<size_t>(n_runs), h2d_copy_stream, pool_mr};
    raft::update_device(d_plan.data(), run_plan_buffer.data(), n_runs, h2d_copy_stream);

    // Chunk each run's queries so no segment's working set overruns the L2 cache budget. All chunks
    // of a run share its leader range, which lets one dense call serve every run at once.
    const int64_t budget = l2_cache_bytes();
    const int64_t dim    = context_.dataset.extent(1);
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
    auto cand_ids  = raft::make_device_vector_view<const id_t, int64_t>(
      context_.leaders.data_handle(), total_slots);
    rmm::device_uvector<segment_dev> d_segs(0, h2d_copy_stream, pool_mr);
    segmented_topk_context ctx{segments,
                               query_ids,
                               cand_ids,
                               context_.dataset,
                               context_.norms,
                               d_segs,
                               fanout,
                               pinned_mr,
                               h2d_copy_stream};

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
      sel_ids.resize(0, compute_stream);
      sel_ids.shrink_to_fit(compute_stream);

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
    // TODO(sdickman): partition work among cpu workers (can have a cpu pool manager which handles
    // the work queue)
    rmm::device_uvector<int64_t> slot_begin{
      static_cast<std::size_t>(total_slots + 1), d2h_copy_stream, pinned_mr};
    rmm::device_uvector<id_t> host_keys{
      static_cast<std::size_t>(n_total), d2h_copy_stream, pinned_mr};
    rmm::device_uvector<id_t> host_values{
      static_cast<std::size_t>(n_total), d2h_copy_stream, pinned_mr};
    raft::update_host(slot_begin.data(), d_slot_begin.data(), total_slots + 1, d2h_copy_stream);
    raft::update_host(host_keys.data(), keys.data(), n_total, d2h_copy_stream);
    raft::update_host(host_values.data(), vals.data(), n_total, d2h_copy_stream);

    log_message(log_prefix, "Staged single_stage_ball_carve job ", id_);

    // TODO(sdickman): wrap all these by this context initially, and then reference them throughout
    // this function to more naturally track lifetime
    ball_carve_context context{std::move(pinned_resource),
                               std::move(h_plan),
                               std::move(host_keys),
                               std::move(host_values),
                               std::move(slot_begin),
                               std::move(slot_bucket),
                               std::move(host_slot_bucket),
                               context_.leaves,
                               total_slots,
                               n_total};
    auto finalize_job =
      std::make_unique<ball_gather_finalize>(synchronizer_, id_, std::move(context));

    // Continue on a separate stream after the host copies so stream-ordered frees and the host
    // callback do not block the D2H stream from accepting work from later jobs.
    // ********** COMPLETE D2H COPY ********** //
    cuda_event d2h_copy_event;
    RAFT_CUDA_TRY(cudaEventRecord(d2h_copy_event.value(), d2h_copy_stream.get()));
    RAFT_CUDA_TRY(cudaStreamWaitEvent(
      host_callback_stream.get(), d2h_copy_event.value(), cudaEventWaitDefault));
    // **************************************** //

    auto release_on_host_callback_stream = [host_callback_stream](auto& allocation) {
      allocation.set_stream(host_callback_stream);
      allocation.resize(0, host_callback_stream);
      allocation.shrink_to_fit(host_callback_stream);
    };
    release_on_host_callback_stream(d_members_copy);
    release_on_host_callback_stream(d_plan);
    release_on_host_callback_stream(d_slot_begin);
    release_on_host_callback_stream(d_segs);
    release_on_host_callback_stream(keys);
    release_on_host_callback_stream(vals);
    release_on_host_callback_stream(run_plan_buffer);

    // This callback runs after the copies and stream-ordered frees. Releasing the device lease
    // first lets the next GPU job acquire the pool while the CPU finalizer owns the pinned lease.
    struct host_callback_state {
      resource_lease device_resource;
      std::unique_ptr<ball_gather_finalize> job;
      gpipnn_host_manager* host_manager;
    };
    auto callback_state = std::make_unique<host_callback_state>(
      host_callback_state{.device_resource=std::move(pool_resource), .job=std::move(finalize_job), .host_manager=&host_manager_});
    auto invoke_ball_carve_finalize = [](void* data) noexcept {
      auto state = std::unique_ptr<host_callback_state>{static_cast<host_callback_state*>(data)};
      state->device_resource.release();
      state->host_manager->push_job(std::move(state->job));
    };
    RAFT_CUDA_TRY(cudaLaunchHostFunc(
      host_callback_stream.get(), invoke_ball_carve_finalize, callback_state.get()));
    callback_state.release();
  }

  single_stage_ball_carve_context context_;
  gpipnn_host_manager& host_manager_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
