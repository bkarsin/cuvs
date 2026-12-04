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
#include "out_of_core/worker_managers.cuh"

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

#include <cub/device/device_radix_sort.cuh>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <optional>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

struct ball_carve_context {
  cuda_event completion_event;
  segmented_topk_context topk_context;
  std::vector<run_plan> host_run_plan;
  rmm::device_uvector<id_t> keys;
  rmm::device_uvector<id_t> values;
  rmm::device_uvector<int64_t> slot_begin;
  rmm::device_uvector<int64_t> slot_bucket;
  std::vector<int64_t> host_slot_bucket;
  run_layout& leaves;
  pageable_slot pageable_buffer_slot;
  int64_t n_slots;
  int64_t n_total;

  ball_carve_context(cuda_event completion_event,
                     segmented_topk_context topk_context,
                     std::vector<run_plan> host_run_plan,
                     rmm::device_uvector<id_t> keys,
                     rmm::device_uvector<id_t> values,
                     rmm::device_uvector<int64_t> slot_begin,
                     rmm::device_uvector<int64_t> slot_bucket,
                     std::vector<int64_t> host_slot_bucket,
                     run_layout& leaves,
                     pageable_slot pageable_buffer_slot,
                     int64_t n_slots,
                     int64_t n_total)
    : completion_event{std::move(completion_event)},
      topk_context{std::move(topk_context)},
      host_run_plan{std::move(host_run_plan)},
      keys{std::move(keys)},
      values{std::move(values)},
      slot_begin{std::move(slot_begin)},
      slot_bucket{std::move(slot_bucket)},
      host_slot_bucket{std::move(host_slot_bucket)},
      leaves{leaves},
      pageable_buffer_slot{std::move(pageable_buffer_slot)},
      n_slots{n_slots},
      n_total{n_total}
  {
  }
};

class ball_gather_finalize final : public cpu_job {
public:
ball_gather_finalize(
    compute_job_synchronizer& synchronizer,
    std::size_t dependency_id,
    ball_carve_context context)
    : cpu_job{synchronizer},
      dependency_id_{dependency_id},
      context_{std::move(context)}
  {
  }

private:
  void execute_impl(std::string_view log_prefix) override
  {
    RAFT_CUDA_TRY(cudaEventSynchronize(context_.completion_event.value()));
    const auto n_valid = context_.slot_begin.data()[context_.n_slots];
    if (n_valid == 0) {
      // No candidates are valid so do no work
      return;
    }

  }

  std::size_t dependency_id_;
  ball_carve_context context_;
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

struct single_stage_ball_carve_context {
  run_layout& leaves;
  cpu_runs* cpu_leaves{nullptr};
  runs* gpu_leaves{nullptr};
  raft::device_vector_view<const id_t, int64_t> leaders;
  round_config config;
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset;
  raft::device_vector_view<const float, int64_t> norms;
  const index_params& params;
  gpu_buffer& buffer_dev;
  pageable_buffer& buffer_host;
  pinned_buffer& buffer_pinned;

  template <typename Runs>
    requires(std::is_same_v<Runs, cpu_runs> || std::is_same_v<Runs, runs>)
  single_stage_ball_carve_context(
    Runs& leaves,
    raft::device_vector_view<const id_t, int64_t> leaders,
    round_config config,
    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
    raft::device_vector_view<const float, int64_t> norms,
    const index_params& params,
    gpu_buffer& buffer_dev,
    pageable_buffer& buffer_host,
    pinned_buffer& buffer_pinned)
    : leaves{leaves},
      leaders{leaders},
      config{config},
      dataset{dataset},
      norms{norms},
      params{params},
      buffer_dev{buffer_dev},
      buffer_host{buffer_host},
      buffer_pinned{buffer_pinned}
  {
    if constexpr (std::is_same_v<Runs, cpu_runs>) { // TODO(sdickman): this is a TEMPORARY hacky solution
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
                          cpu_work_queue& cpu_work_queue)
    : gpu_job{synchronizer},
      context_{std::move(context)},
      cpu_work_queue_{cpu_work_queue}
    {
    }

private:
  void execute_impl(raft::resources const& compute_res,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream,
                    std::string_view log_prefix) override
  {
    auto compute_stream = raft::resource::get_cuda_stream(compute_res);
    // TODO(sdickman): consider using inheritance on run_layout to make this logic less janky
    const int64_t n_runs = context_.leaves.count();
    const int64_t n_rows = context_.leaves.total();
    const auto fanout = context_.config.fanout;
    const auto seed = context_.params.seed;

    if (n_runs == 0) {
      // No CPU job pushed and no GPU work recorded as a result
      return;
    }

    auto& gpu_buffer_slot = context_.buffer_dev.get_slot(h2d_copy_stream);
    auto pinned_buffer_slot = context_.buffer_pinned.get_slot();
    auto pool_mr = gpu_buffer_slot.resource_ref();
    auto pinned_mr = pinned_buffer_slot.resource_ref();

    // If leaves are on CPU, copy them to the GPU
    const auto& h_bucket = context_.leaves.h_bucket;

    rmm::device_uvector<id_t> d_members_copy{0, h2d_copy_stream, pool_mr}; // for use in CPU copy

    // TODO(sdickman): do this a different way (maybe include as a function within run layout that is overloaded)
    id_t* members = nullptr;
    if (context_.gpu_leaves != nullptr) {
      members = context_.gpu_leaves->members.data();  // TODO(sdickman): keep in mind data lifetime
    } else {
      auto& leaves = *context_.cpu_leaves;
      d_members_copy.resize(leaves.h_members.size(), h2d_copy_stream);
      raft::update_device(d_members_copy.data(),
                          leaves.h_members.data(),
                          leaves.h_members.size(),
                          h2d_copy_stream);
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
      // Overlap multiplies the member count by `fanout`
      int64_t n_sub =
        (size * fanout + context_.config.target_size - 1) / context_.config.target_size;
      n_sub         = std::clamp<int64_t>(n_sub, fanout, max_sub);
      p.is_split    = true;
      p.slot_count  = n_sub;
      total_slots += n_sub;
    }
    RAFT_EXPECTS(total_slots < static_cast<int64_t>(kInvalidId),
                "gpipnn: partition produced too many buckets to address with a 32-bit id");

    std::vector<int64_t> host_slot_bucket(static_cast<std::size_t>(total_slots));
    for (int64_t r = 0; r < n_runs; ++r) {
      std::fill_n(host_slot_bucket.data() + h_plan[r].slot_begin,
                  h_plan[r].slot_count,
                  h_bucket[r]);
    }
    rmm::device_uvector<int64_t> slot_bucket{
      static_cast<std::size_t>(total_slots), h2d_copy_stream, pinned_mr};
    raft::copy(slot_bucket.data(),
               host_slot_bucket.data(),
               host_slot_bucket.size(),
               h2d_copy_stream);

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
      const int64_t max_chunk = std::min(max_query_chunk(budget, p.slot_count, dim), p.member_count);
      for (int64_t q = 0; q < p.member_count; q += max_chunk) {
        segments.push_back(segment{
          .query_begin=p.member_begin + q, .query_count=std::min(max_chunk, p.member_count - q), .cand_begin=p.slot_begin, .cand_count=p.slot_count});
      }
    }

    auto query_ids = raft::make_device_vector_view<const id_t, int64_t>(members, n_rows);
    auto cand_ids = raft::make_device_vector_view<const id_t, int64_t>(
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
    RAFT_CUDA_TRY(cudaStreamWaitEvent(
      compute_stream.get(), h2d_copy_event.value(), cudaEventWaitDefault));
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
    radix_sort_pairs_inplace(compute_stream.get(),
                             keys,
                             vals,
                             n_total,
                             std::max(1, key_bits(total_slots)),
                             pool_mr);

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
    RAFT_CUDA_TRY(cudaStreamWaitEvent(
      d2h_copy_stream.get(), compute_event.value(), cudaEventWaitDefault));
    // **************************************** //

    auto pageable_buffer_slot = context_.buffer_host.get_slot();
    rmm::device_uvector<int64_t> slot_begin{
      static_cast<std::size_t>(total_slots + 1), d2h_copy_stream, pinned_mr};
    rmm::device_uvector<id_t> host_keys{
      static_cast<std::size_t>(n_total), d2h_copy_stream, pinned_mr};
    rmm::device_uvector<id_t> host_values{
      static_cast<std::size_t>(n_total), d2h_copy_stream, pinned_mr};
    raft::update_host(
      slot_begin.data(), d_slot_begin.data(), total_slots + 1, d2h_copy_stream);
    raft::update_host(host_keys.data(), keys.data(), n_total, d2h_copy_stream);
    raft::update_host(host_values.data(), vals.data(), n_total, d2h_copy_stream);

    // Necessary to deallocate after usage
    d_members_copy.set_stream(compute_stream);
    d_plan.set_stream(compute_stream);
    d_slot_begin.set_stream(d2h_copy_stream);
    d_segs.set_stream(compute_stream);
    keys.set_stream(d2h_copy_stream);
    vals.set_stream(d2h_copy_stream);

    // ********** COMPLETE D2H FINALIZE ********** //
    cuda_event d2h_copy_event;
    RAFT_CUDA_TRY(cudaEventRecord(d2h_copy_event.value(), d2h_copy_stream.get()));
    gpu_buffer_slot.event_record(d2h_copy_stream);
    // **************************************** //

    log_message(log_prefix, "Staged single_stage_ball_carve job ", id_);

    // TODO(sdickman): wrap all these by this context initially, and then reference them throughout this function to more naturally track lifetime
    ball_carve_context context{std::move(d2h_copy_event),
                               std::move(ctx),
                               std::move(h_plan),
                               std::move(host_keys),
                               std::move(host_values),
                               std::move(slot_begin),
                               std::move(slot_bucket),
                               std::move(host_slot_bucket),
                               context_.leaves,
                               std::move(pageable_buffer_slot),
                               total_slots,
                               n_total};
    cpu_work_queue_.push_job(std::make_unique<ball_gather_finalize>(
      synchronizer_, id_, std::move(context)));
}
  
  single_stage_ball_carve_context context_;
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

// struct sample_leaders_context {
//   // TODO(sdickman): consider not making this context since std::optional is a little hacky here
//   // It does allow allocation to be deferred however to the sample_leaders job
//   std::optional<rmm::device_uvector<id_t>> leaders;
//   rmm::device_uvector<run_plan> d_plan;
//   const int64_t total_slots;
//   const int64_t n_runs;
//   const id_t* members;

//   explicit sample_leaders_context(rmm::device_uvector<run_plan> d_plan,
//     const int64_t total_slots,
//     const int64_t n_runs,
//     const id_t* members)
//     : total_slots(total_slots), n_runs(n_runs), members(members), d_plan(std::move(d_plan))
//   {
//   }
// };

// class sample_leaders final : public gpu_job {
//   public:
//   sample_leaders(sample_leaders_context context,
//                             compute_job_synchronizer& synchronizer,
//                           const cuda_event& dependency_event)
//       : gpu_job{synchronizer},
//         context_{std::move(context)},
//         dependency_event_{dependency_event}
//       {
//       }

//   private:
//     void execute_impl(raft::resources const& compute_res,
//                       cuda::stream_ref h2d_copy_stream,
//                       cuda::stream_ref d2h_copy_stream,
//                       std::string_view log_prefix) override
//     {
//       auto compute_stream = raft::resource::get_cuda_stream(compute_res);

//       log_message(log_prefix, "Executing sample leaders GPU job ", id_);

//       context_.leaders.emplace(context_.total_slots, compute_stream);

//       raft::launch_kernel(compute_res,
//         context_.n_runs,
//         kBlockSize,
//         sample_leaders_kernel,
//         context_.members,
//         context_.d_plan.data(),
//         context_.n_runs,
//         context_.leaders->data());
//     }
//   sample_leaders_context context_;
//   const cuda_event& dependency_event_;
//   static constexpr auto kBlockSize = 128;
// };

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
