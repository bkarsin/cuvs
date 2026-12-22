/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ball_gather_finalize.cuh"
#include "build_jobs.cuh"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "hash_prune.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/workers.cuh"
#include "partition.cuh"
#include "single_stage_ball_carve.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

template<typename T>
struct atomic_queue {
  [[nodiscard]] auto push(T&& item) -> T&
  {
    std::scoped_lock lock(mutex_);
    return items_.emplace(std::forward<T>(item));
  }

  // Pop the front only after the jobs borrowing that round finish. Appending other
  // rounds does not invalidate references into the queue.
  [[nodiscard]] auto pop() -> std::optional<T>
  {
    std::scoped_lock lock(mutex_);
    if (items_.empty()) { return std::nullopt; }
    std::optional<T> item{std::move(items_.front())};
    items_.pop();
    return item;
  }

  private:
  std::mutex mutex_;
  std::queue<T> items_;
};

class build_executor {
  friend void dispatch_worker_job(build_executor& executor, cpu_job& job);
  friend void dispatch_worker_job(build_executor& executor, gpu_job& job);
  friend class single_stage_ball_carve;

 public:
  build_executor(raft::resources const& res, const index_params& params)
    : res_{res},
      params_{params},
      h2d_stream_{rmm::cuda_stream::flags::non_blocking},
      d2h_stream_{rmm::cuda_stream::flags::non_blocking},
      host_callback_stream_{rmm::cuda_stream::flags::non_blocking}
  {
    const auto num_workers = params_.num_workers;
    RAFT_EXPECTS(num_workers > 0, "num_workers must be at least 1");
    cpu_threads_.reserve(num_workers);

    try {
      for (std::size_t worker_id = 0; worker_id < num_workers; ++worker_id) {
        cpu_threads_.emplace_back(
          [this, worker_id] { cpu_worker{cpu_queue_, worker_id}.run_worker(*this); });
      }
      gpu_thread_ = std::thread{[this] { gpu_worker{gpu_queue_}.run_worker(*this); }};
    } catch (...) {
      stop_workers();
      throw;
    }
  }

  ~build_executor() noexcept { stop_workers(); }

  template <typename DataT>
  void build_pipnn(raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                   raft::device_matrix_view<id_t, int64_t, raft::row_major> graph);

 private:
  void stop_workers() noexcept
  {
    gpu_queue_.close();
    if (gpu_thread_.joinable()) {
      gpu_thread_.join();
      // No more callbacks can be submitted. Drain them while the CPU queue is still open.
      RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(host_callback_stream_.value()));
    }
    cpu_queue_.close();
    for (auto& thread : cpu_threads_) {
      if (thread.joinable()) { thread.join(); }
    }
  }

  void execute(cpu_job& job)
  {
    job.execute_impl();
    job.accept(*this);
  }

  void execute(gpu_job& job)
  {
    job.execute_impl(
      res_, cuda::stream_ref{h2d_stream_.value()}, cuda::stream_ref{d2h_stream_.value()});
    job.accept(*this);
  }

  void visit(single_stage_ball_carve& job);

  raft::resources const& res_;
  const index_params params_;
  compute_job_synchronizer job_synchronizer_;
  cpu_work_queue cpu_queue_;
  gpu_work_queue gpu_queue_;
  rmm::cuda_stream h2d_stream_;
  rmm::cuda_stream d2h_stream_;
  rmm::cuda_stream host_callback_stream_;
  std::vector<std::thread> cpu_threads_;
  std::thread gpu_thread_;

  // Ball Carve Workspace
  std::vector<round_config> round_configs_;
  round_config default_round_config_{};
  atomic_queue<ball_carve_round> pending_carve_rounds_;
};

inline void dispatch_worker_job(build_executor& executor, cpu_job& job) { executor.execute(job); } // TODO(sdickman) define this worker logic cleaner in terms of the headers

inline void dispatch_worker_job(build_executor& executor, gpu_job& job) { executor.execute(job); }

template <typename DataT>
void build_executor::build_pipnn(
  raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  const auto& res        = res_;
  const auto build_start = std::chrono::steady_clock::now();
  auto gpu_alloc_stream  = raft::resource::get_cuda_stream(res);
  auto workspace_mr      = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<half> half_storage(0, gpu_alloc_stream, workspace_mr);
  rmm::device_uvector<float> norms(0, gpu_alloc_stream, workspace_mr);
  const half* scoring_data = nullptr;  // TODO(sdickman): get rid of raw pointer here

  // The staged jobs own their chunks and borrow the shared leaders until finalization.
  std::vector<runs> initial_runs;
  rmm::device_uvector<id_t> leaders(0, gpu_alloc_stream, workspace_mr);
  auto& pinned_host_pool =
    get_pinned_pool(res, static_cast<std::ptrdiff_t>(params_.num_pinned_buffer_slots));
  gpu_buffer device_buffer{static_cast<std::ptrdiff_t>(params_.num_gpu_buffer_slots), res};

  // Prepare the scoring operand and its row norms.
  gpu_queue_.push_job(std::make_unique<gpipnn_setup_gpu_job<DataT>>(
    job_synchronizer_, params_, dataset, graph, half_storage, norms, scoring_data));
  job_synchronizer_.synchronize();

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  auto scoring_view =
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  // Divide the rows into chunks for the single-stage carve.
  const int64_t init_chunks = 10;
  const int64_t chunk_size  = n_rows / init_chunks;
  const int64_t remainder   = n_rows % init_chunks;
  initial_runs.reserve(init_chunks);
  int64_t begin = 0;
  for (int64_t chunk_idx = 0; chunk_idx < init_chunks; ++chunk_idx) {
    // Give the first chunk the remainder.
    const int64_t size = chunk_size + (chunk_idx == 0 ? remainder : 0);
    if (size == 0) { break; }
    auto& chunk = initial_runs.emplace_back(gpu_alloc_stream, workspace_mr);
    chunk.members.resize(size, gpu_alloc_stream);
    raft::linalg::map_offset(
      res,
      raft::make_device_vector_view<id_t, int64_t>(chunk.members.data(), size),
      [begin] __device__(int64_t offset) { return static_cast<id_t>(begin + offset); });
    set_layout(res, chunk, std::vector<int64_t>{0, size}, std::vector<int64_t>{chunk_idx}, false);
    begin += size;
  }

  // Round 0's leader count is sized by rate, floored at the fanout when enough rows exist,
  // and capped by both `max_leaders` and the number of rows. The cap bounds the cost of scoring
  // every point against every leader at the top level: `n_rows * n_leaders * dim`.
  const auto leader_cap   = std::min<int64_t>(params_.max_leaders, n_rows);
  const auto leader_floor = std::min<int64_t>(params_.fanout_level0, leader_cap);
  const auto requested_leaders =
    static_cast<int64_t>(params_.leader_fraction * static_cast<float>(n_rows));
  const auto n_leaders = std::clamp(requested_leaders, leader_floor, leader_cap);

  const int64_t target_leaf_size =
    (static_cast<int64_t>(params_.min_leaf_size) + params_.max_leaf_size) / 2;
  round_configs_ = {
    // Round 0 uses the global leader sample to carve the top-level buckets.
    {.fanout      = static_cast<int64_t>(params_.fanout_level0),
     .split_above = params_.max_leaf_size,
     .target_size = std::max<int64_t>(1, n_rows * params_.fanout_level0 / n_leaders),
     .max_leaders = n_leaders},
    {.fanout      = static_cast<int64_t>(params_.fanout_level1),
     .split_above = target_leaf_size,
     .target_size = target_leaf_size,
     .max_leaders = params_.max_leaders}};
  default_round_config_ = {.fanout      = 1,
                           .split_above = params_.max_leaf_size,
                           .target_size = target_leaf_size,
                           .max_leaders = params_.max_leaders};

  leaders.resize(n_leaders, gpu_alloc_stream);
  {
    const run_plan plan{.member_begin = 0,
                        .member_count = n_rows,
                        .slot_begin   = 0,
                        .slot_count   = n_leaders,
                        .is_split     = true,
                        .seed         = run_sampling_seed(params_.seed, 0, 0)};
    rmm::device_uvector<run_plan> d_plan(1, gpu_alloc_stream, workspace_mr);
    raft::update_device(d_plan.data(), &plan, 1, gpu_alloc_stream);
    // Global row IDs are the identity membership, so no full-size members array is needed.
    raft::launch_kernel(res,
                        1,
                        128,
                        sample_leaders_kernel,
                        static_cast<const id_t*>(nullptr),
                        d_plan.data(),
                        int64_t{1},
                        leaders.data());
    // Finish sampling before releasing the plan or submitting jobs that consume the leaders.
    raft::resource::sync_stream(res);
  }
  auto leaders_view = raft::make_device_vector_view<const id_t, int64_t>(leaders.data(), n_leaders);

  constexpr std::size_t kInitialRound = 0;
  // All initial chunks contribute to the same next round.
  // TODO(sdickman): Pass only the round number, without the round configs.
  auto& output_ball = pending_carve_rounds_.push(
    ball_carve_round{.leaves         = cpu_runs{},
                     .round          = kInitialRound + 1,
                     .round_configs  = round_configs_,
                     .default_config = default_round_config_});

  try {
    for (auto& chunk : initial_runs) {
      ball_carve_round init_ball{.leaves         = std::move(chunk),
                                 .round          = kInitialRound,
                                 .round_configs  = round_configs_,
                                 .default_config = default_round_config_};
      gpu_queue_.push_job(std::make_unique<single_stage_ball_carve>(job_synchronizer_,
                                                                   std::move(init_ball),
                                                                   output_ball,
                                                                   leaders_view,
                                                                   scoring_view,
                                                                   norms_view,
                                                                   params_.seed,
                                                                   device_buffer,
                                                                   pinned_host_pool));
    }
  } catch (...) {
    // Already-submitted jobs still borrow the build's local buffers.
    job_synchronizer_.synchronize();
    throw;
  }
  job_synchronizer_.synchronize();

    // The leaf join merges candidate records into HashPrune's reservoir in batches.
    auto acc = make_accumulator(res, n_rows, params_.max_candidates);
    runs leaves{gpu_alloc_stream, workspace_mr};
    gpu_queue_.push_job(
    std::make_unique<ball_carve_hash_prune_gpu_job<decltype(scoring_view), decltype(norms_view)>>(
        job_synchronizer_, output_ball, params_, scoring_view, norms_view, acc, leaves));
    job_synchronizer_.synchronize();

    auto prune_order = build_prune_order(res, leaves, n_rows);
    leaves.members.resize(0, gpu_alloc_stream);
    leaves.members.shrink_to_fit(gpu_alloc_stream);
    raft::resource::sync_stream(res);

    const auto elapsed_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - build_start).count();
    log_message("GPiPNN work before direct edge prune completed in ", elapsed_seconds, " seconds");

    direct_edge_prune(
    res,
    acc,
    params_,
    graph,
    static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr);
}

inline void single_stage_ball_carve::accept(build_executor& executor) { executor.visit(*this); } // TODO(sdickman) define this worker logic cleaner in terms of the headers

inline void build_executor::visit(single_stage_ball_carve& job)
{
  // Empty carves produce no output and leave the event unrecorded.
  if (!job.out_slot_begin_) { return; }

  const auto completion_event = job.completion_event_.value();
  RAFT_CUDA_TRY(cudaStreamWaitEvent(
    host_callback_stream_.value(), completion_event, cudaEventWaitDefault));

  struct host_callback_state {
    cpu_work_queue& queue;
    std::unique_ptr<cpu_job> job;
    // Retain the pageable copy source until the stream dependency has completed.
    std::vector<id_t> host_members;
  };
  auto callback_state = std::make_unique<host_callback_state>(
    host_callback_state{.queue = cpu_queue_, .job = nullptr, .host_members = {}});
  // Register the child before the GPU job can be destroyed, keeping the build's
  // synchronizer nonzero even while the callback is waiting for the copy.
  callback_state->job = std::make_unique<ball_gather_finalize>(
    job.synchronizer_,
    job.output_round_,
    std::move(*job.out_pinned_resource_),
    std::move(*job.out_host_values_),
    std::move(*job.out_slot_begin_));
  if (auto* leaves = std::get_if<cpu_runs>(&job.carve_round_.leaves)) {
    // Move the data so it can be freed once it has been fully processed.
    callback_state->host_members = std::move(leaves->h_members);
  }

  auto stage_ball_carve_finalize = [](void* data) noexcept {
    auto state = std::unique_ptr<host_callback_state>{static_cast<host_callback_state*>(data)};
    state->queue.push_job(std::move(state->job));
  };
  // The callback may run immediately, so transfer ownership before the launch.
  auto* data = callback_state.release();
  const auto status =
    cudaLaunchHostFunc(host_callback_stream_.value(), stage_ball_carve_finalize, data);
  if (status != cudaSuccess) {
    callback_state.reset(data);
    RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(completion_event));
    RAFT_CUDA_TRY(status);
  }

  log_message("Staged single_stage_ball_carve job");
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail