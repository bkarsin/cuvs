/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ball_gather_finalize.cuh"
#include "build_jobs.cuh"
#include "build_workspace.cuh"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"
#include "out_of_core/workers.cuh"
#include "partition.cuh"
#include "single_stage_ball_carve.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class build_executor {
  friend void dispatch_worker_job(build_executor& executor, cpu_job& job);
  friend void dispatch_worker_job(build_executor& executor, gpu_job& job);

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
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));

    try {
      for (std::size_t worker_id = 0; worker_id < num_workers; ++worker_id) {
        cpu_threads_.emplace_back(
          [this, worker_id] { cpu_worker{cpu_queue_, worker_id}.run_worker(*this); });
      }
      gpu_thread_ = std::thread{[this, device] {
        // Setup allocates for the same device as the executor's streams.
        RAFT_CUDA_TRY(cudaSetDevice(device));
        gpu_worker{gpu_queue_}.run_worker(*this);
      }};
    } catch (...) {
      stop_workers();
      throw;
    }
  }

  ~build_executor() noexcept { stop_workers(); }

  template <typename DataT>
  void build_pipnn(raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                   raft::device_matrix_view<id_t, int64_t, raft::row_major> graph);

  void visit(single_stage_ball_carve& job);
  void visit(ball_gather_finalize& job);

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

  raft::resources const& res_;
  const index_params params_;
  compute_job_synchronizer job_synchronizer_;
  cpu_work_queue cpu_queue_;
  gpu_work_queue gpu_queue_;
  rmm::cuda_stream h2d_stream_;
  rmm::cuda_stream d2h_stream_;
  rmm::cuda_stream host_callback_stream_;
  rmm::cuda_stream pinned_staging_stream_;
  std::vector<std::thread> cpu_threads_;
  std::thread gpu_thread_;

  // Setup populates the workspace; later jobs borrow it until the build drains.
  std::optional<build_workspace> build_workspace_;
};

inline void dispatch_worker_job(build_executor& executor, cpu_job& job) { executor.execute(job); } // TODO(sdickman) define this worker logic cleaner in terms of the headers

inline void dispatch_worker_job(build_executor& executor, gpu_job& job) { executor.execute(job); }

template <typename DataT>
void build_executor::build_pipnn(
  raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  auto& workspace = build_workspace_.emplace(graph);
  try {
    gpu_queue_.push_job(std::make_unique<gpipnn_setup_gpu_job<DataT>>(
      job_synchronizer_, params_, dataset, workspace));
    job_synchronizer_.synchronize();
    if (workspace.setup_failure) { std::rethrow_exception(workspace.setup_failure); }

    auto& storage = workspace.storage.value();
    const auto leaders_view = raft::make_device_vector_view<const id_t, int64_t>(
      storage.leaders.data(), static_cast<int64_t>(storage.leaders.size()));
    auto ball_acc = std::make_shared<host_ball_accumulator>(storage.leaders.size());
    // Register the entire round before any worker can finalize a chunk.
    ball_acc->add_reference(workspace.initial_runs.size());
    for (auto& chunk : workspace.initial_runs) {
      // TODO(sdickman): Pass only the round number, without the round configs.
      ball_carve_round init_ball{.leaves         = std::move(chunk),
                                 .round          = 0,
                                 .round_configs  = workspace.round_configs,
                                 .default_config = workspace.default_round_config};
      gpu_queue_.push_job(std::make_unique<single_stage_ball_carve>(job_synchronizer_,
                                                                   std::move(init_ball),
                                                                   ball_acc,
                                                                   leaders_view,
                                                                   workspace.scoring_view.value(),
                                                                   workspace.norms_view.value(),
                                                                   storage.device_buffer,
                                                                   storage.pinned_host_pool));
    }
    ball_acc.reset();
  } catch (...) {
    // Already-submitted jobs may still borrow the workspace.
    job_synchronizer_.synchronize();
    build_workspace_.reset();
    throw;
  }
  job_synchronizer_.synchronize();
  build_workspace_.reset();
}

inline void single_stage_ball_carve::accept(build_executor& executor) { executor.visit(*this); } // TODO(sdickman) define this worker logic cleaner in terms of the headers

inline void build_executor::visit(single_stage_ball_carve& job)
{
  // Empty carves still need finalization, but have no copy event to wait on.
  // TODO(sdickman): look if we can handle this logic cleaner (should we use the deleter of the shared pointer?)
  if (!job.out_slot_begin_) {
    cpu_queue_.push_job(
      std::make_unique<ball_gather_finalize>(job.synchronizer_, std::move(job.output_acc_)));
    return;
  }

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
    std::move(job.output_acc_),
    std::move(*job.out_pinned_resource_),
    std::move(*job.out_host_values_),
    std::move(*job.out_slot_begin_));
  if (auto* leaves = std::get_if<staged_runs>(&job.carve_round_.leaves)) {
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

inline void ball_gather_finalize::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(ball_gather_finalize& job)
{
  const auto remaining = job.output_acc_->release();
  if (remaining != 0) { return; }

  log_message("Accumulator complete!");
  const auto& workspace = *build_workspace_;
  gpu_queue_.push_job(std::make_unique<pipnn_completion_job>(job_synchronizer_,
                                                            std::move(job.output_acc_),
                                                            params_,
                                                            workspace.scoring_view.value(),
                                                            workspace.norms_view.value(),
                                                            workspace.graph,
                                                            workspace.build_start));
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail