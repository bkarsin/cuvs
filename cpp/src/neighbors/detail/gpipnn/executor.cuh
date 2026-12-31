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
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

template <typename DataT>
class build_executor : public build_job_visitor {
  friend void dispatch_worker_job<DataT>(build_executor& executor, cpu_job& job);
  friend void dispatch_worker_job<DataT>(build_executor& executor, gpu_job& job);
  friend void dispatch_worker_job<DataT>(build_executor& executor, data_staging_job<DataT>& job);

 public:
  build_executor(raft::resources const& res, const index_params& params)
    : res_{res},
      params_{params},
      h2d_stream_{rmm::cuda_stream::flags::non_blocking},
      d2h_stream_{rmm::cuda_stream::flags::non_blocking},
      host_callback_stream_{rmm::cuda_stream::flags::non_blocking}
  {
    const auto num_workers              = params_.num_workers;
    const auto num_data_staging_threads = params_.num_data_staging_threads;
    RAFT_EXPECTS(num_workers > 0, "num_workers must be at least 1");
    RAFT_EXPECTS(num_data_staging_threads > 0, "num_data_staging_threads must be at least 1");
    cpu_threads_.reserve(num_workers);
    data_staging_threads_.reserve(num_data_staging_threads);
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));

    try {
      for (std::size_t worker_id = 0; worker_id < num_workers; ++worker_id) {
        cpu_threads_.emplace_back(
          [this, worker_id] { cpu_worker{cpu_queue_, worker_id}.run_worker(*this); });
      }
      for (std::size_t worker_id = 0; worker_id < num_data_staging_threads; ++worker_id) {
        data_staging_threads_.emplace_back([this, worker_id] {
          data_staging_worker<DataT>{data_staging_queue_, worker_id, "Data Staging Worker"}
            .run_worker(*this);
        });
      }
      gpu_thread_ = std::thread{[this, device] {
        // The GPU worker uses the same device as inline setup.
        RAFT_CUDA_TRY(cudaSetDevice(device));
        gpu_worker{gpu_queue_}.run_worker(*this);
      }};
    } catch (...) {
      stop_workers();
      throw;
    }
  }

  ~build_executor() noexcept override { stop_workers(); }

  void build_pipnn(raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
  {
    build_pipnn(dataset_view{dataset}, graph);
  }

  void build_pipnn(raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
  {
    build_pipnn(dataset_view{dataset}, graph);
  }

  // void visit(stage_ball_carve_round<DataT>& job);
  void visit(ball_carve_round& job) override;
  void visit(ball_gather_finalize& job) override;

 private:
  using dataset_view = std::variant<raft::host_matrix_view<const DataT, int64_t, raft::row_major>,
                                   raft::device_matrix_view<const DataT, int64_t, raft::row_major>>;

  void build_pipnn(dataset_view dataset,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph);

  void stop_workers() noexcept
  {
    gpu_queue_.close();
    if (gpu_thread_.joinable()) {
      gpu_thread_.join();
      // No more callbacks can be submitted. Drain them while the CPU queues are still open.
      RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(host_callback_stream_.value()));
    }
    data_staging_queue_.close();
    for (auto& thread : data_staging_threads_) {
      if (thread.joinable()) { thread.join(); }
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

  void execute(data_staging_job<DataT>& job)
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
  data_staging_work_queue<DataT> data_staging_queue_;
  gpu_work_queue gpu_queue_;
  rmm::cuda_stream h2d_stream_;
  rmm::cuda_stream d2h_stream_;
  rmm::cuda_stream host_callback_stream_;
  std::vector<std::thread> cpu_threads_;
  std::vector<std::thread> data_staging_threads_;
  std::thread gpu_thread_;

  // Setup populates the workspace; later jobs borrow it until the build drains.
  std::unique_ptr<build_workspace<DataT>> build_workspace_;
};

template <typename DataT>
void build_executor<DataT>::build_pipnn(dataset_view dataset,
                                       raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  const auto* device_dataset =
    std::get_if<raft::device_matrix_view<const DataT, int64_t, raft::row_major>>(&dataset);
  RAFT_EXPECTS(device_dataset != nullptr, "gpipnn: building from a host dataset is not implemented");
  static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                "gpipnn: only float, half, int8 and uint8 datasets are supported");

  const auto arch_problem = gpipnn_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

  const auto n_rows = device_dataset->extent(0);
  const auto dim    = device_dataset->extent(1);
  check_params(params_, n_rows, dim, graph);

  const auto stream = raft::resource::get_cuda_stream(res_).get();
  constexpr int64_t kDataChunks = 10;
  // Keep the leader plan alive through the setup synchronization, including on failure.
  run_plan plan{};

  try {
    build_workspace_ = std::make_unique<build_workspace<DataT>>(
      res_, params_, *device_dataset, graph, kDataChunks);
    auto& workspace    = *build_workspace_;
    const auto mr      = raft::resource::get_workspace_resource_ref(res_);
    auto& storage      = workspace.gpu_workspace.value();
    auto& half_storage = storage.half_storage;
    auto& norms        = storage.norms;
    auto& leaders      = storage.leaders;

    const bool normalize     = params_.metric == cuvs::distance::DistanceType::CosineExpanded;
    const half* scoring_data = nullptr;
    if constexpr (std::is_same_v<DataT, half>) {
      if (!normalize) {
        raft::copy(half_storage.data(), device_dataset->data_handle(), n_rows * dim, stream);
        scoring_data = half_storage.data();
      }
    }
    if (scoring_data == nullptr) {
      rmm::device_uvector<int> overflowed(0, stream, mr);
      if (normalize) {
        raft::launch_kernel(res_,
                            n_rows,
                            256,
                            normalize_rows_to_half_kernel<DataT, 256>,
                            device_dataset->data_handle(),
                            half_storage.data(),
                            n_rows,
                            dim);
      } else {
        float scale = 1.0f;
        if constexpr (std::is_same_v<DataT, float>) {
          float max_abs = params_.dataset_max_abs;
          if (max_abs > 0.0f) {
            overflowed.resize(1, stream);
            raft::matrix::fill(
              res_, raft::make_device_vector_view<int, int64_t>(overflowed.data(), 1), 0);
          } else {
            max_abs = finite_max_abs(res_, device_dataset->data_handle(), n_rows * dim);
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
        cast_to_half(res_,
                     device_dataset->data_handle(),
                     half_storage.data(),
                     n_rows * dim,
                     scale,
                     overflowed.is_empty() ? nullptr : overflowed.data());
      }
      if (!overflowed.is_empty() && !raft::resource::get_dry_run_flag(res_)) {
        int flag = 0;
        raft::update_host(&flag, overflowed.data(), 1, stream);
        RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
        RAFT_EXPECTS(flag == 0,
                     "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
                     "conversion to half overflowed; every distance touching those elements would "
                     "be NaN. Raise it, or leave it at 0 to have the build measure it",
                     static_cast<double>(params_.dataset_max_abs));
      }
      scoring_data = half_storage.data();
    }

    row_norms(scoring_data, n_rows, dim, norms.data(), stream);

    // Round 0 samples leaders over the full dataset, using the same strided identity membership.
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
    workspace.round_configs = {
      {.fanout      = static_cast<int64_t>(params_.fanout_level0),
       .split_above = params_.max_leaf_size,
       .target_size = std::max<int64_t>(1, n_rows * params_.fanout_level0 / n_leaders),
       .max_leaders = n_leaders},
      {.fanout      = static_cast<int64_t>(params_.fanout_level1),
       .split_above = target_leaf_size,
       .target_size = target_leaf_size,
       .max_leaders = params_.max_leaders}};
    workspace.default_round_config = {.fanout      = 1,
                                      .split_above = params_.max_leaf_size,
                                      .target_size = target_leaf_size,
                                      .max_leaders = params_.max_leaders};
    leaders.resize(n_leaders, stream);
    plan = {.member_begin = 0,
            .member_count = n_rows,
            .slot_begin   = 0,
            .slot_count   = n_leaders,
            .is_split     = true,
            .seed         = run_sampling_seed(params_.seed, 0, 0)};
    rmm::device_uvector<run_plan> d_plan(1, stream, mr);
    raft::update_device(d_plan.data(), &plan, 1, stream);
    raft::launch_kernel(res_,
                        1,
                        128,
                        sample_leaders_kernel,
                        static_cast<const id_t*>(nullptr),
                        d_plan.data(),
                        int64_t{1},
                        leaders.data());

    const auto chunk_size = n_rows / workspace.data_chunks;
    const auto remainder  = n_rows % workspace.data_chunks;
    std::vector<runs> initial_runs;
    initial_runs.reserve(workspace.data_chunks);
    int64_t begin = 0;
    for (int64_t chunk_idx = 0; chunk_idx < workspace.data_chunks; ++chunk_idx) {
      const auto size = chunk_size + (chunk_idx == 0 ? remainder : 0);
      if (size == 0) { break; }
      auto& chunk = initial_runs.emplace_back(stream, mr);
      // Round 0 reads the layout on the host, so no device offset copy is needed.
      chunk.h_offsets = {0, size};
      chunk.h_bucket  = {chunk_idx};
      chunk.members.resize(size, stream);
      raft::linalg::map_offset(
        res_,
        raft::make_device_vector_view<id_t, int64_t>(chunk.members.data(), size),
        raft::compose_op(raft::cast_op<id_t>{}, raft::add_const_op<int64_t>{begin}));
      begin += size;
    }

    const auto leaders_view = raft::make_device_vector_view<const id_t, int64_t>(
      leaders.data(), n_leaders);
    auto ball_acc = std::make_shared<host_ball_accumulator>(leaders.size());
    // Register the entire round before any worker can finalize a chunk.
    ball_acc->add_reference(initial_runs.size());
    // Finish inline setup before publishing jobs to the worker's potentially different stream.
    raft::resource::sync_stream(res_);
    gpu_queue_.push_job(std::make_unique<launch_gpipnn_build>(job_synchronizer_));
    for (auto& chunk : initial_runs) {
      // TODO(sdickman): Pass only the round number, without the round configs.
      ball_carve_round_context init_ball{.leaves         = std::move(chunk),
                                         .round          = 0,
                                         .round_configs  = workspace.round_configs,
                                         .default_config = workspace.default_round_config};
      gpu_queue_.push_job(std::make_unique<ball_carve_round>(job_synchronizer_,
                                                           std::move(init_ball),
                                                           ball_acc,
                                                           leaders_view,
                                                           storage.scoring_view.value(),
                                                           storage.norms_view.value(),
                                                           workspace.device_buffer,
                                                           workspace.pinned_comp_pool));
    }
    job_synchronizer_.synchronize();
  } catch (...) {
    // Failed setup or submission may have left GPU work or queued jobs borrowing the workspace.
    job_synchronizer_.synchronize();
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(stream));
    build_workspace_.reset();
    throw;
  }
  build_workspace_.reset();
}

// template <typename DataT>
// void stage_ball_carve_round<DataT>::accept(build_executor<DataT>& executor)
// {
//   executor.visit(*this);
// }
//
// // Scaffolding only: the current build path still submits ball_carve_round directly.
// template <typename DataT>
// void build_executor<DataT>::visit(stage_ball_carve_round<DataT>& job)
// {
//   auto& workspace = job.workspace_;
//   auto& storage   = workspace.gpu_workspace.value();
//   const auto leaders_view = raft::make_device_vector_view<const id_t, int64_t>(
//     storage.leaders.data(), static_cast<int64_t>(storage.leaders.size()));
//   gpu_queue_.push_job(std::make_unique<ball_carve_round>(job.synchronizer_,
//                                                        std::move(job.carve_round_),
//                                                        std::move(job.output_acc_),
//                                                        leaders_view,
//                                                        storage.scoring_view.value(),
//                                                        storage.norms_view.value(),
//                                                        workspace.device_buffer,
//                                                        workspace.pinned_comp_pool));
// }

inline void ball_carve_round::accept(build_job_visitor& executor)
{
  executor.visit(*this);
}

template <typename DataT>
void build_executor<DataT>::visit(ball_carve_round& job)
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

  log_message("Staged ball_carve_round job");
}

inline void ball_gather_finalize::accept(build_job_visitor& executor)
{
  executor.visit(*this);
}

template <typename DataT>
void build_executor<DataT>::visit(ball_gather_finalize& job)
{
  const auto remaining = job.output_acc_->release();
  if (remaining != 0) { return; }

  log_message("Accumulator complete!");
  const auto& workspace = *build_workspace_;
  const auto& storage   = workspace.gpu_workspace.value();
  gpu_queue_.push_job(std::make_unique<pipnn_completion_job>(
    job_synchronizer_,
    std::move(job.output_acc_),
    params_,
    storage.scoring_view.value(),
    storage.norms_view.value(),
    workspace.graph,
    workspace.build_start));
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail