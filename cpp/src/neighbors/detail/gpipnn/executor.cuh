/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "ball_gather_finalize.cuh"
#include "build_jobs.cuh"
#include "build_workspace.cuh"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"
#include "out_of_core/workers.cuh"
#include "partition.cuh"
#include "single_stage_ball_carve.cuh"
#include "stage_data.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class build_executor {
  friend void dispatch_worker_job(build_executor& executor, std::unique_ptr<cpu_job> job);
  friend void dispatch_worker_job(build_executor& executor, std::unique_ptr<gpu_job> job);

 public:
  build_executor(raft::resources const& res, const index_params& params)
    : res_{res},
      params_{params},
      upload_stream_{rmm::cuda_stream::flags::non_blocking},
      h2d_stream_{rmm::cuda_stream::flags::non_blocking},
      d2h_stream_{rmm::cuda_stream::flags::non_blocking},
      writeback_stream_{rmm::cuda_stream::flags::non_blocking},
      host_callback_stream_{rmm::cuda_stream::flags::non_blocking}
  {
    const auto num_workers = params_.num_workers;
    RAFT_EXPECTS(num_workers > 0, "num_workers must be at least 1");
    cpu_threads_.reserve(num_workers);
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));

    try {
      for (std::size_t worker_id = 0; worker_id < num_workers; ++worker_id) {
        cpu_threads_.emplace_back([this, worker_id, device] {
          RAFT_CUDA_TRY(cudaSetDevice(device));
          cpu_worker{cpu_queue_, worker_id}.run_worker(*this);
        });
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
                   raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
  {
    build_pipnn(dataset_view<DataT>{dataset}, graph);
  }

  template <typename DataT>
  void build_pipnn(raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                   raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
  {
    build_pipnn(dataset_view<DataT>{dataset}, graph);
  }

  template <typename DataT>
  void visit(gpu_data_cast<DataT>& job);
  void visit(gpu_data_stager& job);
  void visit(sample_leaders& job);
  void visit(writeback_job& job);
  void visit(host_writeback_finalize& job);
  void visit(single_stage_ball_carve& job);
  void visit(ball_gather_finalize& job);

 private:
  template <typename DataT>
  using dataset_view = std::variant<raft::host_matrix_view<const DataT, int64_t, raft::row_major>,
                                    raft::device_matrix_view<const DataT, int64_t, raft::row_major>>;

  struct staged_host_job {
    std::size_t chunk;
    compute_job::job_pointer next;
  };

  template <typename DataT>
  void build_pipnn(dataset_view<DataT> dataset,
                   raft::device_matrix_view<id_t, int64_t, raft::row_major> graph);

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

  void drain_gpu_work() const noexcept
  {
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(upload_stream_.value()));
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(h2d_stream_.value()));
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(raft::resource::get_cuda_stream(res_).get()));
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(d2h_stream_.value()));
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(writeback_stream_.value()));
  }

  void record_failure()
  {
    {
      std::scoped_lock lock(failure_mutex_);
      if (!failure_) { failure_ = std::current_exception(); }
      failed_.store(true);
    }
    // Parked jobs won't be dispatched once the pipeline fails. Destroy them so their pinned
    // leases and outstanding-job references are released even if no GPU slot comes back.
    std::list<staged_host_job> abandoned;
    {
      std::scoped_lock lock(host_jobs_mutex_);
      abandoned.splice(abandoned.end(), staged_host_jobs_);
    }
  }

  void enqueue(compute_job::job_pointer next)
  {
    if (auto* cpu = std::get_if<std::unique_ptr<cpu_job>>(&next); cpu && *cpu) {
      cpu_queue_.push_job(std::move(*cpu));
    } else if (auto* gpu = std::get_if<std::unique_ptr<gpu_job>>(&next); gpu && *gpu) {
      gpu_queue_.push_job(std::move(*gpu));
    }
  }

  void admit_host_job(std::size_t chunk, compute_job::job_pointer next)
  {
    {
      std::scoped_lock lock(host_jobs_mutex_);
      if (failed_.load()) { return; }
      if (free_host_device_slots_.empty()) {
        staged_host_jobs_.push_back({chunk, std::move(next)});
        return;
      }
      build_workspace_->host_chunks[chunk].device_slot = free_host_device_slots_.back();
      free_host_device_slots_.pop_back();
    }
    enqueue(std::move(next));
  }

  void release_host_device_slot(std::size_t slot)
  {
    compute_job::job_pointer next;
    {
      std::scoped_lock lock(host_jobs_mutex_);
      if (failed_.load()) { return; }
      if (staged_host_jobs_.empty()) {
        free_host_device_slots_.push_back(slot);
        return;
      }
      auto& ready                                            = staged_host_jobs_.front();
      build_workspace_->host_chunks[ready.chunk].device_slot = slot;
      next                                                   = std::move(ready.next);
      staged_host_jobs_.pop_front();
    }
    enqueue(std::move(next));
  }

  void enqueue_after(compute_job::job_pointer& next, cudaEvent_t event)
  {
    RAFT_CUDA_TRY(cudaStreamWaitEvent(host_callback_stream_.value(), event, cudaEventWaitDefault));
    struct callback_state {
      build_executor& executor;
      compute_job::job_pointer next;
    };
    auto state          = std::make_unique<callback_state>(callback_state{*this, std::move(next)});
    const auto dispatch = [](void* ptr) noexcept {
      auto state = std::unique_ptr<callback_state>{static_cast<callback_state*>(ptr)};
      state->executor.enqueue(std::move(state->next));
    };
    auto* ptr         = state.release();  // The callback can run immediately.
    const auto status = cudaLaunchHostFunc(host_callback_stream_.value(), dispatch, ptr);
    if (status != cudaSuccess) {
      state.reset(ptr);
      RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(event));
      RAFT_CUDA_TRY(status);
    }
  }

  void execute(std::unique_ptr<cpu_job> job)
  {
    if (failed_.load()) { return; }
    try {
      job->execute_impl();
      job->accept(*this);
      enqueue(std::move(job->next_job));
    } catch (...) {
      record_failure();
    }
  }

  void execute(std::unique_ptr<gpu_job> job)
  {
    while (job) {
      if (failed_.load()) {
        // A queued continuation can own buffers used by a previously submitted GPU job.
        drain_gpu_work();
        return;
      }
      try {
        job->execute_impl(res_,
                          {cuda::stream_ref{upload_stream_.value()},
                           cuda::stream_ref{h2d_stream_.value()},
                           cuda::stream_ref{d2h_stream_.value()},
                           cuda::stream_ref{writeback_stream_.value()}});
        job->accept(*this);
        if (job->retry_) {
          job->retry_ = false;
          gpu_queue_.push_job(std::move(job));
          return;
        }
        if (job->next_job_ready_) {
          enqueue_after(job->next_job, job->next_job_ready_);
          return;
        }
        if (auto* gpu = std::get_if<std::unique_ptr<gpu_job>>(&job->next_job); gpu && *gpu) {
          // Submit an already-ready GPU continuation immediately. A cast's carve can enqueue
          // its H2D metadata, compute, and D2H before the next chunk uploads its input.
          auto next = std::move(*gpu);
          job       = std::move(next);
        } else {
          enqueue(std::move(job->next_job));
          return;
        }
      } catch (...) {
        record_failure();
        drain_gpu_work();
        return;
      }
    }
  }

  auto make_round0_carve(std::size_t chunk, std::shared_ptr<host_ball_accumulator> acc)
    -> std::unique_ptr<single_stage_ball_carve>;
  auto make_host_chunk_job(std::size_t chunk, std::shared_ptr<host_ball_accumulator> acc)
    -> std::unique_ptr<cpu_job>;
  auto make_writeback_job(std::optional<std::size_t> chunk,
                          std::shared_ptr<host_ball_accumulator> acc,
                          std::shared_ptr<cast_host_chunk> data) -> std::unique_ptr<gpu_job>;
  void finish_host_chunk(compute_job& job,
                         std::size_t chunk,
                         std::shared_ptr<host_ball_accumulator> acc);
  void finish_round0_chunk(compute_job& job, std::shared_ptr<host_ball_accumulator> acc);

  raft::resources const& res_;
  const index_params params_;
  compute_job_synchronizer job_synchronizer_;
  cpu_work_queue cpu_queue_;
  gpu_work_queue gpu_queue_;
  rmm::cuda_stream upload_stream_;
  rmm::cuda_stream h2d_stream_;
  rmm::cuda_stream d2h_stream_;
  rmm::cuda_stream writeback_stream_;
  rmm::cuda_stream host_callback_stream_;
  std::vector<std::thread> cpu_threads_;
  std::thread gpu_thread_;
  std::atomic<bool> failed_{false};
  std::mutex failure_mutex_;
  std::exception_ptr failure_;

  // Stage up to the pinned-lease limit, including chunks ready to take a free GPU slot.
  std::mutex host_jobs_mutex_;
  std::vector<std::size_t> free_host_device_slots_;
  std::list<staged_host_job> staged_host_jobs_;

  // Stagers populate the workspace; later jobs borrow it until the build drains.
  std::optional<build_workspace> build_workspace_;
};

inline void dispatch_worker_job(build_executor& executor, std::unique_ptr<cpu_job> job)
{
  executor.execute(std::move(job));
}

inline void dispatch_worker_job(build_executor& executor, std::unique_ptr<gpu_job> job)
{
  executor.execute(std::move(job));
}

template <typename DataT>
void build_executor::build_pipnn(dataset_view<DataT> dataset,
                                 raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                "gpipnn: only float, half, int8 and uint8 datasets are supported");
  const auto* device_dataset =
    std::get_if<raft::device_matrix_view<const DataT, int64_t, raft::row_major>>(&dataset);
  const auto arch_problem = gpipnn_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());
  const auto n_rows = std::visit([](auto input) { return input.extent(0); }, dataset);
  const auto dim    = std::visit([](auto input) { return input.extent(1); }, dataset);
  check_params(params_, n_rows, dim, graph);
  RAFT_EXPECTS(params_.num_pinned_buffer_slots > 0 && params_.num_gpu_buffer_slots > 0,
               "gpipnn: pinned and GPU buffer slot counts must be positive");

  // Round 0 uses a global leader sample shared by all chunks.
  const auto leader_cap   = std::min<int64_t>(params_.max_leaders, n_rows);
  const auto leader_floor = std::min<int64_t>(params_.fanout_level0, leader_cap);
  const auto requested_leaders =
    static_cast<int64_t>(params_.leader_fraction * static_cast<float>(n_rows));
  const auto n_leaders = std::clamp(requested_leaders, leader_floor, leader_cap);

  auto& workspace = build_workspace_.emplace(n_rows, dim, n_leaders, params_, graph);
  try {
    const auto stream = raft::resource::get_cuda_stream(res_);
    workspace.storage.emplace(
      res_, params_, stream, raft::resource::get_workspace_resource_ref(res_));
    workspace.normalize           = params_.metric == cuvs::distance::DistanceType::CosineExpanded;
    constexpr int64_t kInitChunks = 10;
    workspace.n_chunks            = n_rows < kInitChunks ? 1 : kInitChunks;
    if (device_dataset == nullptr) {
      // Bound each bulk transfer and per-slot allocation on large datasets.
      constexpr int64_t kMaxStageBytes = int64_t{512} << 20;
      constexpr auto kElementBytes     = std::max(sizeof(DataT), sizeof(half));
      const auto rows_per_chunk        = std::max<int64_t>(1, kMaxStageBytes / kElementBytes / dim);
      const auto chunks  = static_cast<std::size_t>(1 + (n_rows - 1) / rows_per_chunk);
      workspace.n_chunks = std::max(workspace.n_chunks, chunks);
    }
    auto ball_acc = std::make_shared<host_ball_accumulator>(static_cast<std::size_t>(n_leaders));
    // Register the entire round before any worker can finalize a chunk.
    ball_acc->add_reference(workspace.n_chunks);
    if (device_dataset != nullptr) {
      workspace.storage->device_buffer.emplace(params_.num_gpu_buffer_slots, res_);
      prepare_device_scoring(res_, workspace, params_, *device_dataset);
      prepare_device_leaders(res_, workspace, params_.seed);
      for (std::size_t chunk = 0; chunk < workspace.n_chunks; ++chunk) {
        gpu_queue_.push_job(make_round0_carve(chunk, ball_acc));
      }
    } else {
      const auto source = std::get<build_workspace::host_dataset_view<DataT>>(dataset);
      std::future<float> measured_peak;
      if constexpr (std::is_same_v<DataT, float>) {
        if (!workspace.normalize && params_.dataset_max_abs == 0.0f) {
          // The read-only CPU scan can run while the caller prepares the buffers and pins
          // the writeback cache. The scale is only needed before the first cast.
          measured_peak = std::async(std::launch::async,
                                     host_max_abs,
                                     source.data_handle(),
                                     n_rows * dim,
                                     params_.num_workers);
        }
      }
      workspace.host_source.emplace(source);
      workspace.host_chunks = std::make_unique<build_workspace::host_chunk[]>(workspace.n_chunks);
      workspace.host_prefetch_slots =
        std::min<std::size_t>(workspace.n_chunks, params_.num_pinned_buffer_slots);
      const auto device_slots =
        std::min<std::size_t>(workspace.host_prefetch_slots, params_.num_gpu_buffer_slots);
      free_host_device_slots_.resize(device_slots);
      std::iota(free_host_device_slots_.rbegin(), free_host_device_slots_.rend(), std::size_t{0});
      const auto max_rows    = workspace.range(0).size;
      const auto chunk_elems = static_cast<std::size_t>(max_rows * dim);
      const auto query_chunk = max_query_chunk(l2_cache_bytes(), n_leaders, dim);
      const auto split       = n_rows > params_.max_leaf_size && n_leaders >= params_.fanout_level0;
      const auto segment_count = split ? 1 + (max_rows - 1) / query_chunk : 0;
      const auto align         = [](std::size_t bytes) {
        return rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
      };
      const auto raw_bytes =
        workspace.host_half_source() == nullptr ? chunk_elems * sizeof(DataT) : 0;
      const auto upload_bytes =
        align(raw_bytes) + align(chunk_elems * sizeof(half)) + align(max_rows * sizeof(float)) +
        align(sizeof(int)) + align(sizeof(run_plan)) + align(segment_count * sizeof(segment_dev));
      workspace.storage->device_buffer.emplace(device_slots, res_, upload_bytes);
      workspace.host_leaders = round0_leader_ids(workspace, params_.seed);
      {
        cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
          "gpipnn::allocate_host_scoring_cache");
        workspace.host_cache.emplace(n_rows + n_leaders,
                                     dim,
                                     workspace.n_chunks + 1,
                                     workspace.host_half_source() == nullptr,
                                     cuda::stream_ref{writeback_stream_.value()});
      }
      if constexpr (std::is_same_v<DataT, float>) {
        if (!workspace.normalize) {
          workspace.host_scale =
            half_cast_scale(measured_peak.valid() ? measured_peak.get() : params_.dataset_max_abs);
        }
      }
      // Indexed staging and writeback publish the shared leader sample before any range is queued.
      cpu_queue_.push_job(std::make_unique<gpu_data_stager>(
        job_synchronizer_, workspace, params_, std::nullopt, nullptr, std::move(ball_acc)));
    }
  } catch (...) {
    // Already-submitted jobs may still borrow the workspace.
    job_synchronizer_.synchronize();
    drain_gpu_work();
    build_workspace_.reset();
    throw;
  }
  job_synchronizer_.synchronize();
  if (failure_) { drain_gpu_work(); }
  build_workspace_.reset();
  if (failure_) { std::rethrow_exception(failure_); }
}

inline auto build_executor::make_round0_carve(std::size_t chunk,
                                              std::shared_ptr<host_ball_accumulator> acc)
  -> std::unique_ptr<single_stage_ball_carve>
{
  auto& workspace = *build_workspace_;
  ball_carve_round round{.round          = 0,
                         .round_configs  = workspace.round_configs,
                         .default_config = workspace.default_round_config};
  auto carve =
    std::make_unique<single_stage_ball_carve>(job_synchronizer_, std::move(round), std::move(acc));
  carve->set_round0_chunk(workspace, chunk);
  return carve;
}

inline auto build_executor::make_host_chunk_job(std::size_t chunk,
                                                std::shared_ptr<host_ball_accumulator> acc)
  -> std::unique_ptr<cpu_job>
{
  return std::make_unique<gpu_data_stager>(
    job_synchronizer_, *build_workspace_, params_, chunk, make_round0_carve(chunk, std::move(acc)));
}

inline auto build_executor::make_writeback_job(std::optional<std::size_t> chunk,
                                               std::shared_ptr<host_ball_accumulator> acc,
                                               std::shared_ptr<cast_host_chunk> data)
  -> std::unique_ptr<gpu_job>
{
  // Scoring writeback has its own stream and returns its buffers after both DMA and GPU reads.
  return std::make_unique<writeback_job>(job_synchronizer_,
                                         *build_workspace_,
                                         chunk,
                                         params_.dataset_max_abs,
                                         std::move(acc),
                                         std::move(data));
}

inline void gpu_data_stager::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(gpu_data_stager& job)
{
  if (job.chunk_) { admit_host_job(*job.chunk_, std::move(job.next_job)); }
}

template <typename DataT>
void gpu_data_cast<DataT>::accept(build_executor& executor)
{
  executor.visit(*this);
}

template <typename DataT>
void build_executor::visit(gpu_data_cast<DataT>& job)
{
  // The carve runs as the inline continuation. Submit its writeback promptly, while the
  // next chunk is free to upload on the H2D stream. A writeback still in use retries at the back.
  gpu_queue_.push_job(make_writeback_job(job.chunk_, job.carve_.output_acc_, std::move(job.data_)),
                      /*front=*/true);
}

inline void sample_leaders::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(sample_leaders& job)
{
  job.next_job = make_writeback_job(
    std::nullopt, std::move(job.output_acc_), job.workspace_.storage->leader_scoring);
}

inline void writeback_job::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(writeback_job& job) { job.retry_ = !job.next_job_ready_; }

inline void host_writeback_finalize::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(host_writeback_finalize& job)
{
  build_workspace_->cache_ready(job.chunk_).store(true, std::memory_order_release);
  if (job.chunk_) {
    finish_host_chunk(job, *job.chunk_, std::move(job.output_acc_));
  } else {
    for (std::size_t lane = 0; lane < build_workspace_->host_prefetch_slots; ++lane) {
      cpu_queue_.push_job(make_host_chunk_job(lane, job.output_acc_));
    }
  }
}

inline void single_stage_ball_carve::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(single_stage_ball_carve& job)
{
  if (job.cast_host_data_) {
    if (job.cast_host_data_->release() && !job.out_slot_begin_) {
      // An empty carve didn't enqueue a top-k read.
      RAFT_CUDA_TRY(cudaEventRecord(job.cast_host_data_->readers_done.value(),
                                    raft::resource::get_cuda_stream(res_).get()));
    }
    if (job.writeback_missing_norms_) {
      gpu_queue_.push_job(make_writeback_job(job.chunk_, job.output_acc_, job.cast_host_data_),
                          /*front=*/true);
    }
  }

  std::unique_ptr<ball_gather_finalize> finalize;
  if (job.out_slot_begin_) {
    finalize = std::make_unique<ball_gather_finalize>(job_synchronizer_,
                                                      std::move(job.output_acc_),
                                                      std::move(job.out_pinned_resource_),
                                                      std::move(*job.out_host_values_),
                                                      std::move(*job.out_slot_begin_));
    if (auto* leaves = std::get_if<staged_runs>(&job.carve_round_.leaves.value())) {
      finalize->host_members_ = std::move(leaves->h_members);
    }
    job.next_job_ready_ = job.completion_event_.value();
  } else {
    finalize =
      std::make_unique<ball_gather_finalize>(job_synchronizer_, std::move(job.output_acc_));
  }
  if (job.workspace_ != nullptr && job.workspace_->host_source) {
    finalize->host_chunk_        = job.chunk_;
    finalize->uploaded_metadata_ = std::move(job.metadata_);
    auto& data                   = *job.cast_host_data_;
    if (data.staging->is_scoring && data.staging->has_norms) {
      // No writeback owns this upload. Keep its pinned and device buffers alive until the carve
      // is done before returning them to their upload-stream pools.
      if (!job.next_job_ready_) { job.next_job_ready_ = data.readers_done.value(); }
      finalize->cached_host_data_ = std::move(job.cast_host_data_);
    }
  }
  job.next_job = std::move(finalize);
}

inline void ball_gather_finalize::accept(build_executor& executor) { executor.visit(*this); }

inline void build_executor::visit(ball_gather_finalize& job)
{
  if (job.host_chunk_) {
    finish_host_chunk(job, *job.host_chunk_, std::move(job.output_acc_));
  } else {
    finish_round0_chunk(job, std::move(job.output_acc_));
  }
}

inline void build_executor::finish_host_chunk(compute_job& job,
                                              std::size_t chunk,
                                              std::shared_ptr<host_ball_accumulator> acc)
{
  auto& workspace   = *build_workspace_;
  auto& state       = workspace.host_chunks[chunk];
  const int pending = workspace.host_chunks[chunk].pending.fetch_sub(1, std::memory_order_acq_rel);
  RAFT_EXPECTS(pending > 0, "gpipnn: round 0 chunk finalized too many times");
  if (pending != 1) { return; }

  // Both consumers have released their buffers. Admit a staged GPU job and replenish the
  // independent host-prefetch window.
  release_host_device_slot(state.device_slot);
  const auto next_chunk = chunk + workspace.host_prefetch_slots;
  if (next_chunk < workspace.n_chunks) { job.next_job = make_host_chunk_job(next_chunk, acc); }
  finish_round0_chunk(job, std::move(acc));
}

inline void build_executor::finish_round0_chunk(compute_job& job,
                                                std::shared_ptr<host_ball_accumulator> acc)
{
  if (acc->release() != 0) { return; }
  job.next_job = std::make_unique<pipnn_completion_job>(
    job_synchronizer_, std::move(acc), params_, *build_workspace_);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail