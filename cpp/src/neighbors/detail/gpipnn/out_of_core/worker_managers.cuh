/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "jobs_common.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <pthread.h>

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class gpipnn_host_manager {
public:
  explicit gpipnn_host_manager(std::ptrdiff_t num_workers)
    : num_workers_{validate_num_workers(num_workers)},
      workers_(num_workers_),
      worker_contexts_(num_workers_)
  {
    for (std::size_t worker_id = 0; worker_id < num_workers_; ++worker_id) {
      worker_contexts_[worker_id] = worker_context{.manager = this, .worker_id = worker_id};
      const int result             = pthread_create(&workers_[worker_id],
                                        nullptr,
                                        &gpipnn_host_manager::worker_start_routine,
                                        &worker_contexts_[worker_id]);
      if (result != 0) {
        std::cerr << "CPU worker creation failed with error " << result << std::endl;
        std::terminate();
      }
    }
  }

  gpipnn_host_manager(const gpipnn_host_manager&) = delete;
  auto operator=(const gpipnn_host_manager&) -> gpipnn_host_manager& = delete;
  gpipnn_host_manager(gpipnn_host_manager&&) = delete;
  auto operator=(gpipnn_host_manager&&) -> gpipnn_host_manager& = delete;

  ~gpipnn_host_manager() noexcept
  {
    cpu_work_queue_.close();
    for (std::size_t worker = 0; worker < num_workers_; ++worker) {
      const int result = pthread_join(workers_[worker], nullptr);
      if (result != 0) {
        std::cerr << "CPU worker join failed with error " << result << std::endl;
        std::terminate();
      }
    }
    workers_.clear();
  }

  void push_job(std::unique_ptr<cpu_job> job) { cpu_work_queue_.push_job(std::move(job)); }

  [[nodiscard]] auto get_work_queue() noexcept -> cpu_work_queue& { return cpu_work_queue_; }

private:
  struct worker_context {
    gpipnn_host_manager* manager;
    std::size_t worker_id;
  };

  class cpu_worker {
  public:
    explicit cpu_worker(cpu_work_queue& cpu_work_queue) : cpu_work_queue_{cpu_work_queue} {}

    void run_worker(const worker_context& context)
    {
      const auto worker_id  = context.worker_id;
      const auto log_prefix = "CPU Worker " + std::to_string(worker_id) + ": ";
      while (true) {
        auto job = cpu_work_queue_.pop_job();
        if (job == nullptr) {
          log_message(log_prefix, "Exiting after queue close");
          return;
        }
        job->execute(log_prefix);
      }
    }

  private:
    cpu_work_queue& cpu_work_queue_;
  };

  static auto validate_num_workers(std::ptrdiff_t num_workers) -> std::size_t
  {
    RAFT_EXPECTS(num_workers > 0, "num_workers must be at least 1");
    return static_cast<std::size_t>(num_workers);
  }

  static auto worker_start_routine(void* argument) noexcept -> void*
  {
    auto& context = *static_cast<worker_context*>(argument);
    try {
      cpu_worker worker{context.manager->cpu_work_queue_};
      worker.run_worker(context);
    } catch (const std::exception& error) {
      std::cerr << "CPU worker " << context.worker_id
                << " exiting after exception: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "CPU worker " << context.worker_id << " exiting after unknown exception"
                << std::endl;
      std::terminate();
    }
    return nullptr;
  }

  const std::size_t num_workers_;
  cpu_work_queue cpu_work_queue_;
  std::vector<pthread_t> workers_;
  std::vector<worker_context> worker_contexts_;
};

class gpipnn_dev_manager {
public:
  explicit gpipnn_dev_manager(raft::resources const& res) : res_{res}
  {
    try {
      RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&h2d_stream_handle_, cudaStreamNonBlocking));
      RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&d2h_stream_handle_, cudaStreamNonBlocking));
      h2d_stream_ = cuda::stream_ref{h2d_stream_handle_};
      d2h_stream_ = cuda::stream_ref{d2h_stream_handle_};
    } catch (...) {
      destroy_streams();
      throw;
    }

    const int result =
      pthread_create(&gpu_worker_, nullptr, &gpipnn_dev_manager::worker_start_routine, this);
    if (result != 0) {
      std::cerr << "pthread_create failed for gpipnn_dev_manager with error " << result
                << std::endl;
      std::terminate();
    }
  }

  gpipnn_dev_manager(const gpipnn_dev_manager&) = delete;
  auto operator=(const gpipnn_dev_manager&) -> gpipnn_dev_manager& = delete;
  gpipnn_dev_manager(gpipnn_dev_manager&&) = delete;
  auto operator=(gpipnn_dev_manager&&) -> gpipnn_dev_manager& = delete;

  ~gpipnn_dev_manager() noexcept
  {
    gpu_work_queue_.close();

    const int result = pthread_join(gpu_worker_, nullptr);
    if (result != 0) {
      std::cerr << "Failed to join gpipnn_dev_manager thread with error " << result << std::endl;
      std::terminate();
    }

    destroy_streams();
  }

  [[nodiscard]] auto get_work_queue() noexcept -> gpu_work_queue& { return gpu_work_queue_; }

private:
  class gpu_worker {
  public:
    gpu_worker(gpu_work_queue& gpu_work_queue,
               raft::resources const& res,
               cuda::stream_ref h2d_stream,
               cuda::stream_ref d2h_stream)
      : gpu_work_queue_{gpu_work_queue},
        res_{res},
        h2d_stream_{h2d_stream},
        d2h_stream_{d2h_stream}
    {
    }

    void run_worker()
    {
      constexpr std::string_view kLogPrefix = "GPU Worker: ";
      while (true) {
        auto job = gpu_work_queue_.pop_job();
        if (job == nullptr) {
          log_message(kLogPrefix, "Exiting after queue close");
          return;
        }
        job->execute(res_, h2d_stream_, d2h_stream_, kLogPrefix);
      }
    }

  private:
    gpu_work_queue& gpu_work_queue_;
    raft::resources const& res_;
    cuda::stream_ref h2d_stream_;
    cuda::stream_ref d2h_stream_;
  };

  void destroy_streams() noexcept
  {
    h2d_stream_ = cuda::stream_ref{cudaStream_t{nullptr}};
    d2h_stream_ = cuda::stream_ref{cudaStream_t{nullptr}};
    if (d2h_stream_handle_ != nullptr) {
      RAFT_CUDA_TRY_NO_THROW(cudaStreamDestroy(d2h_stream_handle_));
      d2h_stream_handle_ = nullptr;
    }
    if (h2d_stream_handle_ != nullptr) {
      RAFT_CUDA_TRY_NO_THROW(cudaStreamDestroy(h2d_stream_handle_));
      h2d_stream_handle_ = nullptr;
    }
  }

  static auto worker_start_routine(void* argument) noexcept -> void*
  {
    auto& manager = *static_cast<gpipnn_dev_manager*>(argument);
    try {
      gpu_worker worker{
        manager.gpu_work_queue_, manager.res_, manager.h2d_stream_, manager.d2h_stream_};
      worker.run_worker();
    } catch (const std::exception& error) {
      std::cerr << "GPU worker exiting after exception: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "GPU worker exiting after unknown exception" << std::endl;
      std::terminate();
    }
    return nullptr;
  }

  raft::resources const& res_;
  gpu_work_queue gpu_work_queue_;
  cudaStream_t h2d_stream_handle_{nullptr};
  cudaStream_t d2h_stream_handle_{nullptr};
  cuda::stream_ref h2d_stream_{cudaStream_t{nullptr}};
  cuda::stream_ref d2h_stream_{cudaStream_t{nullptr}};
  pthread_t gpu_worker_{};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
