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

#include <rmm/cuda_stream.hpp>

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class gpipnn_host_manager {
 public:
  explicit gpipnn_host_manager(std::ptrdiff_t num_workers)
    : num_workers_{validate_num_workers(num_workers)}
  {
    workers_.reserve(num_workers_);
    try {
      for (std::size_t worker_id = 0; worker_id < num_workers_; ++worker_id) {
        workers_.emplace_back(&gpipnn_host_manager::worker_start_routine, this, worker_id);
      }
    } catch (...) {
      cpu_work_queue_.close();
      for (auto& worker : workers_) {
        if (worker.joinable()) { worker.join(); }
      }
      throw;
    }
  }

  gpipnn_host_manager(const gpipnn_host_manager&)                    = delete;
  auto operator=(const gpipnn_host_manager&) -> gpipnn_host_manager& = delete;
  gpipnn_host_manager(gpipnn_host_manager&&)                         = delete;
  auto operator=(gpipnn_host_manager&&) -> gpipnn_host_manager&      = delete;

  ~gpipnn_host_manager() noexcept
  {
    cpu_work_queue_.close();
    for (auto& worker : workers_) {
      if (worker.joinable()) { worker.join(); }
    }
  }

  void push_job(std::unique_ptr<cpu_job>&& job) { cpu_work_queue_.push_job(std::move(job)); }

 private:
  class cpu_worker {
   public:
    explicit cpu_worker(cpu_work_queue& cpu_work_queue) : cpu_work_queue_{cpu_work_queue} {}

    void run_worker(std::size_t worker_id)
    {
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

  void worker_start_routine(std::size_t worker_id) noexcept
  {
    try {
      cpu_worker worker{cpu_work_queue_};
      worker.run_worker(worker_id);
    } catch (const std::exception& error) {
      std::cerr << "CPU worker " << worker_id << " exiting after exception: " << error.what()
                << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "CPU worker " << worker_id << " exiting after unknown exception" << std::endl;
      std::terminate();
    }
  }

  const std::size_t num_workers_;
  cpu_work_queue cpu_work_queue_;
  std::vector<std::thread> workers_;
};

class gpipnn_dev_manager {
 public:
  explicit gpipnn_dev_manager(raft::resources const& res)
    : res_{res},
      h2d_stream_{rmm::cuda_stream::flags::non_blocking},
      d2h_stream_{rmm::cuda_stream::flags::non_blocking},
      host_callback_stream_{rmm::cuda_stream::flags::non_blocking}
  {
    gpu_worker_ = std::thread{&gpipnn_dev_manager::worker_start_routine, this};
  }

  gpipnn_dev_manager(const gpipnn_dev_manager&)                    = delete;
  auto operator=(const gpipnn_dev_manager&) -> gpipnn_dev_manager& = delete;
  gpipnn_dev_manager(gpipnn_dev_manager&&)                         = delete;
  auto operator=(gpipnn_dev_manager&&) -> gpipnn_dev_manager&      = delete;

  ~gpipnn_dev_manager() noexcept
  {
    gpu_work_queue_.close();
    if (gpu_worker_.joinable()) { gpu_worker_.join(); }
  }

  void push_job(std::unique_ptr<gpu_job>&& job) { gpu_work_queue_.push_job(std::move(job)); }

 private:
  class gpu_worker {
   public:
    gpu_worker(gpu_work_queue& gpu_work_queue,
               raft::resources const& res,
               cuda::stream_ref h2d_stream,
               cuda::stream_ref d2h_stream,
               cuda::stream_ref host_callback_stream)
      : gpu_work_queue_{gpu_work_queue},
        res_{res},
        h2d_stream_{h2d_stream},
        d2h_stream_{d2h_stream},
        host_callback_stream_{host_callback_stream}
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
        job->execute(res_, h2d_stream_, d2h_stream_, host_callback_stream_, kLogPrefix);
      }
    }

   private:
    gpu_work_queue& gpu_work_queue_;
    raft::resources const& res_;
    cuda::stream_ref h2d_stream_;
    cuda::stream_ref d2h_stream_;
    cuda::stream_ref host_callback_stream_;
  };

  static void worker_start_routine(gpipnn_dev_manager* manager) noexcept
  {
    try {
      gpu_worker worker{manager->gpu_work_queue_,
                        manager->res_,
                        cuda::stream_ref{manager->h2d_stream_.value()},
                        cuda::stream_ref{manager->d2h_stream_.value()},
                        cuda::stream_ref{manager->host_callback_stream_.value()}};
      worker.run_worker();
    } catch (const std::exception& error) {
      std::cerr << "GPU worker exiting after exception: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "GPU worker exiting after unknown exception" << std::endl;
      std::terminate();
    }
  }

  raft::resources const& res_;
  gpu_work_queue gpu_work_queue_;
  rmm::cuda_stream h2d_stream_;
  rmm::cuda_stream d2h_stream_;
  rmm::cuda_stream host_callback_stream_;
  std::thread gpu_worker_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
