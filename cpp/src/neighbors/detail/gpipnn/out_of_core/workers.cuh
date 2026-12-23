/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "jobs_common.cuh"

#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

namespace cuvs::neighbors::experimental::gpipnn::detail {

// Defined in executor.cuh, where build_executor is complete.
inline void dispatch_worker_job(build_executor& executor, std::unique_ptr<cpu_job> job);
inline void dispatch_worker_job(build_executor& executor, std::unique_ptr<gpu_job> job);

template <typename Job>
class worker {
 public:
  virtual ~worker() = default;

  void run_worker(build_executor& executor) noexcept
  {
    try {
      while (auto job = fetch_job()) {
        dispatch_worker_job(executor, std::move(job));
      }
      log_message(to_string(), ": Exiting after queue close");
    } catch (const std::exception& error) {
      std::cerr << to_string() << " exiting after exception: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << to_string() << " exiting after unknown exception" << std::endl;
      std::terminate();
    }
  }

 protected:
  [[nodiscard]] virtual auto to_string() const -> std::string = 0;
  // A null job pointer means the queue is closed and drained.
  [[nodiscard]] virtual auto fetch_job() -> std::unique_ptr<Job> = 0;
};

class cpu_worker final : public worker<cpu_job> {
 public:
  cpu_worker(cpu_work_queue& queue, std::size_t worker_id) noexcept
    : queue_{queue}, worker_id_{worker_id}
  {
  }

 protected:
  [[nodiscard]] auto to_string() const -> std::string override
  {
    return "CPU Worker " + std::to_string(worker_id_);
  }

  [[nodiscard]] auto fetch_job() -> std::unique_ptr<cpu_job> override { return queue_.pop_job(); }

 private:
  cpu_work_queue& queue_;
  std::size_t worker_id_;
};

class gpu_worker final : public worker<gpu_job> {
 public:
  explicit gpu_worker(gpu_work_queue& queue) noexcept : queue_{queue} {}

 protected:
  [[nodiscard]] auto to_string() const -> std::string override { return "GPU Worker"; }

  [[nodiscard]] auto fetch_job() -> std::unique_ptr<gpu_job> override { return queue_.pop_job(); }

 private:
  gpu_work_queue& queue_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
