/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../../core/nvtx.hpp"
#include "jobs_common.cuh"

#include <concepts>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cuvs::neighbors::experimental::gpipnn::detail {

template <typename DataT>
inline void dispatch_worker_job(build_executor<DataT>& executor, std::unique_ptr<cpu_job>& job)
{
  executor.execute(*job);
}

template <typename DataT>
inline void dispatch_worker_job(build_executor<DataT>& executor, std::unique_ptr<gpu_job>& job)
{
  executor.execute(job);
}

template <typename DataT>
inline void dispatch_worker_job(build_executor<DataT>& executor,
                                std::unique_ptr<data_staging_job<DataT>>& job)
{
  executor.execute(*job);
}

template <typename Job>
class worker {
 public:
  virtual ~worker() = default;

  template <typename DataT>
  void run_worker(build_executor<DataT>& executor) noexcept
  {
    try {
      while (auto job = fetch_job()) {
        std::optional<cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs>> job_range;
        if (const auto* name = job->nvtx_name()) { job_range.emplace(name); }
        dispatch_worker_job(executor, job);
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

template <typename Job>
  requires std::derived_from<Job, cpu_job>
class host_worker final : public worker<Job> {
 public:
  host_worker(work_queue<Job>& queue,
              std::size_t worker_id,
              std::string_view name = "CPU Worker") noexcept
    : queue_{queue}, worker_id_{worker_id}, name_{name}
  {
  }

 protected:
  [[nodiscard]] auto to_string() const -> std::string override
  {
    return std::string{name_} + " " + std::to_string(worker_id_);
  }

  [[nodiscard]] auto fetch_job() -> std::unique_ptr<Job> override { return queue_.pop_job(); }

 private:
  work_queue<Job>& queue_;
  std::size_t worker_id_;
  std::string_view name_;
};

using cpu_worker = host_worker<cpu_job>;
template <typename DataT>
using data_staging_worker = host_worker<data_staging_job<DataT>>;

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
