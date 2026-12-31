/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "resource_management.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <condition_variable>
#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace cuvs::neighbors::experimental::gpipnn::detail {

template <typename DataT>
class build_executor;
template <typename DataT>
struct build_workspace;

class ball_carve_round;
class ball_gather_finalize;

// Jobs operate on half data and dispatch follow-up work independently of the input datatype.
class build_job_visitor {
 public:
  virtual ~build_job_visitor() = default;

  virtual void visit(ball_carve_round& job) = 0;
  virtual void visit(ball_gather_finalize& job) = 0;
};

template <typename... Args>
class compute_job;

// Must outlive all jobs that reference it.
class compute_job_synchronizer {
  template <typename... Args>
  friend class compute_job;

 public:
  void synchronize()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    empty_.wait(lock, [this] { return num_outstanding_jobs_ == 0; });
  }

 private:
  void record_start()
  {
    std::scoped_lock lock(mutex_);
    ++num_outstanding_jobs_;
  }

  void record_end()
  {
    {
      std::scoped_lock lock(mutex_);
      RAFT_EXPECTS(num_outstanding_jobs_ > 0, "Compute job synchronizer count underflow");
      --num_outstanding_jobs_;
      if (num_outstanding_jobs_ != 0) { return; }
    }
    empty_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable empty_;
  std::size_t num_outstanding_jobs_{0};
};

template <typename... Args>
class compute_job {
  template <typename DataT>
  friend class build_executor;

 public:
  compute_job(const compute_job&)                    = delete;
  auto operator=(const compute_job&) -> compute_job& = delete;
  compute_job(compute_job&&)                         = delete;
  auto operator=(compute_job&&) -> compute_job&      = delete;

  virtual ~compute_job() { synchronizer_.record_end(); }

  // A null name omits the worker's dispatch range.
  [[nodiscard]] auto nvtx_name() const noexcept -> const char* { return nvtx_name_; }

 protected:
  compute_job(compute_job_synchronizer& synchronizer, const char* nvtx_name)
    : synchronizer_{synchronizer}, nvtx_name_{nvtx_name}
  {
    synchronizer_.record_start();
  }

  virtual void execute_impl(Args... args) = 0;

  compute_job_synchronizer& synchronizer_;

  // Jobs that need executor follow-up work override this hook.
  virtual void accept(build_job_visitor&) {}

 private:
  const char* nvtx_name_;
};

class cpu_job : public compute_job<> {
 protected:
  cpu_job(compute_job_synchronizer& synchronizer, const char* nvtx_name)
    : compute_job<>{synchronizer, nvtx_name}
  {
  }
};

// Asynchronous GPU jobs must hand off to a tracked child, requeue, or synchronize before retiring.
class gpu_job : public compute_job<raft::resources const&, cuda::stream_ref, cuda::stream_ref> {
  template <typename DataT>
  friend class build_executor;

 protected:
  explicit gpu_job(compute_job_synchronizer& synchronizer, const char* nvtx_name = nullptr)
    : compute_job<raft::resources const&, cuda::stream_ref, cuda::stream_ref>{synchronizer,
                                                                            nvtx_name}
  {
  }

 private:
  bool requeue_requested_ = false;
};

// For copies between pageable and pinned host memory. The workspace outlives the job.
template <typename DataT>
class data_staging_job : public cpu_job {
  friend class build_executor<DataT>;

 protected:
  data_staging_job(compute_job_synchronizer& synchronizer,
                   const char* nvtx_name,
                   build_workspace<DataT>& workspace)
    : cpu_job{synchronizer, nvtx_name}, workspace_{workspace}
  {
  }

  // Staging retains the input datatype, unlike the half-only compute jobs.
  using cpu_job::accept;
  virtual void accept(build_executor<DataT>&) {}

  build_workspace<DataT>& workspace_;
  // std::optional<std::variant<std::unique_ptr<cpu_job>, std::unique_ptr<gpu_job>>> next_job_;
};

// The queue must outlive all workers that reference it.
template <typename JobT>
class work_queue {
 public:
  work_queue()                                     = default;
  work_queue(const work_queue&)                    = delete;
  auto operator=(const work_queue&) -> work_queue& = delete;

  [[nodiscard]] auto pop_job() -> std::unique_ptr<JobT>
  {
    std::unique_lock<std::mutex> lock(work_queue_mtx_);
    work_queue_ready_.wait(lock, [this] { return closed_ || !work_queue_.empty(); });
    if (work_queue_.empty()) { return nullptr; }

    auto job = std::move(work_queue_.front());
    work_queue_.pop_front();
    return job;
  }

  void push_job(std::unique_ptr<JobT>&& job)
  {
    RAFT_EXPECTS(job != nullptr, "Cannot push a null job");
    {
      std::scoped_lock lock(work_queue_mtx_);
      RAFT_EXPECTS(!closed_, "Cannot push a job after the work queue is closed");
      work_queue_.push_back(std::move(job));
    }
    work_queue_ready_.notify_one();
  }

  void push_jobs(std::list<std::unique_ptr<JobT>>&& jobs)
  {
    {
      std::scoped_lock lock(work_queue_mtx_);
      RAFT_EXPECTS(!closed_, "Cannot push jobs after the work queue is closed");
      work_queue_.splice(work_queue_.end(), jobs);
    }
    work_queue_ready_.notify_all();
  }

  void close()
  {
    {
      std::scoped_lock lock(work_queue_mtx_);
      if (closed_) { return; }
      closed_ = true;
    }
    work_queue_ready_.notify_all();
  }

 private:
  std::list<std::unique_ptr<JobT>> work_queue_;
  std::mutex work_queue_mtx_;
  std::condition_variable work_queue_ready_;
  bool closed_{false};
};

class cpu_work_queue final : public work_queue<cpu_job> {};
template <typename DataT>
class data_staging_work_queue final : public work_queue<data_staging_job<DataT>> {};
class gpu_work_queue final : public work_queue<gpu_job> {};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
