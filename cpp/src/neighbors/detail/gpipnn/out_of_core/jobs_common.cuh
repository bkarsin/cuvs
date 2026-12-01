/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "buffers.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <string_view>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

inline std::atomic<std::size_t> next_compute_job_id{0};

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
    std::lock_guard<std::mutex> lock(mutex_);
    ++num_outstanding_jobs_;
  }

  void record_end()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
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
public:
  compute_job(const compute_job&) = delete;
  auto operator=(const compute_job&) -> compute_job& = delete;
  compute_job(compute_job&&) = delete;
  auto operator=(compute_job&&) -> compute_job& = delete;

  virtual ~compute_job() { synchronizer_.record_end(); }

  [[nodiscard]] auto id() const noexcept -> std::size_t { return id_; }

  void execute(Args... args) noexcept
  {
    try {
      execute_impl(std::forward<Args>(args)...);
    } catch (const std::exception& error) {
      std::cerr << "Compute job failed: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "Compute job failed with an unknown exception" << std::endl;
      std::terminate();
    }
  }

protected:
  explicit compute_job(compute_job_synchronizer& synchronizer)
    : synchronizer_{synchronizer},
      id_{next_compute_job_id.fetch_add(1, std::memory_order_relaxed)}
  {
    synchronizer_.record_start();
  }

  virtual void execute_impl(Args... args) = 0;

  compute_job_synchronizer& synchronizer_;
  const std::size_t id_;
};

class cpu_job : public compute_job<std::string_view> {
protected:
  explicit cpu_job(compute_job_synchronizer& synchronizer)
    : compute_job<std::string_view>{synchronizer}
  {
  }
};

// Every asynchronous GPU job must either synchronize itself or create a child job that waits on its
// completion event.
class gpu_job
  : public compute_job<raft::resources const&,
                       cuda::stream_ref,
                       cuda::stream_ref,
                       std::string_view> {
protected:
  explicit gpu_job(compute_job_synchronizer& synchronizer)
    : compute_job<raft::resources const&,
                  cuda::stream_ref,
                  cuda::stream_ref,
                  std::string_view>{synchronizer}
  {
  }
};

// The queue must outlive all workers that reference it.
template <typename JobT>
class work_queue {
public:
  work_queue() = default;
  work_queue(const work_queue&) = delete;
  auto operator=(const work_queue&) -> work_queue& = delete;

  [[nodiscard]] auto pop_job() -> std::unique_ptr<JobT>
  {
    std::unique_lock<std::mutex> lock(work_queue_mtx_);
    work_queue_ready_.wait(lock, [this] { return closed_ || !work_queue_.empty(); });
    if (work_queue_.empty()) { return nullptr; }

    auto job = std::move(work_queue_.front());
    work_queue_.pop();
    return job;
  }

  void push_job(std::unique_ptr<JobT> job)
  {
    RAFT_EXPECTS(job != nullptr, "Cannot push a null job");
    {
      std::lock_guard<std::mutex> lock(work_queue_mtx_);
      RAFT_EXPECTS(!closed_, "Cannot push a job after the work queue is closed");
      work_queue_.push(std::move(job));
    }
    work_queue_ready_.notify_one();
  }

  void close()
  {
    {
      std::lock_guard<std::mutex> lock(work_queue_mtx_);
      if (closed_) { return; }
      closed_ = true;
    }
    work_queue_ready_.notify_all();
  }

private:
  std::queue<std::unique_ptr<JobT>> work_queue_;
  std::mutex work_queue_mtx_;
  std::condition_variable work_queue_ready_;
  bool closed_{false};
};

class cpu_work_queue final : public work_queue<cpu_job> {};
class gpu_work_queue final : public work_queue<gpu_job> {};

class test_cpu_job final : public cpu_job {
public:
  test_cpu_job(compute_job_synchronizer& synchronizer,
               std::size_t dependency_id,
               pageable_buffer::cpu_buffer_slot pageable_buffer_slot,
               pinned_buffer::cpu_buffer_slot pinned_buffer_slot,
               cuda_event dependency_event)
    : cpu_job{synchronizer},
      dependency_id_{dependency_id},
      pageable_buffer_slot_{std::move(pageable_buffer_slot)},
      pinned_buffer_slot_{std::move(pinned_buffer_slot)},
      dependency_event_{std::move(dependency_event)}
  {
  }

private:
  void execute_impl(std::string_view log_prefix) override
  {
    RAFT_CUDA_TRY(cudaEventSynchronize(dependency_event_.value()));
    log_message(log_prefix,
                "Executing test CPU job ",
                id_,
                " after dependency ",
                dependency_id_,
                " with pageable buffer ",
                pageable_buffer_slot_.data(),
                " and pinned buffer ",
                pinned_buffer_slot_.data());
  }

  std::size_t dependency_id_;
  pageable_buffer::cpu_buffer_slot pageable_buffer_slot_;
  pinned_buffer::cpu_buffer_slot pinned_buffer_slot_;
  cuda_event dependency_event_;
};

class test_gpu_job final : public gpu_job {
public:
  test_gpu_job(compute_job_synchronizer& synchronizer,
               gpu_buffer& gpu_buffer,
               pageable_buffer& pageable_buffer,
               pinned_buffer& pinned_buffer,
               cpu_work_queue& cpu_work_queue)
    : gpu_job{synchronizer},
      gpu_buffer_{gpu_buffer},
      pageable_buffer_{pageable_buffer},
      pinned_buffer_{pinned_buffer},
      cpu_work_queue_{cpu_work_queue}
  {
  }

private:
  void execute_impl(raft::resources const&,
                    cuda::stream_ref h2d_copy_stream,
                    cuda::stream_ref d2h_copy_stream,
                    std::string_view log_prefix) override
  {
    auto cpu_buffer_slot    = pageable_buffer_.get_slot();
    auto pinned_buffer_slot = pinned_buffer_.get_slot();
    auto& gpu_buffer_slot   = gpu_buffer_.get_slot(h2d_copy_stream);

    log_message(log_prefix,
                "Executing test GPU job ",
                id_,
                " with GPU buffer ",
                gpu_buffer_slot.data(),
                " and CPU buffer ",
                cpu_buffer_slot.data(),
                " and pinned buffer ",
                pinned_buffer_slot.data());
    cuda_event completion_event;
    RAFT_CUDA_TRY(cudaEventRecord(completion_event.value(), d2h_copy_stream.get()));
    gpu_buffer_slot.event_record(d2h_copy_stream);
    cpu_work_queue_.push_job(std::make_unique<test_cpu_job>(synchronizer_,
                                                           id_,
                                                           std::move(cpu_buffer_slot),
                                                           std::move(pinned_buffer_slot),
                                                           std::move(completion_event)));
  }

  gpu_buffer& gpu_buffer_;
  pageable_buffer& pageable_buffer_;
  pinned_buffer& pinned_buffer_;
  cpu_work_queue& cpu_work_queue_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
