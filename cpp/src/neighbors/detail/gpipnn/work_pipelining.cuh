/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../cuda_event.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <pthread.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <semaphore>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

inline std::mutex log_mutex;
inline std::atomic<std::size_t> next_compute_job_id{0};

template <typename... Args>
void log_message(std::string_view prefix, Args&&... args)
{
  std::lock_guard<std::mutex> lock(log_mutex);
  std::cout << std::dec << prefix;
  (std::cout << ... << std::forward<Args>(args));
  std::cout << std::endl;
}

class buffer_slot {
public:
  buffer_slot(const buffer_slot&) = delete;
  auto operator=(const buffer_slot&) -> buffer_slot& = delete;
  auto operator=(buffer_slot&&) noexcept -> buffer_slot& = delete;

  virtual ~buffer_slot() = default;

  [[nodiscard]] virtual auto data() noexcept -> void* = 0;
  [[nodiscard]] virtual auto size() const noexcept -> std::size_t = 0;
  [[nodiscard]] virtual auto to_string() const noexcept -> const char* = 0;

  [[nodiscard]] auto allocate(std::size_t reservation_size, std::size_t alignment) -> void*
  {
    const auto aligned_offset = (unallocated_offset_ + alignment - 1) & ~(alignment - 1);
    const auto buffer_size    = size();
    RAFT_EXPECTS(aligned_offset <= buffer_size &&
                   reservation_size <= buffer_size - aligned_offset,
                 "gpipnn: %s buffer slot is too small",
                 to_string());
    auto* result = static_cast<std::byte*>(data()) + aligned_offset;
    unallocated_offset_ = aligned_offset + reservation_size;
    return result;
  }

  void reset_allocations() noexcept { unallocated_offset_ = 0; }

protected:
  buffer_slot() = default;
  buffer_slot(buffer_slot&&) noexcept = default;

private:
  std::size_t unallocated_offset_{0};
};

// A buffer slot or call to get_slot outliving the cpu buffer is undefined behavior
template <bool Pinned>
class cpu_buffer {
public:
  class cpu_buffer_slot final : public buffer_slot {
    friend class cpu_buffer;

  public:
    cpu_buffer_slot(const cpu_buffer_slot&) = delete;
    auto operator=(const cpu_buffer_slot&) -> cpu_buffer_slot& = delete;

    cpu_buffer_slot(cpu_buffer_slot&& other) noexcept
      : buffer_slot{std::move(other)},
        cpu_buffer_(other.cpu_buffer_),
        data_(std::move(other.data_)),
        size_(other.size_),
        leased_(std::exchange(other.leased_, false))
    {
    }
    auto operator=(cpu_buffer_slot&&) -> cpu_buffer_slot& = delete;

    ~cpu_buffer_slot() override
    {
      if (!leased_) { return; }
      leased_ = false;
      {
        std::lock_guard<std::mutex> lock(cpu_buffer_->buffer_mtx_);
        cpu_buffer_->available_slots_.push_back(std::move(*this));
      }
      cpu_buffer_->num_available_slots_.release();
    }

    [[nodiscard]] auto data() noexcept -> void* override
    {
      return data_.get();
    }

    [[nodiscard]] auto size() const noexcept -> std::size_t override
    {
      return size_;
    }

    [[nodiscard]] auto to_string() const noexcept -> const char* override
    {
      return Pinned ? "pinned CPU" : "pageable CPU";
    }

  private:
    struct data_deleter {
      rmm::mr::pinned_host_memory_resource* memory_resource;
      std::size_t size;

      void operator()(uint8_t* data) const noexcept
      {
        if constexpr (Pinned) {
          memory_resource->deallocate_sync(data, size);
        } else {
          delete[] data;
        }
      }
    };

    explicit cpu_buffer_slot(cpu_buffer* buffer, std::size_t buffer_size)
      : cpu_buffer_(buffer),
        data_{nullptr,
              data_deleter{
                .memory_resource = Pinned ? &buffer->pinned_memory_resource_ : nullptr,
                .size            = buffer_size}},
        size_(buffer_size)
    {
      if constexpr (Pinned) {
        data_.reset(static_cast<uint8_t*>(
          buffer->pinned_memory_resource_.allocate_sync(buffer_size)));
      } else {
        data_.reset(new uint8_t[buffer_size]);
      }
    }

    cpu_buffer* const cpu_buffer_;
    std::unique_ptr<uint8_t[], data_deleter> data_;
    const std::size_t size_;
    bool leased_{false};
  };

  explicit cpu_buffer(const std::ptrdiff_t num_slots, const std::size_t buffer_size)
    : num_available_slots_{validate_num_slots(num_slots)}
  {
    RAFT_EXPECTS(buffer_size > 0, "cpu_buffer slot size must be at least one byte");
    available_slots_.reserve(static_cast<std::size_t>(num_slots));
    for (std::ptrdiff_t slot = 0; slot < num_slots; ++slot) {
      available_slots_.push_back(cpu_buffer_slot{this, buffer_size});
    }
  }

  [[nodiscard]] auto get_slot() -> cpu_buffer_slot
  {
    num_available_slots_.acquire();
    std::lock_guard<std::mutex> lock(buffer_mtx_);
    auto slot = std::move(available_slots_.back());
    available_slots_.pop_back();
    slot.reset_allocations();
    slot.leased_ = true;
    return slot;
  }

private:
  static auto validate_num_slots(std::ptrdiff_t num_slots) -> std::ptrdiff_t
  {
    RAFT_EXPECTS(num_slots > 0, "cpu_buffer requires at least one slot");
    RAFT_EXPECTS(num_slots <= std::counting_semaphore<>::max(),
                 "cpu_buffer slot count exceeds the semaphore maximum");
    return num_slots;
  }

  rmm::mr::pinned_host_memory_resource pinned_memory_resource_;
  std::vector<cpu_buffer_slot> available_slots_;
  std::counting_semaphore<> num_available_slots_;  // threads wait till a slot is available
  std::mutex buffer_mtx_;  // mutex to assign distinct slots to requesting threads
};

using pageable_buffer = cpu_buffer<false>;
using pinned_buffer   = cpu_buffer<true>;

template <typename... Args>
class compute_job;

// must outlive all jobs that reference it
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

// queue must outlive all workers
template <typename JobT>
class work_queue {
public:
  [[nodiscard]] auto pop_job() -> std::unique_ptr<JobT>
  {
    std::unique_lock<std::mutex> lock(work_queue_mtx_);
    work_queue_ready_.wait(lock, [this] { return closed_ || !work_queue_.empty(); });
    if (work_queue_.empty()) {
      // queue must be closed and all remaining jobs were processed already
      return nullptr;
    }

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

using cpu_work_queue = work_queue<cpu_job>;
using gpu_work_queue = work_queue<gpu_job>;

class gpipnn_host_manager {
public:
  gpipnn_host_manager(std::ptrdiff_t num_workers, cpu_work_queue& cpu_work_queue)
    : num_workers_{validate_num_workers(num_workers)},
      cpu_work_queue_{cpu_work_queue},
      workers_(num_workers_),
      worker_contexts_(num_workers_)
  {
    for (std::size_t worker_id = 0; worker_id < num_workers_; ++worker_id) {
      worker_contexts_[worker_id] =
        worker_context{.manager = this, .worker_id = worker_id};
    }

    const int result = pthread_create(
      &manager_thread_, nullptr, &gpipnn_host_manager::manager_start_routine, this);
    if (result != 0) {
      std::cerr << "pthread_create failed for gpipnn_host_manager thread with error " << result
                << std::endl;
      std::terminate();
    }
  }

  gpipnn_host_manager(const gpipnn_host_manager&) = delete;
  auto operator=(const gpipnn_host_manager&) -> gpipnn_host_manager& = delete;
  gpipnn_host_manager(gpipnn_host_manager&&) = delete;
  auto operator=(gpipnn_host_manager&&) -> gpipnn_host_manager& = delete;

  ~gpipnn_host_manager() noexcept
  {
    cpu_work_queue_.close();

    const int result = pthread_join(manager_thread_, nullptr);
    if (result != 0) {
      std::cerr << "Failed to join gpipnn_host_manager thread with error " << result << std::endl;
      std::terminate();
    }
  }

  void push_job(std::unique_ptr<cpu_job> job)
  {
    cpu_work_queue_.push_job(std::move(job));
  }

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

  static auto manager_start_routine(void* argument) noexcept -> void*
  {
    static_cast<gpipnn_host_manager*>(argument)->run_manager();
    return nullptr;
  }

  void run_manager() noexcept
  {
    for (std::size_t worker = 0; worker < num_workers_; ++worker) {
      const int result = pthread_create(&workers_[worker],
                                        nullptr,
                                        &gpipnn_host_manager::worker_start_routine,
                                        &worker_contexts_[worker]);
      if (result != 0) {
        std::cerr << "CPU worker creation failed with error " << result << std::endl;
        std::terminate();
      }
    }
    for (std::size_t worker = 0; worker < num_workers_; ++worker) {
      const int result = pthread_join(workers_[worker], nullptr);
      if (result != 0) {
        std::cerr << "CPU worker join failed with error " << result << std::endl;
        std::terminate();
      }
    }
    workers_.clear();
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
  cpu_work_queue& cpu_work_queue_;
  pthread_t manager_thread_{};
  std::vector<pthread_t> workers_;
  std::vector<worker_context> worker_contexts_;
};

// device memory buffer for single GPU worker (max pipelined cuda streams is effectively number of
// slots)
class gpu_buffer {
public:
  class gpu_buffer_slot final : public buffer_slot {
    friend class gpu_buffer;

  public:
    gpu_buffer_slot(const gpu_buffer_slot&) = delete;
    auto operator=(const gpu_buffer_slot&) -> gpu_buffer_slot& = delete;
    gpu_buffer_slot(gpu_buffer_slot&& other) noexcept
      : buffer_slot{std::move(other)},
        data_{std::move(other.data_)},
        event_{std::move(other.event_)}
    {
    }
    auto operator=(gpu_buffer_slot&&) noexcept -> gpu_buffer_slot& = delete;

    ~gpu_buffer_slot() override = default;

    [[nodiscard]] auto data() noexcept -> void* override { return data_.data(); }
    [[nodiscard]] auto size() const noexcept -> std::size_t override { return data_.size(); }
    [[nodiscard]] auto to_string() const noexcept -> const char* override { return "GPU"; }

    void event_record(cuda::stream_ref stream)
    {
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), stream.get()));
    }

  private:
    gpu_buffer_slot(std::size_t buffer_size, cuda::stream_ref allocation_stream)
      : data_{buffer_size, allocation_stream}
    {
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), allocation_stream.get()));
    }

    rmm::device_buffer data_;
    cuda_event event_;
  };

  gpu_buffer(const std::ptrdiff_t num_slots,
             const std::size_t buffer_size,
             cuda::stream_ref allocation_stream)
  {
    RAFT_EXPECTS(num_slots > 0, "gpu_buffer requires at least one slot");
    slots_.reserve(static_cast<std::size_t>(num_slots));
    for (std::ptrdiff_t slot = 0; slot < num_slots; ++slot) {
      slots_.push_back(gpu_buffer_slot{buffer_size, allocation_stream});
    }
  }

  ~gpu_buffer()
  {
    for (const auto& slot : slots_) {
      RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(slot.event_.value()));
    }
  }

  [[nodiscard]] auto get_slot() -> gpu_buffer_slot&
  {
    auto& slot = slots_[curr_slot_];
    RAFT_CUDA_TRY(
      cudaEventSynchronize(slot.event_.value()));  // synchronizes allocation on first call, and the preceding jobs on following calls
    slot.reset_allocations();
    curr_slot_ = (curr_slot_ + 1) % slots_.size();
    return slot;
  }

private:
  std::vector<gpu_buffer_slot> slots_;
  std::size_t curr_slot_{0};  // The current slot that is staged for return in get_slot()
};

class gpipnn_dev_manager {
public:
  gpipnn_dev_manager(raft::resources const& res, gpu_work_queue& gpu_work_queue)
    : res_{res}, gpu_work_queue_{gpu_work_queue}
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

private:
  class gpu_worker {
  public:
    gpu_worker(gpu_work_queue& gpu_work_queue,
               cuda::stream_ref h2d_stream,
               cuda::stream_ref d2h_stream)
      : gpu_work_queue_{gpu_work_queue},
        h2d_stream_{h2d_stream},
        d2h_stream_{d2h_stream}
    {
    }

    void run_worker(raft::resources const& res)
    {
      constexpr std::string_view kLogPrefix = "GPU Worker: ";
      while (true) {
        auto job = gpu_work_queue_.pop_job();
        if (job == nullptr) {
          log_message(kLogPrefix, "Exiting after queue close");
          return;
        }
        job->execute(res, h2d_stream_, d2h_stream_, kLogPrefix);
      }
    }

  private:
    gpu_work_queue& gpu_work_queue_;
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
        manager.gpu_work_queue_, manager.h2d_stream_, manager.d2h_stream_};
      worker.run_worker(manager.res_);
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
  gpu_work_queue& gpu_work_queue_;
  cudaStream_t h2d_stream_handle_{nullptr};
  cudaStream_t d2h_stream_handle_{nullptr};
  cuda::stream_ref h2d_stream_{cudaStream_t{nullptr}};
  cuda::stream_ref d2h_stream_{cudaStream_t{nullptr}};
  pthread_t gpu_worker_{};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
