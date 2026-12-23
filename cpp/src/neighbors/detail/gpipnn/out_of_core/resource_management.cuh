/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../cuda_event.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

inline std::mutex log_mutex;

template <typename... Args>
void log_message(Args&&... args)
{
  std::scoped_lock lock(log_mutex);
  std::cout << std::dec;
  (std::cout << ... << std::forward<Args>(args));
  std::cout << std::endl;
}

class resource_lease {
  struct lease_state {
    struct pending_free {
      void* ptr;
      std::size_t bytes;
      std::size_t alignment;
    };

    lease_state(rmm::device_async_resource_ref upstream,
                std::shared_ptr<std::counting_semaphore<>> notifier,
                cuda::stream_ref reclaim_stream)
      : upstream{upstream}, notifier{std::move(notifier)}, reclaim_stream{reclaim_stream}
    {
    }

    void allocation_started() noexcept { outstanding.fetch_add(1); }

    void allocation_returned() noexcept
    {
      if (outstanding.fetch_sub(1) == 1) { try_release(); }
    }

    void defer_deallocation(void* ptr, std::size_t bytes, std::size_t alignment) noexcept
    {
      {
        // GPU-job temporaries and CPU-finalizer buffers can be destroyed concurrently.
        std::scoped_lock lock(mutex);
        pending.push_back({ptr, bytes, alignment});
      }
      allocation_returned();
    }

    void close(std::shared_ptr<void> resource, std::shared_ptr<lease_state> self) noexcept
    {
      // The caller must finish all GPU and CPU accesses before closing this lease.
      // The finalizer runs after D2H completion; outstanding also accounts for temporaries
      // whose destructors may still be running on the GPU submission thread.
      resource_keepalive = std::move(resource);
      completion_keepalive = std::move(self);
      closing.store(true);
      try_release();
    }

    void try_release() noexcept
    {
      if (closing.load() && outstanding.load() == 0 && !reclaim_submitted.exchange(true)) {
        if (pending.empty()) {
          resource_keepalive.reset();
          notifier->release();
          completion_keepalive.reset();
          return;
        }
        for (auto const& allocation : pending) {
          upstream.deallocate(
            reclaim_stream, allocation.ptr, allocation.bytes, allocation.alignment);
        }
        pending.clear();
        const auto status =
          cudaLaunchHostFunc(reclaim_stream.get(), complete_reclamation, this);
        if (status != cudaSuccess) {
          std::cerr << "Failed to enqueue pinned lease reclamation callback: "
                    << cudaGetErrorString(status) << std::endl;
          std::terminate();
        }
      }
    }

    static void complete_reclamation(void* data) noexcept
    {
      auto* raw_state = static_cast<lease_state*>(data);
      auto state = std::move(raw_state->completion_keepalive);
      state->resource_keepalive.reset();
      state->notifier->release();
    }

    rmm::device_async_resource_ref upstream;
    std::shared_ptr<std::counting_semaphore<>> notifier;
    cuda::stream_ref reclaim_stream;
    std::mutex mutex;
    std::vector<pending_free> pending;
    std::shared_ptr<void> resource_keepalive;
    std::shared_ptr<lease_state> completion_keepalive;
    // Counts buffers that have not yet registered a free, rather than completed CUDA frees.
    std::atomic<std::size_t> outstanding{0};
    std::atomic<bool> closing{false};
    std::atomic<bool> reclaim_submitted{false};
  };

  class leased_resource {
   public:
    leased_resource(rmm::device_async_resource_ref upstream, std::shared_ptr<lease_state> state)
      : upstream_{upstream}, state_{std::move(state)}
    {
    }

    [[nodiscard]] auto allocate(
      cuda::stream_ref stream,
      std::size_t bytes,
      std::size_t alignment = alignof(std::max_align_t)) -> void*
    {
      auto* ptr = upstream_.allocate(stream, bytes, alignment);
      state_->allocation_started();
      return ptr;
    }

    void deallocate(cuda::stream_ref,
                    void* ptr,
                    std::size_t bytes,
                    std::size_t alignment = alignof(std::max_align_t)) noexcept
    {
      auto state = state_;
      state->defer_deallocation(ptr, bytes, alignment);
    }

    [[nodiscard]] auto allocate_sync(
      std::size_t bytes, std::size_t alignment = alignof(std::max_align_t)) -> void*
    {
      const auto stream = cuda::stream_ref{cudaStream_t{cudaStreamDefault}};
      auto* ptr         = allocate(stream, bytes, alignment);
      RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));
      return ptr;
    }

    void deallocate_sync(
      void* ptr,
      std::size_t bytes,
      std::size_t alignment = alignof(std::max_align_t)) noexcept
    {
      auto state = state_;
      upstream_.deallocate_sync(ptr, bytes, alignment);
      state->allocation_returned();
    }

    [[nodiscard]] auto operator==(const leased_resource& other) const noexcept -> bool
    {
      return this == &other;
    }

    [[nodiscard]] auto operator!=(const leased_resource& other) const noexcept -> bool
    {
      return !(*this == other);
    }

    RMM_CONSTEXPR_FRIEND void get_property(const leased_resource&,
                                           cuda::mr::device_accessible) noexcept
    {
    }

   private:
    rmm::device_async_resource_ref upstream_;
    std::shared_ptr<lease_state> state_;
  };

  static_assert(cuda::mr::resource_with<leased_resource, cuda::mr::device_accessible>);

 public:
  resource_lease(rmm::device_async_resource_ref resource,
                 std::shared_ptr<std::counting_semaphore<>> notifier,
                 cuda::stream_ref reclaim_stream)
    : state_{std::make_shared<lease_state>(resource, std::move(notifier), reclaim_stream)},
      resource_{std::make_shared<leased_resource>(resource, state_)}
  {
    RAFT_EXPECTS(state_->notifier != nullptr, "Cannot acquire a null resource notifier");
    state_->notifier->acquire();
  }

  resource_lease(const resource_lease&)                    = delete;
  auto operator=(const resource_lease&) -> resource_lease& = delete;

  resource_lease(resource_lease&& other) noexcept
    : state_{std::move(other.state_)}, resource_{std::move(other.resource_)}
  {
  }
  auto operator=(resource_lease&&) -> resource_lease& = delete;

  ~resource_lease() { release(); }

  void release() noexcept
  {
    if (state_ != nullptr) {
      state_->close(std::move(resource_), state_);
      state_.reset();
    }
  }

  [[nodiscard]] auto get() const noexcept -> rmm::device_async_resource_ref { return *resource_; }

 private:
  std::shared_ptr<lease_state> state_;
  std::shared_ptr<leased_resource> resource_;
};

// Only for CUDA 13
class pinned_pool {
  struct pool_handle {
    cudaMemPool_t value{};

    pool_handle()
    try {
      cudaMemPoolProps props{};
      props.allocType     = cudaMemAllocationTypePinned;
      props.location.type = cudaMemLocationTypeHost;

      RAFT_CUDA_TRY(cudaMemPoolCreate(&value, &props));
      uint64_t threshold = std::numeric_limits<uint64_t>::max();
      RAFT_CUDA_TRY(cudaMemPoolSetAttribute(value, cudaMemPoolAttrReleaseThreshold, &threshold));
    } catch (const std::exception& error) {
      std::cerr << "Pinned memory pool handle setup failed: " << error.what() << std::endl;
      std::terminate();
    } catch (...) {
      std::cerr << "Pinned memory pool handle setup failed with an unknown exception" << std::endl;
      std::terminate();
    }

    ~pool_handle() noexcept { (void)cudaMemPoolDestroy(value); }

    pool_handle(pool_handle const&)                    = delete;
    auto operator=(pool_handle const&) -> pool_handle& = delete;
  };

 public:
  explicit pinned_pool(std::ptrdiff_t max_resources_in_flight)
  try
    : mr_{pool_.value},
      allocation_stream_{rmm::cuda_stream::flags::non_blocking},
      reclaim_stream_{rmm::cuda_stream::flags::non_blocking},
      notifier_{std::make_shared<std::counting_semaphore<>>(
        validate_max_resources_in_flight(max_resources_in_flight))} {
    // Make the host pool accessible to the current GPU.
    int device;
    RAFT_CUDA_TRY(cudaGetDevice(&device));

    cudaMemAccessDesc access{};
    access.location.type = cudaMemLocationTypeDevice;
    access.location.id   = device;
    access.flags         = cudaMemAccessFlagsProtReadWrite;

    RAFT_CUDA_TRY(cudaMemPoolSetAccess(pool_.value, &access, 1));

    // Make sure the pool starts with some memory to avoid stalling initial jobs.
    constexpr std::size_t kInitialPoolSize = std::size_t{128} << 20;
    void* warmup_allocation{};
    RAFT_CUDA_TRY(
      cudaMallocFromPoolAsync(&warmup_allocation, kInitialPoolSize, pool_.value, nullptr));
    RAFT_CUDA_TRY(cudaFreeAsync(warmup_allocation, nullptr));
    RAFT_CUDA_TRY(cudaStreamSynchronize(nullptr));
  } catch (const std::exception& error) {
    std::cerr << "Pinned memory pool setup failed: " << error.what() << std::endl;
    std::terminate();
  } catch (...) {
    std::cerr << "Pinned memory pool setup failed with an unknown exception" << std::endl;
    std::terminate();
  }

  pinned_pool(pinned_pool const&)                    = delete;
  auto operator=(pinned_pool const&) -> pinned_pool& = delete;

  ~pinned_pool()
  {
    // Finish frees and permit-release callbacks before destroying the persistent CUDA pool.
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(reclaim_stream_.value()));
  }

  [[nodiscard]] auto to_string() const noexcept -> const char* { return "pinned CPU"; }

  [[nodiscard]] auto resource() -> resource_lease
  {
    return resource_lease{mr_, notifier_, cuda::stream_ref{reclaim_stream_.value()}};
  }

  // CPU writers wait for their pinned allocations on this stream, which never carries
  // H2D copies or waits on GPU compute.
  [[nodiscard]] auto allocation_stream() const noexcept -> cuda::stream_ref
  {
    return cuda::stream_ref{allocation_stream_.value()};
  }

 private:
  static auto validate_max_resources_in_flight(std::ptrdiff_t max_resources_in_flight)
    -> std::ptrdiff_t
  {
    RAFT_EXPECTS(max_resources_in_flight > 0, "max_resources_in_flight must be at least 1");
    RAFT_EXPECTS(max_resources_in_flight <= std::counting_semaphore<>::max(),
                 "max_resources_in_flight exceeds the semaphore maximum");
    return max_resources_in_flight;
  }

  pool_handle pool_;
  rmm::mr::cuda_async_view_memory_resource mr_;
  rmm::cuda_stream allocation_stream_;
  rmm::cuda_stream reclaim_stream_;
  std::shared_ptr<std::counting_semaphore<>> notifier_;
};

// Keep warmed pinned allocations with the RAFT handle across builds. Cache each lease limit
// separately so changing build parameters does not change a pool used by an outstanding job.
class pinned_pool_cache {
 public:
  auto get(std::ptrdiff_t max_resources_in_flight) -> pinned_pool&
  {
    std::scoped_lock lock(mutex_);
    auto& pool = pools_[max_resources_in_flight];
    if (!pool) { pool = std::make_unique<pinned_pool>(max_resources_in_flight); }
    return *pool;
  }

 private:
  std::mutex mutex_;
  std::map<std::ptrdiff_t, std::unique_ptr<pinned_pool>> pools_;
};

inline auto get_pinned_pool(raft::resources const& res, std::ptrdiff_t max_resources_in_flight)
  -> pinned_pool&
{
  return raft::resource::get_custom_resource<pinned_pool_cache>(res)->get(max_resources_in_flight);
}

class gpu_buffer {
 public:
  class gpu_buffer_slot {
   public:
    gpu_buffer_slot(const gpu_buffer_slot&)                    = delete;
    auto operator=(const gpu_buffer_slot&) -> gpu_buffer_slot& = delete;

    gpu_buffer_slot(gpu_buffer_slot&& other) noexcept
      : pool_{std::move(other.pool_)},
        upload_pool_{std::move(other.upload_pool_)},
        event_{std::move(other.event_)}
    {
    }
    auto operator=(gpu_buffer_slot&&) -> gpu_buffer_slot& = delete;

    [[nodiscard]] auto get() noexcept -> rmm::device_async_resource_ref { return pool_; }

    [[nodiscard]] auto get_upload_resource() noexcept -> rmm::device_async_resource_ref
    {
      return *upload_pool_;
    }

    void event_record(cuda::stream_ref stream)
    {
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), stream.get()));
    }

   private:
    friend class gpu_buffer;

    gpu_buffer_slot(raft::resources const& res, std::size_t upload_bytes)
      : pool_{cuda::mr::any_resource<cuda::mr::device_accessible>{
                raft::resource::get_workspace_resource_ref(res)},
              kInitialPoolSize}
    {
      if (upload_bytes != 0) {
        // This pool reserves one chunk up front and only uses the upload stream. Otherwise the
        // allocator can make an upload wait on a free from an unrelated compute submission.
        upload_pool_.emplace(
          cuda::mr::any_resource<cuda::mr::device_accessible>{
            raft::resource::get_workspace_resource_ref(res)},
          upload_bytes);
      }
      auto stream = raft::resource::get_cuda_stream(res);
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), stream.get()));
    }

    static constexpr std::size_t kInitialPoolSize = std::size_t{128} << 20;

    rmm::mr::pool_memory_resource pool_;
    std::optional<rmm::mr::pool_memory_resource> upload_pool_;
    cuda_event event_;
  };

  gpu_buffer(const gpu_buffer&)                    = delete;
  auto operator=(const gpu_buffer&) -> gpu_buffer& = delete;

  gpu_buffer(std::ptrdiff_t num_slots, raft::resources const& res, std::size_t upload_bytes = 0)
  {
    const auto slot_count = validate_num_slots(num_slots);
    slots_.reserve(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) {
      slots_.push_back(gpu_buffer_slot{res, upload_bytes});
    }
  }

  ~gpu_buffer()
  {
    for (auto& slot : slots_) {
      RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(slot.event_.value()));
    }
  }

  [[nodiscard]] auto get_slot(cuda::stream_ref stream) -> gpu_buffer_slot&
  {
    auto& slot = get_slot(stream, next_slot_);
    next_slot_ = (next_slot_ + 1) % slots_.size();
    return slot;
  }

  // The host pipeline assigns a ready chunk a slot after its previous carve and writeback finish.
  [[nodiscard]] auto get_slot(cuda::stream_ref stream, std::size_t lane) -> gpu_buffer_slot&
  {
    auto& slot = slots_.at(lane);
    RAFT_CUDA_TRY(cudaStreamWaitEvent(stream.get(), slot.event_.value(), cudaEventWaitDefault));
    return slot;
  }

 private:
  static auto validate_num_slots(std::ptrdiff_t num_slots) -> std::size_t
  {
    RAFT_EXPECTS(num_slots > 0, "gpu_buffer requires at least one slot");
    return static_cast<std::size_t>(num_slots);
  }

  std::vector<gpu_buffer_slot> slots_;
  std::size_t next_slot_{0};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
