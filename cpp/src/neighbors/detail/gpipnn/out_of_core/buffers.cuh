/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../cuda_event.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/pinned_memory_resource.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/resource_ref.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>  

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

inline std::mutex log_mutex;

template <typename... Args>
void log_message(std::string_view prefix, Args&&... args)
{
  std::scoped_lock lock(log_mutex);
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

  [[nodiscard]] virtual auto to_string() const noexcept -> const char* = 0;

protected:
  buffer_slot() = default;
  buffer_slot(buffer_slot&&) noexcept = default;
};

// TODO(sdickman) clean this up mayybe via some nice header includes
template<typename Slot>
class cpu_buffer_slot;

class pageable_slot;
class pinned_slot;

// A buffer slot or call to get_slot outliving the cpu buffer is undefined behavior.
template<typename Slot>
class cpu_buffer {
friend class cpu_buffer_slot<Slot>;

public:
  cpu_buffer(const cpu_buffer&) = delete;
  auto operator=(const cpu_buffer&) -> cpu_buffer& = delete;

  explicit cpu_buffer(const std::ptrdiff_t num_slots, std::size_t buffer_size)
    requires(std::is_same_v<Slot, pageable_slot>)
    : num_available_slots_{validate_num_slots(num_slots)}
  {
    RAFT_EXPECTS(buffer_size > 0, "cpu_buffer slot size must be at least one byte");
    available_slots_.reserve(static_cast<std::size_t>(num_slots));
    for (std::ptrdiff_t slot = 0; slot < num_slots; ++slot) {
      available_slots_.push_back(Slot{this, buffer_size});
    }
  }
  
  explicit cpu_buffer(const std::ptrdiff_t num_slots, raft::resources const& res)
  requires(std::is_same_v<Slot, pinned_slot>)
    : num_available_slots_{validate_num_slots(num_slots)}
  {
    available_slots_.reserve(static_cast<std::size_t>(num_slots));
    for (std::ptrdiff_t slot = 0; slot < num_slots; ++slot) {
      available_slots_.push_back(Slot{this, res});
    }
  }

  [[nodiscard]] auto get_slot() -> Slot
  {
    num_available_slots_.acquire();
    std::scoped_lock lock(buffer_mtx_);
    auto slot = std::move(available_slots_.back());
    available_slots_.pop_back();
    slot.reset_allocations();
    slot.leased_ = true;
    return slot;
  }

protected:
  static auto validate_num_slots(std::ptrdiff_t num_slots) -> std::ptrdiff_t
  {
    RAFT_EXPECTS(num_slots > 0, "cpu_buffer requires at least one slot");
    RAFT_EXPECTS(num_slots <= std::counting_semaphore<>::max(),
                 "cpu_buffer slot count exceeds the semaphore maximum");
    return num_slots;
  }

  rmm::mr::pinned_host_memory_resource pinned_memory_resource_;
  std::vector<Slot> available_slots_;
  std::counting_semaphore<> num_available_slots_;
  std::mutex buffer_mtx_;
};

template<typename Derived>
class cpu_buffer_slot : public buffer_slot {
  friend class cpu_buffer<Derived>;

public:
  cpu_buffer_slot(const cpu_buffer_slot&) = delete;
  auto operator=(const cpu_buffer_slot&) -> cpu_buffer_slot& = delete;

  cpu_buffer_slot(cpu_buffer_slot&& other) noexcept
    : buffer_slot{std::move(other)},
      cpu_buffer_(other.cpu_buffer_),
      leased_(std::exchange(other.leased_, false))
  {
  }
  auto operator=(cpu_buffer_slot&&) -> cpu_buffer_slot& = delete;

  virtual void reset_allocations() noexcept {}; // TODO(sdickman): default does nothing, make cleaner

protected:
  void return_to_buffer(Derived&& slot) noexcept
  {
    if (!leased_) return;
    leased_ = false;
    {
      std::scoped_lock lock(cpu_buffer_->buffer_mtx_);
      cpu_buffer_->available_slots_.push_back(std::move(slot));
    }
    cpu_buffer_->num_available_slots_.release();
  }

  explicit cpu_buffer_slot(cpu_buffer<Derived>* buffer)
    : cpu_buffer_(buffer)
  {
  }

  cpu_buffer<Derived>* const cpu_buffer_;
  bool leased_{false};
};

// Only for CUDA 13
// TODO(sdickman): add error handling
struct pinned_pool {
  cudaMemPool_t handle{};

  pinned_pool()
  {
    cudaMemPoolProps props{};
    props.allocType     = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeHost;

    cudaMemPoolCreate(&handle, &props);
    uint64_t threshold = std::numeric_limits<uint64_t>::max(); // Retains memory to avoid freeing
    cudaMemPoolSetAttribute(handle, cudaMemPoolAttrReleaseThreshold, &threshold);
  }

  ~pinned_pool() noexcept
  {
    (void)cudaMemPoolDestroy(handle);
  }

  pinned_pool(pinned_pool const&) = delete;
  auto operator=(pinned_pool const&) -> pinned_pool& = delete;
};

// Store both the pool owner and its RMM adapter in raft::resources.
struct pinned_vector_resource {
  pinned_pool pool;
  rmm::mr::cuda_async_view_memory_resource mr{pool.handle};

  pinned_vector_resource()
  {
    // Make the host pool accessible to the current GPU.
    int device;
    cudaGetDevice(&device);

    cudaMemAccessDesc access{};
    access.location.type = cudaMemLocationTypeDevice;
    access.location.id   = device;
    access.flags         = cudaMemAccessFlagsProtReadWrite;

    cudaMemPoolSetAccess(pool.handle, &access, 1);

    // Make sure the pool starts with some memory to avoid stalling initial jobs
    constexpr std::size_t kInitialPoolSize = std::size_t{128} << 20;
    void* warmup_allocation{};
    RAFT_CUDA_TRY(
      cudaMallocFromPoolAsync(&warmup_allocation, kInitialPoolSize, pool.handle, nullptr));
    RAFT_CUDA_TRY(cudaFreeAsync(warmup_allocation, nullptr));
    RAFT_CUDA_TRY(cudaStreamSynchronize(nullptr));
  }
};

class pinned_slot final : public cpu_buffer_slot<pinned_slot> {
friend class cpu_buffer<pinned_slot>;
  public:
  pinned_slot(pinned_slot&& other) noexcept
    : cpu_buffer_slot<pinned_slot>{std::move(other)},
    pinned_state_{other.pinned_state_}
  {
  }

  // TODO(sdickman): make this a cleaner solution
  ~pinned_slot() override { return_to_buffer(std::move(*this)); }

  [[nodiscard]] auto to_string() const noexcept -> const char* override
  {
    return "pinned CPU";
  }

  [[nodiscard]] auto resource_ref() -> rmm::device_async_resource_ref { return pinned_state_->mr; }

private:

  explicit pinned_slot(cpu_buffer<pinned_slot>* buffer, 
    raft::resources const& res) 
    : cpu_buffer_slot<pinned_slot>(buffer), pinned_state_{ raft::resource::get_custom_resource<pinned_vector_resource>(res) }
  {
  }

  pinned_vector_resource* pinned_state_;
};

class pageable_slot final : public cpu_buffer_slot<pageable_slot> {
friend class cpu_buffer<pageable_slot>;
  public: 
    pageable_slot(pageable_slot&& other) noexcept
      : cpu_buffer_slot{std::move(other)},
        data_(std::move(other.data_)),
        size_(other.size_)
      {
      }

    // TODO(sdickman): make this a cleaner solution
    ~pageable_slot() override { return_to_buffer(std::move(*this)); }

    [[nodiscard]] auto data() noexcept -> void* { return data_.get(); }
    [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }
    [[nodiscard]] auto to_string() const noexcept -> const char* override
    {
      return "pageable CPU";
    }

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

    void reset_allocations() noexcept override { unallocated_offset_ = 0; }  

  private:
    explicit pageable_slot(cpu_buffer<pageable_slot>* buffer, std::size_t buffer_size) 
      : cpu_buffer_slot(buffer), size_(buffer_size)
    {
      data_.reset(new uint8_t[buffer_size]);
    }

  struct data_deleter {
    rmm::mr::pinned_host_memory_resource* memory_resource;
    std::size_t size;

    void operator()(uint8_t* data) const noexcept
    {
        delete[] data;
    }
  };
  
  std::unique_ptr<uint8_t[], data_deleter> data_;
  const std::size_t size_;
  std::size_t unallocated_offset_{0};
  };


// using pageable_buffer = cpu_buffer<false>;
using pinned_buffer  = cpu_buffer<pinned_slot>;
using pageable_buffer = cpu_buffer<pageable_slot>;

// Device memory buffer for one GPU worker. The slot count bounds CUDA pipeline parallelism.
class gpu_buffer {
public:
  gpu_buffer(const gpu_buffer&) = delete;
  auto operator=(const gpu_buffer&) -> gpu_buffer& = delete;

  class gpu_buffer_slot final : public buffer_slot {
    friend class gpu_buffer;

  public:
    gpu_buffer_slot(const gpu_buffer_slot&) = delete;
    auto operator=(const gpu_buffer_slot&) -> gpu_buffer_slot& = delete;
    gpu_buffer_slot(gpu_buffer_slot&& other) noexcept
      : buffer_slot{std::move(other)},
        pool_{std::move(other.pool_)},
        event_{std::move(other.event_)}
    {
    }
    auto operator=(gpu_buffer_slot&&) noexcept -> gpu_buffer_slot& = delete;

    ~gpu_buffer_slot() override = default;

    [[nodiscard]] auto to_string() const noexcept -> const char* override { return "GPU"; }

    void event_record(cuda::stream_ref stream)
    {
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), stream.get()));
    }

    [[nodiscard]] auto resource_ref() -> rmm::device_async_resource_ref { return pool_; }

  private:
    gpu_buffer_slot(std::size_t buffer_size, raft::resources const& res)
      : pool_{
        cuda::mr::any_resource<cuda::mr::device_accessible>{
          raft::resource::get_workspace_resource_ref(res)},
        buffer_size,
        buffer_size
      }
    {
      auto const stream = raft::resource::get_cuda_stream(res).get();
      RAFT_CUDA_TRY(cudaEventRecord(event_.value(), stream));
    }

    rmm::mr::pool_memory_resource pool_; // TODO(sdickman): don't limit size, allow to grow and oom (ALSO do we need a separate pool per job?)
    cuda_event event_;
  };

  gpu_buffer(const std::ptrdiff_t num_slots,
             const std::size_t buffer_size,
             raft::resources const& res)
  {
    RAFT_EXPECTS(num_slots > 0, "gpu_buffer requires at least one slot");
    slots_.reserve(static_cast<std::size_t>(num_slots));
    for (std::ptrdiff_t slot = 0; slot < num_slots; ++slot) {
      slots_.push_back(gpu_buffer_slot{buffer_size, res});
    }
  }

  ~gpu_buffer()
  {
    for (const auto& slot : slots_) {
      RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(slot.event_.value()));
    }
  }

  // Stream waits till buffer slot is available
  [[nodiscard]] auto get_slot(cuda::stream_ref stream) -> gpu_buffer_slot&
  {
    auto& slot = slots_[curr_slot_];
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(stream.get(), slot.event_.value(), cudaEventWaitDefault));
    curr_slot_ = (curr_slot_ + 1) % slots_.size();
    return slot;
  }

private:
  std::vector<gpu_buffer_slot> slots_;
  std::size_t curr_slot_{0};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
