/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../cuda_event.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

using cuvs::neighbors::detail::cuda_event;

inline std::mutex log_mutex;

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

  [[nodiscard]] virtual auto data() noexcept -> void*                  = 0;
  [[nodiscard]] virtual auto size() const noexcept -> std::size_t      = 0;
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

// A buffer slot or call to get_slot outliving the cpu buffer is undefined behavior.
template <bool Pinned>
class cpu_buffer {
public:
  cpu_buffer(const cpu_buffer&) = delete;
  auto operator=(const cpu_buffer&) -> cpu_buffer& = delete;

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

    [[nodiscard]] auto data() noexcept -> void* override { return data_.get(); }
    [[nodiscard]] auto size() const noexcept -> std::size_t override { return size_; }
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
              data_deleter{.memory_resource =
                             Pinned ? &buffer->pinned_memory_resource_ : nullptr,
                           .size = buffer_size}},
        size_(buffer_size)
    {
      if constexpr (Pinned) {
        data_.reset(
          static_cast<uint8_t*>(buffer->pinned_memory_resource_.allocate_sync(buffer_size)));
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
  std::counting_semaphore<> num_available_slots_;
  std::mutex buffer_mtx_;
};

using pageable_buffer = cpu_buffer<false>;
using pinned_buffer   = cpu_buffer<true>;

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

  // Stream waits till buffer slot is available
  [[nodiscard]] auto get_slot(cuda::stream_ref stream) -> gpu_buffer_slot&
  {
    auto& slot = slots_[curr_slot_];
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(stream.get(), slot.event_.value(), cudaEventWaitDefault));
    slot.reset_allocations();
    curr_slot_ = (curr_slot_ + 1) % slots_.size();
    return slot;
  }

private:
  std::vector<gpu_buffer_slot> slots_;
  std::size_t curr_slot_{0};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
