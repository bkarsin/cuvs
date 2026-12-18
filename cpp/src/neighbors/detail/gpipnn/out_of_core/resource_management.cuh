/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

namespace cuvs::neighbors::experimental::gpipnn::detail {

inline std::mutex log_mutex;

template <typename... Args>
void log_message(std::string_view prefix, Args&&... args)
{
  std::scoped_lock lock(log_mutex);
  std::cout << std::dec << prefix;
  (std::cout << ... << std::forward<Args>(args));
  std::cout << std::endl;
}

class resource_lease {
 public:
  resource_lease(rmm::device_async_resource_ref resource,
                 std::shared_ptr<std::counting_semaphore<>> notifier)
    : resource_{resource}, notifier_{std::move(notifier)}
  {
    RAFT_EXPECTS(notifier_ != nullptr, "Cannot acquire a null resource notifier");
    notifier_->acquire();
  }

  resource_lease(const resource_lease&)                    = delete;
  auto operator=(const resource_lease&) -> resource_lease& = delete;

  resource_lease(resource_lease&& other) noexcept
    : resource_{other.resource_}, notifier_{std::move(other.notifier_)}
  {
  }
  auto operator=(resource_lease&&) -> resource_lease& = delete;

  ~resource_lease() { release(); }

  void release() noexcept
  {
    if (notifier_ != nullptr) {
      notifier_->release();
      notifier_.reset();
    }
  }

  [[nodiscard]] auto get() const noexcept -> rmm::device_async_resource_ref { return resource_; }

 private:
  rmm::device_async_resource_ref resource_;
  std::shared_ptr<std::counting_semaphore<>> notifier_;
};

// Only for CUDA 13
class pinned_pool {
  struct pool_handle {
    cudaMemPool_t value{};

    pool_handle() try
    {
      cudaMemPoolProps props{};
      props.allocType     = cudaMemAllocationTypePinned;
      props.location.type = cudaMemLocationTypeHost;

      RAFT_CUDA_TRY(cudaMemPoolCreate(&value, &props));
      uint64_t threshold = std::numeric_limits<uint64_t>::max();
      RAFT_CUDA_TRY(
        cudaMemPoolSetAttribute(value, cudaMemPoolAttrReleaseThreshold, &threshold));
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
  explicit pinned_pool(std::ptrdiff_t max_resources_in_flight) try
    : mr_{pool_.value},
      notifier_{std::make_shared<std::counting_semaphore<>>(
        validate_max_resources_in_flight(max_resources_in_flight))}
  {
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

  [[nodiscard]] auto to_string() const noexcept -> const char* { return "pinned CPU"; }

  [[nodiscard]] auto resource() -> resource_lease { return resource_lease{mr_, notifier_}; }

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
  std::shared_ptr<std::counting_semaphore<>> notifier_;
};

class device_pool {
 public:
  device_pool(const device_pool&)                    = delete;
  auto operator=(const device_pool&) -> device_pool& = delete;

  device_pool(std::ptrdiff_t max_resources_in_flight, raft::resources const& res)
    : pool_{cuda::mr::any_resource<cuda::mr::device_accessible>{
              raft::resource::get_workspace_resource_ref(res)},
            kInitialPoolSize},
      notifier_{std::make_shared<std::counting_semaphore<>>(
        validate_max_resources_in_flight(max_resources_in_flight))}
  {
  }

  [[nodiscard]] auto resource() -> resource_lease { return resource_lease{pool_, notifier_}; }

 private:
  static auto validate_max_resources_in_flight(std::ptrdiff_t max_resources_in_flight)
    -> std::ptrdiff_t
  {
    RAFT_EXPECTS(max_resources_in_flight > 0, "max_resources_in_flight must be at least 1");
    RAFT_EXPECTS(max_resources_in_flight <= std::counting_semaphore<>::max(),
                 "max_resources_in_flight exceeds the semaphore maximum");
    return max_resources_in_flight;
  }

  static constexpr std::size_t kInitialPoolSize = std::size_t{128} << 20;

  rmm::mr::pool_memory_resource pool_;
  std::shared_ptr<std::counting_semaphore<>> notifier_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
