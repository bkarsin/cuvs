/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "out_of_core/resource_management.cuh"
#include "partition.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

template <typename T>
struct atomic_queue {
  [[nodiscard]] auto push(T&& item) -> T&
  {
    std::scoped_lock lock(mutex_);
    return items_.emplace(std::forward<T>(item));
  }

  // Pop the front only after the jobs borrowing that round finish. Appending other
  // rounds does not invalidate references into the queue.
  [[nodiscard]] auto pop() -> std::optional<T>
  {
    std::scoped_lock lock(mutex_);
    if (items_.empty()) { return std::nullopt; }
    std::optional<T> item{std::move(items_.front())};
    items_.pop();
    return item;
  }

 private:
  std::mutex mutex_;
  std::queue<T> items_;
};

struct build_workspace {
  explicit build_workspace(raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
    : graph{graph}, build_start{std::chrono::steady_clock::now()}
  {
  }

  struct gpu_storage {
    gpu_storage(raft::resources const& res,
                const index_params& params,
                cuda::stream_ref stream,
                cuda::mr::device_resource_ref mr)
      : half_storage(0, stream, mr),
        norms(0, stream, mr),
        leaders(0, stream, mr),
        pinned_host_pool{get_pinned_pool(res,
                                        static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots))},
        device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res}
    {
    }

    rmm::device_uvector<half> half_storage;
    rmm::device_uvector<float> norms;
    rmm::device_uvector<id_t> leaders;
    // The RAFT handle owns the cached pool across builds.
    pinned_pool& pinned_host_pool;
    gpu_buffer device_buffer;
  };

  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph;
  std::chrono::steady_clock::time_point build_start;
  // Created on the GPU worker by the setup job before submitting any carves.
  std::optional<gpu_storage> storage;
  std::exception_ptr setup_failure;
  std::optional<raft::device_matrix_view<const half, int64_t, raft::row_major>> scoring_view;
  std::optional<raft::device_vector_view<const float, int64_t>> norms_view;

  std::vector<runs> initial_runs;
  std::vector<round_config> round_configs;
  round_config default_round_config{};
  atomic_queue<ball_carve_round> pending_carve_rounds{};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
