/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "out_of_core/resource_management.cuh"
#include "partition.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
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

template <typename DataT>
struct build_workspace {
  using host_dataset_view   = raft::host_matrix_view<const DataT, int64_t, raft::row_major>;
  using device_dataset_view = raft::device_matrix_view<const DataT, int64_t, raft::row_major>;

  build_workspace(raft::resources const& res,
                  const index_params& params,
                  host_dataset_view input,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                  int64_t data_chunks)
    : graph{graph},
      build_start{std::chrono::steady_clock::now()},
      n_rows{input.extent(0)},
      dim{input.extent(1)},
      data_chunks{data_chunks},
      pinned_comp_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      pinned_staging_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res},
      host_dataset{input}
  {
    initialize_gpu_workspace(res);
  }

  build_workspace(raft::resources const& res,
                  const index_params& params,
                  device_dataset_view input,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                  int64_t data_chunks)
    : graph{graph},
      build_start{std::chrono::steady_clock::now()},
      n_rows{input.extent(0)},
      dim{input.extent(1)},
      data_chunks{data_chunks},
      pinned_comp_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      pinned_staging_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res},
      device_dataset{input}
  {
    initialize_gpu_workspace(res);
  }

  struct gpu_workspace_context {
    gpu_workspace_context(cuda::stream_ref stream,
                          cuda::mr::device_resource_ref mr,
                          int64_t n_rows,
                          int64_t dim)
      : half_storage(n_rows * dim, stream, mr),
        norms(n_rows, stream, mr),
        leaders(0, stream, mr),
        scoring_view{raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
          half_storage.data(), n_rows, dim)},
        norms_view{raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows)}
    {
    }

    rmm::device_uvector<half> half_storage; // contiguous memory partitioned into chunks for initial ball carve jobs
    rmm::device_uvector<float> norms;
    rmm::device_uvector<id_t> leaders;
    std::optional<raft::device_matrix_view<const half, int64_t, raft::row_major>> scoring_view;
    std::optional<raft::device_vector_view<const float, int64_t>> norms_view;
  };

  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph;
  std::chrono::steady_clock::time_point build_start;
  const int64_t n_rows;
  const int64_t dim;
  const int64_t data_chunks;
  // Created inline before submitting any carves.
  std::optional<gpu_workspace_context> gpu_workspace;
  pinned_pool pinned_comp_pool;
  pinned_pool pinned_staging_pool;  // Reserved for future data-staging work.
  gpu_buffer device_buffer;
  std::exception_ptr setup_failure;

  std::vector<runs> initial_runs;
  std::vector<round_config> round_configs;
  round_config default_round_config{};
  atomic_queue<ball_carve_round_context> pending_carve_rounds{};

  // Non-owning input views; the supplied dataset must outlive the build.
  const std::optional<host_dataset_view> host_dataset;
  const std::optional<device_dataset_view> device_dataset;

 private:
  void initialize_gpu_workspace(raft::resources const& res)
  {
    RAFT_EXPECTS(n_rows == graph.extent(0),
                 "gpipnn: dataset and graph must have the same number of rows");
    RAFT_EXPECTS(dim > 0 && data_chunks > 0, "gpipnn: dimension and data_chunks must be positive");
    gpu_workspace.emplace(raft::resource::get_cuda_stream(res).get(),
                          raft::resource::get_workspace_resource_ref(res),
                          n_rows,
                          dim);
  }
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
