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

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

inline constexpr int64_t kDatasetChunks = 10;

struct pageable_scoring_chunk {
  std::unique_ptr<half[]> dataset;
  std::unique_ptr<float[]> norms;
  int64_t rows;
};

// The GPU worker owns the state of each preallocated raw upload buffer.
template <typename DataT>
struct raw_upload_slot {
  raw_upload_slot(int64_t elements, cuda::stream_ref stream, rmm::device_async_resource_ref mr)
    : data(elements, stream, mr)
  {
  }

  [[nodiscard]] auto try_acquire() -> bool
  {
    if (state_ == state::in_use) { return false; }
    if (state_ == state::casting) {
      const auto status = cudaEventQuery(cast_done_.value());
      if (status == cudaErrorNotReady) { return false; }
      RAFT_CUDA_TRY(status);
    }
    state_ = state::in_use;
    return true;
  }

  void record_cast_done(cuda::stream_ref stream)
  {
    RAFT_CUDA_TRY(cudaEventRecord(cast_done_.value(), stream.get()));
    state_ = state::casting;
  }

  rmm::device_uvector<DataT> data;
  cuda_event upload_done;

 private:
  enum class state { unused, in_use, casting };
  state state_ = state::unused;
  cuda_event cast_done_;
};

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
  using half_dataset_view   = raft::device_matrix_view<const half, int64_t, raft::row_major>;
  using norm_view           = raft::device_vector_view<const float, int64_t>;

  build_workspace(raft::resources const& res,
                  const index_params& params,
                  host_dataset_view input,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
    : graph{graph},
      build_start{std::chrono::steady_clock::now()},
      n_rows{input.extent(0)},
      dim{input.extent(1)},
      leaders(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      pinned_comp_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      pinned_staging_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots),
                          res,
                          pinned_pool_kind::staging},
      device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res},
      host_dataset{input}
  {
    validate_shape();
  }

  build_workspace(raft::resources const& res,
                  const index_params& params,
                  device_dataset_view input,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
    : graph{graph},
      build_start{std::chrono::steady_clock::now()},
      n_rows{input.extent(0)},
      dim{input.extent(1)},
      leaders(0,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      pinned_comp_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      pinned_staging_pool{static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots), res},
      device_buffer{static_cast<std::ptrdiff_t>(params.num_gpu_buffer_slots), res},
      device_dataset{input}
  {
    validate_shape();
    if constexpr (std::is_same_v<DataT, half>) {
      if (params.metric != cuvs::distance::DistanceType::CosineExpanded) {
        std::scoped_lock lock(dataset_mutex);
        for (int64_t chunk = 0; chunk < kDatasetChunks; ++chunk) {
          const auto [begin, size] = chunk_bounds(chunk);
          dataset_chunks[chunk]    = raft::make_device_matrix_view<const half, int64_t>(
            input.data_handle() + begin * dim, size, dim);
        }
      }
    }
  }

  [[nodiscard]] auto chunk_bounds(int64_t chunk) const -> std::pair<int64_t, int64_t>
  {
    const auto size      = n_rows / kDatasetChunks;
    const auto remainder = n_rows % kDatasetChunks;
    return {chunk * size + (chunk == 0 ? 0 : remainder), size + (chunk == 0 ? remainder : 0)};
  }

  [[nodiscard]] auto try_acquire_upload_slot() -> raw_upload_slot<DataT>*
  {
    for (auto& slot : raw_upload_slots) {
      if (slot.try_acquire()) { return &slot; }
    }
    return nullptr;
  }

  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph;
  std::chrono::steady_clock::time_point build_start;
  const int64_t n_rows;
  const int64_t dim;
  rmm::device_uvector<id_t> leaders;

  // The GPU worker stages slices of these allocations. Global row IDs can then be used
  // directly for scoring leaders and for subsequent rounds.
  std::mutex dataset_mutex;
  std::optional<rmm::device_uvector<half>> half_storage;
  std::optional<rmm::device_uvector<float>> norm_storage;
  std::optional<float> cast_scale;
  std::vector<std::optional<half_dataset_view>> dataset_chunks =
    std::vector<std::optional<half_dataset_view>>(kDatasetChunks);
  std::vector<std::optional<norm_view>> norm_chunks =
    std::vector<std::optional<norm_view>>(kDatasetChunks);
  std::vector<std::optional<pageable_scoring_chunk>> host_chunks =
    std::vector<std::optional<pageable_scoring_chunk>>(kDatasetChunks);
  std::optional<rmm::device_uvector<DataT>> packed_leaders;
  std::optional<rmm::device_uvector<float>> packed_leader_peak;
  std::vector<raw_upload_slot<DataT>> raw_upload_slots;

  // Call with dataset_mutex held once the backing is allocated. Consumers of the full views
  // run after the staging jobs on the same compute stream.
  [[nodiscard]] auto scoring_view() const
  {
    // Requeued staging jobs may reach the cast phase out of chunk order.
    const auto* data =
      half_storage ? half_storage->data() : dataset_chunks.front().value().data_handle();
    return raft::make_device_matrix_view<const half, int64_t>(data, n_rows, dim);
  }

  [[nodiscard]] auto norms_view() const
  {
    return raft::make_device_vector_view<const float, int64_t>(norm_storage.value().data(), n_rows);
  }

  void record_dataset_peak(float peak) noexcept
  {
    auto max_abs = dataset_max_abs.load(std::memory_order_relaxed);
    while (peak > max_abs &&
           !dataset_max_abs.compare_exchange_weak(max_abs, peak, std::memory_order_relaxed)) {}
    // Publish the peak before the GPU worker can observe that all chunks are ready.
    pending_dataset_peaks.fetch_sub(1, std::memory_order_acq_rel);
  }

  pinned_pool pinned_comp_pool;
  pinned_pool pinned_staging_pool;
  // One lease holds a distinct pinned result slot for each chunk.
  std::optional<resource_lease> dataset_peak_lease;
  std::optional<rmm::device_uvector<float>> dataset_peak_slots;
  std::atomic<float> dataset_max_abs{0.0f};
  std::atomic<int64_t> pending_dataset_peaks{kDatasetChunks};
  gpu_buffer device_buffer;
  void record_failure(std::exception_ptr error)
  {
    std::scoped_lock lock(failure_mutex);
    if (!setup_failure) { setup_failure = std::move(error); }
  }

  [[nodiscard]] auto failure() -> std::exception_ptr
  {
    std::scoped_lock lock(failure_mutex);
    return setup_failure;
  }

  std::vector<runs> initial_runs;
  std::vector<round_config> round_configs;
  round_config default_round_config{};
  atomic_queue<ball_carve_round_context> pending_carve_rounds{};

  // Non-owning input views; the supplied dataset must outlive the build.
  const std::optional<host_dataset_view> host_dataset;
  const std::optional<device_dataset_view> device_dataset;

 private:
  std::mutex failure_mutex;
  std::exception_ptr setup_failure;

  void validate_shape() const
  {
    RAFT_EXPECTS(n_rows == graph.extent(0),
                 "gpipnn: dataset and graph must have the same number of rows");
    RAFT_EXPECTS(dim > 0, "gpipnn: dimension must be positive");
  }
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
