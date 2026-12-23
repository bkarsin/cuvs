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
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

struct cast_host_chunk;

// The converted rows and norms are themselves DMA destinations. Keep this pool local to
// the build: the full cache must not take leases from the bounded staging pool or persist
// in the RAFT handle after the build.
class pinned_scoring_cache {
 public:
  struct buffers {
    half* scoring{nullptr};
    float* norms{nullptr};
    int* overflow{nullptr};
  };

  pinned_scoring_cache(int64_t rows,
                       int64_t dim,
                       std::size_t flag_count,
                       bool store_scoring,
                       cuda::stream_ref writeback_stream)
    : dim_{dim}, writeback_stream_{writeback_stream}
  {
    const auto header_bytes = rows * sizeof(float) + flag_count * sizeof(int);
    RAFT_EXPECTS(!store_scoring ||
                   static_cast<std::size_t>(dim) <=
                     (std::numeric_limits<std::size_t>::max() - header_bytes) / sizeof(half) / rows,
                 "gpipnn: host scoring cache is too large");
    const auto bytes =
      header_bytes + (store_scoring ? static_cast<std::size_t>(rows) * dim * sizeof(half) : 0);
    cudaMemPoolProps props{};
    props.allocType     = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeHost;
    RAFT_CUDA_TRY(cudaMemPoolCreate(&pool_, &props));
    try {
      cudaMemAccessDesc access{};
      access.location.type = cudaMemLocationTypeDevice;
      access.flags         = cudaMemAccessFlagsProtReadWrite;
      RAFT_CUDA_TRY(cudaGetDevice(&access.location.id));
      RAFT_CUDA_TRY(cudaMemPoolSetAccess(pool_, &access, 1));
      RAFT_CUDA_TRY(cudaMallocFromPoolAsync(&allocation_, bytes, pool_, writeback_stream_.get()));
    } catch (...) {
      RAFT_CUDA_TRY_NO_THROW(cudaMemPoolDestroy(pool_));
      throw;
    }
    base_.norms    = static_cast<float*>(allocation_);
    base_.overflow = reinterpret_cast<int*>(base_.norms + rows);
    if (store_scoring) { base_.scoring = reinterpret_cast<half*>(base_.overflow + flag_count); }
  }

  pinned_scoring_cache(const pinned_scoring_cache&)                    = delete;
  auto operator=(const pinned_scoring_cache&) -> pinned_scoring_cache& = delete;

  ~pinned_scoring_cache()
  {
    // On failure the executor drains all users before dropping the workspace.
    if (allocation_ != nullptr) {
      RAFT_CUDA_TRY_NO_THROW(cudaFreeAsync(allocation_, writeback_stream_.get()));
    }
    RAFT_CUDA_TRY_NO_THROW(cudaMemPoolDestroy(pool_));
  }

  [[nodiscard]] auto at(int64_t row, std::size_t flag) const -> buffers
  {
    return {
      base_.scoring == nullptr ? nullptr : base_.scoring + static_cast<std::size_t>(row) * dim_,
      base_.norms + row,
      base_.overflow + flag};
  }

  void release_after_upload(cuda::stream_ref stream)
  {
    // All writebacks are complete, and the last reads of the cache are on this stream.
    RAFT_CUDA_TRY(cudaFreeAsync(allocation_, stream.get()));
    allocation_ = nullptr;
    base_       = {};
  }

 private:
  int64_t dim_;
  cuda::stream_ref writeback_stream_;
  cudaMemPool_t pool_{};
  void* allocation_{nullptr};
  buffers base_;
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

struct build_workspace {
  template <typename DataT>
  using device_dataset_view = raft::device_matrix_view<const DataT, int64_t, raft::row_major>;
  template <typename DataT>
  using host_dataset_view = raft::host_matrix_view<const DataT, int64_t, raft::row_major>;

  using host_source_view = std::variant<host_dataset_view<float>,
                                        host_dataset_view<half>,
                                        host_dataset_view<int8_t>,
                                        host_dataset_view<uint8_t>>;

  build_workspace(int64_t rows,
                  int64_t dim,
                  int64_t n_leaders,
                  const index_params& params,
                  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
    : n_rows{rows},
      dim{dim},
      n_leaders{n_leaders},
      graph{graph},
      build_start{std::chrono::steady_clock::now()}
  {
    const int64_t target = (static_cast<int64_t>(params.min_leaf_size) + params.max_leaf_size) / 2;
    round_configs        = {
      {.fanout      = params.fanout_level0,
              .split_above = params.max_leaf_size,
              .target_size = std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
              .max_leaders = n_leaders},
      {.fanout      = params.fanout_level1,
              .split_above = target,
              .target_size = target,
              .max_leaders = params.max_leaders}};
    default_round_config = {.fanout      = 1,
                            .split_above = params.max_leaf_size,
                            .target_size = target,
                            .max_leaders = params.max_leaders};
  }

  struct row_range {
    int64_t begin;
    int64_t size;
  };

  [[nodiscard]] auto range(std::size_t chunk) const -> row_range
  {
    const auto index     = static_cast<int64_t>(chunk);
    const auto count     = static_cast<int64_t>(n_chunks);
    const auto chunk_len = n_rows / count;
    const auto remainder = n_rows % count;
    return {index == 0 ? 0 : index * chunk_len + remainder,
            chunk_len + (index == 0 ? remainder : 0)};
  }

  struct host_chunk {
    // Writeback publishes the cache before releasing its reference to the chunk.
    std::atomic<int> pending{0};
    std::atomic<bool> cached{false};
    std::size_t device_slot{0};  // Assigned by the executor before submitting the GPU job.
  };

  [[nodiscard]] auto host_half_source() const -> const half*
  {
    // An unnormalized half source is already the scoring representation.
    if (!normalize && host_source) {
      if (const auto* source = std::get_if<host_dataset_view<half>>(&*host_source)) {
        return source->data_handle();
      }
    }
    return nullptr;
  }

  [[nodiscard]] auto cache_destination(std::optional<std::size_t> chunk) const
    -> pinned_scoring_cache::buffers
  {
    return chunk ? host_cache->at(range(*chunk).begin, *chunk) : host_cache->at(n_rows, n_chunks);
  }

  [[nodiscard]] auto cache_ready(std::optional<std::size_t> chunk) -> std::atomic<bool>&
  {
    return chunk ? host_chunks[*chunk].cached : host_leaders_cached;
  }

  [[nodiscard]] auto cached_host_scoring(std::optional<std::size_t> chunk)
    -> pinned_scoring_cache::buffers
  {
    if (cache_ready(chunk).load(std::memory_order_acquire)) { return cache_destination(chunk); }
    return {};
  }

  struct gpu_storage {
    gpu_storage(raft::resources const& res,
                const index_params& params,
                cuda::stream_ref stream,
                cuda::mr::device_resource_ref mr)
      : half_storage(0, stream, mr),
        norms(0, stream, mr),
        leaders(0, stream, mr),
        pinned_host_pool{
          get_pinned_pool(res, static_cast<std::ptrdiff_t>(params.num_pinned_buffer_slots))}
    {
    }

    rmm::device_uvector<half> half_storage;
    rmm::device_uvector<float> norms;
    rmm::device_uvector<id_t> leaders;
    // Host builds stage just the sampled leaders once before streaming the query chunks.
    std::shared_ptr<cast_host_chunk> leader_scoring;
    // The RAFT handle owns the cached pool across builds.
    pinned_pool& pinned_host_pool;
    std::optional<gpu_buffer> device_buffer;
  };

  const int64_t n_rows;
  const int64_t dim;
  const int64_t n_leaders;
  raft::device_matrix_view<id_t, int64_t, raft::row_major> graph;
  std::chrono::steady_clock::time_point build_start;
  std::size_t n_chunks{1};
  std::size_t host_prefetch_slots{0};
  std::optional<host_source_view> host_source;
  std::unique_ptr<host_chunk[]> host_chunks;
  std::vector<id_t> host_leaders;
  std::atomic<bool> host_leaders_cached{false};
  std::optional<pinned_scoring_cache> host_cache;
  bool normalize{false};
  float host_scale{1.0f};
  std::optional<gpu_storage> storage;
  std::optional<raft::device_matrix_view<const half, int64_t, raft::row_major>> scoring_view;
  std::optional<raft::device_vector_view<const float, int64_t>> norms_view;

  std::vector<round_config> round_configs;
  round_config default_round_config{};
  atomic_queue<ball_carve_round> pending_carve_rounds{};
};

struct staged_host_chunk {
  staged_host_chunk(
    pinned_pool& pool, std::size_t bytes, int64_t n_rows, bool is_scoring, bool has_norms)
    : lease{std::make_shared<resource_lease>(pool.resource())},
      data{bytes, pool.allocation_stream(), lease->get()},
      norms(has_norms ? n_rows : 0, pool.allocation_stream(), lease->get()),
      rows{n_rows},
      is_scoring{is_scoring},
      has_norms{has_norms}
  {
  }

  std::shared_ptr<resource_lease> lease;
  rmm::device_uvector<std::byte> data;
  rmm::device_uvector<float> norms;
  int64_t rows;
  bool is_scoring;
  bool has_norms;
};

struct carve_metadata {
  rmm::device_uvector<run_plan> plan;
  rmm::device_uvector<segment_dev> segments;
};

struct cast_host_chunk {
  cast_host_chunk(std::unique_ptr<staged_host_chunk> staging,
                  gpu_buffer::gpu_buffer_slot* slot,
                  cuda::stream_ref stream,
                  rmm::device_async_resource_ref mr)
    : staging{std::move(staging)},
      slot{slot},
      data(0, stream, mr),
      norms(0, stream, mr),
      overflowed(0, stream, mr)
  {
  }

  void upload_scoring(int64_t dim, cuda::stream_ref h2d, cuda::stream_ref compute)
  {
    const auto rows = staging->rows;
    data.resize(rows * dim, h2d);
    norms.resize(rows, h2d);
    raft::update_device(
      data.data(), reinterpret_cast<const half*>(staging->data.data()), data.size(), h2d);
    if (staging->has_norms) { raft::update_device(norms.data(), staging->norms.data(), rows, h2d); }
    cuda_event uploaded;
    RAFT_CUDA_TRY(cudaEventRecord(uploaded.value(), h2d.get()));
    RAFT_CUDA_TRY(cudaStreamWaitEvent(compute.get(), uploaded.value(), cudaEventWaitDefault));
    if (!staging->has_norms) { row_norms(data.data(), rows, dim, norms.data(), compute.get()); }
    RAFT_CUDA_TRY(cudaEventRecord(scoring_ready.value(), compute.get()));
  }

  // These are logical consumers and only the GPU submission thread changes the count.
  void add_reference() noexcept { ++references_; }
  [[nodiscard]] auto release() -> bool
  {
    RAFT_EXPECTS(references_ != 0, "gpipnn: released an unreferenced scoring chunk");
    return --references_ == 0;
  }
  [[nodiscard]] auto unused() const noexcept -> bool { return references_ == 0; }

  std::unique_ptr<staged_host_chunk> staging;
  gpu_buffer::gpu_buffer_slot* slot;
  // All these allocations go back to the upload pool after their GPU completion event.
  std::optional<rmm::device_buffer> raw;
  rmm::device_uvector<half> data;
  rmm::device_uvector<float> norms;
  rmm::device_uvector<int> overflowed;
  cuda_event scoring_ready;
  cuda_event readers_done;

 private:
  std::size_t references_{0};
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
