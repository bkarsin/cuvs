/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "host_ball_accumulator.cuh"
#include "out_of_core/jobs_common.cuh"
#include "segmented_topk.cuh"

#include <raft/linalg/map.cuh>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace cuvs::neighbors::experimental::gpipnn::detail {

struct peak_to_half_scale {
  const float* peak;
  const float* candidate_peak = nullptr;
  float hint                  = 0.0f;

  __device__ auto operator()(int64_t) const -> float
  {
    const auto measured = candidate_peak ? fmaxf(*peak, *candidate_peak) : *peak;
    return half_cast_scale(hint > 0.0f ? hint : measured);
  }
};

enum class host_copy_direction { to_pinned, to_pageable };

inline void copy_pageable_pinned(void* dst,
                                 const void* src,
                                 std::size_t bytes,
                                 host_copy_direction direction)
{
  constexpr int kCopyThreads            = 4;
  constexpr std::size_t kWriteBackBlock = 1 << 20;
  if (bytes <= kWriteBackBlock) {
    std::memcpy(dst, src, bytes);
    return;
  }

  const bool upload = direction == host_copy_direction::to_pinned;
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
    upload ? "gpipnn::copy_pageable_to_pinned" : "gpipnn::copy_pinned_to_pageable");
  auto* out        = static_cast<std::byte*>(dst);
  const auto* in   = static_cast<const std::byte*>(src);
  auto block_bytes = kWriteBackBlock;
  if (upload) {
    // Large contiguous spans let the system memcpy select its streaming copy path.
    constexpr std::size_t kAlignment = 64;
    block_bytes                      = ((bytes - 1) / (kCopyThreads * kAlignment) + 1) * kAlignment;
  } else {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Page faults dominate the first write to a large pageable destination. Advise on
    // complete, aligned regions inside the allocation, leaving the head and tail alone.
    constexpr std::size_t kHugePage = 2 << 20;
    const auto lead = (kHugePage - reinterpret_cast<std::uintptr_t>(out) % kHugePage) % kHugePage;
    if (bytes >= lead + kHugePage) {
      const auto length = (bytes - lead) / kHugePage * kHugePage;
      (void)madvise(out + lead, length, MADV_HUGEPAGE);
    }
#endif
  }
#pragma omp parallel for num_threads(kCopyThreads) schedule(static)
  for (std::size_t offset = 0; offset < bytes; offset += block_bytes) {
    std::memcpy(out + offset, in + offset, std::min(block_bytes, bytes - offset));
  }
}

template <typename Buffer>
class host_staging_slots {
  struct recycle {
    host_staging_slots* pool = nullptr;

    void operator()(Buffer* slot) const noexcept
    {
      {
        std::scoped_lock lock(pool->mutex_);
        pool->available_.push_back(slot);
      }
      pool->ready_.notify_one();
    }
  };

 public:
  using handle = std::unique_ptr<Buffer, recycle>;

  void reserve(std::size_t slots) { available_.reserve(slots); }

  void add(Buffer& slot) { available_.push_back(&slot); }

  [[nodiscard]] auto acquire() -> handle
  {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [this] { return !available_.empty(); });
    return take();
  }

  [[nodiscard]] auto try_acquire() -> handle
  {
    std::scoped_lock lock(mutex_);
    return available_.empty() ? handle{} : take();
  }

 private:
  [[nodiscard]] auto take() -> handle
  {
    auto* slot = available_.back();
    available_.pop_back();
    return handle{slot, recycle{this}};
  }

  std::vector<Buffer*> available_;
  std::mutex mutex_;
  std::condition_variable ready_;
};

struct pinned_chunk_output {
  pinned_chunk_output(int64_t rows,
                      int64_t dim,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
    : dataset(rows * dim, stream, mr), norms(rows, stream, mr)
  {
  }

  rmm::device_uvector<half> dataset;
  rmm::device_uvector<float> norms;
};

template <typename DataT>
class host_chunk_buffers {
  struct buffer_pair {
    buffer_pair(pinned_pool& pool, int64_t rows, int64_t dim, cuda::stream_ref stream)
      : lease{pool.resource()}, input(rows * dim, stream, lease.get()),
        output(rows, dim, stream, lease.get())
    {
    }

    resource_lease lease;
    rmm::device_uvector<DataT> input;
    pinned_chunk_output output;
  };

 public:
  using input_handle = typename host_staging_slots<rmm::device_uvector<DataT>>::handle;
  using output_handle = host_staging_slots<pinned_chunk_output>::handle;

  host_chunk_buffers(pinned_pool& pool,
                     std::size_t slots,
                     int64_t rows,
                     int64_t dim,
                     cuda::stream_ref stream)
  {
    owned_.reserve(slots);
    inputs_.reserve(slots);
    outputs_.reserve(slots);
    try {
      for (std::size_t i = 0; i < slots; ++i) {
        owned_.push_back(std::make_unique<buffer_pair>(pool, rows, dim, stream));
        inputs_.add(owned_.back()->input);
        outputs_.add(owned_.back()->output);
      }
      RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    } catch (...) {
      RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(stream.get()));
      throw;
    }
  }

  [[nodiscard]] auto acquire_input() -> input_handle { return inputs_.acquire(); }
  [[nodiscard]] auto try_acquire_output() -> output_handle { return outputs_.try_acquire(); }

 private:
  // One lease provisions each input/output pair, with independent reuse in each direction.
  std::vector<std::unique_ptr<buffer_pair>> owned_;
  host_staging_slots<rmm::device_uvector<DataT>> inputs_;
  host_staging_slots<pinned_chunk_output> outputs_;
};

struct host_chunk_scoring {
  host_chunk_scoring(int64_t rows,
                     int64_t leaders,
                     int64_t dim,
                     cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
    : dataset(rows * dim, stream, mr),
      norms(rows, stream, mr),
      candidates(leaders * dim, stream, mr),
      candidate_norms(leaders, stream, mr)
  {
  }

  rmm::device_uvector<half> dataset;
  rmm::device_uvector<float> norms;
  rmm::device_uvector<half> candidates;
  rmm::device_uvector<float> candidate_norms;
};

template <typename DataT>
class stage_host_ball_carve_round final : public data_staging_job<DataT> {
  friend class build_executor<DataT>;

 public:
  stage_host_ball_carve_round(compute_job_synchronizer& synchronizer,
                              build_workspace<DataT>& workspace,
                              int64_t chunk,
                              ball_carve_round_context&& carve,
                              std::shared_ptr<host_ball_accumulator> accumulator,
                              host_chunk_buffers<DataT>& buffers)
    : data_staging_job<DataT>{synchronizer, "gpipnn::stage_host_ball_carve_round", workspace},
      chunk_{chunk},
      carve_{std::move(carve)},
      accumulator_{std::move(accumulator)},
      buffers_{buffers}
  {
  }

 private:
  void execute_impl() override
  {
    auto& ws                 = this->workspace_;
    const auto [begin, rows] = ws.chunk_bounds(chunk_);
    if (rows == 0) { return; }
    const auto elements = rows * ws.dim;
    transfer_           = buffers_.acquire_input();
    copy_pageable_pinned(transfer_->data(),
                         ws.host_dataset->data_handle() + begin * ws.dim,
                         elements * sizeof(DataT),
                         host_copy_direction::to_pinned);
  }

  void accept_staging(build_executor<DataT>& executor) override;

  int64_t chunk_;
  ball_carve_round_context carve_;
  std::shared_ptr<host_ball_accumulator> accumulator_;
  host_chunk_buffers<DataT>& buffers_;
  typename host_chunk_buffers<DataT>::input_handle transfer_;
};

template <typename DataT>
class dataset_write_back final : public gpu_job {
  friend class build_executor<DataT>;

 public:
  dataset_write_back(compute_job_synchronizer& synchronizer,
                     build_workspace<DataT>& workspace,
                     int64_t chunk,
                     std::shared_ptr<host_chunk_scoring> scoring,
                     typename host_chunk_buffers<DataT>::output_handle transfer,
                     cuda_event&& scoring_ready,
                     std::shared_ptr<host_ball_accumulator> accumulator)
    : gpu_job{synchronizer},
      workspace_{workspace},
      chunk_{chunk},
      scoring_{std::move(scoring)},
      transfer_{std::move(transfer)},
      scoring_ready_{std::move(scoring_ready)},
      accumulator_{std::move(accumulator)}
  {
  }

 private:
  void execute_impl(raft::resources const&, cuda::stream_ref, cuda::stream_ref download) override
  {
    const auto elements = scoring_->dataset.size();
    const auto rows     = scoring_->norms.size();
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(download.get(), scoring_ready_.value(), cudaEventWaitDefault));
    RAFT_CUDA_TRY(cudaMemcpyAsync(transfer_->dataset.data(),
                                  scoring_->dataset.data(),
                                  elements * sizeof(half),
                                  cudaMemcpyDeviceToHost,
                                  download.get()));
    RAFT_CUDA_TRY(cudaMemcpyAsync(transfer_->norms.data(),
                                  scoring_->norms.data(),
                                  rows * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  download.get()));
    RAFT_CUDA_TRY(cudaEventRecord(copied_.value(), download.get()));
    // This stream already waits on the matching carve before its own D2H.
    scoring_->dataset.set_stream(download);
    scoring_->norms.set_stream(download);
  }

  void accept(build_job_visitor& executor) override;

  build_workspace<DataT>& workspace_;
  int64_t chunk_;
  std::shared_ptr<host_chunk_scoring> scoring_;
  typename host_chunk_buffers<DataT>::output_handle transfer_;
  cuda_event scoring_ready_;
  cuda_event copied_;
  std::shared_ptr<host_ball_accumulator> accumulator_;
};

template <typename DataT>
class store_host_dataset_chunk final : public data_staging_job<DataT> {
  friend class build_executor<DataT>;

 public:
  store_host_dataset_chunk(compute_job_synchronizer& synchronizer,
                           build_workspace<DataT>& workspace,
                           int64_t chunk,
                           typename host_chunk_buffers<DataT>::output_handle transfer,
                           std::shared_ptr<host_ball_accumulator> accumulator)
    : data_staging_job<DataT>{synchronizer, "gpipnn::store_host_dataset_chunk", workspace},
      chunk_{chunk},
      transfer_{std::move(transfer)},
      accumulator_{std::move(accumulator)}
  {
  }

 private:
  void execute_impl() override
  {
    auto& workspace     = this->workspace_;
    const auto rows     = workspace.chunk_bounds(chunk_).second;
    const auto elements = rows * workspace.dim;
    pageable_scoring_chunk chunk{std::make_unique_for_overwrite<half[]>(elements),
                                 std::make_unique_for_overwrite<float[]>(rows),
                                 rows};
    copy_pageable_pinned(chunk.dataset.get(),
                         transfer_->dataset.data(),
                         elements * sizeof(half),
                         host_copy_direction::to_pageable);
    std::memcpy(chunk.norms.get(), transfer_->norms.data(), rows * sizeof(float));
    transfer_.reset();
    std::scoped_lock lock(workspace.dataset_mutex);
    workspace.host_chunks[chunk_].emplace(std::move(chunk));
  }

  void accept_staging(build_executor<DataT>& executor) override;

  int64_t chunk_;
  typename host_chunk_buffers<DataT>::output_handle transfer_;
  std::shared_ptr<host_ball_accumulator> accumulator_;
};

template <typename DataT>
void cast_host_scoring(raft::resources const& res,
                       const index_params& params,
                       const DataT* src,
                       half* dst,
                       int64_t rows,
                       int64_t dim,
                       const float* scale = nullptr)
{
  if (params.metric == cuvs::distance::DistanceType::CosineExpanded) {
    raft::launch_kernel(
      res, rows, 256, normalize_rows_to_half_kernel<DataT, 256>, src, dst, rows, dim);
  } else {
    cast_to_half(res, src, dst, rows * dim, 1.0f, nullptr, scale);
  }
}

template <typename DataT>
class stage_host_completion final : public gpu_job {
  friend class build_executor<DataT>;

 public:
  stage_host_completion(compute_job_synchronizer& synchronizer,
                        build_workspace<DataT>& workspace,
                        const index_params& params,
                        std::shared_ptr<host_ball_accumulator> accumulator)
    : gpu_job{synchronizer, "gpipnn::stage_host_completion"},
      workspace_{workspace},
      params_{params},
      accumulator_{std::move(accumulator)}
  {
  }

 private:
  void execute_impl(raft::resources const& res, cuda::stream_ref, cuda::stream_ref) override
  {
    auto& ws          = workspace_;
    const auto rows   = ws.n_rows;
    const auto dim    = ws.dim;
    const auto stream = raft::resource::get_cuda_stream(res);
    const auto mr     = raft::resource::get_workspace_resource_ref(res);
    // Round zero has drained. Reclaim the raw upload buffers before allocating the full dataset.
    for (auto& slot : ws.raw_upload_slots) {
      slot.data.set_stream(stream);
    }
    ws.raw_upload_slots.clear();
    {
      std::scoped_lock lock(ws.dataset_mutex);
      ws.host_chunks.clear();
    }

    rmm::device_uvector<DataT> raw(rows * dim, stream, mr);
    raft::update_device(raw.data(), ws.host_dataset->data_handle(), rows * dim, stream);
    ws.norm_storage.emplace(rows, stream, mr);
    if constexpr (std::is_same_v<DataT, half>) {
      if (params_.metric != cuvs::distance::DistanceType::CosineExpanded) {
        ws.half_storage.emplace(std::move(raw));
        row_norms(ws.half_storage->data(), rows, dim, ws.norm_storage->data(), stream.get());
        return;
      }
    }
    ws.half_storage.emplace(rows * dim, stream, mr);
    auto* dst = ws.half_storage->data();
    if constexpr (std::is_same_v<DataT, float>) {
      if (params_.metric == cuvs::distance::DistanceType::L2Expanded) {
        rmm::device_uvector<float> peak_and_scale(2, stream, mr);
        auto* peak = peak_and_scale.data();
        finite_max_abs(res, raw.data(), rows * dim, peak);
        const auto hint = params_.dataset_max_abs;
        if (hint > 0.0f) {
          float actual_peak = 0.0f;
          raft::update_host(&actual_peak, peak, 1, stream);
          raft::resource::sync_stream(res);
          RAFT_EXPECTS(
            std::isfinite(__half2float(__float2half(actual_peak * half_cast_scale(hint)))),
            "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
            "conversion to half overflowed; raise it or leave it at 0",
            static_cast<double>(hint));
        }
        raft::linalg::map_offset(res,
                                 raft::make_device_vector_view<float, int64_t>(peak + 1, 1),
                                 peak_to_half_scale{peak, nullptr, hint});
        cast_host_scoring(res, params_, raw.data(), dst, rows, dim, peak + 1);
      } else {
        cast_host_scoring(res, params_, raw.data(), dst, rows, dim);
      }
    } else {
      cast_host_scoring(res, params_, raw.data(), dst, rows, dim);
    }
    row_norms(dst, rows, dim, ws.norm_storage->data(), stream.get());
  }

  void accept(build_job_visitor& executor) override;

  build_workspace<DataT>& workspace_;
  const index_params& params_;
  std::shared_ptr<host_ball_accumulator> accumulator_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
