/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "single_stage_ball_carve.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

inline void copy_staging_bytes(void* dst, const void* src, std::size_t bytes)
{
  constexpr std::size_t kTileBytes = std::size_t{16} << 20;
  constexpr int kCopyThreads       = 4;
  if (bytes < kTileBytes * kCopyThreads) {
    std::memcpy(dst, src, bytes);
    return;
  }

  // Split large pageable-to-pinned uploads across disjoint spans to keep the GPU supplied.
  auto* out      = static_cast<std::byte*>(dst);
  const auto* in = static_cast<const std::byte*>(src);
#pragma omp parallel for num_threads(kCopyThreads) schedule(static)
  for (std::size_t offset = 0; offset < bytes; offset += kTileBytes) {
    std::memcpy(out + offset, in + offset, std::min(kTileBytes, bytes - offset));
  }
}

inline void check_cast_overflow(int flag, float max_abs)
{
  RAFT_EXPECTS(flag == 0,
               "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
               "conversion to half overflowed. Raise it, or leave it at 0 to measure the peak",
               static_cast<double>(max_abs));
}

template <typename DataT>
void convert_scoring(raft::resources const& res,
                     const DataT* src,
                     half* dst,
                     int64_t rows,
                     int64_t dim,
                     bool normalize,
                     float scale,
                     int* overflowed = nullptr)
{
  if (normalize) {
    raft::launch_kernel(
      res, rows, 256, normalize_rows_to_half_kernel<DataT, 256>, src, dst, rows, dim);
  } else {
    if (overflowed != nullptr) {
      raft::matrix::fill(res, raft::make_device_vector_view<int, int64_t>(overflowed, 1), 0);
    }
    cast_to_half(res, src, dst, rows * dim, scale, overflowed);
  }
}

template <typename DataT>
void prepare_device_scoring(raft::resources const& res,
                            build_workspace& workspace,
                            const index_params& params,
                            build_workspace::device_dataset_view<DataT> source)
{
  const auto stream        = raft::resource::get_cuda_stream(res).get();
  const auto mr            = raft::resource::get_workspace_resource_ref(res);
  auto& storage            = *workspace.storage;
  const auto rows          = workspace.n_rows;
  const auto dim           = workspace.dim;
  const half* scoring_data = nullptr;
  if constexpr (std::is_same_v<DataT, half>) {
    if (!workspace.normalize) { scoring_data = source.data_handle(); }
  }
  if (scoring_data == nullptr) {
    storage.half_storage.resize(rows * dim, stream);
    float scale = 1.0f;
    rmm::device_uvector<int> overflowed(0, stream, mr);
    if constexpr (std::is_same_v<DataT, float>) {
      if (!workspace.normalize) {
        const bool hinted = params.dataset_max_abs > 0.0f;
        scale             = half_cast_scale(hinted ? params.dataset_max_abs
                                       : finite_max_abs(res, source.data_handle(), rows * dim));
        if (hinted && !raft::resource::get_dry_run_flag(res)) { overflowed.resize(1, stream); }
      }
    }
    convert_scoring(res,
                    source.data_handle(),
                    storage.half_storage.data(),
                    rows,
                    dim,
                    workspace.normalize,
                    scale,
                    overflowed.data());
    if (!overflowed.is_empty()) {
      int flag = 0;
      raft::update_host(&flag, overflowed.data(), 1, stream);
      raft::resource::sync_stream(res);
      check_cast_overflow(flag, params.dataset_max_abs);
    }
    scoring_data = storage.half_storage.data();
  }
  storage.norms.resize(rows, stream);
  row_norms(scoring_data, rows, dim, storage.norms.data(), stream);
  workspace.scoring_view =
    raft::make_device_matrix_view<const half, int64_t>(scoring_data, rows, dim);
  workspace.norms_view =
    raft::make_device_vector_view<const float, int64_t>(storage.norms.data(), rows);
}

inline auto host_max_abs(const float* data, int64_t count, uint32_t workers) -> float
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range("gpipnn::host_max_abs");
  float peak = 0.0f;
#pragma omp parallel for num_threads(workers) reduction(max : peak)
  for (int64_t i = 0; i < count; ++i) {
    const auto x = data[i];
    if (std::isfinite(x)) { peak = std::max(peak, std::abs(x)); }
  }
  return peak;
}

inline auto round0_leader_ids(const build_workspace& workspace, uint64_t seed) -> std::vector<id_t>
{
  const auto rows   = workspace.n_rows;
  const auto count  = workspace.n_leaders;
  const auto offset = static_cast<int64_t>(run_sampling_seed(seed, 0, 0) % rows);
  const auto stride = rows / count;
  std::vector<id_t> leaders(count);
  // This is sample_leaders_kernel for identity membership, in identical slot order.
  for (int64_t j = 0; j < count; ++j) {
    leaders[j] = static_cast<id_t>((offset + j * stride) % rows);
  }
  return leaders;
}

inline void prepare_device_leaders(raft::resources const& res,
                                   build_workspace& workspace,
                                   uint64_t seed)
{
  const auto stream  = raft::resource::get_cuda_stream(res).get();
  auto& storage      = *workspace.storage;
  const auto leaders = round0_leader_ids(workspace, seed);
  const auto count   = leaders.size();
  storage.leaders.resize(count, stream);
  raft::update_device(storage.leaders.data(), leaders.data(), count, stream);
  raft::resource::sync_stream(res);
}

template <typename DataT>
void cast_staged_scoring(raft::resources const& res,
                         cuda::stream_ref h2d,
                         rmm::device_async_resource_ref mr,
                         const build_workspace& workspace,
                         const index_params& params,
                         cast_host_chunk& output)
{
  const auto stream         = raft::resource::get_cuda_stream(res);
  const auto rows           = output.staging->rows;
  const auto dim            = workspace.dim;
  auto& raw                 = output.raw.emplace(rows * dim * sizeof(DataT), h2d, mr);
  const bool check_overflow = std::is_same_v<DataT, float> && !workspace.normalize &&
                              params.dataset_max_abs > 0.0f &&
                              !raft::resource::get_dry_run_flag(res);
  output.data.resize(rows * dim, h2d);
  output.norms.resize(rows, h2d);
  if (check_overflow) { output.overflowed.resize(1, h2d); }

  raft::update_device(
    static_cast<std::byte*>(raw.data()), output.staging->data.data(), raw.size(), h2d);
  cuda_event uploaded;
  RAFT_CUDA_TRY(cudaEventRecord(uploaded.value(), h2d.get()));
  RAFT_CUDA_TRY(cudaStreamWaitEvent(stream.get(), uploaded.value(), cudaEventWaitDefault));
  convert_scoring(res,
                  static_cast<const DataT*>(raw.data()),
                  output.data.data(),
                  rows,
                  dim,
                  workspace.normalize,
                  workspace.host_scale,
                  output.overflowed.data());
  row_norms(output.data.data(), rows, dim, output.norms.data(), stream.get());
  RAFT_CUDA_TRY(cudaEventRecord(output.scoring_ready.value(), stream.get()));
}

template <typename DataT>
class gpu_data_cast final : public gpu_job {
  friend class build_executor;

 public:
  gpu_data_cast(compute_job_synchronizer& synchronizer,
                build_workspace& workspace,
                const index_params& params,
                std::size_t chunk,
                std::unique_ptr<staged_host_chunk> staging,
                std::unique_ptr<single_stage_ball_carve> carve)
    : gpu_job{synchronizer},
      workspace_{workspace},
      params_{params},
      chunk_{chunk},
      staging_{std::move(staging)},
      carve_{*carve}
  {
    next_job = std::move(carve);
  }

 private:
  void accept(build_executor& executor) override;

  void execute_impl(raft::resources const& res, pipeline_streams streams) override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range("gpipnn::gpu_data_cast");
    auto& slot = workspace_.storage->device_buffer->get_slot(
      streams.upload, workspace_.host_chunks[chunk_].device_slot);
    auto mr = slot.get_upload_resource();
    data_   = std::make_shared<cast_host_chunk>(std::move(staging_), &slot, streams.upload, mr);
    cast_staged_scoring<DataT>(res, streams.upload, mr, workspace_, params_, *data_);
    carve_.set_cast_host_data(data_);
  }

  build_workspace& workspace_;
  const index_params& params_;
  std::size_t chunk_;
  std::unique_ptr<staged_host_chunk> staging_;
  single_stage_ball_carve& carve_;
  std::shared_ptr<cast_host_chunk> data_;
};

class sample_leaders final : public gpu_job {
  friend class build_executor;

 public:
  sample_leaders(compute_job_synchronizer& synchronizer,
                 build_workspace& workspace,
                 const index_params& params,
                 std::shared_ptr<host_ball_accumulator> output_acc,
                 std::unique_ptr<staged_host_chunk> staging)
    : gpu_job{synchronizer},
      workspace_{workspace},
      params_{params},
      output_acc_{std::move(output_acc)},
      staging_{std::move(staging)}
  {
  }

 private:
  void accept(build_executor& executor) override;

  void execute_impl(raft::resources const& res, pipeline_streams streams) override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range("gpipnn::sample_leaders");
    const auto stream = raft::resource::get_cuda_stream(res);
    const auto h2d    = streams.upload;
    const auto mr     = raft::resource::get_workspace_resource_ref(res);
    auto& storage     = *workspace_.storage;
    storage.leaders.resize(workspace_.n_leaders, h2d);
    raft::update_device(
      storage.leaders.data(), workspace_.host_leaders.data(), workspace_.n_leaders, h2d);
    storage.leader_scoring =
      std::make_shared<cast_host_chunk>(std::move(staging_), nullptr, h2d, mr);
    auto& sample = *storage.leader_scoring;
    if (sample.staging->is_scoring) {
      sample.upload_scoring(workspace_.dim, h2d, stream);
    } else {
      std::visit(
        [&](auto source) {
          using data_t = std::remove_cv_t<typename decltype(source)::element_type>;
          cast_staged_scoring<data_t>(res, h2d, mr, workspace_, params_, sample);
        },
        *workspace_.host_source);
    }
    // Later carves borrow the converted device buffers. The sample is immutable for the
    // rest of the round.
    storage.leaders.set_stream(stream);
    RAFT_CUDA_TRY(cudaEventRecord(sample.readers_done.value(), stream.get()));
  }

  build_workspace& workspace_;
  const index_params& params_;
  std::shared_ptr<host_ball_accumulator> output_acc_;
  std::unique_ptr<staged_host_chunk> staging_;
};

class gpu_data_stager final : public cpu_job {
  friend class build_executor;

 public:
  gpu_data_stager(compute_job_synchronizer& synchronizer,
                  build_workspace& workspace,
                  const index_params& params,
                  std::optional<std::size_t> chunk,
                  std::unique_ptr<single_stage_ball_carve> carve,
                  std::shared_ptr<host_ball_accumulator> output_acc = {})
    : cpu_job{synchronizer},
      workspace_{workspace},
      params_{params},
      chunk_{chunk},
      carve_{std::move(carve)},
      output_acc_{std::move(output_acc)}
  {
  }

 private:
  void accept(build_executor& executor) override;

  using row_selection = std::variant<build_workspace::row_range, std::span<const id_t>>;

  template <typename DataT>
  auto stage(const DataT* source, row_selection rows, bool is_scoring, const float* norms = nullptr)
    -> std::unique_ptr<staged_host_chunk>
  {
    const auto rows_count = std::visit(
      [](auto selection) -> int64_t {
        if constexpr (std::is_same_v<decltype(selection), build_workspace::row_range>) {
          return selection.size;
        } else {
          return static_cast<int64_t>(selection.size());
        }
      },
      rows);
    const auto dim   = workspace_.dim;
    const auto bytes = static_cast<std::size_t>(rows_count * dim) * sizeof(DataT);
    auto& pool       = workspace_.storage->pinned_host_pool;
    auto result =
      std::make_unique<staged_host_chunk>(pool, bytes, rows_count, is_scoring, norms != nullptr);
    RAFT_CUDA_TRY(cudaStreamSynchronize(pool.allocation_stream().get()));
    if (const auto* range = std::get_if<build_workspace::row_range>(&rows)) {
      copy_staging_bytes(result->data.data(), source + range->begin * dim, bytes);
    } else {
      const auto indices   = std::get<std::span<const id_t>>(rows);
      const auto row_bytes = dim * sizeof(DataT);
      for (std::size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(result->data.data() + i * row_bytes, source + indices[i] * dim, row_bytes);
      }
    }
    // Cached norms are in the same (possibly indexed) order as the staged rows.
    if (norms != nullptr) { std::memcpy(result->norms.data(), norms, rows_count * sizeof(float)); }
    return result;
  }

  void execute_impl() override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range("gpipnn::gpu_data_stager");
    if (!chunk_) {
      const std::span<const id_t> indices{workspace_.host_leaders};
      const auto cache = workspace_.cached_host_scoring(std::nullopt);
      std::unique_ptr<staged_host_chunk> staged;
      if (cache.scoring) {
        staged = stage(
          cache.scoring, build_workspace::row_range{0, workspace_.n_leaders}, true, cache.norms);
      } else if (const auto* source = workspace_.host_half_source()) {
        staged = stage(source, indices, true, cache.norms);
      } else {
        staged =
          std::visit([&](auto source) { return stage(source.data_handle(), indices, false); },
                     *workspace_.host_source);
      }
      next_job = std::make_unique<sample_leaders>(
        synchronizer_, workspace_, params_, std::move(output_acc_), std::move(staged));
      return;
    }
    const auto chunk    = *chunk_;
    const auto rows     = workspace_.range(chunk);
    const auto cache    = workspace_.cached_host_scoring(chunk);
    const half* scoring = cache.scoring;
    if (scoring == nullptr) {
      if (const auto* source = workspace_.host_half_source()) {
        scoring = source + rows.begin * workspace_.dim;
      }
    }
    if (scoring) {
      carve_->set_cached_host_data(
        stage(scoring, build_workspace::row_range{0, rows.size}, true, cache.norms));
      workspace_.host_chunks[chunk].pending = cache.norms == nullptr ? 2 : 1;
      next_job                              = std::move(carve_);
      return;
    }
    std::visit(
      [&](auto source) {
        using data_t = std::remove_cv_t<typename decltype(source)::element_type>;
        auto staged  = stage(source.data_handle(), rows, false);
        workspace_.host_chunks[chunk].pending = 2;  // carve finalizer and writeback
        next_job                              = std::make_unique<gpu_data_cast<data_t>>(
          synchronizer_, workspace_, params_, chunk, std::move(staged), std::move(carve_));
      },
      *workspace_.host_source);
  }

  build_workspace& workspace_;
  const index_params& params_;
  std::optional<std::size_t> chunk_;
  std::unique_ptr<single_stage_ball_carve> carve_;
  std::shared_ptr<host_ball_accumulator> output_acc_;
};

class host_writeback_finalize final : public cpu_job {
  friend class build_executor;

 public:
  host_writeback_finalize(compute_job_synchronizer& synchronizer,
                          std::optional<std::size_t> chunk,
                          float max_abs,
                          std::shared_ptr<host_ball_accumulator> output_acc,
                          std::shared_ptr<cast_host_chunk> data,
                          const int* overflowed)
    : cpu_job{synchronizer},
      chunk_{chunk},
      max_abs_{max_abs},
      output_acc_{std::move(output_acc)},
      data_{std::move(data)},
      overflowed_{overflowed}
  {
  }

 private:
  void accept(build_executor& executor) override;

  void execute_impl() override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
      "gpipnn::host_writeback_finalize");
    if (overflowed_) { check_cast_overflow(*overflowed_, max_abs_); }

    // DMA populated the cache already. Both DMA and the last GPU reader are done, so
    // return the upload storage before publishing completion and reusing this slot.
    data_->staging.reset();
    data_->raw.reset();
    data_.reset();
  }

  std::optional<std::size_t> chunk_;
  float max_abs_;
  std::shared_ptr<host_ball_accumulator> output_acc_;
  std::shared_ptr<cast_host_chunk> data_;
  const int* overflowed_;
};

class writeback_job final : public gpu_job {
  friend class build_executor;

 public:
  writeback_job(compute_job_synchronizer& synchronizer,
                build_workspace& workspace,
                std::optional<std::size_t> chunk,
                float max_abs,
                std::shared_ptr<host_ball_accumulator> output_acc,
                std::shared_ptr<cast_host_chunk> data)
    : gpu_job{synchronizer},
      workspace_{workspace},
      chunk_{chunk},
      max_abs_{max_abs},
      output_acc_{std::move(output_acc)},
      data_{std::move(data)}
  {
  }

 private:
  void accept(build_executor& executor) override;

  void execute_impl(raft::resources const&, pipeline_streams streams) override
  {
    if (!data_->unused()) { return; }
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range("gpipnn::writeback_job");
    const auto d2h_stream = streams.writeback;
    // The carve has submitted its final read. Once conversion completes, DMA and that read
    // can use the immutable scoring buffers concurrently.
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(d2h_stream.get(), data_->scoring_ready.value(), cudaEventWaitDefault));
    const auto dest       = workspace_.cache_destination(chunk_);
    const int* overflowed = nullptr;
    if (!data_->overflowed.is_empty()) {
      raft::update_host(dest.overflow, data_->overflowed.data(), 1, d2h_stream);
      overflowed = dest.overflow;
    }
    if (!data_->staging->is_scoring) {
      raft::update_host(dest.scoring, data_->data.data(), data_->data.size(), d2h_stream);
    }
    if (!data_->staging->has_norms) {
      raft::update_host(dest.norms, data_->norms.data(), data_->norms.size(), d2h_stream);
    }
    // The finalizer returns allocations to the upload pool, so its event must also cover
    // outstanding GPU readers even if the D2H completes first.
    RAFT_CUDA_TRY(
      cudaStreamWaitEvent(d2h_stream.get(), data_->readers_done.value(), cudaEventWaitDefault));
    if (data_->slot != nullptr) { data_->slot->event_record(d2h_stream); }
    RAFT_CUDA_TRY(cudaEventRecord(done_.value(), d2h_stream.get()));
    next_job = std::make_unique<host_writeback_finalize>(
      synchronizer_, chunk_, max_abs_, std::move(output_acc_), data_, overflowed);
    data_.reset();
    next_job_ready_ = done_.value();
  }

  build_workspace& workspace_;
  std::optional<std::size_t> chunk_;
  float max_abs_;
  std::shared_ptr<host_ball_accumulator> output_acc_;
  std::shared_ptr<cast_host_chunk> data_;
  cuda_event done_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail