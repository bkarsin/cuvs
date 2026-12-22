/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "out_of_core/jobs_common.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class gpu_data_stager {
  friend class build_executor;

 public:
  virtual void visit(gpu_job&) {}

 protected:
  gpu_data_stager(int64_t count, int64_t start, int64_t size, std::unique_ptr<gpu_job> target_job)
    : start_{start}, size_{size}, target_job_{std::move(target_job)}
  {
    RAFT_EXPECTS(target_job_ != nullptr, "gpipnn: data staging requires a target GPU job");
    RAFT_EXPECTS(start >= 0 && size >= 0 && start <= count && size <= count - start,
                 "gpipnn: data staging range exceeds the source");
  }

  ~gpu_data_stager() = default;

  void execute_impl()
  {
    execute_staging();
    target_job_->load_staged_data(*this);
  }

  const int64_t start_;
  const int64_t size_;

 private:
  virtual void execute_staging() = 0;

  std::unique_ptr<gpu_job> target_job_;
};

class gpu_stage_host_data final : public cpu_job, public gpu_data_stager {
 public:
  // Offsets and lengths are in elements. The source must stay valid until execution ends.
  gpu_stage_host_data(compute_job_synchronizer& synchronizer,
                      raft::host_vector_view<const half, int64_t> source,
                      int64_t start,
                      int64_t size,
                      pinned_pool& pinned_host_pool,
                      cuda::stream_ref allocation_stream,
                      std::unique_ptr<gpu_job> target_job)
    : cpu_job{synchronizer},
      gpu_data_stager{source.extent(0), start, size, std::move(target_job)},
      source_{source},
      pinned_host_pool_{pinned_host_pool},
      allocation_stream_{allocation_stream}
  {
  }

  // Indexed staging is not implemented yet.
  gpu_stage_host_data(compute_job_synchronizer& synchronizer,
                      raft::host_vector_view<const half, int64_t> source,
                      std::span<const id_t>,
                      pinned_pool& pinned_host_pool,
                      cuda::stream_ref allocation_stream,
                      std::unique_ptr<gpu_job> target_job)
    : gpu_stage_host_data{
        synchronizer, source, 0, 0, pinned_host_pool, allocation_stream, std::move(target_job)}
  {
  }

  void accept(build_executor& executor) override;

 private:
  void execute_impl() override { gpu_data_stager::execute_impl(); }

  void execute_staging() override
  {
    if (size_ == 0) { return; }

    auto pinned_mr = out_pinned_resource_.emplace(pinned_host_pool_.resource()).get();
    auto& output =
      out_data_.emplace(static_cast<std::size_t>(size_), allocation_stream_, pinned_mr);
    // The pool allocation must complete before the CPU can write to the buffer.
    RAFT_CUDA_TRY(cudaStreamSynchronize(allocation_stream_.get()));
    std::memcpy(output.data(), source_.data_handle() + start_, output.size() * sizeof(half));
  }

  raft::host_vector_view<const half, int64_t> source_;
  pinned_pool& pinned_host_pool_;
  cuda::stream_ref allocation_stream_;
  // Declare the lease before the buffer so it outlives the buffer.
  std::optional<resource_lease> out_pinned_resource_;
  std::optional<rmm::device_uvector<half>> out_data_;
};

class gpu_stage_dev_data final : public gpu_job, public gpu_data_stager {
 public:
  // The source must stay valid until execution ends.
  gpu_stage_dev_data(compute_job_synchronizer& synchronizer,
                     raft::device_vector_view<const half, int64_t> source,
                     int64_t start,
                     int64_t size,
                     std::unique_ptr<gpu_job> target_job)
    : gpu_job{synchronizer},
      gpu_data_stager{source.extent(0), start, size, std::move(target_job)},
      source_{source}
  {
  }

  void accept(build_executor& executor) override;

 private:
  void execute_impl(raft::resources const&, cuda::stream_ref, cuda::stream_ref) override
  {
    gpu_data_stager::execute_impl();
  }

  void execute_staging() override {}

  void visit(gpu_job&) override
  {
    // The view is not passed to the target job yet.
    [[maybe_unused]] const auto staged_view =
      size_ == 0 ? raft::device_vector_view<const half, int64_t>{}
                 : raft::make_device_vector_view(source_.data_handle() + start_, size_);
  }

  raft::device_vector_view<const half, int64_t> source_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail