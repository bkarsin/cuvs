/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "out_of_core/jobs_common.cuh"

#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class stage_data_job final : public cpu_job {
 public:
  // Offsets and lengths are in elements. The host source must stay valid until execution ends.
  stage_data_job(compute_job_synchronizer& synchronizer,
                 raft::host_vector_view<const half, int64_t> source,
                 int64_t start,
                 int64_t size,
                 pinned_pool& pinned_host_pool,
                 cuda::stream_ref allocation_stream)
    : cpu_job{synchronizer},
      source_{source},
      start_{start},
      size_{size},
      pinned_host_pool_{pinned_host_pool},
      allocation_stream_{allocation_stream}
  {
    const auto count = source.extent(0);
    RAFT_EXPECTS(start >= 0 && size >= 0 && start <= count && size <= count - start,
                 "gpipnn: data staging range exceeds the host source");
  }

  // Indexed staging is not implemented yet.
  stage_data_job(compute_job_synchronizer& synchronizer,
                 raft::host_vector_view<const half, int64_t>,
                 std::span<const id_t>,
                 pinned_pool& pinned_host_pool,
                 cuda::stream_ref allocation_stream)
    : cpu_job{synchronizer},
      pinned_host_pool_{pinned_host_pool},
      allocation_stream_{allocation_stream}
  {
  }

 private:
  void execute_impl() override
  {
    if (size_ == 0) { return; }

    const auto source_range = raft::make_host_vector_view(source_.data_handle() + start_, size_);

    auto pinned_mr = out_pinned_resource_.emplace(pinned_host_pool_.resource()).get();
    auto& output   = out_data_.emplace(source_range.size(), allocation_stream_, pinned_mr);
    // The pool allocation is stream-ordered; wait for it before writing from the CPU.
    RAFT_CUDA_TRY(cudaStreamSynchronize(allocation_stream_.get()));
    std::memcpy(output.data(), source_range.data_handle(), source_range.size() * sizeof(half));
  }

  raft::host_vector_view<const half, int64_t> source_;
  int64_t start_{0};
  int64_t size_{0};
  pinned_pool& pinned_host_pool_;
  cuda::stream_ref allocation_stream_;
  // Declare the lease before the buffer so it outlives the buffer.
  std::optional<resource_lease> out_pinned_resource_;
  std::optional<rmm::device_uvector<half>> out_data_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail