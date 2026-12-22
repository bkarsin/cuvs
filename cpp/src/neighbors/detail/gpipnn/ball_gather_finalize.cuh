/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "common.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

struct ball_carve_round;

class ball_gather_finalize final : public cpu_job {
 public:
  ball_gather_finalize(compute_job_synchronizer& synchronizer,
                       ball_carve_round& output_round,
                       resource_lease&& pinned_resource,
                       rmm::device_uvector<id_t>&& values,
                       rmm::device_uvector<int64_t>&& slot_begin)
    : cpu_job{synchronizer},
      output_round_{output_round},
      pinned_resource_{std::move(pinned_resource)},
      values_{std::move(values)},
      slot_begin_{std::move(slot_begin)}
  {
  }

 private:
  void execute_impl() override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> finalize_range(
      "gpipnn::ball_gather_finalize CPU work");
  }

  ball_carve_round& output_round_;

  // The lease must outlive the pinned buffers.
  resource_lease pinned_resource_;
  rmm::device_uvector<id_t> values_;
  // One offset per slot plus a terminal offset giving the valid candidate count.
  rmm::device_uvector<int64_t> slot_begin_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
