/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "host_ball_accumulator.cuh"
#include "out_of_core/jobs_common.cuh"
#include "out_of_core/resource_management.cuh"

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class ball_gather_finalize final : public cpu_job {
  template <typename DataT>
  friend class build_executor;

 public:
  // Empty carves still finalize, but have no copy buffers to consume.
  ball_gather_finalize(compute_job_synchronizer& synchronizer,
                       std::shared_ptr<host_ball_accumulator> output_acc)
    : cpu_job{synchronizer}, output_acc_{std::move(output_acc)}
  {
  }

  ball_gather_finalize(compute_job_synchronizer& synchronizer,
                       std::shared_ptr<host_ball_accumulator> output_acc,
                       resource_lease&& pinned_resource,
                       rmm::device_uvector<id_t>&& values,
                       rmm::device_uvector<int64_t>&& slot_begin)
    : cpu_job{synchronizer},
      output_acc_{std::move(output_acc)},
      output_{std::in_place,
              std::move(pinned_resource),
              std::move(values),
              std::move(slot_begin)}
  {
  }

 private:
  void accept(build_job_visitor& executor) override;

  void execute_impl() override
  {
    if (!output_) { return; }

    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> finalize_range(
      "gpipnn::ball_gather_finalize CPU work");

    const auto* values     = output_->values.data();
    const auto* slot_begin = output_->slot_begin.data();
    const auto n_slots     = static_cast<int64_t>(output_->slot_begin.size()) - 1;
#pragma omp parallel for num_threads(4)
    for (int64_t slot = 0; slot < n_slots; ++slot) {
      const auto begin = slot_begin[slot];
      const auto size  = slot_begin[slot + 1] - begin;
      if (size == 0) { continue; }
      output_acc_->copy_chunk(
        static_cast<id_t>(slot), values + begin, static_cast<std::size_t>(size));
    }
  }

  struct pinned_output {
    // The lease must outlive the pinned buffers.
    resource_lease pinned_resource;
    rmm::device_uvector<id_t> values;
    // One offset per slot plus a terminal offset giving the valid candidate count.
    rmm::device_uvector<int64_t> slot_begin;
  };

  std::shared_ptr<host_ball_accumulator> output_acc_;
  std::optional<pinned_output> output_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
