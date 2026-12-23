/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "build_workspace.cuh"
#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "fused_leaf_topk.cuh"
#include "hash_prune.cuh"
#include "host_ball_accumulator.cuh"
#include "leaf.cuh"
#include "out_of_core/jobs_common.cuh"
#include "partition.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class pipnn_completion_job final : public gpu_job {
 public:
  pipnn_completion_job(compute_job_synchronizer& synchronizer,
                       std::shared_ptr<const host_ball_accumulator> input_acc,
                       const index_params& params,
                       build_workspace& workspace)
    : gpu_job{synchronizer},
      input_acc_{std::move(input_acc)},
      params_{params},
      workspace_{workspace}
  {
  }

 private:
  void restore_host_scoring(cuda::stream_ref stream)
  {
    // Only round 0 is streamed today. The remaining carve, join, and prune stages still
    // operate on one device dataset, so restore it from the cached conversions and norms.
    auto& storage     = *workspace_.storage;
    const auto n_rows = workspace_.n_rows;
    const auto dim    = workspace_.dim;
    for (std::size_t chunk = 0; chunk < workspace_.n_chunks; ++chunk) {
      RAFT_EXPECTS(workspace_.cache_ready(chunk).load(std::memory_order_acquire),
                   "gpipnn: round 0 scoring cache is incomplete");
    }
    storage.half_storage.resize(n_rows * dim, stream);
    storage.norms.resize(n_rows, stream);
    const auto cache = workspace_.cache_destination(0);
    if (cache.scoring != nullptr) {
      raft::update_device(storage.half_storage.data(), cache.scoring, n_rows * dim, stream);
    } else {
      // An unnormalized half source needs no vector writeback. Its original host memory
      // may be pageable, so keep its upload split into bounded transfers.
      const auto* source = workspace_.host_half_source();
      for (std::size_t chunk = 0; chunk < workspace_.n_chunks; ++chunk) {
        const auto rows   = workspace_.range(chunk);
        const auto offset = rows.begin * dim;
        raft::update_device(
          storage.half_storage.data() + offset, source + offset, rows.size * dim, stream);
      }
    }
    raft::update_device(storage.norms.data(), cache.norms, n_rows, stream);
    workspace_.host_cache->release_after_upload(stream);
    workspace_.scoring_view =
      raft::make_device_matrix_view<const half, int64_t>(storage.half_storage.data(), n_rows, dim);
    workspace_.norms_view =
      raft::make_device_vector_view<const float, int64_t>(storage.norms.data(), n_rows);
  }

  void execute_impl(raft::resources const& compute_res, pipeline_streams) override
  {
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> completion_range(
      "gpipnn::pipnn_completion_job");
    const auto stream = raft::resource::get_cuda_stream(compute_res).get();
    // Returning allocations to their per-slot pools is sufficient while streaming, but those
    // pools still reserve their high-water mark from RAFT's workspace. No round-0 jobs can use
    // them after the final accumulator reference is released.
    workspace_.storage->device_buffer.reset();
    workspace_.storage->leader_scoring.reset();
    if (workspace_.host_source) { restore_host_scoring(stream); }
    const auto scoring_view = *workspace_.scoring_view;
    const auto norms_view   = *workspace_.norms_view;
    const int64_t n_rows    = scoring_view.extent(0);
    // The leaf join merges candidate records into HashPrune's reservoir in batches.
    auto acc = make_accumulator(compute_res, n_rows, params_.max_candidates);

    carve_stats stats;
    auto leaves =
      ball_carve(compute_res, scoring_view, norms_view, params_, stats, input_acc_.get());
    RAFT_LOG_DEBUG(
      "gpipnn: %ld leaves over %ld memberships after %ld rounds (%ld chopped, %ld merged, %ld "
      "still oversized)",
      leaves.count(),
      leaves.total(),
      stats.rounds_run,
      stats.chopped_runs,
      stats.merged_runs,
      stats.oversized_left);

    const auto leaf_degree = static_cast<int64_t>(params_.leaf_degree);
    const auto hash_bits   = static_cast<int32_t>(params_.hash_bits);

    auto sketches = compute_sketches(compute_res, scoring_view, hash_bits, params_.seed + 7);
    auto sketches_view =
      raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
    rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);

    constexpr int64_t kAutoLeafBatchBytesPerRow = 256;
    constexpr int64_t kMinLeafBatchBytes        = int64_t{512} << 20;
    constexpr int64_t kMaxLeafBatchBytes        = int64_t{6} << 30;
    const int64_t budget =
      params_.leaf_batch_mib > 0
        ? static_cast<int64_t>(params_.leaf_batch_mib) << 20
        : std::clamp(n_rows * kAutoLeafBatchBytesPerRow, kMinLeafBatchBytes, kMaxLeafBatchBytes);
    const int64_t per_member =
      leaf_degree * 2 * static_cast<int64_t>(sizeof(uint64_t) + sizeof(id_t)) * 2;
    const int64_t max_members = std::max<int64_t>(1, budget / per_member);

    int64_t n_batches = 0;
    int64_t n_records = 0;
    for (int64_t lo = 0; lo < leaves.count();) {
      int64_t hi      = lo;
      int64_t members = 0;
      while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
        members += leaves.size_of(hi);
        hi++;
      }
      auto records =
        leaf_pick_range(compute_res, scoring_view, norms_view, leaves, leaf_degree, lo, hi);
      n_records += records.n_valid;
      hash_prune_merge(compute_res, sketches_view, records, params_, row_begin, acc);
      lo = hi;
      n_batches++;
    }
    RAFT_LOG_DEBUG("gpipnn: %ld candidate edge records over %ld leaf batches (<= %ld members each)",
                   n_records,
                   n_batches,
                   max_members);

    sketches.resize(0, stream);
    sketches.shrink_to_fit(stream);
    row_begin.resize(0, stream);
    row_begin.shrink_to_fit(stream);
    acc.release_hashes(stream);

    auto prune_order = build_prune_order(compute_res, leaves, n_rows);
    leaves.members.resize(0, stream);
    leaves.members.shrink_to_fit(stream);
    raft::resource::sync_stream(compute_res);

    const auto elapsed_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - workspace_.build_start)
        .count();
    log_message("GPiPNN work before direct edge prune completed in ", elapsed_seconds, " seconds");

    const auto* order =
      static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr;
    direct_edge_prune(compute_res, acc, params_, workspace_.graph, order);
    raft::resource::sync_stream(compute_res);
  }

  std::shared_ptr<const host_ball_accumulator> input_acc_;
  const index_params& params_;
  build_workspace& workspace_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
