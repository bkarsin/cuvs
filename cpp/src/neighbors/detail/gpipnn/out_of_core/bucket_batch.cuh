/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../direct_edge_prune_host.cuh"
#include "../partition.cuh"
#include "back_half.cuh"
#include "bucket_groups.cuh"
#include "host_hash_prune.cuh"
#include "pinned_arena.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * One `bucket_group` on the device: its distinct points' fp16 rows and norms at staged positions
 * `[0, n_unique)`, the global id of each position, and the group's top-level buckets with members
 * named by position.
 */
struct staged_group {
  rmm::device_uvector<half> operand;
  rmm::device_uvector<float> norms;
  rmm::device_uvector<id_t> global_ids;
  runs buckets;
  int64_t n_unique = 0;
  int64_t dim      = 0;

  explicit staged_group(cuda::stream_ref stream)
    : operand(0, stream), norms(0, stream), global_ids(0, stream), buckets(stream)
  {
  }

  /** Hands every buffer to `stream`, which then orders their reuse after the work it runs. */
  void set_stream(cuda::stream_ref stream)
  {
    operand.set_stream(stream);
    norms.set_stream(stream);
    global_ids.set_stream(stream);
    buckets.members.set_stream(stream);
    buckets.offsets.set_stream(stream);
  }

  [[nodiscard]] auto operand_view() const
  {
    return raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      operand.data(), n_unique, dim);
  }
  [[nodiscard]] auto norms_view() const
  {
    return raft::make_device_vector_view<const float, int64_t>(norms.data(), n_unique);
  }
};

/**
 * Stages `bucket_group`s from a host-resident fp16 operand onto the device, one at a time, on a
 * stream of its own, so the caller can stage the next group while it computes on the current.
 *
 * A group's distinct points take positions in the order they first appear among its members, and
 * the members are renamed to those positions, keeping their order, which is all the carve reads.
 * Rows are gathered on the host into two alternating pinned chunks and uploaded from there.
 *
 * The renaming runs in parallel and still gives each point the position of its first appearance:
 * every point keeps the smallest index it is met at, and the positions are a prefix count of the
 * memberships that are their point's first.
 */
class group_stager {
 public:
  group_stager(const index_params& params,
               const half* host_operand,
               int64_t n_rows,
               int64_t dim,
               const cpu_runs& round0,
               const bucket_group_plan& plan,
               int host_threads)
    : host_operand_(host_operand),
      n_rows_(n_rows),
      dim_(dim),
      round0_(round0),
      plan_(plan),
      host_threads_(std::max(1, host_threads)),
      chunk_rows_(std::clamp<int64_t>(kChunkBytes / (dim * static_cast<int64_t>(sizeof(half))),
                                      1,
                                      std::max<int64_t>(1, plan.max_unique))),
      first_(static_cast<size_t>(n_rows), 0u),
      position_(static_cast<size_t>(n_rows))
  {
    RAFT_CUDA_TRY(cudaGetDevice(&device_));
    members_.reserve(plan.max_members);
    globals_.reserve(plan.max_unique);
    is_first_.resize(static_cast<size_t>(plan.max_members) + 1);
    for (auto& c : chunks_) {
      c.reserve(chunk_rows_ * dim);
    }
  }

  /**
   * Stages group `g` with `n_threads` host threads, 0 for the stager's own, returning once it is
   * entirely on the device. Not thread-safe.
   */
  auto stage(int64_t g, int n_threads = 0) -> std::unique_ptr<staged_group>
  {
    const int threads = n_threads > 0 ? n_threads : host_threads_;
    RAFT_CUDA_TRY(cudaSetDevice(device_));
    const cudaStream_t stream = stream_.get();
    const bucket_group& grp   = plan_.groups[g];
    const auto gid            = static_cast<uint32_t>(g + 1);
    const int64_t m_begin     = round0_.h_offsets[grp.run_begin];
    const int64_t m_end       = round0_.h_offsets[grp.run_end];
    const int64_t n_members   = m_end - m_begin;

    // Positions in order of first appearance; every membership renamed to its point's position.
    // A point's entry packs the group that last met it above the first index it was met at.
    id_t* members        = members_.data();
    id_t* globals        = globals_.data();
    const id_t* in       = round0_.h_members.data() + m_begin;
    const uint64_t stamp = static_cast<uint64_t>(gid) << 32;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t i = 0; i < n_members; i++) {
      std::atomic_ref<uint64_t> f(first_[in[i]]);
      const uint64_t mine = stamp | static_cast<uint64_t>(i);
      uint64_t cur        = f.load(std::memory_order_relaxed);
      while ((cur >> 32 != gid || (cur & 0xffffffffu) > static_cast<uint64_t>(i)) &&
             !f.compare_exchange_weak(cur, mine, std::memory_order_relaxed)) {}
    }
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t i = 0; i < n_members; i++) {
      is_first_[i] = (first_[in[i]] & 0xffffffffu) == static_cast<uint64_t>(i) ? 1 : 0;
    }
    // Exclusive prefix over the first-appearance flags, one block per thread.
    std::vector<int64_t> block_sum(static_cast<size_t>(threads) + 1, 0);
    int team = 1;
#pragma omp parallel num_threads(threads)
    {
      const int t      = omp_get_thread_num();
      const int nt     = omp_get_num_threads();
      const int64_t lo = n_members * t / nt;
      const int64_t hi = n_members * (t + 1) / nt;
      int64_t local    = 0;
      for (int64_t i = lo; i < hi; i++) {
        local += is_first_[i];
      }
      block_sum[t + 1] = local;
#pragma omp barrier
#pragma omp single
      {
        team = nt;
        for (int b = 0; b < nt; b++) {
          block_sum[b + 1] += block_sum[b];
        }
      }
      int64_t at = block_sum[t];
      for (int64_t i = lo; i < hi; i++) {
        if (is_first_[i]) {
          position_[in[i]] = static_cast<id_t>(at);
          globals[at]      = in[i];
          at++;
        }
      }
    }
    const int64_t unique = block_sum[team];
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t i = 0; i < n_members; i++) {
      members[i] = position_[in[i]];
    }
    RAFT_EXPECTS(unique == grp.n_unique, "gpipnn: a staged group disagrees with its plan");

    auto out      = std::make_unique<staged_group>(cuda::stream_ref{stream});
    out->n_unique = unique;
    out->dim      = dim_;
    out->operand.resize(unique * dim_, stream);
    out->norms.resize(unique, stream);
    out->global_ids.resize(unique, stream);
    out->buckets.members.resize(n_members, stream);
    raft::copy(out->global_ids.data(), globals, unique, stream);
    raft::copy(out->buckets.members.data(), members, n_members, stream);

    // The buckets' layout, rebased onto the group; bucket ids stay global, which is what seeds
    // each bucket's leader sampling.
    auto& b = out->buckets;
    b.h_offsets.resize(grp.run_end - grp.run_begin + 1);
    for (int64_t r = grp.run_begin; r <= grp.run_end; r++) {
      b.h_offsets[r - grp.run_begin] = round0_.h_offsets[r] - m_begin;
    }
    b.h_bucket.assign(round0_.h_bucket.begin() + grp.run_begin,
                      round0_.h_bucket.begin() + grp.run_end);
    b.offsets.resize(b.h_offsets.size(), stream);
    raft::copy(b.offsets.data(), b.h_offsets.data(), b.h_offsets.size(), stream);

    for (int64_t lo = 0, c = 0; lo < unique; lo += chunk_rows_, c++) {
      auto& buf       = chunks_[c % 2];
      const int64_t n = std::min(chunk_rows_, unique - lo);
      if (c >= 2) { RAFT_CUDA_TRY(cudaEventSynchronize(chunk_done_[c % 2].get())); }
      half* dst = buf.data();
#pragma omp parallel for schedule(static) num_threads(threads)
      for (int64_t r = 0; r < n; r++) {
        std::memcpy(dst + r * dim_,
                    host_operand_ + static_cast<int64_t>(globals[lo + r]) * dim_,
                    static_cast<size_t>(dim_) * sizeof(half));
      }
      raft::copy(out->operand.data() + lo * dim_, dst, n * dim_, stream);
      chunk_done_[c % 2].record(stream);
      h2d_bytes_ += n * dim_ * static_cast<int64_t>(sizeof(half));
    }
    row_norms(out->operand.data(), unique, dim_, out->norms.data(), stream);
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    return out;
  }

  [[nodiscard]] auto h2d_bytes() const -> int64_t { return h2d_bytes_; }

 private:
  static constexpr int64_t kChunkBytes = int64_t{64} << 20;

  const half* host_operand_;
  int64_t n_rows_;
  int64_t dim_;
  const cpu_runs& round0_;
  const bucket_group_plan& plan_;
  int host_threads_;
  int64_t chunk_rows_;
  int device_ = 0;
  std::vector<uint64_t> first_;
  host_vector<id_t> position_;
  host_vector<uint8_t> is_first_;
  pinned_buffer<id_t> members_;
  pinned_buffer<id_t> globals_;
  pinned_buffer<half> chunks_[2];
  timed_event chunk_done_[2];
  owned_stream stream_;
  int64_t h2d_bytes_ = 0;
};

/** Where the bucket-batch stage's time went. */
struct bucket_batch_stats {
  int64_t n_groups     = 0;
  int64_t staged_rows  = 0;
  int64_t h2d_bytes    = 0;
  int64_t budget_bytes = 0;
  double plan_ms       = 0.0;
  /** The device side waiting for the next group to finish staging. */
  double stage_wait_ms = 0.0;
  double carve_ms      = 0.0;
  double join_ms       = 0.0;
  ooc_back_half_stats back;
  double wall_ms = 0.0;
};

/**
 * Device memory the bucket-batch stage may plan its groups into: what is free, less a margin for
 * the HashPrune pipeline's reduced batches and for allocations outside rmm.
 */
inline auto default_bucket_budget_bytes() -> int64_t
{
  size_t free_bytes = 0, total_bytes = 0;
  RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  constexpr int64_t kMargin = int64_t{512} << 20;
  return std::max<int64_t>(0, static_cast<int64_t>(free_bytes * 0.95) - kMargin);
}

/**
 * The most rows a group planned into `budget_bytes` can stage, which bounds the leaf join's
 * batches and so HashPrune's pinned staging: a group's rows are counted twice in its budget.
 */
inline auto bucket_batch_rows(int64_t budget_bytes, int64_t dim, int64_t n_rows) -> int64_t
{
  return std::clamp<int64_t>(budget_bytes / (2 * bucket_row_bytes(dim)), 1, n_rows);
}

/**
 * Everything `build_graph` does after round 0, from a host-resident fp16 operand: the rest of the
 * carve and the leaf join a group of top-level buckets at a time (see `plan_bucket_groups`), with
 * only that group's rows on the device, HashPrune into host reservoirs, and the staged prune into
 * a host graph.
 *
 * Every step after round 0 is local to a top-level bucket, and a group is a contiguous range of
 * them carved with its points' global ids as the top-k's tie-break, so each group's leaves are
 * the ones the whole-dataset carve gives those buckets, in the same order. Feeding the groups to
 * one `hash_prune_pipeline` in order then gives `build_graph`'s reservoirs, prune order and graph.
 *
 * Staging the next group overlaps carving and joining the current one. `budget_bytes`, 0 for
 * `default_bucket_budget_bytes`, is the device memory the groups are planned into; an `arena`
 * passed in must have been sized for it, by `ooc_back_half_pinned_bytes` with
 * `bucket_batch_rows`.
 */
inline void build_graph_bucket_batched(raft::resources const& res,
                                       const index_params& params,
                                       const half* host_operand,
                                       int64_t n_rows,
                                       int64_t dim,
                                       const cpu_runs& round0,
                                       raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                       pinned_arena* arena                   = nullptr,
                                       host_accumulator_prefetch* reservoirs = nullptr,
                                       int64_t budget_bytes                  = 0,
                                       bucket_batch_stats* stats             = nullptr)
{
  using clock   = std::chrono::steady_clock;
  const auto ms = [](clock::time_point a) {
    return std::chrono::duration<double, std::milli>(clock::now() - a).count();
  };
  const auto wall_start = clock::now();
  bucket_batch_stats local;
  auto& st          = stats != nullptr ? *stats : local;
  const auto stream = raft::resource::get_cuda_stream(res);
  const bool dry    = raft::resource::get_dry_run_flag(res);
  if (budget_bytes <= 0) { budget_bytes = default_bucket_budget_bytes(); }
  st.budget_bytes = budget_bytes;

  auto t0 = clock::now();
  const auto plan =
    plan_bucket_groups(params, n_rows, dim, round0, budget_bytes, dry, default_host_threads());
  st.plan_ms += ms(t0);
  st.n_groups = static_cast<int64_t>(plan.groups.size());

  if (dry) {
    int64_t largest = 0;
    for (const auto& g : plan.groups) {
      largest = std::max(largest, g.bytes);
    }
    {
      rmm::device_uvector<char> group(largest, stream);
    }
    ooc_back_half_dry_run(res, params, n_rows, params.max_leaf_size);
    return;
  }

  const int64_t batch_rows = bucket_batch_rows(budget_bytes, dim, n_rows);
  std::optional<pinned_arena> own_arena;
  if (arena == nullptr) {
    arena = &own_arena.emplace(
      ooc_back_half_pinned_bytes(params, n_rows, params.max_leaf_size, batch_rows));
  }
  const int host_threads = default_host_threads();
  const auto hash_bits   = static_cast<int32_t>(params.hash_bits);
  const auto planes      = make_sketch_planes(res, dim, hash_bits, params.seed + 7);
  hash_prune_pipeline pipeline(
    res, params, n_rows, host_threads, &st.back.hash_prune, arena, reservoirs, batch_rows);
  group_stager stager(
    params, host_operand, n_rows, dim, round0, plan, std::max(2, host_threads / 4));

  const auto n_groups = static_cast<int64_t>(plan.groups.size());
  std::future<std::unique_ptr<staged_group>> next;
  if (n_groups > 0) {
    // Nothing else is running yet, so the first group takes every host thread.
    next =
      std::async(std::launch::async, [&stager] { return stager.stage(0, default_host_threads()); });
  }
  for (int64_t g = 0; g < n_groups; g++) {
    t0       = clock::now();
    auto cur = next.get();
    st.stage_wait_ms += ms(t0);
    if (g + 1 < n_groups) {
      next = std::async(std::launch::async, [&stager, g] { return stager.stage(g + 1); });
    }
    cur->set_stream(stream);
    st.staged_rows += cur->n_unique;

    t0 = clock::now();
    carve_stats cstats;
    auto leaves = ball_carve(res,
                             cur->operand_view(),
                             cur->norms_view(),
                             params,
                             cstats,
                             std::move(cur->buckets),
                             cur->global_ids.data());
    raft::resource::sync_stream(res);
    st.carve_ms += ms(t0);

    t0 = clock::now();
    // The group's rows are sketched once; every membership's sketch is its row's.
    rmm::device_uvector<float> sketches(cur->n_unique * hash_bits, stream);
    sketch_rows(
      res, cur->operand_view(), nullptr, cur->n_unique, planes.data(), hash_bits, sketches.data());
    pipeline.feed(cur->operand_view(),
                  cur->norms_view(),
                  leaves,
                  cur->global_ids.data(),
                  ooc_batch_members(params, cur->n_unique, params.max_leaf_size),
                  sketches.data());
    raft::resource::sync_stream(res);
    st.join_ms += ms(t0);
  }
  st.h2d_bytes = stager.h2d_bytes();

  prune_from_host_reservoirs(res, params, pipeline.finish(), graph, *arena, &st.back);
  st.wall_ms += ms(wall_start);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
