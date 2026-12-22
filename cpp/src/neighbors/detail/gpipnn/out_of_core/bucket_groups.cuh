/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../leaf.cuh"
#include "../partition.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/error.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * Consecutive top-level buckets `[run_begin, run_end)` of round 0's runs, carved and joined on the
 * device together. Each point is staged once per group however many of its buckets the group
 * holds, so `n_unique` is the rows staged and `n_members` the memberships carved.
 */
struct bucket_group {
  int64_t run_begin = 0;
  int64_t run_end   = 0;
  int64_t n_members = 0;
  int64_t n_unique  = 0;
  /** `bucket_group_bytes` for this group. */
  int64_t bytes = 0;
};

/** How round 0's buckets were grouped, with the bucket-size spread the grouping had to absorb. */
struct bucket_group_plan {
  std::vector<bucket_group> groups;
  int64_t budget_bytes = 0;
  int64_t n_buckets    = 0;
  int64_t max_bucket   = 0;
  double mean_bucket   = 0.0;
  /** Largest `n_unique` and `n_members` of any group, which staging buffers are sized by. */
  int64_t max_unique  = 0;
  int64_t max_members = 0;
};

/** Device bytes one staged row takes: its fp16 operand row, its norm and its global id. */
inline auto bucket_row_bytes(int64_t dim) -> int64_t
{
  return dim * static_cast<int64_t>(sizeof(half)) + static_cast<int64_t>(sizeof(float)) +
         static_cast<int64_t>(sizeof(id_t));
}

/**
 * Device bytes a group of `n_unique` staged rows and `n_members` memberships peaks at, counting
 * the next group's rows, which upload while this one computes, as the same size again. The rows'
 * sketches exist only for the group being computed, and only once its carve is done.
 *
 * Past the staged rows, the carve and the leaf join run one after the other. The carve's peak is
 * per membership once round 1 has fanned the buckets out: each pair's sort keys, values and their
 * sort buffers, its top-k selection and its slot in the output runs, about 32 bytes, plus the
 * input runs. The leaf join keeps the leaves, 4 bytes per membership, and runs batches of at most
 * `leaf_batch_budget_bytes`, or of the whole group's leaves when they come to less, two of which
 * can be live while the host merge pipeline holds one.
 */
inline auto bucket_group_bytes(const index_params& params,
                               int64_t dim,
                               int64_t n_unique,
                               int64_t n_members) -> int64_t
{
  constexpr int64_t kCarveBytesPerMembership = 32;
  const auto f1                              = static_cast<int64_t>(params.fanout_level1);
  const auto k                               = static_cast<int64_t>(params.leaf_degree);
  const int64_t rows                         = n_unique * bucket_row_bytes(dim);
  const int64_t fanned                       = n_members * f1;
  const int64_t carve                        = fanned * kCarveBytesPerMembership + n_members * 4;
  // What `hashed_batch_max_members` charges a leaf member: its records, their sort and their
  // reduction, its sketch, and its selections.
  const int64_t per_member =
    k * 2 * (2 * 2 * 8 + 10) + static_cast<int64_t>(params.hash_bits) * 4 + k * 12;
  const int64_t batch    = std::min(leaf_batch_budget_bytes(params, n_unique), fanned * per_member);
  const int64_t sketches = n_unique * static_cast<int64_t>(params.hash_bits) * 4;
  const int64_t join     = fanned * 4 + 2 * batch + sketches;
  return 2 * rows + std::max(carve, join);
}

/**
 * Groups round 0's buckets, in order, into `bucket_group`s whose `bucket_group_bytes` stays within
 * `budget_bytes`, each as large as that allows.
 *
 * Groups are contiguous bucket ranges taken in order, so the leaves they carve, numbered in group
 * order, come out in the order the in-core carve gives them.
 *
 * Distinct points are counted with one stamp per point, the group that last staged it, claimed
 * by atomic exchange from `n_threads` threads; a bucket never names a point twice, so the counts
 * are the serial ones. Under a dry run round 0 lays its buckets out without their members, so
 * every membership is counted as its own row, an upper bound.
 *
 * Fails if a bucket alone exceeds the budget: it could only be carved by splitting it, which the
 * bucket boundaries the carve keeps rule out. More round 0 leaders make the buckets smaller.
 */
inline auto plan_bucket_groups(const index_params& params,
                               int64_t n_rows,
                               int64_t dim,
                               const cpu_runs& round0,
                               int64_t budget_bytes,
                               bool dry_run  = false,
                               int n_threads = 1) -> bucket_group_plan
{
  bucket_group_plan plan;
  plan.budget_bytes    = budget_bytes;
  const int64_t n_runs = round0.count();
  plan.n_buckets       = n_runs;
  plan.mean_bucket =
    n_runs > 0 ? static_cast<double>(round0.total()) / static_cast<double>(n_runs) : 0.0;
  for (int64_t r = 0; r < n_runs; r++) {
    plan.max_bucket = std::max(plan.max_bucket, round0.size_of(r));
  }

  std::vector<uint32_t> stamp(dry_run ? 0 : static_cast<size_t>(n_rows), 0u);
  uint32_t group_id = 1;
  // Points of run `r` not yet staged by the group stamped `id`, stamping them as it goes.
  auto add_run = [&](int64_t r, uint32_t id) -> int64_t {
    if (dry_run) { return round0.size_of(r); }
    int64_t fresh = 0;
#pragma omp parallel for schedule(static) reduction(+ : fresh) num_threads(n_threads)
    for (int64_t i = round0.h_offsets[r]; i < round0.h_offsets[r + 1]; i++) {
      std::atomic_ref<uint32_t> s(stamp[round0.h_members[i]]);
      if (s.exchange(id, std::memory_order_relaxed) != id) { fresh++; }
    }
    return fresh;
  };

  bucket_group cur;
  auto close = [&] {
    plan.max_unique  = std::max(plan.max_unique, cur.n_unique);
    plan.max_members = std::max(plan.max_members, cur.n_members);
    plan.groups.push_back(cur);
  };
  for (int64_t r = 0; r < n_runs; r++) {
    const int64_t size  = round0.size_of(r);
    const int64_t fresh = add_run(r, group_id);
    const int64_t bytes =
      bucket_group_bytes(params, dim, cur.n_unique + fresh, cur.n_members + size);
    if (bytes <= budget_bytes || cur.run_end == cur.run_begin) {
      cur.run_end = r + 1;
      cur.n_unique += fresh;
      cur.n_members += size;
      cur.bytes = bytes;
      if (bytes <= budget_bytes) { continue; }
    } else {
      // The bucket opens the next group instead, whose stamp it has not been counted under.
      close();
      group_id++;
      const int64_t alone = add_run(r, group_id);
      cur = bucket_group{r, r + 1, size, alone, bucket_group_bytes(params, dim, alone, size)};
      if (cur.bytes <= budget_bytes) { continue; }
    }
    RAFT_FAIL(
      "gpipnn: top-level bucket %ld holds %ld points, which needs about %.2f GiB of device memory "
      "to carve and join, more than the %.2f GiB available for it. Raise max_leaders (now %u) so "
      "round 0 makes smaller buckets.",
      static_cast<long>(r),
      static_cast<long>(size),
      static_cast<double>(cur.bytes) / static_cast<double>(1 << 30),
      static_cast<double>(budget_bytes) / static_cast<double>(1 << 30),
      params.max_leaders);
  }
  if (cur.run_end > cur.run_begin) { close(); }
  return plan;
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
