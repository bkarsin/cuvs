/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/sort.h>

#include <algorithm>
#include <optional>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * Candidate edges produced by the leaf phase, in the exact form HashPrune consumes.
 *
 * The hash is deliberately not carried here: it is a pure function of (owner, target) via the
 * LSH sketches, so recomputing it inside the merge kernel is cheaper than widening every record
 * and dragging the extra bytes through the sort.
 */
struct edge_records {
  /** make_sort_key(owner, dist), so sorting groups by owner and orders by distance. */
  rmm::device_uvector<uint64_t> keys;
  rmm::device_uvector<id_t> targets;
  /** Number of leading entries that are real; the rest are kInvalidKey padding. */
  int64_t n_valid;

  explicit edge_records(cuda::stream_ref stream) : keys(0, stream), targets(0, stream), n_valid(0)
  {
  }
};

/**
 * Turns each selected leaf-mate into a pair of records, one per direction.
 *
 * Adding reverse edges makes selection asymmetric which more closely matches real-world dataset
 * conditions.
 *
 * `keep`, when given, holds a keep flag per record slot (see `leaf_occlusion_keep`); slots not
 * flagged 1 are written as padding.
 */
RAFT_KERNEL emit_edge_records_kernel(const id_t* __restrict__ members,
                                     const id_t* __restrict__ sel_ids,
                                     const float* __restrict__ sel_dists,
                                     int64_t n_members,
                                     int64_t k,
                                     const uint8_t* __restrict__ keep,
                                     uint64_t* __restrict__ keys,
                                     id_t* __restrict__ targets)
{
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_members * k) { return; }

  const id_t owner  = members[i / k];
  const id_t target = sel_ids[i];
  const float dist  = sel_dists[i];

  const int64_t fwd = i * 2;
  const int64_t rev = fwd + 1;
  if (target == kInvalidId || target == owner) {
    keys[fwd]    = kInvalidKey;
    keys[rev]    = kInvalidKey;
    targets[fwd] = kInvalidId;
    targets[rev] = kInvalidId;
    return;
  }
  const bool keep_fwd = keep == nullptr || keep[fwd] == 1;
  const bool keep_rev = keep == nullptr || keep[rev] == 1;
  keys[fwd]           = keep_fwd ? make_sort_key(owner, dist) : kInvalidKey;
  targets[fwd]        = keep_fwd ? target : kInvalidId;
  keys[rev]           = keep_rev ? make_sort_key(target, dist) : kInvalidKey;
  targets[rev]        = keep_rev ? owner : kInvalidId;
}

/** Bytes the leaf join's candidate buffers may take per range. */
inline auto leaf_batch_budget_bytes(const index_params& params, int64_t n_rows) -> int64_t
{
  // Candidate buffer budget per row when `index_params::leaf_batch_mib` is left on auto, with a
  // floor and ceiling on the result: one batch for small builds, a bounded reservation for large.
  constexpr int64_t kAutoLeafBatchBytesPerRow = 256;
  constexpr int64_t kMinLeafBatchBytes        = int64_t{512} << 20;
  constexpr int64_t kMaxLeafBatchBytes        = int64_t{6} << 30;

  return params.leaf_batch_mib > 0
           ? static_cast<int64_t>(params.leaf_batch_mib) << 20
           : std::clamp(n_rows * kAutoLeafBatchBytesPerRow, kMinLeafBatchBytes, kMaxLeafBatchBytes);
}

/**
 * Leaf members one range may carry so the candidate buffer stays inside its budget.
 *
 * A member emits `leaf_degree` selected neighbours, each becoming a forward and a reverse record
 * of `sizeof(key) + sizeof(target)` bytes, and the radix sort needs a second buffer of the same
 * size. Never returns less than 1, so a single oversized leaf still makes progress.
 */
inline auto leaf_batch_max_members(const index_params& params, int64_t n_rows, int64_t leaf_degree)
  -> int64_t
{
  const int64_t per_member =
    leaf_degree * 2 * static_cast<int64_t>(sizeof(uint64_t) + sizeof(id_t)) * 2;
  return std::max<int64_t>(1, leaf_batch_budget_bytes(params, n_rows) / per_member);
}

/**
 * Each member's `k` nearest leaf-mates over leaves `[leaf_begin, leaf_end)`, as `leaf_pick_range`
 * selects them.
 *
 * `slots`, when requested, holds each selection's position among the range's members, which is
 * what lets a caller find a target's per-member data without a global lookup.
 *
 * `salt_ids`, for leaves over a staged subset of the dataset, maps the members' positions to
 * their global ids; see `segmented_topk`.
 */
struct leaf_selection {
  /** Offset of the range's first member in `leaves.members`. */
  int64_t base      = 0;
  int64_t n_members = 0;
  rmm::device_uvector<id_t> ids;
  rmm::device_uvector<float> dists;
  rmm::device_uvector<id_t> slots;

  explicit leaf_selection(cuda::stream_ref stream)
    : ids(0, stream), dists(0, stream), slots(0, stream)
  {
  }
};

inline auto leaf_range_select(
  raft::resources const& res,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  raft::device_vector_view<const float, int64_t> norms,
  const runs& leaves,
  int64_t k,
  int64_t leaf_begin,
  int64_t leaf_end,
  bool with_slots,
  const id_t* salt_ids = nullptr) -> leaf_selection
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  leaf_selection sel(stream);
  if (leaf_begin >= leaf_end) { return sel; }

  const int64_t base      = leaves.h_offsets[leaf_begin];
  const int64_t n_members = leaves.h_offsets[leaf_end] - base;
  sel.base                = base;
  sel.n_members           = n_members;
  if (n_members == 0) { return sel; }

  // Chunk each leaf's queries so a single segment's operands and score matrix cannot exceed the
  // L2 cache budget. Chunks of a leaf all score against the whole leaf, so the leaf size is both
  // the candidate count and the chunk ceiling.
  const int64_t budget = l2_cache_bytes();
  const int64_t dim    = dataset.extent(1);
  std::vector<segment> segments;
  for (int64_t i = leaf_begin; i < leaf_end; i++) {
    const int64_t begin = leaves.h_offsets[i] - base;
    const int64_t size  = leaves.size_of(i);
    if (size < 2) { continue; }
    const int64_t max_chunk = std::min(max_query_chunk(budget, size, dim), size);
    for (int64_t q = 0; q < size; q += max_chunk) {
      segments.push_back(segment{begin + q, std::min(max_chunk, size - q), begin, size});
    }
  }

  sel.ids.resize(n_members * k, stream);
  sel.dists.resize(n_members * k, stream);
  raft::matrix::fill(res,
                     raft::make_device_vector_view<id_t, int64_t>(
                       sel.ids.data(), static_cast<int64_t>(sel.ids.size())),
                     kInvalidId);
  std::optional<raft::device_matrix_view<id_t, int64_t, raft::row_major>> slots_view;
  if (with_slots) {
    sel.slots.resize(n_members * k, stream);
    slots_view = raft::make_device_matrix_view<id_t, int64_t>(sel.slots.data(), n_members, k);
  }

  const id_t* members = leaves.members.data() + base;
  auto members_view   = raft::make_device_vector_view<const id_t, int64_t>(members, n_members);
  segmented_topk(res,
                 dataset,
                 norms,
                 members_view,
                 members_view,
                 segments,
                 k,
                 true,
                 raft::make_device_matrix_view<id_t, int64_t>(sel.ids.data(), n_members, k),
                 raft::make_device_matrix_view<float, int64_t>(sel.dists.data(), n_members, k),
                 slots_view,
                 rmm::mr::get_current_device_resource_ref(),
                 salt_ids);
  return sel;
}

/** Most entries of one member's in-leaf list the occlusion walk keeps, which bounds hubs. */
inline constexpr int32_t kLeafOcclusionKeepCap = 32;

/** One entry of a member's symmetric in-leaf neighbour list. */
struct leaf_adj_entry {
  float dist;
  id_t target;
  /** The target's position among the range's members, where its own list starts. */
  int32_t target_pos;
  /** The record slot this entry is emitted as: `2 * selection` forward, `+ 1` reverse. */
  int32_t record;
};

/**
 * Writes each selection's two entries, forward into its owner's list and reverse into its
 * target's, at fixed slots, keyed by (list owner, target) for the first sort.
 */
RAFT_KERNEL leaf_adj_fill_kernel(const id_t* __restrict__ members,
                                 const id_t* __restrict__ sel_ids,
                                 const id_t* __restrict__ sel_slots,
                                 const float* __restrict__ sel_dists,
                                 int64_t n_members,
                                 int64_t k,
                                 uint64_t* __restrict__ keys,
                                 leaf_adj_entry* __restrict__ entries)
{
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_members * k) { return; }
  const auto owner_pos = static_cast<int32_t>(i / k);
  const id_t owner     = members[owner_pos];
  const id_t target    = sel_ids[i];
  const int64_t fwd    = i * 2;
  const int64_t rev    = fwd + 1;
  if (target == kInvalidId || target == owner) {
    keys[fwd] = kInvalidKey;
    keys[rev] = kInvalidKey;
    return;
  }
  const auto target_pos = static_cast<int32_t>(sel_slots[i]);
  const float dist      = sel_dists[i];
  keys[fwd]             = (static_cast<uint64_t>(owner_pos) << 32) | target;
  entries[fwd]          = {dist, target, target_pos, static_cast<int32_t>(fwd)};
  keys[rev]             = (static_cast<uint64_t>(target_pos) << 32) | owner;
  entries[rev]          = {dist, owner, owner_pos, static_cast<int32_t>(rev)};
}

/** Re-keys the target-sorted entries by (list owner, distance) for the stable second sort. */
RAFT_KERNEL leaf_adj_dist_key_kernel(const uint64_t* __restrict__ by_target_keys,
                                     const leaf_adj_entry* __restrict__ by_target,
                                     int64_t n,
                                     uint64_t* __restrict__ keys)
{
  const int64_t e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) { return; }
  const uint64_t k = by_target_keys[e];
  if (k == kInvalidKey) {
    keys[e] = kInvalidKey;
    return;
  }
  const uint32_t bits = __float_as_uint(fmaxf(by_target[e].dist, 0.0f));
  keys[e]             = (k & ~uint64_t{0xffffffffu}) | bits;
}

/** Start of each member's list in the owner-grouped entries. */
RAFT_KERNEL leaf_adj_offsets_kernel(const uint64_t* __restrict__ keys,
                                    int64_t n,
                                    int64_t n_members,
                                    int32_t* __restrict__ offsets)
{
  const int64_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u > n_members) { return; }
  const uint64_t want = static_cast<uint64_t>(u) << 32;
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (keys[mid] < want) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  offsets[u] = static_cast<int32_t>(lo);
}

/**
 * The alpha-occlusion walk of `direct_edge_prune_kernel`, over one member's symmetric in-leaf
 * list in distance order: q is occluded by an already kept p* that lists q itself, when
 * d(u, q) > alpha * d(p*, q). A target already kept is not kept again, and at most
 * `kLeafOcclusionKeepCap` entries are kept. If fewer than `floor` survive, the nearest occluded
 * entries of targets not yet kept are taken back.
 *
 * `keep` ends 1 for a kept record and 0 or 2 for a dropped one (2 marks a repeat of a kept target,
 * never taken back).
 */
RAFT_KERNEL leaf_occlusion_kernel(const int32_t* __restrict__ offsets,
                                  const leaf_adj_entry* __restrict__ by_dist,
                                  const leaf_adj_entry* __restrict__ by_target,
                                  int64_t n_members,
                                  float alpha,
                                  int32_t floor,
                                  uint8_t* __restrict__ keep)
{
  const int64_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= n_members) { return; }
  const leaf_adj_entry* list = by_dist + offsets[u];
  const int32_t n            = offsets[u + 1] - offsets[u];
  int32_t kept[kLeafOcclusionKeepCap];
  int32_t n_kept = 0;
  for (int32_t a = 0; a < n; a++) {
    const leaf_adj_entry q = list[a];
    bool repeat            = false;
    for (int32_t b = 0; b < n_kept && !repeat; b++) {
      repeat = list[kept[b]].target == q.target;
    }
    if (repeat) {
      keep[q.record] = 2;
      continue;
    }
    bool occluded = n_kept >= kLeafOcclusionKeepCap;
    for (int32_t b = 0; b < n_kept && !occluded; b++) {
      const int32_t star       = list[kept[b]].target_pos;
      const leaf_adj_entry* ws = by_target + offsets[star];
      int32_t lo = 0, hi = offsets[star + 1] - offsets[star];
      while (lo < hi) {
        const int32_t mid = (lo + hi) / 2;
        if (ws[mid].target < q.target) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo < offsets[star + 1] - offsets[star] && ws[lo].target == q.target) {
        occluded = q.dist > alpha * ws[lo].dist;
      }
    }
    keep[q.record] = occluded ? 0 : 1;
    if (!occluded) { kept[n_kept++] = a; }
  }
  for (int32_t a = 0; a < n && n_kept < floor; a++) {
    if (keep[list[a].record] != 0) { continue; }
    bool repeat = false;
    for (int32_t b = 0; b < n_kept && !repeat; b++) {
      repeat = list[kept[b]].target == list[a].target;
    }
    if (!repeat) {
      keep[list[a].record] = 1;
      kept[n_kept++]       = a;
    }
  }
}

/**
 * Prunes the in-leaf edges of a range's selection before they become records.
 *
 * Each member's candidates are its selected leaf-mates plus every leaf-mate that selected it,
 * which is exactly the set of records the emit kernels write for it, and every pair among them
 * that the selection holds carries its distance. The walk of `leaf_occlusion_kernel` then keeps a
 * diverse subset of each list using only those distances, so nothing is recomputed and the result
 * depends on the leaf alone. At least `k` of a member's records always survive.
 *
 * @return a flag per record slot, `n_members * k * 2`, 1 where the record is kept
 */
inline auto leaf_occlusion_keep_global(raft::resources const& res,
                                       const id_t* members,
                                       const leaf_selection& sel,
                                       int64_t k,
                                       float alpha) -> rmm::device_uvector<uint8_t>
{
  auto stream             = raft::resource::get_cuda_stream(res).get();
  auto policy             = raft::resource::get_thrust_policy(res);
  const int64_t n_members = sel.n_members;
  const int64_t n         = n_members * k * 2;
  rmm::device_uvector<uint8_t> keep(n, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(keep.data(), 0, keep.size(), stream));

  rmm::device_uvector<uint64_t> keys(n, stream);
  rmm::device_uvector<leaf_adj_entry> by_target(n, stream);
  constexpr int64_t kThreads = 256;
  raft::launch_kernel(res,
                      (n_members * k + kThreads - 1) / kThreads,
                      kThreads,
                      leaf_adj_fill_kernel,
                      members,
                      sel.ids.data(),
                      sel.slots.data(),
                      sel.dists.data(),
                      n_members,
                      k,
                      keys.data(),
                      by_target.data());
  thrust::stable_sort_by_key(policy, keys.data(), keys.data() + n, by_target.data());

  rmm::device_uvector<uint64_t> dist_keys(n, stream);
  rmm::device_uvector<leaf_adj_entry> by_dist(n, stream);
  raft::launch_kernel(res,
                      (n + kThreads - 1) / kThreads,
                      kThreads,
                      leaf_adj_dist_key_kernel,
                      keys.data(),
                      by_target.data(),
                      n,
                      dist_keys.data());
  raft::copy(by_dist.data(), by_target.data(), n, stream);
  thrust::stable_sort_by_key(policy, dist_keys.data(), dist_keys.data() + n, by_dist.data());

  rmm::device_uvector<int32_t> offsets(n_members + 1, stream);
  raft::launch_kernel(res,
                      (n_members + 1 + kThreads - 1) / kThreads,
                      kThreads,
                      leaf_adj_offsets_kernel,
                      keys.data(),
                      n,
                      n_members,
                      offsets.data());
  raft::launch_kernel(res,
                      (n_members + kThreads - 1) / kThreads,
                      kThreads,
                      leaf_occlusion_kernel,
                      offsets.data(),
                      by_dist.data(),
                      by_target.data(),
                      n_members,
                      alpha,
                      static_cast<int32_t>(k),
                      keep.data());
  return keep;
}

/** Entries of a member's in-leaf list the shared-memory path keeps before the walk. */
inline constexpr int32_t kLeafSmemListCap = 32;

/** The shared-memory path's entry: distance bits, then target and record positions in the leaf. */
__device__ inline auto leaf_smem_key(float dist, uint32_t target, uint32_t record) -> uint64_t
{
  return (static_cast<uint64_t>(__float_as_uint(fmaxf(dist, 0.0f))) << 32) |
         (static_cast<uint64_t>(target) << 16) | record;
}

/** Sorts one key per lane, ascending across the warp. */
__device__ inline auto warp_sort32(uint64_t v, uint32_t lane) -> uint64_t
{
  for (uint32_t size = 2; size <= 32; size <<= 1) {
    for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool take_min  = ((lane & stride) == 0) == ((lane & size) == 0);
      v                    = take_min ? min(v, other) : max(v, other);
    }
  }
  return v;
}

/** The 32 smallest of two warp-sorted sets of 32 keys, sorted. */
__device__ inline auto warp_merge_low32(uint64_t a, uint64_t b, uint32_t lane) -> uint64_t
{
  uint64_t v = min(a, __shfl_sync(0xffffffffu, b, 31 - lane));
  for (uint32_t stride = 16; stride > 0; stride >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xffffffffu, v, stride);
    v                    = (lane & stride) == 0 ? min(v, other) : max(v, other);
  }
  return v;
}

/** Bytes of the list offsets, cursors and member order at the front of the kernel's shared memory.
 */
__host__ __device__ inline auto leaf_smem_head(int64_t size) -> int64_t
{
  return ((2 * size + 1) * 4 + size * 2 + 15) / 16 * 16;
}

/** Length class of an in-leaf list: 0 up to 8 entries, 1 up to 16, 2 longer. */
__device__ inline auto leaf_list_class(int32_t len) -> int
{
  return len <= 8 ? 0 : (len <= 16 ? 1 : 2);
}

/** Sorts one key per lane, ascending across each aligned group of `g` lanes (8 or 16). */
__device__ inline auto group_sort(uint64_t v, uint32_t j, uint32_t g) -> uint64_t
{
  for (uint32_t size = 2; size <= g; size <<= 1) {
    for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool take_min  = ((j & stride) == 0) == ((j & size) == 0);
      v                    = take_min ? min(v, other) : max(v, other);
    }
  }
  return v;
}

/**
 * `leaf_occlusion_keep_global` for one leaf per block, with the leaf's symmetric lists in shared
 * memory. Each member keeps only its `kLeafSmemListCap` nearest entries, which bounds the work of
 * points that most of their leaf selected. Members are grouped by list length so that short lists
 * share a warp: the sort runs on 8-, 16- or 32-lane groups, and the walk puts one candidate in each
 * lane, so a kept candidate's list is checked by all later candidates of its member at once.
 *
 * Shared memory: `leaf_smem_head(size)` bytes of list offsets, cursors and member order, then
 * `2 * size * k` packed entries.
 */
RAFT_KERNEL leaf_occlusion_smem_kernel(const int64_t* __restrict__ leaf_offsets,
                                       int64_t base,
                                       const id_t* __restrict__ members,
                                       const id_t* __restrict__ sel_ids,
                                       const id_t* __restrict__ sel_slots,
                                       const float* __restrict__ sel_dists,
                                       int64_t k,
                                       float alpha,
                                       uint8_t* __restrict__ keep)
{
  extern __shared__ __align__(16) unsigned char leaf_smem[];
  const int64_t lb = leaf_offsets[blockIdx.x] - base;
  const auto m     = static_cast<int32_t>(leaf_offsets[blockIdx.x + 1] - base - lb);
  if (m < 2) { return; }
  __shared__ int32_t class_count[3];
  __shared__ int32_t class_base[3];
  if (threadIdx.x == 0) {
    for (int c = 0; c < 3; c++) {
      class_count[c] = 0;
    }
  }
  int32_t* offsets    = reinterpret_cast<int32_t*>(leaf_smem);
  int32_t* cursor     = offsets + m + 1;
  auto* order         = reinterpret_cast<uint16_t*>(cursor + m);
  auto* entries       = reinterpret_cast<uint64_t*>(leaf_smem + leaf_smem_head(m));
  const int64_t n_sel = static_cast<int64_t>(m) * k;
  // A member's valid selections: its forward entries, which sit at the front of its list.
  const auto forward_count = [&](int32_t u) {
    int32_t n = 0;
    for (int64_t j = 0; j < k; j++) {
      const id_t t = sel_ids[(lb + u) * k + j];
      n += (t != kInvalidId && t != members[lb + u]) ? 1 : 0;
    }
    return n;
  };
  const uint32_t lane    = threadIdx.x % 32;
  const uint32_t warp    = threadIdx.x / 32;
  const uint32_t n_warps = blockDim.x / 32;

  for (int32_t u = threadIdx.x; u <= m; u += blockDim.x) {
    offsets[u] = 0;
  }
  __syncthreads();
  for (int32_t u = threadIdx.x; u < m; u += blockDim.x) {
    atomicAdd(&offsets[u + 1], forward_count(u));
  }
  for (int64_t s = threadIdx.x; s < n_sel; s += blockDim.x) {
    const int64_t i   = lb * k + s;
    const id_t target = sel_ids[i];
    if (target == kInvalidId || target == members[lb + s / k]) { continue; }
    atomicAdd(&offsets[static_cast<int64_t>(sel_slots[i]) - lb + 1], 1);
  }
  __syncthreads();
  if (warp == 0) {
    // Each lane scans a contiguous stretch, then the stretches are offset by a warp scan.
    const int32_t per = (m + 32) / 32;
    const int32_t lo = 1 + lane * per, hi = min(m + 1, lo + per);
    int32_t sum = 0;
    for (int32_t u = lo; u < hi; u++) {
      sum += offsets[u];
      offsets[u] = sum;
    }
    int32_t prefix = sum;
    for (int32_t d = 1; d < 32; d <<= 1) {
      const int32_t other = __shfl_up_sync(0xffffffffu, prefix, d);
      if (lane >= d) { prefix += other; }
    }
    const int32_t before = prefix - sum;
    for (int32_t u = lo; u < hi; u++) {
      offsets[u] += before;
    }
  }
  __syncthreads();
  // Members by list length class: up to 8 entries, up to 16, longer. Short lists then share a
  // warp in 8- or 16-lane groups for the sort and the walk.
  // Lists of at most `k` entries keep every distinct target (the floor), so they skip the sort
  // and the walk and stay out of the classes.
  for (int32_t u = threadIdx.x; u < m; u += blockDim.x) {
    const int32_t len = offsets[u + 1] - offsets[u];
    cursor[u]         = offsets[u] + forward_count(u);
    if (len > k) { atomicAdd(&class_count[leaf_list_class(len)], 1); }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    class_base[0] = 0;
    class_base[1] = class_count[0];
    class_base[2] = class_count[0] + class_count[1];
    for (int c = 0; c < 3; c++) {
      class_count[c] = 0;
    }
  }
  __syncthreads();
  for (int32_t u = threadIdx.x; u < m; u += blockDim.x) {
    const int32_t len = offsets[u + 1] - offsets[u];
    if (len <= k) { continue; }
    const int c                                          = leaf_list_class(len);
    order[class_base[c] + atomicAdd(&class_count[c], 1)] = static_cast<uint16_t>(u);
  }
  __syncthreads();
  for (int32_t u = threadIdx.x; u < m; u += blockDim.x) {
    int32_t pos = offsets[u];
    for (int64_t j = 0; j < k; j++) {
      const int64_t s   = static_cast<int64_t>(u) * k + j;
      const int64_t i   = lb * k + s;
      const id_t target = sel_ids[i];
      if (target == kInvalidId || target == members[lb + u]) { continue; }
      entries[pos++] = leaf_smem_key(
        sel_dists[i], static_cast<uint32_t>(sel_slots[i] - lb), static_cast<uint32_t>(s * 2));
    }
  }
  for (int64_t s = threadIdx.x; s < n_sel; s += blockDim.x) {
    const int64_t i   = lb * k + s;
    const id_t target = sel_ids[i];
    if (target == kInvalidId || target == members[lb + s / k]) { continue; }
    const auto owner_pos  = static_cast<uint32_t>(s / k);
    const auto target_pos = static_cast<uint32_t>(sel_slots[i] - lb);
    entries[atomicAdd(&cursor[target_pos], 1)] =
      leaf_smem_key(sel_dists[i], owner_pos, static_cast<uint32_t>(s * 2 + 1));
  }
  __syncthreads();

  // Targets compare by id rather than position: a merged leaf can hold a point twice.
  const id_t* leaf_members = members + lb;
  const auto target_id     = [&](uint64_t e) {
    return leaf_members[static_cast<uint32_t>(e >> 16) & 0xffffu];
  };

  // Short lists, unsorted: keep each target's nearest entry.
  uint8_t* leaf_keep = keep + lb * k * 2;
  for (int32_t u = threadIdx.x; u < m; u += blockDim.x) {
    const int32_t len = offsets[u + 1] - offsets[u];
    if (len > k) { continue; }
    const uint64_t* list = entries + offsets[u];
    for (int32_t a = 0; a < len; a++) {
      const uint64_t q = list[a];
      const id_t qid   = target_id(q);
      bool nearest     = true;
      for (int32_t b = 0; b < len && nearest; b++) {
        const uint64_t o = list[b];
        nearest          = b == a || target_id(o) != qid || o > q;
      }
      leaf_keep[static_cast<uint32_t>(q) & 0xffffu] = nearest ? 1 : 0;
    }
    cursor[u] = len;
  }

  // Work items: four class-0 members, two class-1 members or one class-2 member per warp.
  const int32_t n0 = class_count[0], n1 = class_count[1], n2 = class_count[2];
  const int32_t items0 = (n0 + 3) / 4, items1 = (n1 + 1) / 2;
  const int32_t n_items  = items0 + items1 + n2;
  const auto item_member = [&](int32_t t, uint32_t& group, int32_t& u) {
    int32_t cls, slot;
    if (t < items0) {
      group = 8;
      cls   = 0;
      slot  = t * 4 + static_cast<int32_t>(lane / 8);
    } else if (t < items0 + items1) {
      group = 16;
      cls   = 1;
      slot  = (t - items0) * 2 + static_cast<int32_t>(lane / 16);
    } else {
      group = 32;
      cls   = 2;
      slot  = t - items0 - items1;
    }
    u = slot < class_count[cls] ? order[class_base[cls] + slot] : -1;
  };

  // Each member's nearest entries, sorted, at the front of its list; `cursor` becomes the length.
  for (int32_t t = warp; t < n_items; t += n_warps) {
    uint32_t g;
    int32_t u;
    item_member(t, g, u);
    const uint32_t j    = lane % g;
    const int32_t begin = u >= 0 ? offsets[u] : 0;
    const int32_t len   = u >= 0 ? offsets[u + 1] - begin : 0;
    if (g < 32) {
      uint64_t v = static_cast<int32_t>(j) < len ? entries[begin + j] : ~uint64_t{0};
      v          = group_sort(v, j, g);
      __syncwarp();
      if (static_cast<int32_t>(j) < len) { entries[begin + j] = v; }
      if (u >= 0 && j == 0) { cursor[u] = len; }
    } else {
      uint64_t best = lane < len ? entries[begin + lane] : ~uint64_t{0};
      best          = warp_sort32(best, lane);
      for (int32_t c = 32; c < len; c += 32) {
        uint64_t next =
          c + static_cast<int32_t>(lane) < len ? entries[begin + c + lane] : ~uint64_t{0};
        best = warp_merge_low32(best, warp_sort32(next, lane), lane);
      }
      __syncwarp();
      if (static_cast<int32_t>(lane) < min(len, kLeafSmemListCap)) { entries[begin + lane] = best; }
      if (u >= 0 && lane == 0) { cursor[u] = min(len, kLeafSmemListCap); }
    }
  }
  __syncthreads();

  // The walk, one lane per candidate: when candidate `a` is kept, every later candidate of the
  // same member checks the kept target's list in parallel.
  for (int32_t t = warp; t < n_items; t += n_warps) {
    uint32_t g;
    int32_t u;
    item_member(t, g, u);
    const uint32_t j     = lane % g;
    const uint32_t gbase = lane - j;
    const uint32_t gmask = g == 32 ? 0xffffffffu : (((1u << g) - 1u) << gbase);
    const int32_t len    = u >= 0 ? cursor[u] : 0;
    const bool has       = static_cast<int32_t>(j) < len;
    const uint64_t q     = has ? entries[offsets[u] + j] : ~uint64_t{0};
    const uint32_t qt    = static_cast<uint32_t>(q >> 16) & 0xffffu;
    const id_t qid       = has ? target_id(q) : kInvalidId;
    const uint32_t qr    = static_cast<uint32_t>(q) & 0xffffu;
    const float qd       = __uint_as_float(static_cast<uint32_t>(q >> 32));
    bool occluded = false, repeat = false, kept = false;
    for (uint32_t a = 0; a < g; a++) {
      const bool live     = has && !occluded && !repeat;
      const bool a_kept   = __shfl_sync(0xffffffffu, live, gbase + a);
      const uint32_t star = __shfl_sync(0xffffffffu, qt, gbase + a);
      const id_t star_id  = __shfl_sync(0xffffffffu, qid, gbase + a);
      if (j == a) { kept = live; }
      if (!a_kept || !live || j <= a) { continue; }
      if (qid == star_id) {
        repeat = true;
        continue;
      }
      // The witness list is distance-ascending, so the scan stops once its entries are too
      // far to occlude q; q's first entry, the one the rule reads, would be among them.
      const uint64_t* ws   = entries + offsets[star];
      const int32_t ws_len = cursor[star];
      if (offsets[star + 1] - offsets[star] <= k) {
        // A short list is unsorted, and at most `k` long: scan it all for q's nearest entry.
        for (int32_t c = 0; c < ws_len && !occluded; c++) {
          const uint64_t w = ws[c];
          occluded         = (static_cast<uint32_t>(w >> 16) & 0xffffu) == qt &&
                     qd > alpha * __uint_as_float(static_cast<uint32_t>(w >> 32));
        }
      } else {
        for (int32_t c = 0; c < ws_len; c++) {
          const uint64_t w = ws[c];
          if (alpha * __uint_as_float(static_cast<uint32_t>(w >> 32)) >= qd) { break; }
          if ((static_cast<uint32_t>(w >> 16) & 0xffffu) == qt) {
            occluded = true;
            break;
          }
        }
      }
    }
    // Fewer than `k` kept takes back the nearest occluded entries of targets not kept, one per
    // target: a target's forward and reverse entries, or two positions holding it, can all be in
    // the list, and only positions are matched against the witness lists.
    bool fresh = has;
    for (uint32_t a = 0; a < g; a++) {
      const id_t other      = __shfl_sync(0xffffffffu, qid, gbase + a);
      const bool other_kept = __shfl_sync(0xffffffffu, kept, gbase + a);
      if (a != j && other == qid && (a < j || other_kept)) { fresh = false; }
    }
    const bool takeable   = has && occluded && !repeat && fresh;
    const uint32_t below  = gmask & ((1u << lane) - 1u);
    const int32_t n_kept  = __popc(__ballot_sync(0xffffffffu, kept) & gmask);
    const uint32_t refill = __ballot_sync(0xffffffffu, takeable) & gmask;
    if (takeable && __popc(refill & below) < k - n_kept) { kept = true; }
    if (has) { leaf_keep[qr] = kept ? 1 : 0; }
  }
}

/** Threads per block of `leaf_occlusion_smem_kernel`. */
inline constexpr int kLeafSmemThreads = 1024;

/**
 * Prunes the in-leaf edges of a range's selection before they become records; see
 * `leaf_occlusion_smem_kernel` for the rule. Runs one leaf per block in shared memory when every
 * leaf of the range fits, and falls back to `leaf_occlusion_keep_global` otherwise.
 *
 * @return a flag per record slot, `n_members * k * 2`, 1 where the record is kept
 */
inline auto leaf_occlusion_keep(raft::resources const& res,
                                const id_t* members,
                                const leaf_selection& sel,
                                const runs& leaves,
                                int64_t leaf_begin,
                                int64_t leaf_end,
                                int64_t k,
                                float alpha) -> rmm::device_uvector<uint8_t>
{
  int64_t largest = 0;
  for (int64_t l = leaf_begin; l < leaf_end; l++) {
    largest = std::max(largest, leaves.size_of(l));
  }
  const auto smem_for = [k](int64_t size) {
    return leaf_smem_head(size) + 2 * size * k * static_cast<int64_t>(sizeof(uint64_t));
  };
  int device = 0, smem_optin = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(
    cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  const int64_t smem = smem_for(largest);
  if (smem > smem_optin || 2 * largest * k > 0xffff || largest > 0xffff) {
    return leaf_occlusion_keep_global(res, members, sel, k, alpha);
  }

  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<uint8_t> keep(sel.n_members * k * 2, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(keep.data(), 0, keep.size(), stream));
  RAFT_CUDA_TRY(cudaFuncSetAttribute(leaf_occlusion_smem_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem)));
  raft::launch_kernel({stream, static_cast<size_t>(smem)},
                      leaf_end - leaf_begin,
                      kLeafSmemThreads,
                      leaf_occlusion_smem_kernel,
                      leaves.offsets.data() + leaf_begin,
                      sel.base,
                      members,
                      sel.ids.data(),
                      sel.slots.data(),
                      sel.dists.data(),
                      k,
                      alpha,
                      keep.data());
  return keep;
}

/**
 * Computes the bi-directed 2-NN graph inside leaves `[leaf_begin, leaf_end)` using a dense GEMM.
 *
 * Each leaf is a self-join: its members are both the queries and the candidates, with the
 * diagonal masked. Leaves that were merged can list the same point twice, so the mask tests the
 * global id, not the position, which covers the duplicates as well as the diagonal.
 *
 * Restricting to a range of leaves bounds the build's peak memory. HashPrune's result does not
 * depend on the order its inputs arrive in, so the graph is unchanged.
 *
 * With `occlusion_alpha` above 0, `leaf_occlusion_keep` drops the records its walk occludes;
 * see `index_params::leaf_occlusion_alpha`.
 *
 * The leaves' members are contiguous in `leaves.members`, so the range needs no gather. Reverse
 * records do name owners outside the range, so the reservoir is global and merged into, not
 * built per range.
 */
inline auto leaf_pick_range(raft::resources const& res,
                            raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                            raft::device_vector_view<const float, int64_t> norms,
                            const runs& leaves,
                            int64_t k,
                            int64_t leaf_begin,
                            int64_t leaf_end,
                            float occlusion_alpha = 0.0f) -> edge_records
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  edge_records out(stream);
  const float occlusion = occlusion_alpha;
  auto sel =
    leaf_range_select(res, dataset, norms, leaves, k, leaf_begin, leaf_end, occlusion > 0.0f);
  const int64_t n_members = sel.n_members;
  if (n_members == 0) { return out; }
  const id_t* members = leaves.members.data() + sel.base;
  std::optional<rmm::device_uvector<uint8_t>> keep;
  if (occlusion > 0.0f) {
    keep.emplace(
      leaf_occlusion_keep(res, members, sel, leaves, leaf_begin, leaf_end, k, occlusion));
  }

  const int64_t n_slots = n_members * k * 2;
  out.keys.resize(n_slots, stream);
  out.targets.resize(n_slots, stream);
  const int64_t threads = 256;
  const int64_t blocks  = (n_members * k + threads - 1) / threads;
  raft::launch_kernel(res,
                      blocks,
                      threads,
                      emit_edge_records_kernel,
                      members,
                      sel.ids.data(),
                      sel.dists.data(),
                      n_members,
                      k,
                      keep ? keep->data() : static_cast<const uint8_t*>(nullptr),
                      out.keys.data(),
                      out.targets.data());

  const int64_t n_invalid = thrust::count(raft::resource::get_thrust_policy(res),
                                          out.keys.data(),
                                          out.keys.data() + n_slots,
                                          kInvalidKey);
  out.n_valid             = n_slots - n_invalid;
  return out;
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
