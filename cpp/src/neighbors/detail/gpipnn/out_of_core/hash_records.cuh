/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../hash_prune.cuh"
#include "../leaf.cuh"
#include "../partition.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/device/device_run_length_encode.cuh>
#include <thrust/count.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * Candidate edges that carry their HashPrune bucket, so merging them needs no sketches.
 *
 * `keys` is `make_sort_key(owner, dist)` as in `edge_records`; `vals` packs the bucket above the
 * target (see `pack_record_val`), so one radix sort moves both.
 */
struct hashed_records {
  rmm::device_uvector<uint64_t> keys;
  rmm::device_uvector<uint64_t> vals;
  /** Number of leading entries that are real once sorted; the rest are kInvalidKey padding. */
  int64_t n_valid = 0;

  explicit hashed_records(cuda::stream_ref stream) : keys(0, stream), vals(0, stream) {}
};

__host__ __device__ inline auto pack_record_val(id_t target, uint32_t hash) -> uint64_t
{
  return (static_cast<uint64_t>(hash) << 32) | static_cast<uint64_t>(target);
}

/** `hashed_records` after sorting, in runs of one owner each. */
struct packed_record_source {
  const id_t* run_owner;
  const int64_t* run_begin;
  const uint64_t* keys;
  const uint64_t* vals;

  [[nodiscard]] __device__ auto owner(int64_t r) const -> id_t { return run_owner[r]; }
  [[nodiscard]] __device__ auto begin(int64_t r) const -> int64_t { return run_begin[r]; }
  [[nodiscard]] __device__ auto end(int64_t r) const -> int64_t { return run_begin[r + 1]; }
  [[nodiscard]] __device__ auto dist(int64_t k) const -> float { return key_dist(keys[k]); }
  __device__ void load(int64_t k, float& d, id_t& t, uint32_t& h) const
  {
    const uint64_t v = vals[k];
    d                = key_dist(keys[k]);
    t                = static_cast<id_t>(v & 0xffffffffu);
    h                = static_cast<uint32_t>(v >> 32);
  }
  [[nodiscard]] __device__ auto hash(id_t, id_t, uint32_t h, int32_t) const -> uint32_t
  {
    return h;
  }
};

/**
 * `emit_edge_records_kernel` plus each record's bucket.
 *
 * Both ends of a selection are members of the range, so their sketches are rows of the range's
 * own `sketches` (one per member, in member order) and `slots` locates the target's. The bits
 * are those `sketch_record_source::hash` computes, from the same fp32 values, so the buckets
 * match the whole-dataset path exactly.
 */
RAFT_KERNEL emit_hashed_records_kernel(const id_t* __restrict__ members,
                                       const id_t* __restrict__ sel_ids,
                                       const id_t* __restrict__ sel_slots,
                                       const float* __restrict__ sel_dists,
                                       const float* __restrict__ sketches,
                                       int64_t n_members,
                                       int64_t k,
                                       int32_t hash_bits,
                                       bool by_row,
                                       const id_t* __restrict__ global_ids,
                                       const uint8_t* __restrict__ keep,
                                       uint64_t* __restrict__ keys,
                                       uint64_t* __restrict__ vals)
{
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_members * k) { return; }

  const int64_t owner_pos = i / k;
  const id_t owner        = members[owner_pos];
  const id_t target       = sel_ids[i];
  const int64_t fwd       = i * 2;
  const int64_t rev       = fwd + 1;
  if (target == kInvalidId || target == owner ||
      (keep != nullptr && keep[fwd] != 1 && keep[rev] != 1)) {
    keys[fwd] = kInvalidKey;
    keys[rev] = kInvalidKey;
    vals[fwd] = pack_record_val(kInvalidId, 0u);
    vals[rev] = pack_record_val(kInvalidId, 0u);
    return;
  }

  const int64_t owner_row = by_row ? static_cast<int64_t>(owner) : owner_pos;
  const int64_t target_row =
    by_row ? static_cast<int64_t>(target) : static_cast<int64_t>(sel_slots[i]);
  const float* s_owner  = sketches + owner_row * hash_bits;
  const float* s_target = sketches + target_row * hash_bits;
  uint32_t h_fwd        = 0u;
  uint32_t h_rev        = 0u;
  for (int32_t b = 0; b < hash_bits; b++) {
    const float so = s_owner[b];
    const float st = s_target[b];
    if (st - so > 0.0f) { h_fwd |= 1u << b; }
    if (so - st > 0.0f) { h_rev |= 1u << b; }
  }

  const float dist    = sel_dists[i];
  const id_t g_own    = global_ids == nullptr ? owner : global_ids[owner];
  const id_t g_tgt    = global_ids == nullptr ? target : global_ids[target];
  const bool keep_fwd = keep == nullptr || keep[fwd] == 1;
  const bool keep_rev = keep == nullptr || keep[rev] == 1;
  keys[fwd]           = keep_fwd ? make_sort_key(g_own, dist) : kInvalidKey;
  vals[fwd]           = keep_fwd ? pack_record_val(g_tgt, h_fwd) : pack_record_val(kInvalidId, 0u);
  keys[rev]           = keep_rev ? make_sort_key(g_tgt, dist) : kInvalidKey;
  vals[rev]           = keep_rev ? pack_record_val(g_own, h_rev) : pack_record_val(kInvalidId, 0u);
}

/**
 * `leaf_pick_range`, with every record's bucket computed while both of its ends are in the range.
 *
 * Only the range's members are sketched, so nothing here is sized by the dataset.
 *
 * With `global_ids`, the leaves are over a staged subset of the dataset whose positions it maps
 * to global ids: the top-k breaks ties by them and the records name owners and targets by them.
 *
 * With `row_sketches`, the sketch of every row of `dataset` (`sketch_rows` over all of them), the
 * ends of each selection are looked up by the rows they name. Otherwise the range's members are
 * sketched here, one per membership, and targets are found through the top-k's candidate slots.
 *
 * With `occlusion_alpha` above 0, `leaf_occlusion_keep` drops the records its walk occludes;
 * see `index_params::leaf_occlusion_alpha`.
 *
 * @param planes `make_sketch_planes(res, dim, hash_bits, seed)`
 */
inline auto leaf_pick_hashed(raft::resources const& res,
                             raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                             raft::device_vector_view<const float, int64_t> norms,
                             const runs& leaves,
                             int64_t k,
                             int64_t leaf_begin,
                             int64_t leaf_end,
                             const half* planes,
                             int32_t hash_bits,
                             const id_t* global_ids    = nullptr,
                             const float* row_sketches = nullptr,
                             float occlusion           = 0.0f) -> hashed_records
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  hashed_records out(stream);
  const bool by_row = row_sketches != nullptr;
  auto sel          = leaf_range_select(
    res, dataset, norms, leaves, k, leaf_begin, leaf_end, !by_row || occlusion > 0.0f, global_ids);
  const int64_t n_members = sel.n_members;
  if (n_members == 0) { return out; }
  const id_t* members = leaves.members.data() + sel.base;
  std::optional<rmm::device_uvector<uint8_t>> keep;
  if (occlusion > 0.0f) {
    keep.emplace(
      leaf_occlusion_keep(res, members, sel, leaves, leaf_begin, leaf_end, k, occlusion));
  }

  rmm::device_uvector<float> member_sketches(by_row ? 0 : n_members * hash_bits, stream);
  if (!by_row) {
    sketch_rows(res, dataset, members, n_members, planes, hash_bits, member_sketches.data());
  }
  const float* sketches = by_row ? row_sketches : member_sketches.data();

  const int64_t n_slots = n_members * k * 2;
  out.keys.resize(n_slots, stream);
  out.vals.resize(n_slots, stream);
  const int64_t threads = 256;
  const int64_t blocks  = (n_members * k + threads - 1) / threads;
  raft::launch_kernel(res,
                      blocks,
                      threads,
                      emit_hashed_records_kernel,
                      members,
                      sel.ids.data(),
                      sel.slots.data(),
                      sel.dists.data(),
                      sketches,
                      n_members,
                      k,
                      hash_bits,
                      by_row,
                      global_ids,
                      keep ? keep->data() : static_cast<const uint8_t*>(nullptr),
                      out.keys.data(),
                      out.vals.data());

  const int64_t n_invalid = thrust::count(raft::resource::get_thrust_policy(res),
                                          out.keys.data(),
                                          out.keys.data() + n_slots,
                                          kInvalidKey);
  out.n_valid             = n_slots - n_invalid;
  return out;
}

/**
 * One batch's records after HashPrune has run on the batch alone: for each owner the batch
 * names, its per-bucket nearest candidates, at most `l_max` of them, distance-ascending.
 *
 * Merging this into a reservoir gives exactly what merging the unreduced batch would. A record
 * the reduction drops lost its bucket to a nearer record of the same batch, which the full merge
 * meets first too, or sat past the batch's `l_max`-th distinct bucket, by which point the full
 * merge has filled the row with buckets at least as near. Ties keep the order the sort left them
 * in either way.
 *
 * Run `r` is owner `owners[r]`'s entries `[offsets[r], offsets[r + 1])`. Owners ascend.
 */
struct reduced_records {
  rmm::device_uvector<id_t> owners;
  rmm::device_uvector<int64_t> offsets;
  rmm::device_uvector<id_t> ids;
  rmm::device_uvector<float> dists;
  rmm::device_uvector<uint16_t> hashes;
  int64_t n_runs    = 0;
  int64_t n_entries = 0;
  /** The leaves `[leaf_begin, leaf_end)` the batch was joined over, when a driver records it. */
  int64_t leaf_begin = 0;
  int64_t leaf_end   = 0;

  explicit reduced_records(cuda::stream_ref stream)
    : owners(0, stream), offsets(0, stream), ids(0, stream), dists(0, stream), hashes(0, stream)
  {
  }
};

/** Owner field of a `make_sort_key` key. */
struct key_owner_op {
  __host__ __device__ auto operator()(uint64_t key) const -> id_t
  {
    return static_cast<id_t>(key >> 32);
  }
};

struct widen_count_op {
  __host__ __device__ auto operator()(uint32_t c) const -> int64_t { return c; }
};

/** Moves each run's survivors from the head of its span to its place in the dense output. */
RAFT_KERNEL compact_runs_kernel(const int64_t* __restrict__ run_begin,
                                const uint32_t* __restrict__ kept,
                                const int64_t* __restrict__ out_offsets,
                                int64_t n_runs,
                                const id_t* __restrict__ src_ids,
                                const float* __restrict__ src_dists,
                                const uint16_t* __restrict__ src_hashes,
                                id_t* __restrict__ dst_ids,
                                float* __restrict__ dst_dists,
                                uint16_t* __restrict__ dst_hashes)
{
  const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t n_warps = blockDim.x / 32;
  const int64_t r       = static_cast<int64_t>(blockIdx.x) * n_warps + threadIdx.x / 32;
  if (r >= n_runs) { return; }
  const int64_t from = run_begin[r];
  const int64_t to   = out_offsets[r];
  const int64_t n    = kept[r];
  for (int64_t x = lane; x < n; x += 32) {
    dst_ids[to + x]    = src_ids[from + x];
    dst_dists[to + x]  = src_dists[from + x];
    dst_hashes[to + x] = src_hashes[from + x];
  }
}

/**
 * Sorts a batch by owner and distance and reduces it to `reduced_records`.
 *
 * The runs come from a run-length encode of the sorted owners rather than a search over every
 * row, so nothing here is sized by the dataset. `n_rows` only bounds the sort's key width.
 */
inline auto reduce_hashed_records(raft::resources const& res,
                                  hashed_records& records,
                                  int64_t n_rows,
                                  int64_t l_max,
                                  int32_t hash_bits) -> reduced_records
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  reduced_records out(stream);
  const int64_t n_valid = records.n_valid;
  if (n_valid == 0) {
    out.offsets.resize(1, stream);
    RAFT_CUDA_TRY(cudaMemsetAsync(out.offsets.data(), 0, sizeof(int64_t), stream));
    return out;
  }

  compact_sort_pairs(res, records.keys, records.vals, n_valid, 32 + key_bits(n_rows));

  rmm::device_uvector<id_t> run_owner(n_valid, stream);
  rmm::device_uvector<uint32_t> run_len(n_valid, stream);
  rmm::device_uvector<int64_t> n_runs_dev(1, stream);
  auto owners_in = thrust::make_transform_iterator(records.keys.data(), key_owner_op{});
  size_t bytes   = 0;
  RAFT_CUDA_TRY(cub::DeviceRunLengthEncode::Encode(nullptr,
                                                   bytes,
                                                   owners_in,
                                                   run_owner.data(),
                                                   run_len.data(),
                                                   n_runs_dev.data(),
                                                   n_valid,
                                                   stream));
  rmm::device_uvector<char> workspace(bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceRunLengthEncode::Encode(workspace.data(),
                                                   bytes,
                                                   owners_in,
                                                   run_owner.data(),
                                                   run_len.data(),
                                                   n_runs_dev.data(),
                                                   n_valid,
                                                   stream));
  int64_t n_runs = 0;
  raft::update_host(&n_runs, n_runs_dev.data(), 1, stream);
  raft::resource::sync_stream(res);

  auto policy = raft::resource::get_thrust_policy(res);
  rmm::device_uvector<int64_t> run_begin(n_runs + 1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(run_begin.data(), 0, sizeof(int64_t), stream));
  auto lens = thrust::make_transform_iterator(run_len.data(), widen_count_op{});
  thrust::inclusive_scan(policy, lens, lens + n_runs, run_begin.data() + 1);

  rmm::device_uvector<id_t> stage_ids(n_valid, stream);
  rmm::device_uvector<float> stage_dists(n_valid, stream);
  rmm::device_uvector<uint16_t> stage_hashes(n_valid, stream);
  rmm::device_uvector<uint32_t> kept(n_runs, stream);
  const packed_record_source src{
    run_owner.data(), run_begin.data(), records.keys.data(), records.vals.data()};
  const run_sink sink{
    stage_ids.data(), stage_dists.data(), stage_hashes.data(), kept.data(), run_begin.data()};
  raft::launch_kernel({res, hash_prune_merge_smem(hash_bits, l_max)},
                      n_runs,
                      32,
                      hash_prune_merge_kernel<packed_record_source, run_sink>,
                      src,
                      sink,
                      n_runs,
                      hash_bits,
                      l_max);

  out.offsets.resize(n_runs + 1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(out.offsets.data(), 0, sizeof(int64_t), stream));
  auto kept_wide = thrust::make_transform_iterator(kept.data(), widen_count_op{});
  thrust::inclusive_scan(policy, kept_wide, kept_wide + n_runs, out.offsets.data() + 1);
  raft::update_host(&out.n_entries, out.offsets.data() + n_runs, 1, stream);
  raft::resource::sync_stream(res);

  out.n_runs = n_runs;
  out.ids.resize(out.n_entries, stream);
  out.dists.resize(out.n_entries, stream);
  out.hashes.resize(out.n_entries, stream);
  constexpr int kWarpsPerBlock = 8;
  raft::launch_kernel(res,
                      (n_runs + kWarpsPerBlock - 1) / kWarpsPerBlock,
                      kWarpsPerBlock * 32,
                      compact_runs_kernel,
                      run_begin.data(),
                      kept.data(),
                      out.offsets.data(),
                      n_runs,
                      stage_ids.data(),
                      stage_dists.data(),
                      stage_hashes.data(),
                      out.ids.data(),
                      out.dists.data(),
                      out.hashes.data());
  run_owner.resize(n_runs, stream);
  out.owners = std::move(run_owner);
  return out;
}

/** Merges a reduced batch into device reservoirs, exactly as merging the raw batch would. */
inline void merge_reduced(raft::resources const& res,
                          const reduced_records& batch,
                          int32_t hash_bits,
                          accumulator& acc)
{
  if (batch.n_runs == 0) { return; }
  const hashed_record_source src{batch.owners.data(),
                                 batch.offsets.data(),
                                 batch.dists.data(),
                                 batch.ids.data(),
                                 batch.hashes.data()};
  const reservoir_sink sink{
    acc.ids.data(), acc.dists.data(), acc.hashes.data(), acc.counts.data(), acc.l_max};
  raft::launch_kernel({res, hash_prune_merge_smem(hash_bits, acc.l_max)},
                      batch.n_runs,
                      32,
                      hash_prune_merge_kernel<hashed_record_source, reservoir_sink>,
                      src,
                      sink,
                      batch.n_runs,
                      hash_bits,
                      acc.l_max);
}

/**
 * Leaf members one hashed range may carry within the same budget `leaf_batch_max_members`
 * spends. A record is 16 bytes, twice over for the sort, plus its reduction stage; a member also
 * carries its sketch and its `k` selections with their slots.
 */
inline auto hashed_batch_max_members(const index_params& params,
                                     int64_t n_rows,
                                     int64_t leaf_degree) -> int64_t
{
  const int64_t per_record = 2 * 2 * static_cast<int64_t>(sizeof(uint64_t)) +
                             static_cast<int64_t>(sizeof(id_t) + sizeof(float) + sizeof(uint16_t));
  const int64_t per_member =
    leaf_degree * 2 * per_record +
    static_cast<int64_t>(params.hash_bits) * static_cast<int64_t>(sizeof(float)) +
    leaf_degree * static_cast<int64_t>(2 * sizeof(id_t) + sizeof(float));
  return std::max<int64_t>(1, leaf_batch_budget_bytes(params, n_rows) / per_member);
}

/** What `for_each_reduced_batch` processed, and where its time went when `timed`. */
struct reduce_stats {
  bool timed        = false;
  int64_t n_batches = 0;
  /** Records the leaf join emitted, before the reduction. */
  int64_t n_records = 0;
  int64_t n_runs    = 0;
  /** Entries that survived the reduction. */
  int64_t n_entries = 0;
  double pick_ms    = 0.0;
  double reduce_ms  = 0.0;
  double sink_ms    = 0.0;
};

/**
 * Runs the leaf join over ranges of at most `max_members` members and hands each range's
 * `reduced_records` to `fn`, in leaf order, as an rvalue a consumer may keep.
 *
 * Batches are contiguous leaf ranges taken in order, so merging them in the order they arrive
 * reproduces `build_graph`'s reservoirs whatever `max_members` is: a record that ties with one
 * from an earlier batch meets it already held, and held entries win ties.
 *
 * `global_ids` and `n_rows`, for leaves over a staged subset of a dataset of `n_rows` points, and
 * `row_sketches`, are as for `leaf_pick_hashed`; by default the leaves are over the whole of
 * `dataset` and their members are sketched batch by batch.
 */
template <typename Fn>
void for_each_reduced_batch(raft::resources const& res,
                            raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                            raft::device_vector_view<const float, int64_t> norms,
                            const runs& leaves,
                            const index_params& params,
                            int64_t max_members,
                            Fn&& fn,
                            reduce_stats* stats       = nullptr,
                            const id_t* global_ids    = nullptr,
                            int64_t n_rows            = 0,
                            const float* row_sketches = nullptr)
{
  using clock = std::chrono::steady_clock;
  if (n_rows <= 0) { n_rows = dataset.extent(0); }
  const auto k         = static_cast<int64_t>(params.leaf_degree);
  const auto hash_bits = static_cast<int32_t>(params.hash_bits);
  const auto l_max     = static_cast<int64_t>(params.max_candidates);
  auto planes          = make_sketch_planes(res, dataset.extent(1), hash_bits, params.seed + 7);

  auto t0  = clock::now();
  auto lap = [&](double reduce_stats::* into) {
    if (stats == nullptr || !stats->timed) { return; }
    raft::resource::sync_stream(res);
    const auto t1 = clock::now();
    stats->*into += std::chrono::duration<double, std::milli>(t1 - t0).count();
    t0 = t1;
  };

  for (int64_t lo = 0; lo < leaves.count();) {
    int64_t hi      = lo;
    int64_t members = 0;
    while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
      members += leaves.size_of(hi);
      hi++;
    }
    auto records = leaf_pick_hashed(res,
                                    dataset,
                                    norms,
                                    leaves,
                                    k,
                                    lo,
                                    hi,
                                    planes.data(),
                                    hash_bits,
                                    global_ids,
                                    row_sketches,
                                    params.leaf_occlusion_alpha);
    lap(&reduce_stats::pick_ms);
    const int64_t n_records = records.n_valid;
    auto reduced            = reduce_hashed_records(res, records, n_rows, l_max, hash_bits);
    reduced.leaf_begin      = lo;
    reduced.leaf_end        = hi;
    lap(&reduce_stats::reduce_ms);
    if (stats != nullptr) {
      stats->n_batches++;
      stats->n_records += n_records;
      stats->n_runs += reduced.n_runs;
      stats->n_entries += reduced.n_entries;
    }
    fn(std::move(reduced));
    lap(&reduce_stats::sink_ms);
    lo = hi;
  }
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
