/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "leaf.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/init.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/util_type.cuh>
#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * The bounded per-point candidate reservoir HashPrune fills.
 *
 * Every row is ascending by distance and free of duplicate targets, so DirectEdgePrune can read
 * it as an ordered candidate list.
 *
 * `hashes` carries the LSH bucket of each held entry, so a later batch can seed its bucket bitmap
 * without recomputing `h(p, t)`. `release_hashes` drops it before DirectEdgePrune runs.
 */
struct accumulator {
  rmm::device_uvector<id_t> ids;
  rmm::device_uvector<float> dists;
  rmm::device_uvector<uint16_t> hashes;
  rmm::device_uvector<uint32_t> counts;
  int64_t l_max;

  accumulator(cuda::stream_ref stream, int64_t n_rows, int64_t l)
    : ids(n_rows * l, stream),
      dists(n_rows * l, stream),
      hashes(n_rows * l, stream),
      counts(n_rows, stream),
      l_max(l)
  {
  }

  void release_hashes(cuda::stream_ref stream)
  {
    hashes.resize(0, stream);
    hashes.shrink_to_fit(stream);
  }
};

/** Allocates an accumulator in which no row holds anything and every slot reads as invalid. */
inline auto make_accumulator(raft::resources const& res, int64_t n_rows, int64_t l_max)
  -> accumulator
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  accumulator acc(stream, n_rows, l_max);
  raft::matrix::fill(
    res, raft::make_device_vector_view<uint32_t, int64_t>(acc.counts.data(), n_rows), uint32_t{0});
  raft::matrix::fill(res,
                     raft::make_device_vector_view<id_t, int64_t>(
                       acc.ids.data(), static_cast<int64_t>(acc.ids.size())),
                     kInvalidId);
  return acc;
}

/** Smallest key `make_sort_key` can produce for `owner`, i.e. where that owner's run starts. */
struct owner_run_start {
  __host__ __device__ auto operator()(int64_t owner) const -> uint64_t
  {
    return static_cast<uint64_t>(owner) << 32;
  }
};

/**
 * Records sorted by owner and distance, with the hash derived from the sketches of both ends.
 *
 * Run `r` is owner `r`'s records, so the runs cover every row whether or not the batch brought
 * it anything.
 */
struct sketch_record_source {
  const uint64_t* keys;
  const id_t* targets;
  const int64_t* row_begin;
  const float* sketches;
  int32_t hash_bits;

  [[nodiscard]] __device__ auto owner(int64_t r) const -> id_t { return static_cast<id_t>(r); }
  [[nodiscard]] __device__ auto begin(int64_t r) const -> int64_t { return row_begin[r]; }
  [[nodiscard]] __device__ auto end(int64_t r) const -> int64_t { return row_begin[r + 1]; }
  [[nodiscard]] __device__ auto dist(int64_t k) const -> float { return key_dist(keys[k]); }
  __device__ void load(int64_t k, float& d, id_t& t, uint32_t& h) const
  {
    d = key_dist(keys[k]);
    t = targets[k];
    h = 0u;
  }
  /** h_p(t): the sign pattern of the residual sketch. Warp-collective; lane j owns bit j. */
  [[nodiscard]] __device__ auto hash(id_t p, id_t t, uint32_t, int32_t lane) const -> uint32_t
  {
    const float* p_sketch = sketches + static_cast<int64_t>(p) * hash_bits;
    const float* t_sketch = sketches + static_cast<int64_t>(t) * hash_bits;
    const bool bit        = lane < hash_bits && (t_sketch[lane] - p_sketch[lane]) > 0.0f;
    return __ballot_sync(0xffffffffu, bit) & ((1u << hash_bits) - 1u);
  }
};

/** Records that already carry their hash, in runs of one owner each, distance-ascending. */
struct hashed_record_source {
  const id_t* run_owner;
  const int64_t* run_begin;
  const float* dists;
  const id_t* ids;
  const uint16_t* hashes;

  [[nodiscard]] __device__ auto owner(int64_t r) const -> id_t { return run_owner[r]; }
  [[nodiscard]] __device__ auto begin(int64_t r) const -> int64_t { return run_begin[r]; }
  [[nodiscard]] __device__ auto end(int64_t r) const -> int64_t { return run_begin[r + 1]; }
  [[nodiscard]] __device__ auto dist(int64_t k) const -> float { return dists[k]; }
  __device__ void load(int64_t k, float& d, id_t& t, uint32_t& h) const
  {
    d = dists[k];
    t = ids[k];
    h = hashes[k];
  }
  [[nodiscard]] __device__ auto hash(id_t, id_t, uint32_t h, int32_t) const -> uint32_t
  {
    return h;
  }
};

/** Writes each run into its owner's reservoir row, merging with what the row already holds. */
struct reservoir_sink {
  id_t* ids;
  float* dists;
  uint16_t* hashes;
  uint32_t* counts;
  int64_t l_max;

  [[nodiscard]] __device__ auto row(int64_t, id_t p) const -> int64_t
  {
    return static_cast<int64_t>(p) * l_max;
  }
  [[nodiscard]] __device__ auto held(int64_t, id_t p) const -> int32_t
  {
    return static_cast<int32_t>(counts[p]);
  }
  __device__ void set_count(int64_t, id_t p, int32_t c) const
  {
    counts[p] = static_cast<uint32_t>(c);
  }
};

/**
 * Reduces each run on its own, as if merged into an empty reservoir, writing the survivors over
 * the head of the run's own span. A run never keeps more entries than it has, so the span fits.
 */
struct run_sink {
  id_t* ids;
  float* dists;
  uint16_t* hashes;
  uint32_t* counts;
  const int64_t* run_begin;

  [[nodiscard]] __device__ auto row(int64_t r, id_t) const -> int64_t { return run_begin[r]; }
  [[nodiscard]] __device__ auto held(int64_t, id_t) const -> int32_t { return 0; }
  __device__ void set_count(int64_t r, id_t, int32_t c) const
  {
    counts[r] = static_cast<uint32_t>(c);
  }
};

/**
 * Merges one batch of an owner's distance-sorted candidate run into its bounded reservoir,
 * one warp per run.
 *
 * Independent of traversal order, what HashPrune computes is
 *
 *   reservoir(p) = the l_max smallest, by distance, of the per-bucket nearest candidates
 *
 * a pure function of the *set* of records owned by p. The input arrives ascending by distance so
 * the first arrivals to the buckets are assigned, collisions can be skipped, and overflows are
 * simply truncated at capacity.
 *
 * That order-independence is what enables batching: held entries merge back in at the low end of
 * the input stream, and truncating to l_max each time loses nothing, since a candidate is only
 * dropped when better ones are present. Ties resolve to the held entry (`<=` in the take-held
 * test) and held entries come from earlier batches, so the result is independent of batch size.
 *
 * There is no separate duplicate-target scan: `h` is a pure function of `(p, t)`, so a repeated
 * target already has its bucket bit set and the hash test rejects it.
 *
 * Both streams are read through a 32-wide warp window. Indexing `acc_dists[row + j]` and friends
 * directly has every lane issue the same address, fetching a 32-byte sector to deliver four or
 * eight bytes, on the loop's dependency chain. Loading 32 consecutive entries coalesced and
 * reading entry `j` back with `__shfl_sync` shortens that chain, which is the only lever this
 * kernel has: it is latency bound, one 32-thread block per row against a 24-block-per-SM cap.
 *
 * `Source` supplies the runs and their records, and the hash of each (see
 * `sketch_record_source`); `Sink` says where a run's result goes and what it starts from (see
 * `reservoir_sink`). The in-core merge, the per-batch reduction and the merge of reduced batches
 * are this one kernel, so they cannot disagree on which candidate a bucket keeps.
 */
template <typename Source, typename Sink>
RAFT_KERNEL hash_prune_merge_kernel(
  Source src, Sink sink, int64_t n_runs, int32_t hash_bits, int64_t l_max)
{
  const int64_t r = blockIdx.x;
  if (r >= n_runs) { return; }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const id_t p        = src.owner(r);
  const int64_t begin = src.begin(r);
  const int64_t end   = src.end(r);
  if (begin >= end) { return; }  // this batch brought nothing for this row

  id_t* __restrict__ acc_ids        = sink.ids;
  float* __restrict__ acc_dists     = sink.dists;
  uint16_t* __restrict__ acc_hashes = sink.hashes;
  const int64_t row                 = sink.row(r, p);
  const int32_t held                = sink.held(r, p);

  // The inputs are ascending, so if the farthest existing entry is nearer than the batch's nearest
  // candidate, there is no need to merge. This keeps the per-batch cost proportional to the
  // number of records received rather than to the reservoir depth and the batch count.
  if (held >= l_max && !(src.dist(begin) < acc_dists[row + l_max - 1])) { return; }

  extern __shared__ uint32_t smem[];
  const int32_t n_words = ((1 << hash_bits) + 31) / 32;
  uint32_t* hash_seen   = smem;  // one bit per hash value
  auto* out_ids         = reinterpret_cast<id_t*>(smem + n_words);
  auto* out_dists       = reinterpret_cast<float*>(out_ids + l_max);
  auto* out_hashes      = reinterpret_cast<uint16_t*>(out_dists + l_max);

  for (int32_t i = lane; i < n_words; i += warpSize) {
    hash_seen[i] = 0u;
  }
  __syncwarp();

  int32_t count = 0;
  int32_t j     = 0;      // cursor over the entries the row already holds
  int64_t i     = begin;  // cursor over this batch's run

  // The loaded window of each stream: lane `x` holds the entry at `base + x`. Every read below
  // is guarded by the same bound the unwindowed loads had -- `k < held` against a reservoir of
  // `l_max`, and `k < end` against the run's end -- so the windows touch nothing the
  // element-at-a-time form did not.
  int32_t held_base  = -1;
  float held_dist    = 0.0f;
  uint32_t held_hash = 0u;
  id_t held_id       = 0u;
  int64_t rec_base   = -1;
  float rec_dist     = 0.0f;
  id_t rec_target    = 0u;
  uint32_t rec_hash  = 0u;

  while (count < l_max && (j < held || i < end)) {
    if (j < held) {
      const int32_t base = j & ~31;
      if (base != held_base) {
        held_base       = base;
        const int32_t k = base + lane;
        const bool in   = k < held;
        held_dist       = in ? acc_dists[row + k] : 0.0f;
        held_hash       = in ? acc_hashes[row + k] : 0u;
        held_id         = in ? acc_ids[row + k] : kInvalidId;
      }
    }
    if (i < end) {
      const int64_t base = (i - begin) & ~int64_t{31};
      if (base != rec_base) {
        rec_base        = base;
        const int64_t k = begin + base + lane;
        if (k < end) {
          src.load(k, rec_dist, rec_target, rec_hash);
        } else {
          rec_dist   = 0.0f;
          rec_target = kInvalidId;
          rec_hash   = 0u;
        }
      }
    }
    const float cur_dist = j < held ? __shfl_sync(0xffffffffu, held_dist, j & 31) : 0.0f;
    const float cur_rec =
      i < end ? __shfl_sync(0xffffffffu, rec_dist, static_cast<int>((i - begin) & 31)) : 0.0f;

    const bool take_held = (i >= end) || (j < held && cur_dist <= cur_rec);

    if (take_held) {
      const uint32_t hash = __shfl_sync(0xffffffffu, held_hash, j & 31);
      const id_t hid      = __shfl_sync(0xffffffffu, held_id, j & 31);
      const uint32_t word = hash >> 5;
      const uint32_t mask = 1u << (hash & 31u);
      j++;
      // First-wins applies to what the row already holds exactly as it does to a new record: a
      // nearer record in the same bucket displaces the held entry rather than joining it. The
      // number of distinct buckets is unchanged by such a swap, so a row's fill still only
      // grows.
      if ((hash_seen[word] & mask) != 0u) { continue; }
      if (lane == 0) {
        hash_seen[word]   = hash_seen[word] | mask;
        out_ids[count]    = hid;
        out_dists[count]  = cur_dist;
        out_hashes[count] = static_cast<uint16_t>(hash);
      }
      __syncwarp();
      count++;
      continue;
    }

    const int src_lane    = static_cast<int>((i - begin) & 31);
    const id_t t          = __shfl_sync(0xffffffffu, rec_target, src_lane);
    const uint32_t loaded = __shfl_sync(0xffffffffu, rec_hash, src_lane);
    const float d         = cur_rec;
    i++;
    if (t == p) { continue; }

    const uint32_t hash = src.hash(p, t, loaded, lane);

    const uint32_t word = hash >> 5;
    const uint32_t mask = 1u << (hash & 31u);
    if ((hash_seen[word] & mask) != 0u) { continue; }

    if (lane == 0) {
      hash_seen[word]   = hash_seen[word] | mask;
      out_ids[count]    = t;
      out_dists[count]  = d;
      out_hashes[count] = static_cast<uint16_t>(hash);
    }
    __syncwarp();
    count++;
  }

  for (int32_t x = lane; x < count; x += warpSize) {
    acc_ids[row + x]    = out_ids[x];
    acc_dists[row + x]  = out_dists[x];
    acc_hashes[row + x] = out_hashes[x];
  }
  if (lane == 0) { sink.set_count(r, p, count); }
}

/** Shared memory the merge kernel needs: one hash bitmap plus the staged reservoir. */
inline auto hash_prune_merge_smem(int32_t hash_bits, int64_t l_max) -> size_t
{
  return static_cast<size_t>(((1 << hash_bits) + 31) / 32) * sizeof(uint32_t) +
         static_cast<size_t>(l_max) * (sizeof(id_t) + sizeof(float) + sizeof(uint16_t));
}

/**
 * Projects rows onto `hash_bits` hyperplanes, one warp per row, in a fixed summation order.
 *
 * A row's sketch depends on that row alone, never on which or how many rows share the launch, so
 * a batch that sketches only its own members gets bit for bit the values a whole-dataset pass
 * does. A GEMM cannot promise that: its blocking, and so its rounding, follows the matrix shape.
 *
 * @param row_ids rows of `dataset` to sketch, or nullptr for rows `[0, n_out)`
 */
RAFT_KERNEL sketch_rows_kernel(const half* __restrict__ dataset,
                               const id_t* __restrict__ row_ids,
                               int64_t n_out,
                               int64_t dim,
                               const half* __restrict__ planes,
                               int32_t hash_bits,
                               float* __restrict__ out)
{
  // Sixteen partial sums per lane, one per possible bit; `check_params` caps hash_bits there.
  constexpr int kBits   = 16;
  const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t n_warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  const int64_t d2      = dim / 2;

  for (int64_t r = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
       r < n_out;
       r += n_warps) {
    const int64_t src = row_ids == nullptr ? r : static_cast<int64_t>(row_ids[r]);
    const auto* x     = reinterpret_cast<const half2*>(dataset + src * dim);

    float acc[kBits];
#pragma unroll
    for (int b = 0; b < kBits; b++) {
      acc[b] = 0.0f;
    }
    for (int64_t c = lane; c < d2; c += 32) {
      const float2 xv = __half22float2(x[c]);
#pragma unroll
      for (int b = 0; b < kBits; b++) {
        if (b < hash_bits) {
          const float2 pv = __half22float2(reinterpret_cast<const half2*>(planes + b * dim)[c]);
          acc[b]          = fmaf(pv.x, xv.x, acc[b]);
          acc[b]          = fmaf(pv.y, xv.y, acc[b]);
        }
      }
    }

    // Transposing reduction: each exchange sums half of a lane's values with its partner's and
    // keeps that half, so the live values halve per step and 16 shuffles replace 16 butterflies
    // of 5. Afterwards lanes 2b and 2b + 1 both hold bit b's total.
#pragma unroll
    for (int width = kBits / 2, off = 16; width >= 1; width /= 2, off /= 2) {
      const bool upper = (lane & off) != 0;
#pragma unroll
      for (int i = 0; i < width; i++) {
        const float send = upper ? acc[i] : acc[i + width];
        const float keep = upper ? acc[i + width] : acc[i];
        acc[i]           = keep + __shfl_xor_sync(0xffffffffu, send, off);
      }
    }
    acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
    const int32_t b = lane >> 1;
    if ((lane & 1) == 0 && b < hash_bits) { out[r * hash_bits + b] = acc[0]; }
  }
}

/** The `hash_bits` random hyperplanes HashPrune's sketches project onto, as half rows. */
inline auto make_sketch_planes(raft::resources const& res,
                               int64_t dim,
                               int32_t hash_bits,
                               uint64_t seed) -> rmm::device_uvector<half>
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<float> planes_f(hash_bits * dim, stream);
  raft::random::RngState rng(seed);
  raft::random::normal(res, rng, planes_f.data(), planes_f.size(), 0.0f, 1.0f);

  rmm::device_uvector<half> planes(hash_bits * dim, stream);
  cast_to_half(res, planes_f.data(), planes.data(), static_cast<int64_t>(planes_f.size()));
  return planes;
}

/**
 * Sketches `n_out` rows of `dataset` into `out` (`n_out * hash_bits` floats), taking them in the
 * order `row_ids` lists them, or rows `[0, n_out)` when it is null.
 */
inline void sketch_rows(raft::resources const& res,
                        raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                        const id_t* row_ids,
                        int64_t n_out,
                        const half* planes,
                        int32_t hash_bits,
                        float* out)
{
  if (n_out == 0) { return; }
  constexpr int kWarpsPerBlock = 8;
  constexpr int64_t kMaxBlocks = 8192;
  const int64_t blocks = std::min((n_out + kWarpsPerBlock - 1) / kWarpsPerBlock, kMaxBlocks);
  raft::launch_kernel(res,
                      blocks,
                      kWarpsPerBlock * 32,
                      sketch_rows_kernel,
                      dataset.data_handle(),
                      row_ids,
                      n_out,
                      dataset.extent(1),
                      planes,
                      hash_bits,
                      out);
}

/**
 * Projects the dataset onto `hash_bits` random hyperplanes.
 *
 * HashPrune uses the sign pattern of the difference of two sketches as a locality-sensitive
 * hash of the direction from a point to a candidate, so that candidates clustered in the same
 * direction collapse to one entry and the reservoir spreads over the sphere.
 *
 * See `sketch_rows_kernel` for why this is not a GEMM.
 */
inline auto compute_sketches(raft::resources const& res,
                             raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                             int32_t hash_bits,
                             uint64_t seed) -> rmm::device_uvector<float>
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = dataset.extent(0);
  auto planes          = make_sketch_planes(res, dataset.extent(1), hash_bits, seed);
  rmm::device_uvector<float> sketches(n_rows * hash_bits, stream);
  sketch_rows(res, dataset, nullptr, n_rows, planes.data(), hash_bits, sketches.data());
  return sketches;
}

/**
 * Sorts one batch of candidate edge records by (owner, distance) and merges each owner's run
 * into its bounded, deduplicated, distance-ordered reservoir.
 *
 * The batch may be the whole record array or any contiguous slice of it; see
 * `hash_prune_merge_kernel` for why the answer is the same either way.
 *
 * `records` is sorted in place: the plain overload would hide a third copy of the largest array
 * the build allocates inside its temporary storage.
 *
 * `row_begin` is caller-owned scratch of `n_rows + 1` entries, so a batch loop allocates it once.
 */
inline void hash_prune_merge(raft::resources const& res,
                             raft::device_vector_view<const float, int64_t> sketches,
                             edge_records& records,
                             const index_params& params,
                             rmm::device_uvector<int64_t>& row_begin,
                             accumulator& acc)
{
  auto stream           = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows  = static_cast<int64_t>(row_begin.size()) - 1;
  const int64_t l_max   = acc.l_max;
  const auto hash_bits  = static_cast<int32_t>(params.hash_bits);
  const int64_t n_total = static_cast<int64_t>(records.keys.size());
  if (n_total == 0) { return; }

  // The distance occupies the low 32 bits and the owner the rest. Owners are below `n_rows`, so
  // the bits above the owner's width are zero -- except in `kInvalidKey`, whose owner field then
  // reads as the all-ones value no real owner can take, so padding still sorts last.
  radix_sort_pairs_inplace(stream, records.keys, records.targets, n_total, 32 + key_bits(n_rows));

  // Where each owner's run starts. A binary search rather than a run-length encode because owners
  // that received no records still need a row in the accumulator, and an RLE would omit them.
  auto owner_keys =
    thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(0), owner_run_start{});
  thrust::lower_bound(raft::resource::get_thrust_policy(res),
                      records.keys.data(),
                      records.keys.data() + records.n_valid,
                      owner_keys,
                      owner_keys + (n_rows + 1),
                      row_begin.data());

  const sketch_record_source src{records.keys.data(),
                                 records.targets.data(),
                                 row_begin.data(),
                                 sketches.data_handle(),
                                 hash_bits};
  const reservoir_sink sink{
    acc.ids.data(), acc.dists.data(), acc.hashes.data(), acc.counts.data(), l_max};
  raft::launch_kernel({res, hash_prune_merge_smem(hash_bits, l_max)},
                      n_rows,
                      32,
                      hash_prune_merge_kernel<sketch_record_source, reservoir_sink>,
                      src,
                      sink,
                      n_rows,
                      hash_bits,
                      l_max);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
