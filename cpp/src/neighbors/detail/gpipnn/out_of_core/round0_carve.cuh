/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../partition.cuh"
#include "../segmented_topk.cuh"
#include "workers.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * What every chunk of round 0 shares: the global leaders, and where chunks are cut.
 *
 * The leaders are the ones the in-core round samples, from the single run that holds every point
 * in id order, so the two carve the same buckets. Chunks are whole multiples of the in-core
 * round's query chunk, so each chunk's top-k segments are exactly in-core segments and a point
 * scores the same way in both.
 */
struct round0_plan {
  int64_t n_rows;
  int64_t dim;
  int64_t fanout;
  int64_t n_slots;
  int64_t chunk_rows;
  int64_t segment_rows;
  std::vector<id_t> leaders;

  [[nodiscard]] auto n_chunks() const -> int64_t { return (n_rows + chunk_rows - 1) / chunk_rows; }
};

/**
 * Plans round 0 for `n_rows` points in chunks of about `chunk_rows`, which is rounded down to a
 * whole number of top-k segments and never below one. Mirrors `ball_carve`'s round 0 and
 * `assign_then_sort_round`'s leader count and sampling.
 */
inline auto plan_round0(const index_params& params, int64_t n_rows, int64_t dim, int64_t chunk_rows)
  -> round0_plan
{
  RAFT_EXPECTS(n_rows > static_cast<int64_t>(params.max_leaf_size),
               "gpipnn: a dataset that fits in one leaf needs no round 0");
  const int64_t fanout = params.fanout_level0;
  const int64_t n_leaders =
    std::clamp<int64_t>(static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
                        fanout,
                        std::min<int64_t>(params.max_leaders, n_rows));
  const int64_t target  = std::max<int64_t>(1, n_rows * fanout / n_leaders);
  const int64_t max_sub = std::min(n_leaders, n_rows);
  const int64_t n_slots =
    std::clamp<int64_t>((n_rows * fanout + target - 1) / target, fanout, max_sub);

  // `sample_leaders_kernel` over the identity run: a seeded offset, then an even stride.
  const uint64_t seed  = run_sampling_seed(params.seed, 0, 0);
  const int64_t offset = static_cast<int64_t>(seed % static_cast<uint64_t>(n_rows));
  const int64_t stride = n_rows / n_slots > 0 ? n_rows / n_slots : 1;
  std::vector<id_t> leaders(n_slots);
  for (int64_t j = 0; j < n_slots; j++) {
    leaders[j] = static_cast<id_t>((offset + j * stride) % n_rows);
  }

  const int64_t segment_rows = std::min(max_query_chunk(l2_cache_bytes(), n_slots, dim), n_rows);
  const int64_t rounded      = std::max(segment_rows, chunk_rows / segment_rows * segment_rows);
  return round0_plan{
    n_rows, dim, fanout, n_slots, std::min(rounded, n_rows), segment_rows, std::move(leaders)};
}

/**
 * Device memory one worker needs to carve chunks of `plan.chunk_rows` rows from input rows of
 * `input_bytes` each per element, 0 when the dataset is already on the device.
 *
 * Conservative: the sort's scratch and the top-k's batch buffers are bounded from above, the
 * latter by the L2 working-set budget its batch planner keeps every batch within.
 */
inline auto round0_worker_bytes(const round0_plan& plan, int64_t input_bytes) -> int64_t
{
  const int64_t c       = plan.chunk_rows;
  const int64_t s       = plan.n_slots;
  const int64_t d       = plan.dim;
  const int64_t f       = plan.fanout;
  constexpr int64_t kId = sizeof(id_t);
  // Query ids; selected ids and slots; keys and values; the sort's alternates and its scratch.
  int64_t bytes = c * kId + c * f * kId * 2 + c * f * kId * 2 + c * f * kId * 3;
  bytes += s * kId + (s + 1) * static_cast<int64_t>(sizeof(int64_t));
  bytes += 2 * l2_cache_bytes();
  if (input_bytes > 0) {
    // The chunk's and the leaders' fp16 rows and norms, and both raw copies they convert from.
    bytes +=
      (c + s) * (d * static_cast<int64_t>(sizeof(half)) + static_cast<int64_t>(sizeof(float)));
    bytes += (c + s) * d * input_bytes;
  }
  // Headroom for the pool's alignment and fragmentation.
  return bytes + bytes / 4 + (int64_t{32} << 20);
}

/** How round 0 runs: its plan, its worker count, and each worker's device pool. */
struct round0_sizing {
  round0_plan plan;
  int64_t n_workers;
  int64_t pool_bytes;
};

/**
 * Sizes round 0 for `n_workers` workers sharing `device_budget` bytes of device memory.
 *
 * Chunks are as large as fit a worker's share, but no larger than leaves every worker several to
 * take turns over, and no more than 128 MiB of input rows. Larger chunks measured no faster, and
 * each worker pins a chunk's worth of staging, which a one-shot build pays for at roughly 0.7 s
 * per GiB. Fails when not even one top-k segment per worker fits the budget.
 */
inline auto size_round0(const index_params& params,
                        int64_t n_rows,
                        int64_t dim,
                        int64_t input_bytes,
                        int64_t device_budget,
                        int64_t n_workers = 3) -> round0_sizing
{
  n_workers                          = std::max<int64_t>(1, n_workers);
  constexpr int64_t kChunksPerWorker = 4;
  constexpr int64_t kMaxChunkBytes   = int64_t{128} << 20;
  const int64_t row_bytes =
    dim * std::max<int64_t>(input_bytes, static_cast<int64_t>(sizeof(half)));
  int64_t want =
    std::min((n_rows + kChunksPerWorker * n_workers - 1) / (kChunksPerWorker * n_workers),
             std::max<int64_t>(1, kMaxChunkBytes / row_bytes));
  const int64_t share = device_budget / n_workers;

  auto plan = plan_round0(params, n_rows, dim, want);
  while (round0_worker_bytes(plan, input_bytes) > share && plan.chunk_rows > plan.segment_rows) {
    plan = plan_round0(params, n_rows, dim, plan.chunk_rows - plan.segment_rows);
  }
  const int64_t need = round0_worker_bytes(plan, input_bytes);
  RAFT_EXPECTS(need <= share,
               "gpipnn: round 0 needs %ld MiB of device memory per worker even at its smallest "
               "chunk, more than the %ld MiB each of %ld workers gets from the budget",
               static_cast<long>(need >> 20),
               static_cast<long>(share >> 20),
               static_cast<long>(n_workers));
  return round0_sizing{std::move(plan), n_workers, need};
}

/** Round 0 reading a dataset that is already on the device, scored as it is. */
struct round0_device_source {
  raft::device_matrix_view<const half, int64_t, raft::row_major> data;
  raft::device_vector_view<const float, int64_t> norms;
};

/**
 * Round 0 reading row-major `[n_rows, dim]` rows of `T` from host memory: `float`, `half`,
 * `int8_t` or `uint8_t`. Each chunk is uploaded and converted to the fp16 scoring operand on the
 * device, exactly as `build_graph` converts the whole dataset.
 *
 * `normalize` scales every row to unit norm, the cosine operand.
 *
 * `max_abs` is read only for `float` rows under L2, which may need a power-of-two scale to fit
 * fp16. Given, it fixes the scale, and a chunk that overflows at it fails the round. Left at 0,
 * each chunk is scaled by the factor its own peak and the leaders' call for. Leader assignment
 * compares one point's distances to every leader, and a power-of-two scale multiplies all of them
 * exactly, so the buckets are the ones the global scale gives; only fp16 subnormals, around 2^-29
 * of the peak, could round differently. The global peak is reduced along the way and returned.
 *
 * With `pinned_staging` a chunk is copied into a pinned buffer first and uploaded from there;
 * without it the upload reads the pageable rows directly and the driver stages them, which blocks
 * only the worker that issued it and runs well below the pinned rate.
 *
 * With `operand_out` and `norms_out`, device arrays of `[n_rows, dim]` and `[n_rows]`, every
 * chunk's converted rows and norms are also kept there, so the later stages of an in-core build can
 * read the operand without the input ever reaching the device. With `host_operand_out`, a host
 * array of `[n_rows, dim]`, the converted rows are copied back into host memory instead or as well,
 * for stages that stage the operand back a part at a time; the workspace must then be built with
 * `host_operand`. Either way the operand is at the global scale: a chunk that was scaled
 * differently is converted again once the global peak is known.
 */
template <typename T>
struct round0_host_source {
  const T* data;
  bool normalize         = false;
  float max_abs          = 0.0f;
  bool pinned_staging    = true;
  half* operand_out      = nullptr;
  float* norms_out       = nullptr;
  half* host_operand_out = nullptr;
};

/**
 * The fp16 conversion round 0 found the dataset needs: the peak magnitude and the scale
 * `half_cast_scale` gives it, which the later stages convert at. A peak of 0 means none was needed:
 * the input was already the scoring operand, not `float`, or normalized.
 */
struct round0_result {
  float peak  = 0.0f;
  float scale = 1.0f;
};

/** Where round 0's time went, summed over workers, which overlap one another. */
struct round0_stats {
  int64_t n_chunks   = 0;
  int64_t chunk_rows = 0;
  int64_t n_slots    = 0;
  int64_t h2d_bytes  = 0;
  double stage_ms    = 0.0;
  double h2d_ms      = 0.0;
  double compute_ms  = 0.0;
  double d2h_ms      = 0.0;
  /** Copying converted rows into `host_operand_out`, after their transfer back. */
  double host_copy_ms = 0.0;
  double finish_ms    = 0.0;
  double finalize_ms  = 0.0;
  double wall_ms      = 0.0;
};

/** One (slot, point) pair per assignment of `size` points starting at id `first`. */
RAFT_KERNEL emit_round0_pairs_kernel(const id_t* __restrict__ sel_slots,
                                     int64_t size,
                                     int64_t fanout,
                                     id_t first,
                                     id_t* __restrict__ keys,
                                     id_t* __restrict__ vals)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size * fanout) { return; }
  keys[i] = sel_slots[i];
  vals[i] = first + static_cast<id_t>(i / fanout);
}

/**
 * Everything one worker stages round 0 through, allocated once for the plan's largest chunk and
 * reused by every call. Staging buffers are pinned host memory, which costs far more to allocate
 * than to use, so a workspace is meant to outlive many calls.
 */
struct round0_worker_state {
  rmm::device_uvector<id_t> qids;
  rmm::device_uvector<id_t> cids;
  rmm::device_uvector<half> data;
  rmm::device_uvector<float> norms;
  rmm::device_uvector<char> raw;
  rmm::device_uvector<char> leaders_raw;
  rmm::device_uvector<id_t> sel_ids;
  rmm::device_uvector<id_t> sel_slots;
  rmm::device_uvector<int64_t> slot_begin;
  rmm::device_uvector<int> overflowed;
  raft::pinned_vector<char, int64_t> h_in;
  raft::pinned_vector<int64_t, int64_t> h_slot_begin;
  raft::pinned_vector<id_t, int64_t> h_vals;
  /** A chunk's converted rows on their way back to the host; empty without `host_operand`. */
  raft::pinned_vector<half, int64_t> h_out;
  cudaEvent_t ev[4]{};
  round0_stats st;
  float peak         = 0.0f;
  float leader_peak  = 0.0f;
  float leader_scale = 0.0f;

  round0_worker_state(ooc_worker& wk,
                      const round0_plan& plan,
                      int64_t input_bytes,
                      bool host_operand = false)
    : qids(plan.chunk_rows, wk.stream(), wk.mr()),
      cids(plan.n_slots, wk.stream(), wk.mr()),
      data(input_bytes > 0 ? (plan.chunk_rows + plan.n_slots) * plan.dim : 0, wk.stream(), wk.mr()),
      norms(input_bytes > 0 ? plan.chunk_rows + plan.n_slots : 0, wk.stream(), wk.mr()),
      raw(plan.chunk_rows * plan.dim * input_bytes, wk.stream(), wk.mr()),
      leaders_raw(plan.n_slots * plan.dim * input_bytes, wk.stream(), wk.mr()),
      sel_ids(plan.chunk_rows * plan.fanout, wk.stream(), wk.mr()),
      sel_slots(plan.chunk_rows * plan.fanout, wk.stream(), wk.mr()),
      slot_begin(plan.n_slots + 1, wk.stream(), wk.mr()),
      overflowed(1, wk.stream(), wk.mr()),
      h_in(raft::make_pinned_vector<char, int64_t>(wk.res(),
                                                   plan.chunk_rows * plan.dim * input_bytes)),
      h_slot_begin(raft::make_pinned_vector<int64_t, int64_t>(wk.res(), plan.n_slots + 1)),
      h_vals(raft::make_pinned_vector<id_t, int64_t>(wk.res(), plan.chunk_rows * plan.fanout)),
      h_out(raft::make_pinned_vector<half, int64_t>(wk.res(),
                                                    host_operand ? plan.chunk_rows * plan.dim : 0))
  {
    for (auto& e : ev) {
      RAFT_CUDA_TRY(cudaEventCreate(&e));
    }
  }
  ~round0_worker_state()
  {
    for (auto& e : ev) {
      RAFT_CUDA_TRY_NO_THROW(cudaEventDestroy(e));
    }
  }
  round0_worker_state(const round0_worker_state&)                    = delete;
  auto operator=(const round0_worker_state&) -> round0_worker_state& = delete;
};

/**
 * Per-worker state for `ooc_round0`, for one plan and one input element size (0 for the
 * device-resident dataset), plus the host region every chunk's sorted points come back into. All
 * of it is allocated once and reused by every call.
 */
struct round0_workspace {
  int64_t input_bytes;
  /** Whether the workers can copy converted rows back to the host; see `host_operand_out`. */
  bool host_operand;
  std::vector<std::unique_ptr<round0_worker_state>> states;
  /** Chunk `c`'s points sorted by slot, at `[c * chunk_rows * fanout, ...)`. */
  host_vector<id_t> chunk_vals;
  /** Where each slot's points start within its chunk, `n_slots + 1` entries per chunk. */
  std::vector<int64_t> chunk_begin;
  /** The fp16 scale each chunk was converted at. */
  std::vector<float> chunk_scale;

  round0_workspace(const round0_plan& plan,
                   std::vector<std::unique_ptr<ooc_worker>>& workers,
                   int64_t input_bytes,
                   bool host_operand = false)
    : input_bytes(input_bytes),
      host_operand(host_operand),
      chunk_vals(static_cast<size_t>(plan.n_chunks() * plan.chunk_rows * plan.fanout)),
      chunk_begin(static_cast<size_t>(plan.n_chunks() * (plan.n_slots + 1))),
      chunk_scale(static_cast<size_t>(plan.n_chunks()), 1.0f)
  {
    for (auto& wk : workers) {
      states.push_back(std::make_unique<round0_worker_state>(*wk, plan, input_bytes, host_operand));
      RAFT_CUDA_TRY(cudaStreamSynchronize(wk->stream()));
    }
  }
};

/** Converts `n_rows` raw rows of `T` into the fp16 scoring operand on `wk`'s stream. */
template <typename T>
void round0_convert(ooc_worker& wk,
                    const T* src,
                    half* dst,
                    int64_t n_rows,
                    int64_t dim,
                    bool normalize,
                    float scale,
                    int* overflowed)
{
  if (normalize) {
    raft::launch_kernel(cuda::stream_ref{wk.stream()},
                        n_rows,
                        256,
                        normalize_rows_to_half_kernel<T, 256>,
                        src,
                        dst,
                        n_rows,
                        dim);
  } else {
    cast_to_half(wk.res(), src, dst, n_rows * dim, scale, overflowed);
  }
}

/** The asserted peak a source carries, 0 where it has none. */
inline auto src_max_abs(const round0_device_source&) -> float { return 0.0f; }
template <typename T>
auto src_max_abs(const round0_host_source<T>& s) -> float
{
  return s.max_abs;
}

/**
 * Round 0 of ball carving, a chunk of points per worker step, producing the top-level buckets on
 * the host in `out`, whose storage is reused when it is already the right size.
 *
 * Each chunk is scored against every leader, its (slot, point) pairs are sorted by slot on the
 * device, and the sorted points and per-slot counts come back. Once every chunk has, the buckets
 * are assembled by concatenating each slot's points in chunk order. Chunks cover ascending id
 * ranges and the device sort is stable, so every bucket lists its points in ascending id order,
 * the order the in-core round's single stable sort over all pairs gives, and the bucket ids are
 * the ones `ball_carve` assigns after it.
 *
 * Every chunk is scored with its points' global ids, whatever buffer their rows sit in: the top-k
 * breaks distance ties with a hash of the query's id, so a local id would resolve a tie
 * differently. The result therefore depends on the plan and not on where the rows live.
 *
 * With `take_turns`, workers run their top-k one at a time; see `device_turns`.
 */
template <typename Source>
auto ooc_round0(const index_params& params,
                const round0_plan& plan,
                const Source& src,
                std::vector<std::unique_ptr<ooc_worker>>& workers,
                round0_workspace& ws,
                cpu_runs& out,
                round0_stats* stats_out = nullptr,
                bool take_turns         = true) -> round0_result
{
  using clock         = std::chrono::steady_clock;
  const auto ms_since = [](clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  };
  const auto wall_start = clock::now();

  constexpr bool kOnDevice = std::is_same_v<Source, round0_device_source>;
  const int64_t n_rows     = plan.n_rows;
  const int64_t dim        = plan.dim;
  const int64_t fanout     = plan.fanout;
  const int64_t n_slots    = plan.n_slots;
  const int64_t cap        = plan.chunk_rows;
  const int64_t n_chunks   = plan.n_chunks();
  const auto n_workers     = static_cast<int64_t>(workers.size());
  RAFT_EXPECTS(static_cast<int64_t>(ws.states.size()) == n_workers,
               "gpipnn: round 0 workspace was built for a different worker count");
  auto& states = ws.states;

  // Only float rows under L2 are scaled, and then either by the asserted peak or chunk by chunk.
  bool scaled       = false;
  float fixed_scale = 1.0f;
  if constexpr (!kOnDevice) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(src.data)>>;
    RAFT_EXPECTS(ws.input_bytes == static_cast<int64_t>(sizeof(T)),
                 "gpipnn: round 0 workspace was built for a different input type");
    scaled = std::is_same_v<T, float> && !src.normalize;
    if (scaled && src.max_abs > 0.0f) { fixed_scale = half_cast_scale(src.max_abs); }
    RAFT_EXPECTS(src.host_operand_out == nullptr || ws.host_operand,
                 "gpipnn: round 0 workspace was built without host_operand");
  } else {
    RAFT_EXPECTS(ws.input_bytes == 0,
                 "gpipnn: round 0 workspace was built for host input, not the device dataset");
  }
  const bool per_chunk_scale = scaled && !(src_max_abs(src) > 0.0f);

  // Under a dry run nothing may execute: every buffer a call uses is already allocated in the
  // workspace and the workers' pools, so the call only lays the buckets out at the size they are
  // expected to have, `n_rows * fanout` memberships split evenly, for later stages to size from.
  if (workers.front()->dry_run()) {
    const int64_t total = n_rows * fanout;
    out.h_offsets.resize(n_slots + 1);
    for (int64_t k = 0; k <= n_slots; k++) {
      out.h_offsets[k] = total * k / n_slots;
    }
    out.h_bucket.resize(n_slots);
    std::iota(out.h_bucket.begin(), out.h_bucket.end(), int64_t{0});
    out.h_members.resize(total);
    if (stats_out != nullptr) {
      *stats_out            = round0_stats{};
      stats_out->n_chunks   = n_chunks;
      stats_out->chunk_rows = cap;
      stats_out->n_slots    = n_slots;
    }
    const float peak = scaled ? src_max_abs(src) : 0.0f;
    return round0_result{peak, half_cast_scale(peak)};
  }

  for (int64_t w = 0; w < n_workers; w++) {
    auto& wk    = *workers[w];
    auto& s     = *states[w];
    auto stream = wk.stream();
    s.st        = round0_stats{};
    s.peak      = 0.0f;
    if constexpr (kOnDevice) {
      raft::update_device(s.cids.data(), plan.leaders.data(), n_slots, stream);
    } else {
      using T = std::remove_cv_t<std::remove_pointer_t<decltype(src.data)>>;
      // The leaders' raw rows, gathered once per call and converted into the slots after the
      // largest chunk; per-chunk scaling converts them again whenever a chunk's scale changes.
      std::vector<T> h_leaders(static_cast<size_t>(n_slots * dim));
      for (int64_t j = 0; j < n_slots; j++) {
        std::memcpy(h_leaders.data() + j * dim,
                    src.data + static_cast<int64_t>(plan.leaders[j]) * dim,
                    static_cast<size_t>(dim) * sizeof(T));
      }
      auto* leaders_raw = reinterpret_cast<T*>(s.leaders_raw.data());
      raft::update_device(leaders_raw, h_leaders.data(), n_slots * dim, stream);
      RAFT_CUDA_TRY(cudaMemsetAsync(s.overflowed.data(), 0, sizeof(int), stream));
      s.leader_scale = 0.0f;
      if (per_chunk_scale) {
        if constexpr (std::is_same_v<T, float>) {
          s.leader_peak = finite_max_abs(wk.res(), leaders_raw, n_slots * dim, wk.mr());
        }
      } else {
        round0_convert(wk,
                       leaders_raw,
                       s.data.data() + cap * dim,
                       n_slots,
                       dim,
                       src.normalize,
                       fixed_scale,
                       scaled ? s.overflowed.data() : nullptr);
        row_norms(s.data.data() + cap * dim, n_slots, dim, s.norms.data() + cap, stream);
        s.leader_scale = fixed_scale;
      }
    }
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  }

  device_turns turns(take_turns);

  run_on_workers(workers, n_chunks, [&](ooc_worker& wk, int64_t w, int64_t c) {
    auto& s             = *states[w];
    auto stream         = wk.stream();
    auto mr             = wk.mr();
    const int64_t lo    = c * cap;
    const int64_t size  = std::min(cap, n_rows - lo);
    const int64_t pairs = size * fanout;

    raft::linalg::map_offset(wk.res(),
                             raft::make_device_vector_view<id_t, int64_t>(s.qids.data(), size),
                             [lo] __device__(int64_t i) { return static_cast<id_t>(lo + i); });
    raft::device_matrix_view<const half, int64_t, raft::row_major> data_view;
    raft::device_vector_view<const float, int64_t> norms_view;
    std::unique_lock<std::mutex> turn;
    if constexpr (kOnDevice) {
      RAFT_CUDA_TRY(cudaEventRecord(s.ev[0], stream));
      RAFT_CUDA_TRY(cudaEventRecord(s.ev[1], stream));
      turn       = turns.take(s.ev[1]);
      data_view  = src.data;
      norms_view = src.norms;
    } else {
      using T               = std::remove_cv_t<std::remove_pointer_t<decltype(src.data)>>;
      const T* rows         = src.data + lo * dim;
      const int64_t n_elems = size * dim;
      const T* upload_from  = rows;
      if (src.pinned_staging) {
        const auto t0       = clock::now();
        auto* dst           = reinterpret_cast<T*>(s.h_in.data_handle());
        const int64_t parts = wk.host_threads();
#pragma omp parallel for num_threads(wk.host_threads()) schedule(static)
        for (int64_t p = 0; p < parts; p++) {
          const int64_t a = n_elems * p / parts;
          const int64_t b = n_elems * (p + 1) / parts;
          std::memcpy(dst + a, rows + a, static_cast<size_t>(b - a) * sizeof(T));
        }
        s.st.stage_ms += ms_since(t0);
        upload_from = dst;
      }
      // Half rows need no conversion, so they go straight into the operand.
      const bool direct = std::is_same_v<T, half> && !src.normalize;
      auto* raw         = reinterpret_cast<T*>(s.raw.data());
      RAFT_CUDA_TRY(cudaEventRecord(s.ev[0], stream));
      raft::copy(direct ? reinterpret_cast<T*>(s.data.data()) : raw, upload_from, n_elems, stream);
      RAFT_CUDA_TRY(cudaEventRecord(s.ev[1], stream));
      s.st.h2d_bytes += n_elems * static_cast<int64_t>(sizeof(T));
      turn = turns.take(s.ev[1]);

      float scale = fixed_scale;
      if (!direct) {
        if (per_chunk_scale) {
          if constexpr (std::is_same_v<T, float>) {
            const float chunk_peak = finite_max_abs(wk.res(), raw, n_elems, mr);
            s.peak                 = std::max(s.peak, chunk_peak);
            scale                  = half_cast_scale(std::max(chunk_peak, s.leader_peak));
          }
          if (scale != s.leader_scale) {
            round0_convert(wk,
                           reinterpret_cast<const T*>(s.leaders_raw.data()),
                           s.data.data() + cap * dim,
                           n_slots,
                           dim,
                           false,
                           scale,
                           nullptr);
            row_norms(s.data.data() + cap * dim, n_slots, dim, s.norms.data() + cap, stream);
            s.leader_scale = scale;
          }
        }
        round0_convert(wk,
                       raw,
                       s.data.data(),
                       size,
                       dim,
                       src.normalize,
                       scale,
                       scaled && !per_chunk_scale ? s.overflowed.data() : nullptr);
      }
      row_norms(s.data.data(), size, dim, s.norms.data(), stream);
      ws.chunk_scale[c] = scale;
      if (src.operand_out != nullptr) {
        raft::copy(src.operand_out + lo * dim, s.data.data(), n_elems, stream);
        raft::copy(src.norms_out + lo, s.norms.data(), size, stream);
      }
      // Back through the worker's pinned buffer, which the stream sync below makes ready, and
      // from there into place; a copy straight into pageable memory would be staged by the driver.
      if (src.host_operand_out != nullptr) {
        raft::copy(s.h_out.data_handle(), s.data.data(), n_elems, stream);
      }
      // Global ids index the staged rows through a base shifted back by the chunk's first id:
      // the chunk's rows answer to ids [lo, lo + size), the leaders' to [lo + cap, ...). Only
      // those rows are ever read.
      const int64_t span = lo + cap + n_slots;
      data_view          = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
        s.data.data() - lo * dim, span, dim);
      norms_view = raft::make_device_vector_view<const float, int64_t>(s.norms.data() - lo, span);
      raft::linalg::map_offset(
        wk.res(),
        raft::make_device_vector_view<id_t, int64_t>(s.cids.data(), n_slots),
        [first = lo + cap] __device__(int64_t j) { return static_cast<id_t>(first + j); });
    }

    std::vector<segment> segments;
    for (int64_t q = 0; q < size; q += plan.segment_rows) {
      segments.push_back(segment{q, std::min(plan.segment_rows, size - q), 0, n_slots});
    }
    segmented_topk(
      wk.res(),
      data_view,
      norms_view,
      raft::make_device_vector_view<const id_t, int64_t>(s.qids.data(), size),
      raft::make_device_vector_view<const id_t, int64_t>(s.cids.data(), n_slots),
      segments,
      fanout,
      false,
      raft::make_device_matrix_view<id_t, int64_t, raft::row_major>(s.sel_ids.data(), size, fanout),
      std::nullopt,
      raft::make_device_matrix_view<id_t, int64_t, raft::row_major>(
        s.sel_slots.data(), size, fanout),
      mr);

    rmm::device_uvector<id_t> keys(pairs, stream, mr);
    rmm::device_uvector<id_t> vals(pairs, stream, mr);
    constexpr int kThreads = 256;
    raft::launch_kernel(cuda::stream_ref{stream},
                        (pairs + kThreads - 1) / kThreads,
                        kThreads,
                        emit_round0_pairs_kernel,
                        s.sel_slots.data(),
                        size,
                        fanout,
                        static_cast<id_t>(lo),
                        keys.data(),
                        vals.data());
    radix_sort_pairs_inplace(stream, keys, vals, pairs, std::max(1, key_bits(n_slots)), mr);
    thrust::lower_bound(raft::resource::get_thrust_policy(wk.res()),
                        keys.data(),
                        keys.data() + pairs,
                        thrust::counting_iterator<id_t>(0),
                        thrust::counting_iterator<id_t>(static_cast<id_t>(n_slots + 1)),
                        s.slot_begin.data());
    RAFT_CUDA_TRY(cudaEventRecord(s.ev[2], stream));
    device_turns::give(turn, s.ev[2]);
    raft::copy(s.h_slot_begin.data_handle(), s.slot_begin.data(), n_slots + 1, stream);
    raft::copy(s.h_vals.data_handle(), vals.data(), pairs, stream);
    RAFT_CUDA_TRY(cudaEventRecord(s.ev[3], stream));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));

    float ms = 0.0f;
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, s.ev[0], s.ev[1]));
    s.st.h2d_ms += ms;
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, s.ev[1], s.ev[2]));
    s.st.compute_ms += ms;
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, s.ev[2], s.ev[3]));
    s.st.d2h_ms += ms;

    if constexpr (!kOnDevice) {
      if (src.host_operand_out != nullptr) {
        const auto t1         = clock::now();
        const int64_t n_elems = size * dim;
        half* dst_rows        = src.host_operand_out + lo * dim;
        const half* from      = s.h_out.data_handle();
        const int64_t parts   = wk.host_threads();
#pragma omp parallel for num_threads(wk.host_threads()) schedule(static)
        for (int64_t p = 0; p < parts; p++) {
          const int64_t a = n_elems * p / parts;
          const int64_t b = n_elems * (p + 1) / parts;
          std::memcpy(dst_rows + a, from + a, static_cast<size_t>(b - a) * sizeof(half));
        }
        s.st.host_copy_ms += ms_since(t1);
      }
    }

    // Only the slots' points; pairs with no slot sorted past every real one.
    const auto t0       = clock::now();
    const auto* begin   = s.h_slot_begin.data_handle();
    const int64_t valid = begin[n_slots];
    std::copy(begin, begin + n_slots + 1, ws.chunk_begin.data() + c * (n_slots + 1));
    id_t* dst           = ws.chunk_vals.data() + c * cap * fanout;
    const id_t* src_ids = s.h_vals.data_handle();
    const int64_t parts = wk.host_threads();
#pragma omp parallel for num_threads(wk.host_threads()) schedule(static)
    for (int64_t p = 0; p < parts; p++) {
      const int64_t a = valid * p / parts;
      const int64_t b = valid * (p + 1) / parts;
      std::memcpy(dst + a, src_ids + a, static_cast<size_t>(b - a) * sizeof(id_t));
    }
    s.st.finish_ms += ms_since(t0);
  });

  round0_stats st;
  round0_result result;
  bool overflow = false;
  for (int64_t w = 0; w < n_workers; w++) {
    auto& s = *states[w];
    st.stage_ms += s.st.stage_ms;
    st.h2d_ms += s.st.h2d_ms;
    st.compute_ms += s.st.compute_ms;
    st.d2h_ms += s.st.d2h_ms;
    st.host_copy_ms += s.st.host_copy_ms;
    st.finish_ms += s.st.finish_ms;
    st.h2d_bytes += s.st.h2d_bytes;
    result.peak = std::max(result.peak, std::max(s.peak, s.leader_peak));
    if (scaled && !per_chunk_scale) {
      int flag = 0;
      raft::update_host(&flag, s.overflowed.data(), 1, workers[w]->stream());
      RAFT_CUDA_TRY(cudaStreamSynchronize(workers[w]->stream()));
      overflow = overflow || flag != 0;
    }
  }
  if (scaled && !per_chunk_scale) { result.peak = src_max_abs(src); }
  RAFT_EXPECTS(!overflow,
               "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
               "conversion to half overflowed; every distance touching those elements would "
               "be NaN. Raise it, or leave it at 0 to have the build measure it",
               static_cast<double>(src_max_abs(src)));
  result.scale = scaled ? half_cast_scale(result.peak) : 1.0f;
  if (!scaled) { result.peak = 0.0f; }

  // The operand kept for the later stages has to be at the global scale throughout; a chunk whose
  // own peak called for a different one is uploaded and converted again, then put in place.
  if constexpr (!kOnDevice) {
    using T                  = std::remove_cv_t<std::remove_pointer_t<decltype(src.data)>>;
    const bool keeps_operand = src.operand_out != nullptr || src.host_operand_out != nullptr;
    if (keeps_operand && per_chunk_scale) {
      std::vector<int64_t> redo;
      for (int64_t c = 0; c < n_chunks; c++) {
        if (ws.chunk_scale[c] != result.scale) { redo.push_back(c); }
      }
      run_on_workers(
        workers, static_cast<int64_t>(redo.size()), [&](ooc_worker& wk, int64_t w, int64_t i) {
          auto& s               = *states[w];
          auto stream           = wk.stream();
          const int64_t lo      = redo[i] * cap;
          const int64_t size    = std::min(cap, n_rows - lo);
          const int64_t n_elems = size * dim;
          auto* raw             = reinterpret_cast<T*>(s.raw.data());
          raft::copy(raw, src.data + lo * dim, n_elems, stream);
          round0_convert(wk, raw, s.data.data(), size, dim, false, result.scale, nullptr);
          if (src.operand_out != nullptr) {
            raft::copy(src.operand_out + lo * dim, s.data.data(), n_elems, stream);
            row_norms(src.operand_out + lo * dim, size, dim, src.norms_out + lo, stream);
          }
          if (src.host_operand_out != nullptr) {
            raft::copy(s.h_out.data_handle(), s.data.data(), n_elems, stream);
          }
          RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
          if (src.host_operand_out != nullptr) {
            std::memcpy(src.host_operand_out + lo * dim,
                        s.h_out.data_handle(),
                        static_cast<size_t>(n_elems) * sizeof(half));
          }
          ws.chunk_scale[redo[i]] = result.scale;
        });
    }
  }

  // Each slot's points, chunk after chunk; empty slots make no run.
  const auto t0 = clock::now();
  auto count_of = [&](int64_t c, int64_t k) {
    const int64_t* b = ws.chunk_begin.data() + c * (n_slots + 1);
    return b[k + 1] - b[k];
  };
  std::vector<int64_t> slot_base(n_slots + 1, 0);
  for (int64_t k = 0; k < n_slots; k++) {
    int64_t total = 0;
    for (int64_t c = 0; c < n_chunks; c++) {
      total += count_of(c, k);
    }
    slot_base[k + 1] = slot_base[k] + total;
  }
  const int64_t total = slot_base[n_slots];
  out.h_offsets.clear();
  for (int64_t k = 0; k < n_slots; k++) {
    if (slot_base[k + 1] > slot_base[k]) { out.h_offsets.push_back(slot_base[k]); }
  }
  out.h_offsets.push_back(total);
  out.h_bucket.resize(out.h_offsets.size() - 1);
  std::iota(out.h_bucket.begin(), out.h_bucket.end(), int64_t{0});
  if (static_cast<int64_t>(out.h_members.size()) != total) { out.h_members.resize(total); }

  // Slot by slot, each slot's share from every chunk in chunk order. Slots are disjoint ranges of
  // the output, so they fill in parallel, which is also what first touches the output's pages.
#pragma omp parallel for schedule(dynamic, 8)
  for (int64_t k = 0; k < n_slots; k++) {
    int64_t at = slot_base[k];
    for (int64_t c = 0; c < n_chunks; c++) {
      const int64_t n = count_of(c, k);
      if (n == 0) { continue; }
      const int64_t a = ws.chunk_begin[c * (n_slots + 1) + k];
      std::memcpy(out.h_members.data() + at,
                  ws.chunk_vals.data() + c * cap * fanout + a,
                  static_cast<size_t>(n) * sizeof(id_t));
      at += n;
    }
  }
  st.finalize_ms = ms_since(t0);
  st.n_chunks    = n_chunks;
  st.chunk_rows  = cap;
  st.n_slots     = n_slots;
  st.wall_ms     = ms_since(wall_start);
  if (stats_out != nullptr) { *stats_out = st; }
  return result;
}

/**
 * Uploads host runs into device runs, for in-core rounds to continue from. Under a dry run the
 * device arrays are only allocated.
 */
inline auto to_device_runs(raft::resources const& res, const cpu_runs& h) -> runs
{
  auto stream = raft::resource::get_cuda_stream(res);
  runs out(stream);
  out.members.resize(h.h_members.size(), stream);
  if (raft::resource::get_dry_run_flag(res)) {
    out.offsets.resize(h.h_offsets.size(), stream);
    out.h_offsets = h.h_offsets;
    out.h_bucket  = h.h_bucket;
    return out;
  }
  raft::update_device(out.members.data(), h.h_members.data(), h.h_members.size(), stream);
  set_layout(res, out, std::vector<int64_t>(h.h_offsets), std::vector<int64_t>(h.h_bucket));
  return out;
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
