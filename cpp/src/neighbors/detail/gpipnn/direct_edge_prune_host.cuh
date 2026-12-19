/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "direct_edge_prune.cuh"
#include "hash_prune.cuh"
#include "out_of_core/pinned_arena.cuh"

#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/pinned_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * HashPrune reservoirs moved to pinned host memory, for a DirectEdgePrune that does not keep them
 * on the device.
 *
 * Only `ids` and `dists` are the size of the reservoir. The counts are 4 bytes per point, about
 * 1/`l_max` of it, so a copy stays on the device for the kernel and another on the host for the
 * staged path's batch planner.
 */
struct host_reservoirs {
  raft::pinned_matrix<id_t, int64_t> ids;
  raft::pinned_matrix<float, int64_t> dists;
  std::vector<uint32_t> counts;
  rmm::device_uvector<uint32_t> d_counts;
  int64_t l_max;

  [[nodiscard]] auto n_rows() const -> int64_t { return ids.extent(0); }
};

/**
 * Host reservoirs as the staged prune reads them: row `p` holds `counts[p]` entries at
 * `[p * l_max, p * l_max + counts[p])`. The staged prune only ever copies from these arrays on
 * the host, so they may be pageable.
 */
struct host_reservoir_view {
  const id_t* ids;
  const float* dists;
  const uint32_t* counts;
  int64_t n_rows;
  int64_t l_max;
};

inline auto view_of(const host_reservoirs& h) -> host_reservoir_view
{
  return host_reservoir_view{
    h.ids.data_handle(), h.dists.data_handle(), h.counts.data(), h.n_rows(), h.l_max};
}

/**
 * The graph `direct_edge_prune_kernel` writes when `prune_skipped`, built on the host straight from
 * host reservoirs: each row's nearest `degree` entries in distance order, then, in a row holding
 * fewer, the kernel's ring filler. Nothing is staged or copied to the device, and when the
 * reservoirs' ids already are `graph` (see `make_host_accumulator`) only the filler is written.
 */
inline void reservoir_rows_to_graph(const host_reservoir_view& h,
                                    raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                    int n_threads)
{
  const int64_t n_rows = graph.extent(0);
  const int64_t degree = graph.extent(1);
#pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t p = 0; p < n_rows; p++) {
    const id_t* row    = h.ids + p * h.l_max;
    const int64_t c    = h.counts[p];
    const int64_t kept = std::min(c, degree);
    id_t* out          = graph.data_handle() + p * degree;
    if (out != row) { std::copy(row, row + kept, out); }
    const auto holds = [&](id_t key) { return std::find(row, row + c, key) != row + c; };
    int64_t offset   = 1;
    for (int64_t i = kept; i < degree; i++) {
      while (offset < n_rows && holds(static_cast<id_t>((p + offset) % n_rows))) {
        offset++;
      }
      if (offset >= n_rows) { offset = n_rows - 1; }
      out[i] = static_cast<id_t>((p + offset) % n_rows);
      offset++;
    }
  }
}

/** Allocates pinned reservoirs for `n_rows` rows of `l_max` entries, without filling them. */
inline auto allocate_host_reservoirs(raft::resources const& res, int64_t n_rows, int64_t l_max)
  -> host_reservoirs
{
  return host_reservoirs{
    raft::make_pinned_matrix<id_t, int64_t>(res, n_rows, l_max),
    raft::make_pinned_matrix<float, int64_t>(res, n_rows, l_max),
    std::vector<uint32_t>(n_rows),
    rmm::device_uvector<uint32_t>(n_rows, raft::resource::get_cuda_stream(res)),
    l_max};
}

/** Copies a filled accumulator's reservoirs into `h`. Synchronizes the stream. */
inline void copy_reservoirs_to_host(raft::resources const& res,
                                    const accumulator& acc,
                                    host_reservoirs& h)
{
  auto stream          = raft::resource::get_cuda_stream(res);
  const int64_t n_rows = static_cast<int64_t>(acc.counts.size());
  const int64_t l_max  = acc.l_max;
  RAFT_EXPECTS(h.n_rows() == n_rows && h.l_max == l_max,
               "gpipnn: host reservoirs were allocated for a different shape");
  raft::copy(h.ids.data_handle(), acc.ids.data(), n_rows * l_max, stream);
  raft::copy(h.dists.data_handle(), acc.dists.data(), n_rows * l_max, stream);
  raft::copy(h.counts.data(), acc.counts.data(), n_rows, stream);
  raft::copy(h.d_counts.data(), acc.counts.data(), n_rows, stream);
  raft::resource::sync_stream(res);
}

/** Moves a filled accumulator's reservoirs into newly allocated pinned host memory. */
inline auto copy_reservoirs_to_host(raft::resources const& res, const accumulator& acc)
  -> host_reservoirs
{
  auto h = allocate_host_reservoirs(res, static_cast<int64_t>(acc.counts.size()), acc.l_max);
  copy_reservoirs_to_host(res, acc, h);
  return h;
}

/** The device address of a pinned host allocation, which the kernel reads over PCIe. */
template <typename T>
auto mapped_device_pointer(T* host_ptr) -> T*
{
  void* dev = nullptr;
  RAFT_CUDA_TRY(
    cudaHostGetDevicePointer(&dev, const_cast<void*>(static_cast<const void*>(host_ptr)), 0));
  return static_cast<T*>(dev);
}

/**
 * DirectEdgePrune reading the reservoirs and writing the graph through a zero-copy mapping of
 * pinned host memory.
 *
 * The kernel is the device one unchanged: each witness scan becomes a coalesced read of one host
 * row over PCIe, and each graph row one coalesced write. The graph is identical to the device
 * path's for the same `row_order`.
 *
 * `row_order` is a device array, or null for id order. `stats`, when given, is a device array of
 * three counters; see `direct_edge_prune_kernel`.
 */
inline void direct_edge_prune_zero_copy(raft::resources const& res,
                                        const host_reservoirs& h,
                                        const index_params& params,
                                        raft::pinned_matrix_view<id_t, int64_t> graph,
                                        const id_t* row_order     = nullptr,
                                        unsigned long long* stats = nullptr)
{
  const int64_t n_rows = graph.extent(0);
  const int64_t degree = graph.extent(1);
  RAFT_EXPECTS(n_rows == h.n_rows(), "gpipnn: graph and reservoirs disagree on the row count");
  const auto config = direct_edge_prune_config(h.l_max, degree);
  launch_direct_edge_prune(raft::resource::get_cuda_stream(res).get(),
                           config,
                           prune_launch_args{mapped_device_pointer(h.ids.data_handle()),
                                             mapped_device_pointer(h.dists.data_handle()),
                                             h.d_counts.data(),
                                             nullptr,
                                             row_order,
                                             n_rows,
                                             n_rows,
                                             h.l_max,
                                             degree,
                                             false,
                                             mapped_device_pointer(graph.data_handle()),
                                             stats},
                           params);
}

/** Knobs of `direct_edge_prune_staged`. None of them changes the graph. */
struct staged_prune_options {
  /** Device memory, in MiB, the reservoir rows of one staging buffer may occupy. Two exist. */
  int64_t staging_mib = 1024;
  /** Most rows pruned per batch. */
  int64_t max_batch_rows = int64_t{1} << 18;
};

/**
 * What a staged prune moved and where its time went.
 *
 * The host phases are wall time on the calling thread: `plan_ms` is time spent waiting for the
 * background planner, `wait_ms` time spent waiting for the device. The device phases are sums of
 * CUDA event intervals on three streams that overlap one another and the host phases, so they do
 * not add up to `wall_ms`; the gap between them and `wall_ms` is the overlap the pipeline achieved.
 */
struct staged_prune_stats {
  int64_t n_batches   = 0;
  int64_t staged_rows = 0;
  int64_t h2d_bytes   = 0;
  int64_t d2h_bytes   = 0;
  double plan_ms      = 0.0;
  double gather_ms    = 0.0;
  double wait_ms      = 0.0;
  double place_ms     = 0.0;
  double h2d_ms       = 0.0;
  double kernel_ms    = 0.0;
  double d2h_ms       = 0.0;
  double wall_ms      = 0.0;
};

/** Points each staged id at its row of the staging buffer. */
RAFT_KERNEL scatter_row_slots_kernel(const id_t* __restrict__ ids,
                                     int64_t n,
                                     int32_t* __restrict__ row_slot)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { row_slot[ids[i]] = static_cast<int32_t>(i); }
}

/** An owned CUDA event with timing enabled. */
class timed_event {
 public:
  timed_event() { RAFT_CUDA_TRY(cudaEventCreate(&event_)); }
  ~timed_event() { RAFT_CUDA_TRY_NO_THROW(cudaEventDestroy(event_)); }
  timed_event(const timed_event&)                    = delete;
  auto operator=(const timed_event&) -> timed_event& = delete;

  void record(cudaStream_t s) { RAFT_CUDA_TRY(cudaEventRecord(event_, s)); }
  [[nodiscard]] auto get() const -> cudaEvent_t { return event_; }
  [[nodiscard]] auto ms_since(const timed_event& begin) const -> double
  {
    float ms = 0.0f;
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, begin.event_, event_));
    return ms;
  }

 private:
  cudaEvent_t event_{};
};

/** An owned non-blocking stream. */
class owned_stream {
 public:
  owned_stream() { RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~owned_stream() { RAFT_CUDA_TRY_NO_THROW(cudaStreamDestroy(stream_)); }
  owned_stream(const owned_stream&)                    = delete;
  auto operator=(const owned_stream&) -> owned_stream& = delete;

  [[nodiscard]] auto get() const -> cudaStream_t { return stream_; }

 private:
  cudaStream_t stream_{};
};

/**
 * One batch of a staged prune: it prunes `row_order[row_begin, row_end)` and stages `unions`, the
 * deduplicated set of those rows and the candidates of theirs that can be scanned.
 */
struct staged_batch {
  int64_t row_begin;
  int64_t row_end;
  std::vector<id_t> unions;
};

/**
 * Packs `row_order` greedily into batches whose union stays within `union_cap` rows and whose row
 * count stays within `batch_cap`, on background threads, handing them out in order. A row brings
 * itself and its first `witness_rows` candidates, the ones whose reservoirs it can scan.
 *
 * The order is cut into contiguous chunks, each planned by a thread of its own with its own
 * per-point membership stamps. A chunk's batches are handed over as soon as each is planned, so
 * planning overlaps the transfers rather than preceding them. A chunk's last batch may be short,
 * which costs amplification when it is the union rather than `batch_cap` that closes batches. A
 * single row always fits (`union_cap > l_max`), so every batch makes progress.
 */
class staged_batch_planner {
 public:
  staged_batch_planner(const host_reservoir_view& h,
                       const std::vector<id_t>& row_order,
                       int64_t witness_rows,
                       int64_t union_cap,
                       int64_t batch_cap)
    : h_(h),
      order_(row_order),
      witness_rows_(witness_rows),
      union_cap_(union_cap),
      batch_cap_(batch_cap)
  {
    // Each chunk holds a stamp per point, so the chunk count is bounded by memory as well as
    // cores, and half the cores are left for the gather the planned batches feed. Chunks are
    // whole multiples of `batch_cap` rows, so where that cap is what ends batches, chunking adds
    // no short batch at all.
    constexpr int64_t kMaxChunks = 16;
    const int64_t n_rows         = static_cast<int64_t>(order_.size());
    const int64_t cores          = std::max<int64_t>(1, std::thread::hardware_concurrency());
    const int64_t full_batches   = (n_rows + batch_cap_ - 1) / batch_cap_;
    const int64_t target =
      std::clamp<int64_t>(full_batches, 1, std::min(kMaxChunks, std::max<int64_t>(1, cores / 2)));
    const int64_t chunk_rows = batch_cap_ * ((full_batches + target - 1) / target);
    for (int64_t lo = 0; lo < n_rows; lo += chunk_rows) {
      queues_.push_back(std::make_unique<chunk_queue>());
    }
    for (size_t chunk = 0; chunk < queues_.size(); chunk++) {
      const int64_t lo = static_cast<int64_t>(chunk) * chunk_rows;
      const int64_t hi = std::min(n_rows, lo + chunk_rows);
      threads_.emplace_back([this, chunk, lo, hi] { plan_chunk(*queues_[chunk], lo, hi); });
    }
  }

  /** Threads planning concurrently with the caller. */
  [[nodiscard]] auto n_threads() const -> int64_t { return static_cast<int64_t>(threads_.size()); }

  staged_batch_planner(const staged_batch_planner&)                    = delete;
  auto operator=(const staged_batch_planner&) -> staged_batch_planner& = delete;

  ~staged_batch_planner()
  {
    for (auto& t : threads_) {
      t.join();
    }
  }

  /** The next batch in row order, or nothing once every row is handed out. */
  auto next() -> std::optional<staged_batch>
  {
    while (current_ < queues_.size()) {
      auto& q = *queues_[current_];
      std::unique_lock lock(q.m);
      q.cv.wait(lock, [&] { return !q.ready.empty() || q.done; });
      if (q.error) { std::rethrow_exception(q.error); }
      if (!q.ready.empty()) {
        auto batch = std::move(q.ready.front());
        q.ready.pop_front();
        return batch;
      }
      current_++;
    }
    return std::nullopt;
  }

 private:
  struct chunk_queue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<staged_batch> ready;
    bool done = false;
    std::exception_ptr error;
  };

  void plan_chunk(chunk_queue& q, int64_t lo, int64_t hi) noexcept
  {
    try {
      const int64_t l_max = h_.l_max;
      const id_t* ids     = h_.ids;
      // The batch number in which each id last joined a union, so membership needs no clearing.
      // Zero is never a batch number, which is what a rolled-back id is reset to.
      std::vector<uint32_t> stamp(h_.n_rows, 0);
      uint32_t gen   = 0;
      int64_t cursor = lo;
      while (cursor < hi) {
        gen++;
        staged_batch batch{cursor, cursor, {}};
        auto& un = batch.unions;
        while (cursor < hi && batch.row_end - batch.row_begin < batch_cap_) {
          const id_t p     = order_[cursor];
          const id_t* cand = ids + static_cast<int64_t>(p) * l_max;
          const auto c     = std::min(static_cast<int64_t>(h_.counts[p]), witness_rows_);
          const auto mark  = un.size();
          if (stamp[p] != gen) {
            stamp[p] = gen;
            un.push_back(p);
          }
          for (int64_t j = 0; j < c; j++) {
            if (stamp[cand[j]] != gen) {
              stamp[cand[j]] = gen;
              un.push_back(cand[j]);
            }
          }
          if (batch.row_end > batch.row_begin && static_cast<int64_t>(un.size()) > union_cap_) {
            // This row overflows the batch, so it opens the next one instead.
            for (auto u = mark; u < un.size(); u++) {
              stamp[un[u]] = 0;
            }
            un.resize(mark);
            break;
          }
          batch.row_end = ++cursor;
        }
        {
          std::scoped_lock lock(q.m);
          q.ready.push_back(std::move(batch));
        }
        q.cv.notify_one();
      }
    } catch (...) {
      std::scoped_lock lock(q.m);
      q.error = std::current_exception();
    }
    {
      std::scoped_lock lock(q.m);
      q.done = true;
    }
    q.cv.notify_one();
  }

  host_reservoir_view h_;
  const std::vector<id_t>& order_;
  int64_t witness_rows_;
  int64_t union_cap_;
  int64_t batch_cap_;
  std::vector<std::unique_ptr<chunk_queue>> queues_;
  std::vector<std::thread> threads_;
  size_t current_ = 0;
};

/**
 * One of a staged prune's two alternating buffers, on both sides of the bus.
 *
 * The host side is either pinned for the slot alone or carved from a block the caller pinned
 * (see `staged_prune_workspace`), which is how a build reuses one pinned block across stages.
 */
struct staging_slot {
  std::optional<raft::pinned_vector<std::byte, int64_t>> owned;
  id_t* h_ids        = nullptr;
  float* h_dists     = nullptr;
  uint32_t* h_counts = nullptr;
  id_t* h_union      = nullptr;
  id_t* h_rows       = nullptr;
  id_t* h_graph      = nullptr;
  rmm::device_uvector<id_t> d_ids;
  rmm::device_uvector<float> d_dists;
  rmm::device_uvector<uint32_t> d_counts;
  rmm::device_uvector<id_t> d_union;
  rmm::device_uvector<id_t> d_rows;
  rmm::device_uvector<id_t> d_graph;
  timed_event h2d_begin, h2d_end, kernel_begin, kernel_end, d2h_begin, d2h_end;
  int64_t n_batch = 0;
  bool in_flight  = false;

  /** Pinned host bytes one slot carves. */
  static auto host_bytes(int64_t union_cap, int64_t l_max, int64_t batch_cap, int64_t degree)
    -> int64_t
  {
    return 2 * pinned_align_up(union_cap * l_max * 4) + 2 * pinned_align_up(union_cap * 4) +
           pinned_align_up(batch_cap * 4) + pinned_align_up(batch_cap * degree * 4);
  }

  /** `host`, when given, must hold `host_bytes(...)`; otherwise the slot pins its own. */
  staging_slot(raft::resources const& res,
               int64_t union_cap,
               int64_t l_max,
               int64_t batch_cap,
               int64_t degree,
               std::byte* host = nullptr)
    : d_ids(union_cap * l_max, raft::resource::get_cuda_stream(res)),
      d_dists(union_cap * l_max, raft::resource::get_cuda_stream(res)),
      d_counts(union_cap, raft::resource::get_cuda_stream(res)),
      d_union(union_cap, raft::resource::get_cuda_stream(res)),
      d_rows(batch_cap, raft::resource::get_cuda_stream(res)),
      d_graph(batch_cap * degree, raft::resource::get_cuda_stream(res))
  {
    const int64_t bytes = host_bytes(union_cap, l_max, batch_cap, degree);
    if (host == nullptr) {
      owned.emplace(raft::make_pinned_vector<std::byte, int64_t>(res, bytes));
      host = owned->data_handle();
    }
    pinned_cursor c(host, bytes);
    h_ids    = c.take<id_t>(union_cap * l_max);
    h_dists  = c.take<float>(union_cap * l_max);
    h_counts = c.take<uint32_t>(union_cap);
    h_union  = c.take<id_t>(union_cap);
    h_rows   = c.take<id_t>(batch_cap);
    h_graph  = c.take<id_t>(batch_cap * degree);
  }
};

/**
 * Rows one staging buffer holds: what `staging_mib` affords, but never more than the dataset has,
 * since a union is a set of distinct rows. A single row brings itself and up to `l_max`
 * candidates, so a batch always fits one.
 */
inline auto staged_union_cap(int64_t n_rows, int64_t l_max, const staged_prune_options& opts)
  -> int64_t
{
  const int64_t affordable =
    (opts.staging_mib << 20) / (l_max * static_cast<int64_t>(sizeof(id_t) + sizeof(float)));
  return std::min(n_rows, std::max<int64_t>(l_max + 1, affordable));
}

/** Most rows one staged batch prunes. */
inline auto staged_batch_cap(int64_t n_rows, const staged_prune_options& opts) -> int64_t
{
  return std::max<int64_t>(1, std::min(opts.max_batch_rows, n_rows));
}

/**
 * Buffers and streams of `direct_edge_prune_staged`, which a caller pruning repeatedly can keep
 * so that pinning gigabytes of staging memory is not paid on every call.
 *
 * Device memory is two staging buffers of `staging_mib` each, two batch graphs, and a 4-byte map
 * per point.
 */
struct staged_prune_workspace {
  int64_t n_rows;
  int64_t l_max;
  int64_t degree;
  int64_t union_cap;
  int64_t batch_cap;
  owned_stream h2d;
  owned_stream d2h;
  std::unique_ptr<staging_slot> slots[2];
  rmm::device_uvector<int32_t> row_slot;

  /** Pinned host bytes the workspace needs, to size a block passed to the constructor. */
  static auto host_bytes(int64_t n_rows,
                         int64_t l_max,
                         int64_t degree,
                         const staged_prune_options& opts = {}) -> int64_t
  {
    return 2 *
           staging_slot::host_bytes(
             staged_union_cap(n_rows, l_max, opts), l_max, staged_batch_cap(n_rows, opts), degree);
  }

  /**
   * `host`, when given, is a pinned block of at least `host_bytes(...)` the workspace carves its
   * staging from and that must outlive it; otherwise the workspace pins its own.
   */
  staged_prune_workspace(raft::resources const& res,
                         int64_t n_rows,
                         int64_t l_max,
                         int64_t degree,
                         const staged_prune_options& opts = {},
                         std::byte* host                  = nullptr)
    : n_rows(n_rows),
      l_max(l_max),
      degree(degree),
      union_cap(staged_union_cap(n_rows, l_max, opts)),
      batch_cap(staged_batch_cap(n_rows, opts)),
      row_slot(n_rows, raft::resource::get_cuda_stream(res))
  {
    const int64_t slot_bytes = staging_slot::host_bytes(union_cap, l_max, batch_cap, degree);
    for (int i = 0; i < 2; i++) {
      slots[i] = std::make_unique<staging_slot>(res,
                                                union_cap,
                                                l_max,
                                                batch_cap,
                                                degree,
                                                host == nullptr ? nullptr : host + i * slot_bytes);
    }
    // The copy streams do not order against the allocations above.
    raft::resource::sync_stream(res);
  }
};

/**
 * DirectEdgePrune over host-resident reservoirs, staging the rows each batch needs onto the
 * device.
 *
 * Rows are taken in `row_order` (empty for id order) and packed into batches. A batch stages its
 * own rows plus the rows of their first `max_witnesses` candidates, deduplicated: only those can
 * be scanned, so with a limit a row needs at most `max_witnesses + 1` rows staged. Taking rows in
 * leaf order is what keeps the union smaller still: a row's candidates are its near neighbours,
 * and so are the other rows of its batch.
 *
 * Batches are planned on background threads (see `staged_batch_planner`) and consumed as they
 * arrive. Two staging slots alternate: while batch k is pruned, the host gathers batch k+1 into
 * pinned memory and its upload follows on a copy stream; batch k's graph rows come back on a
 * third stream and are placed into `graph` once the slot is needed again. A per-point map on the
 * device, rewritten for each batch's union on the compute stream, tells the kernel where each
 * staged row landed, and each staged row brings its count along. Entries left in the map from
 * earlier batches are never read, since a batch only looks up its own union.
 *
 * The reservoirs are only read by the host gather, so they may be pageable.
 *
 * The graph is identical to the device path's.
 */
inline auto direct_edge_prune_staged(raft::resources const& res,
                                     const host_reservoir_view& h,
                                     const std::vector<id_t>& row_order,
                                     const index_params& params,
                                     raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                     staged_prune_workspace& ws) -> staged_prune_stats
{
  using clock         = std::chrono::steady_clock;
  const auto ms_since = [](clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  };
  const auto wall_start = clock::now();

  const int64_t n_rows = graph.extent(0);
  const int64_t degree = graph.extent(1);
  const int64_t l_max  = h.l_max;
  RAFT_EXPECTS(n_rows == h.n_rows, "gpipnn: graph and reservoirs disagree on the row count");
  RAFT_EXPECTS(ws.n_rows == n_rows && ws.l_max == l_max && ws.degree == degree,
               "gpipnn: staged prune workspace was built for a different shape");
  RAFT_EXPECTS(row_order.empty() || static_cast<int64_t>(row_order.size()) == n_rows,
               "gpipnn: row_order must be empty or cover every row");

  staged_prune_stats stats;
  std::vector<id_t> id_order;
  if (row_order.empty()) {
    id_order.resize(n_rows);
    for (int64_t i = 0; i < n_rows; i++) {
      id_order[i] = static_cast<id_t>(i);
    }
  }
  const auto& order = row_order.empty() ? id_order : row_order;
  staged_batch_planner planner(
    h,
    order,
    kernel_alpha(params) < 1.0f ? 0 : std::min<int64_t>(l_max, kernel_max_witnesses(params)),
    ws.union_cap,
    ws.batch_cap);
  // A parallel loop with a statically scheduled thread descheduled waits for it, so the gather
  // and placement loops stay off the cores the planners occupy.
  const int host_threads = static_cast<int>(std::max<int64_t>(
    1, static_cast<int64_t>(std::thread::hardware_concurrency()) - planner.n_threads()));

  const int64_t row_bytes    = l_max * static_cast<int64_t>(sizeof(id_t) + sizeof(float));
  const auto config          = direct_edge_prune_config(l_max, degree);
  const cudaStream_t compute = raft::resource::get_cuda_stream(res).get();
  const cudaStream_t h2d     = ws.h2d.get();
  const cudaStream_t d2h     = ws.d2h.get();
  const id_t* ids            = h.ids;
  const float* dists         = h.dists;
  id_t* out                  = graph.data_handle();

  // Waits for a slot's batch to come back and places its graph rows.
  auto retire = [&](staging_slot& s) {
    if (!s.in_flight) { return; }
    auto t1 = clock::now();
    RAFT_CUDA_TRY(cudaEventSynchronize(s.d2h_end.get()));
    stats.wait_ms += ms_since(t1);
    stats.h2d_ms += s.h2d_end.ms_since(s.h2d_begin);
    stats.kernel_ms += s.kernel_end.ms_since(s.kernel_begin);
    stats.d2h_ms += s.d2h_end.ms_since(s.d2h_begin);

    t1               = clock::now();
    const id_t* rows = s.h_rows;
    const id_t* src  = s.h_graph;
    const int64_t nb = s.n_batch;
#pragma omp parallel for schedule(static) num_threads(host_threads)
    for (int64_t i = 0; i < nb; i++) {
      std::memcpy(out + static_cast<int64_t>(rows[i]) * degree,
                  src + i * degree,
                  static_cast<size_t>(degree) * sizeof(id_t));
    }
    stats.place_ms += ms_since(t1);
    s.in_flight = false;
  };

  int64_t n_batches = 0;
  while (true) {
    auto t1    = clock::now();
    auto batch = planner.next();
    stats.plan_ms += ms_since(t1);
    if (!batch) { break; }
    auto& s = *ws.slots[n_batches % 2];
    retire(s);

    // Gather only the held prefix of each row; the rest of a staged row is never read.
    t1                 = clock::now();
    const auto n_union = static_cast<int64_t>(batch->unions.size());
    s.n_batch          = batch->row_end - batch->row_begin;
    id_t* un           = s.h_union;
    id_t* rows         = s.h_rows;
    id_t* sid          = s.h_ids;
    float* sd          = s.h_dists;
    uint32_t* sc       = s.h_counts;
    std::memcpy(un, batch->unions.data(), static_cast<size_t>(n_union) * sizeof(id_t));
    std::memcpy(
      rows, order.data() + batch->row_begin, static_cast<size_t>(s.n_batch) * sizeof(id_t));
#pragma omp parallel for schedule(static) num_threads(host_threads)
    for (int64_t u = 0; u < n_union; u++) {
      const int64_t src = static_cast<int64_t>(un[u]) * l_max;
      const auto c      = h.counts[un[u]];
      sc[u]             = c;
      std::memcpy(sid + u * l_max, ids + src, static_cast<size_t>(c) * sizeof(id_t));
      std::memcpy(sd + u * l_max, dists + src, static_cast<size_t>(c) * sizeof(float));
    }
    stats.gather_ms += ms_since(t1);

    s.h2d_begin.record(h2d);
    raft::copy(s.d_ids.data(), sid, n_union * l_max, h2d);
    raft::copy(s.d_dists.data(), sd, n_union * l_max, h2d);
    raft::copy(s.d_counts.data(), sc, n_union, h2d);
    raft::copy(s.d_union.data(), un, n_union, h2d);
    raft::copy(s.d_rows.data(), rows, s.n_batch, h2d);
    s.h2d_end.record(h2d);

    RAFT_CUDA_TRY(cudaStreamWaitEvent(compute, s.h2d_end.get(), 0));
    s.kernel_begin.record(compute);
    constexpr int kScatterThreads = 256;
    raft::launch_kernel(compute,
                        (n_union + kScatterThreads - 1) / kScatterThreads,
                        kScatterThreads,
                        scatter_row_slots_kernel,
                        s.d_union.data(),
                        n_union,
                        ws.row_slot.data());
    launch_direct_edge_prune(compute,
                             config,
                             prune_launch_args{s.d_ids.data(),
                                               s.d_dists.data(),
                                               s.d_counts.data(),
                                               ws.row_slot.data(),
                                               s.d_rows.data(),
                                               s.n_batch,
                                               n_rows,
                                               l_max,
                                               degree,
                                               true,
                                               s.d_graph.data(),
                                               nullptr},
                             params);
    s.kernel_end.record(compute);

    RAFT_CUDA_TRY(cudaStreamWaitEvent(d2h, s.kernel_end.get(), 0));
    s.d2h_begin.record(d2h);
    raft::copy(s.h_graph, s.d_graph.data(), s.n_batch * degree, d2h);
    s.d2h_end.record(d2h);
    s.in_flight = true;

    stats.staged_rows += n_union;
    stats.h2d_bytes +=
      n_union * row_bytes + (2 * n_union + s.n_batch) * static_cast<int64_t>(sizeof(id_t));
    stats.d2h_bytes += s.n_batch * degree * static_cast<int64_t>(sizeof(id_t));
    n_batches++;
  }
  // The older batch is in the slot the next batch would have taken.
  retire(*ws.slots[n_batches % 2]);
  retire(*ws.slots[(n_batches + 1) % 2]);

  stats.n_batches = n_batches;
  stats.wall_ms   = ms_since(wall_start);
  return stats;
}

/** `direct_edge_prune_staged` with a workspace of its own. */
inline auto direct_edge_prune_staged(raft::resources const& res,
                                     const host_reservoir_view& h,
                                     const std::vector<id_t>& row_order,
                                     const index_params& params,
                                     raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                     const staged_prune_options& opts = {}) -> staged_prune_stats
{
  staged_prune_workspace ws(res, graph.extent(0), h.l_max, graph.extent(1), opts);
  return direct_edge_prune_staged(res, h, row_order, params, graph, ws);
}

/** `direct_edge_prune_staged` over pinned reservoirs. */
inline auto direct_edge_prune_staged(raft::resources const& res,
                                     const host_reservoirs& h,
                                     const std::vector<id_t>& row_order,
                                     const index_params& params,
                                     raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                     staged_prune_workspace& ws) -> staged_prune_stats
{
  return direct_edge_prune_staged(res, view_of(h), row_order, params, graph, ws);
}

inline auto direct_edge_prune_staged(raft::resources const& res,
                                     const host_reservoirs& h,
                                     const std::vector<id_t>& row_order,
                                     const index_params& params,
                                     raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                     const staged_prune_options& opts = {}) -> staged_prune_stats
{
  return direct_edge_prune_staged(res, view_of(h), row_order, params, graph, opts);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
