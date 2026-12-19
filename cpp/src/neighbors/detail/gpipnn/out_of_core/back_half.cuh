/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../direct_edge_prune_host.cuh"
#include "../partition.cuh"
#include "hash_records.cuh"
#include "host_hash_prune.cuh"
#include "pinned_arena.cuh"
#include "prune_order.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/** Host threads the out-of-core stages take: every core but the one driving the device. */
inline auto default_host_threads() -> int
{
  return std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 1);
}

/**
 * Where `ooc_hash_prune`'s time went. The device and host sides run concurrently, so the waits
 * say which one bounded the stage: `slot_wait_ms` is the device side blocked on the host merge,
 * `merge_idle_ms` the host merge waiting on the device.
 */
struct ooc_hash_prune_stats {
  /** Batch and record counts, and with `device.timed` the device phases. */
  reduce_stats device;
  /** Allocating and touching the host reservoirs, on a thread of its own. */
  double alloc_ms = 0.0;
  /** The merge thread waiting for that allocation before its first merge. */
  double alloc_wait_ms = 0.0;
  /** The device side waiting for the pinned block to finish pinning. */
  double pin_wait_ms   = 0.0;
  double slot_wait_ms  = 0.0;
  double merge_ms      = 0.0;
  double merge_idle_ms = 0.0;
  double order_ms      = 0.0;
  double wall_ms       = 0.0;
};

/**
 * Members one HashPrune batch takes when its leaves span at most `batch_rows` rows: the whole
 * dataset for leaves carved over all of it, a group's rows for a bucket group's.
 */
inline auto ooc_batch_members(const index_params& params, int64_t batch_rows, int64_t max_leaf)
  -> int64_t
{
  return std::max(
    hashed_batch_max_members(params, batch_rows, static_cast<int64_t>(params.leaf_degree)),
    max_leaf);
}

/** Pinned bytes one of `ooc_hash_prune`'s two slots needs; see `ooc_batch_members`. */
inline auto ooc_hash_prune_slot_bytes(const index_params& params,
                                      int64_t n_rows,
                                      int64_t batch_rows,
                                      int64_t max_leaf) -> int64_t
{
  const int64_t members = ooc_batch_members(params, batch_rows, max_leaf);
  const int64_t entries = members * static_cast<int64_t>(params.leaf_degree) * 2;
  return host_reduced_batch::host_bytes(std::min(entries, n_rows), entries) +
         pinned_align_up(members * static_cast<int64_t>(sizeof(id_t)));
}

/**
 * The staged prune's knobs on the out-of-core path. Its staging is part of the one pinned block a
 * build pins, and pinning holds up every other CUDA call meanwhile, so its buffers are a quarter of
 * the staged prune's default; the prune takes more, smaller batches in about the same time.
 */
inline auto ooc_staged_prune_options() -> staged_prune_options
{
  staged_prune_options opts;
  opts.staging_mib = 256;
  return opts;
}

/**
 * Pinned bytes the out-of-core back half needs: its two stages never hold their staging at once,
 * so one block sized for the larger serves both, and a skipped prune stages nothing. `batch_rows`
 * is as for `ooc_batch_members`.
 */
inline auto ooc_back_half_pinned_bytes(const index_params& params,
                                       int64_t n_rows,
                                       int64_t max_leaf,
                                       int64_t batch_rows = 0) -> int64_t
{
  if (batch_rows <= 0) { batch_rows = n_rows; }
  const int64_t hash_prune = 2 * ooc_hash_prune_slot_bytes(params, n_rows, batch_rows, max_leaf);
  if (prune_skipped(params)) { return hash_prune; }
  return std::max(
    hash_prune,
    staged_prune_workspace::host_bytes(
      n_rows, params.max_candidates, params.graph_degree, ooc_staged_prune_options()));
}

/**
 * HashPrune's reservoirs, left in host memory, and the order the prune takes rows in, which is
 * empty when `prune_skipped`.
 */
struct ooc_hash_prune_result {
  host_accumulator acc;
  std::vector<id_t> order;
};

/** Maps staged positions to global ids: `out[i] = global_ids[local[i]]`. */
RAFT_KERNEL map_to_global_kernel(const id_t* __restrict__ local,
                                 const id_t* __restrict__ global_ids,
                                 int64_t n,
                                 id_t* __restrict__ out)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = global_ids[local[i]]; }
}

/**
 * `ooc_hash_prune` as an object that can be fed leaves a part of the dataset at a time, with one
 * merge thread, one set of host reservoirs and one prune order across all of them.
 *
 * `feed` runs one set of leaves through `for_each_reduced_batch`; leaves fed later are numbered
 * after earlier ones, so feeding the groups of a carve in order labels the prune order as the
 * whole carve's leaves would. `finish` drains the merge thread and returns the result.
 */
class hash_prune_pipeline {
 public:
  hash_prune_pipeline(raft::resources const& res,
                      const index_params& params,
                      int64_t n_rows,
                      int host_threads,
                      ooc_hash_prune_stats* stats           = nullptr,
                      pinned_arena* arena                   = nullptr,
                      host_accumulator_prefetch* reservoirs = nullptr,
                      int64_t batch_rows                    = 0)
    : res_(res),
      params_(params),
      n_rows_(n_rows),
      batch_rows_(batch_rows > 0 ? batch_rows : n_rows),
      st_(stats != nullptr ? *stats : local_stats_),
      arena_(arena),
      reservoirs_(reservoirs),
      scratch_(make_host_merge_scratch(
        host_threads, static_cast<int32_t>(params.hash_bits), params.max_candidates)),
      wall_start_(clock::now())
  {
    if (reservoirs_ == nullptr) {
      reservoirs_ = &own_reservoirs_.emplace(n_rows, params.max_candidates, host_threads);
    }
    // A skipped prune copies rows in any order, so it needs none.
    if (!prune_skipped(params)) { order_.emplace(n_rows, 0, host_threads); }
    merger_ = std::thread([this] { merge_loop(); });
  }
  hash_prune_pipeline(const hash_prune_pipeline&)                    = delete;
  auto operator=(const hash_prune_pipeline&) -> hash_prune_pipeline& = delete;
  ~hash_prune_pipeline() { stop(); }

  /**
   * Joins and reduces `leaves` and queues their batches for the host merge.
   *
   * With `global_ids`, `dataset` and `norms` hold a staged part of the dataset and `leaves` name
   * its rows by position; see `for_each_reduced_batch`. `max_members` bounds each batch, 0 for
   * `ooc_batch_members` over the `batch_rows` the pipeline was built for, which it may not exceed.
   * `row_sketches`, the sketch of every row of `dataset`, saves sketching each membership.
   */
  void feed(raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
            raft::device_vector_view<const float, int64_t> norms,
            const runs& leaves,
            const id_t* global_ids    = nullptr,
            int64_t max_members       = 0,
            const float* row_sketches = nullptr)
  {
    const cudaStream_t compute = raft::resource::get_cuda_stream(res_).get();
    const int64_t bound        = ooc_batch_members(params_, batch_rows_, params_.max_leaf_size);
    if (max_members <= 0) { max_members = bound; }
    RAFT_EXPECTS(max_members <= bound, "gpipnn: a HashPrune batch larger than its staging allows");
    const int64_t label_base = n_leaves_;
    try {
      for_each_reduced_batch(
        res_,
        dataset,
        norms,
        leaves,
        params_,
        max_members,
        [&](reduced_records&& batch) {
          if (n_batches_ == 0) { bind_slots(); }
          slot& s = slots_[n_batches_ % 2];
          {
            std::unique_lock lock(m_);
            const auto w = clock::now();
            cv_.wait(lock, [&] { return !s.busy || error_; });
            st_.slot_wait_ms += ms(w, clock::now());
            if (error_) { throw merge_failed{}; }
          }
          s.device.reset();
          s.device.emplace(std::move(batch));
          const reduced_records& d = *s.device;
          const int64_t base       = leaves.h_offsets[d.leaf_begin];
          const int64_t n_members  = leaves.h_offsets[d.leaf_end] - base;
          s.offsets.assign(leaves.h_offsets.begin() + d.leaf_begin,
                           leaves.h_offsets.begin() + d.leaf_end + 1);
          s.label_base = label_base + d.leaf_begin;
          s.members.reserve(n_members);
          const id_t* members = leaves.members.data() + base;
          if (global_ids != nullptr) {
            s.global_members.resize(n_members, compute);
            constexpr int kThreads = 256;
            raft::launch_kernel(cuda::stream_ref{compute},
                                (n_members + kThreads - 1) / kThreads,
                                kThreads,
                                map_to_global_kernel,
                                members,
                                global_ids,
                                n_members,
                                s.global_members.data());
            members = s.global_members.data();
          }

          s.produced.record(compute);
          RAFT_CUDA_TRY(cudaStreamWaitEvent(copy_stream_.get(), s.produced.get(), 0));
          copy_reduced_to_host_async(d, s.host, copy_stream_.get());
          raft::copy(s.members.data(), members, n_members, copy_stream_.get());
          s.copied.record(copy_stream_.get());
          {
            std::scoped_lock lock(m_);
            s.busy = true;
            ready_.push_back(static_cast<int>(n_batches_ % 2));
          }
          cv_.notify_all();
          n_batches_++;
        },
        &st_.device,
        global_ids,
        n_rows_,
        row_sketches);
    } catch (const merge_failed&) {
      stop();
      std::rethrow_exception(error_);
    } catch (...) {
      stop();
      throw;
    }
    n_leaves_ += leaves.count();
  }

  /** Drains the merge thread and returns the reservoirs and the prune order. Call once. */
  auto finish() -> ooc_hash_prune_result
  {
    stop();
    if (error_) { std::rethrow_exception(error_); }
    if (!have_acc_) {
      acc_      = reservoirs_->get();
      have_acc_ = true;
    }
    auto t0  = clock::now();
    auto ord = order_ ? order_->finish(n_leaves_) : std::vector<id_t>{};
    order_ms_ += ms(t0, clock::now());

    st_.alloc_ms += reservoirs_->alloc_ms();
    st_.alloc_wait_ms += alloc_wait_ms_;
    st_.merge_ms += merge_ms_;
    st_.merge_idle_ms += merge_idle_ms_;
    st_.order_ms += order_ms_;
    st_.wall_ms += ms(wall_start_, clock::now());
    return ooc_hash_prune_result{std::move(acc_), std::move(ord)};
  }

 private:
  using clock = std::chrono::steady_clock;
  static auto ms(clock::time_point a, clock::time_point b) -> double
  {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }

  struct slot {
    host_reduced_batch host;
    pinned_buffer<id_t> members;
    std::optional<reduced_records> device;
    rmm::device_uvector<id_t> global_members{0, cuda::stream_ref{cudaStreamPerThread}};
    std::vector<int64_t> offsets;
    timed_event produced;
    timed_event copied;
    int64_t label_base = 0;
    bool busy          = false;
  };

  /** Thrown on the device side to leave the batch loop once the merge thread has failed. */
  struct merge_failed {};

  /**
   * Carves both slots' pinned buffers from the arena, sized for the largest batch any feed can
   * make: leaves are never larger than `max_leaf_size` once carved.
   */
  void bind_slots()
  {
    if (arena_ == nullptr) { return; }
    const auto k             = static_cast<int64_t>(params_.leaf_degree);
    const int64_t max_leaf   = params_.max_leaf_size;
    const int64_t slot_bytes = ooc_hash_prune_slot_bytes(params_, n_rows_, batch_rows_, max_leaf);
    if (2 * slot_bytes > arena_->size()) { return; }
    const int64_t members = ooc_batch_members(params_, batch_rows_, max_leaf);
    const int64_t entries = members * k * 2;
    const double before   = arena_->wait_ms();
    std::byte* base       = arena_->data();
    st_.pin_wait_ms += arena_->wait_ms() - before;
    for (int i = 0; i < 2; i++) {
      pinned_cursor c(base + i * slot_bytes, slot_bytes);
      slots_[i].host.bind(c, std::min(entries, n_rows_), entries);
      slots_[i].members.borrow(c.take<id_t>(members), members);
    }
  }

  void merge_loop()
  {
    try {
      while (true) {
        int idx = 0;
        {
          std::unique_lock lock(m_);
          const auto w = clock::now();
          cv_.wait(lock, [&] { return !ready_.empty() || done_; });
          merge_idle_ms_ += ms(w, clock::now());
          if (ready_.empty()) { return; }
          idx = ready_.front();
          ready_.pop_front();
        }
        slot& s = slots_[idx];
        if (!have_acc_) {
          const auto w = clock::now();
          acc_         = reservoirs_->get();
          alloc_wait_ms_ += ms(w, clock::now());
          have_acc_ = true;
        }
        RAFT_CUDA_TRY(cudaEventSynchronize(s.copied.get()));
        auto t1 = clock::now();
        host_merge_batch(s.host, acc_, scratch_);
        auto t2 = clock::now();
        if (order_) {
          order_->add(0,
                      static_cast<int64_t>(s.offsets.size()) - 1,
                      s.offsets.data(),
                      s.members.data(),
                      s.label_base);
        }
        merge_ms_ += ms(t1, t2);
        order_ms_ += ms(t2, clock::now());
        {
          std::scoped_lock lock(m_);
          s.busy = false;
        }
        cv_.notify_all();
      }
    } catch (...) {
      std::scoped_lock lock(m_);
      error_ = std::current_exception();
      cv_.notify_all();
    }
  }

  void stop()
  {
    {
      std::scoped_lock lock(m_);
      done_ = true;
    }
    cv_.notify_all();
    if (merger_.joinable()) { merger_.join(); }
  }

  raft::resources const& res_;
  index_params params_;
  int64_t n_rows_;
  int64_t batch_rows_;
  ooc_hash_prune_stats local_stats_;
  ooc_hash_prune_stats& st_;
  pinned_arena* arena_;
  host_accumulator_prefetch* reservoirs_;
  std::optional<host_accumulator_prefetch> own_reservoirs_;
  host_accumulator acc_;
  bool have_acc_ = false;
  std::optional<prune_order_builder> order_;
  std::vector<host_merge_scratch> scratch_;
  std::array<slot, 2> slots_;
  owned_stream copy_stream_;
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<int> ready_;
  bool done_ = false;
  std::exception_ptr error_;
  int64_t n_batches_ = 0;
  int64_t n_leaves_  = 0;
  double merge_ms_ = 0.0, merge_idle_ms_ = 0.0, order_ms_ = 0.0, alloc_wait_ms_ = 0.0;
  clock::time_point wall_start_;
  std::thread merger_;
};

/**
 * HashPrune into host reservoirs, overlapping each batch's host merge with the next batch's
 * device work.
 *
 * The device side runs `for_each_reduced_batch` and copies every reduced batch, with the members
 * of its leaves, into one of two pinned slots on a copy stream of its own. A merge thread takes
 * the slots in batch order, merges each into the host reservoirs and labels its leaves for the
 * prune order, then frees the slot. Batches are merged in the order they were produced, so the
 * reservoirs are `build_graph`'s exactly; see `for_each_reduced_batch`.
 *
 * A slot's device buffers are kept until the slot is reused, by which time its copy has
 * completed, so no buffer is freed while a copy still reads it.
 *
 * The slots' pinned buffers are carved from `arena` when it is given and large enough, which
 * waits for it to finish pinning at the first batch; otherwise each slot pins its own. The host
 * reservoirs come from `reservoirs` when given, which a caller can start well before; otherwise
 * they are allocated on a thread of their own from here. Either way the first batches run on the
 * device meanwhile and only the first merge waits for them.
 */
inline auto ooc_hash_prune(raft::resources const& res,
                           const index_params& params,
                           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                           raft::device_vector_view<const float, int64_t> norms,
                           const runs& leaves,
                           int host_threads,
                           ooc_hash_prune_stats* stats           = nullptr,
                           pinned_arena* arena                   = nullptr,
                           host_accumulator_prefetch* reservoirs = nullptr) -> ooc_hash_prune_result
{
  hash_prune_pipeline pipeline(
    res, params, dataset.extent(0), host_threads, stats, arena, reservoirs);
  pipeline.feed(dataset, norms, leaves);
  return pipeline.finish();
}

/** Where the out-of-core back half's time went. */
struct ooc_back_half_stats {
  ooc_hash_prune_stats hash_prune;
  staged_prune_stats prune;
  /** Releasing the partition and the buckets between the two stages. */
  double release_ms = 0.0;
  /** Allocating the staged prune's workspace, most of it pinning its staging buffers. */
  double setup_ms = 0.0;
  double wall_ms  = 0.0;
};

/**
 * Device memory the out-of-core back half reserves at its peak, allocated and released under a
 * dry run so the caller's dry-run resources count it: one batch's leaf join and reduction, the
 * two reduced batches the pipeline keeps, and the staged prune's buffers and row map.
 */
inline void ooc_back_half_dry_run(raft::resources const& res,
                                  const index_params& params,
                                  int64_t n_rows,
                                  int64_t max_leaf)
{
  auto stream           = raft::resource::get_cuda_stream(res).get();
  const auto k          = static_cast<int64_t>(params.leaf_degree);
  const auto l_max      = static_cast<int64_t>(params.max_candidates);
  const auto degree     = static_cast<int64_t>(params.graph_degree);
  const int64_t members = hashed_batch_max_members(params, n_rows, k) + max_leaf;
  const int64_t records = members * k * 2;
  const int64_t entry   = sizeof(id_t) + sizeof(float) + sizeof(uint16_t);
  const int64_t batch   = records * (4 * static_cast<int64_t>(sizeof(uint64_t)) + entry) +
                        members * (static_cast<int64_t>(params.hash_bits) * 4 + k * 12);
  const int64_t reduced = 2 * records * (entry + 12);
  staged_prune_options opts;
  const int64_t union_cap = staged_union_cap(n_rows, l_max, opts);
  const int64_t batch_cap = std::max<int64_t>(1, std::min(opts.max_batch_rows, n_rows));
  const int64_t prune     = 2 * (union_cap * (l_max * 8 + 12) + batch_cap * (4 + degree * 4)) +
                        n_rows * static_cast<int64_t>(sizeof(int32_t));
  {
    rmm::device_uvector<char> pipeline(batch + reduced, stream);
  }
  if (prune_skipped(params)) { return; }
  rmm::device_uvector<char> pruning(prune, stream);
}

/**
 * DirectEdgePrune over HashPrune's host reservoirs into a host graph, `direct_edge_prune_staged`
 * in `hp.order`, staging through `arena` when it is large enough. When `prune_skipped`, the rows
 * are copied into the graph on the host instead, `reservoir_rows_to_graph`. Consumes `hp`.
 */
inline void prune_from_host_reservoirs(raft::resources const& res,
                                       const index_params& params,
                                       ooc_hash_prune_result&& hp,
                                       raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
                                       pinned_arena& arena,
                                       ooc_back_half_stats* stats = nullptr)
{
  using clock   = std::chrono::steady_clock;
  const auto ms = [](clock::time_point a) {
    return std::chrono::duration<double, std::milli>(clock::now() - a).count();
  };
  const int64_t n_rows = graph.extent(0);
  // Unmapping gigabytes of reservoirs takes a large fraction of a second and nothing waits on
  // it, so it happens off the caller's thread. The memory is plain host memory, so this is safe
  // even if the process exits first.
  const auto release_async = [](ooc_hash_prune_result&& r) {
    std::thread([acc = std::move(r.acc), order = std::move(r.order)]() mutable {
      acc   = host_accumulator{};
      order = std::vector<id_t>{};
    }).detach();
  };
  if (prune_skipped(params)) {
    const auto t0 = clock::now();
    reservoir_rows_to_graph(view_of(hp.acc), graph, default_host_threads());
    const double copy_ms = ms(t0);
    release_async(std::move(hp));
    if (stats != nullptr) {
      stats->prune         = staged_prune_stats{};
      stats->prune.wall_ms = copy_ms;
    }
    return;
  }
  // Nothing below reads the buckets.
  auto t0 = clock::now();
  hp.acc.release_hashes();
  const double release_ms = ms(t0);

  t0              = clock::now();
  const auto opts = ooc_staged_prune_options();
  const int64_t need =
    staged_prune_workspace::host_bytes(n_rows, hp.acc.l_max, graph.extent(1), opts);
  staged_prune_workspace ws(res,
                            n_rows,
                            hp.acc.l_max,
                            graph.extent(1),
                            opts,
                            need <= arena.size() ? arena.data() : nullptr);
  const double setup_ms = ms(t0);
  auto prune = direct_edge_prune_staged(res, view_of(hp.acc), hp.order, params, graph, ws);
  release_async(std::move(hp));
  if (stats != nullptr) {
    stats->prune = prune;
    stats->release_ms += release_ms;
    stats->setup_ms += setup_ms;
  }
}

/**
 * Everything `build_graph` does after ball carving, with HashPrune's reservoirs and the graph in
 * host memory: `ooc_hash_prune`, then `direct_edge_prune_staged` over the host reservoirs in the
 * host-built order. `leaves` is consumed.
 *
 * The graph is the in-core build's exactly. `host_threads`, when positive, overrides
 * `default_host_threads` for the host merge.
 *
 * Both stages carve their pinned staging from `arena`, and HashPrune takes its host reservoirs
 * from `reservoirs`; a caller can start both early to hide them behind work of its own. Without
 * them, the back half starts each itself.
 */
inline void build_graph_from_leaves_out_of_core(
  raft::resources const& res,
  const index_params& params,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  raft::device_vector_view<const float, int64_t> norms,
  runs& leaves,
  raft::host_matrix_view<id_t, int64_t, raft::row_major> graph,
  ooc_back_half_stats* stats            = nullptr,
  int host_threads                      = 0,
  pinned_arena* arena                   = nullptr,
  host_accumulator_prefetch* reservoirs = nullptr)
{
  using clock           = std::chrono::steady_clock;
  const auto wall_start = clock::now();
  auto stream           = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows  = dataset.extent(0);

  if (raft::resource::get_dry_run_flag(res)) {
    int64_t max_leaf = 0;
    for (int64_t i = 0; i < leaves.count(); i++) {
      max_leaf = std::max(max_leaf, leaves.size_of(i));
    }
    ooc_back_half_dry_run(res, params, n_rows, max_leaf);
    return;
  }

  std::optional<pinned_arena> own_arena;
  if (arena == nullptr) {
    int64_t max_leaf = 0;
    for (int64_t i = 0; i < leaves.count(); i++) {
      max_leaf = std::max(max_leaf, leaves.size_of(i));
    }
    arena = &own_arena.emplace(ooc_back_half_pinned_bytes(params, n_rows, max_leaf));
  }
  auto hp = ooc_hash_prune(res,
                           params,
                           dataset,
                           norms,
                           leaves,
                           host_threads > 0 ? host_threads : default_host_threads(),
                           stats != nullptr ? &stats->hash_prune : nullptr,
                           arena,
                           reservoirs);

  // Nothing below reads the partition.
  const auto t0 = clock::now();
  leaves.members.resize(0, stream);
  leaves.members.shrink_to_fit(stream);
  if (stats != nullptr) {
    stats->release_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  }
  prune_from_host_reservoirs(res, params, std::move(hp), graph, *arena, stats);
  if (stats != nullptr) {
    stats->wall_ms += std::chrono::duration<double, std::milli>(clock::now() - wall_start).count();
  }
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
