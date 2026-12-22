/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"
#include "../direct_edge_prune_host.cuh"
#include "../partition.cuh"
#include "hash_records.cuh"
#include "pinned_arena.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * A host array that either owns its elements or borrows a caller's array of the same size, which
 * is how the reservoirs' ids can be the output graph itself.
 */
template <typename T>
class host_array {
 public:
  void resize(size_t n)
  {
    owned_.resize(n);
    ptr_  = owned_.data();
    size_ = n;
  }
  void borrow(T* p, size_t n)
  {
    owned_ = host_vector<T>{};
    ptr_   = p;
    size_  = n;
  }
  [[nodiscard]] auto data() -> T* { return ptr_; }
  [[nodiscard]] auto data() const -> const T* { return ptr_; }
  [[nodiscard]] auto size() const -> size_t { return size_; }
  auto operator[](size_t i) -> T& { return ptr_[i]; }
  auto operator[](size_t i) const -> const T& { return ptr_[i]; }

 private:
  host_vector<T> owned_;
  T* ptr_      = nullptr;
  size_t size_ = 0;
};

/**
 * HashPrune reservoirs in pageable host memory, laid out as `accumulator`'s: row `p` holds
 * `counts[p]` entries at `[p * l_max, p * l_max + counts[p])`, distance-ascending. Slots past a
 * row's count are never read and never initialized. `ids` may be borrowed; see
 * `make_host_accumulator`.
 */
struct host_accumulator {
  host_array<id_t> ids;
  host_vector<float> dists;
  host_vector<uint16_t> hashes;
  std::vector<uint32_t> counts;
  int64_t l_max = 0;

  [[nodiscard]] auto n_rows() const -> int64_t { return static_cast<int64_t>(counts.size()); }

  /** Drops the buckets, which nothing after HashPrune reads. */
  void release_hashes()
  {
    hashes.clear();
    hashes.shrink_to_fit();
  }
};

inline auto view_of(const host_accumulator& h) -> host_reservoir_view
{
  return host_reservoir_view{h.ids.data(), h.dists.data(), h.counts.data(), h.n_rows(), h.l_max};
}

/**
 * Allocates empty host reservoirs and touches every page from `n_threads` threads, so neither
 * the zero-fill nor the page faults land inside the first merges, which would serialize them on
 * the kernel's fault path.
 *
 * `ids_into`, when given, is an `n_rows * l_max` array the ids are kept in rather than an
 * allocation of their own: with `l_max` equal to the graph degree and the prune skipped, the
 * output graph, which the reservoirs then become in place.
 */
inline auto make_host_accumulator(int64_t n_rows,
                                  int64_t l_max,
                                  int n_threads,
                                  id_t* ids_into = nullptr) -> host_accumulator
{
  host_accumulator h;
  h.l_max      = l_max;
  const auto n = static_cast<size_t>(n_rows) * static_cast<size_t>(l_max);
  if (ids_into != nullptr) {
    h.ids.borrow(ids_into, n);
  } else {
    h.ids.resize(n);
  }
  h.dists.resize(n);
  h.hashes.resize(n);
  h.counts.assign(n_rows, 0u);
  constexpr int64_t kPage = 4096;
  auto touch              = [&](auto* p, size_t count) {
    auto* bytes      = reinterpret_cast<char*>(p);
    const auto total = static_cast<int64_t>(count * sizeof(*p));
#pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t off = 0; off < total; off += kPage) {
      bytes[off] = 0;
    }
  };
  touch(h.ids.data(), n);
  touch(h.dists.data(), n);
  touch(h.hashes.data(), n);
  return h;
}

/**
 * Host reservoirs being allocated and touched on a background thread from construction.
 *
 * Their size depends only on the row count and `l_max`, so a build can start them before any
 * stage that precedes HashPrune and hide the seconds that touching gigabytes of fresh memory
 * takes, most of all on a host short of free memory, where every new page must be reclaimed.
 */
class host_accumulator_prefetch {
 public:
  host_accumulator_prefetch(int64_t n_rows, int64_t l_max, int n_threads, id_t* ids_into = nullptr)
    : future_(std::async(std::launch::async, [this, n_rows, l_max, n_threads, ids_into] {
        const auto t0 = std::chrono::steady_clock::now();
        auto h        = make_host_accumulator(n_rows, l_max, n_threads, ids_into);
        alloc_ms_ =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return h;
      }))
  {
  }
  host_accumulator_prefetch(const host_accumulator_prefetch&)                    = delete;
  auto operator=(const host_accumulator_prefetch&) -> host_accumulator_prefetch& = delete;

  /** The reservoirs, once ready; may be called once. */
  [[nodiscard]] auto get() -> host_accumulator { return future_.get(); }
  /** How long the allocation took, valid after `get`. */
  [[nodiscard]] auto alloc_ms() const -> double { return alloc_ms_; }

 private:
  double alloc_ms_ = 0.0;
  std::future<host_accumulator> future_;
};

/**
 * A pinned host array that only ever grows, so a batch loop allocates it a handful of times; or,
 * once `borrow`ed, a fixed window of a block pinned elsewhere, which it never frees or regrows.
 */
template <typename T>
class pinned_buffer {
 public:
  pinned_buffer()                                        = default;
  pinned_buffer(const pinned_buffer&)                    = delete;
  auto operator=(const pinned_buffer&) -> pinned_buffer& = delete;
  ~pinned_buffer()
  {
    if (ptr_ != nullptr && !borrowed_) { RAFT_CUDA_TRY_NO_THROW(cudaFreeHost(ptr_)); }
  }

  /** Uses `cap` elements at `ptr`, which must stay pinned for as long as this buffer is used. */
  void borrow(T* ptr, int64_t cap)
  {
    if (ptr_ != nullptr && !borrowed_) { RAFT_CUDA_TRY(cudaFreeHost(ptr_)); }
    ptr_      = ptr;
    cap_      = cap;
    borrowed_ = true;
  }

  /** Makes room for `n` elements, discarding the contents if it has to reallocate. */
  void reserve(int64_t n)
  {
    if (n <= cap_) { return; }
    RAFT_EXPECTS(!borrowed_, "gpipnn: a batch outgrew the pinned staging sized for it");
    if (ptr_ != nullptr) { RAFT_CUDA_TRY(cudaFreeHost(ptr_)); }
    ptr_ = nullptr;
    // Headroom, so batches that grow slowly do not each pay for a fresh pinning.
    const int64_t want = n + n / 4;
    RAFT_CUDA_TRY(cudaMallocHost(reinterpret_cast<void**>(&ptr_), want * sizeof(T)));
    cap_ = want;
  }
  [[nodiscard]] auto data() -> T* { return ptr_; }
  [[nodiscard]] auto data() const -> const T* { return ptr_; }

 private:
  T* ptr_        = nullptr;
  int64_t cap_   = 0;
  bool borrowed_ = false;
};

/** A `reduced_records` batch copied to the host. */
struct host_reduced_batch {
  pinned_buffer<id_t> owners;
  pinned_buffer<int64_t> offsets;
  pinned_buffer<id_t> ids;
  pinned_buffer<float> dists;
  pinned_buffer<uint16_t> hashes;
  int64_t n_runs    = 0;
  int64_t n_entries = 0;

  /** Pinned bytes `bind` takes for batches of up to `max_runs` runs and `max_entries` entries. */
  static auto host_bytes(int64_t max_runs, int64_t max_entries) -> int64_t
  {
    return pinned_align_up(max_runs * 4) + pinned_align_up((max_runs + 1) * 8) +
           pinned_align_up(max_entries * 4) * 2 + pinned_align_up(max_entries * 2);
  }

  /** Carves every buffer from `c`, sized for batches of up to the given shape. */
  void bind(pinned_cursor& c, int64_t max_runs, int64_t max_entries)
  {
    owners.borrow(c.take<id_t>(max_runs), max_runs);
    offsets.borrow(c.take<int64_t>(max_runs + 1), max_runs + 1);
    ids.borrow(c.take<id_t>(max_entries), max_entries);
    dists.borrow(c.take<float>(max_entries), max_entries);
    hashes.borrow(c.take<uint16_t>(max_entries), max_entries);
  }
};

/**
 * Enqueues the copy of `batch` into `out`'s pinned buffers on `stream`, growing them first if
 * they are too small. Neither `batch` nor `out` may be touched until the copy completes.
 */
inline void copy_reduced_to_host_async(const reduced_records& batch,
                                       host_reduced_batch& out,
                                       cudaStream_t stream)
{
  out.n_runs    = batch.n_runs;
  out.n_entries = batch.n_entries;
  out.owners.reserve(batch.n_runs);
  out.offsets.reserve(batch.n_runs + 1);
  out.ids.reserve(batch.n_entries);
  out.dists.reserve(batch.n_entries);
  out.hashes.reserve(batch.n_entries);
  raft::copy(out.owners.data(), batch.owners.data(), batch.n_runs, stream);
  raft::copy(out.offsets.data(), batch.offsets.data(), batch.n_runs + 1, stream);
  raft::copy(out.ids.data(), batch.ids.data(), batch.n_entries, stream);
  raft::copy(out.dists.data(), batch.dists.data(), batch.n_entries, stream);
  raft::copy(out.hashes.data(), batch.hashes.data(), batch.n_entries, stream);
}

/** Copies `batch` into `out`'s pinned buffers. Synchronizes the stream. */
inline void copy_reduced_to_host(raft::resources const& res,
                                 const reduced_records& batch,
                                 host_reduced_batch& out)
{
  copy_reduced_to_host_async(batch, out, raft::resource::get_cuda_stream(res).get());
  raft::resource::sync_stream(res);
}

/**
 * Per-thread scratch for `merge_run`: the bucket bitmap and the row being rebuilt.
 *
 * The bitmap is cleared bit by bit after each run, from the entries the run kept, which are the
 * only bits it set. Clearing all `2^hash_bits` bits per run would cost more than most merges.
 */
struct host_merge_scratch {
  std::vector<uint64_t> seen;
  std::vector<id_t> ids;
  std::vector<float> dists;
  std::vector<uint16_t> hashes;

  host_merge_scratch(int32_t hash_bits, int64_t l_max)
    : seen(((size_t{1} << hash_bits) + 63) / 64, 0u), ids(l_max), dists(l_max), hashes(l_max)
  {
  }
};

/**
 * `hash_prune_merge_kernel` over one owner's run, on the host: the same walk over held entries
 * and the run, the same tie rule and the same first-wins buckets, so the row it leaves is the
 * one the device merge would.
 */
inline void merge_run(id_t p,
                      const id_t* run_ids,
                      const float* run_dists,
                      const uint16_t* run_hashes,
                      int64_t run_len,
                      host_accumulator& acc,
                      host_merge_scratch& s)
{
  const int64_t l_max = acc.l_max;
  const int64_t row   = static_cast<int64_t>(p) * l_max;
  id_t* row_ids       = acc.ids.data() + row;
  float* row_dists    = acc.dists.data() + row;
  uint16_t* row_hash  = acc.hashes.data() + row;
  const auto held     = static_cast<int64_t>(acc.counts[p]);
  if (held >= l_max && !(run_dists[0] < row_dists[l_max - 1])) { return; }

  uint64_t* seen = s.seen.data();
  auto claim     = [seen](uint32_t h) {
    const uint64_t mask = uint64_t{1} << (h & 63u);
    uint64_t& word      = seen[h >> 6];
    if ((word & mask) != 0u) { return false; }
    word |= mask;
    return true;
  };

  int64_t count = 0;
  int64_t j     = 0;
  int64_t i     = 0;
  while (count < l_max && (j < held || i < run_len)) {
    const bool take_held = i >= run_len || (j < held && row_dists[j] <= run_dists[i]);
    if (take_held) {
      const uint16_t h = row_hash[j];
      if (claim(h)) {
        s.ids[count]    = row_ids[j];
        s.dists[count]  = row_dists[j];
        s.hashes[count] = h;
        count++;
      }
      j++;
      continue;
    }
    const id_t t     = run_ids[i];
    const uint16_t h = run_hashes[i];
    const float d    = run_dists[i];
    i++;
    if (t == p || !claim(h)) { continue; }
    s.ids[count]    = t;
    s.dists[count]  = d;
    s.hashes[count] = h;
    count++;
  }

  std::memcpy(row_ids, s.ids.data(), count * sizeof(id_t));
  std::memcpy(row_dists, s.dists.data(), count * sizeof(float));
  std::memcpy(row_hash, s.hashes.data(), count * sizeof(uint16_t));
  acc.counts[p] = static_cast<uint32_t>(count);
  for (int64_t x = 0; x < count; x++) {
    seen[s.hashes[x] >> 6] = 0u;
  }
}

/**
 * Merges a host copy of one reduced batch into host reservoirs on `scratch.size()` threads.
 *
 * A reduced batch names each owner at most once, so its runs write disjoint rows and need no
 * locking; dynamic scheduling evens out the spread in run and row lengths.
 */
inline void host_merge_batch(const host_reduced_batch& batch,
                             host_accumulator& acc,
                             std::vector<host_merge_scratch>& scratch)
{
  const int n_threads       = static_cast<int>(scratch.size());
  const id_t* owners        = batch.owners.data();
  const int64_t* offs       = batch.offsets.data();
  const id_t* ids           = batch.ids.data();
  const float* dists        = batch.dists.data();
  const uint16_t* hash_vals = batch.hashes.data();
#pragma omp parallel for schedule(dynamic, 1024) num_threads(n_threads)
  for (int64_t r = 0; r < batch.n_runs; r++) {
    const int64_t b = offs[r];
    merge_run(owners[r],
              ids + b,
              dists + b,
              hash_vals + b,
              offs[r + 1] - b,
              acc,
              scratch[omp_get_thread_num()]);
  }
}

/** One scratch per merge thread. */
inline auto make_host_merge_scratch(int n_threads, int32_t hash_bits, int64_t l_max)
  -> std::vector<host_merge_scratch>
{
  std::vector<host_merge_scratch> s;
  s.reserve(n_threads);
  for (int t = 0; t < n_threads; t++) {
    s.emplace_back(hash_bits, l_max);
  }
  return s;
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
