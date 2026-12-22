/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.cuh"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * `build_prune_order` on the host, fed one range of leaves at a time.
 *
 * Each point is labelled with the lowest-numbered leaf it belongs to, and the order lists points
 * by label, ties in id order, with unlabelled points last. That is exactly the stable radix sort
 * `build_prune_order` performs, so the two orders are identical.
 *
 * Ranges may arrive in any order and overlap in the points they name: labels only ever move down,
 * through an atomic minimum, so the result depends only on which leaves were added.
 */
class prune_order_builder {
 public:
  /** `n_leaves` may be left 0 when it is not yet known and given to `finish` instead. */
  prune_order_builder(int64_t n_rows, int64_t n_leaves, int n_threads)
    : n_leaves_(n_leaves), n_threads_(std::max(1, n_threads)), first_(n_rows)
  {
#pragma omp parallel for schedule(static) num_threads(n_threads_)
    for (int64_t p = 0; p < n_rows; p++) {
      first_[p] = kUnlabelled;
    }
  }

  /**
   * Labels the members of leaves `[leaf_begin, leaf_end)` with their leaf numbers plus
   * `label_base`, which is how leaves numbered from 0 within a part of the dataset take their
   * places in the whole.
   *
   * @param offsets leaf boundaries as in `runs::h_offsets`
   * @param members the range's members, starting at `offsets[leaf_begin]`
   */
  void add(int64_t leaf_begin,
           int64_t leaf_end,
           const int64_t* offsets,
           const id_t* members,
           int64_t label_base = 0)
  {
    const int64_t base = offsets[leaf_begin];
#pragma omp parallel for schedule(dynamic, 64) num_threads(n_threads_)
    for (int64_t leaf = leaf_begin; leaf < leaf_end; leaf++) {
      const auto label = static_cast<uint32_t>(label_base + leaf);
      for (int64_t i = offsets[leaf]; i < offsets[leaf + 1]; i++) {
        std::atomic_ref<uint32_t> slot(first_[members[i - base]]);
        uint32_t cur = slot.load(std::memory_order_relaxed);
        while (label < cur && !slot.compare_exchange_weak(cur, label, std::memory_order_relaxed)) {}
      }
    }
  }

  /**
   * The finished order, or an empty one when there are no leaves, which `direct_edge_prune` reads
   * as id order, as it does `build_prune_order`'s.
   *
   * A stable counting sort over contiguous id chunks: each thread counts its chunk, the offsets
   * put every label's points from earlier chunks before later ones, and each thread then places
   * its chunk in id order.
   */
  [[nodiscard]] auto finish() const -> std::vector<id_t> { return finish(n_leaves_); }

  /** `finish` once `n_leaves` leaves have been labelled in all. */
  [[nodiscard]] auto finish(int64_t n_leaves) const -> std::vector<id_t>
  {
    const auto n_rows = static_cast<int64_t>(first_.size());
    if (n_leaves <= 0) { return {}; }
    const int64_t n_labels = n_leaves + 1;
    // Unlabelled points sort after every leaf, as `build_prune_order` puts them.
    const auto label_of = [n_leaves](uint32_t f) -> int64_t {
      return f == kUnlabelled ? n_leaves : static_cast<int64_t>(f);
    };
    const int n_chunks =
      static_cast<int>(std::min<int64_t>(n_threads_, std::max<int64_t>(1, n_rows)));
    const int64_t chunk = (n_rows + n_chunks - 1) / n_chunks;

    std::vector<int64_t> hist(static_cast<size_t>(n_chunks) * n_labels, 0);
#pragma omp parallel for schedule(static) num_threads(n_chunks)
    for (int c = 0; c < n_chunks; c++) {
      int64_t* h = hist.data() + static_cast<int64_t>(c) * n_labels;
      for (int64_t p = c * chunk; p < std::min(n_rows, (c + 1) * chunk); p++) {
        h[label_of(first_[p])]++;
      }
    }
    int64_t running = 0;
    for (int64_t l = 0; l < n_labels; l++) {
      for (int c = 0; c < n_chunks; c++) {
        int64_t& h   = hist[static_cast<int64_t>(c) * n_labels + l];
        const auto n = h;
        h            = running;
        running += n;
      }
    }
    std::vector<id_t> order(n_rows);
#pragma omp parallel for schedule(static) num_threads(n_chunks)
    for (int c = 0; c < n_chunks; c++) {
      int64_t* h = hist.data() + static_cast<int64_t>(c) * n_labels;
      for (int64_t p = c * chunk; p < std::min(n_rows, (c + 1) * chunk); p++) {
        order[h[label_of(first_[p])]++] = static_cast<id_t>(p);
      }
    }
    return order;
  }

 private:
  static constexpr uint32_t kUnlabelled = ~uint32_t{0};
  int64_t n_leaves_;
  int n_threads_;
  std::vector<uint32_t> first_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
