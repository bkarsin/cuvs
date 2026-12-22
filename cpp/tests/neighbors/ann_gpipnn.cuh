/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "cagra_padded_build_helpers.cuh"
#include "naive_knn.cuh"

#include "../../src/neighbors/detail/gpipnn/direct_edge_prune_host.cuh"
#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/bucket_batch.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/bucket_groups.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/hash_records.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/host_hash_prune.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/prune_order.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/round0_carve.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/itertools.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn {

struct AnnGpipnnInputs {
  int n_rows;
  int dim;
  int graph_degree;
  int max_candidates;
  int min_leaf_size;
  int max_leaf_size;
  int n_queries;
  int k;
  int itopk_size;
  double min_recall;
  /**
   * Multiplies the generated data, so that a case can be placed at a chosen dynamic range.
   *
   * Squared distances grow as the square of this, which is what exercises the scoring path's
   * finite score range: at 1.0 the generated data sits far below it, while real datasets like
   * SIFT do not.
   */
  double data_scale;
};

inline auto operator<<(std::ostream& os, const AnnGpipnnInputs& p) -> std::ostream&
{
  os << "n_rows=" << p.n_rows << ", dim=" << p.dim << ", degree=" << p.graph_degree
     << ", l_max=" << p.max_candidates << ", leaf=[" << p.min_leaf_size << "," << p.max_leaf_size
     << "], itopk=" << p.itopk_size << ", data_scale=" << p.data_scale;
  return os;
}

/**
 * Builds the fp16 scoring operand and its fp32 row norms, exactly as the builder does.
 *
 * Templated on the source type so the stage-level tests can run on whichever type their fixture
 * holds. The conversion is the builder's own `cast_to_half`, which is the identity on half and
 * exact on int8 and uint8, so what reaches the stages below is the same operand `build_graph`
 * would have handed them.
 */
template <typename T>
struct scoring_operand {
  rmm::device_uvector<half> data;
  rmm::device_uvector<float> norms;
  int64_t n_rows;
  int64_t dim;

  scoring_operand(raft::resources const& res, const T* dataset, int64_t n, int64_t d)
    : data(n * d, raft::resource::get_cuda_stream(res)),
      norms(n, raft::resource::get_cuda_stream(res)),
      n_rows(n),
      dim(d)
  {
    auto stream = raft::resource::get_cuda_stream(res).get();
    detail::cast_to_half(res, dataset, data.data(), n * d);
    detail::row_norms(data.data(), n, d, norms.data(), stream);
    raft::resource::sync_stream(res);
  }

  [[nodiscard]] auto view() const
  {
    return raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      data.data(), n_rows, dim);
  }
  [[nodiscard]] auto norms_view() const
  {
    return raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);
  }
};

/**
 * Narrows a wide uniform draw into the full range of a narrow integer type.
 *
 * `raft::random::uniformInt` computes its span in the output type, so an int8 draw cannot ask for
 * all of [-128, 127] without overflowing the computation. Drawing uint32 and narrowing here gives
 * each integer fixture its type's whole range.
 */
template <typename T>
struct narrow_to_int_op {
  /** -128 for int8, 0 for uint8. */
  int offset;

  __device__ auto operator()(uint32_t v) const -> T
  {
    return static_cast<T>(static_cast<int>(v % 256u) + offset);
  }
};

/** Owner field of a key built by `detail::make_sort_key`. */
inline auto key_owner(uint64_t key) -> detail::id_t { return static_cast<detail::id_t>(key >> 32); }

/**
 * Whole-array HashPrune: sketch, allocate, merge once.
 *
 * `build_graph` runs the batched form instead, over one leaf range at a time. Merging a single
 * batch holding every record is by construction the same computation, and gives the tests a
 * stage boundary they can inspect.
 */
inline auto hash_prune_all(raft::resources const& res,
                           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                           detail::edge_records& records,
                           const index_params& params) -> detail::accumulator
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = dataset.extent(0);
  const auto hash_bits = static_cast<int32_t>(params.hash_bits);

  auto acc      = detail::make_accumulator(res, n_rows, params.max_candidates);
  auto sketches = detail::compute_sketches(res, dataset, hash_bits, params.seed + 7);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);
  detail::hash_prune_merge(
    res,
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits),
    records,
    params,
    row_begin,
    acc);
  acc.release_hashes(stream);
  return acc;
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnGpipnnTest : public ::testing::TestWithParam<AnnGpipnnInputs> {
 public:
  AnnGpipnnTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnGpipnnInputs>::GetParam()),
      database(0, stream_),
      search_queries(0, stream_)
  {
  }

 protected:
  auto make_params() const -> index_params
  {
    index_params p;
    p.graph_degree   = ps.graph_degree;
    p.max_candidates = ps.max_candidates;
    p.min_leaf_size  = ps.min_leaf_size;
    p.max_leaf_size  = ps.max_leaf_size;
    return p;
  }

  /** Every slot must hold an in-range id that is not the row itself. */
  void checkGraphStructure(const std::vector<IdxT>& graph)
  {
    for (int64_t i = 0; i < ps.n_rows; i++) {
      for (int64_t j = 0; j < ps.graph_degree; j++) {
        const IdxT v = graph[i * ps.graph_degree + j];
        ASSERT_LT(v, static_cast<IdxT>(ps.n_rows)) << "row " << i << " slot " << j;
        ASSERT_NE(v, static_cast<IdxT>(i)) << "self loop at row " << i << " slot " << j;
      }
    }
  }

  /** Ball carving must cover every point and respect the leaf size bound. */
  void testCarving()
  {
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves = detail::ball_carve(handle_, op.view(), op.norms_view(), make_params(), stats);
    ASSERT_GT(leaves.count(), 0) << "carving produced no leaves at all";

    std::cout << "  carve: rounds " << stats.rounds_run << ", chopped " << stats.chopped_runs
              << ", merged " << stats.merged_runs << ", still oversized " << stats.oversized_left
              << ", leaves " << leaves.count() << " (mean size "
              << static_cast<double>(leaves.total()) / static_cast<double>(leaves.count()) << "), "
              << static_cast<double>(leaves.total()) / static_cast<double>(ps.n_rows)
              << " memberships/point" << std::endl;

    for (int64_t i = 0; i < leaves.count(); i++) {
      ASSERT_GT(leaves.size_of(i), 0) << "empty leaf " << i;
      ASSERT_LE(leaves.size_of(i), ps.max_leaf_size) << "oversized leaf " << i;
    }

    // Every leaf belongs to one top-level bucket, and a bucket's leaves are contiguous. Merging
    // is the only step that could violate either, and an out-of-core build handing one bucket to
    // one worker needs both.
    ASSERT_EQ(static_cast<int64_t>(leaves.h_bucket.size()), leaves.count());
    for (int64_t i = 1; i < leaves.count(); i++) {
      ASSERT_LE(leaves.h_bucket[i - 1], leaves.h_bucket[i]) << "bucket ids not ordered at " << i;
    }

    std::vector<detail::id_t> members(leaves.total());
    raft::update_host(members.data(), leaves.members.data(), leaves.total(), stream_);
    raft::resource::sync_stream(handle_);

    std::vector<uint8_t> covered(ps.n_rows, 0);
    for (auto m : members) {
      ASSERT_LT(m, static_cast<detail::id_t>(ps.n_rows));
      covered[m] = 1;
    }
    ASSERT_EQ(std::count(covered.begin(), covered.end(), uint8_t{1}), ps.n_rows)
      << "some points belong to no leaf";
  }

  /** HashPrune rows must be ascending by distance and free of duplicate targets. */
  void testAccumulator()
  {
    auto params = make_params();
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    auto records =
      detail::leaf_pick_range(handle_, op.view(), op.norms_view(), leaves, 2, 0, leaves.count());
    auto acc = hash_prune_all(handle_, op.view(), records, params);

    const int64_t l_max = acc.l_max;
    std::vector<detail::id_t> ids(ps.n_rows * l_max);
    std::vector<float> dists(ps.n_rows * l_max);
    std::vector<uint32_t> counts(ps.n_rows);
    raft::update_host(ids.data(), acc.ids.data(), ids.size(), stream_);
    raft::update_host(dists.data(), acc.dists.data(), dists.size(), stream_);
    raft::update_host(counts.data(), acc.counts.data(), counts.size(), stream_);
    raft::resource::sync_stream(handle_);

    int64_t nonempty = 0;
    int64_t total    = 0;
    for (int64_t p = 0; p < ps.n_rows; p++) {
      const auto c = static_cast<int64_t>(counts[p]);
      ASSERT_LE(c, l_max);
      total += c;
      if (c > 0) { nonempty++; }
      std::set<detail::id_t> seen;
      for (int64_t j = 0; j < c; j++) {
        const detail::id_t t = ids[p * l_max + j];
        ASSERT_LT(t, static_cast<detail::id_t>(ps.n_rows));
        ASSERT_NE(t, static_cast<detail::id_t>(p)) << "self edge in accumulator row " << p;
        ASSERT_TRUE(seen.insert(t).second) << "duplicate target in accumulator row " << p;
        if (j > 0) {
          ASSERT_LE(dists[p * l_max + j - 1], dists[p * l_max + j])
            << "accumulator row " << p << " not ascending";
        }
      }
    }
    int64_t short_rows = 0;
    for (int64_t p = 0; p < ps.n_rows; p++) {
      if (static_cast<int64_t>(counts[p]) < ps.graph_degree) { short_rows++; }
    }
    std::cout << "  accumulator: mean fill "
              << static_cast<double>(total) / static_cast<double>(ps.n_rows) << "/" << l_max
              << ", rows below graph_degree(" << ps.graph_degree << "): " << short_rows << "/"
              << ps.n_rows << ", records " << records.n_valid << ", leaves " << leaves.count()
              << " (mean size "
              << static_cast<double>(leaves.total()) / static_cast<double>(leaves.count()) << ")"
              << std::endl;

    ASSERT_EQ(nonempty, ps.n_rows) << "every row should collect candidates";
    // Guards against a pipeline that technically runs but starves the prune step, which would
    // otherwise show up only as a soft recall drop. The bound is a fraction of graph_degree, not
    // of l_max: the reservoir capacity is deliberately larger than the output degree, so the
    // depth that matters is the one relative to the slots the prune has to fill.
    const double mean_fill = static_cast<double>(total) / static_cast<double>(ps.n_rows);
    ASSERT_GE(mean_fill, ps.graph_degree / 4.0)
      << "accumulator rows only " << mean_fill << " deep on average, for a graph_degree of "
      << ps.graph_degree << " (capacity " << l_max << ")";
  }

  /**
   * Reducing each leaf batch on its own, with hashes computed from that batch's sketches, then
   * merging the reduced batches must reproduce the whole-dataset HashPrune bit for bit: the same
   * targets, distances and buckets in every row, at any batch size, whether the reduced batches
   * are merged on the device or copied to the host and merged there.
   *
   * Each reduced batch must also be well formed on its own: owners ascending and unique, every
   * run non-empty, at most `max_candidates` long, distance-ascending, one entry per bucket, and
   * free of self edges.
   */
  void testReducedRecords()
  {
    auto params = make_params();
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves          = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    const auto k         = static_cast<int64_t>(params.leaf_degree);
    const auto hash_bits = static_cast<int32_t>(params.hash_bits);
    const int64_t l_max  = params.max_candidates;
    const size_t n_slots = static_cast<size_t>(ps.n_rows) * l_max;

    auto records =
      detail::leaf_pick_range(handle_, op.view(), op.norms_view(), leaves, k, 0, leaves.count());
    const int64_t n_records = records.n_valid;
    auto ref                = detail::make_accumulator(handle_, ps.n_rows, l_max);
    {
      auto sketches = detail::compute_sketches(handle_, op.view(), hash_bits, params.seed + 7);
      rmm::device_uvector<int64_t> row_begin(ps.n_rows + 1, stream_);
      detail::hash_prune_merge(
        handle_,
        raft::make_device_vector_view<const float, int64_t>(sketches.data(), ps.n_rows * hash_bits),
        records,
        params,
        row_begin,
        ref);
    }

    struct host_acc {
      std::vector<detail::id_t> ids;
      std::vector<float> dists;
      std::vector<uint16_t> hashes;
      std::vector<uint32_t> counts;
    };
    auto to_host = [&](const detail::accumulator& acc) {
      host_acc h{std::vector<detail::id_t>(n_slots),
                 std::vector<float>(n_slots),
                 std::vector<uint16_t>(n_slots),
                 std::vector<uint32_t>(ps.n_rows)};
      raft::update_host(h.ids.data(), acc.ids.data(), n_slots, stream_);
      raft::update_host(h.dists.data(), acc.dists.data(), n_slots, stream_);
      raft::update_host(h.hashes.data(), acc.hashes.data(), n_slots, stream_);
      raft::update_host(h.counts.data(), acc.counts.data(), ps.n_rows, stream_);
      raft::resource::sync_stream(handle_);
      return h;
    };
    const auto want = to_host(ref);

    auto check_batch = [&](const detail::reduced_records& b) {
      std::vector<detail::id_t> owners(b.n_runs);
      std::vector<int64_t> offsets(b.n_runs + 1);
      std::vector<detail::id_t> ids(b.n_entries);
      std::vector<float> dists(b.n_entries);
      std::vector<uint16_t> hashes(b.n_entries);
      raft::update_host(owners.data(), b.owners.data(), owners.size(), stream_);
      raft::update_host(offsets.data(), b.offsets.data(), offsets.size(), stream_);
      raft::update_host(ids.data(), b.ids.data(), ids.size(), stream_);
      raft::update_host(dists.data(), b.dists.data(), dists.size(), stream_);
      raft::update_host(hashes.data(), b.hashes.data(), hashes.size(), stream_);
      raft::resource::sync_stream(handle_);
      ASSERT_EQ(offsets[0], 0);
      ASSERT_EQ(offsets[b.n_runs], b.n_entries);
      for (int64_t r = 0; r < b.n_runs; r++) {
        if (r > 0) { ASSERT_LT(owners[r - 1], owners[r]) << "owners not ascending at run " << r; }
        const int64_t len = offsets[r + 1] - offsets[r];
        ASSERT_GE(len, 1) << "empty run " << r;
        ASSERT_LE(len, l_max) << "run " << r << " longer than max_candidates";
        std::set<uint16_t> buckets;
        for (int64_t x = offsets[r]; x < offsets[r + 1]; x++) {
          ASSERT_NE(ids[x], owners[r]) << "self edge in run " << r;
          ASSERT_TRUE(buckets.insert(hashes[x]).second) << "bucket repeated in run " << r;
          if (x > offsets[r]) { ASSERT_LE(dists[x - 1], dists[x]) << "run " << r << " unsorted"; }
        }
      }
    };

    const int64_t whole         = leaves.total();
    const int64_t batch_sizes[] = {
      whole, std::max<int64_t>(1, whole / 5), static_cast<int64_t>(ps.max_leaf_size)};
    for (const int64_t max_members : batch_sizes) {
      auto acc = detail::make_accumulator(handle_, ps.n_rows, l_max);
      detail::reduce_stats st;
      detail::for_each_reduced_batch(
        handle_,
        op.view(),
        op.norms_view(),
        leaves,
        params,
        max_members,
        [&](const detail::reduced_records& b) {
          check_batch(b);
          detail::merge_reduced(handle_, b, hash_bits, acc);
        },
        &st);
      ASSERT_FALSE(HasFatalFailure());
      ASSERT_EQ(st.n_records, n_records) << "the hashed leaf join emitted a different record set";
      ASSERT_LE(st.n_entries, st.n_records);
      std::cout << "  reduced (" << max_members << " members/batch): " << st.n_batches
                << " batches, " << st.n_records << " records -> " << st.n_entries << " entries ("
                << static_cast<double>(st.n_entries) / static_cast<double>(st.n_records)
                << ") over " << st.n_runs << " runs" << std::endl;

      const auto got = to_host(acc);
      for (int64_t p = 0; p < ps.n_rows; p++) {
        ASSERT_EQ(got.counts[p], want.counts[p]) << "row " << p << " fill, " << max_members;
        for (int64_t j = 0; j < static_cast<int64_t>(want.counts[p]); j++) {
          const size_t s = static_cast<size_t>(p) * l_max + j;
          ASSERT_EQ(got.ids[s], want.ids[s]) << "row " << p << " slot " << j;
          ASSERT_EQ(got.dists[s], want.dists[s]) << "row " << p << " slot " << j;
          ASSERT_EQ(got.hashes[s], want.hashes[s]) << "row " << p << " slot " << j;
        }
      }

      // The host merge, fed the same batches through pinned copies, must leave the same rows.
      constexpr int kHostThreads = 4;
      auto host                  = detail::make_host_accumulator(ps.n_rows, l_max, kHostThreads);
      auto scratch               = detail::make_host_merge_scratch(kHostThreads, hash_bits, l_max);
      detail::host_reduced_batch staged;
      detail::for_each_reduced_batch(handle_,
                                     op.view(),
                                     op.norms_view(),
                                     leaves,
                                     params,
                                     max_members,
                                     [&](const detail::reduced_records& b) {
                                       detail::copy_reduced_to_host(handle_, b, staged);
                                       detail::host_merge_batch(staged, host, scratch);
                                     });
      for (int64_t p = 0; p < ps.n_rows; p++) {
        ASSERT_EQ(host.counts[p], want.counts[p]) << "host row " << p << " fill, " << max_members;
        for (int64_t j = 0; j < static_cast<int64_t>(want.counts[p]); j++) {
          const size_t s = static_cast<size_t>(p) * l_max + j;
          ASSERT_EQ(host.ids[s], want.ids[s]) << "host row " << p << " slot " << j;
          ASSERT_EQ(host.dists[s], want.dists[s]) << "host row " << p << " slot " << j;
          ASSERT_EQ(host.hashes[s], want.hashes[s]) << "host row " << p << " slot " << j;
        }
      }
      if (max_members != batch_sizes[1]) { continue; }

      // The staged prune reads the pageable host reservoirs directly and, with the host-built
      // order, must give the device prune's graph. A small staging buffer forces many batches.
      host.release_hashes();
      std::vector<detail::id_t> members(leaves.total());
      raft::update_host(members.data(), leaves.members.data(), members.size(), stream_);
      auto device_order = detail::build_prune_order(handle_, leaves, ps.n_rows);
      raft::resource::sync_stream(handle_);
      detail::prune_order_builder order_builder(ps.n_rows, leaves.count(), kHostThreads);
      order_builder.add(0, leaves.count(), leaves.h_offsets.data(), members.data());
      const auto host_order = order_builder.finish();

      const int64_t degree = ps.graph_degree;
      const size_t g_slots = static_cast<size_t>(ps.n_rows) * degree;
      detail::staged_prune_options opts;
      opts.staging_mib    = 1;
      opts.max_batch_rows = 300;
      for (const uint32_t witnesses : {0u, 4u}) {
        auto p          = params;
        p.max_witnesses = witnesses;
        auto d_graph = raft::make_device_matrix<detail::id_t, int64_t>(handle_, ps.n_rows, degree);
        detail::direct_edge_prune(handle_, ref, p, d_graph.view(), device_order.data());
        std::vector<detail::id_t> want_graph(g_slots);
        raft::update_host(want_graph.data(), d_graph.data_handle(), g_slots, stream_);
        raft::resource::sync_stream(handle_);

        std::vector<detail::id_t> got_graph(g_slots);
        detail::direct_edge_prune_staged(
          handle_,
          detail::view_of(host),
          host_order,
          p,
          raft::make_host_matrix_view<detail::id_t, int64_t>(got_graph.data(), ps.n_rows, degree),
          opts);
        ASSERT_EQ(got_graph, want_graph)
          << "staged prune of host-merged reservoirs, witnesses " << witnesses;
      }
    }
  }

  /**
   * Grouping round 0's buckets: groups are contiguous, ordered and cover every bucket; each one's
   * counts are right, distinct points counted once however many of its buckets hold them; each
   * fits its budget and is as large as the budget allows; a budget no bucket fits fails; and a dry
   * run, which has no members to read, counts every membership as a row.
   */
  void testBucketGroups()
  {
    auto params = make_params();
    if (ps.n_rows <= static_cast<int>(params.max_leaf_size)) { GTEST_SKIP(); }
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    const auto plan0 = detail::plan_round0(params, ps.n_rows, ps.dim, ps.n_rows / 3);
    auto workers     = detail::make_ooc_workers(handle_, 1, int64_t{1} << 30);
    detail::round0_workspace ws(plan0, workers, 0);
    detail::cpu_runs buckets;
    detail::ooc_round0(params,
                       plan0,
                       detail::round0_device_source{op.view(), op.norms_view()},
                       workers,
                       ws,
                       buckets);
    const int64_t n_runs = buckets.count();
    ASSERT_GT(n_runs, 1);

    auto distinct = [&](int64_t lo, int64_t hi) {
      std::vector<uint8_t> seen(ps.n_rows, 0);
      int64_t n = 0;
      for (int64_t i = buckets.h_offsets[lo]; i < buckets.h_offsets[hi]; i++) {
        if (!seen[buckets.h_members[i]]) {
          seen[buckets.h_members[i]] = 1;
          n++;
        }
      }
      return n;
    };
    int64_t largest_alone = 0;
    for (int64_t r = 0; r < n_runs; r++) {
      largest_alone = std::max(
        largest_alone,
        detail::bucket_group_bytes(params, ps.dim, buckets.size_of(r), buckets.size_of(r)));
    }
    const int64_t everything =
      detail::bucket_group_bytes(params, ps.dim, ps.n_rows, buckets.total());

    for (const int64_t budget : {largest_alone, (largest_alone + everything) / 2, everything}) {
      const auto plan = detail::plan_bucket_groups(params, ps.n_rows, ps.dim, buckets, budget);
      ASSERT_FALSE(plan.groups.empty());
      std::cout << "  bucket groups at " << budget << " bytes: " << plan.groups.size()
                << " groups over " << plan.n_buckets << " buckets (largest " << plan.max_bucket
                << ", mean " << plan.mean_bucket << ")" << std::endl;
      int64_t next = 0;
      for (const auto& g : plan.groups) {
        ASSERT_EQ(g.run_begin, next) << "groups are not contiguous";
        ASSERT_GT(g.run_end, g.run_begin);
        next = g.run_end;
        ASSERT_EQ(g.n_members, buckets.h_offsets[g.run_end] - buckets.h_offsets[g.run_begin]);
        ASSERT_EQ(g.n_unique, distinct(g.run_begin, g.run_end));
        ASSERT_LE(g.bytes, budget);
        ASSERT_EQ(g.bytes, detail::bucket_group_bytes(params, ps.dim, g.n_unique, g.n_members));
        if (g.run_end < n_runs) {
          const int64_t m = buckets.h_offsets[g.run_end + 1] - buckets.h_offsets[g.run_begin];
          ASSERT_GT(
            detail::bucket_group_bytes(params, ps.dim, distinct(g.run_begin, g.run_end + 1), m),
            budget)
            << "a group stopped short of what its budget held";
        }
      }
      ASSERT_EQ(next, n_runs) << "the groups do not cover every bucket";
      if (budget == everything) { ASSERT_EQ(plan.groups.size(), 1u); }

      const auto dry = detail::plan_bucket_groups(params, ps.n_rows, ps.dim, buckets, budget, true);
      for (const auto& g : dry.groups) {
        ASSERT_EQ(g.n_unique, g.n_members) << "a dry run should count every membership";
      }
    }
    EXPECT_THROW(detail::plan_bucket_groups(params, ps.n_rows, ps.dim, buckets, largest_alone - 1),
                 raft::exception);
  }

  /**
   * The bucket-batch stage, from round 0's buckets and a host fp16 operand, must build the device
   * build's graph exactly, whether its groups are single buckets or the whole dataset.
   */
  void testBucketBatch()
  {
    auto params = make_params();
    if (ps.n_rows <= static_cast<int>(params.max_leaf_size)) { GTEST_SKIP(); }
    const int64_t n_rows = ps.n_rows;
    const int64_t dim    = ps.dim;
    const int64_t degree = ps.graph_degree;
    std::vector<DataT> h_data(n_rows * dim);
    raft::update_host(h_data.data(), database.data(), h_data.size(), stream_);
    raft::resource::sync_stream(handle_);
    auto device_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), n_rows, dim);

    for (const auto metric :
         {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::CosineExpanded}) {
      params.metric     = metric;
      const bool cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
      auto g_device     = raft::make_device_matrix<IdxT, int64_t>(handle_, n_rows, degree);
      build_graph(handle_, params, device_view, g_device.view());
      std::vector<IdxT> want(n_rows * degree);
      raft::update_host(want.data(), g_device.data_handle(), want.size(), stream_);
      raft::resource::sync_stream(handle_);

      const auto plan0 = detail::plan_round0(params, n_rows, dim, n_rows / 3);
      auto workers     = detail::make_ooc_workers(handle_, 2, int64_t{1} << 30);
      detail::round0_workspace ws(plan0, workers, sizeof(DataT), true);
      std::vector<half> host_operand(n_rows * dim);
      detail::round0_host_source<DataT> src{h_data.data(), cosine};
      src.host_operand_out = host_operand.data();
      detail::cpu_runs buckets;
      detail::ooc_round0(params, plan0, src, workers, ws, buckets);

      int64_t one_bucket = 0;
      for (int64_t r = 0; r < buckets.count(); r++) {
        one_bucket =
          std::max(one_bucket,
                   detail::bucket_group_bytes(params, dim, buckets.size_of(r), buckets.size_of(r)));
      }
      for (const int64_t budget : {one_bucket, int64_t{0}}) {
        std::vector<IdxT> got(n_rows * degree);
        detail::bucket_batch_stats st;
        detail::build_graph_bucket_batched(
          handle_,
          params,
          host_operand.data(),
          n_rows,
          dim,
          buckets,
          raft::make_host_matrix_view<IdxT, int64_t>(got.data(), n_rows, degree),
          nullptr,
          nullptr,
          budget,
          &st);
        std::cout << "  bucket batch (" << (cosine ? "cosine" : "L2") << ", budget " << budget
                  << "): " << st.n_groups << " groups, "
                  << static_cast<double>(st.staged_rows) / static_cast<double>(n_rows)
                  << " rows staged per point" << std::endl;
        if (budget > 0) {
          ASSERT_GT(st.n_groups, 1) << "the small budget did not split the groups";
        }
        ASSERT_EQ(got, want) << "the bucket-batch stage built a different graph ("
                             << (cosine ? "cosine" : "L2") << ", budget " << budget << ")";
      }
    }
  }

  /**
   * The host prune order must be `build_prune_order`'s exactly, however the leaves are split
   * into ranges and in whatever order the ranges arrive.
   */
  void testHostPruneOrder()
  {
    auto params = make_params();
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves       = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    auto device_order = detail::build_prune_order(handle_, leaves, ps.n_rows);
    std::vector<detail::id_t> want(device_order.size());
    raft::update_host(want.data(), device_order.data(), want.size(), stream_);
    std::vector<detail::id_t> members(leaves.total());
    raft::update_host(members.data(), leaves.members.data(), members.size(), stream_);
    raft::resource::sync_stream(handle_);
    ASSERT_EQ(static_cast<int64_t>(want.size()), ps.n_rows);

    const int64_t n_leaves = leaves.count();
    const int64_t* offsets = leaves.h_offsets.data();
    for (const int64_t per_range : {n_leaves, std::max<int64_t>(1, n_leaves / 7)}) {
      for (const bool reversed : {false, true}) {
        std::vector<std::pair<int64_t, int64_t>> ranges;
        for (int64_t lo = 0; lo < n_leaves; lo += per_range) {
          ranges.emplace_back(lo, std::min(n_leaves, lo + per_range));
        }
        if (reversed) { std::reverse(ranges.begin(), ranges.end()); }
        detail::prune_order_builder builder(ps.n_rows, n_leaves, 4);
        for (const auto& [lo, hi] : ranges) {
          builder.add(lo, hi, offsets, members.data() + offsets[lo]);
        }
        ASSERT_EQ(builder.finish(), want)
          << "host prune order differs, " << per_range << " leaves per range"
          << (reversed ? ", ranges reversed" : "");
      }
    }
  }

  /**
   * The out-of-core prunes run the device kernel over the same rows, so at every witness limit
   * they must reproduce the device graph bit for bit, whatever the batching.
   *
   * The staged path runs twice: with its defaults, which take the whole dataset in one batch at
   * this size, and with a one-MiB staging buffer and a small row cap, which force many batches,
   * several planner chunks, and both ways a batch can close. One workspace serves every call, as
   * it would for a caller pruning repeatedly.
   *
   * The witness limit itself is checked against its two equivalences: 0 and any value of at
   * least `max_candidates` both mean no limit. Every limited graph must also be a valid one, and
   * the staged path must reproduce it while staging only the rows the limit lets it scan.
   */
  void testOutOfCorePrune()
  {
    auto params = make_params();
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves  = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    auto records = detail::leaf_pick_range(
      handle_, op.view(), op.norms_view(), leaves, params.leaf_degree, 0, leaves.count());
    auto acc         = hash_prune_all(handle_, op.view(), records, params);
    auto prune_order = detail::build_prune_order(handle_, leaves, ps.n_rows);
    ASSERT_EQ(static_cast<int64_t>(prune_order.size()), ps.n_rows);

    const int64_t degree = ps.graph_degree;
    const size_t n_slots = static_cast<size_t>(ps.n_rows) * degree;
    std::vector<detail::id_t> h_order(ps.n_rows);
    raft::update_host(h_order.data(), prune_order.data(), h_order.size(), stream_);
    auto host_rs = detail::copy_reservoirs_to_host(handle_, acc);

    auto device_graph = [&](const index_params& p) {
      auto g = raft::make_device_matrix<detail::id_t, int64_t>(handle_, ps.n_rows, degree);
      detail::direct_edge_prune(handle_, acc, p, g.view(), prune_order.data());
      std::vector<IdxT> h(n_slots);
      raft::update_host(h.data(), g.data_handle(), h.size(), stream_);
      raft::resource::sync_stream(handle_);
      return h;
    };

    auto pinned       = raft::make_pinned_matrix<detail::id_t, int64_t>(handle_, ps.n_rows, degree);
    auto pinned_graph = [&]() {
      return std::vector<IdxT>(pinned.data_handle(), pinned.data_handle() + n_slots);
    };
    auto host_view =
      raft::make_host_matrix_view<detail::id_t, int64_t>(pinned.data_handle(), ps.n_rows, degree);

    detail::staged_prune_options tiny;
    tiny.staging_mib    = 1;
    tiny.max_batch_rows = 97;
    detail::staged_prune_workspace ws_default(handle_, ps.n_rows, acc.l_max, degree);
    detail::staged_prune_workspace ws_tiny(handle_, ps.n_rows, acc.l_max, degree, tiny);

    const auto unlimited = device_graph(params);
    const auto l_max     = static_cast<uint32_t>(acc.l_max);
    for (const uint32_t w : {0u, 1u, 4u, static_cast<uint32_t>(degree), l_max, l_max + 5u}) {
      auto p               = params;
      p.max_witnesses      = w;
      const auto reference = device_graph(p);
      if (w == 0 || w >= l_max) {
        ASSERT_EQ(reference, unlimited) << "max_witnesses=" << w << " should mean no limit";
      }
      checkGraphStructure(reference);

      std::fill(pinned.data_handle(), pinned.data_handle() + n_slots, detail::kInvalidId);
      detail::direct_edge_prune_zero_copy(handle_,
                                          host_rs,
                                          p,
                                          raft::make_pinned_matrix_view<detail::id_t, int64_t>(
                                            pinned.data_handle(), ps.n_rows, degree),
                                          prune_order.data());
      raft::resource::sync_stream(handle_);
      ASSERT_EQ(pinned_graph(), reference) << "zero-copy prune differs at max_witnesses=" << w;

      for (auto* ws : {&ws_default, &ws_tiny}) {
        std::fill(pinned.data_handle(), pinned.data_handle() + n_slots, detail::kInvalidId);
        const auto st =
          detail::direct_edge_prune_staged(handle_, host_rs, h_order, p, host_view, *ws);
        ASSERT_EQ(pinned_graph(), reference) << "staged prune differs at max_witnesses=" << w
                                             << " over " << st.n_batches << " batches";
        if (ws == &ws_tiny) { ASSERT_GT(st.n_batches, 1) << "the tiny workspace never batched"; }
        if (w > 0 && w < l_max) {
          ASSERT_LE(st.staged_rows, static_cast<int64_t>(ps.n_rows) * (w + 1))
            << "staged more rows than max_witnesses=" << w << " lets the prune scan";
        }
      }
    }

    // Without a row order the staged path takes rows in id order, which must not matter either.
    std::fill(pinned.data_handle(), pinned.data_handle() + n_slots, detail::kInvalidId);
    detail::direct_edge_prune_staged(handle_, host_rs, {}, params, host_view, ws_tiny);
    ASSERT_EQ(pinned_graph(), unlimited) << "staged prune in id order differs";
  }

  /**
   * The out-of-core round 0 must carve exactly the in-core round 0's buckets, wherever the rows
   * live, however the chunks fall to workers, and for both metrics; and a build that continues
   * from its buckets must end in exactly the in-core graph.
   *
   * Every source runs: the device-resident scoring operand, and host rows of the fixture's type,
   * staged through pinned memory and straight from pageable memory, with the workers taking turns
   * on the device and running freely, on workers sized by `size_round0`. Float rows also run with
   * an asserted peak, which must be exact when right and rejected when too low.
   */
  void testOutOfCoreRound0()
  {
    auto params = make_params();
    if (ps.n_rows <= static_cast<int>(params.max_leaf_size)) { GTEST_SKIP(); }
    const int64_t n_rows = ps.n_rows;
    const int64_t dim    = ps.dim;
    std::vector<DataT> h_data(n_rows * dim);
    raft::update_host(h_data.data(), database.data(), h_data.size(), stream_);
    raft::resource::sync_stream(handle_);

    for (const auto metric :
         {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::CosineExpanded}) {
      const bool cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
      params.metric     = metric;

      // The scoring operand `build_graph` makes for this metric.
      rmm::device_uvector<half> operand(n_rows * dim, stream_);
      if (cosine) {
        raft::launch_kernel(handle_,
                            n_rows,
                            256,
                            detail::normalize_rows_to_half_kernel<DataT, 256>,
                            static_cast<const DataT*>(database.data()),
                            operand.data(),
                            n_rows,
                            dim);
      } else {
        detail::cast_to_half(
          handle_, static_cast<const DataT*>(database.data()), operand.data(), n_rows * dim);
      }
      rmm::device_uvector<float> norms(n_rows, stream_);
      detail::row_norms(operand.data(), n_rows, dim, norms.data(), stream_.get());
      auto data_view = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
        operand.data(), n_rows, dim);
      auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

      const int64_t n_leaders = std::clamp<int64_t>(
        static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
        params.fanout_level0,
        std::min<int64_t>(params.max_leaders, n_rows));
      const detail::round_config cfg0{
        static_cast<int64_t>(params.fanout_level0),
        params.max_leaf_size,
        std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
        n_leaders};
      detail::runs all(stream_);
      all.members.resize(n_rows, stream_);
      raft::linalg::map_offset(
        handle_,
        raft::make_device_vector_view<detail::id_t, int64_t>(all.members.data(), n_rows),
        raft::cast_op<detail::id_t>{});
      detail::set_layout(handle_, all, std::vector<int64_t>{0, n_rows}, std::vector<int64_t>{0});
      detail::runs in_core(stream_);
      detail::assign_then_sort_round(
        handle_, data_view, norms_view, all, cfg0, params.seed, in_core);
      std::vector<detail::id_t> expect(in_core.members.size());
      raft::update_host(expect.data(), in_core.members.data(), expect.size(), stream_);
      raft::resource::sync_stream(handle_);

      // About five chunks, so the chunk loop, its last partial chunk and two workers all run. A
      // chunk is at least one top-k segment, which at a few thousand rows is the whole dataset.
      const auto plan = detail::plan_round0(params, n_rows, dim, n_rows / 5);
      if (n_rows >= 50000) { ASSERT_GT(plan.n_chunks(), 1); }
      auto workers = detail::make_ooc_workers(handle_, 2, int64_t{1} << 30);

      auto expect_same = [&](const char* what, const detail::cpu_runs& got) {
        ASSERT_EQ(got.h_offsets, in_core.h_offsets) << what << " bucket offsets differ";
        ASSERT_EQ(std::vector<detail::id_t>(got.h_members.begin(), got.h_members.end()), expect)
          << what << " bucket members differ";
        ASSERT_EQ(static_cast<int64_t>(got.h_bucket.size()), in_core.count()) << what;
      };
      auto check = [&](const char* what, int64_t input_bytes, auto&& source) {
        detail::round0_workspace ws(plan, workers, input_bytes);
        for (const bool turns : {true, false}) {
          detail::cpu_runs got;
          detail::ooc_round0(params, plan, source, workers, ws, got, nullptr, turns);
          expect_same(what, got);
        }
      };
      check("device", 0, detail::round0_device_source{data_view, norms_view});
      check("host pinned",
            sizeof(DataT),
            detail::round0_host_source<DataT>{h_data.data(), cosine, 0.0f, true});
      check("host pageable",
            sizeof(DataT),
            detail::round0_host_source<DataT>{h_data.data(), cosine, 0.0f, false});

      // Copied back to the host, the converted rows are `build_graph`'s operand bit for bit.
      {
        std::vector<half> want(n_rows * dim);
        raft::update_host(want.data(), operand.data(), want.size(), stream_);
        raft::resource::sync_stream(handle_);
        detail::round0_workspace ws(plan, workers, sizeof(DataT), true);
        std::vector<half> got_operand(n_rows * dim);
        detail::round0_host_source<DataT> src{h_data.data(), cosine};
        src.host_operand_out = got_operand.data();
        detail::cpu_runs got;
        detail::ooc_round0(params, plan, src, workers, ws, got);
        expect_same("host operand", got);
        ASSERT_EQ(0, std::memcmp(got_operand.data(), want.data(), want.size() * sizeof(half)))
          << "the host operand differs from build_graph's";
      }

      // Workers sized by the planner from a budget rather than by hand.
      const auto sized =
        detail::size_round0(params, n_rows, dim, sizeof(DataT), int64_t{2} << 30, 2);
      auto sized_workers =
        detail::make_ooc_workers(handle_, sized.n_workers, sized.pool_bytes * sized.n_workers);
      {
        detail::round0_workspace ws(sized.plan, sized_workers, sizeof(DataT));
        detail::cpu_runs got;
        detail::ooc_round0(params,
                           sized.plan,
                           detail::round0_host_source<DataT>{h_data.data(), cosine},
                           sized_workers,
                           ws,
                           got);
        expect_same("auto-sized", got);
      }

      if constexpr (std::is_same_v<DataT, float>) {
        if (!cosine) {
          float peak = 0.0f;
          for (const float v : h_data) {
            peak = std::max(peak, std::abs(v));
          }
          detail::round0_workspace ws(plan, workers, sizeof(float));
          detail::cpu_runs got;
          const auto measured =
            detail::ooc_round0(params,
                               plan,
                               detail::round0_host_source<float>{h_data.data(), false},
                               workers,
                               ws,
                               got);
          ASSERT_EQ(measured.peak, peak) << "the reduced peak is not the dataset's";
          ASSERT_EQ(measured.scale, detail::half_cast_scale(peak));
          detail::ooc_round0(params,
                             plan,
                             detail::round0_host_source<float>{h_data.data(), false, peak},
                             workers,
                             ws,
                             got);
          expect_same("asserted peak", got);
          // Low enough that some element overflows half at the scale it implies.
          EXPECT_THROW(
            detail::ooc_round0(params,
                               plan,
                               detail::round0_host_source<float>{h_data.data(), false, 1e-6f},
                               workers,
                               ws,
                               got),
            raft::exception);
        }
      }

      // The build continued from the out-of-core buckets ends exactly where the in-core one does,
      // leaves first and then the graph.
      if (!cosine) {
        detail::round0_workspace ws(plan, workers, sizeof(DataT));
        detail::cpu_runs got;
        detail::ooc_round0(
          params, plan, detail::round0_host_source<DataT>{h_data.data()}, workers, ws, got);
        detail::carve_stats stats_ooc, stats_core;
        auto leaves_ooc = detail::ball_carve(
          handle_, data_view, norms_view, params, stats_ooc, detail::to_device_runs(handle_, got));
        auto leaves_core = detail::ball_carve(handle_, data_view, norms_view, params, stats_core);
        ASSERT_EQ(leaves_ooc.h_offsets, leaves_core.h_offsets);
        ASSERT_EQ(leaves_ooc.h_bucket, leaves_core.h_bucket);
        std::vector<detail::id_t> m_ooc(leaves_ooc.members.size()),
          m_core(leaves_core.members.size());
        raft::update_host(m_ooc.data(), leaves_ooc.members.data(), m_ooc.size(), stream_);
        raft::update_host(m_core.data(), leaves_core.members.data(), m_core.size(), stream_);
        raft::resource::sync_stream(handle_);
        ASSERT_EQ(m_ooc, m_core) << "leaves carved from the out-of-core round 0 differ";

        const int64_t degree = ps.graph_degree;
        auto g_ooc  = raft::make_device_matrix<detail::id_t, int64_t>(handle_, n_rows, degree);
        auto g_core = raft::make_device_matrix<detail::id_t, int64_t>(handle_, n_rows, degree);
        detail::build_graph_from_leaves(
          handle_, params, data_view, norms_view, leaves_ooc, g_ooc.view());
        detail::build_graph<DataT>(handle_,
                                   params,
                                   raft::make_device_matrix_view<const DataT, int64_t>(
                                     static_cast<const DataT*>(database.data()), n_rows, dim),
                                   g_core.view());
        std::vector<detail::id_t> h_ooc(n_rows * degree), h_core(n_rows * degree);
        raft::update_host(h_ooc.data(), g_ooc.data_handle(), h_ooc.size(), stream_);
        raft::update_host(h_core.data(), g_core.data_handle(), h_core.size(), stream_);
        raft::resource::sync_stream(handle_);
        ASSERT_EQ(h_ooc, h_core) << "the graph built from the out-of-core round 0 differs";
      }
    }
  }

  /**
   * The host-dataset overload must build exactly the graph the device-dataset overload builds from
   * the same rows, under both metrics.
   */
  void testHostDataset()
  {
    const int64_t n_rows = ps.n_rows;
    const int64_t dim    = ps.dim;
    const int64_t degree = ps.graph_degree;
    std::vector<DataT> h_data(n_rows * dim);
    raft::update_host(h_data.data(), database.data(), h_data.size(), stream_);
    raft::resource::sync_stream(handle_);
    auto device_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), n_rows, dim);
    auto host_view = raft::make_host_matrix_view<const DataT, int64_t>(h_data.data(), n_rows, dim);

    // The host-dataset build runs the out-of-core back half: HashPrune into host reservoirs and
    // the staged prune into a host graph, or with max_candidates == graph_degree the reservoir rows
    // copied straight into it. Every path must still give the device build's graph, with and
    // without a witness limit, the in-leaf occlusion prune or the prune itself, whether the graph
    // lands on the device or the host.
    struct prune_case {
      uint32_t witnesses;
      float occlusion;
      bool skip;
    };
    const prune_case prunes[] = {{0u, 0.0f, false},
                                 {4u, 0.0f, false},
                                 {0u, 1.0f, false},
                                 {4u, 1.2f, false},
                                 {0u, 0.0f, true},
                                 {0u, 1.0f, true}};
    for (const auto metric :
         {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::CosineExpanded}) {
      for (const auto [witnesses, occlusion, skip] : prunes) {
        auto params                 = make_params();
        params.metric               = metric;
        params.max_witnesses        = witnesses;
        params.leaf_occlusion_alpha = occlusion;
        if (skip) { params.max_candidates = params.graph_degree; }
        auto g_device = raft::make_device_matrix<IdxT, int64_t>(handle_, n_rows, degree);
        auto g_host   = raft::make_device_matrix<IdxT, int64_t>(handle_, n_rows, degree);
        build_graph(handle_, params, device_view, g_device.view());
        build_graph(handle_, params, host_view, g_host.view());
        std::vector<IdxT> a(n_rows * degree), b(n_rows * degree), c(n_rows * degree);
        raft::update_host(a.data(), g_device.data_handle(), a.size(), stream_);
        raft::update_host(b.data(), g_host.data_handle(), b.size(), stream_);
        raft::resource::sync_stream(handle_);
        build_graph(handle_,
                    params,
                    host_view,
                    raft::make_host_matrix_view<IdxT, int64_t>(c.data(), n_rows, degree));
        ASSERT_EQ(a, b) << "host and device datasets built different graphs (metric "
                        << static_cast<int>(metric) << ", witnesses " << witnesses
                        << ", leaf occlusion " << occlusion << ", skip " << skip << ")";
        ASSERT_EQ(a, c) << "the host-graph overload built a different graph (metric "
                        << static_cast<int>(metric) << ", witnesses " << witnesses
                        << ", leaf occlusion " << occlusion << ", skip " << skip << ")";
      }
    }
  }

  /**
   * The in-leaf occlusion prune, on the shared-memory path and on the global fallback that leaves
   * too large for shared memory take. Each member's list is its forward selections plus the
   * reverse of every selection naming it; of that list a member keeps distinct targets, at least
   * `leaf_degree` of them or all it has, at most the walk's cap, and never an empty slot. At
   * alpha 1 something must be dropped, or the prune is not running.
   */
  void testLeafOcclusion()
  {
    auto params = make_params();
    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves     = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    const int64_t k = params.leaf_degree;
    auto sel        = detail::leaf_range_select(
      handle_, op.view(), op.norms_view(), leaves, k, 0, leaves.count(), true);
    const int64_t n_members       = sel.n_members;
    const detail::id_t* members_d = leaves.members.data() + sel.base;
    std::vector<detail::id_t> members(n_members), ids(n_members * k), slots(n_members * k);
    raft::update_host(members.data(), members_d, n_members, stream_);
    raft::update_host(ids.data(), sel.ids.data(), ids.size(), stream_);
    raft::update_host(slots.data(), sel.slots.data(), slots.size(), stream_);
    raft::resource::sync_stream(handle_);

    // (record slot, target id) per member, in the emit kernels' slot numbering. A merged leaf can
    // hold a point twice, and its two positions are one target.
    std::vector<std::vector<std::pair<int64_t, detail::id_t>>> lists(n_members);
    std::vector<int64_t> empty_slots;
    for (int64_t i = 0; i < n_members * k; i++) {
      const int64_t owner = i / k;
      const auto target   = ids[i];
      if (target == detail::kInvalidId || target == members[owner]) {
        empty_slots.push_back(2 * i);
        empty_slots.push_back(2 * i + 1);
        continue;
      }
      lists[owner].emplace_back(2 * i, target);
      lists[slots[i]].emplace_back(2 * i + 1, members[owner]);
    }

    const int64_t cap = std::max<int64_t>(detail::kLeafOcclusionKeepCap, detail::kLeafSmemListCap);
    for (const float alpha : {1.0f, 1.2f}) {
      for (const bool global : {false, true}) {
        auto keep_d = global ? detail::leaf_occlusion_keep_global(handle_, members_d, sel, k, alpha)
                             : detail::leaf_occlusion_keep(
                                 handle_, members_d, sel, leaves, 0, leaves.count(), k, alpha);
        std::vector<uint8_t> keep(keep_d.size());
        raft::update_host(keep.data(), keep_d.data(), keep.size(), stream_);
        raft::resource::sync_stream(handle_);
        ASSERT_EQ(static_cast<int64_t>(keep.size()), n_members * k * 2);
        const char* path = global ? "global" : "shared-memory";

        for (const auto slot : empty_slots) {
          ASSERT_NE(keep[slot], 1) << path << " path kept empty record slot " << slot;
        }
        int64_t seen = 0, kept_total = 0;
        for (int64_t u = 0; u < n_members; u++) {
          std::set<detail::id_t> targets, kept;
          for (const auto& [slot, target] : lists[u]) {
            targets.insert(target);
            if (keep[slot] != 1) { continue; }
            ASSERT_TRUE(kept.insert(target).second)
              << path << " path kept target " << target << " twice for member " << u << " (alpha "
              << alpha << ")";
          }
          const auto n_kept = static_cast<int64_t>(kept.size());
          ASSERT_GE(n_kept, std::min<int64_t>(k, targets.size()))
            << path << " path kept fewer than the floor for member " << u << " (alpha " << alpha
            << ")";
          ASSERT_LE(n_kept, cap) << path << " path kept past the cap for member " << u;
          seen += static_cast<int64_t>(lists[u].size());
          kept_total += n_kept;
        }
        std::cout << "  leaf occlusion (" << path << ", alpha " << alpha << "): kept " << kept_total
                  << " of " << seen << " in-leaf records" << std::endl;
        if (alpha == 1.0f) { ASSERT_LT(kept_total, seen) << path << " path dropped nothing"; }
      }
    }
  }

  /**
   * Guards the fp16 scoring choice: selection is approximate, but a leaf's chosen nearest
   * neighbour must still be nearly as close as the true nearest under fp32.
   */
  void testFp16Precision()
  {
    // A dataset that fits in one leaf makes the leaf join an exhaustive 2-NN, so the fp32
    // reference is unambiguous.
    auto params          = make_params();
    params.max_leaf_size = ps.n_rows;
    params.min_leaf_size = ps.n_rows;

    scoring_operand<DataT> op(handle_, database.data(), ps.n_rows, ps.dim);
    detail::carve_stats stats;
    auto leaves = detail::ball_carve(handle_, op.view(), op.norms_view(), params, stats);
    ASSERT_EQ(leaves.count(), 1);
    auto records =
      detail::leaf_pick_range(handle_, op.view(), op.norms_view(), leaves, 2, 0, leaves.count());

    std::vector<uint64_t> keys(records.keys.size());
    std::vector<detail::id_t> targets(records.targets.size());
    raft::update_host(keys.data(), records.keys.data(), keys.size(), stream_);
    raft::update_host(targets.data(), records.targets.data(), targets.size(), stream_);
    std::vector<float> host_data(static_cast<size_t>(ps.n_rows) * ps.dim);
    raft::update_host(host_data.data(), database.data(), host_data.size(), stream_);
    raft::resource::sync_stream(handle_);

    auto sq_dist = [&](int64_t a, int64_t b) {
      double acc = 0.0;
      for (int64_t i = 0; i < ps.dim; i++) {
        const double d = static_cast<double>(host_data[a * ps.dim + i]) -
                         static_cast<double>(host_data[b * ps.dim + i]);
        acc += d * d;
      }
      return acc;
    };

    // Best forward pick per owner, taken from the records the leaf phase emitted.
    std::vector<double> best(ps.n_rows, std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < keys.size(); i++) {
      if (keys[i] == detail::kInvalidKey) { continue; }
      const auto owner = key_owner(keys[i]);
      best[owner]      = std::min(best[owner], sq_dist(owner, targets[i]));
    }

    int64_t checked = 0;
    for (int64_t p = 0; p < ps.n_rows; p++) {
      if (!std::isfinite(best[p])) { continue; }
      double truth = std::numeric_limits<double>::infinity();
      for (int64_t q = 0; q < ps.n_rows; q++) {
        if (q != p) { truth = std::min(truth, sq_dist(p, q)); }
      }
      // fp16 operands cost a few significant bits, not the ranking.
      ASSERT_LE(best[p], truth * 1.05 + 1e-4) << "fp16 selection far off at row " << p;
      checked++;
    }
    ASSERT_GT(checked, ps.n_rows / 2);
  }

  /** A half-precision caller must reach the same code path with no fp32 copy. */
  void testHalfInput()
  {
    auto params = make_params();
    rmm::device_uvector<half> half_data(static_cast<size_t>(ps.n_rows) * ps.dim, stream_);
    const int64_t n = static_cast<int64_t>(ps.n_rows) * ps.dim;
    detail::cast_to_half(handle_, database.data(), half_data.data(), n);

    auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
    build_graph(
      handle_,
      params,
      raft::make_device_matrix_view<const half, int64_t>(half_data.data(), ps.n_rows, ps.dim),
      graph.view());

    std::vector<IdxT> h_graph(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
    raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream_);
    raft::resource::sync_stream(handle_);
    checkGraphStructure(h_graph);
  }

  /**
   * The narrow integer entry points, against the float one, on data both hold exactly.
   *
   * On integer-valued input these are not an approximation of the float path but the same
   * computation: half represents every integer up to 2048, so `float -> half` and `uint8 -> half`
   * of one integer give the same bits, and every kernel downstream sees an identical operand. The
   * graphs are therefore required to be *bit-identical*, which is a far sharper assertion than a
   * recall bound -- one differing edge is a defect rather than noise.
   *
   * Its own data rather than `database`, which is drawn from a normal and so is not
   * integer-valued. uint8 is checked on [0, 255] and int8 on the same values shifted into
   * [-128, 127]. The exactness argument also needs each row's squared norm under 2^24, which
   * holds here with room to spare; the per-type dimension bounds are on the public overloads.
   */
  void testIntegerInput()
  {
    const auto n = static_cast<size_t>(ps.n_rows) * ps.dim;
    std::vector<float> h_f(n), h_f_shift(n);
    std::vector<uint8_t> h_u8(n);
    std::vector<int8_t> h_i8(n);

    raft::random::RngState r(9876ULL);
    rmm::device_uvector<uint32_t> d_raw(n, stream_);
    raft::random::uniformInt<uint32_t>(handle_, r, d_raw.data(), n, 0u, 256u);
    std::vector<uint32_t> h_raw(n);
    raft::update_host(h_raw.data(), d_raw.data(), n, stream_);
    raft::resource::sync_stream(handle_);

    for (size_t i = 0; i < n; i++) {
      const int v  = static_cast<int>(h_raw[i] % 256u);
      h_f[i]       = static_cast<float>(v);
      h_u8[i]      = static_cast<uint8_t>(v);
      h_f_shift[i] = static_cast<float>(v - 128);
      h_i8[i]      = static_cast<int8_t>(v - 128);
    }

    auto build = [&](const auto& host) {
      using T = std::decay_t<decltype(host[0])>;
      rmm::device_uvector<T> d(host.size(), stream_);
      raft::update_device(d.data(), host.data(), host.size(), stream_);
      auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
      build_graph(handle_,
                  make_params(),
                  raft::make_device_matrix_view<const T, int64_t>(d.data(), ps.n_rows, ps.dim),
                  graph.view());
      std::vector<IdxT> out(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
      raft::update_host(out.data(), graph.data_handle(), out.size(), stream_);
      raft::resource::sync_stream(handle_);
      return out;
    };

    const auto g_f = build(h_f);
    const auto g_u = build(h_u8);
    ASSERT_EQ(g_f, g_u) << "uint8 graph differs from the float graph on integer-valued data";

    const auto g_fs = build(h_f_shift);
    const auto g_i  = build(h_i8);
    ASSERT_EQ(g_fs, g_i) << "int8 graph differs from the float graph on integer-valued data";

    checkGraphStructure(g_u);
    checkGraphStructure(g_i);
  }

  /**
   * Cosine must be invariant to per-row scaling, and L2 must not be.
   *
   * Invariance under positive per-row scaling is the defining property of cosine, and it is the
   * property the implementation could plausibly get wrong, since cosine is served by normalizing
   * rows during the conversion to the fp16 scoring operand rather than by any change to the
   * scoring kernels. If that normalization is right the graph cannot move when the input rows are
   * rescaled; if it is missing, mis-indexed, or applied with the wrong norm, the graph moves.
   *
   * The scale factors are exact powers of two, which makes the assertion bit-identity rather than
   * a tolerance. Multiplying a row by `2^e` is exact in fp32 and scales the squared norm by
   * exactly `4^e`, and `rsqrtf` of a value whose exponent moved by an even amount returns the
   * same mantissa with the exponent moved back, so the recovered scale is exactly `2^-e` times
   * the original and each stored half is bit-for-bit what it was. An earlier version of this test
   * normalized on the host and compared against an L2 build, which does not work: the host cannot
   * reproduce the device reduction order or `rsqrtf` bit-exactly, and the fp32 scale then differs
   * in its last bit often enough to flip real half roundings.
   *
   * The companion L2 assertion is what keeps this from being vacuous. L2 is not scale invariant,
   * so if rescaling moved the L2 graph then it genuinely changed the data, and cosine's agreement
   * is a property of cosine rather than of a rescaling that did nothing.
   */
  void testCosineScaleInvariance()
  {
    const auto n = static_cast<size_t>(ps.n_rows) * ps.dim;
    std::vector<DataT> h_raw(n);
    raft::update_host(h_raw.data(), database.data(), n, stream_);
    raft::resource::sync_stream(handle_);

    // A row of zeros has no direction. It is included so the two builds have to agree on whatever
    // convention the normalization applies to it, rather than merely not crashing.
    for (int64_t j = 0; j < ps.dim; j++) {
      h_raw[j] = static_cast<DataT>(0);
    }

    std::vector<DataT> h_scaled(h_raw);
    for (int64_t i = 0; i < ps.n_rows; i++) {
      // Exponents small enough that no row over- or underflows; the pattern varies per row so a
      // single global scale cannot pass the test by accident.
      const float factor = std::ldexp(1.0f, static_cast<int>(i % 5) - 2);
      for (int64_t j = 0; j < ps.dim; j++) {
        h_scaled[i * ps.dim + j] =
          static_cast<DataT>(static_cast<float>(h_raw[i * ps.dim + j]) * factor);
      }
    }

    auto build = [&](const std::vector<DataT>& host, cuvs::distance::DistanceType metric) {
      rmm::device_uvector<DataT> d(host.size(), stream_);
      raft::update_device(d.data(), host.data(), host.size(), stream_);
      auto params   = make_params();
      params.metric = metric;
      auto graph    = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
      build_graph(handle_,
                  params,
                  raft::make_device_matrix_view<const DataT, int64_t>(d.data(), ps.n_rows, ps.dim),
                  graph.view());
      std::vector<IdxT> out(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
      raft::update_host(out.data(), graph.data_handle(), out.size(), stream_);
      raft::resource::sync_stream(handle_);
      return out;
    };

    const auto cos_raw    = build(h_raw, cuvs::distance::DistanceType::CosineExpanded);
    const auto cos_scaled = build(h_scaled, cuvs::distance::DistanceType::CosineExpanded);
    checkGraphStructure(cos_raw);
    ASSERT_EQ(cos_raw, cos_scaled) << "cosine graph moved when rows were rescaled";

    const auto l2_raw    = build(h_raw, cuvs::distance::DistanceType::L2Expanded);
    const auto l2_scaled = build(h_scaled, cuvs::distance::DistanceType::L2Expanded);
    ASSERT_NE(l2_raw, l2_scaled) << "rescaling did not move the L2 graph either, so the cosine "
                                    "agreement above is vacuous";
    ASSERT_NE(cos_raw, l2_raw) << "cosine and L2 produced the same graph on unscaled data";
  }

  /** Metrics other than L2Expanded and CosineExpanded must be refused, not silently run as L2. */
  void testUnsupportedMetricRejected()
  {
    auto params        = make_params();
    params.metric      = cuvs::distance::DistanceType::InnerProduct;
    auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), ps.n_rows, ps.dim);
    auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
    ASSERT_THROW(build_graph(handle_, params, database_view, graph.view()), raft::exception);
  }

  /**
   * Every fanout and `leaf_degree` becomes the `k` of a `segmented_topk` call, which selects at
   * most `kMaxSelectK`. Checks that the bound is refused above the limit and honoured at it --
   * the boundary case is the one no benchmark configuration reaches.
   */
  void testSelectKBoundEnforced()
  {
    constexpr uint32_t kMax = static_cast<uint32_t>(detail::kMaxSelectK);
    auto database_view      = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), ps.n_rows, ps.dim);
    auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);

    for (int which = 0; which < 3; which++) {
      auto params = make_params();
      switch (which) {
        case 0: params.fanout_level0 = kMax + 1; break;
        case 1: params.fanout_level1 = kMax + 1; break;
        default: params.leaf_degree = kMax + 1; break;
      }
      ASSERT_THROW(build_graph(handle_, params, database_view, graph.view()), raft::exception)
        << "parameter " << which << " accepted a value above kMaxSelectK";
    }

    auto params           = make_params();
    params.fanout_level0  = kMax;
    params.fanout_level1  = kMax;
    params.leaf_degree    = kMax;
    params.max_leaf_size  = std::max<uint32_t>(params.max_leaf_size, 2048);
    params.max_candidates = std::max<uint32_t>(params.max_candidates, params.graph_degree);
    build_graph(handle_, params, database_view, graph.view());
    std::vector<IdxT> h_graph(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
    raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream_);
    raft::resource::sync_stream(handle_);
    checkGraphStructure(h_graph);
  }

  /**
   * Reports the distance-rank distribution of the graph's edges: for each edge (p, q), how many
   * points are strictly closer to p than q is. A graph with only short-range edges has every
   * rank bounded by roughly the reservoir depth; long-range edges show up as high ranks.
   */
  void testEdgeLengths()
  {
    auto params        = make_params();
    auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), ps.n_rows, ps.dim);
    auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
    build_graph(handle_, params, database_view, graph.view());

    std::vector<IdxT> h_graph(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
    std::vector<DataT> host_data(static_cast<size_t>(ps.n_rows) * ps.dim);
    raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream_);
    raft::update_host(host_data.data(), database.data(), host_data.size(), stream_);
    raft::resource::sync_stream(handle_);

    const int64_t stride = std::max<int64_t>(1, ps.n_rows / 200);
    std::vector<int64_t> ranks;
    std::vector<float> all(ps.n_rows);
    std::vector<int64_t> order(ps.n_rows);
    int64_t found  = 0;
    int64_t wanted = 0;
    for (int64_t p = 0; p < ps.n_rows; p += stride) {
      for (int64_t x = 0; x < ps.n_rows; x++) {
        float acc = 0.0f;
        for (int64_t i = 0; i < ps.dim; i++) {
          const float d = host_data[p * ps.dim + i] - host_data[x * ps.dim + i];
          acc += d * d;
        }
        all[x] = acc;
      }
      auto sorted = all;
      std::sort(sorted.begin(), sorted.end());
      for (int64_t j = 0; j < ps.graph_degree; j++) {
        const auto q  = h_graph[p * ps.graph_degree + j];
        const auto it = std::lower_bound(sorted.begin(), sorted.end(), all[q]);
        ranks.push_back(static_cast<int64_t>(it - sorted.begin()));
      }

      // Graph recall: what fraction of p's true k nearest neighbours does its adjacency hold?
      std::iota(order.begin(), order.end(), int64_t{0});
      std::partial_sort(
        order.begin(), order.begin() + ps.k + 1, order.end(), [&](int64_t a, int64_t b) {
          return all[a] < all[b];
        });
      const auto* row = &h_graph[p * ps.graph_degree];
      for (int64_t j = 0; j <= ps.k; j++) {
        if (order[j] == p) { continue; }
        wanted++;
        if (std::find(row, row + ps.graph_degree, static_cast<IdxT>(order[j])) !=
            row + ps.graph_degree) {
          found++;
        }
      }
    }
    std::cout << "  graph recall@" << ps.k << " = "
              << (static_cast<double>(found) / static_cast<double>(wanted)) << std::endl;

    std::sort(ranks.begin(), ranks.end());
    auto pct = [&](double f) { return ranks[static_cast<size_t>(f * (ranks.size() - 1))]; };
    const auto far100 =
      std::count_if(ranks.begin(), ranks.end(), [](int64_t r) { return r > 100; });
    const auto far1000 =
      std::count_if(ranks.begin(), ranks.end(), [](int64_t r) { return r > 1000; });
    std::cout << "  edge ranks over " << ranks.size() << " edges: p50=" << pct(0.5)
              << " p90=" << pct(0.9) << " p99=" << pct(0.99) << " max=" << ranks.back()
              << "  >100: " << (100.0 * far100 / ranks.size()) << "%"
              << "  >1000: " << (100.0 * far1000 / ranks.size()) << "%" << std::endl;

    // The typical edge must be a genuine near neighbour. Slots the prune step cannot fill are
    // ring-padded and land at arbitrary ranks, so only the median is bounded here.
    EXPECT_LT(pct(0.5), 1000) << "graph is not dominated by short-range edges";
  }

  /**
   * The build must be a pure function of the dataset, the parameters and the seed.
   *
   * Reproducibility is not a nicety here: without it no recall figure can be compared against
   * another, and a regression cannot be told apart from run noise. It is also the only cheap
   * check that catches a whole class of defect -- a shared-memory race, an unsynchronized read,
   * an order-dependent reduction -- from the outside, since all of those show up as a graph that
   * moves between runs while every input stays put.
   *
   * The comparison is bitwise over the whole adjacency rather than on recall, which is far more
   * sensitive: a race that perturbs a few thousand rows can leave aggregate recall inside its
   * own noise band and pass a recall gate unnoticed.
   *
   * The third build changes only the seed, and asserts the graph *does* move. Without it this
   * test would be satisfied by a builder that had accidentally stopped randomizing at all.
   */
  void testDeterminism()
  {
    auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), ps.n_rows, ps.dim);
    const int64_t degree = ps.graph_degree;

    auto build_once = [&](uint64_t seed) {
      auto p = make_params();
      p.seed = seed;
      auto g = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, degree);
      build_graph(handle_, p, database_view, g.view());
      std::vector<IdxT> h(static_cast<size_t>(ps.n_rows) * degree);
      raft::update_host(h.data(), g.data_handle(), h.size(), stream_);
      raft::resource::sync_stream(handle_);
      return h;
    };

    const uint64_t seed = make_params().seed;
    const auto first    = build_once(seed);
    const auto second   = build_once(seed);

    int64_t differing_rows = 0;
    int64_t first_row      = -1;
    int64_t first_slot     = -1;
    for (int64_t p = 0; p < ps.n_rows; p++) {
      for (int64_t j = 0; j < degree; j++) {
        if (first[p * degree + j] != second[p * degree + j]) {
          if (first_row < 0) {
            first_row  = p;
            first_slot = j;
          }
          differing_rows++;
          break;
        }
      }
    }
    ASSERT_EQ(differing_rows, 0) << "two builds at seed " << seed << " disagree on "
                                 << differing_rows << " of " << ps.n_rows
                                 << " rows; earliest at row " << first_row << " slot " << first_slot
                                 << " ("
                                 << (first_row < 0 ? 0 : first[first_row * degree + first_slot])
                                 << " vs "
                                 << (first_row < 0 ? 0 : second[first_row * degree + first_slot])
                                 << ")";

    const auto other = build_once(seed + 1);
    ASSERT_NE(first, other) << "changing the seed left the graph identical, so the build is no "
                               "longer randomized by it";
  }

  /** Builds the graph, then measures recall by searching it with CAGRA. */
  void testGpipnn(cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
  {
    auto params        = make_params();
    params.metric      = metric;
    auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
      static_cast<const DataT*>(database.data()), ps.n_rows, ps.dim);

    auto graph = raft::make_device_matrix<IdxT, int64_t>(handle_, ps.n_rows, ps.graph_degree);
    build_graph(handle_, params, database_view, graph.view());

    std::vector<IdxT> h_graph(static_cast<size_t>(ps.n_rows) * ps.graph_degree);
    raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream_);
    raft::resource::sync_stream(handle_);
    checkGraphStructure(h_graph);

    const size_t queries_size = static_cast<size_t>(ps.n_queries) * ps.k;
    std::vector<IdxT> indices_gpipnn(queries_size);
    std::vector<IdxT> indices_naive(queries_size);
    std::vector<DistanceT> distances_gpipnn(queries_size);
    std::vector<DistanceT> distances_naive(queries_size);

    {
      rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);
      cuvs::neighbors::naive_knn<DistanceT, DataT, IdxT>(handle_,
                                                         distances_naive_dev.data(),
                                                         indices_naive_dev.data(),
                                                         search_queries.data(),
                                                         database.data(),
                                                         ps.n_queries,
                                                         ps.n_rows,
                                                         ps.dim,
                                                         ps.k,
                                                         metric);
      raft::update_host(distances_naive.data(), distances_naive_dev.data(), queries_size, stream_);
      raft::update_host(indices_naive.data(), indices_naive_dev.data(), queries_size, stream_);
      raft::resource::sync_stream(handle_);
    }

    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> cagra_base(handle_, database_view);
    auto cagra_index = cagra::device_padded_index<DataT, IdxT>(
      handle_, metric, cagra_base.view, raft::make_const_mdspan(graph.view()));

    cagra::search_params search_params;
    search_params.algo       = cagra::search_algo::AUTO;
    search_params.team_size  = 0;
    search_params.itopk_size = ps.itopk_size;

    rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);
    cagra::search(
      handle_,
      search_params,
      cagra_index,
      raft::make_device_matrix_view<const DataT, int64_t>(
        search_queries.data(), ps.n_queries, ps.dim),
      raft::make_device_matrix_view<IdxT, int64_t>(indices_dev.data(), ps.n_queries, ps.k),
      raft::make_device_matrix_view<DistanceT, int64_t>(distances_dev.data(), ps.n_queries, ps.k));
    raft::update_host(distances_gpipnn.data(), distances_dev.data(), queries_size, stream_);
    raft::update_host(indices_gpipnn.data(), indices_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);

    EXPECT_TRUE(eval_neighbours(indices_naive,
                                indices_gpipnn,
                                distances_naive,
                                distances_gpipnn,
                                ps.n_queries,
                                ps.k,
                                0.003,
                                ps.min_recall));
  }

  void SetUp() override
  {
    // On a device GPiPNN cannot run on, `build_graph` throws for that reason alone, which would
    // let `testUnsupportedMetricRejected` and `testSelectKBoundEnforced` pass without reaching the
    // validation they name. Skipping here keeps an architecture check from standing in for them.
    if (!is_supported()) { GTEST_SKIP(); }
    const int64_t n_db = static_cast<int64_t>(ps.n_rows) * ps.dim;
    const int64_t n_q  = static_cast<int64_t>(ps.n_queries) * ps.dim;
    database.resize(n_db, stream_);
    search_queries.resize(n_q, stream_);
    raft::random::RngState r(1234ULL);
    // Scaling the distribution rather than the samples keeps the default case (scale 1) drawing
    // exactly the data it always did.
    const auto mean   = static_cast<float>(0.1 * ps.data_scale);
    const auto stddev = static_cast<float>(2.0 * ps.data_scale);
    if constexpr (std::is_same_v<DataT, float>) {
      raft::random::normal(handle_, r, database.data(), n_db, mean, stddev);
      raft::random::normal(handle_, r, search_queries.data(), n_q, mean, stddev);
    } else if constexpr (std::is_same_v<DataT, half>) {
      // `raft::random::normal` requires std::is_floating_point, which excludes half, so the same
      // distribution is drawn in fp32 and converted. The conversion is the builder's own, and is
      // what the float path applies internally anyway, so the half fixture differs from the float
      // one only in that it happens before `build_graph` rather than inside it.
      rmm::device_uvector<float> db_f32(n_db, stream_);
      rmm::device_uvector<float> q_f32(n_q, stream_);
      raft::random::normal(handle_, r, db_f32.data(), n_db, mean, stddev);
      raft::random::normal(handle_, r, q_f32.data(), n_q, mean, stddev);
      detail::cast_to_half(handle_, db_f32.data(), database.data(), n_db);
      detail::cast_to_half(handle_, q_f32.data(), search_queries.data(), n_q);
    } else {
      // `data_scale` has no meaning here: the range is the type's own, which is already the wide
      // one. int8 at full range in 128 dimensions gives squared distances around 8e6, the same
      // regime `AnnGpipnnWideRange` reaches on floats by scaling them.
      rmm::device_uvector<uint32_t> db_raw(n_db, stream_);
      rmm::device_uvector<uint32_t> q_raw(n_q, stream_);
      raft::random::uniformInt<uint32_t>(handle_, r, db_raw.data(), n_db, 0u, 256u);
      raft::random::uniformInt<uint32_t>(handle_, r, q_raw.data(), n_q, 0u, 256u);
      const narrow_to_int_op<DataT> narrow{std::is_signed_v<DataT> ? -128 : 0};
      raft::linalg::map(
        handle_,
        raft::make_device_vector_view<DataT, int64_t>(database.data(), n_db),
        narrow,
        raft::make_device_vector_view<const uint32_t, int64_t>(db_raw.data(), n_db));
      raft::linalg::map(handle_,
                        raft::make_device_vector_view<DataT, int64_t>(search_queries.data(), n_q),
                        narrow,
                        raft::make_device_vector_view<const uint32_t, int64_t>(q_raw.data(), n_q));
    }
    raft::resource::sync_stream(handle_);
  }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    database.resize(0, stream_);
    search_queries.resize(0, stream_);
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnGpipnnInputs ps;
  rmm::device_uvector<DataT> database;
  rmm::device_uvector<DataT> search_queries;
};

inline auto generate_inputs() -> std::vector<AnnGpipnnInputs>
{
  return raft::util::itertools::product<AnnGpipnnInputs>({4000},      // n_rows
                                                         {32, 128},   // dim
                                                         {64},        // graph_degree
                                                         {128},       // max_candidates
                                                         {32},        // min_leaf_size
                                                         {128, 512},  // max_leaf_size
                                                         {100},       // n_queries
                                                         {10},        // k
                                                         {64},        // itopk_size
                                                         {0.9},       // min_recall
                                                         {1.0});      // data_scale
}

const std::vector<AnnGpipnnInputs> inputs = generate_inputs();

}  // namespace cuvs::neighbors::experimental::gpipnn
