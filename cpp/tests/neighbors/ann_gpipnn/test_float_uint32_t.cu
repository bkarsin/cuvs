/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_gpipnn.cuh"

#include <cstring>
#include <limits>
#include <random>
#include <tuple>

namespace cuvs::neighbors::experimental::gpipnn {

using AnnGpipnnTestF_U32 = AnnGpipnnTest<float, float, std::uint32_t>;

TEST_P(AnnGpipnnTestF_U32, Recall) { this->testGpipnn(); }
TEST_P(AnnGpipnnTestF_U32, Carving) { this->testCarving(); }
TEST_P(AnnGpipnnTestF_U32, Accumulator) { this->testAccumulator(); }
TEST_P(AnnGpipnnTestF_U32, HalfInput) { this->testHalfInput(); }
TEST_P(AnnGpipnnTestF_U32, IntegerInput) { this->testIntegerInput(); }
TEST_P(AnnGpipnnTestF_U32, CosineScaleInvariance) { this->testCosineScaleInvariance(); }
TEST_P(AnnGpipnnTestF_U32, CosineRecall)
{
  this->testGpipnn(cuvs::distance::DistanceType::CosineExpanded);
}
TEST_P(AnnGpipnnTestF_U32, UnsupportedMetricRejected) { this->testUnsupportedMetricRejected(); }
TEST_P(AnnGpipnnTestF_U32, SelectKBoundEnforced) { this->testSelectKBoundEnforced(); }
TEST_P(AnnGpipnnTestF_U32, Determinism) { this->testDeterminism(); }
TEST_P(AnnGpipnnTestF_U32, OutOfCorePrune) { this->testOutOfCorePrune(); }
TEST_P(AnnGpipnnTestF_U32, OutOfCoreRound0) { this->testOutOfCoreRound0(); }
TEST_P(AnnGpipnnTestF_U32, HostDataset) { this->testHostDataset(); }
TEST_P(AnnGpipnnTestF_U32, LeafOcclusion) { this->testLeafOcclusion(); }
TEST_P(AnnGpipnnTestF_U32, ReducedRecords) { this->testReducedRecords(); }
TEST_P(AnnGpipnnTestF_U32, BucketBatch) { this->testBucketBatch(); }
TEST_P(AnnGpipnnTestF_U32, HostPruneOrder) { this->testHostPruneOrder(); }
TEST_P(AnnGpipnnTestF_U32, BucketGroups) { this->testBucketGroups(); }

INSTANTIATE_TEST_CASE_P(AnnGpipnnTest, AnnGpipnnTestF_U32, ::testing::ValuesIn(inputs));

/** A separate, smaller instantiation: the fp32 reference here is O(n^2) on the host. */
using AnnGpipnnPrecisionTestF_U32 = AnnGpipnnTest<float, float, std::uint32_t>;

TEST_P(AnnGpipnnPrecisionTestF_U32, Fp16Precision) { this->testFp16Precision(); }

const std::vector<AnnGpipnnInputs> precision_inputs = {
  {512, 32, 32, 64, 32, 512, 10, 10, 64, 0.5, 1.0},
};

INSTANTIATE_TEST_CASE_P(AnnGpipnnPrecision,
                        AnnGpipnnPrecisionTestF_U32,
                        ::testing::ValuesIn(precision_inputs));

/**
 * A scale large enough that the leader cap binds and the oversized tail needs the extra
 * fanout-1 rounds, which the 4000-row cases never reach.
 *
 * The search effort is higher here than for the small cases. A PiPNN graph's candidate pool is
 * drawn entirely from within-leaf joins, so it has no long-range edges, and greedy search needs
 * a wider beam as the dataset grows. Measured recall at 100k is 0.77 at itopk 64 and 0.91 at
 * itopk 128, rising to 0.98 by itopk 1024.
 */
using AnnGpipnnLargeTestF_U32 = AnnGpipnnTest<float, float, std::uint32_t>;

TEST_P(AnnGpipnnLargeTestF_U32, Recall) { this->testGpipnn(); }
TEST_P(AnnGpipnnLargeTestF_U32, Carving) { this->testCarving(); }
TEST_P(AnnGpipnnLargeTestF_U32, Accumulator) { this->testAccumulator(); }
TEST_P(AnnGpipnnLargeTestF_U32, EdgeLengths) { this->testEdgeLengths(); }
// The reservoirs only overflow the output degree at this scale, which is the regime where the
// prune's occlusion rounds actually have to choose between candidates.
TEST_P(AnnGpipnnLargeTestF_U32, Determinism) { this->testDeterminism(); }
TEST_P(AnnGpipnnLargeTestF_U32, OutOfCorePrune) { this->testOutOfCorePrune(); }
TEST_P(AnnGpipnnLargeTestF_U32, OutOfCoreRound0) { this->testOutOfCoreRound0(); }
TEST_P(AnnGpipnnLargeTestF_U32, HostDataset) { this->testHostDataset(); }
TEST_P(AnnGpipnnLargeTestF_U32, LeafOcclusion) { this->testLeafOcclusion(); }
TEST_P(AnnGpipnnLargeTestF_U32, ReducedRecords) { this->testReducedRecords(); }
TEST_P(AnnGpipnnLargeTestF_U32, BucketBatch) { this->testBucketBatch(); }
TEST_P(AnnGpipnnLargeTestF_U32, HostPruneOrder) { this->testHostPruneOrder(); }
TEST_P(AnnGpipnnLargeTestF_U32, BucketGroups) { this->testBucketGroups(); }

const std::vector<AnnGpipnnInputs> large_inputs = {
  {100000, 64, 64, 128, 64, 512, 1000, 10, 128, 0.85, 1.0},
};

INSTANTIATE_TEST_CASE_P(AnnGpipnnLarge, AnnGpipnnLargeTestF_U32, ::testing::ValuesIn(large_inputs));

/**
 * Data at a realistic dynamic range.
 *
 * Every other case here draws from N(0.1, 2), whose squared distances are a few thousand at
 * most, so the whole suite ran comfortably inside the scoring path's finite score range and
 * never tested what happens at the top of it. Real datasets are nowhere near that modest: SIFT
 * has integer components up to 255 in 128 dimensions, giving typical squared distances of ~1e5.
 * Scaling the generated data by 100 puts components in the hundreds and squared distances around
 * 1e7, two orders of magnitude past the largest finite half, which is where the score matrix
 * lives.
 *
 * The two assertions that matter are the ones a saturating score matrix violates outright:
 * carving must place every point in at least one leaf, and the HashPrune reservoirs must come
 * back deep enough to prune from. Both collapse when distances at the ceiling become
 * indistinguishable from the padding that shares that value; 4000 rows is ample to show it,
 * since the effect depends on the magnitude of the data and not on its size.
 */
using AnnGpipnnWideRangeTestF_U32 = AnnGpipnnTest<float, float, std::uint32_t>;

TEST_P(AnnGpipnnWideRangeTestF_U32, Carving) { this->testCarving(); }
TEST_P(AnnGpipnnWideRangeTestF_U32, Accumulator) { this->testAccumulator(); }
TEST_P(AnnGpipnnWideRangeTestF_U32, Recall) { this->testGpipnn(); }

const std::vector<AnnGpipnnInputs> wide_range_inputs = {
  {4000, 128, 64, 128, 32, 512, 100, 10, 64, 0.9, 100.0},
};

INSTANTIATE_TEST_CASE_P(AnnGpipnnWideRange,
                        AnnGpipnnWideRangeTestF_U32,
                        ::testing::ValuesIn(wide_range_inputs));

/**
 * Undersized runs merge with their neighbours but never across a top-level bucket.
 *
 * The sizes are chosen so the unrestricted merge would run past the boundary: accumulating from
 * the first run only reaches `min_size` after taking three of them, and the third belongs to the
 * next bucket.
 */
TEST(AnnGpipnnPartition, MergeStaysInsideOneBucket)
{
  raft::resources res;
  detail::runs r(raft::resource::get_cuda_stream(res));
  detail::set_layout(res,
                     r,
                     /* offsets */ {0, 4, 8, 12, 16, 20},
                     /* bucket  */ {0, 0, 1, 1, 1});

  int64_t merged = 0;
  detail::merge_undersized(res, r, /* min_size */ 10, /* max_size */ 100, merged);

  ASSERT_EQ(r.count(), 2) << "the two buckets should stay apart";
  EXPECT_EQ(r.size_of(0), 8);   // both runs of bucket 0, merged
  EXPECT_EQ(r.size_of(1), 12);  // all three of bucket 1, merged
  EXPECT_EQ(r.h_bucket[0], 0);
  EXPECT_EQ(r.h_bucket[1], 1);
  EXPECT_EQ(merged, 5);
}

/**
 * A `k` below `kFusedK` must return exactly the leading `k` of what `kFusedK` returns, and the
 * fused kernel must pick the same neighbours as the batched path.
 *
 * Two comparisons, because they can hold to different tolerances. The truncation is the stricter
 * one: it is the same kernel over the same accumulators with only the emit loop bound changed, so
 * nothing about it may move. The cross-path one cannot ask for that much. `segmented_topk` routes
 * on whether the two id arrays are one array, so the reference comes from handing it two identical
 * copies -- but that also drops the batched path from its symmetric GEMM to the general one, and
 * the different accumulation order moves the distances by an ulp. The selection itself is what has
 * to agree.
 */
TEST(AnnGpipnnFusedLeaf, MatchesBatchedPathAtEveryFusedK)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int64_t kRows    = 512;
  constexpr int64_t kDim     = 32;  // a multiple of 16, so the fused kernel is eligible
  constexpr int64_t kSegRows = 128;

  std::vector<half> h_data(kRows * kDim);
  std::vector<float> h_norms(kRows, 0.0f);
  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.1f, 2.0f);
  for (int64_t r = 0; r < kRows; r++) {
    for (int64_t c = 0; c < kDim; c++) {
      const half v         = __float2half(gauss(rng));
      h_data[r * kDim + c] = v;
      h_norms[r] += __half2float(v) * __half2float(v);
    }
  }
  std::vector<detail::id_t> h_ids(kRows);
  std::iota(h_ids.begin(), h_ids.end(), detail::id_t{0});

  auto data  = raft::make_device_matrix<half, int64_t>(res, kRows, kDim);
  auto norms = raft::make_device_vector<float, int64_t>(res, kRows);
  auto ids   = raft::make_device_vector<detail::id_t, int64_t>(res, kRows);
  auto ids2  = raft::make_device_vector<detail::id_t, int64_t>(res, kRows);
  raft::update_device(data.data_handle(), h_data.data(), h_data.size(), stream);
  raft::update_device(norms.data_handle(), h_norms.data(), h_norms.size(), stream);
  raft::update_device(ids.data_handle(), h_ids.data(), h_ids.size(), stream);
  raft::update_device(ids2.data_handle(), h_ids.data(), h_ids.size(), stream);

  std::vector<detail::segment> segments;
  for (int64_t b = 0; b < kRows; b += kSegRows) {
    segments.push_back(detail::segment{b, kSegRows, b, kSegRows});
  }

  // The one argument that differs between the two paths is `cand_ids`: the same array fuses, a
  // copy does not.
  auto run = [&](raft::device_vector_view<const detail::id_t, int64_t> cand, int64_t k) {
    auto out_ids   = raft::make_device_matrix<detail::id_t, int64_t>(res, kRows, k);
    auto out_dists = raft::make_device_matrix<float, int64_t>(res, kRows, k);
    auto out_slots = raft::make_device_matrix<detail::id_t, int64_t>(res, kRows, k);
    detail::segmented_topk(res,
                           raft::make_const_mdspan(data.view()),
                           raft::make_const_mdspan(norms.view()),
                           raft::make_const_mdspan(ids.view()),
                           cand,
                           segments,
                           k,
                           /* exclude_self */ true,
                           out_ids.view(),
                           out_dists.view(),
                           out_slots.view());
    std::vector<detail::id_t> h_out(kRows * k);
    std::vector<float> h_dist(kRows * k);
    std::vector<detail::id_t> h_slot(kRows * k);
    raft::update_host(h_out.data(), out_ids.data_handle(), h_out.size(), stream);
    raft::update_host(h_dist.data(), out_dists.data_handle(), h_dist.size(), stream);
    raft::update_host(h_slot.data(), out_slots.data_handle(), h_slot.size(), stream);
    raft::resource::sync_stream(res);
    return std::make_tuple(h_out, h_dist, h_slot);
  };

  const auto widest = run(raft::make_const_mdspan(ids.view()), detail::kFusedK);

  for (int64_t k = 1; k <= detail::kFusedK; k++) {
    const auto plan =
      detail::plan_fused_segments(data.data_handle(), kDim, k, /* same_ids */ true, segments);
    ASSERT_EQ(plan.fused.size(), segments.size()) << "k=" << k << " never reached the fused kernel";

    const auto fused   = run(raft::make_const_mdspan(ids.view()), k);
    const auto batched = run(raft::make_const_mdspan(ids2.view()), k);

    for (int64_t r = 0; r < kRows; r++) {
      for (int64_t j = 0; j < k; j++) {
        const int64_t got  = r * k + j;
        const int64_t wide = r * detail::kFusedK + j;
        ASSERT_EQ(std::get<0>(fused)[got], std::get<0>(widest)[wide])
          << "k=" << k << " row " << r << " rank " << j << " is not kFusedK truncated";
        ASSERT_EQ(std::get<1>(fused)[got], std::get<1>(widest)[wide]) << "k=" << k;
        ASSERT_EQ(std::get<2>(fused)[got], std::get<2>(widest)[wide]) << "k=" << k;

        ASSERT_EQ(std::get<0>(fused)[got], std::get<0>(batched)[got])
          << "k=" << k << " row " << r << " rank " << j << " differs from the batched path";
        ASSERT_EQ(std::get<2>(fused)[got], std::get<2>(batched)[got]) << "k=" << k;
        ASSERT_NEAR(std::get<1>(fused)[got],
                    std::get<1>(batched)[got],
                    1e-4f * std::abs(std::get<1>(batched)[got]))
          << "k=" << k;
      }
    }
  }
}

/**
 * An asserted `dataset_max_abs` must reproduce the measured build exactly when it is right, and
 * be rejected when it is too low rather than silently yielding NaN distances.
 *
 * The data peaks well past half's top so the rescale is actually exercised; inside the band
 * `half_cast_scale` returns 1 and every value of the parameter would agree trivially.
 */
TEST(AnnGpipnnMaxAbs, HintMatchesMeasurementAndRejectsUnderestimate)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int64_t kRows = 2048;
  constexpr int64_t kDim  = 32;

  std::vector<float> h_data(kRows * kDim);
  std::mt19937 rng(7);
  std::normal_distribution<float> gauss(0.0f, 1.0e5f);
  float peak = 0.0f;
  for (auto& v : h_data) {
    v    = gauss(rng);
    peak = std::max(peak, std::abs(v));
  }
  ASSERT_GT(peak, 65504.0f) << "the data has to leave half's range for this to test anything";

  auto data = raft::make_device_matrix<float, int64_t>(res, kRows, kDim);
  raft::update_device(data.data_handle(), h_data.data(), h_data.size(), stream);
  auto view = raft::make_const_mdspan(data.view());

  index_params params;
  params.graph_degree   = 32;
  params.max_candidates = 64;

  auto build_with = [&](float max_abs) {
    auto p            = params;
    p.dataset_max_abs = max_abs;
    auto graph        = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, p.graph_degree);
    build_graph(res, p, view, graph.view());
    std::vector<uint32_t> h(kRows * p.graph_degree);
    raft::update_host(h.data(), graph.data_handle(), h.size(), stream);
    raft::resource::sync_stream(res);
    return h;
  };

  // Naming the peak exactly has to land on the same power of two the measurement does.
  EXPECT_EQ(build_with(peak), build_with(0.0f)) << "the asserted peak changed the graph";

  auto graph   = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, params.graph_degree);
  auto rejects = [&](float max_abs) {
    auto p            = params;
    p.dataset_max_abs = max_abs;
    EXPECT_THROW(build_graph(res, p, view, graph.view()), raft::exception)
      << "dataset_max_abs " << max_abs << " was accepted";
  };

  // Too low to hold the data: those elements convert to infinity and their distances to NaN.
  rejects(1.0f);
  // Rejected by `check_params` before any work, since neither can describe a peak.
  rejects(-1.0f);
  rejects(std::numeric_limits<float>::infinity());
  rejects(std::numeric_limits<float>::quiet_NaN());
}

/**
 * Float rows peaking past half's range, scaled chunk by chunk by the out-of-core round 0.
 *
 * Chunks peak in different powers of two, so they are converted at different scales from each
 * other and from the in-core build's single global one. Assignment only compares one point's
 * distances to the leaders, which every power-of-two scale multiplies exactly, so the buckets, and
 * the graph built on from them, must still be the in-core ones; the peak the round reduces must be
 * the dataset's.
 */
TEST(AnnGpipnnOutOfCore, PerChunkScaleMatchesGlobalScale)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int64_t kRows = 300000;
  constexpr int64_t kDim  = 16;
  index_params params;
  params.graph_degree   = 32;
  params.max_candidates = 64;
  const auto plan       = detail::plan_round0(params, kRows, kDim, kRows / 6);
  ASSERT_GT(plan.n_chunks(), 2);

  // The first sixth's rows peak three powers of two above the rest, all but the leaders among
  // them: a chunk's scale answers to its own peak and the leaders', so leaving the leaders small
  // is what makes the chunks over that sixth and the ones past it certain to scale differently.
  std::vector<bool> is_leader(kRows, false);
  for (const auto l : plan.leaders) {
    is_leader[l] = true;
  }
  std::vector<float> h_data(kRows * kDim);
  std::mt19937 rng(11);
  std::normal_distribution<float> gauss(0.0f, 1.0e5f);
  for (int64_t r = 0; r < kRows; r++) {
    const float boost = r < kRows / 6 && !is_leader[r] ? 8.0f : 1.0f;
    for (int64_t j = 0; j < kDim; j++) {
      h_data[r * kDim + j] = gauss(rng) * boost;
    }
  }
  auto peak_of = [&](int64_t lo, int64_t hi) {
    float p = 0.0f;
    for (int64_t i = lo * kDim; i < hi * kDim; i++) {
      p = std::max(p, std::abs(h_data[i]));
    }
    return p;
  };
  const float peak  = peak_of(0, kRows);
  const float scale = detail::half_cast_scale(peak);
  ASSERT_LT(scale, 1.0f) << "the data has to need rescaling for this to test anything";
  float leader_peak = 0.0f;
  for (const auto l : plan.leaders) {
    leader_peak = std::max(leader_peak, peak_of(l, l + 1));
  }
  std::set<float> chunk_scales;
  for (int64_t c = 0; c < plan.n_chunks(); c++) {
    const int64_t lo = c * plan.chunk_rows;
    const float p    = peak_of(lo, std::min(kRows, lo + plan.chunk_rows));
    chunk_scales.insert(detail::half_cast_scale(std::max(p, leader_peak)));
  }
  ASSERT_GT(chunk_scales.size(), 1u) << "every chunk scales alike, so nothing here is tested";

  auto data = raft::make_device_matrix<float, int64_t>(res, kRows, kDim);
  raft::update_device(data.data_handle(), h_data.data(), h_data.size(), stream);
  rmm::device_uvector<half> operand(kRows * kDim, stream);
  detail::cast_to_half(res, data.data_handle(), operand.data(), kRows * kDim, scale);
  rmm::device_uvector<float> norms(kRows, stream);
  detail::row_norms(operand.data(), kRows, kDim, norms.data(), stream.get());
  auto data_view = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
    operand.data(), kRows, kDim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), kRows);

  auto workers = detail::make_ooc_workers(res, 2, int64_t{1} << 30);
  detail::round0_workspace ws(plan, workers, sizeof(float));
  detail::cpu_runs got;
  const auto result = detail::ooc_round0(
    params, plan, detail::round0_host_source<float>{h_data.data()}, workers, ws, got);
  EXPECT_EQ(result.peak, peak);
  EXPECT_EQ(result.scale, scale);

  // A host copy of the operand is at the global scale too, chunks that were converted at their own
  // scale included.
  {
    detail::round0_workspace hws(plan, workers, sizeof(float), true);
    std::vector<half> host_operand(kRows * kDim);
    detail::round0_host_source<float> src{h_data.data()};
    src.host_operand_out = host_operand.data();
    detail::cpu_runs again;
    detail::ooc_round0(params, plan, src, workers, hws, again);
    std::vector<half> want(kRows * kDim);
    raft::update_host(want.data(), operand.data(), want.size(), stream);
    raft::resource::sync_stream(res);
    ASSERT_EQ(0, std::memcmp(host_operand.data(), want.data(), want.size() * sizeof(half)))
      << "the host operand is not at the global scale";
  }

  // The leaves carved on from those buckets, and the graph, against the in-core build.
  detail::carve_stats stats_ooc, stats_core;
  auto leaves_ooc = detail::ball_carve(
    res, data_view, norms_view, params, stats_ooc, detail::to_device_runs(res, got));
  auto leaves_core = detail::ball_carve(res, data_view, norms_view, params, stats_core);
  ASSERT_EQ(leaves_ooc.h_offsets, leaves_core.h_offsets);
  std::vector<detail::id_t> m_ooc(leaves_ooc.members.size()), m_core(leaves_core.members.size());
  raft::update_host(m_ooc.data(), leaves_ooc.members.data(), m_ooc.size(), stream);
  raft::update_host(m_core.data(), leaves_core.members.data(), m_core.size(), stream);
  raft::resource::sync_stream(res);
  ASSERT_EQ(m_ooc, m_core) << "per-chunk scaling changed the carve";

  auto g_ooc  = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, params.graph_degree);
  auto g_core = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, params.graph_degree);
  detail::build_graph_from_leaves(res, params, data_view, norms_view, leaves_ooc, g_ooc.view());
  build_graph(res, params, raft::make_const_mdspan(data.view()), g_core.view());
  std::vector<uint32_t> h_ooc(kRows * params.graph_degree), h_core(kRows * params.graph_degree);
  raft::update_host(h_ooc.data(), g_ooc.data_handle(), h_ooc.size(), stream);
  raft::update_host(h_core.data(), g_core.data_handle(), h_core.size(), stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(h_ooc, h_core) << "the graph built from the per-chunk scaled round 0 differs";

  // The public host-dataset overload, which sizes its own chunks, ends in the same graph.
  auto g_host = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, params.graph_degree);
  build_graph(res,
              params,
              raft::make_host_matrix_view<const float, int64_t>(h_data.data(), kRows, kDim),
              g_host.view());
  std::vector<uint32_t> h_host(kRows * params.graph_degree);
  raft::update_host(h_host.data(), g_host.data_handle(), h_host.size(), stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(h_host, h_core) << "the host-dataset overload built a different graph";
}

/**
 * Round 0 under a raft dry run: its workers inherit the dry-run flag and memory resources from the
 * caller, so their pools and pinned buffers are counted, and nothing executes.
 *
 * A dry run hands every allocation the same small probe buffer, so any copy or kernel that did
 * run would write past it; a clean device afterwards is what shows none did.
 */
TEST(AnnGpipnnOutOfCore, Round0DryRun)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;

  constexpr int64_t kRows = 200000;
  constexpr int64_t kDim  = 32;
  std::vector<float> h_data(kRows * kDim);
  std::mt19937 rng(5);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  for (auto& v : h_data) {
    v = gauss(rng);
  }
  index_params params;
  params.graph_degree   = 32;
  params.max_candidates = 64;

  detail::round0_sizing sizing{};
  detail::cpu_runs got;
  const auto stats = raft::util::dry_run_execute(res, [&](raft::resources const& r) {
    sizing = detail::size_round0(params, kRows, kDim, sizeof(float), int64_t{2} << 30, 2);
    auto workers =
      detail::make_ooc_workers(r, sizing.n_workers, sizing.pool_bytes * sizing.n_workers);
    for (auto& w : workers) {
      ASSERT_TRUE(w->dry_run()) << "a worker did not inherit the dry-run flag";
    }
    detail::round0_workspace ws(sizing.plan, workers, sizeof(float));
    detail::ooc_round0(
      params, sizing.plan, detail::round0_host_source<float>{h_data.data()}, workers, ws, got);
  });
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "something executed during the dry run";
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  EXPECT_GE(stats.device_global, static_cast<size_t>(sizing.pool_bytes * sizing.n_workers))
    << "the workers' pools were not counted";
  EXPECT_GT(stats.host_pinned, 0u) << "the workers' pinned staging was not counted";
  // The buckets are laid out at their expected size for later stages to plan from.
  ASSERT_EQ(got.total(), kRows * static_cast<int64_t>(params.fanout_level0));
  EXPECT_EQ(got.count(), sizing.plan.n_slots);
}

/**
 * The out-of-core back half under a dry run: nothing may execute or write the graph, and its
 * device reservations, at least the staged prune's per-point row map, must be counted.
 */
TEST(AnnGpipnnOutOfCore, BackHalfDryRun)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int64_t kRows = 200000;
  constexpr int64_t kDim  = 32;
  rmm::device_uvector<float> data(kRows * kDim, stream);
  raft::random::RngState rng(7);
  raft::random::normal(res, rng, data.data(), data.size(), 0.0f, 1.0f);
  index_params params;
  params.graph_degree   = 32;
  params.max_candidates = 64;
  scoring_operand<float> op(res, data.data(), kRows, kDim);
  detail::carve_stats cstats;
  auto leaves = detail::ball_carve(res, op.view(), op.norms_view(), params, cstats);
  std::vector<uint32_t> graph(kRows * params.graph_degree, 0u);

  const auto stats = raft::util::dry_run_execute(res, [&](raft::resources const& r) {
    detail::build_graph_from_leaves_out_of_core(
      r,
      params,
      op.view(),
      op.norms_view(),
      leaves,
      raft::make_host_matrix_view<uint32_t, int64_t>(graph.data(), kRows, params.graph_degree));
  });
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "something executed during the dry run";
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_GE(stats.device_global, static_cast<size_t>(kRows) * sizeof(int32_t))
    << "the back half's device reservations were not counted";
  EXPECT_TRUE(std::all_of(graph.begin(), graph.end(), [](uint32_t v) { return v == 0u; }))
    << "the dry run wrote the graph";
}

TEST(AnnGpipnnValidation, RejectsOddDimension)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  const int64_t n_rows = 256;
  const int64_t dim    = 33;

  rmm::device_uvector<float> data(n_rows * dim, raft::resource::get_cuda_stream(res));
  auto graph = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, 32);

  index_params params;
  params.graph_degree = 32;

  // An odd dimension silently loses tensor cores in the CUTLASS half path, so it is rejected
  // rather than accepted at a large and invisible cost.
  EXPECT_THROW(
    build_graph(res,
                params,
                raft::make_device_matrix_view<const float, int64_t>(data.data(), n_rows, dim),
                graph.view()),
    raft::exception);
}

}  // namespace cuvs::neighbors::experimental::gpipnn
