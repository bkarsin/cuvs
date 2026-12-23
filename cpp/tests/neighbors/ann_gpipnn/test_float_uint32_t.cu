/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_gpipnn.cuh"

#include <limits>
#include <random>
#include <tuple>
#include <utility>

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

TEST(AnnGpipnnPartition, ResumesFromRound0Accumulator)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  const auto stream = raft::resource::get_cuda_stream(res);
  constexpr int64_t kRows = 5;
  constexpr int64_t kDim  = 16;
  const index_params params{.max_leaf_size = 4, .min_leaf_size = 2, .max_rounds = 2};

  detail::host_ball_accumulator input_acc(4);
  const detail::id_t late_chunk[]  = {2, 4};
  const detail::id_t early_chunk[] = {0};
  const detail::id_t other_ball[]  = {1, 2, 3};
  input_acc.copy_chunk(1, late_chunk, 2);
  input_acc.copy_chunk(1, early_chunk, 1);
  input_acc.copy_chunk(3, other_ball, 3);

  // Both gathered buckets fit round 1's size threshold, so no scores are needed.
  auto data  = raft::make_device_matrix<half, int64_t>(res, kRows, kDim);
  auto norms = raft::make_device_vector<float, int64_t>(res, kRows);
  detail::carve_stats stats;
  auto leaves = detail::ball_carve(res,
                                  raft::make_const_mdspan(data.view()),
                                  raft::make_const_mdspan(norms.view()),
                                  params,
                                  stats,
                                  &input_acc);

  EXPECT_EQ(stats.rounds_run, 2);
  EXPECT_EQ(leaves.h_bucket, (std::vector<int64_t>{1, 3}));
  ASSERT_EQ(leaves.h_offsets, (std::vector<int64_t>{0, 3, 6}));
  std::vector<detail::id_t> members(leaves.total());
  raft::update_host(members.data(), leaves.members.data(), members.size(), stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(members, (std::vector<detail::id_t>{0, 2, 4, 1, 2, 3}));
}

TEST(AnnGpipnnPartition, BuildsWithFewerRowsThanRound0Fanout)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  const auto stream = raft::resource::get_cuda_stream(res);
  constexpr int64_t kRows = 6;
  constexpr int64_t kDim  = 16;
  const index_params params{.graph_degree   = 1,
                            .max_candidates = 4,
                            .leaf_degree    = 2,
                            .max_leaf_size  = 3,
                            .min_leaf_size  = 3,
                            .fanout_level0  = 8,
                            .fanout_level1  = 8,
                            .max_rounds     = 2};

  auto data  = raft::make_device_matrix<float, int64_t>(res, kRows, kDim);
  auto graph = raft::make_device_matrix<uint32_t, int64_t>(res, kRows, params.graph_degree);
  std::vector<float> h_data(kRows * kDim, 0.0f);
  for (int64_t i = 0; i < kRows; ++i) {
    h_data[i * kDim] = static_cast<float>(i);
  }
  raft::update_device(data.data_handle(), h_data.data(), h_data.size(), stream);
  build_graph(res, params, raft::make_const_mdspan(data.view()), graph.view());

  std::vector<uint32_t> h_graph(kRows);
  raft::update_host(h_graph.data(), graph.data_handle(), h_graph.size(), stream);
  raft::resource::sync_stream(res);
  for (uint32_t i = 0; i < h_graph.size(); ++i) {
    EXPECT_LT(h_graph[i], h_graph.size());
    EXPECT_NE(h_graph[i], i);
  }
}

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
  detail::runs r(raft::resource::get_cuda_stream(res),
                 raft::resource::get_workspace_resource_ref(res));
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
    auto dataset_view = raft::make_const_mdspan(data.view());
    auto norms_view   = raft::make_const_mdspan(norms.view());
    auto query_ids    = raft::make_const_mdspan(ids.view());
    rmm::device_uvector<detail::segment_dev> d_segs(0, stream);
    detail::segmented_topk_context ctx{segments,
                                       query_ids,
                                       cand,
                                       dataset_view,
                                       norms_view,
                                       d_segs,
                                       k,
                                       detail::default_pinned_memory_resource(),
                                       cuda::stream_ref{stream}};
    detail::segmented_topk(std::move(ctx),
                           res,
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

template <typename DataT>
void expect_host_device_build_match(const std::vector<DataT>& source,
                                    int64_t rows,
                                    int64_t dim,
                                    const index_params& params)
{
  raft::resources res;
  const auto stream = raft::resource::get_cuda_stream(res);
  auto data         = raft::make_device_matrix<DataT, int64_t>(res, rows, dim);
  raft::update_device(data.data_handle(), source.data(), source.size(), stream);
  auto graph = raft::make_device_matrix<uint32_t, int64_t>(res, rows, params.graph_degree);
  auto build = [&](auto view) {
    build_graph(res, params, view, graph.view());
    std::vector<uint32_t> result(rows * params.graph_degree);
    raft::update_host(result.data(), graph.data_handle(), result.size(), stream);
    raft::resource::sync_stream(res);
    return result;
  };

  const auto device = build(raft::make_const_mdspan(data.view()));
  const auto host =
    build(raft::make_host_matrix_view<const DataT, int64_t>(source.data(), rows, dim));
  EXPECT_EQ(host, device);
  for (std::size_t i = 0; i < host.size(); ++i) {
    ASSERT_LT(host[i], rows);
    ASSERT_NE(host[i], i / params.graph_degree);
  }
}

TEST(AnnGpipnnHostInput, FloatChunksMatchDeviceWithOneBufferSlot)
{
  if (!is_supported()) { GTEST_SKIP(); }
  constexpr int64_t rows = 1027;  // Ten ranges, including a larger first range.
  constexpr int64_t dim  = 32;
  std::vector<float> source(rows * dim);
  std::mt19937 rng(42);
  std::normal_distribution<float> gaussian(0.0f, 1.0e5f);
  for (auto& v : source) {
    v = gaussian(rng);
  }
  const index_params params{.graph_degree            = 16,
                            .max_candidates          = 32,
                            .max_leaf_size           = 128,
                            .min_leaf_size           = 32,
                            .num_workers             = 1,
                            .num_pinned_buffer_slots = 1,
                            .num_gpu_buffer_slots    = 1};
  expect_host_device_build_match(source, rows, dim, params);
}

TEST(AnnGpipnnHostInput, SingleLeafNeedsNoTopKCarve)
{
  if (!is_supported()) { GTEST_SKIP(); }
  constexpr int64_t rows = 9;
  constexpr int64_t dim  = 16;
  std::vector<float> source(rows * dim);
  std::mt19937 rng(76);
  std::normal_distribution<float> gaussian;
  for (auto& v : source) {
    v = gaussian(rng);
  }
  const index_params params{.graph_degree = 4, .max_candidates = 8};
  expect_host_device_build_match(source, rows, dim, params);
}

TEST(AnnGpipnnHostInput, HalfInputCachesNormsAndCosineNormalizes)
{
  if (!is_supported()) { GTEST_SKIP(); }
  constexpr int64_t rows = 1031;
  constexpr int64_t dim  = 18;  // Exercise the scalar gather with packed leaders.
  std::vector<half> source(rows * dim);
  std::mt19937 rng(12);
  std::normal_distribution<float> gaussian(0.0f, 1.0f);
  for (auto& v : source) {
    v = __float2half(gaussian(rng));
  }
  index_params params{
    .graph_degree = 16, .max_candidates = 32, .max_leaf_size = 128, .min_leaf_size = 32};
  expect_host_device_build_match(source, rows, dim, params);
  params.metric = cuvs::distance::DistanceType::CosineExpanded;
  expect_host_device_build_match(source, rows, dim, params);
}

TEST(AnnGpipnnHostInput, ByteInputsWriteBackWideEnoughForHalf)
{
  if (!is_supported()) { GTEST_SKIP(); }
  constexpr int64_t rows = 1037;
  constexpr int64_t dim  = 32;
  std::vector<int8_t> signed_source(rows * dim);
  std::vector<uint8_t> unsigned_source(rows * dim);
  std::mt19937 rng(18);
  std::uniform_int_distribution<int> bytes(0, 255);
  for (std::size_t i = 0; i < signed_source.size(); ++i) {
    const auto value   = bytes(rng);
    signed_source[i]   = static_cast<int8_t>(value - 128);
    unsigned_source[i] = static_cast<uint8_t>(value);
  }
  const index_params params{
    .graph_degree = 16, .max_candidates = 32, .max_leaf_size = 128, .min_leaf_size = 32};
  expect_host_device_build_match(signed_source, rows, dim, params);
  expect_host_device_build_match(unsigned_source, rows, dim, params);
}

TEST(AnnGpipnnHostInput, RejectsRangeOverflowWithPrefetchedChunks)
{
  if (!is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  constexpr int64_t rows = 1027;
  constexpr int64_t dim  = 32;
  index_params params{.graph_degree            = 8,
                      .max_candidates          = 16,
                      .max_leaf_size           = 128,
                      .min_leaf_size           = 32,
                      .max_leaders             = 8,
                      .num_workers             = 2,
                      .num_pinned_buffer_slots = 3,
                      .num_gpu_buffer_slots    = 1,
                      .dataset_max_abs         = 1.0f};
  const auto first_leader = detail::run_sampling_seed(params.seed, 0, 0) % rows;
  const auto outlier      = (first_leader + 1) % rows;
  std::vector<float> source(rows * dim, 0.5f);
  // The leader sample by itself fits in half, so the range writeback must catch the overflow.
  source[outlier * dim] = 1.0e6f;
  auto graph      = raft::make_device_matrix<uint32_t, int64_t>(res, rows, params.graph_degree);
  const auto view = raft::make_host_matrix_view<const float, int64_t>(source.data(), rows, dim);
  EXPECT_THROW(build_graph(res, params, view, graph.view()), raft::exception);
  params.dataset_max_abs = 0.0f;
  EXPECT_NO_THROW(build_graph(res, params, view, graph.view()));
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
