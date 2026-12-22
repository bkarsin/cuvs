/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace experimental {
namespace gpipnn {

/**
 * @defgroup gpipnn_cpp_index_params GPiPNN graph build parameters
 * @{
 */

/**
 * @brief Largest `index_params::max_candidates` the builder accepts.
 *
 * DirectEdgePrune and HashPrune stage a full reservoir row in shared memory at the default
 * 48 KiB dynamic limit, which is what sets the ceiling.
 */
inline constexpr uint32_t kMaxCandidates = 1024;

/**
 * @brief Parameters for the GPiPNN proximity graph builder.
 *
 * GPiPNN builds a navigable proximity graph without performing any graph search during
 * construction. It partitions the dataset into small overlapping leaves via flattened
 * randomized ball carving, computes a bi-directed 2-NN graph inside each leaf, streams the
 * resulting candidate edges into a bounded per-point reservoir (HashPrune), and sparsifies
 * the resulting reservoirs with DirectEdgePrune.
 *
 * This is a prototype: scoring runs in fp16 with fp32 accumulation, and a single partition round
 * is performed (no replication). It ships under `cuvs::neighbors::experimental` for its first
 * release, so the parameter set and the entry points may change.
 *
 * Metrics supported:
 * - L2Expanded
 * - CosineExpanded (note: the parameter defaults are tuned for L2Expanded and may not be optimal
 * here)
 *
 * Requires a GPU of compute capability 8.0 (Ampere) or newer.
 */
struct index_params : cuvs::neighbors::index_params {
  /** Degree of the output graph. */
  uint32_t graph_degree = 64;
  /**
   * Capacity of the per-point HashPrune reservoir. Must be at least `graph_degree` and at most
   * `kMaxCandidates`, which is 1024.
   *
   * Setting this equal to `graph_degree` disables DirectEdgePrune: each point's edges are then
   * its reservoir, nearest first, and the build skips the prune stage entirely, which saves most
   * in out-of-core builds. `leaf_occlusion_alpha` recovers part of the prune's recall at that
   * setting. The default of 128 is twice the default `graph_degree`, which is an empirically good
   * value. It is not derived from `graph_degree`, so it should be updated when `graph_degree`
   * changes.
   */
  uint32_t max_candidates = 128;
  /**
   * Neighbours kept per member of each leaf self-join. At most 32.
   *
   * This is what bounds the candidate supply, and therefore whether the reservoir has more
   * members than the output has slots. Peak memory during the leaf phase is linear in it.
   *
   * The paper uses 2; 4 gives a better recall-for-build-time trade.
   */
  uint32_t leaf_degree = 4;
  /**
   * Number of LSH hyperplanes used for HashPrune residual hashing. At most 16.
   *
   * More bits mean finer direction buckets and therefore less pruning. The paper uses 12; recall
   * is still rising at 14 for a minimal build-time cost.
   */
  uint32_t hash_bits = 14;
  /** Target maximum leaf size. Leaves are guaranteed not to exceed this. */
  uint32_t max_leaf_size = 1024;
  /**
   * Leaves smaller than this are merged with adjacent leaves from the same top-level bucket.
   * A merge never crosses between buckets, so the last leaf of a bucket may stay below it.
   */
  uint32_t min_leaf_size = 64;
  /** Fraction of a subproblem sampled as leaders, capped by `max_leaders`. */
  float leader_fraction = 0.02f;
  /** Hard cap on the number of leaders sampled per subproblem. */
  uint32_t max_leaders = 1000;
  /** Number of nearest leaders each point is assigned to at the top level. At most 32. */
  uint32_t fanout_level0 = 8;
  /** Number of nearest sub-leaders each point is assigned to at the second level. At most 32. */
  uint32_t fanout_level1 = 4;
  /** Maximum number of levels of the partition tree (assign-then-sort rounds). */
  uint32_t max_rounds = 4;
  /** Alpha parameter of the DirectEdgePrune occlusion rule. Larger retains more edges.
   * Pruning starts at 1.0 and increases in steps of `kAlphaRampStep=1.2` until this is reached.
   */
  float alpha = 1.2f;
  /**
   * How many of a row's nearest candidates DirectEdgePrune may use as witnesses, or 0 for no
   * limit.
   *
   * A row's candidates can only be occluded by an accepted neighbour whose reservoir is scanned.
   * With a limit, only accepted candidates among the row's nearest `max_witnesses` have their
   * reservoirs scanned; candidates past that point add no occlusion, and every candidate not
   * already occluded is accepted in distance order, with the backfill of under-full rows
   * proceeding as before. Any value of at least `max_candidates` is the same as no limit.
   *
   * Each scan reads one whole reservoir row of another point, and the rows that can be scanned
   * are known before the prune runs, so this bounds the reservoir rows each row needs to
   * `max_witnesses + 1`. That is what dominates when the reservoirs live in host memory.
   */
  uint32_t max_witnesses = 0;
  /**
   * Alpha of an occlusion prune applied inside each leaf before HashPrune, or 0 to disable it.
   *
   * Each leaf member's candidates are its selected leaf-mates plus every leaf-mate that selected
   * it, and DirectEdgePrune's rule thins them using only the distances the leaf join already
   * computed: walking a member u's candidates nearest first, q is dropped when an already kept p
   * has q among its own candidates with `leaf_occlusion_alpha * d(p, q) < d(u, q)` (squared
   * distances, as for `alpha`). At least `leaf_degree` of a member's candidates always survive,
   * and the result depends on the leaf alone, so the in-core and out-of-core builds produce the
   * same graph.
   *
   * This recovers part of DirectEdgePrune's recall at a fraction of its cost, which matters most
   * when DirectEdgePrune is limited or disabled (`max_witnesses`, or `max_candidates` equal to
   * `graph_degree`). Must be 0 or at least 1; 1.0 prunes the most.
   */
  float leaf_occlusion_alpha = 0.0f;
  /**
   * Device memory, in MiB, the candidate buffer can occupy. This dictates how many leaves
   * are processed per batch. Affects only peak memory and build time, not graph quality.
   * 0 selects an automatic budget of 256 bytes per row, clamped to 512 MiB-6 GiB.
   */
  uint32_t leaf_batch_mib = 0;
  /**
   * Largest absolute value the dataset contains, or 0 to measure it.
   *
   * Read only for `float` input under L2: `int8` and `uint8` are bounded by 255, `half` is
   * representable by definition, and cosine normalizes each row to unit norm instead.
   *
   * Scoring runs on half operands, so a float dataset peaking outside the range half holds
   * usefully is first rescaled by one shared power of two, which leaves the neighbour ordering
   * unchanged. Measuring the peak is one streaming pass over the dataset, a fraction of a percent
   * of the build, so speed is rarely the reason to set this. Splitting a build across partitions
   * is: the rescale preserves ordering only because a single factor applies to the whole dataset,
   * so every partition has to be given the same value rather than deriving one from its own shard.
   *
   * A value below the true peak is rejected rather than tolerated -- the conversion would turn
   * the elements above half's range into infinities and every distance touching them into a NaN.
   * Overestimating is safe and costs some precision, since the factor places the stated peak just
   * below the top of the range.
   */
  float dataset_max_abs = 0.0f;
  /** Seed for leader sampling and LSH hyperplane generation. */
  uint64_t seed = 137ULL;
};

static_assert(std::is_aggregate_v<index_params>);

/**
 * @}
 */

/**
 * @defgroup gpipnn_cpp_build GPiPNN graph build
 * @{
 */

/**
 * @brief Whether this build of the library can run GPiPNN on the current device.
 *
 * False when the device predates compute capability 8.0, and also when the device is new enough
 * but libcuvs was compiled without an sm_80-or-newer image for the leaf join kernel.
 */
auto is_supported() -> bool;

/**
 * @brief Build a GPiPNN proximity graph over `dataset`.
 *
 * The output graph is a fully populated `[n_rows, graph_degree]` adjacency matrix. Wrap it with
 * `raft::make_const_mdspan` and hand it to a CAGRA index to search it.
 *
 * Usage example:
 * @code{.cpp}
 *   namespace gpipnn = cuvs::neighbors::experimental::gpipnn;
 *
 *   gpipnn::index_params params;
 *   auto graph = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, params.graph_degree);
 *   gpipnn::build_graph(res, params, dataset, graph.view());
 *
 *   namespace cagra = cuvs::neighbors::cagra;
 *   cagra::index<float, uint32_t> index(res,
 *                                      cuvs::distance::DistanceType::L2Expanded,
 *                                      dataset,
 *                                      raft::make_const_mdspan(graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major device matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a half `dataset`.
 *
 * Used directly as the scoring operand, so this overload avoids the fp16 conversion copy.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major device matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over an int8 `dataset`.
 *
 * Converted to fp16 for scoring, exactly: half represents every integer up to 2048.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major device matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a uint8 `dataset`.
 *
 * Converted to fp16 for scoring, exactly, same as the int8 overload.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major device matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a float `dataset` in host memory.
 *
 * The dataset is streamed to the device in chunks while the top level of the partition is
 * carved, converted to the fp16 scoring operand on the way and kept in host memory. The rest of
 * the partition and the leaf join then run a group of top-level partitions at a time, with only
 * that group's rows on the device; HashPrune's candidate reservoirs are kept in host memory and
 * the graph is assembled there, then uploaded into `graph`. Device memory therefore does not
 * grow with the dataset beyond 4 bytes per row. The graph is the one the device-dataset overload
 * builds from the same rows. To keep the graph in host memory as well, use the overload taking a
 * host `graph`.
 *
 * The build uses most of the host's cores, and host memory for the operand, `n_rows * dim * 2`
 * bytes (none for a half dataset under L2, which already is the operand), for the reservoirs,
 * about `n_rows * params.max_candidates * 10` bytes, and for the graph.
 *
 * Under L2 the rows are rescaled into half's range chunk by chunk as needed, unless
 * `params.dataset_max_abs` asserts the dataset's peak.
 *
 * Usage example:
 * @code{.cpp}
 *   namespace gpipnn = cuvs::neighbors::experimental::gpipnn;
 *
 *   gpipnn::index_params params;
 *   auto host_data = raft::make_host_matrix_view<const float, int64_t>(rows, n_rows, dim);
 *   auto graph     = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, params.graph_degree);
 *   gpipnn::build_graph(res, params, host_data, graph.view());
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even. Pageable memory is
 *            fine: it is staged through pinned buffers the build allocates.
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a half `dataset` in host memory.
 *
 * As the float host overload; half rows need no rescaling and are uploaded as they are.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over an int8 `dataset` in host memory.
 *
 * As the float host overload; int8 rows convert to fp16 exactly.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a uint8 `dataset` in host memory.
 *
 * As the float host overload; uint8 rows convert to fp16 exactly.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major device matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a float `dataset` in host memory, into a `graph` in
 * host memory.
 *
 * As the float host-dataset overload with a device graph, except that the graph is written
 * straight into host memory and never occupies the device, which is what lets a build's output
 * exceed device memory. The graph is identical to that overload's.
 *
 * With `max_candidates` equal to `graph_degree`, HashPrune's candidate ids are kept in `graph`
 * itself for the whole build, which saves host memory the size of the graph; its contents are
 * unspecified until the call returns.
 *
 * Usage example:
 * @code{.cpp}
 *   namespace gpipnn = cuvs::neighbors::experimental::gpipnn;
 *
 *   gpipnn::index_params params;
 *   auto host_data = raft::make_host_matrix_view<const float, int64_t>(rows, n_rows, dim);
 *   auto graph     = raft::make_host_matrix<uint32_t, int64_t>(n_rows, params.graph_degree);
 *   gpipnn::build_graph(res, params, host_data, graph.view());
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major host matrix [n_rows, params.graph_degree]; pageable memory is fine
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
                 raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a half `dataset` in host memory, into a `graph` in
 * host memory.
 *
 * As the float overload with a host graph.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major host matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
                 raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over an int8 `dataset` in host memory, into a `graph` in
 * host memory.
 *
 * As the float overload with a host graph.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major host matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                 raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @brief Build a GPiPNN proximity graph over a uint8 `dataset` in host memory, into a `graph` in
 * host memory.
 *
 * As the float overload with a host graph.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset row-major host matrix [n_rows, dim]; `dim` must be even
 * @param[out] graph row-major host matrix [n_rows, params.graph_degree]
 */
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                 raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph);

/**
 * @}
 */

}  // namespace gpipnn
}  // namespace experimental
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace graph_build_params {
// Named here, beside CAGRA's other graph-build parameter types, which are not in `experimental`.
/**
 * @brief Parameters for a GPiPNN build, spelled without the `experimental` namespace.
 * Set `cagra::index_params::graph_build_params` to this type to have CAGRA build its graph with
 * GPiPNN. The same type also parameterizes a standalone `experimental::gpipnn::build_graph`, whose
 * graph can be handed to a CAGRA index as a prebuilt graph instead.
 */
using gpipnn_params = cuvs::neighbors::experimental::gpipnn::index_params;
}  // namespace graph_build_params
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
