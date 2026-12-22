/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "hash_prune.cuh"
#include "partition.cuh"
#include "segmented_topk.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/kernel_launch.hpp>

#include <thrust/fill.h>
#include <thrust/sequence.h>

#include <cstdlib>
#include <limits>
#include <string_view>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * Sparsifies one accumulator row into a graph row using the alpha-occlusion rule.
 *
 * The rule is the alpha-RNG test of the reference implementation: candidate q is dropped once some
 * already-accepted neighbour p* satisfies d(owner, q) > cur_alpha * d(p*, q). Both distances are
 * *squared* L2 and `alpha` is applied unscaled (per the paper, scaling the true alpha to ~1.095).
 *
 * The distinguishing property of DirectEdgePrune (GPiPNN Sec 5.4) is that it recomputes no
 * distances: a candidate can only be occluded by an accepted neighbour that already lists it in
 * its own reservoir. Missing witnesses do not occlude, so the graph is potentially denser than a
 * true RobustPrune would give.
 *
 * Rather than rescan an accepted neighbour's row per candidate, each acceptance does one parallel
 * pass over that row and probes a shared hash table of this row's candidates, turning the cost
 * per row from cubic in the reservoir size into linear. Both knobs on that scan are parameters
 * rather than derived here:
 *
 *   `slots` must be a power of two so the wrap is a mask rather than a division on the dependency
 *   chain between the id load and the probe. Ids are unique, so the slot count changes only the
 *   probe chain length, never what a lookup returns; that is what lets the host size it for
 *   occupancy.
 *
 *   `row_order`, when given, is the order blocks take rows in. Taking rows in leaf order rather
 *   than id order shrinks the set of accumulator rows the resident blocks touch, since a row's
 *   accepted neighbours are its own near neighbours. Every row is still handled by exactly one
 *   block writing only its own graph row, so the permutation cannot change the graph.
 *
 * The reservoir arrays may live in device memory or in pinned host memory, and may hold either
 * every row or only a staged subset:
 *
 *   `row_slot`, when given, maps a point id to the row of `acc_ids` / `acc_dists` holding its
 *   reservoir, for both the owner and every witness. It must cover the owner of every launched
 *   row and the first `max_witnesses` candidates of those owners, the only ones that can be
 *   scanned. `acc_counts` is indexed the same way, by row, so a staged subset carries its own
 *   counts and nothing here is sized by the dataset but `row_slot` itself.
 *
 *   `n_launch_rows` is the grid size, `n_rows` the size of the whole dataset, which is what the
 *   ring filler wraps over. With `graph_by_block` the output row is `blockIdx.x` instead of the
 *   owner id, so a batch can write into a buffer of its own.
 *
 *   `max_witnesses` limits witnesses to the candidates nearest the owner: an accepted candidate's
 *   reservoir is scanned only if it sits among the first `max_witnesses` of the row, and
 *   acceptances past that point add no occlusion. See `index_params::max_witnesses`.
 *
 * The graph row is assembled in shared memory and written once, coalesced, at the end: over a
 * zero-copy mapping a store per accepted id would cost a PCIe transaction each.
 *
 * `stats`, when given, accumulates {witness scans, witness entries read, own entries read}.
 */
RAFT_KERNEL direct_edge_prune_kernel(const id_t* __restrict__ acc_ids,
                                     const float* __restrict__ acc_dists,
                                     const uint32_t* __restrict__ acc_counts,
                                     const int32_t* __restrict__ row_slot,
                                     const id_t* __restrict__ row_order,
                                     int64_t n_launch_rows,
                                     int64_t n_rows,
                                     int64_t l_max,
                                     int32_t slots,
                                     int64_t degree,
                                     float alpha,
                                     int32_t max_witnesses,
                                     bool graph_by_block,
                                     id_t* __restrict__ graph,
                                     unsigned long long* __restrict__ stats)
{
  if (blockIdx.x >= static_cast<uint64_t>(n_launch_rows)) { return; }
  const int64_t p        = row_order == nullptr ? static_cast<int64_t>(blockIdx.x)
                                                : static_cast<int64_t>(row_order[blockIdx.x]);
  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr     = static_cast<int32_t>(blockDim.x);
  const int64_t own_row  = row_slot == nullptr ? p : static_cast<int64_t>(row_slot[p]);
  const int64_t out_base = (graph_by_block ? static_cast<int64_t>(blockIdx.x) : p) * degree;

  const int32_t c = static_cast<int32_t>(acc_counts[own_row]);
  // A power of two, so `& slot_mask` is `% slots`. `direct_edge_prune` guarantees it.
  const uint32_t slot_mask = static_cast<uint32_t>(slots) - 1u;

  // The byte-wide array goes last so every 4-byte array stays naturally aligned.
  extern __shared__ char de_smem[];
  id_t* cand_ids     = reinterpret_cast<id_t*>(de_smem);
  float* cand_dists  = reinterpret_cast<float*>(cand_ids + l_max);
  float* occ         = reinterpret_cast<float*>(cand_dists + l_max);
  id_t* table_id     = reinterpret_cast<id_t*>(occ + l_max);
  int32_t* table_idx = reinterpret_cast<int32_t*>(table_id + slots);
  id_t* out_ids      = reinterpret_cast<id_t*>(table_idx + slots);
  uint8_t* accepted  = reinterpret_cast<uint8_t*>(out_ids + degree);

  for (int32_t i = tid; i < c; i += nthr) {
    cand_ids[i]   = acc_ids[own_row * l_max + i];
    cand_dists[i] = acc_dists[own_row * l_max + i];
    occ[i]        = 0.0f;
    accepted[i]   = 0;
  }
  for (int32_t i = tid; i < slots; i += nthr) {
    table_id[i] = kInvalidId;
  }
  __syncthreads();

  // Open-addressed map from candidate id to its position in this row. Ids are unique because
  // HashPrune already deduplicated them, so no slot is ever contested by the same key.
  for (int32_t i = tid; i < c; i += nthr) {
    const id_t key = cand_ids[i];
    int32_t slot   = static_cast<int32_t>((key * 2654435761u) & slot_mask);
    while (atomicCAS(&table_id[slot], kInvalidId, key) != kInvalidId) {
      slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
    }
    table_idx[slot] = i;
  }

  __shared__ int32_t n_accepted;
  if (tid == 0) { n_accepted = 0; }
  __syncthreads();

  // Every thread takes the same path through the loops below, so these stay block-uniform.
  int32_t n_scanned        = 0;
  uint64_t witness_entries = 0;

  // The ramp: strictest threshold first, so the diverse edges get their slots before the
  // near-duplicates do, growing by this factor between rounds.
  constexpr float kAlphaRampStep = 1.2f;
  for (float cur_alpha = 1.0f; cur_alpha <= alpha && n_accepted < degree;
       cur_alpha *= kAlphaRampStep) {
    for (int32_t i = 0; i < c && n_accepted < degree; i++) {
      // Occluded at this threshold, or already accepted in an earlier round.
      if (occ[i] > cur_alpha) { continue; }
      const id_t p_star = cand_ids[i];
      if (tid == 0) {
        out_ids[n_accepted] = p_star;
        n_accepted++;
        accepted[i] = 1;
      }
      __syncthreads();
      if (n_accepted >= degree) { break; }

      // Everything p* witnesses that this row also holds and has not yet reached is a
      // candidate for occlusion.
      const bool scan        = i < max_witnesses;
      const int64_t star_row = !scan || row_slot == nullptr
                                 ? static_cast<int64_t>(p_star)
                                 : static_cast<int64_t>(row_slot[p_star]);
      const int32_t c_star   = scan ? static_cast<int32_t>(acc_counts[star_row]) : 0;
      n_scanned += scan ? 1 : 0;
      witness_entries += static_cast<uint64_t>(c_star);
      for (int32_t j = tid; j < c_star; j += nthr) {
        const id_t q         = acc_ids[star_row * l_max + j];
        const float d_star_q = acc_dists[star_row * l_max + j];
        int32_t slot         = static_cast<int32_t>((q * 2654435761u) & slot_mask);
        int32_t probes       = 0;
        while (probes < slots && table_id[slot] != kInvalidId) {
          if (table_id[slot] == q) {
            const int32_t li = table_idx[slot];
            // Only candidates not yet reached can still be occluded. p*'s row holds each id
            // once, so no two threads reach the same `li` and the maximum needs no atomic.
            if (li > i && occ[li] <= alpha) {
              // Occlusion factor of q seen from the owner: d(owner, q) / d(p*, q).
              const float f = d_star_q == 0.0f ? kMaskedScore : cand_dists[li] / d_star_q;
              occ[li]       = fmaxf(occ[li], f);
            }
            break;
          }
          slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
          probes++;
        }
      }
      // Bars re-acceptance by a later ramp round without disturbing the witnessed factors.
      if (tid == 0) { occ[i] = kMaskedScore; }
      __syncthreads();
    }
  }

  // Fill under-full accepted lists with previously occluded candidates in ascending order.
  if (tid == 0) {
    for (int32_t i = 0; i < c && n_accepted < degree; i++) {
      if (accepted[i] != 0) { continue; }
      out_ids[n_accepted] = cand_ids[i];
      n_accepted++;
    }

    auto row_holds = [&](id_t key) {
      int32_t slot   = static_cast<int32_t>((key * 2654435761u) & slot_mask);
      int32_t probes = 0;
      while (probes < slots && table_id[slot] != kInvalidId) {
        if (table_id[slot] == key) { return true; }
        slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
        probes++;
      }
      return false;
    };

    // CAGRA requires every slot to hold a valid id, so whatever is still empty gets a
    // deterministic ring entry. The loop above exhausts the reservoir, so reaching here means
    // the row held fewer than `degree` candidates and the ids to avoid are exactly those
    // candidates plus `p` itself. Walking the ring past them keeps each filler distinct from
    // the edges already written, and from the earlier fillers because the offset only grows.
    int64_t offset = 1;
    for (int32_t i = n_accepted; i < degree; i++) {
      while (offset < n_rows && row_holds(static_cast<id_t>((p + offset) % n_rows))) {
        offset++;
      }
      // `n_rows > degree` leaves more free ids than slots to fill, so the ring cannot run out.
      // The clamp only keeps a wrap onto `p` from turning a future invariant change into a
      // self-loop.
      if (offset >= n_rows) { offset = n_rows - 1; }
      out_ids[i] = static_cast<id_t>((p + offset) % n_rows);
      offset++;
    }

    if (stats != nullptr) {
      atomicAdd(&stats[0], static_cast<unsigned long long>(n_scanned));
      atomicAdd(&stats[1], static_cast<unsigned long long>(witness_entries));
      atomicAdd(&stats[2], static_cast<unsigned long long>(c));
    }
  }
  __syncthreads();
  for (int64_t i = tid; i < degree; i += nthr) {
    graph[out_base + i] = out_ids[i];
  }
}

/** Lowest-numbered leaf each point belongs to, one block per leaf. */
RAFT_KERNEL first_leaf_kernel(const id_t* __restrict__ members,
                              const int64_t* __restrict__ offsets,
                              int64_t n_leaves,
                              uint32_t* __restrict__ label)
{
  const int64_t leaf = blockIdx.x;
  if (leaf >= n_leaves) { return; }
  const int64_t end = offsets[leaf + 1];
  for (int64_t i = offsets[leaf] + threadIdx.x; i < end; i += blockDim.x) {
    atomicMin(&label[members[i]], static_cast<uint32_t>(leaf));
  }
}

/**
 * Order in which `direct_edge_prune`'s blocks should take rows, grouped by leaf.
 *
 * `direct_edge_prune` gathers `acc_ids[p_star * l_max + j]` for each accepted neighbour. In id
 * order the resident blocks touch rows spread over the whole array and almost nothing hits L2.
 * Points sharing a leaf are near each other, and a point's accepted neighbours are near it, so
 * under this order concurrent blocks gather from overlapping rows.
 *
 * A point belongs to `fanout_level0 * fanout_level1` leaves; the lowest-numbered one groups it
 * with its neighbours and needs no tie-breaking.
 *
 * Must be called while the partition is still alive, i.e. before `leaves.members` is released.
 */
inline auto build_prune_order(raft::resources const& res, const runs& leaves, int64_t n_rows)
  -> rmm::device_uvector<id_t>
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<id_t> order(n_rows, stream);
  const int64_t n_leaves = leaves.count();
  if (n_leaves <= 0) {
    order.resize(0, stream);
    return order;
  }

  // Points with no leaf keep `n_leaves` and so sort last, which also caps the key width.
  const auto unlabelled = static_cast<uint32_t>(n_leaves);
  const int end_bit     = key_bits(n_leaves);

  rmm::device_uvector<uint32_t> label(n_rows, stream);
  rmm::device_uvector<id_t> ids(n_rows, stream);
  raft::matrix::fill(
    res, raft::make_device_vector_view<uint32_t, int64_t>(label.data(), n_rows), unlabelled);
  raft::linalg::map_offset(
    res, raft::make_device_vector_view<id_t, int64_t>(ids.data(), n_rows), raft::cast_op<id_t>{});
  raft::launch_kernel(res,
                      n_leaves,
                      256,
                      first_leaf_kernel,
                      leaves.members.data(),
                      leaves.offsets.data(),
                      n_leaves,
                      label.data());

  rmm::device_uvector<uint32_t> label_out(n_rows, stream);
  radix_sort_pairs(
    stream, label.data(), label_out.data(), ids.data(), order.data(), n_rows, end_bit);
  return order;
}

/** Threads per block of `direct_edge_prune_kernel`. */
inline constexpr int kPruneBlockThreads = 128;

/** Map size and dynamic shared memory of one `direct_edge_prune_kernel` launch. */
struct prune_launch_config {
  int32_t slots;
  size_t smem;
};

/**
 * Sizes `direct_edge_prune_kernel`'s candidate-position map.
 *
 * The slot count affects only the probe chain length, not the result, but it must be a power of
 * two so the kernel can wrap with a mask instead of a division. A looser-loaded map is faster
 * until the extra shared memory costs occupancy, so the larger of the two candidate sizes is
 * taken only when the occupancy calculator agrees and it fits the default dynamic limit.
 */
inline auto direct_edge_prune_config(int64_t l_max, int64_t degree) -> prune_launch_config
{
  constexpr size_t kDefaultSmemLimit = size_t{48} << 10;
  const auto smem_for                = [l_max, degree](int64_t slots) {
    const size_t per_candidate = sizeof(id_t) + 2 * sizeof(float) + sizeof(uint8_t);
    return static_cast<size_t>(l_max) * per_candidate +
           static_cast<size_t>(slots) * (sizeof(id_t) + sizeof(int32_t)) +
           static_cast<size_t>(degree) * sizeof(id_t);
  };
  int64_t small = 1;
  while (small < 2 * l_max) {
    small <<= 1;
  }
  const int64_t large = 2 * small;
  int b_small = 0, b_large = 0;
  RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &b_small, direct_edge_prune_kernel, kPruneBlockThreads, smem_for(small)));
  if (smem_for(large) <= kDefaultSmemLimit) {
    RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &b_large, direct_edge_prune_kernel, kPruneBlockThreads, smem_for(large)));
  }
  const int64_t slots = b_large > 0 && b_large >= b_small ? large : small;
  return {static_cast<int32_t>(slots), smem_for(slots)};
}

/** `index_params::max_witnesses` as the kernel reads it, where 0 means no limit. */
inline auto kernel_max_witnesses(const index_params& params) -> int32_t
{
  constexpr auto kNoLimit = std::numeric_limits<int32_t>::max();
  return params.max_witnesses == 0 || params.max_witnesses > static_cast<uint32_t>(kNoLimit)
           ? kNoLimit
           : static_cast<int32_t>(params.max_witnesses);
}

/**
 * Whether DirectEdgePrune has nothing to do, and each row's nearest `graph_degree` reservoir
 * entries are its edges: when the reservoirs hold no more than the graph does, or with
 * GPIPNN_SKIP_OCCLUSION=1 in the environment, which measures what the prune contributes.
 */
inline auto prune_skipped(const index_params& params) -> bool
{
  static const bool skip_env = [] {
    const char* v = std::getenv("GPIPNN_SKIP_OCCLUSION");
    return v != nullptr && std::string_view(v) == "1";
  }();
  return skip_env || params.max_candidates == params.graph_degree;
}

/**
 * `index_params::alpha` as the kernel reads it: 0 when `prune_skipped`, below the ramp's first
 * threshold, so nothing is accepted by the occlusion rule and the fill keeps each row's nearest
 * `degree` reservoir entries in distance order.
 */
inline auto kernel_alpha(const index_params& params) -> float
{
  return prune_skipped(params) ? 0.0f : params.alpha;
}

/**
 * Everything one `direct_edge_prune_kernel` launch reads and writes. The reservoir arrays and the
 * graph may be device or pinned host pointers; see the kernel for the meaning of each field.
 */
struct prune_launch_args {
  const id_t* ids;
  const float* dists;
  const uint32_t* counts;
  const int32_t* row_slot;
  const id_t* row_order;
  int64_t n_launch_rows;
  int64_t n_rows;
  int64_t l_max;
  int64_t degree;
  bool graph_by_block;
  id_t* graph;
  unsigned long long* stats;
};

/** Launches `direct_edge_prune_kernel` on `stream`. */
inline void launch_direct_edge_prune(cudaStream_t stream,
                                     const prune_launch_config& config,
                                     const prune_launch_args& a,
                                     const index_params& params)
{
  if (a.n_launch_rows <= 0) { return; }
  raft::launch_kernel({stream, config.smem},
                      a.n_launch_rows,
                      kPruneBlockThreads,
                      direct_edge_prune_kernel,
                      a.ids,
                      a.dists,
                      a.counts,
                      a.row_slot,
                      a.row_order,
                      a.n_launch_rows,
                      a.n_rows,
                      a.l_max,
                      config.slots,
                      a.degree,
                      kernel_alpha(params),
                      kernel_max_witnesses(params),
                      a.graph_by_block,
                      a.graph,
                      a.stats);
}

/** Prunes every row of a device-resident accumulator into a device graph. */
inline void direct_edge_prune(raft::resources const& res,
                              const accumulator& acc,
                              const index_params& params,
                              raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                              const id_t* row_order = nullptr)
{
  const int64_t n_rows = graph.extent(0);
  const int64_t degree = graph.extent(1);
  const auto config    = direct_edge_prune_config(acc.l_max, degree);
  raft::launch_kernel({res, config.smem},
                      n_rows,
                      kPruneBlockThreads,
                      direct_edge_prune_kernel,
                      acc.ids.data(),
                      acc.dists.data(),
                      acc.counts.data(),
                      static_cast<const int32_t*>(nullptr),
                      row_order,
                      n_rows,
                      n_rows,
                      acc.l_max,
                      config.slots,
                      degree,
                      kernel_alpha(params),
                      kernel_max_witnesses(params),
                      false,
                      graph.data_handle(),
                      static_cast<unsigned long long*>(nullptr));
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
