/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/logger.hpp>

#include <algorithm>
#include <cstdint>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * @brief Align GPiPNN parameters with the graph an index build asked for.
 *
 * `graph_degree` is overridden with the caller's degree. `max_candidates` below that degree would
 * fail GPiPNN's validation, so it is raised to the recommended 2 * graph_degree (capped at
 * `kMaxCandidates`); a value between the degree and the recommendation is kept, with a warning.
 *
 * @param[in] params GPiPNN parameters as given by the user
 * @param[in] graph_degree degree of the graph the calling index needs
 * @param[in] caller name of the calling index type, used in warnings
 * @return the reconciled parameters
 */
inline auto reconcile_index_params(index_params params, uint32_t graph_degree, const char* caller)
  -> index_params
{
  if (params.graph_degree != graph_degree) {
    RAFT_LOG_WARN(
      "Graph degree (%u) for gpipnn needs to match %s graph degree (%u), aligning gpipnn "
      "graph_degree.",
      params.graph_degree,
      caller,
      graph_degree);
    params.graph_degree = graph_degree;
  }
  // 2 * graph_degree is the recommended reservoir, but it has to stay inside the capacity
  // gpipnn can stage in shared memory, so a large degree gets the ceiling instead.
  const uint32_t recommended_candidates = std::min(2 * params.graph_degree, kMaxCandidates);
  if (params.max_candidates < params.graph_degree) {
    RAFT_LOG_WARN(
      "max_candidates (%u) for gpipnn must be at least graph_degree (%u), raising it to %u.",
      params.max_candidates,
      params.graph_degree,
      recommended_candidates);
    params.max_candidates = recommended_candidates;
  } else if (params.max_candidates < recommended_candidates) {
    // Honoured as given: a smaller reservoir is a valid speed/quality trade, just a weaker one,
    // since direct edge pruning has fewer candidates to choose diverse neighbours from.
    RAFT_LOG_WARN(
      "max_candidates (%u) for gpipnn is below the recommended %u (2 * graph_degree), which "
      "weakens edge pruning and may reduce recall.",
      params.max_candidates,
      recommended_candidates);
  }
  return params;
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
