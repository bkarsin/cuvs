/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"

#include <raft/core/error.hpp>

#include <atomic>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

class host_ball_accumulator {
 public:
  explicit host_ball_accumulator(std::size_t n_leaders) : member_chunks_(n_leaders) {}
  host_ball_accumulator(const host_ball_accumulator&) = delete;

  // Add a reference to the host ball accumulator
  // TODO(sdickman): move the logic from the accumulator to something like the workspace?
  void add_reference(std::size_t count = 1) noexcept
  {
    pending_chunks_.fetch_add(count, std::memory_order_relaxed);
  }

  [[nodiscard]] auto release() -> std::size_t
  {
    const auto previous = pending_chunks_.fetch_sub(1, std::memory_order_acq_rel);
    RAFT_EXPECTS(previous > 0, "Released more times that referenced!");
    return previous - 1;
  }

  void copy_chunk(id_t id, const id_t* data, std::size_t size)
  {
    auto& buffer = member_chunks_.at(id);
    std::vector<id_t> chunk;
    if (size != 0) { chunk.assign(data, data + size); }

    std::scoped_lock lock(buffer.mutex);
    buffer.chunks.push_back(std::move(chunk));
  }

  // Read only after all chunk writers have released their references.
  [[nodiscard]] auto member_chunks() const -> const auto&
  {
    RAFT_EXPECTS(pending_chunks_.load(std::memory_order_acquire) == 0,
                 "Cannot read member chunks while references remain");
    return member_chunks_;
  }

 private:
  struct member_buffer {
    std::mutex mutex;
    std::vector<std::vector<id_t>> chunks;
  };

  // Counts chunks awaiting finalization, independently of shared_ptr ownership.
  std::atomic<std::size_t> pending_chunks_{0};
  // One buffer per round-0 leader slot.
  std::vector<member_buffer> member_chunks_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
