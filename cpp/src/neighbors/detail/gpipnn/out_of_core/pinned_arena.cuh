/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/** Every buffer carved from a pinned block starts on this boundary. */
inline constexpr int64_t kPinnedAlign = 256;

inline constexpr auto pinned_align_up(int64_t bytes) -> int64_t
{
  return (bytes + kPinnedAlign - 1) / kPinnedAlign * kPinnedAlign;
}

/**
 * One pinned host block, pinned on a background thread from construction, so the seconds that
 * pinning gigabytes takes overlap whatever the caller does before it first needs the block.
 *
 * Stages that never hold their staging at the same time carve their buffers from the same block
 * in turn (see `pinned_cursor`), so a build pins once, for its largest stage, rather than once per
 * stage.
 */
class pinned_arena {
 public:
  explicit pinned_arena(int64_t bytes) : bytes_(pinned_align_up(bytes))
  {
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));
    pinning_ = std::async(std::launch::async, [this, device] {
      RAFT_CUDA_TRY(cudaSetDevice(device));
      void* p = nullptr;
      RAFT_CUDA_TRY(cudaHostAlloc(&p, static_cast<size_t>(bytes_), cudaHostAllocDefault));
      base_ = static_cast<std::byte*>(p);
    });
  }
  pinned_arena(const pinned_arena&)                    = delete;
  auto operator=(const pinned_arena&) -> pinned_arena& = delete;
  ~pinned_arena()
  {
    if (pinning_.valid()) {
      try {
        pinning_.get();
      } catch (...) {
      }
    }
    if (base_ != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaFreeHost(base_)); }
  }

  /** The block, once pinned; rethrows a failure to pin. */
  [[nodiscard]] auto data() -> std::byte*
  {
    if (pinning_.valid()) {
      const auto t0 = std::chrono::steady_clock::now();
      pinning_.get();
      wait_ms_ +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return base_;
  }
  [[nodiscard]] auto size() const -> int64_t { return bytes_; }
  /** How long `data` blocked waiting for the pinning to finish. */
  [[nodiscard]] auto wait_ms() const -> double { return wait_ms_; }

 private:
  int64_t bytes_;
  std::byte* base_ = nullptr;
  std::future<void> pinning_;
  double wait_ms_ = 0.0;
};

/** Carves aligned, typed buffers off the front of a pinned block. */
class pinned_cursor {
 public:
  pinned_cursor(std::byte* base, int64_t bytes) : next_(base), left_(bytes) {}

  template <typename T>
  auto take(int64_t n) -> T*
  {
    const int64_t want = pinned_align_up(n * static_cast<int64_t>(sizeof(T)));
    RAFT_EXPECTS(want <= left_, "gpipnn: pinned staging block too small for this stage");
    auto* p = reinterpret_cast<T*>(next_);
    next_ += want;
    left_ -= want;
    return p;
  }

 private:
  std::byte* next_;
  int64_t left_;
};

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
