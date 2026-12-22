/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cublaslt_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::detail {

/**
 * One out-of-core worker's private execution context: a stream, the handles behind it, and a
 * device memory pool capped at the worker's share of the budget.
 *
 * A worker runs its batches one after another, each start to finish on its own stream, so a
 * synchronization inside stage code stalls only this worker while the others keep the copy
 * engines and SMs busy. Overlap comes from running two or three workers, not from ordering steps
 * across streams. Nothing here is shared, so nothing needs a lock; the buffers a stage stages
 * through are owned by the stage and indexed by worker.
 *
 * The pool is allocated once, at its cap, so a batch that would exceed the worker's share fails
 * rather than growing into another worker's, and freeing never reaches `cudaFree`, which would
 * synchronize the whole device. A `device_bytes` of 0 skips the pool and allocates from the
 * current device resource instead, which is what exposes that synchronization when measuring.
 *
 * The worker's resources are a copy of the caller's, so it inherits the caller's memory
 * resources and dry-run flag: under `raft::util::dry_run_execute` its pool and its pinned buffers
 * are allocated through the counting resources and nothing it would run on the device does.
 * Only what is bound to a stream or unsafe to share between threads is its own: the stream, the
 * cuBLAS and cuBLASLt handles and thrust policy on it, and the map of custom resources, which
 * holds raft's matmul plan cache. A stage that needs another per-stream handle has to give each
 * worker its own here as well.
 */
class ooc_worker {
 public:
  ooc_worker(raft::resources const& parent, int64_t device_bytes, int host_threads)
    : res_(parent), host_threads_(std::max(1, host_threads))
  {
    if (device_bytes > 0) {
      pool_.emplace(rmm::mr::get_current_device_resource_ref(),
                    round_up(device_bytes),
                    std::optional<std::size_t>{round_up(device_bytes)});
    }
    RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    const cuda::stream_ref stream{stream_};
    raft::resource::set_cuda_stream(res_, stream);
    res_.add_resource_factory(std::make_shared<raft::resource::cublas_resource_factory>(stream));
    res_.add_resource_factory(std::make_shared<raft::resource::cublaslt_resource_factory>());
    res_.add_resource_factory(
      std::make_shared<raft::resource::thrust_policy_resource_factory>(stream));
    res_.add_resource_factory(std::make_shared<raft::resource::custom_resource_factory>());
  }

  /** Whether the caller asked for a dry run, in which case nothing may execute. */
  [[nodiscard]] auto dry_run() const -> bool { return raft::resource::get_dry_run_flag(res_); }
  ~ooc_worker()
  {
    RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(stream_));
    RAFT_CUDA_TRY_NO_THROW(cudaStreamDestroy(stream_));
  }
  ooc_worker(const ooc_worker&)                    = delete;
  auto operator=(const ooc_worker&) -> ooc_worker& = delete;

  [[nodiscard]] auto res() -> raft::resources& { return res_; }
  [[nodiscard]] auto stream() const -> cudaStream_t { return stream_; }
  [[nodiscard]] auto mr() -> rmm::device_async_resource_ref
  {
    return pool_.has_value() ? rmm::device_async_resource_ref{*pool_}
                             : rmm::mr::get_current_device_resource_ref();
  }
  /** Threads this worker's host-side loops may use, its share of the cores. */
  [[nodiscard]] auto host_threads() const -> int { return host_threads_; }

 private:
  static auto round_up(int64_t bytes) -> std::size_t
  {
    constexpr std::size_t kAlign = 256;
    return (static_cast<std::size_t>(std::max<int64_t>(bytes, 1)) + kAlign - 1) / kAlign * kAlign;
  }

  raft::resources res_;
  cudaStream_t stream_{};
  std::optional<rmm::mr::pool_memory_resource> pool_;
  int host_threads_;
};

/**
 * `n_workers` workers on `res`'s device and memory resources, splitting `device_bytes` and the
 * machine's cores evenly between them. A `device_bytes` of 0 gives every worker the current
 * device resource instead of a pool.
 */
inline auto make_ooc_workers(raft::resources const& res, int64_t n_workers, int64_t device_bytes)
  -> std::vector<std::unique_ptr<ooc_worker>>
{
  n_workers         = std::max<int64_t>(1, n_workers);
  const int cores   = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int threads = std::max(1, cores / static_cast<int>(n_workers));
  std::vector<std::unique_ptr<ooc_worker>> workers;
  for (int64_t w = 0; w < n_workers; w++) {
    workers.push_back(std::make_unique<ooc_worker>(res, device_bytes / n_workers, threads));
  }
  return workers;
}

/**
 * Lets workers take turns on the device for one phase of their batches, while every other phase
 * still overlaps freely.
 *
 * Kernels sized to the L2 cache, like `segmented_topk`'s GEMMs, evict each other's working sets
 * when two workers run them at once; taking turns keeps one on the device at a time, the way a
 * single compute stream would. Disabled, every `take` is a no-op and workers run freely, which is
 * faster when a phase is too short to fill the device on its own.
 */
class device_turns {
 public:
  explicit device_turns(bool enabled) : enabled_(enabled) {}

  /** Waits until `ready` (the phase's inputs) has completed, then takes the turn. */
  [[nodiscard]] auto take(cudaEvent_t ready) -> std::unique_lock<std::mutex>
  {
    if (!enabled_) { return {}; }
    RAFT_CUDA_TRY(cudaEventSynchronize(ready));
    return std::unique_lock<std::mutex>(mutex_);
  }

  /** Waits until `done` (the phase's last kernel) has completed, then hands the turn on. */
  static void give(std::unique_lock<std::mutex>& turn, cudaEvent_t done)
  {
    if (!turn.owns_lock()) { return; }
    RAFT_CUDA_TRY(cudaEventSynchronize(done));
    turn.unlock();
  }

 private:
  bool enabled_;
  std::mutex mutex_;
};

/**
 * Runs `fn(worker, worker_index, item)` for every item in `[0, n_items)`, each worker taking the
 * next unclaimed item until none are left.
 *
 * Items finish in any order and on any worker, so `fn` must write only what its item owns. The
 * first exception any worker throws stops the others from claiming more items and is rethrown here
 * once every worker has stopped.
 */
template <typename Fn>
void run_on_workers(std::vector<std::unique_ptr<ooc_worker>>& workers, int64_t n_items, Fn&& fn)
{
  std::atomic<int64_t> next{0};
  std::atomic<bool> failed{false};
  std::vector<std::exception_ptr> errors(workers.size());
  std::vector<std::thread> threads;
  threads.reserve(workers.size());
  for (size_t t = 0; t < workers.size(); t++) {
    threads.emplace_back([&, t] {
      try {
        for (int64_t item = next++; item < n_items && !failed.load(); item = next++) {
          fn(*workers[t], static_cast<int64_t>(t), item);
        }
      } catch (...) {
        errors[t] = std::current_exception();
        failed    = true;
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  for (auto& e : errors) {
    if (e) { std::rethrow_exception(e); }
  }
}

}  // namespace cuvs::neighbors::experimental::gpipnn::detail
