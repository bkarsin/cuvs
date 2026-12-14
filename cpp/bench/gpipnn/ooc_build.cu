/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Large-scale graph builds from a host-resident dataset: out-of-core GPiPNN, CAGRA-ACE and CAGRA
 * IVF-PQ, built from the same fp16 rows, each reporting its build time, peak device memory and
 * peak host memory, and writing its graph for an external searcher.
 *
 * Nothing is searched here: at 100M+ rows the dataset does not fit the device, so recall is meant
 * to be measured by a CPU searcher (for example DiskANN) over the written graph. builder=gt writes
 * that searcher's exact ground truth, and check= gives a searcher-free sanity check of a graph.
 *
 * Build: BUILD_DIR=<cuvs build dir> ARCH=<sm arch> cpp/bench/gpipnn/build_sift_bench.sh ooc_build
 * Usage: gpipnn_ooc_build base=<path> builder=gpipnn|ace|ivfpq|gt [key=value ...]
 *
 *   base=<path>       row-major vectors with an 8-byte header (uint32 rows, uint32 dim): .fbin is
 *                     fp32, .f16bin / .hbin fp16; or set dtype=f32|f16. fp32 rows are converted to
 *                     fp16 on load, so every builder sees the same fp16 rows
 *   rows=<n>          use only the first n rows (default all)
 *   builder=<name>    gpipnn (default), ace, ivfpq, or gt: no build, only exact ground truth for
 *                     queries=<path> (.fbin or .f16bin) written to gt_out=<path> in the Big-ANN
 *                     layout (int32 queries, k; int32 ids; float distances), gt_k=<k> (default
 *                     100), the base streamed from its file in fp32 through the device
 *   metric=l2|cosine  (default l2)
 *   degree=<n>        output graph degree (default 64)
 *   out=<path>        graph output path stem (default: none written)
 *   format=<list>     any of ibin,diskann (default ibin). ibin: <out>.graph.ibin, int32 rows,
 *                     int32 degree, then uint32 ids. diskann: <out>.diskann.index in the DiskANN
 *                     in-memory layout the Rust diskann-benchmark loads ("index-source": "Load",
 *                     load_path <out>.diskann.index), with the medoid appended as one frozen
 *                     point, plus <out>.diskann.index.build.json
 *   data=<path>       with format=diskann: the shared fp32 data file the loader reads (the base
 *                     rows plus the frozen point, header n + 1), reused if it and <path>.medoid
 *                     exist, else written; <out>.diskann.index.data links to it
 *   devcap_gib=<x>    leave only x GiB of device memory free to the build (default: all)
 *   threads=<n>       host threads for loading and the entry point (default: all)
 *   check=<n>         after the build, report the k-NN recall of the graph lists of n sampled rows
 *                     against exact neighbors (default 0 = off); check_k=<k> (default 10)
 *
 * GPiPNN (index_params fields): mc, fanout=<a>x<b>, leafk, leaf, minleaf, hb, witness,
 *   maxleaders, alpha, seed
 * ACE: ace_parts (0 = auto), ace_ef (default 120), ace_disk=0|1, ace_dir=<path>,
 *   interdeg (default 2 x degree). In disk mode, forced or chosen by ACE when host memory is
 *   short, the graph is read back from ace_dir and ACE's scratch files there are deleted
 * IVF-PQ: interdeg (default 2 x degree)
 */

#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"

#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_fp16.h>
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace gp     = cuvs::neighbors::experimental::gpipnn;
using clock_type = std::chrono::steady_clock;

auto seconds_since(clock_type::time_point t0) -> double
{
  return std::chrono::duration<double>(clock_type::now() - t0).count();
}

/** A field of /proc/self/status, in KiB. */
auto proc_status_kib(const char* key) -> int64_t
{
  std::ifstream f("/proc/self/status");
  std::string line;
  const std::string want = std::string(key) + ":";
  while (std::getline(f, line)) {
    if (line.rfind(want, 0) == 0) { return std::stoll(line.substr(want.size())); }
  }
  return -1;
}

/** Resets the process's peak resident set size to its current size (Linux 4.0+). */
void reset_peak_rss()
{
  std::ofstream f("/proc/self/clear_refs");
  f << "5";
}

auto gib(double bytes) -> double { return bytes / (1024.0 * 1024.0 * 1024.0); }

/** Samples free device memory for the lifetime of the object. */
class device_poller {
 public:
  device_poller()
  {
    size_t f = 0, t = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&f, &t));
    baseline_ = f;
    min_free_ = f;
    worker_   = std::thread([this] {
      while (!stop_.load()) {
        size_t a = 0, b = 0;
        if (cudaMemGetInfo(&a, &b) == cudaSuccess) {
          size_t prev = min_free_.load();
          while (a < prev && !min_free_.compare_exchange_weak(prev, a)) {}
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
  }
  ~device_poller()
  {
    stop_.store(true);
    worker_.join();
  }
  [[nodiscard]] auto peak_added_gib() const -> double
  {
    const size_t lo = min_free_.load();
    return lo >= baseline_ ? 0.0 : gib(static_cast<double>(baseline_ - lo));
  }

 private:
  size_t baseline_ = 0;
  std::atomic<size_t> min_free_{0};
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

/** Occupies all but `free_gib` of free device memory for the lifetime of the object. */
class device_ballast {
 public:
  explicit device_ballast(double free_gib)
  {
    if (free_gib <= 0.0) { return; }
    size_t f = 0, t = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&f, &t));
    const auto keep = static_cast<size_t>(free_gib * 1024.0 * 1024.0 * 1024.0);
    if (f > keep) { RAFT_CUDA_TRY(cudaMalloc(&ptr_, f - keep)); }
  }
  ~device_ballast()
  {
    if (ptr_ != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaFree(ptr_)); }
  }

 private:
  void* ptr_ = nullptr;
};

/** Reads `bytes` at `offset` of `path` into `out`, `n_threads` ranges at once. */
void pread_all(const std::string& path, int64_t offset, int64_t bytes, void* out, int n_threads)
{
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) { throw std::runtime_error("cannot open " + path); }
  std::atomic<bool> failed{false};
#pragma omp parallel num_threads(n_threads)
  {
    const int t      = omp_get_thread_num();
    const int nt     = omp_get_num_threads();
    int64_t off      = bytes * t / nt;
    const int64_t hi = bytes * (t + 1) / nt;
    auto* dst        = static_cast<char*>(out);
    while (off < hi && !failed.load()) {
      const auto n = ::pread(
        fd, dst + off, static_cast<size_t>(std::min<int64_t>(hi - off, 1 << 30)), offset + off);
      if (n <= 0) {
        failed.store(true);
        break;
      }
      off += n;
    }
  }
  ::close(fd);
  if (failed.load()) { throw std::runtime_error("short read from " + path); }
}

/**
 * Base rows as fp32 a slab at a time, from an fp32 or fp16 file (so results match readers of the
 * original file) or from fp16 rows in memory.
 */
struct row_source {
  enum class kind { file_f32, file_f16, mem_f16 };
  kind k;
  std::string path;
  const half* mem;
  int64_t dim;
  int n_threads;

  void read(int64_t lo, int64_t n, float* out) const
  {
    if (k == kind::file_f32) {
      pread_all(path, 8 + lo * dim * 4, n * dim * 4, out, n_threads);
      return;
    }
    std::vector<half> tmp;
    const half* src = mem + lo * dim;
    if (k == kind::file_f16) {
      tmp.resize(static_cast<size_t>(n) * dim);
      pread_all(path, 8 + lo * dim * 2, n * dim * 2, tmp.data(), n_threads);
      src = tmp.data();
    }
#pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < n * dim; i++) {
      out[i] = __half2float(src[i]);
    }
  }
};

constexpr int64_t kSlabRows = 1 << 20;

auto is_f16_file(const std::string& path, const std::string& dtype) -> bool
{
  return dtype == "f16" ||
         (dtype.empty() && (path.ends_with(".f16bin") || path.ends_with(".hbin")));
}

/** The (rows, dim) header of a .fbin-style file, rows capped at `row_limit` when positive. */
void read_header(const std::string& path, int64_t row_limit, int64_t& n_rows, int64_t& dim)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  uint32_t header[2] = {0, 0};
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  n_rows = header[0];
  dim    = header[1];
  if (row_limit > 0 && row_limit < n_rows) { n_rows = row_limit; }
}

/** The base as fp16 rows in host memory; fp32 files are converted a slab at a time. */
auto load_base(const std::string& path, bool f16, int64_t n_rows, int64_t dim, int n_threads)
  -> std::vector<half>
{
  std::vector<half> data(static_cast<size_t>(n_rows) * dim);
  if (f16) {
    pread_all(path, 8, n_rows * dim * 2, data.data(), n_threads);
    return data;
  }
  const row_source src{row_source::kind::file_f32, path, nullptr, dim, n_threads};
  std::vector<float> slab(static_cast<size_t>(std::min(n_rows, kSlabRows)) * dim);
  for (int64_t lo = 0; lo < n_rows; lo += kSlabRows) {
    const int64_t n = std::min(kSlabRows, n_rows - lo);
    src.read(lo, n, slab.data());
#pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t i = 0; i < n * dim; i++) {
      data[lo * dim + i] = __float2half(slab[i]);
    }
  }
  return data;
}

using neighbor_list = std::vector<std::pair<float, int64_t>>;

/**
 * Exact k nearest base rows of each fp32 query, the base streamed through the device in slabs;
 * `exclude[i]`, when given, is a row id never reported for query i. Ties go to the lower id.
 */
auto streaming_knn(raft::resources const& res,
                   const row_source& src,
                   int64_t n_rows,
                   const std::vector<float>& queries,
                   int64_t k,
                   cuvs::distance::DistanceType metric,
                   const std::vector<int64_t>* exclude = nullptr) -> std::vector<neighbor_list>
{
  namespace bf         = cuvs::neighbors::brute_force;
  const int64_t dim    = src.dim;
  const int64_t n_q    = static_cast<int64_t>(queries.size()) / dim;
  const int64_t kk     = k + (exclude != nullptr ? 1 : 0);
  const int64_t slab_n = std::max<int64_t>(kk, std::min<int64_t>(n_rows, int64_t{1} << 21));
  auto stream          = raft::resource::get_cuda_stream(res);
  auto d_queries       = raft::make_device_matrix<float, int64_t>(res, n_q, dim);
  auto d_slab          = raft::make_device_matrix<float, int64_t>(res, slab_n, dim);
  auto d_ids           = raft::make_device_matrix<int64_t, int64_t>(res, n_q, kk);
  auto d_dists         = raft::make_device_matrix<float, int64_t>(res, n_q, kk);
  raft::copy(d_queries.data_handle(), queries.data(), queries.size(), stream);
  std::vector<float> slab(static_cast<size_t>(slab_n) * dim);
  std::vector<int64_t> h_ids(n_q * kk);
  std::vector<float> h_dists(n_q * kk);
  std::vector<neighbor_list> best(n_q);
  bf::index_params ip;
  ip.metric = metric;
  for (int64_t lo = 0; lo < n_rows; lo += slab_n) {
    const int64_t n = std::min(slab_n, n_rows - lo);
    src.read(lo, n, slab.data());
    raft::copy(d_slab.data_handle(), slab.data(), n * dim, stream);
    const int64_t kn = std::min(kk, n);
    auto idx         = bf::build(
      res, ip, raft::make_device_matrix_view<const float, int64_t>(d_slab.data_handle(), n, dim));
    bf::search(res,
               bf::search_params{},
               idx,
               raft::make_const_mdspan(d_queries.view()),
               raft::make_device_matrix_view<int64_t, int64_t>(d_ids.data_handle(), n_q, kn),
               raft::make_device_matrix_view<float, int64_t>(d_dists.data_handle(), n_q, kn));
    raft::copy(h_ids.data(), d_ids.data_handle(), n_q * kn, stream);
    raft::copy(h_dists.data(), d_dists.data_handle(), n_q * kn, stream);
    raft::resource::sync_stream(res);
#pragma omp parallel for schedule(static) num_threads(src.n_threads)
    for (int64_t i = 0; i < n_q; i++) {
      auto& b = best[i];
      for (int64_t j = 0; j < kn; j++) {
        const int64_t id = h_ids[i * kn + j] + lo;
        if (exclude == nullptr || id != (*exclude)[i]) { b.emplace_back(h_dists[i * kn + j], id); }
      }
      std::sort(b.begin(), b.end());
      if (static_cast<int64_t>(b.size()) > k) { b.resize(k); }
    }
  }
  return best;
}

/**
 * DiskANN's `medoid` start point as the computelab DiskANN tooling computes it: the fp32 row
 * nearest the mean, the mean summed in double, distances accumulated in float, ties to the lower
 * id.
 */
auto compute_medoid(const row_source& src, int64_t n_rows) -> int64_t
{
  const int64_t dim = src.dim;
  std::vector<float> slab(static_cast<size_t>(std::min(n_rows, kSlabRows)) * dim);
  std::vector<double> sum(dim, 0.0);
  for (int64_t lo = 0; lo < n_rows; lo += kSlabRows) {
    const int64_t n = std::min(kSlabRows, n_rows - lo);
    src.read(lo, n, slab.data());
#pragma omp parallel num_threads(src.n_threads)
    {
      std::vector<double> part(dim, 0.0);
#pragma omp for schedule(static)
      for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < dim; j++) {
          part[j] += slab[i * dim + j];
        }
      }
#pragma omp critical
      for (int64_t j = 0; j < dim; j++) {
        sum[j] += part[j];
      }
    }
  }
  std::vector<float> mean(dim);
  for (int64_t j = 0; j < dim; j++) {
    mean[j] = static_cast<float>(sum[j] / static_cast<double>(n_rows));
  }
  float best      = std::numeric_limits<float>::max();
  int64_t best_id = 0;
  for (int64_t lo = 0; lo < n_rows; lo += kSlabRows) {
    const int64_t n = std::min(kSlabRows, n_rows - lo);
    src.read(lo, n, slab.data());
#pragma omp parallel num_threads(src.n_threads)
    {
      float my_best      = std::numeric_limits<float>::max();
      int64_t my_best_id = 0;
#pragma omp for schedule(static)
      for (int64_t i = 0; i < n; i++) {
        float acc = 0.f;
        for (int64_t j = 0; j < dim; j++) {
          const float t = slab[i * dim + j] - mean[j];
          acc += t * t;
        }
        if (acc < my_best || (acc == my_best && lo + i < my_best_id)) {
          my_best    = acc;
          my_best_id = lo + i;
        }
      }
#pragma omp critical
      if (my_best < best || (my_best == best && my_best_id < best_id)) {
        best    = my_best;
        best_id = my_best_id;
      }
    }
  }
  return best_id;
}

/**
 * The shared DiskANN data file: the n base rows in fp32, then the medoid row as the frozen point,
 * under an (n + 1, dim) header, with the medoid id in `<data>.medoid`. An existing pair with a
 * matching header is reused, so every build of a dataset shares one file.
 */
auto ensure_data_file(const std::string& data, const row_source& src, int64_t n_rows) -> int64_t
{
  const std::string id_file = data + ".medoid";
  {
    std::ifstream f(data, std::ios::binary);
    std::ifstream m(id_file);
    int32_t hdr[2] = {0, 0};
    int64_t id     = -1;
    if (f && m && f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) && (m >> id) &&
        hdr[0] == n_rows + 1 && hdr[1] == src.dim && id >= 0 && id < n_rows) {
      return id;
    }
  }
  const int64_t id  = compute_medoid(src, n_rows);
  const auto parent = std::filesystem::path(data).parent_path();
  if (!parent.empty()) { std::filesystem::create_directories(parent); }
  const std::string tmp = data + ".tmp." + std::to_string(::getpid());
  {
    std::ofstream f(tmp, std::ios::binary);
    const int32_t hdr[2] = {static_cast<int32_t>(n_rows + 1), static_cast<int32_t>(src.dim)};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    std::vector<float> slab(static_cast<size_t>(std::min(n_rows, kSlabRows)) * src.dim);
    for (int64_t lo = 0; lo < n_rows; lo += kSlabRows) {
      const int64_t n = std::min(kSlabRows, n_rows - lo);
      src.read(lo, n, slab.data());
      f.write(reinterpret_cast<const char*>(slab.data()), n * src.dim * sizeof(float));
    }
    src.read(id, 1, slab.data());
    f.write(reinterpret_cast<const char*>(slab.data()), src.dim * sizeof(float));
    if (!f) { throw std::runtime_error("error writing " + tmp); }
  }
  std::filesystem::rename(tmp, data);
  std::ofstream(id_file) << id << "\n";
  return id;
}

void write_ibin(const std::string& path, const uint32_t* graph, int64_t n_rows, int64_t degree)
{
  std::ofstream f(path, std::ios::binary);
  const int32_t header[2] = {static_cast<int32_t>(n_rows), static_cast<int32_t>(degree)};
  f.write(reinterpret_cast<const char*>(header), sizeof(header));
  f.write(reinterpret_cast<const char*>(graph), n_rows * degree * sizeof(uint32_t));
  if (!f) { throw std::runtime_error("error writing " + path); }
}

/**
 * The DiskANN in-memory index layout the Rust diskann-benchmark loads: a (size, max_degree,
 * start, frozen) header, then each row's edges up to the first sentinel. The loader takes its
 * entry point from frozen points stored after the n rows, so one is appended at index n, a copy
 * of the medoid whose out-edges are the medoid itself plus the medoid's own edges.
 */
void write_diskann(
  const std::string& path, const uint32_t* graph, int64_t n_rows, int64_t degree, int64_t medoid)
{
  constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
  uint32_t max_degree      = 0;
  uint64_t index_size      = 24;
  std::vector<uint32_t> deg(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    uint32_t d = 0;
    while (d < degree && graph[i * degree + d] != kNone) {
      d++;
    }
    deg[i]     = d;
    max_degree = std::max(max_degree, d);
    index_size += sizeof(uint32_t) * (static_cast<uint64_t>(d) + 1);
  }
  std::vector<uint32_t> frozen_adj{static_cast<uint32_t>(medoid)};
  for (uint32_t j = 0; j < deg[medoid] && frozen_adj.size() < max_degree; j++) {
    const uint32_t v = graph[medoid * degree + j];
    if (v != medoid) { frozen_adj.push_back(v); }
  }
  const auto frozen_deg = static_cast<uint32_t>(frozen_adj.size());
  index_size += sizeof(uint32_t) * (static_cast<uint64_t>(frozen_deg) + 1);

  std::ofstream f(path, std::ios::binary);
  const auto start      = static_cast<uint32_t>(n_rows);
  const uint64_t frozen = 1;
  f.write(reinterpret_cast<const char*>(&index_size), sizeof(index_size));
  f.write(reinterpret_cast<const char*>(&max_degree), sizeof(max_degree));
  f.write(reinterpret_cast<const char*>(&start), sizeof(start));
  f.write(reinterpret_cast<const char*>(&frozen), sizeof(frozen));
  for (int64_t i = 0; i < n_rows; i++) {
    f.write(reinterpret_cast<const char*>(&deg[i]), sizeof(uint32_t));
    f.write(reinterpret_cast<const char*>(graph + i * degree), deg[i] * sizeof(uint32_t));
  }
  f.write(reinterpret_cast<const char*>(&frozen_deg), sizeof(frozen_deg));
  f.write(reinterpret_cast<const char*>(frozen_adj.data()), frozen_deg * sizeof(uint32_t));
  if (!f) { throw std::runtime_error("error writing " + path); }
}

auto host_distance(const half* a, const half* b, int64_t dim, bool cosine) -> double
{
  double dot = 0.0, aa = 0.0, bb = 0.0, l2 = 0.0;
  for (int64_t j = 0; j < dim; j++) {
    const double x = __half2float(a[j]), y = __half2float(b[j]);
    dot += x * y;
    aa += x * x;
    bb += y * y;
    l2 += (x - y) * (x - y);
  }
  if (!cosine) { return l2; }
  return aa > 0.0 && bb > 0.0 ? 1.0 - dot / std::sqrt(aa * bb) : 1.0;
}

/**
 * Graph quality without a searcher: the exact k nearest other rows of `n_samples` sampled rows,
 * found by streaming the base through the device in chunks, and the fraction of them present in
 * each sampled row's graph list. A graph neighbor counts if it is no farther than the k-th true
 * neighbor, so distance ties are not misses.
 */
auto sampled_knn_recall(raft::resources const& res,
                        const std::vector<half>& data,
                        int64_t n_rows,
                        int64_t dim,
                        const uint32_t* graph,
                        int64_t degree,
                        int64_t n_samples,
                        int64_t k,
                        cuvs::distance::DistanceType metric,
                        uint64_t seed,
                        int n_threads) -> double
{
  const bool cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
  n_samples         = std::min(n_samples, n_rows);
  k                 = std::min(k, n_rows - 1);
  std::vector<int64_t> samples(n_samples);
  for (int64_t i = 0; i < n_samples; i++) {
    seed       = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    samples[i] = static_cast<int64_t>((seed >> 17) % static_cast<uint64_t>(n_rows));
  }
  std::sort(samples.begin(), samples.end());
  samples.erase(std::unique(samples.begin(), samples.end()), samples.end());
  n_samples = static_cast<int64_t>(samples.size());

  std::vector<float> queries(static_cast<size_t>(n_samples) * dim);
  for (int64_t i = 0; i < n_samples; i++) {
    for (int64_t j = 0; j < dim; j++) {
      queries[i * dim + j] = __half2float(data[samples[i] * dim + j]);
    }
  }
  const row_source src{row_source::kind::mem_f16, "", data.data(), dim, n_threads};
  const auto best = streaming_knn(res, src, n_rows, queries, k, metric, &samples);

  double hits = 0.0;
  for (int64_t i = 0; i < n_samples; i++) {
    const half* q = data.data() + samples[i] * dim;
    const double threshold =
      host_distance(q, data.data() + best[i].back().second * dim, dim, cosine);
    int64_t found = 0;
    for (int64_t j = 0; j < degree && found < k; j++) {
      const uint32_t nb = graph[samples[i] * degree + j];
      if (nb >= n_rows || nb == samples[i]) { continue; }
      if (host_distance(q, data.data() + int64_t{nb} * dim, dim, cosine) <=
          threshold * (1.0 + 1e-6)) {
        found++;
      }
    }
    hits += static_cast<double>(found) / static_cast<double>(k);
  }
  return hits / static_cast<double>(n_samples);
}

/** Scratch files a disk-mode ACE build leaves in its build directory. */
constexpr const char* kAceArtifacts[] = {
  "reordered_dataset.npy", "augmented_dataset.npy", "dataset_mapping.npy", "cagra_graph.npy"};

/** Where the data of a C-order .npy file starts. */
auto npy_data_offset(const std::string& path) -> int64_t
{
  std::ifstream f(path, std::ios::binary);
  char magic[8] = {};
  f.read(magic, sizeof(magic));
  if (!f || std::string(magic + 1, 5) != "NUMPY") {
    throw std::runtime_error("not a .npy file: " + path);
  }
  if (magic[6] == 1) {
    uint16_t len = 0;
    f.read(reinterpret_cast<char*>(&len), sizeof(len));
    return 10 + len;
  }
  uint32_t len = 0;
  f.read(reinterpret_cast<char*>(&len), sizeof(len));
  return 12 + len;
}

/**
 * The graph a disk-mode ACE build leaves in `dir`, in original row order and ids. ACE writes it
 * in its reordered id space, rows and neighbours alike, with `dataset_mapping.npy` giving each
 * reordered id's original id.
 */
void load_ace_disk_graph(
  const std::string& dir, int64_t n_rows, int64_t degree, uint32_t* graph, int n_threads)
{
  const std::string graph_path = dir + "/cagra_graph.npy", map_path = dir + "/dataset_mapping.npy";
  std::vector<uint32_t> reordered(static_cast<size_t>(n_rows) * degree);
  std::vector<uint32_t> mapping(n_rows);
  pread_all(graph_path,
            npy_data_offset(graph_path),
            n_rows * degree * static_cast<int64_t>(sizeof(uint32_t)),
            reordered.data(),
            n_threads);
  pread_all(map_path,
            npy_data_offset(map_path),
            n_rows * static_cast<int64_t>(sizeof(uint32_t)),
            mapping.data(),
            n_threads);
#pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int64_t r = 0; r < n_rows; r++) {
    uint32_t* out = graph + int64_t{mapping[r]} * degree;
    for (int64_t j = 0; j < degree; j++) {
      const uint32_t v = reordered[r * degree + j];
      out[j]           = v < n_rows ? mapping[v] : v;
    }
  }
}

/** Big-ANN ground truth: int32 (queries, k), then the ids as int32, then the distances. */
void write_groundtruth(const std::string& path, const std::vector<neighbor_list>& best, int64_t k)
{
  const auto n_q = static_cast<int64_t>(best.size());
  std::vector<int32_t> ids(n_q * k, -1);
  std::vector<float> dists(n_q * k, std::numeric_limits<float>::max());
  for (int64_t i = 0; i < n_q; i++) {
    for (size_t j = 0; j < best[i].size(); j++) {
      ids[i * k + j]   = static_cast<int32_t>(best[i][j].second);
      dists[i * k + j] = best[i][j].first;
    }
  }
  std::ofstream f(path, std::ios::binary);
  const int32_t header[2] = {static_cast<int32_t>(n_q), static_cast<int32_t>(k)};
  f.write(reinterpret_cast<const char*>(header), sizeof(header));
  f.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t));
  f.write(reinterpret_cast<const char*>(dists.data()), dists.size() * sizeof(float));
  if (!f) { throw std::runtime_error("error writing " + path); }
}

}  // namespace

int main(int argc, char** argv)
{
  std::string base, dtype, builder = "gpipnn", out, formats = "ibin", metric_s = "l2";
  std::string ace_dir = "/tmp/ace_build", data_file, queries_file, gt_out;
  int64_t row_limit = 0, degree = 64, interdeg = 0, ace_parts = 0, ace_ef = 120;
  int64_t check = 0, check_k = 10, gt_k = 100;
  bool ace_disk     = false;
  double devcap_gib = 0.0;
  int n_threads     = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  gp::index_params gparams;

  try {
    for (int i = 1; i < argc; i++) {
      const std::string arg = argv[i];
      const auto eq         = arg.find('=');
      if (eq == std::string::npos) { throw std::runtime_error("expected key=value, got " + arg); }
      const std::string key = arg.substr(0, eq), val = arg.substr(eq + 1);
      auto u32 = [&] { return static_cast<uint32_t>(std::stoul(val)); };
      if (key == "base") {
        base = val;
      } else if (key == "dtype") {
        dtype = val;
      } else if (key == "rows") {
        row_limit = std::stoll(val);
      } else if (key == "builder") {
        builder = val;
      } else if (key == "metric") {
        metric_s = val;
      } else if (key == "degree") {
        degree = std::stoll(val);
      } else if (key == "out") {
        out = val;
      } else if (key == "format") {
        formats = val;
      } else if (key == "devcap_gib") {
        devcap_gib = std::stod(val);
      } else if (key == "threads") {
        n_threads = std::stoi(val);
      } else if (key == "queries") {
        queries_file = val;
      } else if (key == "gt_out") {
        gt_out = val;
      } else if (key == "gt_k") {
        gt_k = std::stoll(val);
      } else if (key == "data") {
        data_file = val;
      } else if (key == "check") {
        check = std::stoll(val);
      } else if (key == "check_k") {
        check_k = std::stoll(val);
      } else if (key == "mc") {
        gparams.max_candidates = u32();
      } else if (key == "fanout") {
        const auto x          = val.find('x');
        gparams.fanout_level0 = static_cast<uint32_t>(std::stoul(val.substr(0, x)));
        gparams.fanout_level1 = static_cast<uint32_t>(std::stoul(val.substr(x + 1)));
      } else if (key == "leafk") {
        gparams.leaf_degree = u32();
      } else if (key == "leaf") {
        gparams.max_leaf_size = u32();
      } else if (key == "minleaf") {
        gparams.min_leaf_size = u32();
      } else if (key == "hb") {
        gparams.hash_bits = u32();
      } else if (key == "witness") {
        gparams.max_witnesses = u32();
      } else if (key == "maxleaders") {
        gparams.max_leaders = u32();
      } else if (key == "alpha") {
        gparams.alpha = std::stof(val);
      } else if (key == "seed") {
        gparams.seed = std::stoull(val);
      } else if (key == "interdeg") {
        interdeg = std::stoll(val);
      } else if (key == "ace_parts") {
        ace_parts = std::stoll(val);
      } else if (key == "ace_ef") {
        ace_ef = std::stoll(val);
      } else if (key == "ace_disk") {
        ace_disk = std::stoi(val) != 0;
      } else if (key == "ace_dir") {
        ace_dir = val;
      } else {
        throw std::runtime_error("unknown option: " + key);
      }
    }
    if (base.empty()) { throw std::runtime_error("base=<path> is required"); }
    if (interdeg <= 0) { interdeg = 2 * degree; }
    const auto metric = metric_s == "cosine" ? cuvs::distance::DistanceType::CosineExpanded
                                             : cuvs::distance::DistanceType::L2Expanded;

    auto t0        = clock_type::now();
    int64_t n_rows = 0, dim = 0;
    read_header(base, row_limit, n_rows, dim);
    const bool f16 = is_f16_file(base, dtype);
    raft::resources res;

    if (builder == "gt") {
      if (queries_file.empty() || gt_out.empty()) {
        throw std::runtime_error("builder=gt needs queries=<path> and gt_out=<path>");
      }
      int64_t n_q = 0, q_dim = 0;
      read_header(queries_file, 0, n_q, q_dim);
      if (q_dim != dim) { throw std::runtime_error("queries and base differ in dimension"); }
      const bool q_f16 = is_f16_file(queries_file, "");
      std::vector<float> queries(static_cast<size_t>(n_q) * dim);
      const row_source qsrc{q_f16 ? row_source::kind::file_f16 : row_source::kind::file_f32,
                            queries_file,
                            nullptr,
                            dim,
                            n_threads};
      qsrc.read(0, n_q, queries.data());
      const row_source src{f16 ? row_source::kind::file_f16 : row_source::kind::file_f32,
                           base,
                           nullptr,
                           dim,
                           n_threads};
      const auto best = streaming_knn(res, src, n_rows, queries, gt_k, metric);
      write_groundtruth(gt_out, best, gt_k);
      std::cout << std::fixed << std::setprecision(1) << "GT queries=" << n_q << " rows=" << n_rows
                << " k=" << gt_k << " metric=" << metric_s << " wrote " << gt_out << " in "
                << seconds_since(t0) << " s" << std::endl;
      return 0;
    }

    auto data = load_base(base, f16, n_rows, dim, n_threads);
    std::cout << std::fixed << std::setprecision(2) << "loaded " << n_rows << " x " << dim
              << " fp16 rows (" << gib(static_cast<double>(data.size()) * 2) << " GiB) in "
              << seconds_since(t0) << " s" << std::endl;
    auto view = raft::make_host_matrix_view<const half, int64_t>(data.data(), n_rows, dim);

    std::vector<uint32_t> graph(static_cast<size_t>(n_rows) * degree);
    double build_s   = 0.0;
    double dev_peak  = 0.0;
    int64_t rss_base = 0, rss_peak = 0;
    gp::detail::host_build_stats hstats;
    {
      device_ballast ballast(devcap_gib);
      reset_peak_rss();
      rss_base = proc_status_kib("VmRSS");
      device_poller poller;
      t0 = clock_type::now();
      if (builder == "gpipnn") {
        gparams.graph_degree = static_cast<uint32_t>(degree);
        gparams.metric       = metric;
        gp::detail::build_graph<half>(
          res,
          gparams,
          view,
          raft::make_host_matrix_view<uint32_t, int64_t>(graph.data(), n_rows, degree),
          &hstats);
      } else if (builder == "ace" || builder == "ivfpq") {
        cuvs::neighbors::cagra::index_params cp;
        cp.metric                    = metric;
        cp.graph_degree              = degree;
        cp.intermediate_graph_degree = interdeg;
        cp.attach_dataset_on_build   = false;
        if (builder == "ace") {
          cuvs::neighbors::cagra::graph_build_params::ace_params ap;
          ap.npartitions        = ace_parts;
          ap.ef_construction    = ace_ef;
          ap.use_disk           = ace_disk;
          ap.build_dir          = ace_dir;
          cp.graph_build_params = ap;
        } else {
          cp.graph_build_params = cuvs::neighbors::cagra::graph_build_params::ivf_pq_params(
            raft::matrix_extent<int64_t>(n_rows, dim), metric);
        }
        if (builder == "ace") {
          for (const char* name : kAceArtifacts) {
            std::filesystem::remove(std::filesystem::path(ace_dir) / name);
          }
        }
        auto index = cuvs::neighbors::cagra::build(
          res, cp, cuvs::neighbors::make_host_standard_dataset_view(view));
        raft::resource::sync_stream(res);
        build_s  = seconds_since(t0);
        dev_peak = poller.peak_added_gib();
        rss_peak = proc_status_kib("VmHWM");
        if (index.graph_fd().has_value()) {
          load_ace_disk_graph(ace_dir, n_rows, degree, graph.data(), n_threads);
          for (const char* name : kAceArtifacts) {
            std::filesystem::remove(std::filesystem::path(ace_dir) / name);
          }
          std::cout << "ACE built in disk mode; loaded its graph from " << ace_dir << std::endl;
        } else {
          auto g = index.graph();
          RAFT_EXPECTS(g.extent(1) == degree, "the built graph has a different degree");
          raft::copy(
            graph.data(), g.data_handle(), graph.size(), raft::resource::get_cuda_stream(res));
        }
      } else {
        throw std::runtime_error("unknown builder: " + builder);
      }
      raft::resource::sync_stream(res);
      if (builder == "gpipnn") {
        build_s  = seconds_since(t0);
        dev_peak = poller.peak_added_gib();
        rss_peak = proc_status_kib("VmHWM");
      }
    }

    std::cout << std::setprecision(2) << "RESULT builder=" << builder << " rows=" << n_rows
              << " dim=" << dim << " degree=" << degree << " build_s=" << build_s
              << " device_peak_added_gib=" << dev_peak
              << " host_rss_before_gib=" << gib(rss_base * 1024.0)
              << " host_rss_peak_gib=" << gib(rss_peak * 1024.0)
              << " host_added_gib=" << gib((rss_peak - rss_base) * 1024.0) << std::endl;
    if (builder == "gpipnn") {
      const auto& b  = hstats.bucket;
      const auto& hp = b.back.hash_prune;
      const auto& p  = b.back.prune;
      std::cout << std::setprecision(0) << "  stages (ms): round0 " << hstats.round0_ms << ", plan "
                << b.plan_ms << ", staging wait " << b.stage_wait_ms << ", carve " << b.carve_ms
                << ", leaf join+feed " << b.join_ms << ", hashprune wall " << hp.wall_ms
                << " (merge " << hp.merge_ms << ", merge idle " << hp.merge_idle_ms
                << ", device blocked " << hp.slot_wait_ms << ", reservoir alloc " << hp.alloc_ms
                << "), staged prune " << p.wall_ms << " (gather " << p.gather_ms << ", h2d "
                << p.h2d_ms << ")" << std::endl;
      std::cout << std::setprecision(2) << "  groups " << b.n_groups << " in "
                << gib(static_cast<double>(b.budget_bytes)) << " GiB budget, "
                << static_cast<double>(b.staged_rows) / static_cast<double>(n_rows)
                << " rows staged per row, " << gib(static_cast<double>(b.h2d_bytes))
                << " GiB staged" << std::endl;
    }

    if (check > 0) {
      t0                  = clock_type::now();
      const double recall = sampled_knn_recall(res,
                                               data,
                                               n_rows,
                                               dim,
                                               graph.data(),
                                               degree,
                                               check,
                                               check_k,
                                               metric,
                                               gparams.seed,
                                               n_threads);
      std::cout << std::setprecision(4) << "CHECK builder=" << builder << " samples=" << check
                << " knn_recall@" << check_k << "=" << recall << std::setprecision(1) << " ("
                << seconds_since(t0) << " s)" << std::endl;
    }

    if (!out.empty()) {
      t0 = clock_type::now();
      if (formats.find("ibin") != std::string::npos) {
        write_ibin(out + ".graph.ibin", graph.data(), n_rows, degree);
        std::cout << "wrote " << out << ".graph.ibin" << std::endl;
      }
      if (formats.find("diskann") != std::string::npos) {
        const row_source src{f16 ? row_source::kind::mem_f16 : row_source::kind::file_f32,
                             base,
                             data.data(),
                             dim,
                             n_threads};
        const int64_t medoid     = data_file.empty() ? compute_medoid(src, n_rows)
                                                     : ensure_data_file(data_file, src, n_rows);
        const std::string prefix = out + ".diskann.index";
        write_diskann(prefix, graph.data(), n_rows, degree, medoid);
        if (!data_file.empty()) {
          std::filesystem::remove(prefix + ".data");
          std::filesystem::create_symlink(std::filesystem::absolute(data_file), prefix + ".data");
        }
        std::ofstream(prefix + ".build.json")
          << std::setprecision(3) << "{\"builder\": \"" << builder << "\", \"rows\": " << n_rows
          << ", \"dim\": " << dim << ", \"degree\": " << degree << ", \"build_s\": " << build_s
          << ", \"device_peak_added_gib\": " << dev_peak
          << ", \"host_added_gib\": " << gib((rss_peak - rss_base) * 1024.0)
          << ", \"medoid\": " << medoid << "}\n";
        std::cout << "wrote " << prefix << " (medoid " << medoid << " as the frozen point)"
                  << (data_file.empty() ? "; no data= given, so no " + prefix + ".data"
                                        : ", " + prefix + ".data -> " + data_file)
                  << std::endl;
      }
      std::cout << std::setprecision(1) << "  write " << seconds_since(t0) << " s" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
