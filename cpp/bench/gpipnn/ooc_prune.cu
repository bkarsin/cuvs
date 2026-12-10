/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * What DirectEdgePrune costs when the HashPrune reservoirs and the graph live in host memory.
 *
 * Fills the reservoirs on the device exactly as `build_graph` does, then prunes them three ways:
 *
 *   device    the library path: reservoirs and graph in device memory
 *   zerocopy  reservoirs and graph in pinned host memory, read and written by the same kernel
 *             through a zero-copy mapping, so every witness scan crosses PCIe
 *   staged    reservoirs and graph in pinned host memory, batches of rows plus every candidate
 *             of those rows gathered on the host and uploaded, double-buffered
 *
 * Every out-of-core graph is compared bitwise against the device one at the same `witness`
 * value, since all three run the same kernel over the same rows.
 *
 * Build: BUILD_DIR=cpp/build-2702 cpp/bench/gpipnn/build_sift_bench.sh ooc_prune
 * Usage: gpipnn_ooc_prune [dataset_dir] [key=value ...]
 *
 *   witness=<a,b,..>      index_params::max_witnesses values to sweep (default 0)
 *   staging=<a,b,..>      staging MiB per buffer for the staged path (default 1024)
 *   batch_rows=<n>        most rows per staged batch (default 262144)
 *   modes=<a,b,..>        any of device,zerocopy,staged (default all three)
 *   reps=<n>, warmup=<n>  timed and untimed repeats per configuration (defaults 3 and 1)
 *   rows=<n>              truncate the dataset
 *   mc, degree, alpha, fanout=<a>x<b>, leafk, hb, leaf   the matching index_params fields
 */

#include "../../src/neighbors/detail/gpipnn/direct_edge_prune_host.cuh"
#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gp = cuvs::neighbors::experimental::gpipnn;
using gp::detail::id_t;

auto first_existing(const std::string& dir, std::initializer_list<const char*> names) -> std::string
{
  for (const auto* n : names) {
    const std::string p = dir + n;
    std::ifstream f(p, std::ios::binary);
    if (f) { return p; }
  }
  throw std::runtime_error("none of the candidate files exist under " + dir);
}

auto read_base(const std::string& path, int64_t row_limit, int64_t& n_rows, int64_t& n_cols)
  -> std::vector<float>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  uint32_t header[2] = {0, 0};
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!f) { throw std::runtime_error("truncated header in " + path); }
  n_rows = header[0];
  n_cols = header[1];
  if (row_limit > 0 && row_limit < n_rows) { n_rows = row_limit; }
  std::vector<float> data(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
  f.read(reinterpret_cast<char*>(data.data()),
         static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!f) { throw std::runtime_error("truncated body in " + path); }
  std::cout << "  loaded " << path << " [" << n_rows << " x " << n_cols << "]" << std::endl;
  return data;
}

template <typename T>
auto parse_list(const std::string& s) -> std::vector<T>
{
  std::vector<T> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) { out.push_back(static_cast<T>(std::stoll(item))); }
  }
  return out;
}

auto parse_words(const std::string& s) -> std::vector<std::string>
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) { out.push_back(item); }
  }
  return out;
}

using clock_type = std::chrono::steady_clock;
auto ms_since(clock_type::time_point t0) -> double
{
  return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

auto median(std::vector<double> v) -> double
{
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

/** Wall time of each stage `build_graph` runs before the prune, synchronized at every boundary. */
struct fill_stages {
  double cast_ms    = 0.0;
  double carve_ms   = 0.0;
  double sketch_ms  = 0.0;
  double leaf_ms    = 0.0;
  double hash_ms    = 0.0;
  double order_ms   = 0.0;
  int64_t n_batches = 0;
  [[nodiscard]] auto total_ms() const -> double
  {
    return cast_ms + carve_ms + sketch_ms + leaf_ms + hash_ms + order_ms;
  }
};

/** Reservoirs filled on the device, plus the row order the prune takes. */
struct filled {
  gp::detail::accumulator acc;
  rmm::device_uvector<id_t> prune_order;
  fill_stages stages;
};

/**
 * `build_graph` up to the prune, stage for stage. The leaf join and HashPrune alternate over leaf
 * batches, so each is the sum over batches.
 */
auto fill_reservoirs(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> base,
                     const gp::index_params& params) -> filled
{
  using namespace gp::detail;
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = base.extent(0);
  const int64_t dim    = base.extent(1);
  fill_stages st;
  auto t0  = clock_type::now();
  auto lap = [&](double& into) {
    raft::resource::sync_stream(res);
    into += ms_since(t0);
    t0 = clock_type::now();
  };

  rmm::device_uvector<half> half_data(n_rows * dim, stream);
  const float scale = half_cast_scale(finite_max_abs(res, base.data_handle(), n_rows * dim));
  cast_to_half(res, base.data_handle(), half_data.data(), n_rows * dim, scale);
  rmm::device_uvector<float> norms(n_rows, stream);
  row_norms(half_data.data(), n_rows, dim, norms.data(), stream);
  auto scoring = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
    half_data.data(), n_rows, dim);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);
  lap(st.cast_ms);

  carve_stats stats;
  auto leaves = ball_carve(res, scoring, norms_view, params, stats);
  lap(st.carve_ms);

  const auto leaf_degree = static_cast<int64_t>(params.leaf_degree);
  const auto hash_bits   = static_cast<int32_t>(params.hash_bits);
  auto sketches          = compute_sketches(res, scoring, hash_bits, params.seed + 7);
  auto sketches_view =
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
  auto acc = make_accumulator(res, n_rows, params.max_candidates);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);
  lap(st.sketch_ms);

  const int64_t max_members = leaf_batch_max_members(params, n_rows, leaf_degree);
  for (int64_t lo = 0; lo < leaves.count();) {
    int64_t hi      = lo;
    int64_t members = 0;
    while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
      members += leaves.size_of(hi);
      hi++;
    }
    auto records = leaf_pick_range(res, scoring, norms_view, leaves, leaf_degree, lo, hi);
    lap(st.leaf_ms);
    hash_prune_merge(res, sketches_view, records, params, row_begin, acc);
    lap(st.hash_ms);
    lo = hi;
    st.n_batches++;
  }

  auto prune_order = build_prune_order(res, leaves, n_rows);
  acc.release_hashes(stream);
  lap(st.order_ms);
  return filled{std::move(acc), std::move(prune_order), st};
}

/** Pinned H2D and D2H copy rates, as the ceiling the out-of-core paths are measured against. */
void report_pcie(raft::resources const& res)
{
  constexpr int64_t kBytes = int64_t{1} << 30;
  auto stream              = raft::resource::get_cuda_stream(res);
  auto host                = raft::make_pinned_vector<char, int64_t>(res, kBytes);
  rmm::device_uvector<char> dev(kBytes, stream);
  std::memset(host.data_handle(), 1, kBytes);
  auto rate = [&](bool h2d) {
    std::vector<double> gbps;
    for (int r = 0; r < 4; r++) {
      const auto t0 = clock_type::now();
      if (h2d) {
        raft::copy(dev.data(), host.data_handle(), kBytes, stream);
      } else {
        raft::copy(host.data_handle(), dev.data(), kBytes, stream);
      }
      raft::resource::sync_stream(res);
      if (r > 0) { gbps.push_back(static_cast<double>(kBytes) / (ms_since(t0) * 1e6)); }
    }
    return median(gbps);
  };
  const double h2d = rate(true);
  const double d2h = rate(false);
  std::cout << "  pinned memcpy (1 GiB): H2D " << std::fixed << std::setprecision(1) << h2d
            << " GB/s, D2H " << d2h << " GB/s" << std::endl;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string dir = "/media/data/datasets/sift/";
  gp::index_params params;
  std::vector<uint32_t> witnesses{0};
  std::vector<int64_t> stagings{1024};
  std::vector<std::string> modes{"device", "zerocopy", "staged"};
  int64_t batch_rows = int64_t{1} << 18;
  int64_t reps       = 3;
  int64_t warmup     = 1;
  int64_t row_limit  = 0;
  int positional     = 0;

  try {
    for (int i = 1; i < argc; i++) {
      const std::string arg = argv[i];
      const auto eq         = arg.find('=');
      if (eq == std::string::npos) {
        if (positional++ == 0) {
          dir = arg;
          continue;
        }
        throw std::runtime_error("unexpected positional argument: " + arg);
      }
      const std::string key = arg.substr(0, eq);
      const std::string val = arg.substr(eq + 1);
      auto as_u32           = [&] { return static_cast<uint32_t>(std::stoul(val)); };
      if (key == "fanout") {
        const auto x = val.find('x');
        if (x == std::string::npos) { throw std::runtime_error("bad fanout spec: " + val); }
        params.fanout_level0 = static_cast<uint32_t>(std::stoul(val.substr(0, x)));
        params.fanout_level1 = static_cast<uint32_t>(std::stoul(val.substr(x + 1)));
      } else if (key == "mc") {
        params.max_candidates = as_u32();
      } else if (key == "degree") {
        params.graph_degree = as_u32();
      } else if (key == "leafk") {
        params.leaf_degree = as_u32();
      } else if (key == "hb") {
        params.hash_bits = as_u32();
      } else if (key == "leaf") {
        params.max_leaf_size = as_u32();
      } else if (key == "minleaf") {
        params.min_leaf_size = as_u32();
      } else if (key == "alpha") {
        params.alpha = std::stof(val);
      } else if (key == "witness") {
        witnesses = parse_list<uint32_t>(val);
      } else if (key == "staging") {
        stagings = parse_list<int64_t>(val);
      } else if (key == "batch_rows") {
        batch_rows = std::stoll(val);
      } else if (key == "modes") {
        modes = parse_words(val);
      } else if (key == "rows") {
        row_limit = std::stoll(val);
      } else if (key == "reps") {
        reps = std::max<int64_t>(1, std::stoll(val));
      } else if (key == "warmup") {
        warmup = std::stoll(val);
      } else {
        throw std::runtime_error("unknown option: " + key);
      }
    }
    if (dir.back() != '/') { dir += '/'; }
    auto has_mode = [&](const char* m) {
      return std::find(modes.begin(), modes.end(), m) != modes.end();
    };

    int64_t n_rows = 0;
    int64_t dim    = 0;
    auto host_base = read_base(
      first_existing(dir, {"sift_base.fbin", "sift10m_base.fbin", "gist_base.fbin", "base.fbin"}),
      row_limit,
      n_rows,
      dim);

    raft::resources res;
    auto stream          = raft::resource::get_cuda_stream(res);
    const int64_t degree = params.graph_degree;

    report_pcie(res);

    filled f = [&] {
      rmm::device_uvector<float> d_base(host_base.size(), stream);
      raft::update_device(d_base.data(), host_base.data(), host_base.size(), stream);
      raft::resource::sync_stream(res);
      host_base.clear();
      host_base.shrink_to_fit();
      return fill_reservoirs(
        res,
        raft::make_device_matrix_view<const float, int64_t>(d_base.data(), n_rows, dim),
        params);
    }();
    const int64_t l_max = f.acc.l_max;
    const double reservoir_gb =
      static_cast<double>(n_rows * l_max * (sizeof(id_t) + sizeof(float))) / 1e9;
    const double graph_gb = static_cast<double>(n_rows * degree * sizeof(id_t)) / 1e9;
    const auto& fs        = f.stages;
    std::cout << "  n=" << n_rows << " dim=" << dim << " mc=" << l_max << " degree=" << degree
              << " alpha=" << params.alpha << " fanout=" << params.fanout_level0 << "x"
              << params.fanout_level1 << " leafk=" << params.leaf_degree
              << " leaf=" << params.max_leaf_size << "/" << params.min_leaf_size
              << "\n  reservoirs filled in " << std::fixed << std::setprecision(1) << fs.total_ms()
              << " ms: cast+norms " << fs.cast_ms << ", ball_carve " << fs.carve_ms << ", sketches "
              << fs.sketch_ms << ", leaf_pick " << fs.leaf_ms << ", hash_prune " << fs.hash_ms
              << ", prune_order " << fs.order_ms << " (" << fs.n_batches << " leaf batches)"
              << "\n  reservoir " << std::setprecision(2) << reservoir_gb << " GB, graph "
              << graph_gb << " GB" << std::endl;
    std::cout << "CSV_STAGES," << n_rows << "," << dim << "," << std::setprecision(1) << fs.cast_ms
              << "," << fs.carve_ms << "," << fs.sketch_ms << "," << fs.leaf_ms << "," << fs.hash_ms
              << "," << fs.order_ms << std::endl;

    std::vector<id_t> h_order(f.prune_order.size());
    raft::update_host(h_order.data(), f.prune_order.data(), h_order.size(), stream);
    const id_t* d_order =
      static_cast<int64_t>(f.prune_order.size()) == n_rows ? f.prune_order.data() : nullptr;
    if (d_order == nullptr) { h_order.clear(); }

    auto t0               = clock_type::now();
    auto host_rs          = gp::detail::allocate_host_reservoirs(res, n_rows, l_max);
    const double alloc_ms = ms_since(t0);
    t0                    = clock_type::now();
    gp::detail::copy_reservoirs_to_host(res, f.acc, host_rs);
    const double copy_ms = ms_since(t0);
    std::cout << "  reservoirs to pinned host: alloc " << std::setprecision(1) << alloc_ms
              << " ms, copy " << copy_ms << " ms (" << reservoir_gb / (copy_ms * 1e-3) << " GB/s)"
              << std::endl;

    auto d_graph = raft::make_device_matrix<id_t, int64_t>(res, n_rows, degree);
    auto h_graph = raft::make_pinned_matrix<id_t, int64_t>(res, n_rows, degree);
    std::vector<id_t> reference(static_cast<size_t>(n_rows * degree));
    rmm::device_uvector<unsigned long long> d_stats(3, stream);

    auto matches = [&]() {
      return std::memcmp(
               h_graph.data_handle(), reference.data(), reference.size() * sizeof(id_t)) == 0;
    };
    auto timed = [&](auto&& run) {
      for (int64_t w = 0; w < warmup; w++) {
        run();
      }
      std::vector<double> ms;
      for (int64_t r = 0; r < reps; r++) {
        const auto start = clock_type::now();
        run();
        ms.push_back(ms_since(start));
      }
      return median(ms);
    };

    std::cout << "\n  mode      witness  staging    ms     x_dev   GB_moved   GB/s   amplif  match"
              << std::endl;
    auto row = [&](const char* mode,
                   uint32_t w,
                   int64_t staging,
                   double ms,
                   double dev_ms,
                   double gb,
                   double amplif,
                   const char* match) {
      std::cout << "  " << std::left << std::setw(9) << mode << std::right << std::setw(8) << w
                << std::setw(9) << staging << std::setw(9) << std::setprecision(1) << ms
                << std::setw(9) << std::setprecision(2) << (dev_ms > 0 ? ms / dev_ms : 0.0)
                << std::setw(11) << gb << std::setw(8) << std::setprecision(1)
                << (gb > 0 ? gb / (ms * 1e-3) : 0.0) << std::setw(9) << std::setprecision(2)
                << amplif << "  " << match << std::endl;
      std::cout << "CSV," << mode << "," << n_rows << "," << l_max << "," << degree << "," << w
                << "," << staging << "," << std::setprecision(3) << ms << "," << gb << "," << amplif
                << "," << match << std::endl;
    };

    struct prune_result {
      std::string mode;
      uint32_t witness;
      int64_t staging;
      double ms;
    };
    std::vector<prune_result> results;

    // One workspace per staging size for the whole sweep: pinning gigabytes is paid once.
    std::vector<std::unique_ptr<gp::detail::staged_prune_workspace>> workspaces;
    if (has_mode("staged")) {
      for (const int64_t staging : stagings) {
        const auto ws_start = clock_type::now();
        workspaces.push_back(std::make_unique<gp::detail::staged_prune_workspace>(
          res, n_rows, l_max, degree, gp::detail::staged_prune_options{staging, batch_rows}));
        std::cout << "  staging " << staging << " MiB workspace allocated in "
                  << std::setprecision(1) << ms_since(ws_start) << " ms (untimed)" << std::endl;
      }
    }

    for (const uint32_t w : witnesses) {
      params.max_witnesses = w;
      double dev_ms        = 0.0;
      bool have_reference  = false;

      if (has_mode("device")) {
        dev_ms = timed([&] {
          gp::detail::direct_edge_prune(res, f.acc, params, d_graph.view(), d_order);
          raft::resource::sync_stream(res);
        });
        raft::update_host(reference.data(), d_graph.data_handle(), reference.size(), stream);
        raft::resource::sync_stream(res);
        have_reference = true;
        row("device", w, 0, dev_ms, dev_ms, 0.0, 0.0, "ref");
        results.push_back({"device", w, 0, dev_ms});
      }

      if (has_mode("zerocopy")) {
        unsigned long long counters[3] = {0, 0, 0};
        const double ms                = timed([&] {
          RAFT_CUDA_TRY(
            cudaMemsetAsync(d_stats.data(), 0, 3 * sizeof(unsigned long long), stream.get()));
          gp::detail::direct_edge_prune_zero_copy(
            res,
            host_rs,
            params,
            raft::make_pinned_matrix_view<id_t, int64_t>(h_graph.data_handle(), n_rows, degree),
            d_order,
            d_stats.data());
          raft::resource::sync_stream(res);
        });
        raft::update_host(counters, d_stats.data(), 3, stream);
        raft::resource::sync_stream(res);
        // Entries actually read over the bus, each an id and a distance, plus the graph written.
        const double gb =
          (static_cast<double>(counters[1] + counters[2]) * (sizeof(id_t) + sizeof(float)) +
           static_cast<double>(n_rows * degree * sizeof(id_t))) /
          1e9;
        row("zerocopy",
            w,
            0,
            ms,
            dev_ms,
            gb,
            static_cast<double>(counters[0]) / static_cast<double>(n_rows),
            have_reference ? (matches() ? "yes" : "NO") : "-");
        results.push_back({"zerocopy", w, 0, ms});
      }

      if (has_mode("staged")) {
        for (size_t si = 0; si < stagings.size(); si++) {
          const int64_t staging = stagings[si];
          auto& ws              = *workspaces[si];
          gp::detail::staged_prune_stats st;
          const double ms = timed([&] {
            st = gp::detail::direct_edge_prune_staged(
              res,
              host_rs,
              h_order,
              params,
              raft::make_host_matrix_view<id_t, int64_t>(h_graph.data_handle(), n_rows, degree),
              ws);
          });
          const double gb = static_cast<double>(st.h2d_bytes + st.d2h_bytes) / 1e9;
          row("staged",
              w,
              staging,
              ms,
              dev_ms,
              gb,
              static_cast<double>(st.staged_rows) / static_cast<double>(n_rows),
              have_reference ? (matches() ? "yes" : "NO") : "-");
          results.push_back({"staged", w, staging, ms});
          std::cout << "      last rep: " << st.n_batches << " batches, wall "
                    << std::setprecision(1) << st.wall_ms << " ms | host: plan " << st.plan_ms
                    << ", gather " << st.gather_ms << ", wait " << st.wait_ms << ", place "
                    << st.place_ms << " | device: h2d " << st.h2d_ms << ", kernel " << st.kernel_ms
                    << ", d2h " << st.d2h_ms << std::endl;
          std::cout << "CSV_STAGED," << w << "," << staging << "," << st.n_batches << ","
                    << st.wall_ms << "," << st.plan_ms << "," << st.gather_ms << "," << st.wait_ms
                    << "," << st.place_ms << "," << st.h2d_ms << "," << st.kernel_ms << ","
                    << st.d2h_ms << "," << st.h2d_bytes << std::endl;
        }
      }
    }

    // The build end to end: every stage before the prune, then the prune. The out-of-core rows
    // also pay the copy of the filled reservoirs to the host, which stands in for HashPrune
    // filling them there directly.
    std::cout << "\n  end to end (ms)   witness  staging   pre-prune   reservoir_d2h    prune     "
                 "total   prune_share"
              << std::endl;
    for (const auto& r : results) {
      const double d2h   = r.mode == "device" ? 0.0 : copy_ms;
      const double total = fs.total_ms() + d2h + r.ms;
      std::cout << "  " << std::left << std::setw(16) << r.mode << std::right << std::setw(8)
                << r.witness << std::setw(9) << r.staging << std::setw(12) << std::setprecision(1)
                << fs.total_ms() << std::setw(16) << d2h << std::setw(9) << r.ms << std::setw(10)
                << total << std::setw(13) << std::setprecision(1) << (100.0 * r.ms / total) << "%"
                << std::endl;
      std::cout << "CSV_E2E," << r.mode << "," << r.witness << "," << r.staging << ","
                << fs.total_ms() << "," << d2h << "," << r.ms << "," << total << std::endl;
    }
    std::cout << "\n  amplif: staged rows per pruned row for staged, witness scans per row for "
                 "zerocopy.\n  GB_moved: bytes over PCIe; for zerocopy, the held entries read plus "
                 "the graph written."
              << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "\nFAILED: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
