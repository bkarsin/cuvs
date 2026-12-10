/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Whether ball carving and the leaf join could hide streaming the dataset from host memory.
 *
 * Runs `ball_carve`'s rounds one at a time, then the leaf join, on a device-resident dataset, and
 * reports for each the GEMM work, the time taken, and the bytes the same step would have to move
 * over PCIe if the fp16 vectors lived on the host. Two schedules are costed:
 *
 *   per round   every round streams the vectors of the runs it subdivides, and the leaf join
 *               streams every leaf's members, so a point crosses once per run it sits in
 *   per bucket  round 0 streams the dataset once; after it, each top-level bucket is staged once
 *               and carries rounds 1+ and its leaf join on the device, which is what bucket
 *               locality allows, since no later round or merge crosses a bucket
 *
 * Build: BUILD_DIR=cpp/build-2702 cpp/bench/gpipnn/build_sift_bench.sh carve_profile
 * Usage: gpipnn_carve_profile [dataset_dir] [key=value ...]
 *   rows, fanout=<a>x<b>, leafk, leaf, minleaf, maxleaders, warmup=<n>
 */

#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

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
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gp = cuvs::neighbors::experimental::gpipnn;
using gp::detail::id_t;
using clock_type = std::chrono::steady_clock;

auto ms_since(clock_type::time_point t0) -> double
{
  return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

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

auto pinned_h2d_gbps(raft::resources const& res) -> double
{
  constexpr int64_t kBytes = int64_t{1} << 30;
  auto stream              = raft::resource::get_cuda_stream(res);
  auto host                = raft::make_pinned_vector<char, int64_t>(res, kBytes);
  rmm::device_uvector<char> dev(kBytes, stream);
  std::memset(host.data_handle(), 1, kBytes);
  double best = 0.0;
  for (int r = 0; r < 4; r++) {
    const auto t0 = clock_type::now();
    raft::copy(dev.data(), host.data_handle(), kBytes, stream);
    raft::resource::sync_stream(res);
    best = std::max(best, static_cast<double>(kBytes) / (ms_since(t0) * 1e6));
  }
  return best;
}

/** One step's work, time, and what streaming its vectors would cost. */
struct step {
  std::string name;
  double ms;
  double tflop;      // GEMM work, in TFLOP
  int64_t streamed;  // vectors the step would stream, one per (point, run) it touches
  int64_t runs;
  int64_t members_out;
};

}  // namespace

int main(int argc, char** argv)
{
  using namespace gp::detail;
  std::string dir = "/media/data/datasets/sift/";
  gp::index_params params;
  int64_t row_limit = 0;
  int64_t warmup    = 1;
  int positional    = 0;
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
        const auto x         = val.find('x');
        params.fanout_level0 = static_cast<uint32_t>(std::stoul(val.substr(0, x)));
        params.fanout_level1 = static_cast<uint32_t>(std::stoul(val.substr(x + 1)));
      } else if (key == "leafk") {
        params.leaf_degree = as_u32();
      } else if (key == "leaf") {
        params.max_leaf_size = as_u32();
      } else if (key == "minleaf") {
        params.min_leaf_size = as_u32();
      } else if (key == "maxleaders") {
        params.max_leaders = as_u32();
      } else if (key == "rows") {
        row_limit = std::stoll(val);
      } else if (key == "warmup") {
        warmup = std::stoll(val);
      } else {
        throw std::runtime_error("unknown option: " + key);
      }
    }
    if (dir.back() != '/') { dir += '/'; }

    int64_t n_rows = 0;
    int64_t dim    = 0;
    auto host_base = read_base(
      first_existing(dir, {"sift_base.fbin", "sift10m_base.fbin", "gist_base.fbin", "base.fbin"}),
      row_limit,
      n_rows,
      dim);

    raft::resources res;
    auto stream       = raft::resource::get_cuda_stream(res).get();
    const double gbps = pinned_h2d_gbps(res);

    rmm::device_uvector<half> half_data(n_rows * dim, stream);
    {
      rmm::device_uvector<float> d_base(host_base.size(), stream);
      raft::update_device(d_base.data(), host_base.data(), host_base.size(), stream);
      host_base.clear();
      host_base.shrink_to_fit();
      const float scale = half_cast_scale(finite_max_abs(res, d_base.data(), n_rows * dim));
      cast_to_half(res, d_base.data(), half_data.data(), n_rows * dim, scale);
      raft::resource::sync_stream(res);
    }
    rmm::device_uvector<float> norms(n_rows, stream);
    row_norms(half_data.data(), n_rows, dim, norms.data(), stream);
    auto dataset = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      half_data.data(), n_rows, dim);
    auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

    // Mirrors `ball_carve` round for round, so each round can be timed on its own.
    const int64_t max_leaf = params.max_leaf_size;
    const int64_t target   = (static_cast<int64_t>(params.min_leaf_size) + max_leaf) / 2;
    const int64_t n_leaders =
      std::clamp<int64_t>(static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
                          params.fanout_level0,
                          std::min<int64_t>(params.max_leaders, n_rows));
    auto config_for = [&](int64_t round) -> round_config {
      switch (round) {
        case 0:
          return round_config{static_cast<int64_t>(params.fanout_level0),
                              max_leaf,
                              std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
                              n_leaders};
        case 1:
          return round_config{
            static_cast<int64_t>(params.fanout_level1), target, target, params.max_leaders};
        default: return round_config{1, max_leaf, target, params.max_leaders};
      }
    };
    auto seed_for = [&](int64_t round) -> uint64_t {
      return params.seed + static_cast<uint64_t>(round < 2 ? round : round + 2);
    };

    auto run_once = [&](bool report) {
      std::vector<step> steps;
      runs cur(stream);
      cur.members.resize(n_rows, stream);
      raft::linalg::map_offset(
        res,
        raft::make_device_vector_view<id_t, int64_t>(cur.members.data(), n_rows),
        raft::cast_op<id_t>{});
      set_layout(res, cur, std::vector<int64_t>{0, n_rows}, std::vector<int64_t>{0});

      int64_t bucket_members = 0;
      const int64_t n_rounds = std::max<int64_t>(2, static_cast<int64_t>(params.max_rounds));
      for (int64_t round = 0; round < n_rounds; round++) {
        if (round >= 2 && count_oversized(cur, max_leaf) == 0) { break; }
        const auto cfg = config_for(round);
        // The same slot plan `assign_then_sort_round` makes, to count its GEMM work.
        double mn         = 0.0;
        int64_t split_mem = 0;
        for (int64_t r = 0; r < cur.count(); r++) {
          const int64_t size    = cur.size_of(r);
          const int64_t max_sub = std::min(cfg.max_leaders, size);
          if (size <= cfg.split_above || max_sub < cfg.fanout) { continue; }
          const int64_t n_sub = std::clamp<int64_t>(
            (size * cfg.fanout + cfg.target_size - 1) / cfg.target_size, cfg.fanout, max_sub);
          mn += static_cast<double>(size) * static_cast<double>(n_sub);
          split_mem += size;
        }
        if (round == 1) { bucket_members = cur.total(); }
        raft::resource::sync_stream(res);
        const auto t0 = clock_type::now();
        runs next(stream);
        assign_then_sort_round(res, dataset, norms_view, cur, cfg, seed_for(round), next);
        raft::resource::sync_stream(res);
        const double ms = ms_since(t0);
        cur             = std::move(next);
        if (round == 0) { std::iota(cur.h_bucket.begin(), cur.h_bucket.end(), int64_t{0}); }
        steps.push_back(
          {"round " + std::to_string(round) + " (fanout " + std::to_string(cfg.fanout) + ")",
           ms,
           2.0 * static_cast<double>(dim) * mn / 1e12,
           split_mem,
           cur.count(),
           cur.total()});
      }
      int64_t chopped = 0, merged = 0;
      chop_oversized(res, cur, max_leaf, chopped);
      merge_undersized(res, cur, params.min_leaf_size, max_leaf, merged);

      // The leaf join, in `build_graph`'s batches.
      double leaf_mn = 0.0;
      for (int64_t l = 0; l < cur.count(); l++) {
        const double s = static_cast<double>(cur.size_of(l));
        leaf_mn += s * s;
      }
      const auto leaf_degree    = static_cast<int64_t>(params.leaf_degree);
      const int64_t max_members = leaf_batch_max_members(params, n_rows, leaf_degree);
      raft::resource::sync_stream(res);
      const auto t0 = clock_type::now();
      for (int64_t lo = 0; lo < cur.count();) {
        int64_t hi = lo, members = 0;
        while (hi < cur.count() && (hi == lo || members + cur.size_of(hi) <= max_members)) {
          members += cur.size_of(hi);
          hi++;
        }
        auto records = leaf_pick_range(res, dataset, norms_view, cur, leaf_degree, lo, hi);
        lo           = hi;
      }
      raft::resource::sync_stream(res);
      steps.push_back({"leaf join",
                       ms_since(t0),
                       2.0 * static_cast<double>(dim) * leaf_mn / 1e12,
                       cur.total(),
                       cur.count(),
                       cur.total()});
      if (!report) { return; }

      const double vec_bytes = 2.0 * static_cast<double>(dim);
      auto pcie_ms           = [&](double vectors) { return vectors * vec_bytes / (gbps * 1e6); };
      std::cout << "\n  pinned H2D " << std::fixed << std::setprecision(1) << gbps
                << " GB/s; fp16 vector " << static_cast<int64_t>(vec_bytes) << " B; dataset "
                << std::setprecision(2) << static_cast<double>(n_rows) * vec_bytes / 1e9
                << " GB\n\n  step                   ms   TFLOP  TFLOP/s  vectors_streamed   "
                   "stream_ms  stream/compute   runs_out"
                << std::endl;
      double total_ms = 0.0, after0_ms = 0.0, per_round_stream = 0.0;
      for (size_t s = 0; s < steps.size(); s++) {
        const auto& st = steps[s];
        total_ms += st.ms;
        if (s > 0) { after0_ms += st.ms; }
        per_round_stream += pcie_ms(static_cast<double>(st.streamed));
        std::cout << "  " << std::left << std::setw(20) << st.name << std::right << std::setw(7)
                  << std::setprecision(1) << st.ms << std::setw(8) << std::setprecision(2)
                  << st.tflop << std::setw(9) << std::setprecision(1)
                  << (st.ms > 0 ? st.tflop / (st.ms * 1e-3) : 0.0) << std::setw(18) << st.streamed
                  << std::setw(12) << pcie_ms(static_cast<double>(st.streamed)) << std::setw(15)
                  << std::setprecision(2) << pcie_ms(static_cast<double>(st.streamed)) / st.ms
                  << std::setw(11) << st.runs << std::endl;
      }
      const double r0_stream     = pcie_ms(static_cast<double>(n_rows));
      const double bucket_stream = pcie_ms(static_cast<double>(bucket_members));
      std::cout << "\n  carve + leaf join compute: " << std::setprecision(1) << total_ms
                << " ms (round 0 " << steps.front().ms << ", rounds 1+ and leaf join " << after0_ms
                << ")"
                << "\n  per-round schedule streams " << per_round_stream << " ms of vectors ("
                << std::setprecision(2) << per_round_stream / total_ms << "x compute)"
                << "\n  per-bucket schedule: round 0 streams " << std::setprecision(1) << r0_stream
                << " ms (" << std::setprecision(2) << r0_stream / steps.front().ms
                << "x its compute); buckets stream " << std::setprecision(1) << bucket_stream
                << " ms for " << bucket_members << " memberships (" << std::setprecision(2)
                << static_cast<double>(bucket_members) / static_cast<double>(n_rows)
                << " per point, " << bucket_stream / after0_ms << "x the compute they feed)"
                << std::endl;
      std::cout << "CSV_CARVE," << n_rows << "," << dim << "," << params.fanout_level0 << "x"
                << params.fanout_level1 << "," << std::setprecision(1) << steps.front().ms << ","
                << after0_ms << "," << r0_stream << "," << bucket_stream << "," << per_round_stream
                << "," << gbps << std::endl;
    };

    for (int64_t w = 0; w < warmup; w++) {
      run_once(false);
    }
    run_once(true);
  } catch (const std::exception& e) {
    std::cerr << "\nFAILED: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
