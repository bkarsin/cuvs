/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Round 0 of ball carving on static out-of-core workers, against the in-core round.
 *
 *   incore    `assign_then_sort_round` over the whole device-resident dataset, plus copying its
 *             buckets to the host, which is where the out-of-core round leaves them
 *   device    workers scoring chunks of the same device-resident dataset
 *   host      workers uploading each chunk from host memory first, `half` or `float`, through a
 *             pinned staging buffer or straight from pageable memory
 *
 * Every out-of-core result is compared bit for bit against the in-core buckets. The two floors
 * the out-of-core round is measured against are the in-core compute time and one pass of the
 * dataset over PCIe at the measured pinned rate.
 *
 * Build: BUILD_DIR=cpp/build-2702 cpp/bench/gpipnn/build_sift_bench.sh round0_ooc
 * Usage: gpipnn_round0_ooc [dataset_dir] [key=value ...]
 *   workers=<a,b,..>    worker counts to sweep (default 1,2,3)
 *   modes=<a,b,..>      any of device, host_half, host_float (scaled per chunk),
 *                       host_float_maxabs (peak asserted) (default all)
 *   staging=<a,b,..>    pinned, pageable (default pinned)
 *   serial=<a,b>        1: workers take turns on the device for their GEMMs; 0: they run freely
 *                       ("+free" rows). Default sweeps both
 *   chunk_mib=<n>       MiB of fp16 rows per chunk; 0 sizes chunks automatically (default 0)
 *   pool_mib=<n>        device pool per worker; 0 sizes it from the plan (default 0)
 *   budget_mib=<n>      device budget automatic sizing divides; 0 is half the free memory
 *   nopool=1            allocate from the current device resource instead of worker pools
 *   reps, warmup        timed and untimed repeats (defaults 3 and 1)
 *   groups_gib=<a,b,..> also report round 0's bucket sizes and how `plan_bucket_groups` groups
 *                       them at each device budget, in GiB
 *   rows, fanout=<a>x<b>, maxleaders, leaf, minleaf   as for the other benches
 */

#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/bucket_groups.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/round0_carve.cuh"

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
#include <optional>
#include <sstream>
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

auto median(std::vector<double> v) -> double
{
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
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

template <typename T>
auto parse_list(const std::string& s) -> std::vector<T>
{
  std::vector<T> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) { continue; }
    if constexpr (std::is_same_v<T, std::string>) {
      out.push_back(item);
    } else {
      out.push_back(static_cast<T>(std::stoll(item)));
    }
  }
  return out;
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

}  // namespace

int main(int argc, char** argv)
{
  using namespace gp::detail;
  std::string dir = "/media/data/datasets/sift/";
  gp::index_params params;
  std::vector<int64_t> worker_counts{1, 2, 3};
  std::vector<double> group_budgets_gib;
  std::vector<std::string> modes{"device", "host_half", "host_float", "host_float_maxabs"};
  std::vector<std::string> stagings{"pinned"};
  std::vector<int64_t> serials{1, 0};
  int64_t chunk_mib  = 0;
  int64_t pool_mib   = 0;
  int64_t budget_mib = 0;
  bool nopool        = false;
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
        const auto x         = val.find('x');
        params.fanout_level0 = static_cast<uint32_t>(std::stoul(val.substr(0, x)));
        params.fanout_level1 = static_cast<uint32_t>(std::stoul(val.substr(x + 1)));
      } else if (key == "groups_gib") {
        group_budgets_gib.clear();
        std::stringstream ss(val);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) { group_budgets_gib.push_back(std::stod(item)); }
        }
      } else if (key == "maxleaders") {
        params.max_leaders = as_u32();
      } else if (key == "leaf") {
        params.max_leaf_size = as_u32();
      } else if (key == "minleaf") {
        params.min_leaf_size = as_u32();
      } else if (key == "workers") {
        worker_counts = parse_list<int64_t>(val);
      } else if (key == "modes") {
        modes = parse_list<std::string>(val);
      } else if (key == "staging") {
        stagings = parse_list<std::string>(val);
      } else if (key == "serial") {
        serials = parse_list<int64_t>(val);
      } else if (key == "chunk_mib") {
        chunk_mib = std::stoll(val);
      } else if (key == "pool_mib") {
        pool_mib = std::stoll(val);
      } else if (key == "budget_mib") {
        budget_mib = std::stoll(val);
      } else if (key == "nopool") {
        nopool = val != "0";
      } else if (key == "reps") {
        reps = std::max<int64_t>(1, std::stoll(val));
      } else if (key == "warmup") {
        warmup = std::stoll(val);
      } else if (key == "rows") {
        row_limit = std::stoll(val);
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
    auto h_float   = read_base(
      first_existing(dir, {"sift_base.fbin", "sift10m_base.fbin", "gist_base.fbin", "base.fbin"}),
      row_limit,
      n_rows,
      dim);

    raft::resources res;
    auto stream = raft::resource::get_cuda_stream(res).get();
    // Raised once up front, so `persisting_l2_window` never owns the device-wide limit and one
    // worker's window ending cannot shrink another's.
    {
      int max_window = 0;
      RAFT_CUDA_TRY(cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxPersistingL2CacheSize, 0));
      if (max_window > 0) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(max_window));
        (void)cudaGetLastError();
      }
    }
    const double gbps = pinned_h2d_gbps(res);

    // The scoring operand exactly as `build_graph` makes it.
    rmm::device_uvector<half> d_half(n_rows * dim, stream);
    float scale = 1.0f;
    float peak  = 0.0f;
    {
      rmm::device_uvector<float> d_float(h_float.size(), stream);
      raft::update_device(d_float.data(), h_float.data(), h_float.size(), stream);
      peak  = finite_max_abs(res, d_float.data(), n_rows * dim);
      scale = half_cast_scale(peak);
      cast_to_half(res, d_float.data(), d_half.data(), n_rows * dim, scale);
      raft::resource::sync_stream(res);
    }
    rmm::device_uvector<float> d_norms(n_rows, stream);
    row_norms(d_half.data(), n_rows, dim, d_norms.data(), stream);
    auto data_view = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      d_half.data(), n_rows, dim);
    auto norms_view = raft::make_device_vector_view<const float, int64_t>(d_norms.data(), n_rows);

    std::vector<half> h_half;
    if (has_mode("host_half")) {
      h_half.resize(static_cast<size_t>(n_rows * dim));
      raft::update_host(h_half.data(), d_half.data(), h_half.size(), stream);
      raft::resource::sync_stream(res);
    }
    if (!has_mode("host_float") && !has_mode("host_float_maxabs")) {
      h_float.clear();
      h_float.shrink_to_fit();
    }

    // The in-core round 0, as `ball_carve` runs it.
    const int64_t max_leaf = params.max_leaf_size;
    const int64_t n_leaders =
      std::clamp<int64_t>(static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
                          params.fanout_level0,
                          std::min<int64_t>(params.max_leaders, n_rows));
    const round_config cfg0{static_cast<int64_t>(params.fanout_level0),
                            max_leaf,
                            std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
                            n_leaders};
    cpu_runs reference;
    std::vector<double> core_ms, core_d2h_ms;
    for (int64_t r = 0; r < warmup + reps; r++) {
      runs all(stream);
      all.members.resize(n_rows, stream);
      raft::linalg::map_offset(
        res,
        raft::make_device_vector_view<id_t, int64_t>(all.members.data(), n_rows),
        raft::cast_op<id_t>{});
      set_layout(res, all, std::vector<int64_t>{0, n_rows}, std::vector<int64_t>{0});
      raft::resource::sync_stream(res);
      auto t0 = clock_type::now();
      runs next(stream);
      assign_then_sort_round(res, data_view, norms_view, all, cfg0, params.seed, next);
      raft::resource::sync_stream(res);
      const double ms = ms_since(t0);
      t0              = clock_type::now();
      std::vector<id_t> h_members(next.members.size());
      raft::update_host(h_members.data(), next.members.data(), h_members.size(), stream);
      raft::resource::sync_stream(res);
      const double d2h = ms_since(t0);
      if (r >= warmup) {
        core_ms.push_back(ms);
        core_d2h_ms.push_back(d2h);
      }
      reference.h_members.assign(h_members.begin(), h_members.end());
      reference.h_offsets = next.h_offsets;
      reference.h_bucket.resize(next.count());
      std::iota(reference.h_bucket.begin(), reference.h_bucket.end(), int64_t{0});
    }
    const double compute_floor = median(core_ms);
    const double vec_bytes     = 2.0 * static_cast<double>(dim);
    std::cout << "  n=" << n_rows << " dim=" << dim << " fanout0=" << params.fanout_level0
              << " leaders=" << n_leaders << " buckets=" << reference.count()
              << " memberships=" << reference.total() << "\n  pinned H2D " << std::fixed
              << std::setprecision(1) << gbps << " GB/s; fp16 dataset " << std::setprecision(2)
              << static_cast<double>(n_rows) * vec_bytes / 1e9 << " GB, fp32 "
              << static_cast<double>(n_rows) * vec_bytes * 2 / 1e9 << " GB\n  in-core round 0 "
              << std::setprecision(1) << compute_floor << " ms (+ " << median(core_d2h_ms)
              << " ms to copy its buckets to the host)" << std::endl;

    if (!group_budgets_gib.empty()) {
      std::vector<int64_t> sizes(reference.count());
      for (int64_t r = 0; r < reference.count(); r++) {
        sizes[r] = reference.size_of(r);
      }
      std::sort(sizes.begin(), sizes.end());
      const double mean =
        static_cast<double>(reference.total()) / static_cast<double>(sizes.size());
      std::cout << std::setprecision(2) << "  bucket sizes: max " << sizes.back() << " ("
                << static_cast<double>(sizes.back()) / mean << "x mean), p99 "
                << sizes[sizes.size() * 99 / 100] << ", median " << sizes[sizes.size() / 2]
                << ", mean " << std::setprecision(0) << mean << ", min " << sizes.front()
                << std::endl;
      for (const double gib : group_budgets_gib) {
        const auto t0 = clock_type::now();
        const auto plan =
          plan_bucket_groups(params, n_rows, dim, reference, static_cast<int64_t>(gib * (1 << 30)));
        const double plan_ms = ms_since(t0);
        int64_t staged       = 0;
        for (const auto& g : plan.groups) {
          staged += g.n_unique;
        }
        std::cout << std::setprecision(2) << "  groups at " << gib << " GiB: " << plan.groups.size()
                  << " groups, largest " << plan.max_unique << " rows / " << plan.max_members
                  << " memberships, " << static_cast<double>(staged) / static_cast<double>(n_rows)
                  << " rows staged per point, planned in " << std::setprecision(1) << plan_ms
                  << " ms" << std::endl;
      }
    }

    auto same_runs = [](const cpu_runs& a, const cpu_runs& b) {
      return a.h_offsets == b.h_offsets && a.h_bucket == b.h_bucket && a.h_members == b.h_members;
    };
    // Points whose set of buckets differs between two carvings of the same leaders.
    auto points_differing = [&](const cpu_runs& a, const cpu_runs& b) -> int64_t {
      auto buckets_of = [&](const cpu_runs& r) {
        std::vector<std::vector<int64_t>> of(n_rows);
        for (int64_t k = 0; k < r.count(); k++) {
          for (int64_t i = r.h_offsets[k]; i < r.h_offsets[k + 1]; i++) {
            of[r.h_members[i]].push_back(k);
          }
        }
        return of;
      };
      const auto x = buckets_of(a);
      const auto y = buckets_of(b);
      int64_t n    = 0;
      for (int64_t p = 0; p < n_rows; p++) {
        n += x[p] != y[p] ? 1 : 0;
      }
      return n;
    };
    // Every result is held to the in-core buckets.
    auto matches = [&](const cpu_runs& got) {
      if (same_runs(got, reference)) { return true; }
      std::cout << "      MISMATCH: " << points_differing(got, reference) << " of " << n_rows
                << " points land in a different bucket set" << std::endl;
      return false;
    };
    // The plan and per-worker pool: from `chunk_mib` and `pool_mib` when given, else sized
    // automatically from the device budget.
    size_t free_bytes = 0, total_bytes = 0;
    RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    const int64_t budget = budget_mib > 0 ? budget_mib << 20 : static_cast<int64_t>(free_bytes / 2);
    auto size_for        = [&](int64_t input_bytes, int64_t n_workers) {
      if (chunk_mib > 0) {
        auto plan          = plan_round0(params, n_rows, dim, (chunk_mib << 20) / (dim * 2));
        const int64_t pool = pool_mib > 0 ? pool_mib << 20 : round0_worker_bytes(plan, input_bytes);
        return round0_sizing{std::move(plan), n_workers, pool};
      }
      auto sized = size_round0(params, n_rows, dim, input_bytes, budget, n_workers);
      if (pool_mib > 0) { sized.pool_bytes = pool_mib << 20; }
      return sized;
    };

    std::cout << "\n  mode         staging   workers    ms   x_incore  pcie_floor  x_floor   "
                 "h2d_GB/s  match"
              << std::endl;
    auto report = [&](const std::string& mode,
                      const std::string& staging,
                      int64_t n_workers,
                      double ms,
                      double floor_ms,
                      const round0_stats& st,
                      bool ok) {
      const double floor = std::max(compute_floor, floor_ms);
      std::cout << "  " << std::left << std::setw(13) << mode << std::setw(10) << staging
                << std::right << std::setw(7) << n_workers << std::setw(8) << std::setprecision(1)
                << ms << std::setw(10) << std::setprecision(2) << ms / compute_floor
                << std::setw(12) << std::setprecision(1) << floor_ms << std::setw(9)
                << std::setprecision(2) << ms / floor << std::setw(11) << std::setprecision(1)
                << (st.h2d_bytes > 0 ? static_cast<double>(st.h2d_bytes) / (ms * 1e6) : 0.0) << "  "
                << (ok ? "yes" : "NO") << std::endl;
      std::cout << "      last rep: " << st.n_chunks << " chunks of " << st.chunk_rows
                << " rows | summed over workers: stage " << std::setprecision(1) << st.stage_ms
                << ", h2d " << st.h2d_ms << ", compute " << st.compute_ms << ", d2h " << st.d2h_ms
                << ", finish " << st.finish_ms << " | finalize " << st.finalize_ms << std::endl;
      std::cout << "CSV_R0," << mode << "," << staging << "," << n_workers << ","
                << std::setprecision(2) << ms << "," << compute_floor << "," << floor_ms << ","
                << st.stage_ms << "," << st.h2d_ms << "," << st.compute_ms << "," << st.d2h_ms
                << "," << st.finalize_ms << "," << (ok ? 1 : 0) << std::endl;
    };

    auto sweep = [&](const std::string& mode,
                     const std::string& staging,
                     int64_t input_bytes,
                     double floor_ms,
                     auto&& make_source) {
      for (const int64_t serial : serials) {
        for (const int64_t n_workers : worker_counts) {
          if (serial == 0 && n_workers == 1) { continue; }
          const auto sized = size_for(input_bytes, n_workers);
          auto workers =
            make_ooc_workers(res, n_workers, nopool ? 0 : sized.pool_bytes * n_workers);
          const auto ws_start = clock_type::now();
          round0_workspace ws(sized.plan, workers, input_bytes);
          const double ws_ms = ms_since(ws_start);
          round0_stats st;
          round0_result result;
          std::vector<double> ms;
          double first_ms = 0.0;
          bool ok         = true;
          cpu_runs got;
          for (int64_t r = 0; r < warmup + reps; r++) {
            const auto t0 = clock_type::now();
            result =
              ooc_round0(params, sized.plan, make_source(), workers, ws, got, &st, serial != 0);
            const double t = ms_since(t0);
            if (r == 0) { first_ms = t; }
            if (r >= warmup) { ms.push_back(t); }
            ok = ok && matches(got);
          }
          report(
            serial != 0 ? mode : mode + "+free", staging, n_workers, median(ms), floor_ms, st, ok);
          std::cout << "      one-time: workspace " << std::setprecision(1) << ws_ms
                    << " ms, first call " << first_ms << " ms | pool " << (sized.pool_bytes >> 20)
                    << " MiB/worker | peak " << std::setprecision(6) << result.peak << " scale "
                    << result.scale << std::setprecision(1) << std::endl;
        }
      }
    };

    if (has_mode("device")) {
      sweep("device", "-", 0, 0.0, [&] { return round0_device_source{data_view, norms_view}; });
    }
    const double half_floor = static_cast<double>(n_rows) * vec_bytes / (gbps * 1e6);
    for (const auto& staging : stagings) {
      const bool pinned = staging == "pinned";
      if (has_mode("host_half")) {
        sweep("host_half", staging, sizeof(half), half_floor, [&] {
          return round0_host_source<half>{h_half.data(), false, 0.0f, pinned};
        });
      }
      // Scaled chunk by chunk, the peak reduced along the way.
      if (has_mode("host_float")) {
        sweep("host_float", staging, sizeof(float), 2 * half_floor, [&] {
          return round0_host_source<float>{h_float.data(), false, 0.0f, pinned};
        });
      }
      // The peak asserted, as `dataset_max_abs` does.
      if (has_mode("host_float_maxabs")) {
        sweep("host_float_ma", staging, sizeof(float), 2 * half_floor, [&] {
          return round0_host_source<float>{h_float.data(), false, peak, pinned};
        });
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "\nFAILED: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
