/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * What HashPrune's out-of-core front half costs: hashed leaf records reduced on the device, one
 * leaf batch at a time, against the in-core leaf join and merge.
 *
 * Builds the scoring operand and carves once, then runs
 *
 *   in-core   sketches over the dataset, then `leaf_pick_range` + `hash_prune_merge` per batch
 *   reduced   `for_each_reduced_batch`: per-batch sketches and hashed records, sorted and reduced
 *             on the device, each batch then merged into device reservoirs
 *
 * and checks the two reservoirs agree slot for slot. The reduced batches are what would cross
 * PCIe to a host merge, so their size is reported with the transfer time it implies.
 *
 * Build: BUILD_DIR=cpp/build-2702 cpp/bench/gpipnn/build_sift_bench.sh hash_records
 * Usage: gpipnn_hash_records [dataset_dir] [key=value ...]
 *
 *   members=<a,b,..>  members per reduced batch; 0 is `hashed_batch_max_members` (default 0)
 *   reps=<n>          timed repeats of each path after one warm-up (default 2)
 *   pcie_gbs=<x>      D2H rate the transfer estimate assumes, GB/s (default 56)
 *   host_threads=<a,b,..>  also merge on the host at each thread count, batches copied to pinned
 *                     memory first; checked slot for slot against the in-core reservoirs
 *   breakdown=1       time the pieces of the hashed leaf join separately
 *   backhalf=1        run `build_graph_from_leaves` and `build_graph_from_leaves_out_of_core` on
 *                     fresh carves and compare their graphs; timed=1 also syncs the device phases
 *                     of the out-of-core one to time them, which costs it some overlap
 *   witness=<n>       index_params::max_witnesses for the back halves (default 0)
 *   merge_threads=<n> host merge threads of the out-of-core back half (default: all cores but 1)
 *   host_ballast_gib=<x>  hold x GiB of touched host memory for the whole run, as a caller's
 *                     own host-resident dataset would
 *   early_pin=1       start pinning the back half's staging and allocating its host reservoirs
 *                     before the carve, as `build_graph` does, instead of when the back half
 *                     starts
 *   rows=<n>          truncate the dataset
 *   mc, degree, fanout=<a>x<b>, leafk, hb, leaf, minleaf   the matching index_params fields
 */

#include "../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/hash_records.cuh"
#include "../../src/neighbors/detail/gpipnn/out_of_core/host_hash_prune.cuh"

#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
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

auto parse_list(const std::string& s) -> std::vector<int64_t>
{
  std::vector<int64_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) { out.push_back(std::stoll(item)); }
  }
  return out;
}

using clock_type = std::chrono::steady_clock;
auto ms_since(clock_type::time_point t0) -> double
{
  return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

/** Slots where two reservoirs disagree: a differing fill, or a differing entry below the fill. */
struct slot_mismatch {
  const id_t* a_ids;
  const float* a_dists;
  const uint16_t* a_hashes;
  const uint32_t* a_counts;
  const id_t* b_ids;
  const float* b_dists;
  const uint16_t* b_hashes;
  const uint32_t* b_counts;
  int64_t l_max;

  __device__ auto operator()(int64_t s) const -> int64_t
  {
    const int64_t p = s / l_max;
    const int64_t j = s - p * l_max;
    if (a_counts[p] != b_counts[p]) { return j == 0 ? 1 : 0; }
    if (j >= static_cast<int64_t>(a_counts[p])) { return 0; }
    return (a_ids[s] != b_ids[s] || a_dists[s] != b_dists[s] || a_hashes[s] != b_hashes[s]) ? 1 : 0;
  }
};

auto count_mismatches(raft::resources const& res,
                      const gp::detail::accumulator& a,
                      const gp::detail::accumulator& b,
                      int64_t n_rows) -> int64_t
{
  const slot_mismatch op{a.ids.data(),
                         a.dists.data(),
                         a.hashes.data(),
                         a.counts.data(),
                         b.ids.data(),
                         b.dists.data(),
                         b.hashes.data(),
                         b.counts.data(),
                         a.l_max};
  return thrust::transform_reduce(raft::resource::get_thrust_policy(res),
                                  thrust::counting_iterator<int64_t>(0),
                                  thrust::counting_iterator<int64_t>(n_rows * a.l_max),
                                  op,
                                  int64_t{0},
                                  thrust::plus<int64_t>());
}

/** Largest leaf, which is how far a batch can overshoot its member cap. */
auto max_leaf_members(const gp::detail::runs& leaves) -> int64_t
{
  int64_t m = 0;
  for (int64_t i = 0; i < leaves.count(); i++) {
    m = std::max(m, leaves.size_of(i));
  }
  return m;
}

}  // namespace

int main(int argc, char** argv)
{
  std::string dir = "/media/data/datasets/sift/";
  gp::index_params params;
  std::vector<int64_t> member_caps{0};
  int64_t reps            = 2;
  int64_t row_limit       = 0;
  double pcie_gbs         = 56.0;
  bool breakdown          = false;
  bool backhalf           = false;
  bool timed_device       = false;
  int64_t merge_threads   = 0;
  double host_ballast_gib = 0.0;
  bool early_pin          = false;
  std::vector<int64_t> host_threads;
  int positional = 0;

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
      } else if (key == "members") {
        member_caps = parse_list(val);
      } else if (key == "reps") {
        reps = std::max<int64_t>(1, std::stoll(val));
      } else if (key == "pcie_gbs") {
        pcie_gbs = std::stod(val);
      } else if (key == "rows") {
        row_limit = std::stoll(val);
      } else if (key == "backhalf") {
        backhalf = std::stoll(val) != 0;
      } else if (key == "timed") {
        timed_device = std::stoll(val) != 0;
      } else if (key == "early_pin") {
        early_pin = std::stoll(val) != 0;
      } else if (key == "host_ballast_gib") {
        host_ballast_gib = std::stod(val);
      } else if (key == "merge_threads") {
        merge_threads = std::stoll(val);
      } else if (key == "witness") {
        params.max_witnesses = as_u32();
      } else if (key == "host_threads") {
        host_threads = parse_list(val);
      } else if (key == "breakdown") {
        breakdown = std::stoll(val) != 0;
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

    using namespace gp::detail;
    raft::resources res;
    auto stream = raft::resource::get_cuda_stream(res);

    rmm::device_uvector<half> half_data(n_rows * dim, stream);
    rmm::device_uvector<float> norms(n_rows, stream);
    {
      rmm::device_uvector<float> d_base(host_base.size(), stream);
      raft::update_device(d_base.data(), host_base.data(), host_base.size(), stream.get());
      const float scale = half_cast_scale(finite_max_abs(res, d_base.data(), n_rows * dim));
      cast_to_half(res, d_base.data(), half_data.data(), n_rows * dim, scale);
      row_norms(half_data.data(), n_rows, dim, norms.data(), stream.get());
      raft::resource::sync_stream(res);
    }
    host_base.clear();
    host_base.shrink_to_fit();
    auto scoring = raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      half_data.data(), n_rows, dim);
    auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

    auto t0 = clock_type::now();
    carve_stats cstats;
    auto leaves = ball_carve(res, scoring, norms_view, params, cstats);
    raft::resource::sync_stream(res);
    std::cout << "  carve " << std::fixed << std::setprecision(1) << ms_since(t0) << " ms, "
              << leaves.count() << " leaves, " << leaves.total() << " memberships" << std::endl;

    const auto k         = static_cast<int64_t>(params.leaf_degree);
    const auto hash_bits = static_cast<int32_t>(params.hash_bits);
    const int64_t l_max  = params.max_candidates;

    // In-core reference, as `build_graph_from_leaves` runs it.
    auto ref = make_accumulator(res, n_rows, l_max);
    {
      double best_sketch = 1e30, best_leaf = 1e30, best_merge = 1e30;
      int64_t n_batches = 0, n_records = 0;
      for (int64_t rep = 0; rep <= reps; rep++) {
        ref = make_accumulator(res, n_rows, l_max);
        raft::resource::sync_stream(res);
        double sketch_ms = 0, leaf_ms = 0, merge_ms = 0;
        t0            = clock_type::now();
        auto sketches = compute_sketches(res, scoring, hash_bits, params.seed + 7);
        raft::resource::sync_stream(res);
        sketch_ms = ms_since(t0);
        auto sketches_view =
          raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
        rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);
        const int64_t max_members = leaf_batch_max_members(params, n_rows, k);
        n_batches                 = 0;
        n_records                 = 0;
        for (int64_t lo = 0; lo < leaves.count();) {
          int64_t hi = lo, members = 0;
          while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
            members += leaves.size_of(hi);
            hi++;
          }
          t0           = clock_type::now();
          auto records = leaf_pick_range(res, scoring, norms_view, leaves, k, lo, hi);
          raft::resource::sync_stream(res);
          leaf_ms += ms_since(t0);
          n_records += records.n_valid;
          t0 = clock_type::now();
          hash_prune_merge(res, sketches_view, records, params, row_begin, ref);
          raft::resource::sync_stream(res);
          merge_ms += ms_since(t0);
          lo = hi;
          n_batches++;
        }
        if (rep == 0) { continue; }
        best_sketch = std::min(best_sketch, sketch_ms);
        best_leaf   = std::min(best_leaf, leaf_ms);
        best_merge  = std::min(best_merge, merge_ms);
      }
      std::cout << std::setprecision(1) << "  in-core: " << n_batches << " batches, " << n_records
                << " records | sketch " << best_sketch << " ms, leaf join " << best_leaf
                << " ms, merge " << best_merge << " ms, total "
                << best_sketch + best_leaf + best_merge << " ms" << std::endl;
    }

    if (breakdown) {
      const int64_t max_members = hashed_batch_max_members(params, n_rows, k);
      auto planes               = make_sketch_planes(res, dim, hash_bits, params.seed + 7);
      double sel_plain = 0, sel_slots = 0, sketch = 0, emit = 0, plain_emit = 0;
      auto lap = [&](double& into) {
        raft::resource::sync_stream(res);
        into += ms_since(t0);
        t0 = clock_type::now();
      };
      for (int64_t lo = 0; lo < leaves.count();) {
        int64_t hi = lo, members = 0;
        while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
          members += leaves.size_of(hi);
          hi++;
        }
        t0 = clock_type::now();
        {
          auto s = leaf_range_select(res, scoring, norms_view, leaves, k, lo, hi, false);
          lap(sel_plain);
        }
        {
          auto r = leaf_pick_range(res, scoring, norms_view, leaves, k, lo, hi);
          lap(plain_emit);
        }
        auto s = leaf_range_select(res, scoring, norms_view, leaves, k, lo, hi, true);
        lap(sel_slots);
        rmm::device_uvector<float> sk(s.n_members * hash_bits, stream);
        sketch_rows(res,
                    scoring,
                    leaves.members.data() + s.base,
                    s.n_members,
                    planes.data(),
                    hash_bits,
                    sk.data());
        lap(sketch);
        auto r =
          leaf_pick_hashed(res, scoring, norms_view, leaves, k, lo, hi, planes.data(), hash_bits);
        lap(emit);
        lo = hi;
      }
      std::cout << std::setprecision(1) << "  breakdown: select " << sel_plain
                << " ms, select+slots " << sel_slots << " ms, member sketches " << sketch
                << " ms | leaf_pick_range " << plain_emit << " ms, leaf_pick_hashed " << emit
                << " ms" << std::endl;
    }

    for (int64_t cap : member_caps) {
      const int64_t max_members = cap > 0 ? cap : hashed_batch_max_members(params, n_rows, k);
      reduce_stats best;
      double best_total  = 1e30;
      int64_t mismatches = -1;
      for (int64_t rep = 0; rep <= reps; rep++) {
        auto acc = make_accumulator(res, n_rows, l_max);
        raft::resource::sync_stream(res);
        reduce_stats st;
        st.timed = true;
        t0       = clock_type::now();
        for_each_reduced_batch(
          res,
          scoring,
          norms_view,
          leaves,
          params,
          max_members,
          [&](const reduced_records& b) { merge_reduced(res, b, hash_bits, acc); },
          &st);
        raft::resource::sync_stream(res);
        const double total = ms_since(t0);
        if (rep == 0) {
          mismatches = count_mismatches(res, ref, acc, n_rows);
          continue;
        }
        if (total < best_total) {
          best_total = total;
          best       = st;
        }
      }
      const double ratio =
        static_cast<double>(best.n_entries) / static_cast<double>(best.n_records);
      const double d2h_gb =
        (static_cast<double>(best.n_entries) * 10.0 + static_cast<double>(best.n_runs) * 12.0) /
        1e9;
      const double raw_gb = static_cast<double>(best.n_records) * 10.0 / 1e9;
      std::cout << std::setprecision(1) << "  reduced (" << max_members
                << " members/batch): " << best.n_batches << " batches | hashed leaf join "
                << best.pick_ms << " ms, reduce " << best.reduce_ms << " ms, device merge "
                << best.sink_ms << " ms, total " << best_total << " ms" << std::endl;
      std::cout << std::setprecision(3) << "      records " << best.n_records << " -> entries "
                << best.n_entries << " (" << ratio << "), runs " << best.n_runs << " | D2H "
                << d2h_gb << " GB (unreduced " << raw_gb << " GB), " << std::setprecision(1)
                << d2h_gb / pcie_gbs * 1e3 << " ms at " << pcie_gbs
                << " GB/s | mismatched slots vs in-core: " << mismatches << std::endl;
    }
    for (int64_t n_threads : host_threads) {
      const int64_t max_members =
        member_caps.front() > 0 ? member_caps.front() : hashed_batch_max_members(params, n_rows, k);
      t0                    = clock_type::now();
      auto host             = make_host_accumulator(n_rows, l_max, static_cast<int>(n_threads));
      const double alloc_ms = ms_since(t0);
      auto scratch = make_host_merge_scratch(static_cast<int>(n_threads), hash_bits, l_max);
      host_reduced_batch staged;
      {
        // A batch emits at most two records per selection, so this is the most it can keep.
        const int64_t bound = (max_members + max_leaf_members(leaves)) * k * 2;
        staged.owners.reserve(bound);
        staged.offsets.reserve(bound + 1);
        staged.ids.reserve(bound);
        staged.dists.reserve(bound);
        staged.hashes.reserve(bound);
      }
      reduce_stats st;
      st.timed      = true;
      double d2h_ms = 0, merge_ms = 0;
      t0 = clock_type::now();
      for_each_reduced_batch(
        res,
        scoring,
        norms_view,
        leaves,
        params,
        max_members,
        [&](const reduced_records& b) {
          auto t1 = clock_type::now();
          copy_reduced_to_host(res, b, staged);
          d2h_ms += ms_since(t1);
          t1 = clock_type::now();
          host_merge_batch(staged, host, scratch);
          merge_ms += ms_since(t1);
        },
        &st);
      const double total = ms_since(t0);

      // Slot-for-slot against the in-core reservoirs, a slab of rows at a time.
      int64_t mismatches = 0;
      const int64_t slab = 1 << 20;
      std::vector<uint32_t> want_counts(n_rows);
      raft::update_host(want_counts.data(), ref.counts.data(), n_rows, stream.get());
      std::vector<id_t> w_ids(slab * l_max);
      std::vector<float> w_dists(slab * l_max);
      std::vector<uint16_t> w_hashes(slab * l_max);
      for (int64_t lo = 0; lo < n_rows; lo += slab) {
        const int64_t n = std::min(slab, n_rows - lo);
        raft::update_host(w_ids.data(), ref.ids.data() + lo * l_max, n * l_max, stream.get());
        raft::update_host(w_dists.data(), ref.dists.data() + lo * l_max, n * l_max, stream.get());
        raft::update_host(w_hashes.data(), ref.hashes.data() + lo * l_max, n * l_max, stream.get());
        raft::resource::sync_stream(res);
        for (int64_t p = lo; p < lo + n; p++) {
          if (host.counts[p] != want_counts[p]) {
            mismatches++;
            continue;
          }
          for (int64_t j = 0; j < want_counts[p]; j++) {
            const int64_t s = p * l_max + j;
            const int64_t w = (p - lo) * l_max + j;
            if (host.ids[s] != w_ids[w] || host.dists[s] != w_dists[w] ||
                host.hashes[s] != w_hashes[w]) {
              mismatches++;
            }
          }
        }
      }

      const double gb =
        (static_cast<double>(st.n_entries) * 10.0 + static_cast<double>(st.n_runs) * 12.0) / 1e9;
      std::cout << std::setprecision(1) << "  host merge, " << n_threads << " threads ("
                << st.n_batches << " batches): merge " << merge_ms
                << " ms = " << std::setprecision(0)
                << static_cast<double>(st.n_entries) / merge_ms / 1e3 << " M entries/s, "
                << static_cast<double>(st.n_runs) / merge_ms / 1e3 << " M runs/s | D2H "
                << std::setprecision(1) << d2h_ms << " ms (" << gb / d2h_ms * 1e3
                << " GB/s) | device " << st.pick_ms + st.reduce_ms << " ms | serial total " << total
                << " ms | reservoir alloc " << alloc_ms
                << " ms | mismatched vs in-core: " << mismatches << std::endl;
    }
    std::vector<char> host_ballast(static_cast<size_t>(host_ballast_gib * (1 << 30)));
    for (size_t off = 0; off < host_ballast.size(); off += 4096) {
      host_ballast[off] = 1;
    }
    if (backhalf) {
      // Both back halves consume their leaves, and carving is deterministic, so each gets a
      // fresh carve of its own.
      const int64_t degree = params.graph_degree;
      auto d_graph         = raft::make_device_matrix<id_t, int64_t>(res, n_rows, degree);
      {
        auto l = ball_carve(res, scoring, norms_view, params, cstats);
        raft::resource::sync_stream(res);
        t0 = clock_type::now();
        build_graph_from_leaves(res, params, scoring, norms_view, l, d_graph.view());
        raft::resource::sync_stream(res);
        std::cout << std::setprecision(1) << "  in-core back half: " << ms_since(t0) << " ms"
                  << std::endl;
      }
      std::vector<id_t> want(static_cast<size_t>(n_rows) * degree);
      raft::update_host(want.data(), d_graph.data_handle(), want.size(), stream.get());
      raft::resource::sync_stream(res);

      std::vector<id_t> got(static_cast<size_t>(n_rows) * degree);
      ooc_back_half_stats bs;
      bs.hash_prune.device.timed = timed_device;
      {
        // With early_pin the block pins during the carve, as `build_graph`'s host path has it.
        std::optional<pinned_arena> arena;
        std::optional<host_accumulator_prefetch> reservoirs;
        if (early_pin) {
          arena.emplace(ooc_back_half_pinned_bytes(params, n_rows, params.max_leaf_size));
          reservoirs.emplace(n_rows, params.max_candidates, default_host_threads());
        }
        auto l = ball_carve(res, scoring, norms_view, params, cstats);
        raft::resource::sync_stream(res);
        t0 = clock_type::now();
        build_graph_from_leaves_out_of_core(
          res,
          params,
          scoring,
          norms_view,
          l,
          raft::make_host_matrix_view<id_t, int64_t>(got.data(), n_rows, degree),
          &bs,
          static_cast<int>(merge_threads),
          arena.has_value() ? &*arena : nullptr,
          reservoirs.has_value() ? &*reservoirs : nullptr);
        std::cout << std::setprecision(1) << "  out-of-core back half: " << ms_since(t0) << " ms ("
                  << bs.wall_ms << " before its teardown)"
                  << " | graph identical to in-core: " << (got == want ? "yes" : "NO") << std::endl;
      }
      const auto& h = bs.hash_prune;
      std::cout << std::setprecision(1) << "    HashPrune " << h.wall_ms << " ms ("
                << h.device.n_batches << " batches): reservoir alloc " << h.alloc_ms
                << " (merge waited " << h.alloc_wait_ms << "), pin wait " << h.pin_wait_ms
                << ", device blocked on host merge " << h.slot_wait_ms << ", host merge "
                << h.merge_ms << ", merge idle " << h.merge_idle_ms << ", prune order "
                << h.order_ms;
      if (h.device.timed) {
        std::cout << " | device: hashed leaf join " << h.device.pick_ms << ", reduce "
                  << h.device.reduce_ms;
      }
      std::cout << std::endl;
      std::cout << std::setprecision(1) << "    between stages: release " << bs.release_ms
                << " ms, staged prune workspace " << bs.setup_ms << " ms" << std::endl;
      const auto& p = bs.prune;
      std::cout << std::setprecision(1) << "    staged prune " << p.wall_ms << " ms ("
                << p.n_batches << " batches, " << std::setprecision(2)
                << static_cast<double>(p.staged_rows) / static_cast<double>(n_rows)
                << " rows staged per row): plan wait " << std::setprecision(1) << p.plan_ms
                << ", gather " << p.gather_ms << ", device wait " << p.wait_ms << ", place "
                << p.place_ms << " | H2D " << p.h2d_ms << ", kernel " << p.kernel_ms << ", D2H "
                << p.d2h_ms << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
