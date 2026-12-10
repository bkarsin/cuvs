/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Exact k-NN ground truth for a cuVS-Bench style dataset directory, by GPU brute force.
 *
 * Built the same way as the other programs here:
 *   cpp/bench/gpipnn/build_sift_bench.sh make_groundtruth
 *
 * Usage: gpipnn_make_groundtruth [dir] [key=value ...]
 *
 *   k=<n>            neighbours per query written to the output (default 100)
 *   bfk=<n>          neighbours requested from brute force (default k+1, see self-match below)
 *   self=0|1         drop the query's own base id from its list (default 1)
 *   selfoffset=<n>   query i is base row (selfoffset + i) (default 0)
 *   limit=<n>        use only the first n base rows (0 = all)
 *   out=<path>       output .ibin (default <dir><prefix>_groundtruth.ibin)
 *   base=<path> query=<path>   override the filename search
 *   compare=<path>   report per-row id-set overlap against an existing .ibin instead of
 *                    trusting the new result blindly; this is how the whole path was
 *                    validated against SIFT-1M's published ground truth
 *   verify=0|1       run the independent exactness check (default 1)
 *   metric=l2|cosine distance the ground truth is computed under (default l2). Cosine writes to
 *                    `<stem>_groundtruth_cosine.ibin` so it cannot clobber the L2 file.
 *   write=0|1        write the output file (default 1)
 *   qbatch=<n>       queries per brute-force call (default 128)
 *
 * ---------------------------------------------------------------------------------------------
 * The self-match
 *
 * When the queries are drawn from the base set -- as they are for SIFT10M here, where the
 * queries are the first 1000 base rows -- every query is its own exact nearest neighbour at
 * distance 0, and every method retrieves it at rank 0. Left in the ground truth it adds a free
 * hit to every result list, lifting every recall figure by about 1/k and compressing exactly the
 * differences a comparison is trying to resolve. So brute force is asked for k+1 neighbours and
 * the query's own id is removed, leaving k genuine neighbours. Searchers must apply the matching
 * filter to their own results; sift_bench.cu does that under `selfskip=1`.
 *
 * ---------------------------------------------------------------------------------------------
 * Why there is a second, independent check
 *
 * A k-NN list is only trustworthy if nothing closer was missed, which no amount of internal
 * consistency can show. `verify=1` therefore counts, for every query and over the whole base,
 * how many points lie strictly inside and how many lie within the list's last distance. If
 *
 *     count_lt <= k_effective <= count_le
 *
 * then no point outside the list is closer than its last member, i.e. the list is a valid exact
 * k-NN list (the slack is exactly the freedom ties allow). The counting kernel shares no code
 * with brute force, and for uint8-valued data it is exact in fp32: the largest possible squared
 * L2 distance is dim * 255^2, which for dim <= 258 stays under 2^24, so every partial sum is an
 * integer fp32 represents exactly.
 */

#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// Largest number of queries the verifier holds in shared memory per block. This is an upper
// bound, not the value used: the group must fit `group * dim * 4` bytes of dynamic shared
// memory, so `launch_count_within` steps it down by powers of two until it fits the device. A
// bigger group is strictly faster -- it is how many times the base is re-read -- so the dispatch
// always takes the largest that fits.
constexpr int64_t kQueryGroupMax = 32;
constexpr int64_t kVerifyBlocks  = 2048;
constexpr int kVerifyThreads     = 128;

struct options {
  std::string dir = "/media/data/datasets/sift10m/";
  std::string base_path;
  std::string query_path;
  std::string out_path;
  std::string compare_path;
  int64_t k                           = 100;
  int64_t bfk                         = 0;  // 0 -> k + (self ? 1 : 0)
  bool self_exclude                   = true;
  int64_t self_offset                 = 0;
  int64_t limit                       = 0;
  bool verify                         = true;
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded;
  bool write_out                      = true;
  int64_t qbatch                      = 128;
};

auto first_existing(const std::string& dir, std::initializer_list<const char*> names) -> std::string
{
  for (const auto* n : names) {
    const std::string p = dir + n;
    std::ifstream f(p, std::ios::binary);
    if (f) { return p; }
  }
  throw std::runtime_error("none of the candidate files exist under " + dir);
}

auto read_header(const std::string& path) -> std::pair<int64_t, int64_t>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  uint32_t h[2] = {0, 0};
  f.read(reinterpret_cast<char*>(h), sizeof(h));
  if (!f) { throw std::runtime_error("truncated header in " + path); }
  return {static_cast<int64_t>(h[0]), static_cast<int64_t>(h[1])};
}

/**
 * Streams a .fbin body straight to the device through a small staging buffer, so a 5.7 GB base
 * never needs a host copy of its own size.
 */
void load_fbin_to_device(
  const std::string& path, int64_t n_rows, int64_t n_cols, float* d_out, cudaStream_t stream)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  f.seekg(8);

  const int64_t chunk_rows = std::max<int64_t>(1, (256 << 20) / (n_cols * 4));
  std::vector<float> staging(static_cast<size_t>(chunk_rows) * n_cols);
  int64_t done = 0;
  while (done < n_rows) {
    const int64_t rows = std::min(chunk_rows, n_rows - done);
    f.read(reinterpret_cast<char*>(staging.data()),
           static_cast<std::streamsize>(rows * n_cols * sizeof(float)));
    if (!f) { throw std::runtime_error("truncated body in " + path); }
    RAFT_CUDA_TRY(cudaMemcpyAsync(d_out + done * n_cols,
                                  staging.data(),
                                  static_cast<size_t>(rows) * n_cols * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    done += rows;
  }
}

template <typename T>
auto read_bin(const std::string& path) -> std::pair<std::pair<int64_t, int64_t>, std::vector<T>>
{
  auto [n_rows, n_cols] = read_header(path);
  std::ifstream f(path, std::ios::binary);
  f.seekg(8);
  std::vector<T> data(static_cast<size_t>(n_rows) * n_cols);
  f.read(reinterpret_cast<char*>(data.data()),
         static_cast<std::streamsize>(data.size() * sizeof(T)));
  if (!f) { throw std::runtime_error("truncated body in " + path); }
  return {{n_rows, n_cols}, std::move(data)};
}

void write_ibin(const std::string& path,
                int64_t n_rows,
                int64_t n_cols,
                const std::vector<int32_t>& data)
{
  const std::string tmp = path + ".part";
  {
    std::ofstream f(tmp, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot write " + tmp); }
    const uint32_t h[2] = {static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n_cols)};
    f.write(reinterpret_cast<const char*>(h), sizeof(h));
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(int32_t)));
    if (!f) { throw std::runtime_error("write failed for " + tmp); }
  }
  std::remove(path.c_str());
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    throw std::runtime_error("cannot rename into place: " + path);
  }
}

// ---------------------------------------------------------------------------------------------
// Independent exactness check
// ---------------------------------------------------------------------------------------------

/**
 * For each of `n_queries` queries, counts base points whose squared L2 distance is strictly
 * below, and at most, that query's threshold.
 *
 * blockIdx.y selects a group of up to kGroup queries, held in shared memory; each thread
 * owns one base row at a time and scores it against the whole group from registers, so the base
 * is read once per group rather than once per query.
 *
 * Templated on the group size because `local_lt`, `local_le` and `acc` are register arrays and
 * so cannot be sized at runtime. See `launch_count_within` for how the instantiation is picked.
 */
/**
 * Half-width of the tie band the exactness check treats as equality, under cosine.
 *
 * The check recomputes every distance with its own kernel and compares against a threshold the
 * brute force produced, so the k-th kept row is compared against a value derived from itself by
 * a *different* summation. Under L2 that is harmless: SIFT's squared distances are integers in
 * the 1e5 range and the two paths agree exactly. Under cosine the distance is `1 - cos`, and on
 * the near neighbours that set the threshold `cos` is around 0.85, so the subtraction cancels
 * four significant digits and leaves the two paths disagreeing in the last few bits of a ~0.1
 * result. Measured worst case over cohere's 1000 queries: 1.10e-06.
 *
 * Without a band the k-th row fails its own `<=` test and `count_le` comes back at k-1, which
 * reads as "the ground truth is not exact" when nothing is wrong. 1e-5 is roughly ten times the
 * measured disagreement and orders of magnitude below the spacing between genuinely distinct
 * neighbours, so a real missing neighbour is still caught. The measured worst case is printed
 * immediately above this check, which is what to watch if a new dataset ever approaches it.
 */
inline constexpr float kCosineTieBand = 1e-5f;

template <int64_t kGroup>
__global__ void count_within_kernel(const float* __restrict__ base,
                                    int64_t n_rows,
                                    int64_t dim,
                                    const float* __restrict__ queries,
                                    int64_t n_queries,
                                    const float* __restrict__ thresholds,
                                    const float* __restrict__ base_inv_norms,
                                    const float* __restrict__ query_inv_norms,
                                    float tie_band,
                                    unsigned long long* __restrict__ count_lt,
                                    unsigned long long* __restrict__ count_le)
{
  extern __shared__ float q_shared[];  // [kGroup, dim]

  const int64_t q0    = static_cast<int64_t>(blockIdx.y) * kGroup;
  const int64_t n_grp = min(static_cast<int64_t>(kGroup), n_queries - q0);

  // Filled to the full `kGroup * dim` extent, not just `n_grp * dim`: the scoring loop below
  // runs to `kGroup` so that its bound is compile-time and it unrolls, which means a short last
  // group would otherwise score against uninitialized shared memory. Those lanes are discarded
  // by the `n_grp`-bounded reduction either way, but zeroing them makes that well-defined.
  for (int64_t i = threadIdx.x; i < kGroup * dim; i += blockDim.x) {
    q_shared[i] = i < n_grp * dim ? queries[q0 * dim + i] : 0.0f;
  }
  __syncthreads();

  unsigned int local_lt[kGroup];
  unsigned int local_le[kGroup];
  for (int64_t g = 0; g < kGroup; g++) {
    local_lt[g] = 0;
    local_le[g] = 0;
  }

  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < n_rows;
       row += stride) {
    const float* b = base + row * dim;
    float acc[kGroup];
    for (int64_t g = 0; g < kGroup; g++) {
      acc[g] = 0.0f;
    }
    if (base_inv_norms == nullptr) {
      for (int64_t j = 0; j < dim; j++) {
        const float bv = b[j];
        for (int64_t g = 0; g < kGroup; g++) {
          const float d = bv - q_shared[g * dim + j];
          acc[g] += d * d;
        }
      }
    } else {
      for (int64_t j = 0; j < dim; j++) {
        const float bv = b[j];
        for (int64_t g = 0; g < kGroup; g++) {
          acc[g] = fmaf(bv, q_shared[g * dim + j], acc[g]);
        }
      }
      const float rb = base_inv_norms[row];
      for (int64_t g = 0; g < kGroup; g++) {
        acc[g] = 1.0f - acc[g] * rb * query_inv_norms[min(q0 + g, n_queries - 1)];
      }
    }
    for (int64_t g = 0; g < n_grp; g++) {
      // Widened outwards on both sides, so a row only counts as strictly closer if it is closer
      // by more than the band, and still counts as within if it misses by less. At `tie_band`
      // zero this is the exact comparison it replaced.
      const float t = thresholds[q0 + g];
      local_lt[g] += acc[g] < t - tie_band ? 1u : 0u;
      local_le[g] += acc[g] <= t + tie_band ? 1u : 0u;
    }
  }

  for (int64_t g = 0; g < n_grp; g++) {
    unsigned long long lt = local_lt[g];
    unsigned long long le = local_le[g];
    for (int32_t s = 16; s > 0; s >>= 1) {
      lt += __shfl_down_sync(0xffffffffu, lt, s);
      le += __shfl_down_sync(0xffffffffu, le, s);
    }
    if ((threadIdx.x & 31u) == 0u) {
      atomicAdd(&count_lt[q0 + g], lt);
      atomicAdd(&count_le[q0 + g], le);
    }
  }
}

/**
 * Launches `count_within_kernel` with the largest query group whose shared memory fits, and
 * returns the group size it used.
 *
 * Two separate limits apply and both were previously ignored. A block gets 48 KB of dynamic
 * shared memory unless it asks for more via `cudaFuncSetAttribute`, and the most it can ask for
 * is `cudaDevAttrMaxSharedMemoryPerBlockOptin`, which is 99 KB on this card rather than the
 * 228 KB the architecture tables suggest. `kQueryGroupMax * dim * 4` exceeds 48 KB for any
 * `dim > 384`, so this check had been silently failing to run on everything wider than SIFT --
 * it came back as `cudaErrorInvalidValue` from the launch. Cohere's 768 needs 96 KB and fits the
 * opt-in; GIST's 960 needs 120 KB and does not, so it steps down to a group of 16 at 60 KB.
 */
template <int64_t kGroup>
auto launch_count_within(size_t optin_limit,
                         const float* base,
                         int64_t n_rows,
                         int64_t dim,
                         const float* queries,
                         int64_t n_queries,
                         const float* thresholds,
                         const float* base_inv_norms,
                         const float* query_inv_norms,
                         float tie_band,
                         unsigned long long* count_lt,
                         unsigned long long* count_le,
                         cudaStream_t stream) -> int64_t
{
  const size_t shmem = static_cast<size_t>(kGroup) * static_cast<size_t>(dim) * sizeof(float);
  if (shmem > optin_limit) {
    if constexpr (kGroup > 1) {
      return launch_count_within<kGroup / 2>(optin_limit,
                                             base,
                                             n_rows,
                                             dim,
                                             queries,
                                             n_queries,
                                             thresholds,
                                             base_inv_norms,
                                             query_inv_norms,
                                             tie_band,
                                             count_lt,
                                             count_le,
                                             stream);
    } else {
      throw std::runtime_error("dim too large to hold even one query in shared memory");
    }
  }

  auto kernel = count_within_kernel<kGroup>;
  if (shmem > 48 * 1024) {
    RAFT_CUDA_TRY(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shmem)));
  }
  const int64_t groups = (n_queries + kGroup - 1) / kGroup;
  const dim3 grid(static_cast<unsigned>(kVerifyBlocks), static_cast<unsigned>(groups));
  kernel<<<grid, kVerifyThreads, shmem, stream>>>(base,
                                                  n_rows,
                                                  dim,
                                                  queries,
                                                  n_queries,
                                                  thresholds,
                                                  base_inv_norms,
                                                  query_inv_norms,
                                                  tie_band,
                                                  count_lt,
                                                  count_le);
  RAFT_CUDA_TRY(cudaGetLastError());
  return kGroup;
}

/**
 * Reciprocal L2 norm of every row, for the cosine paths below.
 *
 * A zero row has no direction and gets a reciprocal of zero, which lands its cosine distance at
 * exactly 1 against everything -- the same convention the GPiPNN builder applies.
 */
__global__ void inv_row_norm_kernel(const float* __restrict__ data,
                                    int64_t n_rows,
                                    int64_t dim,
                                    float* __restrict__ out)
{
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_rows) { return; }
  const float* r = data + row * dim;
  float acc      = 0.0f;
  for (int64_t j = 0; j < dim; j++) {
    acc = fmaf(r[j], r[j], acc);
  }
  out[row] = acc > 0.0f ? rsqrtf(acc) : 0.0f;
}

/**
 * Distance from query `i` to base row `ids[i * width + j]`, recomputed from scratch.
 *
 * Squared L2 when the inverse-norm arrays are null, cosine otherwise. The cosine form is
 * `1 - <b,q>/(|b||q|)`, matching what `CosineExpanded` returns from brute force, so the deltas
 * this feeds remain a like-for-like comparison.
 */
__global__ void recompute_kernel(const float* __restrict__ base,
                                 int64_t dim,
                                 const float* __restrict__ queries,
                                 const int32_t* __restrict__ ids,
                                 int64_t width,
                                 int64_t n_entries,
                                 const float* __restrict__ base_inv_norms,
                                 const float* __restrict__ query_inv_norms,
                                 float* __restrict__ out)
{
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n_entries) { return; }
  const int64_t qi = e / width;
  const int64_t bi = static_cast<int64_t>(ids[e]);
  const float* q   = queries + qi * dim;
  const float* b   = base + bi * dim;
  if (base_inv_norms == nullptr) {
    float acc = 0.0f;
    for (int64_t j = 0; j < dim; j++) {
      const float d = b[j] - q[j];
      acc += d * d;
    }
    out[e] = acc;
  } else {
    float dot = 0.0f;
    for (int64_t j = 0; j < dim; j++) {
      dot = fmaf(b[j], q[j], dot);
    }
    out[e] = 1.0f - dot * base_inv_norms[bi] * query_inv_norms[qi];
  }
}

auto parse(int argc, char** argv) -> options
{
  options o;
  int positional = 0;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const auto eq       = a.find('=');
    if (eq == std::string::npos) {
      if (positional++ != 0) { throw std::runtime_error("unexpected positional: " + a); }
      o.dir = a;
      continue;
    }
    const std::string key = a.substr(0, eq);
    const std::string val = a.substr(eq + 1);
    if (key == "k") {
      o.k = std::stoll(val);
    } else if (key == "bfk") {
      o.bfk = std::stoll(val);
    } else if (key == "self") {
      o.self_exclude = val != "0";
    } else if (key == "selfoffset") {
      o.self_offset = std::stoll(val);
    } else if (key == "limit") {
      o.limit = std::stoll(val);
    } else if (key == "out") {
      o.out_path = val;
    } else if (key == "base") {
      o.base_path = val;
    } else if (key == "query") {
      o.query_path = val;
    } else if (key == "compare") {
      o.compare_path = val;
    } else if (key == "verify") {
      o.verify = val != "0";
    } else if (key == "metric") {
      if (val == "l2") {
        o.metric = cuvs::distance::DistanceType::L2Unexpanded;
      } else if (val == "l2expanded") {
        // For datasets whose `n_rows * dim` exceeds 2^31 elements, where the unexpanded kernel
        // faults. Only sensible for unit-scale data: the expanded form loses fp32 precision on
        // large magnitudes, which is why plain `l2` is the default.
        o.metric = cuvs::distance::DistanceType::L2Expanded;
      } else if (val == "cosine") {
        o.metric = cuvs::distance::DistanceType::CosineExpanded;
      } else {
        throw std::runtime_error("metric must be l2, l2expanded or cosine");
      }
    } else if (key == "write") {
      o.write_out = val != "0";
    } else if (key == "qbatch") {
      o.qbatch = std::stoll(val);
    } else {
      throw std::runtime_error("unknown option: " + key);
    }
  }
  if (o.dir.back() != '/') { o.dir += '/'; }
  return o;
}

}  // namespace

int main(int argc, char** argv)
{
  options opt;
  try {
    opt = parse(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "bad command line: " << e.what() << std::endl;
    return 2;
  }

  try {
    if (opt.base_path.empty()) {
      opt.base_path = first_existing(
        opt.dir, {"sift10m_base.fbin", "sift_base.fbin", "gist_base.fbin", "base.fbin"});
    }
    if (opt.query_path.empty()) {
      opt.query_path = first_existing(
        opt.dir, {"sift10m_query.fbin", "sift_query.fbin", "gist_query.fbin", "query.fbin"});
    }
    if (opt.out_path.empty()) {
      // Name the output after the base file, so a directory's convention is followed rather
      // than guessed.
      const auto slash  = opt.base_path.rfind('/');
      const auto stem   = opt.base_path.substr(slash + 1);
      const auto suffix = stem.find("_base.fbin");
      if (suffix == std::string::npos) { throw std::runtime_error("cannot derive out= from base"); }
      const std::string tag = opt.metric == cuvs::distance::DistanceType::CosineExpanded
                                ? "_groundtruth_cosine.ibin"
                                : "_groundtruth.ibin";
      opt.out_path          = opt.dir + stem.substr(0, suffix) + tag;
    }

    const auto base_shape = read_header(opt.base_path);
    int64_t n_rows        = base_shape.first;
    const int64_t dim     = base_shape.second;
    if (opt.limit > 0 && opt.limit < n_rows) { n_rows = opt.limit; }

    auto [q_shape, h_queries] = read_bin<float>(opt.query_path);
    const int64_t n_queries   = q_shape.first;
    if (q_shape.second != dim) { throw std::runtime_error("base/query dimension mismatch"); }

    const int64_t self_k = opt.self_exclude ? 1 : 0;
    const int64_t bfk    = opt.bfk > 0 ? opt.bfk : opt.k + self_k;
    if (bfk < opt.k + self_k) { throw std::runtime_error("bfk is too small for k plus self"); }
    if (bfk > n_rows) { throw std::runtime_error("bfk exceeds the base row count"); }

    std::cout << "base   " << opt.base_path << " [" << n_rows << " x " << dim << "]"
              << (opt.limit > 0 ? "  (limited)" : "") << std::endl;
    std::cout << "query  " << opt.query_path << " [" << n_queries << " x " << dim << "]"
              << std::endl;
    std::cout << "out    " << opt.out_path << "  k=" << opt.k << " bfk=" << bfk
              << " self_exclude=" << opt.self_exclude << " self_offset=" << opt.self_offset
              << std::endl;

    raft::resources res;
    auto stream = raft::resource::get_cuda_stream(res).get();

    rmm::device_uvector<float> d_base(static_cast<size_t>(n_rows) * dim, stream);
    load_fbin_to_device(opt.base_path, n_rows, dim, d_base.data(), stream);
    rmm::device_uvector<float> d_queries(h_queries.size(), stream);
    RAFT_CUDA_TRY(cudaMemcpyAsync(d_queries.data(),
                                  h_queries.data(),
                                  h_queries.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    std::cout << "  uploaded base and queries" << std::endl;

    auto base_view =
      raft::make_device_matrix_view<const float, int64_t>(d_base.data(), n_rows, dim);

    // For L2 the unexpanded form, not the expanded one: at SIFT's magnitudes the expanded
    // identity |x|^2 + |y|^2 - 2<x,y> loses enough fp32 precision to reorder near-ties, while the
    // direct form is exact for uint8-valued components. Cosine has no unexpanded variant and does
    // not need one -- it divides out the norms, so the cancellation that motivates the above
    // cannot arise.
    cuvs::neighbors::brute_force::index_params ip;
    ip.metric = opt.metric;

    // Reciprocal row norms for the cosine recompute and verification paths; null under L2, which
    // is how both kernels below select their metric.
    const bool cosine = opt.metric == cuvs::distance::DistanceType::CosineExpanded;
    // The expanded identity disagrees with the verifier's direct recompute in the last few bits,
    // exactly as cosine does, so it gets the same tie band; see `kCosineTieBand`.
    const bool l2_expanded = opt.metric == cuvs::distance::DistanceType::L2Expanded;
    rmm::device_uvector<float> d_base_inv(cosine ? n_rows : 0, stream);
    rmm::device_uvector<float> d_query_inv(cosine ? n_queries : 0, stream);
    if (cosine) {
      const int64_t t = 128;
      inv_row_norm_kernel<<<(n_rows + t - 1) / t, t, 0, stream>>>(
        d_base.data(), n_rows, dim, d_base_inv.data());
      inv_row_norm_kernel<<<(n_queries + t - 1) / t, t, 0, stream>>>(
        d_queries.data(), n_queries, dim, d_query_inv.data());
      RAFT_CUDA_TRY(cudaGetLastError());
      RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    }
    const float* base_inv  = cosine ? d_base_inv.data() : nullptr;
    const float* query_inv = cosine ? d_query_inv.data() : nullptr;
    auto index             = cuvs::neighbors::brute_force::build(res, ip, base_view);
    raft::resource::sync_stream(res);

    std::vector<int64_t> h_ids(static_cast<size_t>(n_queries) * bfk);
    std::vector<float> h_dists(static_cast<size_t>(n_queries) * bfk);

    cuvs::neighbors::brute_force::search_params sp;
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t q0 = 0; q0 < n_queries; q0 += opt.qbatch) {
      const int64_t nq = std::min(opt.qbatch, n_queries - q0);
      rmm::device_uvector<int64_t> d_ids(static_cast<size_t>(nq) * bfk, stream);
      rmm::device_uvector<float> d_dists(static_cast<size_t>(nq) * bfk, stream);
      cuvs::neighbors::brute_force::search(
        res,
        sp,
        index,
        raft::make_device_matrix_view<const float, int64_t>(d_queries.data() + q0 * dim, nq, dim),
        raft::make_device_matrix_view<int64_t, int64_t>(d_ids.data(), nq, bfk),
        raft::make_device_matrix_view<float, int64_t>(d_dists.data(), nq, bfk));
      raft::resource::sync_stream(res);
      RAFT_CUDA_TRY(cudaMemcpyAsync(&h_ids[q0 * bfk],
                                    d_ids.data(),
                                    d_ids.size() * sizeof(int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream));
      RAFT_CUDA_TRY(cudaMemcpyAsync(&h_dists[q0 * bfk],
                                    d_dists.data(),
                                    d_dists.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream));
      raft::resource::sync_stream(res);
      std::cout << "  searched " << (q0 + nq) << "/" << n_queries << " queries\r" << std::flush;
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "\n  brute force: " << std::fixed << std::setprecision(2)
              << std::chrono::duration<double>(t1 - t0).count() << " s" << std::endl;

    // -----------------------------------------------------------------------------------------
    // Structural checks on the raw brute-force output, before anything is removed
    // -----------------------------------------------------------------------------------------
    int64_t nonmonotone   = 0;
    int64_t out_of_range  = 0;
    int64_t duplicates    = 0;
    int64_t self_at_rank0 = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      std::unordered_set<int64_t> seen;
      for (int64_t j = 0; j < bfk; j++) {
        const int64_t id = h_ids[q * bfk + j];
        if (id < 0 || id >= n_rows) {
          out_of_range++;
          continue;
        }
        if (!seen.insert(id).second) { duplicates++; }
        if (j > 0 && h_dists[q * bfk + j] < h_dists[q * bfk + j - 1]) { nonmonotone++; }
      }
      if (opt.self_exclude && h_ids[q * bfk] == opt.self_offset + q) { self_at_rank0++; }
    }
    std::cout << "  checks: non-monotone " << nonmonotone << ", out-of-range " << out_of_range
              << ", duplicate ids " << duplicates << std::endl;
    if (opt.self_exclude) {
      std::cout << "  self-match found at rank 0 for " << self_at_rank0 << "/" << n_queries
                << " queries" << std::endl;
    }
    if (nonmonotone != 0 || out_of_range != 0 || duplicates != 0) {
      throw std::runtime_error("brute-force output failed the structural checks");
    }

    // -----------------------------------------------------------------------------------------
    // Self-exclusion and truncation to k
    // -----------------------------------------------------------------------------------------
    std::vector<int32_t> gt(static_cast<size_t>(n_queries) * opt.k);
    std::vector<float> gt_dist(static_cast<size_t>(n_queries) * opt.k);
    int64_t dropped = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      const int64_t self_id = opt.self_offset + q;
      int64_t w             = 0;
      for (int64_t j = 0; j < bfk && w < opt.k; j++) {
        const int64_t id = h_ids[q * bfk + j];
        if (opt.self_exclude && id == self_id) {
          dropped++;
          continue;
        }
        gt[q * opt.k + w]      = static_cast<int32_t>(id);
        gt_dist[q * opt.k + w] = h_dists[q * bfk + j];
        w++;
      }
      if (w != opt.k) { throw std::runtime_error("not enough neighbours after self-exclusion"); }
    }
    if (opt.self_exclude) {
      std::cout << "  removed the self-match from " << dropped << "/" << n_queries << " query lists"
                << std::endl;
      if (dropped != n_queries) {
        std::cout << "  WARNING: the self-match was absent from " << (n_queries - dropped)
                  << " lists" << std::endl;
      }
      int64_t residual = 0;
      for (int64_t q = 0; q < n_queries; q++) {
        for (int64_t j = 0; j < opt.k; j++) {
          if (gt[q * opt.k + j] == static_cast<int32_t>(opt.self_offset + q)) { residual++; }
        }
      }
      std::cout << "  rows still containing their own query id: " << residual << std::endl;
      if (residual != 0) { throw std::runtime_error("self-exclusion did not hold"); }
    }

    // -----------------------------------------------------------------------------------------
    // Distances of the kept ids, recomputed from scratch
    // -----------------------------------------------------------------------------------------
    {
      rmm::device_uvector<int32_t> d_gt(gt.size(), stream);
      rmm::device_uvector<float> d_re(gt.size(), stream);
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        d_gt.data(), gt.data(), gt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      const int64_t threads = 128;
      recompute_kernel<<<(static_cast<int64_t>(gt.size()) + threads - 1) / threads,
                         threads,
                         0,
                         stream>>>(d_base.data(),
                                   dim,
                                   d_queries.data(),
                                   d_gt.data(),
                                   opt.k,
                                   static_cast<int64_t>(gt.size()),
                                   base_inv,
                                   query_inv,
                                   d_re.data());
      std::vector<float> re(gt.size());
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        re.data(), d_re.data(), re.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      raft::resource::sync_stream(res);
      double worst = 0.0;
      for (size_t i = 0; i < re.size(); i++) {
        worst = std::max(worst, std::abs(static_cast<double>(re[i]) - gt_dist[i]));
      }
      std::cout << "  recomputed distances of all kept ids: max |delta| = " << std::scientific
                << worst << std::fixed << std::endl;
      // Non-decreasing along each row after removal, which removal cannot break but is free
      // to assert.
      int64_t bad = 0;
      for (int64_t q = 0; q < n_queries; q++) {
        for (int64_t j = 1; j < opt.k; j++) {
          if (gt_dist[q * opt.k + j] < gt_dist[q * opt.k + j - 1]) { bad++; }
        }
      }
      std::cout << "  non-decreasing distance check after removal: " << bad << " violations"
                << std::endl;
      if (bad != 0) { throw std::runtime_error("distances are not sorted"); }
    }

    // -----------------------------------------------------------------------------------------
    // Independent exactness check
    // -----------------------------------------------------------------------------------------
    if (opt.verify) {
      // The k-th kept distance bounds a list of k neighbours plus, where it was removed, the
      // self-match: that is how many points may lie within the threshold.
      std::vector<float> thresholds(n_queries);
      std::vector<int64_t> expect(n_queries);
      for (int64_t q = 0; q < n_queries; q++) {
        thresholds[q] = gt_dist[q * opt.k + opt.k - 1];
        expect[q]     = opt.k + (opt.self_exclude ? 1 : 0);
      }
      rmm::device_uvector<float> d_thr(n_queries, stream);
      rmm::device_uvector<unsigned long long> d_lt(n_queries, stream);
      rmm::device_uvector<unsigned long long> d_le(n_queries, stream);
      RAFT_CUDA_TRY(cudaMemcpyAsync(d_thr.data(),
                                    thresholds.data(),
                                    n_queries * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream));
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_lt.data(), 0, n_queries * sizeof(unsigned long long), stream));
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_le.data(), 0, n_queries * sizeof(unsigned long long), stream));

      int device = 0;
      RAFT_CUDA_TRY(cudaGetDevice(&device));
      int max_smem_opt_in = 0;
      RAFT_CUDA_TRY(
        cudaDeviceGetAttribute(&max_smem_opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
      const auto v0 = std::chrono::steady_clock::now();
      const auto group =
        launch_count_within<kQueryGroupMax>(static_cast<size_t>(max_smem_opt_in),
                                            d_base.data(),
                                            n_rows,
                                            dim,
                                            d_queries.data(),
                                            n_queries,
                                            d_thr.data(),
                                            base_inv,
                                            query_inv,
                                            (cosine || l2_expanded) ? kCosineTieBand : 0.0f,
                                            d_lt.data(),
                                            d_le.data(),
                                            stream);
      std::cout << "  verifier: query group " << group << ", "
                << (static_cast<size_t>(group) * dim * sizeof(float)) / 1024 << " KiB shared of "
                << max_smem_opt_in / 1024 << " KiB opt-in" << std::endl;
      std::vector<unsigned long long> lt(n_queries);
      std::vector<unsigned long long> le(n_queries);
      RAFT_CUDA_TRY(cudaMemcpyAsync(lt.data(),
                                    d_lt.data(),
                                    n_queries * sizeof(unsigned long long),
                                    cudaMemcpyDeviceToHost,
                                    stream));
      RAFT_CUDA_TRY(cudaMemcpyAsync(le.data(),
                                    d_le.data(),
                                    n_queries * sizeof(unsigned long long),
                                    cudaMemcpyDeviceToHost,
                                    stream));
      raft::resource::sync_stream(res);
      const auto v1 = std::chrono::steady_clock::now();

      int64_t failures = 0;
      int64_t tied     = 0;
      for (int64_t q = 0; q < n_queries; q++) {
        const auto need = static_cast<unsigned long long>(expect[q]);
        if (!(lt[q] <= need && need <= le[q])) {
          if (failures < 5) {
            std::cout << "    query " << q << ": count_lt=" << lt[q] << " count_le=" << le[q]
                      << " expected to bracket " << need << " (threshold " << thresholds[q] << ")"
                      << std::endl;
          }
          failures++;
        }
        if (le[q] > need) { tied++; }
      }
      std::cout << "  exactness check over " << n_rows << " base rows x " << n_queries
                << " queries in " << std::setprecision(2)
                << std::chrono::duration<double>(v1 - v0).count() << " s: " << failures
                << " failures, " << tied << " rows with a tie at the k-th distance" << std::endl;
      if (failures != 0) { throw std::runtime_error("the ground truth is not exact"); }
      std::cout << "  VERIFIED: no base point outside any list is closer than that list's last "
                   "member"
                << std::endl;
    }

    // -----------------------------------------------------------------------------------------
    // Optional comparison against an existing ground truth
    // -----------------------------------------------------------------------------------------
    if (!opt.compare_path.empty()) {
      auto [ref_shape, ref] = read_bin<int32_t>(opt.compare_path);
      const int64_t rk      = ref_shape.second;
      if (ref_shape.first != n_queries) {
        std::cout << "  compare: row count " << ref_shape.first << " != " << n_queries
                  << ", comparing the common prefix" << std::endl;
      }
      const int64_t rows = std::min(ref_shape.first, n_queries);
      for (int64_t kk : {int64_t{1}, int64_t{10}, int64_t{100}}) {
        if (kk > std::min(rk, opt.k)) { continue; }
        int64_t hits = 0;
        for (int64_t q = 0; q < rows; q++) {
          std::unordered_set<int32_t> truth;
          for (int64_t j = 0; j < kk; j++) {
            truth.insert(ref[q * rk + j]);
          }
          for (int64_t j = 0; j < kk; j++) {
            if (truth.count(gt[q * opt.k + j]) > 0) { hits++; }
          }
        }
        std::cout << "  compare vs " << opt.compare_path << ": agreement@" << kk << " = "
                  << std::setprecision(6)
                  << static_cast<double>(hits) / static_cast<double>(rows * kk) << std::endl;
      }
    }

    if (opt.write_out) {
      write_ibin(opt.out_path, n_queries, opt.k, gt);
      std::cout << "wrote " << opt.out_path << " [" << n_queries << " x " << opt.k << "] int32"
                << std::endl;
    } else {
      std::cout << "write=0, nothing written" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "\nFAILED: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
