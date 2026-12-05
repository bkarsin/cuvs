/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_vamana.cuh"

namespace cuvs::neighbors::vamana {

namespace {
auto make_gpipnn_dataset(raft::resources const& res, int64_t n_rows, int64_t dim)
{
  auto dataset = raft::make_device_matrix<float, int64_t>(res, n_rows, dim);
  raft::random::RngState r(1234ULL);
  generate_vamana_data<float>(res, r, dataset.data_handle(), dataset.size());
  return dataset;
}
}  // namespace

TEST(AnnVamanaGpipnn, RejectsHostDataset)
{
  if (!cuvs::neighbors::experimental::gpipnn::is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto dataset   = make_gpipnn_dataset(res, 1000, 16);
  auto h_dataset = raft::make_host_matrix<float, int64_t>(1000, 16);
  raft::copy(h_dataset.data_handle(),
             dataset.data_handle(),
             dataset.size(),
             raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);

  vamana::index_params params;
  params.graph_build_params = graph_build_params::gpipnn_params{};
  EXPECT_THROW(vamana::build(res, params, raft::make_const_mdspan(h_dataset.view())),
               std::exception);
}

TEST(AnnVamanaGpipnn, VamanaGraphDegreeTakesPrecedence)
{
  if (!cuvs::neighbors::experimental::gpipnn::is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto dataset = make_gpipnn_dataset(res, 1000, 16);

  graph_build_params::gpipnn_params gpipnn_params;
  gpipnn_params.graph_degree = 16;
  vamana::index_params params;
  params.graph_degree       = 32;
  params.graph_build_params = gpipnn_params;

  auto index = vamana::build(res, params, raft::make_const_mdspan(dataset.view()));
  CheckGpipnnGraph(res, index, AnnVamanaGpipnnInputs{1000, 16, 32});
}

TEST(AnnVamanaGpipnn, IgnoresInsertionParams)
{
  if (!cuvs::neighbors::experimental::gpipnn::is_supported()) { GTEST_SKIP(); }
  raft::resources res;
  auto dataset = make_gpipnn_dataset(res, 1000, 16);

  // Both values fail Vamana insertion's validation; GPiPNN only warns that they are ignored.
  vamana::index_params params;
  params.graph_degree       = 32;
  params.visited_size       = 16;
  params.vamana_iters       = 0.5;
  params.graph_build_params = graph_build_params::gpipnn_params{};

  auto index = vamana::build(res, params, raft::make_const_mdspan(dataset.view()));
  CheckGpipnnGraph(res, index, AnnVamanaGpipnnInputs{1000, 16, 32});
}

typedef AnnVamanaTest<float, float, std::uint32_t> AnnVamanaTestF_U32;
TEST_P(AnnVamanaTestF_U32, AnnVamana) { this->testVamana(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaTest, AnnVamanaTestF_U32, ::testing::ValuesIn(inputs));

typedef AnnVamanaGpipnnTest<float, std::uint32_t> AnnVamanaGpipnnTestF_U32;
TEST_P(AnnVamanaGpipnnTestF_U32, BuildAndSerialize) { this->testBuildAndSerialize(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaGpipnnTest,
                        AnnVamanaGpipnnTestF_U32,
                        ::testing::ValuesIn(gpipnn_inputs));

}  // namespace cuvs::neighbors::vamana
