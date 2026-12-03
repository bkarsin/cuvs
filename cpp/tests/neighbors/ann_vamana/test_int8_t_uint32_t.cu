/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_vamana.cuh"

namespace cuvs::neighbors::vamana {

typedef AnnVamanaTest<float, int8_t, std::uint32_t> AnnVamanaTestI8_U32;
TEST_P(AnnVamanaTestI8_U32, AnnVamana) { this->testVamana(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaTest, AnnVamanaTestI8_U32, ::testing::ValuesIn(inputs));

typedef AnnVamanaGpipnnTest<int8_t, std::uint32_t> AnnVamanaGpipnnTestI8_U32;
TEST_P(AnnVamanaGpipnnTestI8_U32, BuildAndSerialize) { this->testBuildAndSerialize(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaGpipnnTest,
                        AnnVamanaGpipnnTestI8_U32,
                        ::testing::ValuesIn(gpipnn_inputs));

}  // namespace cuvs::neighbors::vamana
