/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_vamana.cuh"

namespace cuvs::neighbors::vamana {

typedef AnnVamanaTest<float, uint8_t, std::uint32_t> AnnVamanaTestU8_U32;
TEST_P(AnnVamanaTestU8_U32, AnnVamana) { this->testVamana(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaTest, AnnVamanaTestU8_U32, ::testing::ValuesIn(inputs));

typedef AnnVamanaGpipnnTest<uint8_t, std::uint32_t> AnnVamanaGpipnnTestU8_U32;
TEST_P(AnnVamanaGpipnnTestU8_U32, BuildAndSerialize) { this->testBuildAndSerialize(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaGpipnnTest,
                        AnnVamanaGpipnnTestU8_U32,
                        ::testing::ValuesIn(gpipnn_inputs));

}  // namespace cuvs::neighbors::vamana
