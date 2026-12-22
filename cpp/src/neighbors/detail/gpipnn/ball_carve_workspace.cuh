/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

struct BallCarveRound {
    // std::vector<cand ids>; // list of candidate ids in the ball
    // size_t round; round to be executed => functions can index into BallCarveWorkspace.round_configs to get the round config to be executed
};

struct BallCarveWorkspace {
    // std::vector<Round> round_configs (can be empty)
    // Round default round_config
    // unordered set <BallCarveRound>
};