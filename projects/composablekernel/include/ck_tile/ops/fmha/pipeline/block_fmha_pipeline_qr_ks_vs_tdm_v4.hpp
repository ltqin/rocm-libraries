// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_v4_policy.hpp"

namespace ck_tile {

// gfx125 forward pipeline for native 16-bit D128/V128 on the 128x128 tile. It shares
// qr_tdm_sched's problem, LDS arena, kernel paths and main loop; the online softmax is the
// policy's (see BlockFmhaPipelineQRKSVSTdmV4Policy).
template <typename Problem_,
          typename Policy_        = FmhaTdmV4PolicyFor<Problem_>,
          bool EnableVirtualSink_ = false>
struct BlockFmhaPipelineQRKSVSTdmV4
    : BlockFmhaPipelineQRKSVSTdmSched<Problem_, Policy_, EnableVirtualSink_>
{
    using Base = BlockFmhaPipelineQRKSVSTdmSched<Problem_, Policy_, EnableVirtualSink_>;
    using typename Base::Geometry;

    static constexpr const char* name = "qr_tdm_v4";

    static_assert(Geometry::kHeadDimQK == 128 && Geometry::kM == 128 && Geometry::kN == 128,
                  "qr_tdm_v4 supports the D128 128x128 tile only");
    static_assert(!EnableVirtualSink_, "qr_tdm_v4 has no virtual sink");
};

} // namespace ck_tile
