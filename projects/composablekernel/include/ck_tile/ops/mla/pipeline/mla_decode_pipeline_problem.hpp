// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// The tile of a workgroup.
// kM0: rows, a row being one head of one query token
// kN0: tokens a wave takes at once
// kHdimV: latent dims, which are V; kHdimQK: latent and rope dims
template <index_t kBlockSize_, index_t kM0_, index_t kN0_, index_t kHdimV_, index_t kHdimQK_>
struct TileMlaDecodeShape
{
    static constexpr index_t kBlockSize = kBlockSize_;
    static constexpr index_t kM0        = kM0_;
    static constexpr index_t kN0        = kN0_;
    static constexpr index_t kHdimV     = kHdimV_;
    static constexpr index_t kHdimQK    = kHdimQK_;
};

template <typename QDataType_,
          typename KVDataType_,
          typename PDataType_,
          typename ODataType_,
          typename LSEDataType_,
          typename Shape_>
struct MlaDecodePipelineProblem
{
    using QDataType   = remove_cvref_t<QDataType_>;
    using KVDataType  = remove_cvref_t<KVDataType_>;
    using PDataType   = remove_cvref_t<PDataType_>;
    using ODataType   = remove_cvref_t<ODataType_>;
    using LSEDataType = remove_cvref_t<LSEDataType_>;
    using Shape       = remove_cvref_t<Shape_>;
};

} // namespace ck_tile
