// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode.hpp"

#include "ck_tile/host.hpp"
#include "ck_tile/ops/mla.hpp"

namespace {

using Shape    = ck_tile::TileMlaDecodeShape<128, kMlaRowsPerTile, 32, kMlaHdimV, kMlaHdimQK>;
using Problem  = ck_tile::MlaDecodePipelineProblem<ck_tile::bf16_t, // Q
                                                   ck_tile::bf16_t, // KV
                                                   ck_tile::bf16_t, // P
                                                   ck_tile::bf16_t, // O
                                                   float,           // LSE
                                                   Shape>;
using Pipeline = ck_tile::MlaDecodePipelineTdm<Problem>;
using Kernel   = ck_tile::MlaDecodeKernel<Pipeline>;

// A workgroup takes a CU's LDS, so a wave has all VGPRs of its SIMD.
using Attr = ck_tile::kernel_attr_for<ck_tile::gfx125_t, ck_tile::kernel_attr_max_waves_per_eu<1>>;

} // namespace

mla_decode_limits mla_decode_get_limits()
{
    int device = 0;
    HIP_CHECK_ERROR(hipGetDevice(&device));
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    return {props.multiProcessorCount, ck_tile::get_max_cluster_size()};
}

static_assert(kMlaRowsPerTile == Kernel::kM0 && kMlaClusterSplits == Kernel::kMaxClusterSplits);

std::size_t mla_decode_get_workspace_size(const mla_decode_args& a, const mla_decode_limits& limits)
{
    return Kernel::GetWorkspaceSize(
        a.batch, a.nhead * a.max_seqlen_q, mla_decode_get_num_splits(a, limits));
}

std::string mla_decode_unsupported_reason(const mla_decode_args& a)
{
    if(!ck_tile::is_gfx125_supported())
        return "the device is not gfx125x";
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1)
        return "empty batch";
    if(a.nhead > 128)
        return "more than 128 heads";
    if(a.max_seqlen_q != 1 || a.total_q != a.batch)
        return "more than one query token per sequence";
    if(a.page_size < Pipeline::kN0 || a.page_size % Pipeline::kN0 != 0)
        return "page_size is not a multiple of 32";
    return {};
}

float mla_decode(const mla_decode_args& a, const ck_tile::stream_config& config)
{
    if(!mla_decode_unsupported_reason(a).empty())
        return -1.f;

    const ck_tile::index_t num_splits = mla_decode_get_num_splits(a, mla_decode_get_limits());
    if(num_splits > 1 && a.workspace_ptr == nullptr)
        return -1.f;

    const Kernel::Kargs kargs{static_cast<const ck_tile::bf16_t*>(a.q_ptr),
                              static_cast<const ck_tile::bf16_t*>(a.kv_ptr),
                              static_cast<ck_tile::bf16_t*>(a.o_ptr),
                              static_cast<float*>(a.lse_ptr),
                              a.qo_indptr,
                              a.kv_indptr,
                              a.kv_indices,
                              a.kv_last_page_lens,
                              static_cast<float*>(a.workspace_ptr),
                              a.batch,
                              a.nhead,
                              a.page_size,
                              num_splits,
                              static_cast<float>(a.sm_scale * C_LOG2E)};
    return ck_tile::launch_kernel(config,
                                  ck_tile::make_cluster_kernel<0, Attr>(Kernel{},
                                                                        Kernel::ClusterSize(kargs),
                                                                        Kernel::GridSize(kargs),
                                                                        Kernel::BlockSize(),
                                                                        0,
                                                                        kargs));
}
