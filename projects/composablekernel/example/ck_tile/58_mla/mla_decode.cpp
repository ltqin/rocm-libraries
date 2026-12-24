// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode.hpp"

#include "ck_tile/host.hpp"
#include "ck_tile/ops/mla.hpp"

namespace {

template <ck_tile::index_t RowsPerTile, ck_tile::index_t TokensPerTile>
using Problem = ck_tile::MlaDecodePipelineProblem<
    ck_tile::bf16_t, // Q
    ck_tile::bf16_t, // KV
    ck_tile::bf16_t, // P
    ck_tile::bf16_t, // O
    float,           // LSE
    ck_tile::TileMlaDecodeShape<128, RowsPerTile, TokensPerTile, kMlaHdimV, kMlaHdimQK>>;

using Kernel16 = ck_tile::MlaDecodeKernel<ck_tile::MlaDecodePipelineTdm<Problem<16, 64>>>;
using Kernel32 = ck_tile::MlaDecodeKernel<ck_tile::MlaDecodePipelineTdm<Problem<32, 64>>>;
using Kernel64 = ck_tile::MlaDecodeKernel<ck_tile::MlaDecodePipelineTdm<Problem<64, 64>>>;

// A workgroup takes a CU's LDS, so a wave has all VGPRs of its SIMD.
using Attr = ck_tile::kernel_attr_for<ck_tile::gfx125_t, ck_tile::kernel_attr_max_waves_per_eu<1>>;

// Calls f with the kernel of a tile size.
template <typename F>
auto visit_kernel(ck_tile::index_t rows_per_tile, F f)
{
    switch(rows_per_tile)
    {
    case 16: return f(Kernel16{});
    case 32: return f(Kernel32{});
    default: return f(Kernel64{});
    }
}

template <typename Kernel>
float launch(Kernel,
             const mla_decode_args& a,
             ck_tile::index_t num_splits,
             const ck_tile::stream_config& config)
{
    static_assert(Kernel::kMaxClusterSplits == kMlaClusterSplits);
    const typename Kernel::Kargs kargs{static_cast<const ck_tile::bf16_t*>(a.q_ptr),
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
                                       a.nhead * a.max_seqlen_q,
                                       a.page_size,
                                       num_splits,
                                       static_cast<float>(a.sm_scale * C_LOG2E),
                                       a.causal};
    return ck_tile::launch_kernel(config,
                                  ck_tile::make_cluster_kernel<0, Attr>(Kernel{},
                                                                        Kernel::ClusterSize(kargs),
                                                                        Kernel::GridSize(kargs),
                                                                        Kernel::BlockSize(),
                                                                        0,
                                                                        kargs));
}

} // namespace

mla_decode_limits mla_decode_get_limits()
{
    int device = 0;
    HIP_CHECK_ERROR(hipGetDevice(&device));
    hipDeviceProp_t props{};
    HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));
    return {props.multiProcessorCount, ck_tile::get_max_cluster_size()};
}

std::size_t mla_decode_get_workspace_size(const mla_decode_args& a, const mla_decode_limits& limits)
{
    const auto plan = mla_decode_get_plan(a, limits);
    return visit_kernel(plan.rows_per_tile, [&](auto kernel) {
        return decltype(kernel)::GetWorkspaceSize(
            a.batch, a.nhead * a.max_seqlen_q, plan.num_splits);
    });
}

std::string mla_decode_unsupported_reason(const mla_decode_args& a)
{
    if(!ck_tile::is_gfx125_supported())
        return "the device is not gfx125x";
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1)
        return "empty batch";
    if(a.nhead > 128)
        return "more than 128 heads";
    if(a.max_seqlen_q > Kernel16::Pipeline::kMaxHidden)
        return "more than " + std::to_string(Kernel16::Pipeline::kMaxHidden) +
               " query tokens per sequence";
    const auto plan = mla_decode_get_plan(a, mla_decode_get_limits());
    if(plan.rows_per_tile != 16 && plan.rows_per_tile != 32 && plan.rows_per_tile != 64)
        return "rows_per_tile is not 16, 32 or 64";
    const ck_tile::index_t tokens = visit_kernel(
        plan.rows_per_tile, [](auto kernel) { return decltype(kernel)::Pipeline::kN0; });
    if(a.page_size < tokens || a.page_size % tokens != 0)
        return "page_size is not a multiple of " + std::to_string(tokens);
    if(plan.num_splits > 1 && a.workspace_ptr == nullptr)
        return "no workspace";
    return {};
}

float mla_decode(const mla_decode_args& a, const ck_tile::stream_config& config)
{
    if(!mla_decode_unsupported_reason(a).empty())
        return -1.f;
    const auto plan = mla_decode_get_plan(a, mla_decode_get_limits());
    return visit_kernel(plan.rows_per_tile,
                        [&](auto kernel) { return launch(kernel, a, plan.num_splits, config); });
}
