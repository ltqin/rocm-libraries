// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_sched_policy.hpp"

namespace ck_tile {

// qr_tdm_sched's policy with a lazily rebased online softmax: row_max holds the reference
// maximum the exponentials, row_sum and the output are relative to, which trails the running
// row maximum by at most kRebaseThreshold. LSE and the final normalization read row_max and
// row_sum as a pair, so they need no change.
template <typename Geometry_, typename Tuning_>
struct BlockFmhaPipelineQRKSVSTdmV4Policy
    : BlockFmhaPipelineQRKSVSTdmSchedPolicy<Geometry_, Tuning_>
{
    using Base = BlockFmhaPipelineQRKSVSTdmSchedPolicy<Geometry_, Tuning_>;
    using typename Base::Geometry;
    using typename Base::OutputFragments;
    using typename Base::ScoreSoftmax;

    using typename Base::PreparedLdsReadContext;

    static constexpr bool kPinPBeforePv              = true;
    static constexpr bool kPrepareLeadFirstTailBases = true;
    static constexpr bool kReferenceFreeSoftmax      = true;

    // Folds the softmax scale into Q. Q is rounded to its 16-bit type once more, which moves
    // an exponent by about the rounding step of one input.
    template <typename QTile>
    CK_TILE_DEVICE static void PrescaleQ(QTile& q_tile, float log2e_scale)
    {
        using QDataType = typename QTile::DataType;
        tile_elementwise_inout(
            [&](auto& x) { x = type_convert<QDataType>(type_convert<float>(x) * log2e_scale); },
            q_tile);
    }

    // Wave priority by loop phase. The waves sharing a SIMD share its matrix unit, so the
    // softmax of one runs beside the WMMAs of the other only while their phases differ. The wave
    // further into its WMMA phase wins the unit, which separates two waves that entered it
    // together; a wave in softmax yields to both.
    template <FmhaTdmSchedLoopPhase Phase>
    CK_TILE_DEVICE static void EnterLoopPhase()
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        if constexpr(Phase == FmhaTdmSchedLoopPhase::Pv)
            __builtin_amdgcn_s_setprio(1);
        else if constexpr(Phase == FmhaTdmSchedLoopPhase::Qk)
            __builtin_amdgcn_s_setprio(2);
        else
            __builtin_amdgcn_s_setprio(0);
#endif
    }

    // Stays in single precision: the double division of the base policy is emulated on the
    // device and its cost is paid once per workgroup, which short sequences do not amortize.
    CK_TILE_DEVICE static float Log2ToNatural(float x) { return x * log2e_rcp_v<float>; }

    // Forms every read base of the iteration here, next to the iteration's first barrier, and
    // keeps them opaque. A base formed between WMMAs mixes VALU classes there, with the cost
    // described at PinP.
    template <typename Problem, typename KTileView, typename VTileWindow>
    CK_TILE_DEVICE static void
    PrepareIterationLdsReads(PreparedLdsReadContext& prepared_context,
                             const KTileView& k_lds_read_view,
                             typename Geometry::KDataType* k_lds_write_ptr,
                             const VTileWindow& v_lds_read_window,
                             typename Geometry::KDataType* k_lds_read_ptr)
    {
        Base::template PrepareIterationLdsReads<Problem>(
            prepared_context, k_lds_read_view, k_lds_write_ptr, v_lds_read_window, k_lds_read_ptr);
        prepared_context.v0 = FmhaTdmPreparedKRead::Prepare<0>(v_lds_read_window);
        auto pv_k_window    = make_tile_window(
            k_lds_read_view,
            make_tuple(number<Geometry::kQkSuColumns>{}, number<Geometry::kHeadDimQK>{}),
            {0, 0},
            Base::template MakeKSuRegTileDistribution<Problem>());
        pv_k_window.set_bottom_tensor_view_data_ptr(k_lds_read_ptr);
        prepared_context.pv_k0 = FmhaTdmPreparedKRead::Prepare<0>(pv_k_window);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile(""
                     : "+v"(prepared_context.qk_stage0.byte_address),
                       "+v"(prepared_context.v0.byte_address),
                       "+v"(prepared_context.pv_k0.byte_address));
#endif
    }

    // Makes the whole 16-bit P opaque at this point, so its conversions stay ahead of the PV
    // stages. A conversion left to sink between the PV WMMAs mixes VALU classes there, and
    // every LDS read into a register a pending VALU has read then drains the whole WMMA
    // pipeline (s_wait_alu depctr_va_vdst(0)). One statement for all dwords: an inline-asm use
    // waits for the VALU that wrote its operand, so separate statements would each drain.
    template <typename Buffer>
    CK_TILE_DEVICE static void PinP(Buffer& buffer)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(sizeof(Buffer) == 64 * sizeof(float), "PinP lists 64 dwords");
        using Dwords  = ext_vector_t<float, 64>;
        Dwords dwords = bit_cast<Dwords>(buffer);
        float d[64];
#pragma unroll
        for(index_t i = 0; i < 64; ++i)
            d[i] = dwords[i];
#define CK_TILE_V4_PIN8(i)                                                                      \
    "+v"(d[i]), "+v"(d[i + 1]), "+v"(d[i + 2]), "+v"(d[i + 3]), "+v"(d[i + 4]), "+v"(d[i + 5]), \
        "+v"(d[i + 6]), "+v"(d[i + 7])
        asm volatile(""
                     : CK_TILE_V4_PIN8(0),
                       CK_TILE_V4_PIN8(8),
                       CK_TILE_V4_PIN8(16),
                       CK_TILE_V4_PIN8(24),
                       CK_TILE_V4_PIN8(32),
                       CK_TILE_V4_PIN8(40),
                       CK_TILE_V4_PIN8(48),
                       CK_TILE_V4_PIN8(56));
#undef CK_TILE_V4_PIN8
#pragma unroll
        for(index_t i = 0; i < 64; ++i)
            dwords[i] = d[i];
        buffer = bit_cast<Buffer>(dwords);
#else
        (void)buffer;
#endif
    }

    // In log2 units. P is at most 2^kRebaseThreshold, which a 16-bit P holds without overflow.
    static constexpr float kRebaseThreshold = 8.0f;

    // True in every lane when the predicate holds in any lane of the wave.
    CK_TILE_DEVICE static bool AnyLane(bool lane_predicate)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        return __builtin_amdgcn_ballot_w32(lane_predicate) != 0;
#else
        return lane_predicate;
#endif
    }

    // The scores arrive as exponents (see PrescaleQ), so P is their exp2 and row_sum its
    // running sum; the row maximum is not formed and the output is never rescaled.
    template <typename Problem, typename Mode, typename ScoreTensor, typename RowTensor>
    CK_TILE_DEVICE static void RunReferenceFreeTileSoftmax(ScoreTensor& score, RowTensor& row_sum)
    {
        static_assert(Geometry::kQkMIter == 2,
                      "qr_tdm_v4 softmax is written for the D128 M128 tile");
        const float sum_m0 = ScoreSoftmax::template RunExponentPart2LocalSum<0>(score);
        const float sum_m1 = ScoreSoftmax::template RunExponentPart2LocalSum<1>(score);
        if constexpr(Mode::kDeferTensorReady)
            s_wait_tensorcnt_barrier<Base::kVPrefetchTensorCount>();
        const float sum_m2 = ScoreSoftmax::template RunExponentPart2LocalSum<2>(score);
        const float sum_m3 = ScoreSoftmax::template RunExponentPart2LocalSum<3>(score);
        row_sum.get_thread_buffer()[number<0>{}] = float{row_sum.get_thread_buffer()[number<0>{}]} +
                                                   ScoreSoftmax::MergeRowSum(sum_m0, sum_m1);
        row_sum.get_thread_buffer()[number<1>{}] = float{row_sum.get_thread_buffer()[number<1>{}]} +
                                                   ScoreSoftmax::MergeRowSum(sum_m2, sum_m3);
    }

    // The reference moves, and the output and row_sum are rescaled, only when some row of the
    // wave gained more than kRebaseThreshold over its reference; then every row of the wave
    // rebases, which keeps the branch uniform. A row without a reference yet (-inf) has a zero
    // output and row_sum, so it takes the tile maximum without a rescale.
    template <typename Problem,
              typename Mode,
              typename ScoreTensor,
              typename RowTensor,
              typename Fragments>
    CK_TILE_DEVICE static void RunTileSoftmax(ScoreTensor& score,
                                              RowTensor& row_max,
                                              RowTensor& row_sum,
                                              Fragments& output,
                                              float log2e_scale,
                                              float& pv_output_scale_m0,
                                              float& pv_output_scale_m1)
    {
        static_assert(Mode::kEarlyOutputRescale && Geometry::kQkMIter == 2,
                      "qr_tdm_v4 softmax is written for the D128 M128 tile");

        const float base_m0 = row_max.get_thread_buffer()[number<0>{}];
        const float base_m1 = row_max.get_thread_buffer()[number<1>{}];
        float delta_m0;
        float delta_m1;
        Base::template RunSplitSoftmaxPart01<Problem>(
            score, row_max, log2e_scale, delta_m0, delta_m1);
        if constexpr(Mode::kDeferTensorReady)
            s_wait_tensorcnt_barrier<Base::kVPrefetchTensorCount>();

        const bool has_base_m0 = base_m0 > -numeric<float>::infinity();
        const bool has_base_m1 = base_m1 > -numeric<float>::infinity();
        const bool rebase      = AnyLane((has_base_m0 && delta_m0 < -kRebaseThreshold) ||
                                    (has_base_m1 && delta_m1 < -kRebaseThreshold));
        // Row state of both outcomes, selected ahead of the branch and kept opaque: folded
        // into the branch it becomes an else block, and the output fragments are then copied
        // to new registers instead of being rescaled in place.
        float next_max_m0 =
            !rebase && has_base_m0 ? base_m0 : float{row_max.get_thread_buffer()[number<0>{}]};
        float next_max_m1 =
            !rebase && has_base_m1 ? base_m1 : float{row_max.get_thread_buffer()[number<1>{}]};
        float sum_delta_m0 = rebase ? delta_m0 : 0.0f;
        float sum_delta_m1 = rebase ? delta_m1 : 0.0f;
        asm volatile(
            ""
            : "+v"(next_max_m0), "+v"(next_max_m1), "+v"(sum_delta_m0), "+v"(sum_delta_m1));
        if(rebase)
        {
            const float scale_m0 = ScoreSoftmax::Exp2(delta_m0);
            const float scale_m1 = ScoreSoftmax::Exp2(delta_m1);
            static_for<0, OutputFragments::kNumFragments, 1>{}([&](auto ordinal) {
                Base::template RescaleOutputFragment<decltype(ordinal)::value>(
                    output, scale_m0, scale_m1);
            });
        }
        row_max.get_thread_buffer()[number<0>{}] = next_max_m0;
        row_max.get_thread_buffer()[number<1>{}] = next_max_m1;
        delta_m0                                 = sum_delta_m0;
        delta_m1                                 = sum_delta_m1;

        Base::template RunSplitSoftmaxPart2AndGetScale<Problem>(score,
                                                                row_max,
                                                                row_sum,
                                                                log2e_scale,
                                                                delta_m0,
                                                                delta_m1,
                                                                pv_output_scale_m0,
                                                                pv_output_scale_m1);
    }
};

template <typename Problem>
using FmhaTdmV4PolicyFor =
    BlockFmhaPipelineQRKSVSTdmV4Policy<FmhaTdmSchedGeometryFor<Problem>,
                                       FmhaTdmSchedDefaultTuning<FmhaTdmSchedGeometryFor<Problem>>>;

} // namespace ck_tile
