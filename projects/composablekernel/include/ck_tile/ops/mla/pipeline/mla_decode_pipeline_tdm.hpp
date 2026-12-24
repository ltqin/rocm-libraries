// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_tdm_base.hpp"

namespace ck_tile {

// MLA decode of 16 rows of Q against a range of one sequence's KV, for launches that leave CUs
// idle: more head groups and splits run at once, at the price of reading the KV once per 16 rows.
//
// Every wave runs whole 32-token tiles on its own, tile kNumWaves * i + wave of the range in its
// trip i, with its own LDS buffers and softmax state, so the loop has no barrier. The waves
// combine their results through LDS at the end.
template <typename Problem_>
struct MlaDecodePipelineTdm : MlaDecodeTdmBase<Problem_>
{
    using Base = MlaDecodeTdmBase<Problem_>;
    using Base::kHdimV;
    using Base::kM0;
    using Base::kN0;
    using Base::kNumWaves;
    using Base::kVSteps;
    using typename Base::QRows;
    using typename Base::TokenRange;

    static_assert(kM0 == 16 && kN0 == 32 && kNumWaves == 4);

    static constexpr index_t kStages    = 2;
    static constexpr index_t kTileBytes = kN0 * Base::kRowPitch;
    static constexpr index_t kWaveBytes = kStages * kTileBytes;

    // What a wave leaves in its buffers for the combine: O, the row max and the row sum.
    static constexpr index_t kRowStatOffs = kM0 * kHdimV * sizeof(float);
    static_assert(kRowStatOffs + 2 * kM0 * sizeof(float) <= kWaveBytes);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return kNumWaves * kWaveBytes; }

#if defined(__gfx125__)
    using typename Base::LdsBytes;
    using typename Base::Operand;
    using typename Base::Result;

    // A lane's part of the block's result: rows FirstRow() + (lane & 15) of its groups and, of
    // each, dims 16 * i + 8 * (lane >> 4) .. + 7 for i from FirstStep() on.
    struct BlockResult
    {
        static constexpr index_t kGroups = 1;
        static constexpr index_t kSteps  = kVSteps / kNumWaves;
        struct
        {
            Result o[kSteps]; // not divided by the row sum
            float row_max;
            float row_sum;
        } group[kGroups];

        CK_TILE_DEVICE static index_t FirstRow(index_t) { return 0; }
        CK_TILE_DEVICE static index_t FirstStep() { return get_warp_id() * kSteps; }
        // one wave stores the LSE of a row
        CK_TILE_DEVICE static bool StoresLse() { return get_warp_id() == 0; }
    };

    // scale_log2: the softmax scale times log2(e).
    CK_TILE_DEVICE BlockResult operator()(const QRows& q_rows,
                                          const TokenRange& range,
                                          float scale_log2,
                                          void* smem) const
    {
        const LdsBytes lds    = Base::ToLds(smem);
        const index_t i_wave  = get_warp_id();
        const LdsBytes buffer = lds + i_wave * kWaveBytes;

        const index_t num_tiles = integer_divide_ceil(range.end - range.begin, kN0);
        const index_t num_trips = max((num_tiles - i_wave + kNumWaves - 1) / kNumWaves, 0);
        const auto first_token  = [&](index_t i_trip) {
            return range.begin + (i_trip * kNumWaves + i_wave) * kN0;
        };

        // the LDS can arrive with writes of its last owner still queued
        lds_flush(smem);
        if(num_trips > 0)
            Base::template IssueTokens<kN0>(
                range, first_token(0), Base::LoadPageId(range, first_token(0)), buffer);
        int32_t next_page = Base::LoadPageId(range, first_token(1));

        const auto q = Base::LoadQ(q_rows, q_rows.row_begin);
        typename Base::RowState state;
        state.Init();

        for(index_t i_trip = 0; i_trip < num_trips; ++i_trip)
        {
            const LdsBytes tile = buffer + (i_trip % kStages) * kTileBytes;

            // This trip's tile has to land before the buffer of the last trip is written again, and
            // that buffer's own transfer has to have left the write queue.
            s_wait_tensorcnt<0>();
            if(i_trip + 1 < num_trips)
            {
                lds_flush(smem);
                Base::template IssueTokens<kN0>(range,
                                                first_token(i_trip + 1),
                                                next_page,
                                                buffer + ((i_trip + 1) % kStages) * kTileBytes);
                next_page = Base::LoadPageId(range, first_token(i_trip + 2));
            }

            constexpr index_t kBlockBytes = 16 * Base::kRowPitch;
            const LdsBytes k_base         = Base::KBase(tile);
            const LdsBytes v_base         = Base::VBase(tile);

            constexpr index_t kKSteps = Base::kKSteps;
            const auto load_k         = [&](auto i) {
                return Base::LoadK(k_base + i / kKSteps * kBlockBytes, i % kKSteps);
            };
            const auto load_v = [&](auto i) {
                return Base::LoadV(v_base, v_base + kBlockBytes, i);
            };
            typename Base::ReadAhead k;
            typename Base::ReadAhead v;

            Result s[2] = {Result{0.f}, Result{0.f}};
            k.Begin(load_k);
            k.template Run<2 * kKSteps>(load_k, [&](auto i, const Operand& operand) {
                constexpr index_t t = i / kKSteps;
                constexpr index_t j = i - (2 * kKSteps - Base::kReadAhead);
                if constexpr(j >= 0)
                    v.Read(number<j>{}, load_v);
                s[t] = Base::Wmma::wmma_intrinsic(operand, q.step[i % kKSteps], s[t]);
            });

            const index_t valid = range.end - first_token(i_trip);
            static_for<0, 2, 1>{}([&](auto t) { s[t] *= scale_log2; });
            if(valid < kN0)
                static_for<0, 2, 1>{}([&](auto t) { Base::MaskScores(s[t], valid - t * 16); });

            Operand p[1];
            state.Update(s, p);
            v.template Run<Base::kVSteps>(load_v, [&](auto i, const Operand& operand) {
                state.o[i] = Base::Wmma::wmma_intrinsic(operand, p[0], state.o[i]);
            });
        }
        return CombineWaves(state, lds);
    }

    private:
    // Every wave leaves its O and row statistics in its buffers, and sums a quarter of the output
    // dims over the waves.
    CK_TILE_DEVICE static BlockResult CombineWaves(const typename Base::RowState& state,
                                                   LdsBytes lds)
    {
        const index_t lane_row  = get_lane_id() & 15;
        const index_t lane_half = get_lane_id() >> 4;
        const LdsBytes buffer   = lds + get_warp_id() * kWaveBytes;
        const uint32_t o_lane   = (lane_row * kHdimV + lane_half * 8) * sizeof(float);
        static_for<0, kVSteps, 1>{}(
            [&](auto i) { Base::StoreLds(buffer + o_lane + i * 16 * sizeof(float), state.o[i]); });
        if(lane_half == 0)
        {
            const LdsBytes stat = buffer + kRowStatOffs + lane_row * sizeof(float);
            Base::StoreLds(stat, state.row_max);
            Base::StoreLds(stat + kM0 * sizeof(float), state.row_sum);
        }
        block_sync_lds();

        BlockResult r;
        auto& out = r.group[0];
        float maxs[kNumWaves];
        float sums[kNumWaves];
        out.row_max = -numeric<float>::infinity();
        static_for<0, kNumWaves, 1>{}([&](auto w) {
            const LdsBytes stat = lds + w * kWaveBytes + kRowStatOffs + lane_row * sizeof(float);
            maxs[w]             = Base::template LoadLds<float>(stat);
            sums[w]             = Base::template LoadLds<float>(stat + kM0 * sizeof(float));
            out.row_max         = max(out.row_max, maxs[w]);
        });

        out.row_sum = 0.f;
        static_for<0, BlockResult::kSteps, 1>{}([&](auto i) { out.o[i] = Result{0.f}; });
        const uint32_t dims_offs = BlockResult::FirstStep() * 16 * sizeof(float);
        static_for<0, kNumWaves, 1>{}([&](auto w) {
            // a wave without tokens weighs nothing
            const float weight =
                maxs[w] == -numeric<float>::infinity() ? 0.f : exp2(maxs[w] - out.row_max);
            out.row_sum += weight * sums[w];
            static_for<0, BlockResult::kSteps, 1>{}([&](auto i) {
                out.o[i] +=
                    weight * Base::template LoadLds<Result>(lds + w * kWaveBytes + o_lane +
                                                            dims_offs + i * 16 * sizeof(float));
            });
        });
        return r;
    }
#endif
};

} // namespace ck_tile
