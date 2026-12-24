// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_tdm_base.hpp"

namespace ck_tile {

// MLA decode of 32 or 64 rows of Q against a range of one sequence's KV, for launches that fill the
// device: the KV is read once for all rows of the tile.
//
// The LDS bandwidth is what limits the loop, so an operand read from LDS serves all rows: of a
// 64-token tile, wave w takes tokens 16 * w .. + 15 in QK and dims w * kHdimV / 4 .. in PV, both
// for every row. P goes from one split to the other through LDS.
//
// PV runs one tile behind QK, which leaves one barrier a tile. In round i a wave
//   1. runs QK on its tokens of tile i and stores their row max,
//   2. meets the others: the row max of tile i, P of tile i - 1 and the V of tile i - 1 are there,
//      and the buffer of tile i - 2 is free for the next transfer,
//   3. runs PV of tile i - 1, moves its state to the row max of tile i and stores P of tile i.
template <typename Problem_>
struct MlaDecodePipelineTdmShared : MlaDecodeTdmBase<Problem_>
{
    using Base = MlaDecodeTdmBase<Problem_>;
    using Base::kM0;
    using Base::kN0;
    using Base::kNumWaves;
    using Base::kVSteps;
    using typename Base::PDataType;
    using typename Base::QRows;
    using typename Base::TokenRange;

    static_assert((kM0 == 32 || kM0 == 64) && kN0 == 16 * kNumWaves && kNumWaves == 4);

    static constexpr index_t kGroups     = kM0 / 16; // of 16 rows
    static constexpr index_t kStages     = 4;
    static constexpr index_t kBlockBytes = 16 * Base::kRowPitch;
    static constexpr index_t kTileBytes  = kNumWaves * kBlockBytes;

    // Behind the KV tiles, for even and odd rounds: P, 16 bytes per [wave][group][lane], and the
    // row max of the waves' tokens, a float per [wave][row].
    static constexpr index_t kPWaveBytes = kGroups * Base::kWaveSize * 16;
    static constexpr index_t kPBytes     = kNumWaves * kPWaveBytes;
    static constexpr index_t kMaxBytes   = kNumWaves * kM0 * sizeof(float);
    static constexpr index_t kPOffset    = kStages * kTileBytes;
    static constexpr index_t kMaxOffset  = kPOffset + 2 * kPBytes;
    static constexpr index_t kSmemBytes  = kMaxOffset + 2 * kMaxBytes;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return kSmemBytes; }

#if defined(__gfx125__)
    using typename Base::HalfOperand;
    using typename Base::LdsBytes;
    using typename Base::Operand;
    using typename Base::Result;

    // See MlaDecodePipelineTdm::BlockResult.
    struct BlockResult
    {
        static constexpr index_t kGroups = MlaDecodePipelineTdmShared::kGroups;
        static constexpr index_t kSteps  = kVSteps / kNumWaves;
        struct
        {
            Result o[kSteps];
            float row_max;
            float row_sum;
        } group[kGroups];

        CK_TILE_DEVICE static index_t FirstRow(index_t i_group) { return i_group * 16; }
        CK_TILE_DEVICE static index_t FirstStep() { return get_warp_id() * kSteps; }
        CK_TILE_DEVICE static bool StoresLse() { return get_warp_id() == 0; }
    };

    // scale_log2: the softmax scale times log2(e).
    CK_TILE_DEVICE BlockResult operator()(const QRows& q_rows,
                                          const TokenRange& range,
                                          float scale_log2,
                                          void* smem) const
    {
        constexpr index_t kSteps  = BlockResult::kSteps;
        constexpr index_t kKSteps = Base::kKSteps;
        const LdsBytes lds        = Base::ToLds(smem);
        const index_t i_wave      = get_warp_id();
        const index_t lane        = get_lane_id();
        const index_t lane_row    = lane & 15;
        const index_t num_tiles   = integer_divide_ceil(range.end - range.begin, kN0);

        const auto tile_at = [&](index_t i_tile) { return lds + i_tile % kStages * kTileBytes; };
        const auto first_token = [&](index_t i_tile) {
            return range.begin + i_tile * kN0 + i_wave * 16;
        };
        const auto issue_tile = [&](index_t i_tile) {
            Base::template IssueTokens<16>(
                range, first_token(i_tile), tile_at(i_tile) + i_wave * kBlockBytes);
        };
        // until at most count of the wave's transfers are in flight
        const auto wait_transfers = [](index_t count) {
            static_for<0, kStages, 1>{}([&](auto i) {
                if(count == i)
                    s_wait_tensorcnt<i>();
            });
        };

        // the LDS can arrive with writes of its last owner still queued
        lds_flush(smem);
        static_for<0, kStages, 1>{}([&](auto i) {
            if(i < num_tiles)
                issue_tile(i);
        });

        // O and the row sum are relative to 2^row_max; the sum is that of the wave's own tokens.
        typename Base::QOperand q[kGroups];
        Result o[kGroups][kSteps];
        float row_max[kGroups];
        float row_sum[kGroups];
        static_for<0, kGroups, 1>{}([&](auto g) {
            q[g] = Base::LoadQ(q_rows, q_rows.row_begin + g * 16);
            static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] = Result{0.f}; });
            row_max[g] = -numeric<float>::infinity();
            row_sum[g] = 0.f;
        });

        // one more round than tiles, for the last PV
        for(index_t i_tile = 0; num_tiles > 0 && i_tile <= num_tiles; ++i_tile)
        {
            const index_t parity    = i_tile & 1;
            const LdsBytes p_new    = lds + (kPOffset + parity * kPBytes);
            const LdsBytes p_old    = lds + (kPOffset + (1 - parity) * kPBytes);
            const LdsBytes max_here = lds + (kMaxOffset + parity * kMaxBytes);
            const bool has_qk       = i_tile < num_tiles;
            const bool has_pv       = i_tile > 0;

            const LdsBytes v_tile = tile_at(i_tile + kStages - 1);
            LdsBytes v_base[kNumWaves];
            static_for<0, kNumWaves, 1>{}([&](auto t) {
                v_base[t] = Base::VBase(v_tile + t * kBlockBytes) + i_wave * kSteps * 32;
            });
            auto v = Base::template MakeOperandStream<2 * kSteps>([&](auto i) {
                constexpr index_t t = i / kSteps * 2;
                return Base::LoadV(v_base[t], v_base[t + 1], i % kSteps);
            });

            Result s[kGroups];
            if(has_qk)
            {
                // the transfers of the tiles behind this one may still be in flight
                wait_transfers(min(num_tiles - 1, max(i_tile + 1, kStages - 1)) - i_tile);

                const LdsBytes k_base = Base::KBase(tile_at(i_tile) + i_wave * kBlockBytes);
                auto k                = Base::template MakeOperandStream<kKSteps>(
                    [&](auto i) { return Base::LoadK(k_base, i); });
                static_for<0, kGroups, 1>{}([&](auto g) { s[g] = Result{0.f}; });
                k.Begin();
                k.Run([&](auto i, const Operand& operand) {
                    static_for<0, kGroups, 1>{}([&](auto g) {
                        s[g] = Base::Wmma::wmma_intrinsic(operand, q[g].step[i], s[g]);
                    });
                });

                const index_t valid = range.end - first_token(i_tile);
                static_for<0, kGroups, 1>{}([&](auto g) {
                    s[g] *= scale_log2;
                    if(valid < 16)
                        Base::MaskScores(s[g], valid);
                    float m = s[g][0];
                    static_for<1, 8, 1>{}([&](auto j) { m = max(m, s[g][index_t{j}]); });
                    m = max(m, Base::SwapHalves(m));
                    if(lane < 16)
                        Base::StoreLds(max_here + ((i_wave * kM0 + g * 16 + lane_row) *
                                                   static_cast<index_t>(sizeof(float))),
                                       m);
                });
            }
            block_sync_lds();

            // tiles 0 to kStages - 1 were issued ahead of the loop
            if(i_tile + 2 >= kStages && i_tile + 2 < num_tiles)
            {
                lds_flush(smem);
                issue_tile(i_tile + 2);
            }

            if(has_pv)
            {
                Operand p[kGroups][2];
                static_for<0, kGroups, 1>{}([&](auto g) {
                    static_for<0, 2, 1>{}([&](auto t) {
                        const LdsBytes at = p_old + (g * Base::kWaveSize + lane) * 16;
                        p[g][t]           = Base::Join(
                            Base::template LoadLds<HalfOperand>(at + 2 * t * kPWaveBytes),
                            Base::template LoadLds<HalfOperand>(at + (2 * t + 1) * kPWaveBytes));
                    });
                });
                v.Begin();
                v.Run([&](auto i, const Operand& operand) {
                    constexpr index_t d = i % kSteps;
                    static_for<0, kGroups, 1>{}([&](auto g) {
                        o[g][d] = Base::Wmma::wmma_intrinsic(operand, p[g][i / kSteps], o[g][d]);
                    });
                });
            }

            if(has_qk)
            {
                static_for<0, kGroups, 1>{}([&](auto g) {
                    float m = row_max[g];
                    static_for<0, kNumWaves, 1>{}([&](auto w) {
                        m = max(m,
                                Base::template LoadLds<float>(
                                    max_here + ((w * kM0 + g * 16 + lane_row) *
                                                static_cast<index_t>(sizeof(float)))));
                    });
                    const float gap = m - row_max[g];
                    if(gap > 0)
                    {
                        const float shrink = exp2(-gap);
                        row_max[g]         = m;
                        row_sum[g] *= shrink;
                        static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] *= shrink; });
                    }

                    ext_vector_t<PDataType, 8> p;
                    float sum = 0.f;
                    static_for<0, 8, 1>{}([&](auto j) {
                        const float x = exp2(s[g][index_t{j}] - row_max[g]);
                        sum += x;
                        p[index_t{j}] = type_convert<PDataType>(x);
                    });
                    row_sum[g] += sum + Base::SwapHalves(sum);
                    Base::StoreLds(p_new +
                                       (i_wave * kPWaveBytes + (g * Base::kWaveSize + lane) * 16),
                                   bit_cast<HalfOperand>(p));
                });
            }
        }

        // the row sums of all waves
        const LdsBytes sums = lds + kMaxOffset;
        block_sync_lds();
        if(lane < 16)
            static_for<0, kGroups, 1>{}([&](auto g) {
                Base::StoreLds(sums + ((i_wave * kM0 + g * 16 + lane_row) *
                                       static_cast<index_t>(sizeof(float))),
                               row_sum[g]);
            });
        block_sync_lds();

        BlockResult r;
        static_for<0, kGroups, 1>{}([&](auto g) {
            static_for<0, kSteps, 1>{}([&](auto d) { r.group[g].o[d] = o[g][d]; });
            r.group[g].row_max = row_max[g];
            r.group[g].row_sum = 0.f;
            static_for<0, kNumWaves, 1>{}([&](auto w) {
                r.group[g].row_sum += Base::template LoadLds<float>(
                    sums + ((w * kM0 + g * 16 + lane_row) * static_cast<index_t>(sizeof(float))));
            });
        });
        return r;
    }
#endif
};

} // namespace ck_tile
