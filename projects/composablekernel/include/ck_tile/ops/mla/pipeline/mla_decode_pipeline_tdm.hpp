// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_problem.hpp"

namespace ck_tile {

// Weight-absorbed MLA decode on gfx1250, bf16: kM0 rows of Q against a range of one sequence's
// latent KV cache.
//
// Every wave runs whole kN0-token tiles on its own, tile kNumWaves * i + wave of the range in its
// trip i, with its own LDS buffers and softmax state, so the loop has no barrier. The waves
// combine their results through LDS at the end.
//
// A KV row is copied to LDS once and read twice: along the row as the K operand of QK, and
// transposed as the V operand of PV.
//
// Operand layouts (WMMA 16x16x32, wave32). An operand lane r + 16 * h holds elements
// 8 * h .. 8 * h + 7 and 16 + 8 * h .. 16 + 8 * h + 7 of the 32 of row r. A result C(m, n) lane
// n + 16 * h holds m = 8 * h .. 8 * h + 7. QK is computed as K * Q^T and PV as V * P^T, so a lane
// always holds one row of Q, and two QK results are a P operand as they are.
template <typename Problem_>
struct MlaDecodePipelineTdm
{
    using Problem     = remove_cvref_t<Problem_>;
    using QDataType   = typename Problem::QDataType;
    using KVDataType  = typename Problem::KVDataType;
    using PDataType   = typename Problem::PDataType;
    using ODataType   = typename Problem::ODataType;
    using LSEDataType = typename Problem::LSEDataType;
    using Shape       = typename Problem::Shape;

    static constexpr index_t kBlockSize = Shape::kBlockSize;
    static constexpr index_t kM0        = Shape::kM0;
    static constexpr index_t kN0        = Shape::kN0;
    static constexpr index_t kHdimV     = Shape::kHdimV;
    static constexpr index_t kHdimQK    = Shape::kHdimQK;

    static constexpr index_t kWaveSize = 32;
    static constexpr index_t kNumWaves = kBlockSize / kWaveSize;
    static constexpr index_t kStages   = 2;

    static_assert(std::is_same_v<QDataType, bf16_t> && std::is_same_v<KVDataType, bf16_t> &&
                      std::is_same_v<PDataType, bf16_t> && std::is_same_v<ODataType, bf16_t>,
                  "mla decode: bf16 only");
    static_assert(kM0 == 16 && kN0 == 32 && kNumWaves == 4,
                  "mla decode: 16 rows, 32 tokens a wave");
    static_assert(kHdimV % 32 == 0 && kHdimQK % 32 == 0 && kHdimV <= kHdimQK);

    static constexpr index_t kKSteps = kHdimQK / 32; // WMMAs of QK per 16 tokens
    static constexpr index_t kVSteps = kHdimV / 16;  // WMMAs of PV per tile

    // A tile's rows are kRowPitch apart in LDS. The TDM box is kPadElements longer than a row and
    // the tensor ends with the row, so the transfer fills the pad with zeros. The pitch is an odd
    // multiple of 16 bytes: the 16 rows a wave reads at once start on different banks.
    static constexpr index_t kPadElements = 8;
    static constexpr index_t kBoxCols     = kHdimQK + kPadElements;
    static constexpr index_t kRowPitch    = kBoxCols * sizeof(KVDataType);
    static_assert(kRowPitch % 32 == 16);
    static constexpr index_t kTileBytes = kN0 * kRowPitch;
    static constexpr index_t kWaveBytes = kStages * kTileBytes;

    // What a wave leaves in its buffers for the combine: O, the row max and the row sum.
    static constexpr index_t kOaccBytes   = kM0 * kHdimV * sizeof(float);
    static constexpr index_t kRowStatOffs = kOaccBytes;
    static_assert(kOaccBytes + 2 * kM0 * sizeof(float) <= kWaveBytes);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return kNumWaves * kWaveBytes; }

    // The tokens [begin, end) of a sequence; begin is a multiple of kN0. A page holds a multiple of
    // kN0 tokens.
    struct TokenRange
    {
        const KVDataType* kv;
        const int32_t* page_ids; // of the sequence's logical pages
        index_t page_size;
        index_t begin;
        index_t end;
    };

    // Rows [row_begin, row_begin + kM0) of Q, those from num_rows on being padding.
    struct QRows
    {
        const QDataType* q; // row 0
        index_t row_begin;
        index_t num_rows;
    };

#if defined(__gfx125__)
    using Wmma    = WmmaTraits<gfx125_t, bf16_t, bf16_t, float, 16, 16, 32>;
    using Operand = typename Wmma::AVecType; // bf16 x 16
    using Result  = typename Wmma::CVecType; // float x 8

    // A lane's part of the block's result, for the wave's quarter of the output dims: lane
    // row + 16 * h holds dims 16 * i + 8 * h .. + 7 of quarter i.
    struct BlockResult
    {
        static constexpr index_t kSteps = kVSteps / kNumWaves;
        Result o[kSteps]; // not divided by the row sum
        float row_max;    // log2 domain
        float row_sum;    // relative to 2^row_max
    };

    private:
    using HalfOperand = ext_vector_t<int32_t, 4>;
    // CK_TILE_LDS_ADDR is empty, and a generic pointer made from an LDS offset would not point to
    // LDS.
    template <typename T>
    using LdsPtr = __attribute__((address_space(3))) T*;

    CK_TILE_DEVICE static Operand Join(HalfOperand lo, HalfOperand hi)
    {
        struct
        {
            HalfOperand part[2];
        } v{{lo, hi}};
        return bit_cast<Operand>(v);
    }

    CK_TILE_DEVICE static float SwapHalves(float x)
    {
        return bit_cast<float>(__builtin_amdgcn_permlanex16(
            0, bit_cast<int32_t>(x), 0x76543210, 0xfedcba98, false, true));
    }

    template <typename T>
    CK_TILE_DEVICE static T LoadLds(uint32_t addr)
    {
        return *reinterpret_cast<LdsPtr<const T>>(addr);
    }

    template <typename T>
    CK_TILE_DEVICE static void StoreLds(uint32_t addr, const T& v)
    {
        *reinterpret_cast<LdsPtr<T>>(addr) = v;
    }

    CK_TILE_DEVICE static HalfOperand LoadLdsTransposed(uint32_t addr)
    {
        return bit_cast<HalfOperand>(__builtin_amdgcn_ds_load_tr16_b128_v8bf16(
            reinterpret_cast<LdsPtr<ext_vector_t<__bf16, 8>>>(addr)));
    }

    // Copies tile i_tile of the range to LDS, tokens past the range as zeros: their V must not
    // reach PV even though their P is 0, since the cache may hold NaN there.
    CK_TILE_DEVICE static void IssueTile(const TokenRange& range, index_t i_tile, uint32_t lds_addr)
    {
        const index_t token = range.begin + i_tile * kN0;
        // scalar load: the page table is uniform and read-only
        const int32_t page = *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
            reinterpret_cast<uintptr_t>(range.page_ids + token / range.page_size));
        const long_index_t row =
            static_cast<long_index_t>(page) * range.page_size + token % range.page_size;

        const uint32_t dims[2]    = {kHdimQK, static_cast<uint32_t>(min(range.end - token, kN0))};
        const uint64_t strides[2] = {kHdimQK, 0};
        const uint16_t box[2]     = {kBoxCols, kN0};
        amd_tdm_load(
            TDMDescriptor<KVDataType, 2>(range.kv + row * kHdimQK,
                                         reinterpret_cast<void*>(static_cast<uintptr_t>(lds_addr)),
                                         dims,
                                         strides,
                                         box,
                                         TDMConfig{}));
    }

    public:
    // scale_log2: the softmax scale times log2(e).
    CK_TILE_DEVICE BlockResult operator()(const QRows& q_rows,
                                          const TokenRange& range,
                                          float scale_log2,
                                          void* smem) const
    {
        const uint32_t smem_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
        const index_t i_wave     = get_warp_id();
        const index_t lane       = get_lane_id();
        const index_t lane_row   = lane & 15;
        const index_t lane_half  = lane >> 4;
        const uint32_t buffer    = smem_addr + i_wave * kWaveBytes;

        const index_t num_tiles = integer_divide_ceil(range.end - range.begin, kN0);
        const index_t num_trips = max((num_tiles - i_wave + kNumWaves - 1) / kNumWaves, 0);

        // the LDS can arrive with writes of its last owner still queued
        lds_flush(smem);
        if(num_trips > 0)
            IssueTile(range, i_wave, buffer);

        // Q stays in registers. Padding rows read the last row and are not stored.
        Operand q[kKSteps];
        {
            const index_t row     = min(q_rows.row_begin + lane_row, q_rows.num_rows - 1);
            const QDataType* q_at = q_rows.q + static_cast<long_index_t>(row) * kHdimQK;
            static_for<0, kKSteps, 1>{}([&](auto i) {
                HalfOperand part[2];
                static_for<0, 2, 1>{}([&](auto j) {
                    __builtin_memcpy(
                        &part[j], q_at + i * 32 + j * 16 + lane_half * 8, sizeof(HalfOperand));
                });
                q[i] = Join(part[0], part[1]);
            });
        }

        Result o[kVSteps];
        static_for<0, kVSteps, 1>{}([&](auto i) { o[i] = Result{0.f}; });
        float row_max = -numeric<float>::infinity();
        float row_sum = 0.f;

        // of a lane's K and V reads within a tile
        const uint32_t k_lane = lane_row * kRowPitch + lane_half * 16;
        const uint32_t v_lane = (lane_half * 8 + (lane_row & 7)) * kRowPitch + (lane_row >> 3) * 16;

        for(index_t i_trip = 0; i_trip < num_trips; ++i_trip)
        {
            const index_t i_tile = i_trip * kNumWaves + i_wave;
            const uint32_t tile  = buffer + (i_trip % kStages) * kTileBytes;

            // This trip's tile has to land before the buffer of the last trip is written again, and
            // that buffer's own transfer has to have left the write queue.
            s_wait_tensorcnt<0>();
            if(i_trip + 1 < num_trips)
            {
                lds_flush(smem);
                IssueTile(
                    range, i_tile + kNumWaves, buffer + ((i_trip + 1) % kStages) * kTileBytes);
            }

            Result s[2];
            static_for<0, 2, 1>{}([&](auto t) {
                Result c = Result{0.f};
                static_for<0, kKSteps, 1>{}([&](auto i) {
                    const uint32_t at = tile + k_lane + t * 16 * kRowPitch + i * 64;
                    const Operand k = Join(LoadLds<HalfOperand>(at), LoadLds<HalfOperand>(at + 32));
                    c               = Wmma::wmma_intrinsic(k, q[i], c);
                });
                s[t] = c * scale_log2;
            });

            const index_t valid = range.end - (range.begin + i_tile * kN0);
            if(valid < kN0)
            {
                static_for<0, 2, 1>{}([&](auto t) {
                    static_for<0, 8, 1>{}([&](auto j) {
                        if(t * 16 + lane_half * 8 + j >= valid)
                            s[t][index_t{j}] = -numeric<float>::infinity();
                    });
                });
            }

            float tile_max = s[0][0];
            static_for<1, 16, 1>{}([&](auto j) { tile_max = max(tile_max, s[j / 8][j % 8]); });
            tile_max = max(tile_max, SwapHalves(tile_max));

            // O and the row sum are relative to the row max
            const float gap = tile_max - row_max;
            if(gap > 0)
            {
                const float shrink = exp2(-gap);
                row_max            = tile_max;
                row_sum *= shrink;
                static_for<0, kVSteps, 1>{}([&](auto i) { o[i] *= shrink; });
            }

            Operand p;
            float tile_sum = 0.f;
            static_for<0, 16, 1>{}([&](auto j) {
                const float x = exp2(s[j / 8][j % 8] - row_max);
                tile_sum += x;
                p[index_t{j}] = type_convert<PDataType>(x);
            });
            row_sum += tile_sum + SwapHalves(tile_sum);

            static_for<0, kVSteps, 1>{}([&](auto i) {
                const uint32_t at = tile + v_lane + i * 32;
                const Operand v =
                    Join(LoadLdsTransposed(at), LoadLdsTransposed(at + 16 * kRowPitch));
                o[i] = Wmma::wmma_intrinsic(v, p, o[i]);
            });
        }

        return CombineWaves(o, row_max, row_sum, smem_addr);
    }

    private:
    // Every wave leaves its O and row statistics in its buffers, and sums a quarter of the output
    // dims over the waves.
    CK_TILE_DEVICE static BlockResult
    CombineWaves(const Result (&o)[kVSteps], float row_max, float row_sum, uint32_t smem_addr)
    {
        const index_t i_wave    = get_warp_id();
        const index_t lane      = get_lane_id();
        const index_t lane_row  = lane & 15;
        const index_t lane_half = lane >> 4;

        const uint32_t buffer = smem_addr + i_wave * kWaveBytes;
        const uint32_t o_lane = (lane_row * kHdimV + lane_half * 8) * sizeof(float);
        static_for<0, kVSteps, 1>{}(
            [&](auto i) { StoreLds(buffer + o_lane + i * 16 * sizeof(float), o[i]); });
        if(lane_half == 0)
        {
            StoreLds(buffer + kRowStatOffs + lane_row * sizeof(float), row_max);
            StoreLds(buffer + kRowStatOffs + (kM0 + lane_row) * sizeof(float), row_sum);
        }
        block_sync_lds();

        float maxs[kNumWaves];
        float sums[kNumWaves];
        BlockResult r;
        r.row_max = -numeric<float>::infinity();
        static_for<0, kNumWaves, 1>{}([&](auto w) {
            const uint32_t stat =
                smem_addr + w * kWaveBytes + kRowStatOffs + lane_row * sizeof(float);
            maxs[w]   = LoadLds<float>(stat);
            sums[w]   = LoadLds<float>(stat + kM0 * sizeof(float));
            r.row_max = max(r.row_max, maxs[w]);
        });

        r.row_sum = 0.f;
        static_for<0, BlockResult::kSteps, 1>{}([&](auto i) { r.o[i] = Result{0.f}; });
        const uint32_t dims_offs = i_wave * BlockResult::kSteps * 16 * sizeof(float);
        static_for<0, kNumWaves, 1>{}([&](auto w) {
            // a wave without tokens weighs nothing
            const float weight =
                maxs[w] == -numeric<float>::infinity() ? 0.f : exp2(maxs[w] - r.row_max);
            r.row_sum += weight * sums[w];
            static_for<0, BlockResult::kSteps, 1>{}([&](auto i) {
                r.o[i] += weight * LoadLds<Result>(smem_addr + w * kWaveBytes + o_lane + dims_offs +
                                                   i * 16 * sizeof(float));
            });
        });
        return r;
    }
#endif
};

} // namespace ck_tile
