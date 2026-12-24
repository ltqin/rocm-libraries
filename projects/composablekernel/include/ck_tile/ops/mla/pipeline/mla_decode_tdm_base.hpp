// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_problem.hpp"

namespace ck_tile {

// What the gfx1250 bf16 MLA decode pipelines share: the operand layouts, the LDS layout of a KV
// tile and the softmax state of 16 rows of Q.
//
// A KV row is copied to LDS once and read twice: along the row as the K operand of QK, and
// transposed as the V operand of PV.
//
// Operand layouts (WMMA 16x16x32, wave32). An operand lane r + 16 * h holds elements
// 8 * h .. 8 * h + 7 and 16 + 8 * h .. 16 + 8 * h + 7 of the 32 of row r. A result C(m, n) lane
// n + 16 * h holds m = 8 * h .. 8 * h + 7. QK is computed as K * Q^T and PV as V * P^T, so a lane
// always holds one row of Q, and two QK results are a P operand as they are.
template <typename Problem_>
struct MlaDecodeTdmBase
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

    static_assert(std::is_same_v<QDataType, bf16_t> && std::is_same_v<KVDataType, bf16_t> &&
                      std::is_same_v<PDataType, bf16_t> && std::is_same_v<ODataType, bf16_t>,
                  "mla decode: bf16 only");
    static_assert(kHdimV % 32 == 0 && kHdimQK % 32 == 0 && kHdimV <= kHdimQK);

    static constexpr index_t kKSteps = kHdimQK / 32; // WMMAs of QK per 16 tokens
    static constexpr index_t kVSteps = kHdimV / 16;  // WMMAs of PV per 32 tokens

    // KV rows are kRowPitch apart in LDS. The TDM box is kPadElements longer than a row and the
    // tensor ends with the row, so the transfer fills the pad with zeros. The pitch is an odd
    // multiple of 16 bytes: the 16 rows a wave reads at once start on different banks.
    static constexpr index_t kPadElements = 8;
    static constexpr index_t kBoxCols     = kHdimQK + kPadElements;
    static constexpr index_t kRowPitch    = kBoxCols * sizeof(KVDataType);
    static_assert(kRowPitch % 32 == 16);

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

    using HalfOperand = ext_vector_t<int32_t, 4>;
    // CK_TILE_LDS_ADDR is empty, and a generic pointer made from an LDS offset would not point to
    // LDS.
    template <typename T>
    using LdsPtr = __attribute__((address_space(3))) T*;

    // Reads are written as a base plus a constant, which the DS instructions take as their offset.
    using LdsBytes = LdsPtr<char>;

    CK_TILE_DEVICE static LdsBytes ToLds(const void* smem)
    {
        return reinterpret_cast<LdsBytes>(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem)));
    }

    template <typename T>
    CK_TILE_DEVICE static T LoadLds(LdsBytes at)
    {
        return *reinterpret_cast<LdsPtr<const T>>(at);
    }

    template <typename T>
    CK_TILE_DEVICE static void StoreLds(LdsBytes at, const T& v)
    {
        *reinterpret_cast<LdsPtr<T>>(at) = v;
    }

    CK_TILE_DEVICE static HalfOperand LoadLdsTransposed(LdsBytes at)
    {
        return bit_cast<HalfOperand>(__builtin_amdgcn_ds_load_tr16_b128_v8bf16(
            reinterpret_cast<LdsPtr<ext_vector_t<__bf16, 8>>>(at)));
    }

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

    // What a lane reads of a block of 16 tokens in LDS, for step i of K * Q^T and of V * P^T.
    CK_TILE_DEVICE static LdsBytes KBase(LdsBytes block)
    {
        const index_t lane = get_lane_id();
        return block + ((lane & 15) * kRowPitch + (lane >> 4) * 16);
    }
    CK_TILE_DEVICE static Operand LoadK(LdsBytes k_base, index_t i)
    {
        return Join(LoadLds<HalfOperand>(k_base + i * 64),
                    LoadLds<HalfOperand>(k_base + (i * 64 + 32)));
    }
    CK_TILE_DEVICE static LdsBytes VBase(LdsBytes block)
    {
        const index_t lane = get_lane_id();
        const index_t row  = lane & 15;
        return block + (((lane >> 4) * 8 + (row & 7)) * kRowPitch + (row >> 3) * 16);
    }
    // of the two blocks of a P operand
    CK_TILE_DEVICE static Operand LoadV(LdsBytes v_base0, LdsBytes v_base1, index_t i)
    {
        return Join(LoadLdsTransposed(v_base0 + i * 32), LoadLdsTransposed(v_base1 + i * 32));
    }

    // Operands are read kReadAhead steps ahead of the WMMAs that take them. A step of 64 rows is
    // four WMMAs, which covers the latency with fewer operands in registers.
    static constexpr index_t kReadAhead = kM0 == 64 ? 4 : 6;

    // The operands in flight of a run of kSteps WMMAs, read by load(i). Read issues one of the
    // first kReadAhead reads, which can be done while another run ends; Run calls use(i, operand)
    // in order and keeps the reads ahead. The barriers hold the compiler to that order: it would
    // put every read next to its WMMA.
    struct ReadAhead
    {
        Operand v[kReadAhead];

        template <index_t I, typename Load>
        CK_TILE_DEVICE void Read(number<I> i, Load load)
        {
            static_assert(I < kReadAhead);
            v[I] = load(i);
        }
        template <typename Load>
        CK_TILE_DEVICE void Begin(Load load)
        {
            static_for<0, kReadAhead, 1>{}([&](auto i) { v[i] = load(i); });
            __builtin_amdgcn_sched_barrier(0);
        }
        template <index_t kSteps, typename Load, typename Use>
        CK_TILE_DEVICE void Run(Load load, Use use)
        {
            static_assert(kSteps >= kReadAhead);
            static_for<0, kSteps, 1>{}([&](auto i) {
                const Operand operand = v[i % kReadAhead];
                if constexpr(i + kReadAhead < kSteps)
                    v[i % kReadAhead] = load(number<i + kReadAhead>{});
                __builtin_amdgcn_sched_barrier(0);
                use(i, operand);
            });
        }
    };

    // The row max moves only when a tile exceeds it by more than this, in the log2 domain:
    // rescaling O takes a multiply per output, and P up to 2^kMaxLead does no harm in bf16.
    static constexpr float kMaxLead = 8.f;

    // The place in the page table of the next tokens to copy. The page id is read when the walk
    // gets there, a transfer ahead of its use: the read has a memory latency.
    struct PageWalk
    {
        const TokenRange& range;
        index_t token;
        index_t i_page;
        index_t in_page; // rows of the page before the token
        int32_t page;

        CK_TILE_DEVICE PageWalk(const TokenRange& range_, index_t token_)
            : range(range_),
              token(token_),
              i_page(token_ / range_.page_size),
              in_page(token_ % range_.page_size),
              page(Load())
        {
        }
        CK_TILE_DEVICE void Advance(index_t num_tokens)
        {
            token += num_tokens;
            in_page += num_tokens;
            while(in_page >= range.page_size)
            {
                in_page -= range.page_size;
                i_page += 1;
            }
            page = Load();
        }

        private:
        // scalar load: the page table is uniform and read-only. Tokens past the range have no page,
        // and page 0 of the table stands in.
        CK_TILE_DEVICE int32_t Load() const
        {
            return *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
                reinterpret_cast<uintptr_t>(range.page_ids + (token < range.end ? i_page : 0)));
        }
    };

    // Copies kRows rows of kHdimQK elements to LDS, kRowPitch apart, those from num_rows on as
    // zeros.
    template <index_t kRows>
    CK_TILE_DEVICE static void IssueRows(const KVDataType* rows, index_t num_rows, LdsBytes lds)
    {
        const uint32_t dims[2]    = {kHdimQK, static_cast<uint32_t>(max(min(num_rows, kRows), 0))};
        const uint64_t strides[2] = {kHdimQK, 0};
        const uint16_t box[2]     = {kBoxCols, kRows};
        amd_tdm_load(TDMDescriptor<KVDataType, 2>(
            rows,
            reinterpret_cast<void*>(static_cast<uintptr_t>(reinterpret_cast<uint32_t>(lds))),
            dims,
            strides,
            box,
            TDMConfig{}));
    }

    // Copies the next kRows tokens of the walk to LDS, those past the range as zeros: their V must
    // not reach PV even though their P is 0, since the cache may hold NaN there. They lie in one
    // page.
    template <index_t kRows>
    CK_TILE_DEVICE static void IssueTokens(const PageWalk& at, LdsBytes lds)
    {
        const TokenRange& range = at.range;
        const long_index_t row  = static_cast<long_index_t>(at.page) * range.page_size + at.in_page;
        IssueRows<kRows>(range.kv + row * kHdimQK, range.end - at.token, lds);
    }

    // 16 rows of Q from row on, as the operands of QK. Padding rows read the last row and are not
    // stored.
    struct QOperand
    {
        Operand step[kKSteps];
    };
    CK_TILE_DEVICE static QOperand LoadQ(const QRows& q_rows, index_t row)
    {
        const index_t lane    = get_lane_id();
        const index_t i_row   = min(row + (lane & 15), q_rows.num_rows - 1);
        const QDataType* q_at = q_rows.q + static_cast<long_index_t>(i_row) * kHdimQK;
        QOperand q;
        static_for<0, kKSteps, 1>{}([&](auto i) {
            HalfOperand part[2];
            static_for<0, 2, 1>{}([&](auto j) {
                __builtin_memcpy(
                    &part[j], q_at + i * 32 + j * 16 + (lane >> 4) * 8, sizeof(HalfOperand));
            });
            q.step[i] = Join(part[0], part[1]);
        });
        return q;
    }

    // The scores a lane holds of 16 tokens, -inf from token valid on.
    CK_TILE_DEVICE static void MaskScores(Result& s, index_t valid)
    {
        const index_t first = (get_lane_id() >> 4) * 8;
        static_for<0, 8, 1>{}([&](auto j) {
            if(first + j >= valid)
                s[index_t{j}] = -numeric<float>::infinity();
        });
    }

    // The softmax state of 16 rows. O and the row sum are relative to 2^row_max.
    struct RowState
    {
        Result o[kVSteps];
        float row_max; // log2 domain
        float row_sum;

        CK_TILE_DEVICE void Init()
        {
            static_for<0, kVSteps, 1>{}([&](auto i) { o[i] = Result{0.f}; });
            row_max = -numeric<float>::infinity();
            row_sum = 0.f;
        }

        // Takes in the log2-domain scores of a tile; p are the PV operands of its token blocks.
        template <index_t kBlocks>
        CK_TILE_DEVICE void Update(const Result (&s)[kBlocks], Operand (&p)[kBlocks / 2])
        {
            constexpr index_t kPerLane = kBlocks * 8;
            const auto at              = [&](index_t j) { return s[j / 8][j % 8]; };

            float tile_max = at(0);
            static_for<1, kPerLane, 1>{}([&](auto j) { tile_max = max(tile_max, at(j)); });
            tile_max = max(tile_max, SwapHalves(tile_max));

            const float gap = tile_max - row_max;
            if(gap > kMaxLead)
            {
                const float shrink = exp2(-gap);
                row_max            = tile_max;
                row_sum *= shrink;
                static_for<0, kVSteps, 1>{}([&](auto i) { o[i] *= shrink; });
            }

            float tile_sum = 0.f;
            static_for<0, kPerLane, 1>{}([&](auto j) {
                const float x = exp2(at(j) - row_max);
                tile_sum += x;
                p[j / 16][index_t{j % 16}] = type_convert<PDataType>(x);
            });
            row_sum += tile_sum + SwapHalves(tile_sum);
        }
    };
#endif
};

} // namespace ck_tile
