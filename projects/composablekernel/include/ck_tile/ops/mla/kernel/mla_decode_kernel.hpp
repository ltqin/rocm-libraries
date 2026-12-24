// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_splitkv_cluster_combine.hpp"

namespace ck_tile {

// Weight-absorbed MLA decode over a paged latent KV cache, one query token per sequence.
//
// Grid: x the (row tile, KV split) pairs of a sequence, the splits running fastest, y the
// sequences. The splits of a row tile leave partial results in a workspace and combine them
// themselves, so they are launched as one workgroup cluster, or as several of kMaxClusterSplits.
template <typename Pipeline_>
struct MlaDecodeKernel
{
    using Pipeline    = remove_cvref_t<Pipeline_>;
    using QDataType   = typename Pipeline::QDataType;
    using KVDataType  = typename Pipeline::KVDataType;
    using ODataType   = typename Pipeline::ODataType;
    using LSEDataType = typename Pipeline::LSEDataType;

    static constexpr index_t kBlockSize = Pipeline::kBlockSize;
    static constexpr index_t kM0        = Pipeline::kM0;
    static constexpr index_t kHdimV     = Pipeline::kHdimV;
    static constexpr index_t kHdimQK    = Pipeline::kHdimQK;

    using Combine =
        BlockFmhaSplitKVClusterCombine<float, ODataType, LSEDataType, kM0, kBlockSize, kHdimV / 8>;
    static constexpr index_t kMaxClusterSplits = Combine::kMaxShares;
    static_assert(Combine::kMaxHeadDim == kHdimV);

    // The workspace of a launch: partial O (ODataType, a row in kPartialRow floats), then partial
    // LSE, both [batch][num_splits][rows], then int32 counters [batch][row
    // tile][kMaxClusterSplits], which are zero before and after a launch.
    static constexpr index_t kPartialRow = kHdimV * sizeof(ODataType) / sizeof(float);

    CK_TILE_HOST_DEVICE static constexpr index_t GetPaddedRows(index_t max_rows)
    {
        return integer_least_multiple(max_rows, kM0);
    }

    CK_TILE_HOST static std::size_t
    GetWorkspaceSize(index_t batch, index_t max_rows, index_t num_splits)
    {
        if(num_splits == 1)
            return 0;
        const std::size_t tiles = static_cast<std::size_t>(batch) * GetPaddedRows(max_rows) / kM0;
        return tiles * num_splits * kM0 * (kPartialRow + 1) * sizeof(float) +
               tiles * kMaxClusterSplits * sizeof(int32_t);
    }

    struct Kargs
    {
        const QDataType* q_ptr;   // [total_q, nhead, kHdimQK]
        const KVDataType* kv_ptr; // [num_pages, page_size, 1, kHdimQK]
        ODataType* o_ptr;         // [total_q, nhead, kHdimV]
        LSEDataType* lse_ptr;     // [total_q, nhead], natural log; may be null
        const int32_t* qo_indptr;
        const int32_t* kv_indptr;
        const int32_t* kv_indices;
        const int32_t* kv_last_page_lens;
        float* workspace; // see GetWorkspaceSize; null with one split
        index_t batch;
        index_t nhead;
        index_t max_rows;   // nhead times the query tokens of the sequence with the most
        index_t page_size;  // a multiple of Pipeline::kBlockTokens unless kGathersTokens
        index_t num_splits; // up to kMaxClusterSplits, or up to that many times kMaxClusterSplits
        float scale_log2;   // softmax scale * log2(e)
        bool causal;        // query i of n does not see the last n - 1 - i <= kMaxHidden tokens
    };

    CK_TILE_HOST static constexpr dim3 GridSize(const Kargs& kargs)
    {
        return dim3(GetPaddedRows(kargs.max_rows) / kM0 * kargs.num_splits, kargs.batch, 1);
    }
    CK_TILE_HOST static constexpr dim3 ClusterSize(const Kargs& kargs)
    {
        return dim3(min(kargs.num_splits, kMaxClusterSplits), 1, 1);
    }
    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__gfx125__)
        alignas(256) __shared__ char smem[Pipeline::GetSmemSize()];

        // One wait for all arguments: the compiler loads them next to their uses, each a round trip
        // of its own.
        asm volatile("" ::"s"(kargs.num_splits),
                     "s"(kargs.nhead),
                     "s"(kargs.page_size),
                     "s"(kargs.q_ptr),
                     "s"(kargs.kv_ptr),
                     "s"(kargs.qo_indptr),
                     "s"(kargs.kv_indptr),
                     "s"(kargs.kv_indices),
                     "s"(kargs.kv_last_page_lens),
                     "s"(kargs.scale_log2),
                     "s"(kargs.max_rows));

        const index_t i_tile  = blockIdx.x / kargs.num_splits;
        const index_t i_split = blockIdx.x % kargs.num_splits;
        const index_t i_batch = blockIdx.y;

        const index_t i_query    = kargs.qo_indptr[i_batch];
        const index_t num_rows   = (kargs.qo_indptr[i_batch + 1] - i_query) * kargs.nhead;
        const index_t page_begin = kargs.kv_indptr[i_batch];
        const index_t num_pages  = kargs.kv_indptr[i_batch + 1] - page_begin;
        const index_t last_len   = kargs.kv_last_page_lens[i_batch];
        const index_t kv_len = num_pages == 0 ? 0 : (num_pages - 1) * kargs.page_size + last_len;

        // the splits differ by at most one token tile; with fewer tiles than splits some are empty
        constexpr index_t kN0    = Pipeline::kN0;
        const long_index_t tiles = integer_divide_ceil(kv_len, kN0);
        const auto tokens_before = [&](index_t split) {
            return min(static_cast<index_t>(tiles * split / kargs.num_splits) * kN0, kv_len);
        };
        const typename Pipeline::QRows q_rows{kargs.q_ptr + static_cast<long_index_t>(i_query) *
                                                                kargs.nhead * kHdimQK,
                                              i_tile * kM0,
                                              num_rows,
                                              kargs.causal ? kargs.nhead : num_rows};
        // a tile past the rows of its sequence only takes part in the combine
        const index_t split_end = i_tile * kM0 < num_rows ? i_split + 1 : i_split;
        const typename Pipeline::TokenRange range{kargs.kv_ptr,
                                                  kargs.kv_indices + page_begin,
                                                  kargs.page_size,
                                                  tokens_before(i_split),
                                                  tokens_before(split_end),
                                                  kv_len};

        const auto result = Pipeline{}(q_rows, range, kargs.scale_log2, smem);

        const long_index_t out_row = static_cast<long_index_t>(i_query) * kargs.nhead;
        const typename Combine::Output out{kargs.o_ptr + out_row * kHdimV,
                                           kargs.lse_ptr == nullptr ? nullptr
                                                                    : kargs.lse_ptr + out_row,
                                           kHdimV,
                                           1};
        if(kargs.num_splits == 1)
            StoreResult(result, out.o, out.lse, i_tile * kM0, num_rows);
        else
            CombineSplits(kargs, result, out, i_batch, i_tile, i_split, num_rows, smem);

        // the next owner of the LDS may start with a copy
        lds_flush(smem);
#else
        ignore = kargs;
#endif
    }

#if defined(__gfx125__)
    private:
    using BlockResult = typename Pipeline::BlockResult;

    // The tile's rows from row_begin on; o and lse are those of row 0, lse may be null.
    CK_TILE_DEVICE static void StoreResult(const BlockResult& result,
                                           ODataType* o,
                                           LSEDataType* lse,
                                           index_t row_begin,
                                           index_t num_rows)
    {
        constexpr index_t kDims  = 8; // that a lane holds of a step
        constexpr index_t kSteps = BlockResult::kSteps;
        static_assert(sizeof(result.group[0].o[0]) == kDims * sizeof(float));

        constexpr index_t kGroups = BlockResult::kGroups;
        const index_t lane        = get_lane_id();

        // All addresses and values come ahead of the first store: one that had to reuse the address
        // register of a store before it would wait for that store's address translation.
        ODataType* o_at[kGroups];
        thread_buffer<ODataType, kDims> o_out[kGroups][kSteps];
        LSEDataType lse_out[kGroups];
        index_t rows[kGroups];
        static_for<0, kGroups, 1>{}([&](auto g) {
            const auto& part = result.group[g];
            rows[g]          = row_begin + BlockResult::FirstRow(g) + (lane & 15);
            o_at[g] =
                o + rows[g] * kHdimV + BlockResult::FirstStep() * 2 * kDims + (lane >> 4) * kDims;
            // without a visible token the row sum is 0 and so is O
            const float rcp = part.row_sum > 0.f ? 1.f / part.row_sum : 0.f;
            static_for<0, kSteps, 1>{}([&](auto i) {
                static_for<0, kDims, 1>{}([&](auto j) {
                    o_out[g][i](j) = type_convert<ODataType>(part.o[i][index_t{j}] * rcp);
                });
            });
            constexpr float kLn2 = static_cast<float>(1.0 / C_LOG2E);
            lse_out[g]           = part.row_sum > 0.f ? part.row_max * kLn2 + log(part.row_sum)
                                                      : -numeric<float>::infinity();
        });
        __builtin_amdgcn_sched_barrier(0);
        static_for<0, kGroups, 1>{}([&](auto g) {
            if(rows[g] >= num_rows)
                return;
            static_for<0, kSteps, 1>{}([&](auto i) {
                __builtin_memcpy(o_at[g] + i * 2 * kDims, &o_out[g][i], sizeof(o_out[g][i]));
            });
            if(lse != nullptr && BlockResult::StoresLse() && lane < 16)
                lse[rows[g]] = lse_out[g];
        });
    }

    // Leaves the split's partial result in the workspace and, with the other splits of the tile,
    // combines them into the output.
    CK_TILE_DEVICE static void CombineSplits(const Kargs& kargs,
                                             const BlockResult& result,
                                             const typename Combine::Output& out,
                                             index_t i_batch,
                                             index_t i_tile,
                                             index_t i_split,
                                             index_t num_rows,
                                             void* smem)
    {
        const index_t rows           = GetPaddedRows(kargs.max_rows);
        const long_index_t part_rows = static_cast<long_index_t>(kargs.num_splits) * rows;
        float* const lse_parts       = kargs.workspace + kargs.batch * part_rows * kPartialRow;
        const typename Combine::Partials parts{kargs.workspace + i_batch * part_rows * kPartialRow,
                                               lse_parts + i_batch * part_rows,
                                               kPartialRow,
                                               1,
                                               rows * kPartialRow,
                                               rows};
        StoreResult(result,
                    reinterpret_cast<ODataType*>(parts.o + static_cast<long_index_t>(i_split) *
                                                               parts.split_stride_o),
                    parts.lse + static_cast<long_index_t>(i_split) * parts.split_stride_lse,
                    i_tile * kM0,
                    num_rows);

        if(kargs.num_splits <= kMaxClusterSplits)
            Combine::Combine(parts, out, i_tile * kM0, i_split, kargs.num_splits, num_rows, kHdimV);
        else
        {
            int32_t* const counters =
                reinterpret_cast<int32_t*>(lse_parts + kargs.batch * part_rows) +
                (static_cast<long_index_t>(i_batch) * (rows / kM0) + i_tile) * kMaxClusterSplits;
            Combine::CombineClusters(parts,
                                     out,
                                     i_tile * kM0,
                                     i_split,
                                     kMaxClusterSplits,
                                     kargs.num_splits,
                                     num_rows,
                                     kHdimV,
                                     counters,
                                     smem);
        }
    }
#endif
};

} // namespace ck_tile
