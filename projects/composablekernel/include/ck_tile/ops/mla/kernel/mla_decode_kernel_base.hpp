// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/fmha/block/block_fmha_splitkv_cluster_combine.hpp"

namespace ck_tile {

// What the kernels of weight-absorbed MLA decode over a paged latent KV cache share: the
// arguments, and running the pipeline on a tile of a sequence. They differ in how they cut the
// KV of the sequences into workgroups.
template <typename Pipeline_>
struct MlaDecodeKernelBase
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
    static_assert(Combine::kMaxHeadDim == kHdimV);

    // A partial O of the workspace is ODataType, a row in this many floats.
    static constexpr index_t kPartialRow = kHdimV * sizeof(ODataType) / sizeof(float);

    CK_TILE_HOST_DEVICE static constexpr index_t GetPaddedRows(index_t max_rows)
    {
        return integer_least_multiple(max_rows, kM0);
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
        float* workspace; // see GetWorkspaceSize of the kernel; null if that is 0
        index_t batch;
        index_t nhead;
        index_t max_rows;   // nhead times the query tokens of the sequence with the most
        index_t page_size;  // a multiple of Pipeline::kBlockTokens unless kGathersTokens
        index_t num_splits; // see the kernel
        float scale_log2;   // softmax scale * log2(e)
        bool causal;        // query i of n does not see the last n - 1 - i <= kMaxHidden tokens
    };

    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

#if defined(__gfx125__)
    using BlockResult = typename Pipeline::BlockResult;

    // One wait for all arguments: the compiler loads them next to their uses, each a round trip of
    // its own.
    CK_TILE_DEVICE static void LoadArguments(const Kargs& kargs)
    {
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
    }

    // The index arrays are uniform and read-only: scalar loads, also where the kernel has stored
    // something before.
    CK_TILE_DEVICE static index_t LoadIndex(const int32_t* indices, index_t i)
    {
        return *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
            reinterpret_cast<uintptr_t>(indices + i));
    }

    struct Sequence
    {
        index_t first_row; // of the output
        index_t num_rows;
        const int32_t* page_ids;
        index_t kv_len;

        CK_TILE_DEVICE Sequence(const Kargs& kargs, index_t i_batch)
        {
            const index_t i_query    = LoadIndex(kargs.qo_indptr, i_batch);
            const index_t num_q      = LoadIndex(kargs.qo_indptr, i_batch + 1) - i_query;
            const index_t page_begin = LoadIndex(kargs.kv_indptr, i_batch);
            const index_t num_pages  = LoadIndex(kargs.kv_indptr, i_batch + 1) - page_begin;
            const index_t last_len   = LoadIndex(kargs.kv_last_page_lens, i_batch);
            first_row                = i_query * kargs.nhead;
            num_rows                 = num_q * kargs.nhead;
            page_ids                 = kargs.kv_indices + page_begin;
            kv_len = num_pages == 0 ? 0 : (num_pages - 1) * kargs.page_size + last_len;
        }
    };

    // Tile i_tile of the sequence's rows against its tokens [begin, end); begin is a multiple of
    // the pipeline's kN0 unless the range is empty.
    CK_TILE_DEVICE static BlockResult RunTile(const Kargs& kargs,
                                              const Sequence& seq,
                                              index_t i_tile,
                                              index_t begin,
                                              index_t end,
                                              void* smem)
    {
        const typename Pipeline::QRows q_rows{
            kargs.q_ptr + static_cast<long_index_t>(seq.first_row) * kHdimQK,
            i_tile * kM0,
            seq.num_rows,
            kargs.causal ? kargs.nhead : seq.num_rows};
        const typename Pipeline::TokenRange range{
            kargs.kv_ptr, seq.page_ids, kargs.page_size, begin, end, seq.kv_len};
        return Pipeline{}(q_rows, range, kargs.scale_log2, smem);
    }

    CK_TILE_DEVICE static typename Combine::Output GetOutput(const Kargs& kargs,
                                                             const Sequence& seq)
    {
        return {kargs.o_ptr + static_cast<long_index_t>(seq.first_row) * kHdimV,
                kargs.lse_ptr == nullptr ? nullptr : kargs.lse_ptr + seq.first_row,
                kHdimV,
                1};
    }

    // The tile's rows from row_begin on; o and lse are those of row 0, lse may be null.
    // kDeviceScope: other workgroups read them during the launch.
    template <bool kDeviceScope = false>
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
            const bool has_lse = lse != nullptr && BlockResult::StoresLse() && lane < 16;
            if constexpr(kDeviceScope)
            {
                constexpr auto kScope = amd_buffer_coherence_enum::DEVICE;
                const auto o_res      = make_wave_buffer_resource(o);
                const auto o_offs =
                    reinterpret_cast<uintptr_t>(o_at[g]) - reinterpret_cast<uintptr_t>(o);
                static_for<0, kSteps, 1>{}([&](auto i) {
                    amd_buffer_store_impl<ODataType, kDims, kScope>(
                        o_out[g][i], o_res, o_offs + i * 2 * kDims * sizeof(ODataType), 0);
                });
                if(has_lse)
                {
                    thread_buffer<LSEDataType, 1> l;
                    l[number<0>{}] = lse_out[g];
                    amd_buffer_store_impl<LSEDataType, 1, kScope>(
                        l, make_wave_buffer_resource(lse), rows[g] * sizeof(LSEDataType), 0);
                }
            }
            else
            {
                static_for<0, kSteps, 1>{}([&](auto i) {
                    __builtin_memcpy(o_at[g] + i * 2 * kDims, &o_out[g][i], sizeof(o_out[g][i]));
                });
                if(has_lse)
                    lse[rows[g]] = lse_out[g];
            }
        });
    }
#endif
};

} // namespace ck_tile
