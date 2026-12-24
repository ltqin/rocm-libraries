// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"

namespace ck_tile {

// Weight-absorbed MLA decode over a paged latent KV cache, one query token per sequence.
// Grid: x the row tiles of a sequence, y the sequences.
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
        index_t nhead;
        index_t page_size; // a multiple of Pipeline::kN0
        float scale_log2;  // softmax scale * log2(e)
    };

    CK_TILE_HOST static Kargs MakeKargs(const void* q_ptr,
                                        const void* kv_ptr,
                                        void* o_ptr,
                                        void* lse_ptr,
                                        const int32_t* qo_indptr,
                                        const int32_t* kv_indptr,
                                        const int32_t* kv_indices,
                                        const int32_t* kv_last_page_lens,
                                        index_t nhead,
                                        index_t page_size,
                                        float sm_scale)
    {
        return Kargs{static_cast<const QDataType*>(q_ptr),
                     static_cast<const KVDataType*>(kv_ptr),
                     static_cast<ODataType*>(o_ptr),
                     static_cast<LSEDataType*>(lse_ptr),
                     qo_indptr,
                     kv_indptr,
                     kv_indices,
                     kv_last_page_lens,
                     nhead,
                     page_size,
                     static_cast<float>(sm_scale * C_LOG2E)};
    }

    CK_TILE_HOST static constexpr dim3 GridSize(index_t batch, index_t nhead)
    {
        return dim3(integer_divide_ceil(nhead, kM0), batch, 1);
    }
    CK_TILE_HOST static constexpr dim3 BlockSize() { return dim3(kBlockSize); }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__gfx125__)
        alignas(256) __shared__ char smem[Pipeline::GetSmemSize()];

        const index_t i_tile  = blockIdx.x;
        const index_t i_batch = blockIdx.y;

        const index_t i_query    = kargs.qo_indptr[i_batch];
        const index_t page_begin = kargs.kv_indptr[i_batch];
        const index_t num_pages  = kargs.kv_indptr[i_batch + 1] - page_begin;
        const index_t kv_len =
            num_pages == 0 ? 0
                           : (num_pages - 1) * kargs.page_size + kargs.kv_last_page_lens[i_batch];

        const typename Pipeline::QRows q_rows{kargs.q_ptr + static_cast<long_index_t>(i_query) *
                                                                kargs.nhead * kHdimQK,
                                              i_tile * kM0,
                                              kargs.nhead};
        const typename Pipeline::TokenRange range{
            kargs.kv_ptr, kargs.kv_indices + page_begin, kargs.page_size, 0, kv_len};

        const auto r = Pipeline{}(q_rows, range, kargs.scale_log2, smem);

        StoreOutput(kargs, r, i_query, i_tile * kM0);
        // the next owner of the LDS may start with a copy
        lds_flush(smem);
#else
        ignore = kargs;
#endif
    }

#if defined(__gfx125__)
    CK_TILE_DEVICE static void StoreOutput(const Kargs& kargs,
                                           const typename Pipeline::BlockResult& r,
                                           index_t i_query,
                                           index_t row_begin)
    {
        using Result           = remove_cvref_t<decltype(r.o[0])>;
        constexpr index_t kDim = 8; // dims a lane holds of a step
        static_assert(sizeof(Result) == kDim * sizeof(float));

        const index_t lane = get_lane_id();
        const index_t row  = row_begin + (lane & 15);
        if(row >= kargs.nhead)
            return;
        const index_t half = lane >> 4;
        const long_index_t out_row =
            static_cast<long_index_t>(i_query) * kargs.nhead + static_cast<long_index_t>(row);

        // without a visible token the row sum is 0 and O is 0
        const float rcp         = r.row_sum > 0.f ? 1.f / r.row_sum : 0.f;
        constexpr index_t kStep = remove_cvref_t<decltype(r)>::kSteps;
        ODataType* o_at =
            kargs.o_ptr + out_row * kHdimV + get_warp_id() * kStep * 2 * kDim + half * kDim;
        static_for<0, kStep, 1>{}([&](auto i) {
            thread_buffer<ODataType, kDim> v;
            static_for<0, kDim, 1>{}(
                [&](auto j) { v(j) = type_convert<ODataType>(r.o[i][index_t{j}] * rcp); });
            __builtin_memcpy(o_at + i * 2 * kDim, &v, kDim * sizeof(ODataType));
        });

        if(kargs.lse_ptr != nullptr && get_thread_id() < 16)
        {
            constexpr float kLn2 = static_cast<float>(1.0 / C_LOG2E);
            kargs.lse_ptr[out_row] =
                r.row_sum > 0.f ? r.row_max * kLn2 + log(r.row_sum) : -numeric<float>::infinity();
        }
    }
#endif
};

} // namespace ck_tile
