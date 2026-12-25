// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/block/mla_decode_lds.hpp"

namespace ck_tile {

// Combines up to kRadix partial results of a tile of MLA decode. A partial has kM0
// rows of kHdimV elements of O, divided by the row sum, and the LSE of the rows.
//
// The partials come to LDS as whole tiles, kChunkRows rows of all of them at a time: scattered
// global loads of that much take several times as long. One chunk is combined while the next one is
// on its way. A lane combines a row of a chunk, kLaneDims of its dims.
template <typename ODataType_, typename LSEDataType_, index_t kM0_, index_t kHdimV_>
struct BlockMlaDecodeCombine
{
    using ODataType   = remove_cvref_t<ODataType_>;
    using LSEDataType = remove_cvref_t<LSEDataType_>;

    static constexpr index_t kM0       = kM0_;
    static constexpr index_t kHdimV    = kHdimV_;
    static constexpr index_t kRadix    = 8;
    static constexpr index_t kWaveSize = 32;
    static constexpr index_t kNumWaves = 4;

    static constexpr index_t kChunkRows = 16;
    static constexpr index_t kLaneDims  = kHdimV / (2 * kNumWaves);
    static constexpr index_t kLoadDims  = 16 / sizeof(ODataType); // of a 16-byte access
    static constexpr index_t kLoads     = kLaneDims / kLoadDims;
    static_assert(std::is_same_v<LSEDataType, float> && kM0 % kChunkRows == 0 &&
                  kHdimV % (2 * kNumWaves * kLoadDims) == 0);

    // A row is padded to an odd multiple of 16 bytes, see MlaDecodeTdmBase::kPadElements: the lanes
    // of a wave read different banks.
    static constexpr index_t kBoxCols    = kHdimV + kLoadDims;
    static constexpr index_t kRowPitch   = kBoxCols * sizeof(ODataType);
    static constexpr index_t kPartBytes  = kChunkRows * kRowPitch;
    static constexpr index_t kChunkBytes = kRadix * kPartBytes;
    static constexpr index_t kLseOffset  = 2 * kChunkBytes;
    static_assert(kRowPitch % 32 == 16);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kLseOffset + kRadix * kM0 * sizeof(LSEDataType);
    }

#if defined(__gfx125__)
    // Partial i of count is i * stride rows behind o and lse. The result is written to out_o and
    // out_lse, which may be null. In place, that is to partial 0, it is stored at device scope for
    // other workgroups to read. num_rows: of the tile's, those that exist. i_share of num_shares:
    // the workgroup's part of the chunks, for workgroups that combine a tile together.
    template <bool kInPlace>
    CK_TILE_DEVICE void operator()(ODataType* o,
                                   LSEDataType* lse,
                                   long_index_t stride,
                                   index_t count,
                                   index_t num_rows,
                                   ODataType* out_o,
                                   LSEDataType* out_lse,
                                   index_t i_share,
                                   index_t num_shares,
                                   index_t lane,
                                   void* smem,
                                   bool_constant<kInPlace>) const
    {
        constexpr auto kDevice = amd_buffer_coherence_enum::DEVICE;
        constexpr auto kStoreScope =
            kInPlace ? kDevice : amd_buffer_coherence_enum::coherence_default;

        const MlaLdsBytes lds    = mla_to_lds(smem);
        const index_t i_wave     = get_warp_id();
        const index_t lane_row   = lane & (kChunkRows - 1);
        const index_t num_chunks = max(
            integer_divide_ceil(integer_divide_ceil(num_rows, kChunkRows) - i_share, num_shares),
            0);
        // of the workgroup's chunks
        const auto first_row = [&](index_t i_chunk) {
            return (i_share + i_chunk * num_shares) * kChunkRows;
        };
        if(num_chunks == 0)
            return;

        constexpr index_t kPartsPerWave = kRadix / kNumWaves;
        const auto issue_chunk          = [&](index_t i_chunk) {
            lds_flush(smem);
            static_for<0, kPartsPerWave, 1>{}([&](auto i) {
                const index_t part = i_wave * kPartsPerWave + i;
                if(part < count)
                    mla_tdm_load<kBoxCols, kChunkRows, kDevice>(
                        o + (part * stride + first_row(i_chunk)) * kHdimV,
                        kHdimV,
                        kChunkRows,
                        kHdimV,
                        lds + ((i_chunk & 1) * kChunkBytes + part * kPartBytes));
            });
        };
        issue_chunk(0);
        if(i_wave == 0)
            mla_tdm_load<kM0, kRadix, kDevice>(lse, kM0, count, stride, lds + kLseOffset);

        // blocks of a row's dims, so that the two halves of a wave read different banks
        const index_t i_block = (i_wave & 1) + (lane / kChunkRows) * 2 + (i_wave >> 1) * 4;
        for(index_t i_chunk = 0; i_chunk < num_chunks; ++i_chunk)
        {
            s_wait_tensorcnt<0>();
            block_sync_lds();
            if(i_chunk + 1 < num_chunks)
                issue_chunk(i_chunk + 1);

            const index_t row        = first_row(i_chunk) + lane_row;
            const MlaLdsBytes lse_at = lds + (kLseOffset + row * sizeof(LSEDataType));
            wait_valu();
            float lse_max = -numeric<float>::infinity();
            static_for<0, kRadix, 1>{}([&](auto s) {
                lse_max = max(lse_max, LoadLse(lse_at, min(index_t{s}, count - 1)));
            });
            // a row without a visible token in any partial is all zeros
            const bool empty = lse_max == -numeric<float>::infinity();
            float sum        = 0.f;

            const MlaLdsBytes from = lds + ((i_chunk & 1) * kChunkBytes + lane_row * kRowPitch +
                                            i_block * kLaneDims * sizeof(ODataType));
            float acc[kLoads][kLoadDims];
            static_for<0, kLoads, 1>{}(
                [&](auto i) { static_for<0, kLoadDims, 1>{}([&](auto d) { acc[i][d] = 0.f; }); });
            // A loop, not unrolled: a workgroup runs this once or twice, and fetching the code is
            // what a longer one would wait for.
            struct
            {
                ext_vector_t<int32_t, 4> v[kLoads];
            } next;
            const auto load = [&](index_t i_part) {
                const MlaLdsBytes at = from + i_part * kPartBytes;
                wait_valu();
                static_for<0, kLoads, 1>{}([&](auto i) {
                    next.v[i] = mla_load_lds<ext_vector_t<int32_t, 4>>(at + i * 16);
                });
            };
            load(0);
#pragma clang loop unroll(disable)
            for(index_t s = 0; s < count; ++s)
            {
                const auto part = next;
                load(min(s + 1, count - 1));
                const float w = empty ? 0.f : exp2((LoadLse(lse_at, s) - lse_max) * log2e_v<float>);
                static_for<0, kLoads, 1>{}([&](auto i) {
                    const auto v = bit_cast<Values>(part.v[i]);
                    static_for<0, kLoadDims, 1>{}(
                        [&](auto d) { acc[i][d] += w * type_convert<float>(v[d]); });
                });
                sum += w;
            }
            const float rcp = empty ? 0.f : 1.f / sum;

            Values result[kLoads];
            static_for<0, kLoads, 1>{}([&](auto i) {
                static_for<0, kLoadDims, 1>{}(
                    [&](auto d) { result[i][d] = type_convert<ODataType>(acc[i][d] * rcp); });
            });
            thread_buffer<LSEDataType, 1> result_lse;
            result_lse[number<0>{}] = empty ? lse_max : log(sum) + lse_max;

            // Not with a tensor store: nothing documented orders one ahead of the count that tells
            // another workgroup of the result.
            const auto o_res   = make_wave_buffer_resource(out_o);
            const auto lse_res = make_wave_buffer_resource(out_lse);
            const index_t o_at =
                (row * kHdimV + i_block * kLaneDims) * static_cast<index_t>(sizeof(ODataType));
            const index_t out_lse_at = row * static_cast<index_t>(sizeof(LSEDataType));
            const auto store         = [&]() {
                static_for<0, kLoads, 1>{}([&](auto i) {
                    amd_buffer_store_impl<ODataType, kLoadDims, kStoreScope>(
                        result[i], o_res, o_at, i * 16);
                });
                // both halves of the wave store the same LSE
                if(out_lse != nullptr && i_wave == 0)
                    amd_buffer_store_impl<LSEDataType, 1, kStoreScope>(
                        result_lse, lse_res, out_lse_at, 0);
            };
            // see MlaDecodeKernelBase::StoreResult; a partial has room for the padding rows
            if(kInPlace || first_row(i_chunk) + kChunkRows <= num_rows)
                store();
            else if(row < num_rows)
                store();
            wait_vmem_sources();
        }
        // a wave ahead of the others must not touch the LDS they read
        block_sync_lds();
    }

    private:
    using Values = thread_buffer<ODataType, kLoadDims>;

    // at: a row's LSE in partial 0
    CK_TILE_DEVICE static float LoadLse(MlaLdsBytes at, index_t i_part)
    {
        return mla_load_lds<float>(at + i_part * kM0 * static_cast<index_t>(sizeof(LSEDataType)));
    }
#endif
};

} // namespace ck_tile
