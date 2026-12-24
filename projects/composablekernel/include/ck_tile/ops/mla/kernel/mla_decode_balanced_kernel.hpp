// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/mla/kernel/mla_decode_kernel_base.hpp"

namespace ck_tile {

// MLA decode that cuts the KV of the whole batch into even shares, for sequences of different
// lengths. The host does not know the lengths: the workgroups find their share themselves.
//
// Grid: x the (row tile, share) pairs, the shares running fastest; num_splits is the number of
// shares. The sequences lie one after the other on a line, each as long as its pages plus
// kSequenceCost tokens, and share i is [T * i / num_splits, T * (i + 1) / num_splits) of its length
// T. A workgroup runs the parts of its share one by one, each a range of a sequence's KV.
//
// A sequence that lies in one share is written to the output. The parts of one that shares cut are
// partial results in the workspace: part j of a sequence is in slot first share + batch index + j,
// which no other part has. They are combined by kRadix, and the parts so combined by kRadix again,
// each time by the workgroup that arrives last. No workgroup waits for another one.
template <typename Pipeline_>
struct MlaDecodeBalancedKernel : MlaDecodeKernelBase<Pipeline_>
{
    using Base = MlaDecodeKernelBase<Pipeline_>;
    using Base::kHdimV;
    using Base::kM0;
    using Base::kPartialRow;
    using typename Base::Combine;
    using typename Base::Kargs;
    using typename Base::LSEDataType;
    using typename Base::ODataType;
    using typename Base::Pipeline;

    // What starting on a sequence costs, in tokens of its KV.
    static constexpr index_t kSequenceCost = 128;
    static constexpr index_t kRadix        = 8;
    static constexpr index_t kMaxLevels    = 4;
    static constexpr index_t kMaxShares    = kRadix * kRadix * kRadix * kRadix;

    CK_TILE_HOST_DEVICE static constexpr long_index_t
    GetNumSlots(index_t batch, index_t max_rows, index_t num_shares)
    {
        return static_cast<long_index_t>(Base::GetPaddedRows(max_rows) / kM0) *
               (num_shares + batch);
    }

    // The workspace of a launch, by [row tile][slot]: partial O of kM0 rows, then their partial
    // LSE, then kMaxLevels int32 counters, which are zero before and after a launch.
    CK_TILE_HOST static std::size_t
    GetWorkspaceSize(index_t batch, index_t max_rows, index_t num_shares)
    {
        return GetNumSlots(batch, max_rows, num_shares) *
               (kM0 * (kPartialRow + 1) * sizeof(float) + kMaxLevels * sizeof(int32_t));
    }

    CK_TILE_HOST static constexpr dim3 GridSize(const Kargs& kargs)
    {
        return dim3(Base::GetPaddedRows(kargs.max_rows) / kM0 * kargs.num_splits, 1, 1);
    }
    CK_TILE_HOST static constexpr dim3 ClusterSize(const Kargs&) { return dim3(1, 1, 1); }

    CK_TILE_DEVICE void operator()(Kargs kargs) const
    {
#if defined(__gfx125__)
        alignas(256) __shared__ char smem[Pipeline::GetSmemSize()];
        Base::LoadArguments(kargs);

        const index_t i_tile          = blockIdx.x / kargs.num_splits;
        const index_t i_share         = blockIdx.x % kargs.num_splits;
        const long_index_t num_shares = kargs.num_splits;

        // where a sequence starts on the line, and where a share does
        const auto place_of = [&](index_t i_batch) {
            return Base::LoadIndex(kargs.kv_indptr, i_batch) * kargs.page_size +
                   i_batch * kSequenceCost;
        };
        const long_index_t length = place_of(kargs.batch);
        const auto share_begin    = [&](index_t i) {
            return static_cast<index_t>(length * i / num_shares);
        };
        const index_t begin = share_begin(i_share);
        const index_t end   = share_begin(i_share + 1);

        index_t i_batch = CountSequencesBefore(kargs, begin);
        for(index_t place = place_of(i_batch); place < end; ++i_batch)
        {
            const index_t next_place = place_of(i_batch + 1);
            const Sequence seq(kargs, i_batch);
            if(i_tile * kM0 < seq.num_rows)
            {
                const auto token_at = [&](index_t at) {
                    const index_t token = max(at - place - kSequenceCost, 0);
                    return min(integer_least_multiple(token, Pipeline::kN0), seq.kv_len);
                };
                const auto result =
                    Base::RunTile(kargs, seq, i_tile, token_at(begin), token_at(end), smem);

                // the shares that hold the sequence's first and last place
                const index_t first_share =
                    min(static_cast<index_t>(((place + long_index_t{1}) * num_shares - 1) / length),
                        kargs.num_splits - 1);
                const index_t last_share =
                    static_cast<index_t>((next_place * num_shares - 1) / length);
                const auto out = Base::GetOutput(kargs, seq);
                if(first_share == last_share)
                    Base::StoreResult(result, out.o, out.lse, i_tile * kM0, seq.num_rows);
                else
                    CombineParts(kargs,
                                 result,
                                 out,
                                 i_tile,
                                 first_share + i_batch,
                                 i_share - first_share,
                                 last_share - first_share + 1,
                                 seq.num_rows,
                                 smem);
            }
            place = next_place;

            // a wave ahead of the others would copy to LDS what they still read
            block_sync_lds();
        }

        // the next owner of the LDS may start with a copy
        lds_flush(smem);
#else
        ignore = kargs;
#endif
    }

#if defined(__gfx125__)
    private:
    using typename Base::BlockResult;
    using typename Base::Sequence;

    // How many sequences end at or ahead of a place. The lanes of a wave probe the sequences
    // together, so that a batch of any practical size takes one or two round trips to memory.
    CK_TILE_DEVICE static index_t CountSequencesBefore(const Kargs& kargs, index_t place)
    {
        const index_t lane = get_lane_id();
        index_t count      = 0;
        index_t left       = kargs.batch;
        while(left > 0)
        {
            const index_t step  = integer_divide_ceil(left, Pipeline::kWaveSize);
            const index_t probe = min((lane + 1) * step, left); // sequences up to the probed one
            const index_t end_at =
                kargs.kv_indptr[count + probe] * kargs.page_size + (count + probe) * kSequenceCost;
            const bool is_before = lane * step < left && end_at <= place;
            const index_t before = __builtin_popcount(__builtin_amdgcn_ballot_w32(is_before));
            // the answer is less than a step past the last probe that held
            const index_t passed = min(before * step, left);
            count += passed;
            left = min(left - passed, step - 1);
        }
        return count;
    }

    // Leaves part i_part of num_parts of a sequence in its slot. The part that arrives last of a
    // group combines the group, up to the output. slot: that of part 0.
    CK_TILE_DEVICE static void CombineParts(const Kargs& kargs,
                                            const BlockResult& result,
                                            const typename Combine::Output& out,
                                            index_t i_tile,
                                            index_t slot,
                                            index_t i_part,
                                            index_t num_parts,
                                            index_t num_rows,
                                            void* smem)
    {
        const long_index_t num_slots = GetNumSlots(kargs.batch, kargs.max_rows, kargs.num_splits);
        const long_index_t slot0 =
            static_cast<long_index_t>(i_tile) * (kargs.num_splits + kargs.batch) + slot;
        float* const lse_parts  = kargs.workspace + num_slots * kM0 * kPartialRow;
        int32_t* const counters = reinterpret_cast<int32_t*>(lse_parts + num_slots * kM0);
        const typename Combine::Partials parts{kargs.workspace + slot0 * kM0 * kPartialRow,
                                               lse_parts + slot0 * kM0,
                                               kPartialRow,
                                               1,
                                               kM0 * kPartialRow,
                                               kM0};
        // the rows of the tile, which a slot holds from its row 0 on
        const index_t row_begin = i_tile * kM0;
        const index_t tile_rows = min(num_rows - row_begin, kM0);
        const typename Combine::Output tile_out{out.o + static_cast<long_index_t>(row_begin) *
                                                            out.row_stride_o,
                                                out.lse == nullptr ? nullptr : out.lse + row_begin,
                                                out.row_stride_o,
                                                out.row_stride_lse};

        Base::template StoreResult<true>(
            result,
            reinterpret_cast<ODataType*>(parts.o +
                                         static_cast<long_index_t>(i_part) * parts.split_stride_o),
            parts.lse + static_cast<long_index_t>(i_part) * parts.split_stride_lse,
            0,
            tile_rows);

        index_t step = 1;
        for(index_t level = 0; step < num_parts; ++level, step *= kRadix)
        {
            const index_t first = i_part / (step * kRadix) * (step * kRadix);
            const index_t count = min(integer_divide_ceil(num_parts - first, step), kRadix);
            // a group of one is where the next level looks for it
            if(count == 1)
                continue;
            if(!Combine::IsLastToArrive(
                   counters + (slot0 + first) * kMaxLevels + level, count, smem))
                return;
            const auto combine = [&](auto to_output) {
                Combine::template CombineRows<kRadix, 2, true, decltype(to_output)::value>(
                    parts, tile_out, 0, first, step, count, 0, 1, tile_rows, kHdimV);
            };
            if(step * kRadix >= num_parts)
                combine(bool_constant<true>{});
            else
                combine(bool_constant<false>{});
        }
    }
#endif
};

} // namespace ck_tile
