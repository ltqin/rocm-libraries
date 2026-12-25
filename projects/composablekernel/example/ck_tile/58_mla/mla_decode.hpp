// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

// Weight-absorbed MLA attention (DeepSeek, Kimi) over a paged latent KV cache, for decode and
// speculative decode. The arguments have the names, shapes and meaning of aiter's mla_decode_fwd.
//
// The latent row is kMlaHdimV latent dims followed by kMlaHdimRope rope dims, interleaved per
// token; V is the latent part of the same row.
inline constexpr ck_tile::index_t kMlaHdimV    = 512;
inline constexpr ck_tile::index_t kMlaHdimRope = 64;
inline constexpr ck_tile::index_t kMlaHdimQK   = kMlaHdimV + kMlaHdimRope;

struct mla_decode_args
{
    const void* q_ptr;                // [total_q, nhead, 576] bf16
    const void* kv_ptr;               // [num_pages, page_size, 1, 576] bf16
    void* o_ptr;                      // [total_q, nhead, 512] bf16
    void* lse_ptr;                    // [total_q, nhead] fp32, natural log; null if not needed
    const int32_t* qo_indptr;         // [batch + 1], query rows
    const int32_t* kv_indptr;         // [batch + 1], pages
    const int32_t* kv_indices;        // [num_kv_indices], physical page of each logical page
    const int32_t* kv_last_page_lens; // [batch], tokens in the last page

    ck_tile::index_t batch;
    ck_tile::index_t total_q;
    ck_tile::index_t nhead;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t page_size;
    ck_tile::index_t num_kv_indices;
    // Longest sequence in tokens, 0 if the caller does not know it: a batch of several is then
    // taken for uneven.
    ck_tile::index_t max_seqlen_k;
    // KV splits per sequence, 0 to let mla_decode_get_plan choose, kMlaBalanced to cut the
    // sequences by their length instead. A count the kernel cannot combine is lowered to the next
    // one it can.
    ck_tile::index_t num_kv_splits;
    // Rows (query token, head) of a workgroup's tile: 16, 32, 64 or 128, 0 to let
    // mla_decode_get_plan choose.
    ck_tile::index_t rows_per_tile;

    // Never derived from the 576 dims: it is mscale^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
    // of the model's own heads.
    float sm_scale;
    // Query i of qlen sees the first kv_len - qlen + i + 1 tokens. No effect on a single query.
    bool causal;

    // At least mla_decode_get_workspace_size bytes, zeroed ahead of the first launch. Launches of
    // any shapes can share it one after the other. Null if that size is 0.
    void* workspace_ptr;
};

// Limits of the kernels and of the device that the split count depends on.
struct mla_decode_limits
{
    ck_tile::index_t num_cu;
    ck_tile::index_t max_cluster_size; // see ck_tile::get_max_cluster_size
};

// of the current device
mla_decode_limits mla_decode_get_limits();

// How a call is cut into workgroups.
struct mla_decode_plan
{
    ck_tile::index_t rows_per_tile;
    ck_tile::index_t num_splits; // of every sequence; if balanced of the whole batch
    bool balanced = false;
};

// mla_decode_args::num_kv_splits
inline constexpr ck_tile::index_t kMlaBalanced = -1;

inline constexpr ck_tile::index_t kMlaMinTokensPerSplit = 64;
// KV tokens per CU, counted for tiles of 64 rows, from which on tiles of 128 are faster.
inline constexpr ck_tile::index_t kMlaMinTokensOfTallTile = 6144;
// What the combine of a balanced plan takes longer, in tokens of a workgroup.
inline constexpr ck_tile::index_t kMlaBalanceCost = 1000;
// A tile's splits form one cluster, or up to kMlaMaxClusters clusters of kMlaClusterSplits.
inline constexpr ck_tile::index_t kMlaClusterSplits = 16;
inline constexpr ck_tile::index_t kMlaMaxClusters   = 16;

// Counters of the workspace. A tile takes kMlaClusterSplits if its splits are several clusters, a
// share of a balanced plan with several shares kMlaCountersPerShare.
inline constexpr ck_tile::index_t kMlaWorkspaceCounters = 1 << 14;
inline constexpr ck_tile::index_t kMlaCountersPerShare  = 4;

// The largest split count at most n that the kernels can combine, for num_tiles tiles of rows.
inline ck_tile::index_t
mla_decode_legal_num_splits(ck_tile::index_t n, ck_tile::index_t max_cluster, int64_t num_tiles)
{
    n = std::max<ck_tile::index_t>(n, 1);
    if(max_cluster < kMlaClusterSplits)
        return std::min(n, std::max<ck_tile::index_t>(max_cluster, 1));
    if(n <= kMlaClusterSplits)
        return n;
    if(num_tiles > kMlaWorkspaceCounters / kMlaClusterSplits)
        return kMlaClusterSplits;
    return std::min(n / kMlaClusterSplits, kMlaMaxClusters) * kMlaClusterSplits;
}

// One workgroup per CU, as far as the sequences are long enough to cut. A tile of many rows reads
// the KV less often, one of few rows leaves more CUs to the splits: the tile is the smallest whose
// splits fill a cluster, for the cost of combining a cluster hardly depends on how many it has.
inline mla_decode_plan mla_decode_get_plan(const mla_decode_args& a,
                                           const mla_decode_limits& limits)
{
    // nothing to cut; mla_decode does not launch such a call
    if(a.batch < 1 || a.nhead < 1 || a.max_seqlen_q < 1 || a.page_size < 1)
        return {16, 1};

    const int64_t rows  = static_cast<int64_t>(a.nhead) * a.max_seqlen_q;
    const auto tiles_of = [&](int64_t rows_per_tile) {
        return std::max<int64_t>(a.batch * ck_tile::integer_divide_ceil(rows, rows_per_tile), 1);
    };

    mla_decode_plan plan{a.rows_per_tile, a.num_kv_splits, a.num_kv_splits == kMlaBalanced};
    if(plan.rows_per_tile <= 0)
    {
        plan.rows_per_tile = 16;
        while(plan.rows_per_tile < 64 && plan.rows_per_tile < rows &&
              tiles_of(plan.rows_per_tile) * kMlaClusterSplits > limits.num_cu)
            plan.rows_per_tile *= 2;

        // The tile of 128 rows reads the KV from memory once where two of 64 read it twice, but
        // takes longer to start and to end: for CUs with much KV to go through.
        const int64_t tokens = a.max_seqlen_k > 0
                                   ? a.max_seqlen_k
                                   : static_cast<int64_t>(a.num_kv_indices) * a.page_size / a.batch;
        if(plan.rows_per_tile == 64 && rows > 64 &&
           tokens * tiles_of(64) >= int64_t{kMlaMinTokensOfTallTile} * limits.num_cu)
            plan.rows_per_tile = 128;
    }

    // A balanced plan has a share per CU and tile of a sequence's rows. One workgroup combines all
    // rows of a tile of a sequence that shares cut, which takes long for many rows: they have to be
    // worth it by the KV that a CU goes through, counted in tokens for 64 rows.
    const int64_t total_k          = static_cast<int64_t>(a.num_kv_indices) * a.page_size;
    ck_tile::index_t balanced_rows = a.rows_per_tile;
    if(balanced_rows <= 0)
    {
        const int64_t work             = total_k * rows / 64 / limits.num_cu;
        constexpr int64_t kLeastWork[] = {
            384, 1536, 5000}; // from which on 32, 64 and 128 are faster
        balanced_rows = 16;
        for(const int64_t least : kLeastWork)
            if(work >= least && balanced_rows < rows)
                balanced_rows *= 2;
    }
    const int64_t max_shares =
        std::min(limits.num_cu, kMlaWorkspaceCounters / kMlaCountersPerShare);
    const int64_t num_shares =
        std::clamp<int64_t>(max_shares / ck_tile::integer_divide_ceil(rows, balanced_rows),
                            1,
                            std::max<int64_t>(total_k / kMlaMinTokensPerSplit, 1));
    const auto balance = [&]() {
        plan.rows_per_tile = balanced_rows;
        plan.num_splits    = static_cast<ck_tile::index_t>(num_shares);
        plan.balanced      = true;
        return plan;
    };
    if(plan.balanced)
        return balance();

    const auto legal_splits = [&]() {
        return mla_decode_legal_num_splits(
            plan.num_splits, limits.max_cluster_size, tiles_of(plan.rows_per_tile));
    };
    if(plan.num_splits <= 0)
    {
        if(a.max_seqlen_k <= 0 && a.batch > 1)
            return balance();
        const int64_t tokens = a.max_seqlen_k > 0 ? a.max_seqlen_k : total_k;
        plan.num_splits      = static_cast<ck_tile::index_t>(std::min<int64_t>(
            tokens / kMlaMinTokensPerSplit, limits.num_cu / tiles_of(plan.rows_per_tile)));
        // combining several clusters takes longer than the second token tile of a split
        if(tokens <= 2 * kMlaMinTokensPerSplit * kMlaClusterSplits)
            plan.num_splits = std::min(plan.num_splits, kMlaClusterSplits);

        // The tokens the longest sequence leaves to a workgroup in either plan. Balancing is worth
        // it if that saves more than its costlier combine.
        const int64_t share    = std::max<int64_t>(total_k / num_shares, 1);
        const int64_t balanced = tokens / std::max<int64_t>(tokens / share, 1);
        const int64_t even     = tokens / legal_splits();
        if(a.batch > 1 && even > balanced + kMlaBalanceCost)
            return balance();
    }
    plan.num_splits = legal_splits();
    return plan;
}

// Bytes of workspace the call needs, 0 without splits.
std::size_t mla_decode_get_workspace_size(const mla_decode_args& a,
                                          const mla_decode_limits& limits);

// Why the kernels cannot run these arguments; empty if they can.
std::string mla_decode_unsupported_reason(const mla_decode_args& args);

// Launches the kernel. Returns its time in ms if the stream config asks for it, else 0, and -1
// without launching if the arguments are not supported.
float mla_decode(const mla_decode_args& args, const ck_tile::stream_config& config);
