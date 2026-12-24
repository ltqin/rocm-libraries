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
    // Longest sequence in tokens, 0 if the caller does not know it: the split count then follows
    // the mean length.
    ck_tile::index_t max_seqlen_k;
    // KV splits per sequence, 0 to let mla_decode_get_num_splits choose. A count the kernel cannot
    // combine is lowered to the next one it can.
    ck_tile::index_t num_kv_splits;

    // Never derived from the 576 dims: it is mscale^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
    // of the model's own heads.
    float sm_scale;
    // Query i of qlen sees the first kv_len - qlen + i + 1 tokens. No effect on a single query.
    bool causal;

    // mla_decode_get_workspace_size bytes, zeroed ahead of the first launch. Launches that share it
    // must not overlap. Null if that size is 0.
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

// Rows (query token, head) of a workgroup's tile and tokens of a page the kernels step by.
inline constexpr ck_tile::index_t kMlaRowsPerTile       = 16;
inline constexpr ck_tile::index_t kMlaMinTokensPerSplit = 64;
// A tile's splits form one cluster, or up to kMlaMaxClusters clusters of kMlaClusterSplits.
inline constexpr ck_tile::index_t kMlaClusterSplits = 16;
inline constexpr ck_tile::index_t kMlaMaxClusters   = 16;

inline ck_tile::index_t mla_decode_get_num_row_tiles(const mla_decode_args& a)
{
    return ck_tile::integer_divide_ceil(a.nhead * a.max_seqlen_q, kMlaRowsPerTile);
}

// The largest split count at most n that the kernel can combine.
inline ck_tile::index_t mla_decode_legal_num_splits(ck_tile::index_t n,
                                                    ck_tile::index_t max_cluster)
{
    n = std::max<ck_tile::index_t>(n, 1);
    if(max_cluster < kMlaClusterSplits)
        return std::min(n, std::max<ck_tile::index_t>(max_cluster, 1));
    if(n <= kMlaClusterSplits)
        return n;
    return std::min(n / kMlaClusterSplits, kMlaMaxClusters) * kMlaClusterSplits;
}

// One workgroup per CU, as far as the sequences are long enough to cut.
inline ck_tile::index_t mla_decode_get_num_splits(const mla_decode_args& a,
                                                  const mla_decode_limits& limits)
{
    ck_tile::index_t n = a.num_kv_splits;
    if(n <= 0)
    {
        const int64_t tokens    = a.max_seqlen_k > 0 ? static_cast<int64_t>(a.max_seqlen_k)
                                                     : static_cast<int64_t>(a.num_kv_indices) *
                                                        a.page_size / std::max(a.batch, 1);
        const int64_t by_tokens = tokens / kMlaMinTokensPerSplit;
        const int64_t by_cus =
            limits.num_cu /
            std::max<int64_t>(static_cast<int64_t>(a.batch) * mla_decode_get_num_row_tiles(a), 1);
        n = static_cast<ck_tile::index_t>(std::min(by_tokens, by_cus));
    }
    return mla_decode_legal_num_splits(n, limits.max_cluster_size);
}

// The workspace holds, for every (sequence, row tile, split), the partial O in bf16 and the
// partial LSE in fp32, then kMlaClusterSplits int32 counters per (sequence, row tile).
inline std::size_t mla_decode_get_workspace_size(const mla_decode_args& a,
                                                 const mla_decode_limits& limits)
{
    const std::size_t splits = mla_decode_get_num_splits(a, limits);
    if(splits == 1)
        return 0;
    const std::size_t tiles = static_cast<std::size_t>(a.batch) * mla_decode_get_num_row_tiles(a);
    const std::size_t rows  = tiles * kMlaRowsPerTile * splits;
    return rows * (kMlaHdimV * sizeof(ck_tile::bf16_t) + sizeof(float)) +
           tiles * kMlaClusterSplits * sizeof(int32_t);
}

// Why the kernels cannot run these arguments; empty if they can.
std::string mla_decode_unsupported_reason(const mla_decode_args& args);

// Launches the kernel. Returns its time in ms if the stream config asks for it, else 0, and -1
// without launching if the arguments are not supported.
float mla_decode(const mla_decode_args& args, const ck_tile::stream_config& config);
