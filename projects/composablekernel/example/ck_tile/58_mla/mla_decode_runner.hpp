// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "ck_tile/host/reference/reference_mla_decode.hpp"
#include "mla_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The host side of one MLA decode call: the inputs, and room for the outputs.
struct mla_decode_problem
{
    using QDataType   = ck_tile::bf16_t;
    using KVDataType  = ck_tile::bf16_t;
    using ODataType   = ck_tile::bf16_t;
    using LSEDataType = float;

    ck_tile::index_t nhead     = 0;
    ck_tile::index_t page_size = 1;
    float sm_scale             = 1.f;
    bool causal                = true;

    std::vector<int32_t> qo_indptr{0};
    std::vector<int32_t> kv_indptr{0};
    std::vector<int32_t> kv_indices;
    std::vector<int32_t> kv_last_page_lens;

    ck_tile::HostTensor<QDataType> q{{0, 0, 0}};
    ck_tile::HostTensor<KVDataType> kv{{0, 0, 0, 0}};

    ck_tile::index_t batch() const { return static_cast<ck_tile::index_t>(qo_indptr.size()) - 1; }
    ck_tile::index_t total_q() const { return qo_indptr.back(); }

    ck_tile::index_t seqlen_q(ck_tile::index_t b) const { return qo_indptr[b + 1] - qo_indptr[b]; }
    ck_tile::index_t seqlen_k(ck_tile::index_t b) const
    {
        const auto pages = kv_indptr[b + 1] - kv_indptr[b];
        return pages == 0 ? 0 : (pages - 1) * page_size + kv_last_page_lens[b];
    }
    ck_tile::index_t max_seqlen_q() const
    {
        ck_tile::index_t n = 0;
        for(ck_tile::index_t b = 0; b < batch(); ++b)
            n = std::max(n, seqlen_q(b));
        return n;
    }
    ck_tile::index_t max_seqlen_k() const
    {
        ck_tile::index_t n = 0;
        for(ck_tile::index_t b = 0; b < batch(); ++b)
            n = std::max(n, seqlen_k(b));
        return n;
    }

    ck_tile::HostTensor<ODataType> make_o() const
    {
        return ck_tile::HostTensor<ODataType>(
            {total_q(), nhead, static_cast<ck_tile::index_t>(kMlaHdimV)});
    }
    ck_tile::HostTensor<LSEDataType> make_lse() const
    {
        return ck_tile::HostTensor<LSEDataType>({total_q(), nhead});
    }

    void run_reference(ck_tile::HostTensor<ODataType>& o,
                       ck_tile::HostTensor<LSEDataType>& lse) const
    {
        ck_tile::reference_mla_decode<QDataType, KVDataType, ODataType, LSEDataType>(
            q,
            kv,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            static_cast<double>(sm_scale),
            causal,
            o,
            std::ref(lse));
    }
};

// Normal Q and KV. The pages of all sequences are scattered over the cache, and the tokens past
// the end of a sequence are NaN: a kernel that lets them reach its result fails validation.
inline mla_decode_problem make_mla_decode_problem(const std::vector<int32_t>& seqlens_q,
                                                  const std::vector<int32_t>& seqlens_k,
                                                  ck_tile::index_t nhead,
                                                  ck_tile::index_t page_size,
                                                  float sm_scale,
                                                  bool causal,
                                                  uint32_t seed)
{
    if(seqlens_q.size() != seqlens_k.size())
        throw std::invalid_argument("one query and one key length per sequence");

    mla_decode_problem p;
    p.nhead     = nhead;
    p.page_size = page_size;
    p.sm_scale  = sm_scale;
    p.causal    = causal;
    for(std::size_t b = 0; b < seqlens_q.size(); ++b)
    {
        const int32_t pages = ck_tile::integer_divide_ceil(seqlens_k[b], page_size);
        p.qo_indptr.push_back(p.qo_indptr.back() + seqlens_q[b]);
        p.kv_indptr.push_back(p.kv_indptr.back() + pages);
        p.kv_last_page_lens.push_back(pages == 0 ? 0 : seqlens_k[b] - (pages - 1) * page_size);
    }

    const int32_t num_pages = std::max(p.kv_indptr.back(), 1);
    p.kv_indices.resize(p.kv_indptr.back());
    std::iota(p.kv_indices.begin(), p.kv_indices.end(), 0);
    std::mt19937 gen(seed);
    std::shuffle(p.kv_indices.begin(), p.kv_indices.end(), gen);

    p.q  = ck_tile::HostTensor<ck_tile::bf16_t>({p.total_q(), nhead, kMlaHdimQK});
    p.kv = ck_tile::HostTensor<ck_tile::bf16_t>({num_pages, page_size, 1, kMlaHdimQK});
    ck_tile::FillNormalDistribution<ck_tile::bf16_t>{0.f, 1.f, seed + 1}(p.q);
    ck_tile::FillNormalDistribution<ck_tile::bf16_t>{0.f, 1.f, seed + 2}(p.kv);
    for(ck_tile::index_t b = 0; b < p.batch(); ++b)
    {
        if(p.kv_indptr[b] == p.kv_indptr[b + 1])
            continue;
        const int32_t last = p.kv_indices[p.kv_indptr[b + 1] - 1];
        for(int32_t t = p.kv_last_page_lens[b]; t < page_size; ++t)
            for(ck_tile::index_t d = 0; d < kMlaHdimQK; ++d)
                p.kv(last, t, 0, d) = ck_tile::numeric<ck_tile::bf16_t>::quiet_NaN();
    }
    return p;
}

template <typename T>
void read_mla_decode_file(const std::string& path, T* data, std::size_t count)
{
    std::ifstream f(path, std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(data), count * sizeof(T)))
        throw std::runtime_error("cannot read " + std::to_string(count * sizeof(T)) +
                                 " bytes from " + path);
}

// A call dumped by script/dump_aiter_mla_decode.py: meta.txt with "name value" lines and one raw
// little-endian file per tensor.
inline std::map<std::string, double> read_mla_decode_meta(const std::string& dir)
{
    std::ifstream f(dir + "/meta.txt");
    if(!f)
        throw std::runtime_error("cannot open " + dir + "/meta.txt");
    std::map<std::string, double> meta;
    std::string name;
    double value;
    while(f >> name >> value)
        meta[name] = value;
    return meta;
}

inline mla_decode_problem load_mla_decode_problem(const std::string& dir)
{
    const auto meta = read_mla_decode_meta(dir);
    const auto geti = [&](const char* n) { return static_cast<int32_t>(meta.at(n)); };

    mla_decode_problem p;
    p.nhead     = geti("nhead");
    p.page_size = geti("page_size");
    p.sm_scale  = static_cast<float>(meta.at("sm_scale"));
    p.causal    = geti("causal") != 0;
    p.qo_indptr.resize(geti("batch") + 1);
    p.kv_indptr.resize(geti("batch") + 1);
    p.kv_last_page_lens.resize(geti("batch"));
    p.kv_indices.resize(geti("num_kv_indices"));
    p.q  = ck_tile::HostTensor<ck_tile::bf16_t>({geti("total_q"), p.nhead, kMlaHdimQK});
    p.kv = ck_tile::HostTensor<ck_tile::bf16_t>({geti("num_pages"), p.page_size, 1, kMlaHdimQK});
    read_mla_decode_file(dir + "/qo_indptr.bin", p.qo_indptr.data(), p.qo_indptr.size());
    read_mla_decode_file(dir + "/kv_indptr.bin", p.kv_indptr.data(), p.kv_indptr.size());
    read_mla_decode_file(
        dir + "/kv_last_page_lens.bin", p.kv_last_page_lens.data(), p.kv_last_page_lens.size());
    read_mla_decode_file(dir + "/kv_indices.bin", p.kv_indices.data(), p.kv_indices.size());
    read_mla_decode_file(dir + "/q.bin", p.q.data(), p.q.get_element_space_size());
    read_mla_decode_file(dir + "/kv.bin", p.kv.data(), p.kv.get_element_space_size());
    return p;
}
