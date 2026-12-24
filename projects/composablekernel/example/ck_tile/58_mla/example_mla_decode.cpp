// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mla_decode_runner.hpp"

#include <string>
#include <tuple>
#include <vector>

auto create_args(int argc, char* argv[])
{
    ck_tile::ArgParser arg_parser;
    arg_parser.insert("v", "1", "0: no validation, 1: validate against the CPU reference")
        .insert("b", "1", "batch size")
        .insert("h", "64", "number of query heads")
        .insert("s", "1", "query tokens per sequence")
        .insert("s_k", "2048", "KV tokens per sequence; a list gives every sequence its own")
        .insert("page_size", "64", "tokens per KV page")
        .insert("scale_s", "0", "softmax scale, 0 for 1/sqrt(192)")
        .insert("causal", "1", "query i of n sees the first s_k - n + i + 1 tokens")
        .insert("seed", "11939", "random seed")
        .insert("data_dir",
                "",
                "read the inputs from a directory written by script/dump_aiter_mla_decode.py and "
                "compare with the outputs in it");

    bool result = arg_parser.parse(argc, argv);
    return std::make_tuple(result, arg_parser);
}

mla_decode_problem make_problem(const ck_tile::ArgParser& arg_parser)
{
    const std::string data_dir = arg_parser.get_str("data_dir");
    if(!data_dir.empty())
        return load_mla_decode_problem(data_dir);

    const int batch    = arg_parser.get_int("b");
    const auto s_k     = arg_parser.get_int_vec("s_k");
    float scale        = arg_parser.get_float("scale_s");
    const int seqlen_q = arg_parser.get_int("s");
    std::vector<int32_t> seqlens_k(batch);
    for(int b = 0; b < batch; ++b)
        seqlens_k[b] = s_k[std::min<std::size_t>(b, s_k.size() - 1)];
    if(!(scale > 0.f))
        scale = 1.f / std::sqrt(192.f);
    return make_mla_decode_problem(std::vector<int32_t>(batch, seqlen_q),
                                   seqlens_k,
                                   arg_parser.get_int("h"),
                                   arg_parser.get_int("page_size"),
                                   scale,
                                   arg_parser.get_bool("causal"),
                                   arg_parser.get_uint32("seed"));
}

int main(int argc, char* argv[])
{
    auto [result, arg_parser] = create_args(argc, argv);
    if(!result)
        return -1;

    const auto problem = make_problem(arg_parser);
    std::cout << "[mla_decode|bf16] b:" << problem.batch() << ", h:" << problem.nhead
              << ", total_q:" << problem.total_q() << ", max_s_k:" << problem.max_seqlen_k()
              << ", page_size:" << problem.page_size << ", causal:" << problem.causal << std::endl;

    if(arg_parser.get_int("v") == 0)
        return 0;

    auto o_ref   = problem.make_o();
    auto lse_ref = problem.make_lse();
    problem.run_reference(o_ref, lse_ref);

    bool pass                  = true;
    const std::string data_dir = arg_parser.get_str("data_dir");
    if(!data_dir.empty())
    {
        // rtol is one bf16 ulp: the two may round to neighbouring values
        auto o_ext = problem.make_o();
        read_mla_decode_file(data_dir + "/o.bin", o_ext.data(), o_ext.get_element_space_size());
        pass &= ck_tile::check_err(
            o_ext, o_ref, "Error: dumped O differs from the reference", 8e-3, 4e-3);
        if(read_mla_decode_meta(data_dir).at("has_lse") > 0)
        {
            auto lse_ext = problem.make_lse();
            read_mla_decode_file(
                data_dir + "/lse.bin", lse_ext.data(), lse_ext.get_element_space_size());
            pass &= ck_tile::check_err(
                lse_ext, lse_ref, "Error: dumped LSE differs from the reference", 2e-3, 2e-3);
        }
    }

    std::cout << "valid:" << (pass ? "y" : "n") << std::endl;
    return pass ? 0 : -2;
}
