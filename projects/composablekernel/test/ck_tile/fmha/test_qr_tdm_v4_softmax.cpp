// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "fmha_test_common.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_v4_policy.hpp"
#include "ck_tile/ops/fmha/pipeline/tile_fmha_shape.hpp"
#include "ck_tile/ops/gemm/warp/warp_wmma_gemm.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"

// Online softmax of qr_tdm_v4 over several KV tiles against an fp64 softmax of the whole row,
// with qr_tdm_sched's softmax run on the same input.

namespace {

struct MaxOp
{
    CK_TILE_HOST_DEVICE float operator()(float x, float y) const { return ck_tile::max(x, y); }
};

constexpr ck_tile::index_t kThreads = 128;
constexpr ck_tile::index_t kTiles   = 6;
constexpr float kScale              = 0.125f;
constexpr float kInf                = std::numeric_limits<float>::infinity();

using Geometry    = ck_tile::FmhaTdmSchedNativeGeometry<ck_tile::bf16_t, 128, 128, 128>;
using Tuning      = ck_tile::FmhaTdmSchedDerivedTuning<Geometry>;
using SchedPolicy = ck_tile::BlockFmhaPipelineQRKSVSTdmSchedPolicy<Geometry, Tuning>;
using V4Policy    = ck_tile::BlockFmhaPipelineQRKSVSTdmV4Policy<Geometry, Tuning>;
using Mapping     = SchedPolicy::ScoreMapping;
using Fragments   = SchedPolicy::OutputFragments;

using BlockShape = ck_tile::TileFmhaShape<ck_tile::sequence<128, 128, 32, 128, 32, 128>,
                                          ck_tile::sequence<4, 1, 1>,
                                          ck_tile::sequence<16, 16, 32>,
                                          ck_tile::sequence<4, 1, 1>,
                                          ck_tile::sequence<16, 16, 32>,
                                          true>;
using GemmPolicy =
    ck_tile::BlockGemmARegBRegCRegV2CustomPolicy<ck_tile::bf16_t,
                                                 ck_tile::bf16_t,
                                                 float,
                                                 ck_tile::sequence<4, 1, 1>,
                                                 ck_tile::WarpGemmWmma_f32_16x16x32_bf16_bf16<true>,
                                                 ck_tile::GemmLoopOrder::MNK>;
using GemmProblem =
    ck_tile::BlockGemmProblem<ck_tile::bf16_t,
                              ck_tile::bf16_t,
                              float,
                              kThreads,
                              ck_tile::TileGemmShape<ck_tile::sequence<128, 128, 32>,
                                                     ck_tile::sequence<4, 1, 1>,
                                                     ck_tile::sequence<16, 16, 32>>>;
using ScoreTile =
    decltype(ck_tile::BlockGemmARegBRegCRegV2<GemmProblem, GemmPolicy>::MakeCBlockTile());
using RowTile = decltype(ck_tile::block_tile_reduce<float>(
    ScoreTile{}, ck_tile::sequence<1>{}, MaxOp{}, -ck_tile::numeric<float>::infinity()));

template <bool Masking>
struct Problem
{
    static constexpr bool kIsGroupMode = false;
    struct FmhaMask
    {
        static constexpr bool IsMasking = Masking;
    };
    using QDataType                              = ck_tile::bf16_t;
    using KDataType                              = ck_tile::bf16_t;
    using VDataType                              = ck_tile::bf16_t;
    using PDataType                              = ck_tile::bf16_t;
    using SaccDataType                           = float;
    using OaccDataType                           = float;
    using BlockFmhaShape                         = BlockShape;
    static constexpr ck_tile::index_t kBlockSize = kThreads;
    static constexpr auto BiasEnum               = ck_tile::BlockAttentionBiasEnum::NO_BIAS;
    static constexpr bool kHasLogitsSoftCap      = false;
    static constexpr bool kHasSink               = false;
};

static_assert(ScoreTile::get_thread_buffer_size() == Mapping::kThreadBufferSize);
static_assert(RowTile::get_thread_buffer_size() == 2);

constexpr ck_tile::index_t kScores       = Mapping::kThreadBufferSize;
constexpr ck_tile::index_t kInputStride  = kTiles * kScores;
constexpr ck_tile::index_t kOutputStride = 8;

// Each lane holds half of the columns of two rows; row r is MSBs 2r and 2r + 1.
constexpr ck_tile::index_t ProbeOffset(ck_tile::index_t row)
{
    return Mapping::GetThreadBufferOffset(2 * row, 0, 0);
}

// The value the stand-in for the PV gemm weighs tile `tile` with.
constexpr float TileValue(ck_tile::index_t tile) { return 1.0f + static_cast<float>(tile); }

// Per lane: {m0, m1, l0, l1, o0, o1, largest P of row 0, largest P of row 1}. Every output
// element of a row accumulates TileValue(tile) * P at the row's probe column.
template <typename Policy, bool Masking>
__global__ void RunTiles(const float* input, float* output)
{
    using Mode                     = ck_tile::FmhaTdmSchedMode<Problem<Masking>, Policy>;
    const auto* lane_input         = input + threadIdx.x * kInputStride;
    auto* lane_output              = output + threadIdx.x * kOutputStride;
    auto row_max                   = RowTile{};
    auto row_sum                   = RowTile{};
    auto o_acc                     = Fragments::MakeZero();
    row_max.get_thread_buffer()[0] = -ck_tile::numeric<float>::infinity();
    row_max.get_thread_buffer()[1] = -ck_tile::numeric<float>::infinity();
    row_sum.get_thread_buffer()[0] = 0.0f;
    row_sum.get_thread_buffer()[1] = 0.0f;
    float largest_p[2]             = {0.0f, 0.0f};

    for(ck_tile::index_t tile = 0; tile < kTiles; ++tile)
    {
        auto score = ScoreTile{};
        for(ck_tile::index_t i = 0; i < kScores; ++i)
            score.get_thread_buffer()[i] = lane_input[tile * kScores + i];

        float scale_m0 = 1.0f;
        float scale_m1 = 1.0f;
        Policy::template RunTileSoftmax<Problem<Masking>, Mode>(
            score, row_max, row_sum, o_acc, kScale, scale_m0, scale_m1);

        for(ck_tile::index_t i = 0; i < kScores; ++i)
        {
            const auto row = Mapping::DecodeThreadBufferOffset(i).msb / 2;
            largest_p[row] = ck_tile::max(largest_p[row], float{score.get_thread_buffer()[i]});
        }
        ck_tile::static_for<0, Fragments::kNumFragments, 1>{}([&](auto ordinal) {
            constexpr ck_tile::index_t row =
                decltype(ordinal)::value / Fragments::kNumN < 2 ? 0 : 1;
            const float p = score.get_thread_buffer()[ProbeOffset(row)];
            ck_tile::static_for<0, Fragments::kElementsPerFragment, 1>{}([&](auto element) {
                o_acc.at(ordinal)[decltype(element)::value] += TileValue(tile) * p;
            });
        });
    }

    lane_output[0] = row_max.get_thread_buffer()[0];
    lane_output[1] = row_max.get_thread_buffer()[1];
    lane_output[2] = row_sum.get_thread_buffer()[0];
    lane_output[3] = row_sum.get_thread_buffer()[1];
    lane_output[4] = o_acc.at(ck_tile::number<0>{})[0];
    lane_output[5] = o_acc.at(ck_tile::number<Fragments::kNumFragments - 1>{})[7];
    lane_output[6] = largest_p[0];
    lane_output[7] = largest_p[1];
}

void CheckHip(hipError_t status, const char* operation)
{
    if(status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

template <typename Policy, bool Masking>
std::vector<float> RunOnDevice(const std::vector<float>& input)
{
    std::vector<float> output(kThreads * kOutputStride);
    float* device_input  = nullptr;
    float* device_output = nullptr;
    CheckHip(hipMalloc(&device_input, input.size() * sizeof(float)), "hipMalloc input");
    CheckHip(hipMalloc(&device_output, output.size() * sizeof(float)), "hipMalloc output");
    CheckHip(
        hipMemcpy(device_input, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice),
        "copy input");
    hipLaunchKernelGGL((RunTiles<Policy, Masking>),
                       dim3(1),
                       dim3(kThreads),
                       0,
                       nullptr,
                       device_input,
                       device_output);
    CheckHip(hipDeviceSynchronize(), "synchronize");
    CheckHip(
        hipMemcpy(
            output.data(), device_output, output.size() * sizeof(float), hipMemcpyDeviceToHost),
        "copy output");
    CheckHip(hipFree(device_input), "hipFree input");
    CheckHip(hipFree(device_output), "hipFree output");
    return output;
}

// Score of column `column` of the lane's part of `row` in tile `tile`.
using ScorePattern = float (*)(ck_tile::index_t thread,
                               ck_tile::index_t row,
                               ck_tile::index_t tile,
                               ck_tile::index_t column);

float Jitter(ck_tile::index_t thread, ck_tile::index_t row, ck_tile::index_t column)
{
    return 0.03f * static_cast<float>(thread % 37) + 0.5f * static_cast<float>(row) +
           0.011f * static_cast<float>(column);
}

// Stays within a few units of the first tile: no rebase after the first tile.
float FlatScores(ck_tile::index_t thread,
                 ck_tile::index_t row,
                 ck_tile::index_t tile,
                 ck_tile::index_t column)
{
    return -4.0f + 0.7f * static_cast<float>(tile % 3) + Jitter(thread, row, column);
}

// The maximum climbs 5 log2 units per tile (kScale * 40), so every second tile rebases.
float RampScores(ck_tile::index_t thread,
                 ck_tile::index_t row,
                 ck_tile::index_t tile,
                 ck_tile::index_t column)
{
    return -100.0f + 40.0f * static_cast<float>(tile) + Jitter(thread, row, column);
}

// Every row drifts up slowly; one row of the second wave jumps past the threshold in tile 3.
// Its wave rebases there and the other waves keep their first reference.
float OneRowJumps(ck_tile::index_t thread,
                  ck_tile::index_t row,
                  ck_tile::index_t tile,
                  ck_tile::index_t column)
{
    const bool jumps = thread / 32 == 1 && thread % 16 == 5 && row == 1 && tile >= 3;
    return (jumps ? 200.0f : 0.0f) + 0.7f * static_cast<float>(tile) + Jitter(thread, row, column);
}

// Rows without a valid key at all, rows whose first valid key is in tile 2, and dense rows.
float MaskedScores(ck_tile::index_t thread,
                   ck_tile::index_t row,
                   ck_tile::index_t tile,
                   ck_tile::index_t column)
{
    const auto kind = (thread % 16 + row) % 3;
    if(kind == 0 || (kind == 1 && tile < 2))
        return -kInf;
    return RampScores(thread, row, tile, column);
}

bool Near(double actual, double expected)
{
    return std::abs(actual - expected) <= 2e-4 * std::max(1.0, std::abs(expected));
}

template <bool Masking>
bool RunPattern(const char* name, ScorePattern pattern, bool expect_lazy_reference)
{
    std::vector<float> input(kThreads * kInputStride);
    for(ck_tile::index_t thread = 0; thread < kThreads; ++thread)
        for(ck_tile::index_t tile = 0; tile < kTiles; ++tile)
            for(ck_tile::index_t offset = 0; offset < kScores; ++offset)
            {
                const auto c = Mapping::DecodeThreadBufferOffset(offset);
                input[thread * kInputStride + tile * kScores + offset] =
                    pattern(thread, c.msb / 2, tile, (c.msb % 2) * 32 + c.pair * 2 + c.element);
            }

    const auto sched = RunOnDevice<SchedPolicy, Masking>(input);
    const auto v4    = RunOnDevice<V4Policy, Masking>(input);

    bool valid         = true;
    bool any_lazy_base = false;
    for(ck_tile::index_t thread = 0; thread < kThreads; ++thread)
    {
        // The other half of the row's columns is in the lane 16 lanes away.
        const ck_tile::index_t lanes[2] = {thread, thread ^ 16};
        for(ck_tile::index_t row = 0; row < 2; ++row)
        {
            double row_max = -kInf;
            for(const auto lane : lanes)
                for(ck_tile::index_t i = 0; i < kTiles * kScores; ++i)
                    if(Mapping::DecodeThreadBufferOffset(i % kScores).msb / 2 == row)
                        row_max = std::max<double>(row_max, input[lane * kInputStride + i]);

            double row_sum = 0.0;
            double o_ref   = 0.0;
            if(row_max > -kInf)
            {
                for(const auto lane : lanes)
                    for(ck_tile::index_t i = 0; i < kTiles * kScores; ++i)
                        if(Mapping::DecodeThreadBufferOffset(i % kScores).msb / 2 == row)
                            row_sum +=
                                std::exp2((input[lane * kInputStride + i] - row_max) * kScale);
                for(ck_tile::index_t tile = 0; tile < kTiles; ++tile)
                    o_ref += TileValue(tile) *
                             std::exp2(
                                 (input[thread * kInputStride + tile * kScores + ProbeOffset(row)] -
                                  row_max) *
                                 kScale);
            }

            for(const auto* out : {&sched, &v4})
            {
                const bool is_v4 = out == &v4;
                const double m   = (*out)[thread * kOutputStride + row];
                const double l   = (*out)[thread * kOutputStride + 2 + row];
                const double o   = (*out)[thread * kOutputStride + 4 + row];
                const double p   = (*out)[thread * kOutputStride + 6 + row];
                bool row_valid   = true;
                if(row_max == -kInf)
                {
                    row_valid = m == -kInf && l == 0.0 && o == 0.0;
                }
                else
                {
                    // Reference maximum: the row maximum for sched, within the threshold for v4.
                    const double gap = (row_max - m) * kScale;
                    row_valid &=
                        is_v4 ? gap >= 0.0 && gap <= V4Policy::kRebaseThreshold : gap == 0.0;
                    row_valid &= p <= std::exp2(is_v4 ? V4Policy::kRebaseThreshold : 0.0f) * 1.001;
                    row_valid &= Near(o / l, o_ref / row_sum);
                    row_valid &=
                        Near(m * kScale + std::log2(l), row_max * kScale + std::log2(row_sum));
                    any_lazy_base |= is_v4 && gap > 0.0;
                }
                if(!row_valid && valid)
                    std::cout << name << ": " << (is_v4 ? "v4" : "sched") << " thread " << thread
                              << " row " << row << " m " << m << " l " << l << " o " << o
                              << " largest p " << p << " row max " << row_max << " row sum "
                              << row_sum << " o ref " << o_ref << '\n';
                valid &= row_valid;
            }
        }
    }
    if(any_lazy_base != expect_lazy_reference)
    {
        std::cout << name << ": v4 reference trails the row maximum: " << any_lazy_base
                  << ", expected " << expect_lazy_reference << '\n';
        valid = false;
    }
    return valid;
}

} // namespace

using QrTdmV4Softmax = ck_tile::test::Gfx125FmhaTest;

TEST_F(QrTdmV4Softmax, FlatScoresKeepTheFirstReference)
{
    EXPECT_TRUE(RunPattern<false>("flat", FlatScores, true));
}

TEST_F(QrTdmV4Softmax, RampRebasesEverySecondTile)
{
    EXPECT_TRUE(RunPattern<false>("ramp", RampScores, true));
}

TEST_F(QrTdmV4Softmax, OneRowRebasesItsWave)
{
    EXPECT_TRUE(RunPattern<false>("one_row_jumps", OneRowJumps, true));
}

TEST_F(QrTdmV4Softmax, MaskedRows)
{
    EXPECT_TRUE(RunPattern<true>("masked", MaskedScores, true));
    EXPECT_TRUE(RunPattern<true>("masked_dense_ramp", RampScores, true));
}
