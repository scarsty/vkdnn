#pragma once

#include "indexing_internal.h"

static constexpr uint32_t indexingSpirv32[] =
#include "indexing_spv.inc"
    ;
static constexpr uint32_t indexingSpirv64[] =
#include "indexing_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary indexingSpirv[] = { indexingSpirv32, indexingSpirv64 };
static constexpr uint32_t indexingCausalRowSpirv32[] =
#include "indexing_causal_row_spv.inc"
    ;
static constexpr uint32_t indexingCausalRowSpirv64[] =
#include "indexing_causal_row_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary indexingCausalRowSpirv[] = { indexingCausalRowSpirv32, indexingCausalRowSpirv64 };
static constexpr uint32_t embeddingBackwardAtomicSpirv32[] =
#include "embedding_backward_atomic_spv.inc"
    ;
static constexpr uint32_t embeddingBackwardAtomicSpirv64[] =
#include "embedding_backward_atomic_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary embeddingBackwardAtomicSpirv[] = { embeddingBackwardAtomicSpirv32, embeddingBackwardAtomicSpirv64 };

namespace
{
static constexpr uint32_t embeddingRowForwardSpirv32[] =
#include "embedding_row_forward_spv.inc"
    ;
static constexpr uint32_t embeddingRowForwardSpirv64[] =
#include "embedding_row_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary embeddingRowForwardSpirv[] = { embeddingRowForwardSpirv32, embeddingRowForwardSpirv64 };

static constexpr uint32_t embeddingRowAccumulateSpirv32[] =
#include "embedding_row_accumulate_spv.inc"
    ;
static constexpr uint32_t embeddingRowAccumulateSpirv64[] =
#include "embedding_row_accumulate_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary embeddingRowAccumulateSpirv[] = { embeddingRowAccumulateSpirv32, embeddingRowAccumulateSpirv64 };

static constexpr uint32_t nearestForwardPairSpirv32[] =
#include "nearest_forward_pair_spv.inc"
    ;
static constexpr uint32_t nearestForwardPairSpirv64[] =
#include "nearest_forward_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary nearestForwardPairSpirv[] = { nearestForwardPairSpirv32, nearestForwardPairSpirv64 };

static constexpr uint32_t routePairForwardSpirv32[] =
#include "route_pair_forward_spv.inc"
    ;
static constexpr uint32_t routePairForwardSpirv64[] =
#include "route_pair_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary routePairForwardSpirv[] = { routePairForwardSpirv32, routePairForwardSpirv64 };
static constexpr uint32_t routePairBackwardSpirv32[] =
#include "route_pair_backward_spv.inc"
    ;
static constexpr uint32_t routePairBackwardSpirv64[] =
#include "route_pair_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary routePairBackwardSpirv[] = { routePairBackwardSpirv32, routePairBackwardSpirv64 };

struct NearestForwardPairDivisor
{
    uint32_t multiplier, shift;
};

struct NearestForwardPairParams
{
    uint32_t pairs, srcOffset, dstPairOffset, width;
    NearestForwardPairDivisor rowDivisor, inputRowDivisor;
};
static_assert(sizeof(NearestForwardPairParams) == 32);

NearestForwardPairDivisor nearestForwardPairDivisor(uint32_t divisor)
{
    // 2^shift < divisor <= 2^(shift+1). With viewCount's 2^29 bound, reciprocal rounding adds
    // less than 2^29 / 2^(32+shift) < 1/divisor to the quotient, so flooring is exact.
    uint32_t shift = 0;
    for (uint32_t bits = divisor - 1; bits > 1; bits >>= 1) { ++shift; }
    const uint64_t numerator = uint64_t(1) << (32 + shift);
    return { uint32_t((numerator + divisor - 1) / divisor), shift };
}
}    //namespace

namespace vkdnn
{
vkdnnError_t indexingDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const IndexingParams& p, uint32_t clearElements, bool bf16)
{
    const auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    if (bf16)
    {
        if (!ctx->bf16CooperativeSupported) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t code32[] =
#include "indexing_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "indexing_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        uint32_t jobs = p.count;
        uint32_t height = p.input[1];
        if (p.op == IndexingParams::EmbedForward)
        {
            height = ((p.input[0] | p.offset[0] | p.offset[2]) & 7u) == 0 ? 8 : 1;
            jobs /= height;
        }
        if (p.op == IndexingParams::NearestForward && p.output[0] == 2 * p.input[0] && p.output[1] == 2 * p.input[1] && p.offset[2] % 2 == 0) { jobs /= 4; }
        const uint32_t groups = (jobs - 1) / 128 + 1;
        const uint32_t gx = std::min(groups, limit);
        return dispatchBuffers(ctx, memory, 3, code, &p, sizeof(p), gx, (groups - 1) / gx + 1, p.op, nullptr, p.input[0], height);
    }
    if ((p.op == IndexingParams::TileForward || (p.op == IndexingParams::TileBackward && p.value == 0)) && deviceVendorFromId(ctx->properties.vendorID) == DeviceVendor::Nvidia
        && ((p.offset[0] | p.offset[2] | p.input[0]) & 3u) == 0)
    {
        uint32_t groups = (p.count / 4 - 1) / 64 + 1;
        uint32_t x = std::min(groups, limit);
        return dispatchBuffers(ctx, memory, 3, indexingSpirv, &p, sizeof(p), x, (groups - 1) / x + 1, p.op == IndexingParams::TileForward ? INDEX_VECTOR_SUM : INDEX_VECTOR_REDUCE);
    }
    if (p.op == IndexingParams::NearestForward && p.output[0] == 2 * p.input[0] && p.offset[2] % 2 == 0)
    {
        constexpr uint32_t lanes = 64;
        const bool duplicateRows = p.output[1] == 2 * p.input[1];
        const bool vectorRows = duplicateRows && deviceVendorFromId(ctx->properties.vendorID) == DeviceVendor::Nvidia && p.input[0] % 2 == 0 && p.offset[0] % 2 == 0 && p.offset[2] % 4 == 0;
        const uint32_t pairs = p.count / 2;
        uint32_t elements = duplicateRows ? pairs / 2 : pairs;
        if (vectorRows) { elements /= 2; }
        const uint32_t groups = (elements - 1) / lanes + 1;
        const uint32_t x = std::min(groups, limit), y = (groups - 1) / x + 1;
        if (y <= ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            const auto rowsPerInput = p.output[1] / p.input[1];
            const NearestForwardPairParams pair{ pairs, p.offset[0], p.offset[2] / 2, p.input[0],
                nearestForwardPairDivisor(p.output[0]), nearestForwardPairDivisor(p.output[0] * rowsPerInput) };
            vkdnnMemory_t buffers[]{ memory[0], memory[2] };
            return dispatchBuffers(ctx, buffers, 2, nearestForwardPairSpirv, &pair, sizeof(pair), x, y, vectorRows ? 2 : uint32_t(duplicateRows));
        }
    }
    const DispatchClear clear{ 2, size_t(p.offset[2]) * sizeof(float), size_t(clearElements) * sizeof(float) };
    const auto* preclear = clearElements ? &clear : nullptr;
    if (p.op == IndexingParams::EmbedBackward && clearElements && (clearElements - 1) / 256 < limit && p.offset[2] % 4 == 0 && clearElements % 4 == 0 && deviceVendorFromId(ctx->properties.vendorID) == DeviceVendor::Nvidia)
    {
        auto fill = p;
        fill.count = clearElements;
        auto result = dispatchBuffers(ctx, memory, 3, indexingSpirv, &fill, sizeof(fill), (clearElements - 1) / 256 + 1, 1, INDEX_VECTOR_CLEAR);
        if (result != vkdnnSuccess) { return result; }
        preclear = nullptr;
    }
    if ((p.op == IndexingParams::EmbedForward || (p.op == IndexingParams::EmbedBackward && ctx->storageFloat32AtomicAdd)) && p.input[0] >= 64 && p.input[0] <= 1024)
    {
        const uint32_t tokens = p.count / p.input[0], x = std::min(tokens, limit), y = (tokens - 1) / x + 1;
        if (y <= ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            const uint32_t row[]{ tokens, p.input[0], p.offset[0], p.offset[1], p.offset[2], p.input[3] };
            if (p.op == IndexingParams::EmbedForward)
            {
                const bool nvidia = deviceVendorFromId(ctx->properties.vendorID) == DeviceVendor::Nvidia;
                const bool aligned = ((p.offset[0] | p.offset[2] | p.input[0]) & 3u) == 0;
                if (nvidia && aligned && p.input[0] <= 128)
                {
                    // Partition the workgroup into independent short rows.
                    const uint32_t rowsPerGroup = p.input[0] <= 64 ? 4 : 2;
                    const uint32_t groups = (tokens - 1) / rowsPerGroup + 1;
                    const uint32_t grid = std::min(groups, limit);
                    return dispatchBuffers(ctx, memory, 3, embeddingRowForwardSpirv, &row, sizeof(row), grid, (groups - 1) / grid + 1, rowsPerGroup == 4 ? EMBEDDING_FOUR_ROWS : EMBEDDING_TWO_ROWS);
                }
                uint32_t mode = EMBEDDING_SCALAR;
                if (nvidia && p.input[0] > 128)
                {
                    if (aligned) { mode = EMBEDDING_VECTOR; }
                    else if (p.input[0] >= 256 && p.input[0] <= 320) { mode = EMBEDDING_VECTOR_UNROLLED; }
                }
                return dispatchBuffers(ctx, memory, 3, embeddingRowForwardSpirv, &row, sizeof(row), x, y, mode);
            }
            return dispatchBuffers(ctx, memory, 3, embeddingRowAccumulateSpirv, &row, sizeof(row), x, y, 0, preclear);
        }
    }
    if (p.op == IndexingParams::Mask)
    {
        const auto rows = p.count / p.input[0];
        if ((rows - 1) / limit < ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(ctx, memory, 3, indexingCausalRowSpirv, &p, sizeof(p), std::min(rows, limit), (rows - 1) / limit + 1);
        }
    }
    const auto groups = (p.count - 1) / 64 + 1;
    const uint32_t x = std::min(groups, limit), y = (groups - 1) / x + 1;
    if (p.op == IndexingParams::RoutePairForward)
    {
        return dispatchBuffers(ctx, memory, 4, routePairForwardSpirv, &p, sizeof(p), x, y);
    }
    // A single branch must preserve the same signed-zero additions as the pair.
    if (p.op == IndexingParams::RouteBackward && ctx->preserveFloat32
        && deviceVendorFromId(ctx->properties.vendorID) == DeviceVendor::Amd)
    {
        return dispatchBuffers(ctx, memory, 3, routePairBackwardSpirv, &p, sizeof(p), x, y, 1);
    }
    if (p.op == IndexingParams::RoutePairBackward)
    {
        if (ctx->preserveFloat32)
        {
            return dispatchBuffers(ctx, memory, 3, routePairBackwardSpirv, &p, sizeof(p), x, y);
        }
        // Retain exactly the ordered ordered calls when the device cannot request FP32 preservation.
        auto branch = p;
        branch.op = IndexingParams::RouteBackward;
        const auto status = dispatchBuffers(ctx, memory, 3, indexingSpirv, &branch, sizeof(branch), x, y);
        if (status != vkdnnSuccess) { return status; }
        branch.argument = int32_t(p.input[1]);
        branch.value = 1.0f;
        return dispatchBuffers(ctx, memory, 3, indexingSpirv, &branch, sizeof(branch), x, y);
    }
    if (p.op == IndexingParams::EmbedBackward && ctx->storageFloat32AtomicAdd)
    {
        return dispatchBuffers(ctx, memory, 3, embeddingBackwardAtomicSpirv, &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, 0, preclear);
    }
    return dispatchBuffers(ctx, memory, 3, indexingSpirv, &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, INDEX_VECTOR_SCALAR, preclear);
}
}    //namespace vkdnn
