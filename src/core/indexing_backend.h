#pragma once

#include "indexing_internal.h"

static const uint32_t indexingSpirv[] =
#include "indexing_spv.inc"
    ;
static const uint32_t indexingCausalRowSpirv[] =
#include "indexing_causal_row_spv.inc"
    ;
static const uint32_t embeddingBackwardAtomicSpirv[] =
#include "embedding_backward_atomic_spv.inc"
    ;

namespace
{
const uint32_t embeddingRowForwardSpirv[] =
#include "embedding_row_forward_spv.inc"
    ;

const uint32_t embeddingRowAccumulateSpirv[] =
#include "embedding_row_accumulate_spv.inc"
    ;

const uint32_t nearestForwardPairSpirv[] =
#include "nearest_forward_pair_spv.inc"
    ;

const uint32_t routePairForwardSpirv[] =
#include "route_pair_forward_spv.inc"
    ;
const uint32_t routePairBackwardSpirv[] =
#include "route_pair_backward_spv.inc"
    ;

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
vkdnnError_t indexingDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const IndexingParams& p, uint32_t clearElements)
{
    const auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    if (p.op == IndexingParams::NearestForward && p.output[0] == 2 * p.input[0] && p.offset[2] % 2 == 0)
    {
        constexpr uint32_t lanes = 64;
        const bool duplicateRows = p.output[1] == 2 * p.input[1];
        const uint32_t pairs = p.count / 2, elements = duplicateRows ? pairs / 2 : pairs;
        const uint32_t groups = (elements - 1) / lanes + 1;
        const uint32_t x = std::min(groups, limit), y = (groups - 1) / x + 1;
        if (y <= ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            const auto rowsPerInput = p.output[1] / p.input[1];
            const NearestForwardPairParams pair{ pairs, p.offset[0], p.offset[2] / 2, p.input[0],
                nearestForwardPairDivisor(p.output[0]), nearestForwardPairDivisor(p.output[0] * rowsPerInput) };
            vkdnnMemory_t buffers[]{ memory[0], memory[2] };
            return dispatchBuffers(ctx, buffers, 2, nearestForwardPairSpirv, sizeof(nearestForwardPairSpirv), &pair, sizeof(pair), x, y, uint32_t(duplicateRows));
        }
    }
    const DispatchClear clear{ 2, size_t(p.offset[2]) * sizeof(float), size_t(clearElements) * sizeof(float) };
    const auto* preclear = clearElements ? &clear : nullptr;
    if ((p.op == IndexingParams::EmbedForward || (p.op == IndexingParams::EmbedBackward && ctx->storageFloat32AtomicAdd)) && p.input[0] >= 64 && p.input[0] <= 1024)
    {
        const uint32_t tokens = p.count / p.input[0], x = std::min(tokens, limit), y = (tokens - 1) / x + 1;
        if (y <= ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            const uint32_t row[]{ tokens, p.input[0], p.offset[0], p.offset[1], p.offset[2], p.input[3] };
            if (p.op == IndexingParams::EmbedForward)
            {
                return dispatchBuffers(ctx, memory, 3, embeddingRowForwardSpirv, sizeof(embeddingRowForwardSpirv), &row, sizeof(row), x, y);
            }
            return dispatchBuffers(ctx, memory, 3, embeddingRowAccumulateSpirv, sizeof(embeddingRowAccumulateSpirv), &row, sizeof(row), x, y, 0, preclear);
        }
    }
    if (p.op == IndexingParams::Mask)
    {
        const auto rows = p.count / p.input[0];
        if ((rows - 1) / limit < ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(ctx, memory, 3, indexingCausalRowSpirv, sizeof(indexingCausalRowSpirv), &p, sizeof(p), std::min(rows, limit), (rows - 1) / limit + 1);
        }
    }
    const auto groups = (p.count - 1) / 64 + 1;
    const uint32_t x = std::min(groups, limit), y = (groups - 1) / x + 1;
    if (p.op == IndexingParams::RoutePairForward)
    {
        return dispatchBuffers(ctx, memory, 4, routePairForwardSpirv, sizeof(routePairForwardSpirv), &p, sizeof(p), x, y);
    }
    if (p.op == IndexingParams::RoutePairBackward)
    {
        if (ctx->preserveFloat32)
        {
            return dispatchBuffers(ctx, memory, 3, routePairBackwardSpirv, sizeof(routePairBackwardSpirv), &p, sizeof(p), x, y);
        }
        // Retain exactly the ordered legacy calls when the device cannot request FP32 preservation.
        auto branch = p;
        branch.op = IndexingParams::RouteBackward;
        const auto status = dispatchBuffers(ctx, memory, 3, indexingSpirv, sizeof(indexingSpirv), &branch, sizeof(branch), x, y);
        if (status != vkdnnSuccess) { return status; }
        branch.argument = int32_t(p.input[1]);
        branch.value = 1.0f;
        return dispatchBuffers(ctx, memory, 3, indexingSpirv, sizeof(indexingSpirv), &branch, sizeof(branch), x, y);
    }
    if (p.op == IndexingParams::EmbedBackward && ctx->storageFloat32AtomicAdd)
    {
        return dispatchBuffers(ctx, memory, 3, embeddingBackwardAtomicSpirv, sizeof(embeddingBackwardAtomicSpirv), &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, 0, preclear);
    }
    return dispatchBuffers(ctx, memory, 3, indexingSpirv, sizeof(indexingSpirv), &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, 0, preclear);
}
}    //namespace vkdnn
