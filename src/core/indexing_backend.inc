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
const uint32_t nearestForwardPairSpirv[] =
#include "nearest_forward_pair_spv.inc"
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

namespace vkdnnRuntime
{
vkdnnError_t indexingDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const IndexingParams& p, uint32_t clearElements)
{
    const auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    if (p.op == IndexingParams::NearestForward && p.output[0] == 2 * p.input[0] && p.offset[2] % 2 == 0)
    {
        constexpr uint32_t lanes = 64;
        const uint32_t pairs = p.count / 2, groups = (pairs - 1) / lanes + 1;
        const uint32_t x = std::min(groups, limit), y = (groups - 1) / x + 1;
        if (y <= ctx->properties.limits.maxComputeWorkGroupCount[1])
        {
            const auto rowsPerInput = p.output[1] / p.input[1];
            const NearestForwardPairParams pair{ pairs, p.offset[0], p.offset[2] / 2, p.input[0],
                nearestForwardPairDivisor(p.output[0]), nearestForwardPairDivisor(p.output[0] * rowsPerInput) };
            vkdnnMemory_t buffers[]{ memory[0], memory[2] };
            return dispatchBuffers(ctx, buffers, 2, nearestForwardPairSpirv, sizeof(nearestForwardPairSpirv), &pair, sizeof(pair), x, y);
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
    const DispatchClear clear{ 2, size_t(p.offset[2]) * sizeof(float), size_t(clearElements) * sizeof(float) };
    const auto* preclear = clearElements ? &clear : nullptr;
    if (p.op == IndexingParams::EmbedBackward && ctx->storageFloat32AtomicAdd)
    {
        return dispatchBuffers(ctx, memory, 3, embeddingBackwardAtomicSpirv, sizeof(embeddingBackwardAtomicSpirv), &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, 0, preclear);
    }
    return dispatchBuffers(ctx, memory, 3, indexingSpirv, sizeof(indexingSpirv), &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, 0, preclear);
}
}    //namespace vkdnnRuntime
