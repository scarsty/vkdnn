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

namespace vkdnnRuntime
{
vkdnnError_t indexingDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const IndexingParams& p, uint32_t clearElements)
{
    const auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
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
