#include "context_internal.h"
#include "operator_grid_routes.h"
#include <cmath>
#include <cstring>

#include "local_attention_internal.h"
static constexpr uint32_t localAttentionSpirv32[] =
#include "local_attention_spv.inc"
    ;
static constexpr uint32_t localAttentionSpirv64[] =
#include "local_attention_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary localAttentionSpirv[] = { localAttentionSpirv32, localAttentionSpirv64 };
namespace vkdnn
{
vkdnnError_t localAttentionDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const LocalAttentionParams& p, bool bf16)
{
    const auto grid = planOperatorGrid(ctx, (p.count - 1) / 64 + 1, bf16);
    if (!grid.x) { return vkdnnErrorNotSupported; }
    if (bf16)
    {
        static constexpr uint32_t bf32[] =
#include "local_attention_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "local_attention_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

        return dispatchBuffers(ctx, memory, 4, narrow, &p, sizeof(p), grid.x, grid.y, p.op);
    }
    return dispatchBuffers(ctx, memory, 4, localAttentionSpirv, &p, sizeof(p), grid.x, grid.y);
}
}    //namespace vkdnn
