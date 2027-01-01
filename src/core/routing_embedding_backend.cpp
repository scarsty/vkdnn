#include "context_internal.h"
#include "operator_grid_routes.h"
#include <cmath>
#include <cstring>

#include "routing_embedding_internal.h"

static constexpr uint32_t moeGlobalGroupSpirv32[] =
#include "moe_global_group_spv.inc"
    ;
static constexpr uint32_t moeGlobalGroupSpirv64[] =
#include "moe_global_group_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary moeGlobalGroupSpirv[] = { moeGlobalGroupSpirv32, moeGlobalGroupSpirv64 };
static constexpr uint32_t sinTimeEmbedSpirv32[] =
#include "sin_time_embed_spv.inc"
    ;
static constexpr uint32_t sinTimeEmbedSpirv64[] =
#include "sin_time_embed_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary sinTimeEmbedSpirv[] = { sinTimeEmbedSpirv32, sinTimeEmbedSpirv64 };

namespace vkdnn
{
vkdnnError_t moeGlobalGroupDispatch(ContextHandle context, vkdnnMemory_t* buffers, MoeGlobalGroupParams p, bool initialize)
{
    const auto plan = planGlobalGroup(context, p, initialize);
    if (!plan.count) { return vkdnnErrorNotSupported; }
    for (uint32_t i = 0; i < plan.count; ++i)
    {
        const auto& stage = plan.stages[i];
        p.op = stage.op;
        p.count = stage.count;
        const auto status = dispatchBuffers(context, buffers, GlobalGroupPlan::bindings, moeGlobalGroupSpirv, &p, sizeof(p), stage.grid.x, stage.grid.y);
        if (status != vkdnnSuccess) { return status; }
    }
    return vkdnnSuccess;
}

vkdnnError_t sinTimeEmbedDispatch(ContextHandle context, vkdnnMemory_t* buffers, const SinTimeEmbedParams& p)
{
    const auto grid = planOperatorGrid(context, (p.count - 1) / 64 + 1);
    if (!grid.x) { return vkdnnErrorNotSupported; }
    return dispatchBuffers(context, buffers, 2, sinTimeEmbedSpirv, &p, sizeof(p), grid.x, grid.y);
}
}    //namespace vkdnn
