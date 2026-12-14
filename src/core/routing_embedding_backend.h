#pragma once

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
    const auto& limits = context->properties.limits;
    constexpr uint32_t bindings = 7;
    if (limits.maxPerStageDescriptorStorageBuffers < bindings || limits.maxDescriptorSetStorageBuffers < bindings
        || limits.maxPerStageResources < bindings)
    {
        return vkdnnErrorNotSupported;
    }
    const uint32_t cropValues = p.w * p.h * p.c * p.n;
    const uint32_t centerValues = p.featureDim * p.g;
    uint32_t commitValues = p.copyOutput ? cropValues : 0;
    if (p.update) { commitValues = std::max(commitValues, centerValues); }
    const uint32_t limit = limits.maxComputeWorkGroupCount[0];
    const auto blockCount = [](uint32_t values)
    {
        return (values - 1) / 64 + 1;
    };
    const auto maxGroups = std::max({ p.n, p.g, blockCount(centerValues), blockCount(std::max(1u, commitValues)) });
    if ((maxGroups - 1) / limit >= limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    const auto run = [&](MoeGlobalGroupParams::Operation op, uint32_t count, uint32_t groups)
    {
        p.op = op;
        p.count = count;
        return dispatchBuffers(context, buffers, bindings, moeGlobalGroupSpirv, &p, sizeof(p),
            std::min(groups, limit), (groups - 1) / limit + 1);
    };
    auto status = run(MoeGlobalGroupParams::Pool, p.n, p.n);
    if (status == vkdnnSuccess && initialize) { status = run(MoeGlobalGroupParams::Seed, centerValues, blockCount(centerValues)); }
    if (status == vkdnnSuccess) { status = run(MoeGlobalGroupParams::Route, p.n, blockCount(p.n)); }
    if (status == vkdnnSuccess) { status = run(MoeGlobalGroupParams::Update, p.g, p.g); }
    if (status == vkdnnSuccess && commitValues) { status = run(MoeGlobalGroupParams::Commit, commitValues, blockCount(commitValues)); }
    return status;
}

vkdnnError_t sinTimeEmbedDispatch(ContextHandle context, vkdnnMemory_t* buffers, const SinTimeEmbedParams& p)
{
    const auto groups = (p.count - 1) / 64 + 1;
    const auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    return dispatchBuffers(context, buffers, 2, sinTimeEmbedSpirv, &p, sizeof(p),
        std::min(groups, limit), (groups - 1) / limit + 1);
}
}    //namespace vkdnn
