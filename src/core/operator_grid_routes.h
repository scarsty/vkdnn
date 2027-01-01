#pragma once
#include "context_internal.h"
#include "routing_embedding_internal.h"
#include <algorithm>
namespace vkdnn
{
struct OperatorGrid
{
    uint32_t x = 0, y = 0;
};
// Counts are expressed in workgroups. A zero grid indicates an unavailable candidate.
inline OperatorGrid planOperatorGrid(ContextHandle context, uint32_t groups, bool bf16 = false)
{
    const auto& limits = context->properties.limits;
    const auto x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    if (!x || (bf16 && !context->storageBuffer16BitAccess)) { return {}; }
    return { x, (groups - 1) / x + 1 };
}
struct RoiPlan
{
    OperatorGrid grid;
    bool atomic;
};
inline RoiPlan planRoiAlign(ContextHandle context, uint32_t count, bool backward)
{
    return { planOperatorGrid(context, (count - 1) / 64 + 1), backward && context->storageFloat32AtomicAdd };
}
struct GroupStage
{
    MoeGlobalGroupParams::Operation op;
    uint32_t count;
    OperatorGrid grid;
};
struct GlobalGroupPlan
{
    static constexpr uint32_t bindings = 7;
    GroupStage stages[5]{};
    uint32_t count = 0;
};
inline GlobalGroupPlan planGlobalGroup(ContextHandle context, const MoeGlobalGroupParams& p, bool initialize)
{
    const auto& limits = context->properties.limits;
    constexpr uint32_t bindings = GlobalGroupPlan::bindings;
    if (limits.maxPerStageDescriptorStorageBuffers < bindings || limits.maxDescriptorSetStorageBuffers < bindings
        || limits.maxPerStageResources < bindings)
    {
        return {};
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
    if (!limit || (maxGroups - 1) / limit >= limits.maxComputeWorkGroupCount[1]) { return {}; }
    GlobalGroupPlan plan;
    const auto append = [&](MoeGlobalGroupParams::Operation op, uint32_t count, uint32_t groups)
    {
        plan.stages[plan.count++] = { op, count, planOperatorGrid(context, groups) };
    };
    append(MoeGlobalGroupParams::Pool, p.n, p.n);
    if (initialize) { append(MoeGlobalGroupParams::Seed, centerValues, blockCount(centerValues)); }
    append(MoeGlobalGroupParams::Route, p.n, blockCount(p.n));
    append(MoeGlobalGroupParams::Update, p.g, p.g);
    if (commitValues) { append(MoeGlobalGroupParams::Commit, commitValues, blockCount(commitValues)); }
    return plan;
}
}    //namespace vkdnn
