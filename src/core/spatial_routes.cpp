#include "spatial_routes.h"
#include <algorithm>
namespace vkdnn
{
static std::optional<SpatialGrid> selectNvidiaSpatialGrid(const VkPhysicalDeviceLimits& limits, const SpatialParams& p)
{
    if (p.op == spatialValue(SpatialOperation::PrependTokenBackward) && p.position && p.beta == 0 && ((p.w | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0)
    {
        const uint32_t groups = (p.h * (p.w / 4) - 1) / 128 + 1;
        const uint32_t batches = p.n + p.interleaved;
        if (groups <= limits.maxComputeWorkGroupCount[0] && batches <= limits.maxComputeWorkGroupCount[1])
        {
            return SpatialGrid{ groups, batches, SPATIAL_VECTOR_TAIL_COPY };
        }
    }
    const bool token = p.op >= spatialValue(SpatialOperation::PrependTokenForward) && p.op <= spatialValue(SpatialOperation::FirstTokenBackward) && ((p.w | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0;
    const bool pad = (p.op == spatialValue(SpatialOperation::ReflectPadForward) && ((p.c | p.offset[1]) & 3u) == 0) || (p.op == spatialValue(SpatialOperation::ReflectPadBackward) && ((p.w | p.offset[1]) & 3u) == 0);
    if (token || pad)
    {
        const uint32_t groups = (p.count - 1) / 256 + 1;
        const uint32_t grid = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        uint32_t route;
        switch (p.op)
        {
        case SPATIAL_PREPEND_TOKEN_FORWARD: route = SPATIAL_VECTOR_PREPEND_TOKEN; break;
        case SPATIAL_PREPEND_TOKEN_BACKWARD: route = SPATIAL_VECTOR_PREPEND_BACKWARD; break;
        case SPATIAL_FIRST_TOKEN_FORWARD: route = SPATIAL_VECTOR_FIRST_TOKEN; break;
        case SPATIAL_FIRST_TOKEN_BACKWARD: route = SPATIAL_VECTOR_FIRST_BACKWARD; break;
        case SPATIAL_REFLECT_PAD_FORWARD: route = SPATIAL_VECTOR_REFLECT; break;
        case SPATIAL_REFLECT_PAD_BACKWARD: route = SPATIAL_VECTOR_REFLECT_BACKWARD; break;
        default: return SpatialGrid{ 0, 0, 0, vkdnnErrorInvalidValue };
        }
        return SpatialGrid{ grid, (groups - 1) / grid + 1, route };
    }

    return std::nullopt;
}

SpatialGrid planConcatMany(ContextHandle context, const SpatialParams& p)
{
    const auto& limits = context->properties.limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 32 || limits.maxDescriptorSetStorageBuffers < 32 || limits.maxPerStageResources < 32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128)
    {
        return { 0, 0, 0, vkdnnErrorNotSupported };
    }
    if (p.w == p.h && p.w < 512) { return { (p.w * p.n - 1) / 512 + 1, p.interleaved, p.c }; }
    const uint32_t first = (p.w - 1) / 512 + 1, rest = (p.h - 1) / 512 + 1;
    const uint32_t mode = context->isNvidiaVendor() ? p.c | (p.interleaved << 1) : p.c;
    return { first + rest * (p.interleaved - 1), p.n, mode };
}
std::optional<SpatialLossPlan> planSpatialLoss(ContextHandle context, const SpatialParams& p, bool bf16)
{
    if (bf16 && !context->storageBuffer16BitAccess) { return std::nullopt; }
    const auto& limits = context->properties.limits;
    if (!context->preserveFloat32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128) { return std::nullopt; }
    const bool gradient = p.op == spatialValue(SpatialOperation::IndexedCrossEntropyBackward);
    const bool l1 = p.op == spatialValue(SpatialOperation::L1LossMean);
    // Small spatial grids need more parallelism across classes.
    const bool parallel = gradient && p.c >= 64
        && (bf16 ? context->isNvidiaVendor() && p.count <= 2048 : context->isNvidiaVendor() || context->isAmdVendor());
    const uint32_t mode = l1 ? LOSS_L1_PARTIAL : (p.c >= 128 || parallel ? LOSS_INDEXED_CHANNEL_REDUCTION : LOSS_INDEXED_SCALAR);
    const uint32_t groups = mode == LOSS_INDEXED_CHANNEL_REDUCTION ? p.count : (p.count - 1) / 128 + 1;
    const uint32_t finish = l1 && context->isAmdVendor() ? LOSS_MERGE_COMPENSATED : LOSS_MERGE;
    return SpatialLossPlan{ std::min(groups, 4096u), mode, finish, gradient };
}
SpatialGrid planSpatialGrid(ContextHandle context, const SpatialParams& p)
{
    if (context->isNvidiaVendor())
    {
        if (auto grid = selectNvidiaSpatialGrid(context->properties.limits, p)) { return *grid; }
    }
    if (p.op == spatialValue(SpatialOperation::ReflectPadForward) && p.w >= 32 && p.w <= 512)
    {
        const uint32_t rows = p.count / p.c;
        const uint32_t grid = std::min(rows, context->properties.limits.maxComputeWorkGroupCount[0]);
        return { grid, (rows - 1) / grid + 1, 0, vkdnnSuccess, true };
    }
    auto count = p.count;
    if ((p.op == spatialValue(SpatialOperation::BlurPoolBackward) || p.op == spatialValue(SpatialOperation::ApsBackward)) && p.w % 2 == 0 && p.h % 2 == 0) { count /= 4; }
    if (p.op == spatialValue(SpatialOperation::BilinearForward) && p.c == 2 * p.w && p.n == 2 * p.h) { count /= 4; }
    if (p.op == spatialValue(SpatialOperation::BilinearForward) && p.c == 4ull * p.w && p.n == 4ull * p.h) { count /= 4; }
    if (p.c == 8ull * p.w && p.n == 8ull * p.h)
    {
        if (p.op == spatialValue(SpatialOperation::BilinearForward))
        {
            count /= 8;
        }
        if (p.op == spatialValue(SpatialOperation::BilinearBackward))
        {
            count *= 16;
        }
    }
    auto groups = (count - 1) / 64 + 1;
    auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    return { std::min(groups, limit), (groups - 1) / limit + 1, 0 };
}
}    //namespace vkdnn
