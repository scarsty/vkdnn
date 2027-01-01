#include "normalization_routes.h"
#include <algorithm>
namespace vkdnn
{
RmsPlan planRms(ContextHandle context, const RmsParams& p, uint32_t count)
{
    if (count > context->properties.limits.maxComputeWorkGroupCount[0] || p.width < 32) { return { (count - 1) / 64 + 1, 0 }; }
    if (p.mode == RMS_MODE_SCALE_GRADIENT && p.width % 4 == 0 && p.width >= 256 && p.rows >= 512 && context->isNvidiaVendor())
    {
        return { p.width / 4, RMS_SCALE_GRADIENT_STRIP };
    }
    return { count, RMS_COOPERATIVE };
}
static bool layerBindings(const VkPhysicalDeviceLimits& limits)
{
    return limits.maxPerStageDescriptorStorageBuffers >= 7 && limits.maxDescriptorSetStorageBuffers >= 7 && limits.maxPerStageResources >= 7;
}
Bf16LayerPlan planBf16LayerRows(ContextHandle context, const LayerRowsParams& p)
{
    const auto& limits = context->properties.limits;
    if (!context->storageBuffer16BitAccess || !context->softmaxSubgroupSupported || !layerBindings(limits)) { return {}; }
    const bool wideForward = !p.backward && p.width >= 512 && p.width % 128 == 0;
    const uint32_t groups = wideForward ? p.rows : (p.rows - 1) / 4 + 1, gx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    if (p.backward)
    {
        const uint32_t parts = (p.rows - 1) / 128 + 1;
        const size_t bytes = size_t(parts) * p.width * 2 * sizeof(float);
        if (parts > limits.maxComputeWorkGroupCount[0] || bytes > limits.maxStorageBufferRange || bytes > 64ull * 1024 * 1024) { return {}; }

        return { gx, (groups - 1) / gx + 1, parts, bytes };
    }
    return { gx, (groups - 1) / gx + 1 };
}
LayerPlan planLayerRows(ContextHandle context, const LayerRowsParams& p)
{
    const auto& limits = context->properties.limits;
    LayerPlan plan{};
    plan.groups = p.rows + (p.backward ? (p.width + 1) / 2 : 0);
    if (!context->preserveFloat32 || !layerBindings(limits) || plan.groups > limits.maxComputeWorkGroupCount[0]) { return {}; }
    if (!p.backward && p.stats && p.width >= 384 && p.width <= 2048 && context->isAmdVendor()
        && context->arithmeticSubgroupSupported && limits.maxComputeSharedMemorySize >= 256 * sizeof(float))
    {
        plan.compact = p.width <= 1024 ? 8 : 16;
        return plan;
    }
    // Keep one row per subgroup only for tensors with at least 32 MiB per full output.
    // Wider strips amortize shuffles while preserving the original summation order.
    if (!p.backward && !p.stats && context->batchTrainPlaneSupported && context->firstDwShuffleSupported && (p.width == 768 || p.width == 1536) && uint64_t(p.rows) * p.width >= 8388608 && context->isNvidiaVendor())
    {
        plan.warp = p.width / 192;
        return plan;
    }
    // A wave owns a strip of complete rows and emits one pair of column partials.
    // Intermediate tensors fit the cache better with the existing separate passes.
    const uint64_t elements = uint64_t(p.rows) * p.width;
    const bool largeStrip = elements >= 16u * 1024 * 1024 && p.width <= 1024;
    const bool smallStrip = p.width >= 320 && elements <= (p.width > 1024 ? 3u : 5u) * 1024 * 1024;
    if (p.backward && p.stats && (largeStrip || smallStrip) && context->isAmdVendor() && context->layerStripSupported
        && p.width >= 64 && p.width <= 1536 && p.width % 32 == 0 && p.rows >= 1024)
    {
        uint32_t stripRows = 8;
        if (p.width <= 128) { stripRows = 32; }
        else if (p.width <= 256) { stripRows = 16; }
        else if (p.width > 1024) { stripRows = 4; }
        const uint32_t parts = (p.rows + stripRows - 1) / stripRows;
        const size_t bytes = size_t(parts) * p.width * 2 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024)
        {
            plan.stripRows = stripRows;
            plan.stripParts = parts;
            plan.stripBytes = bytes;
        }
    }
    // Distribute long columns across the device before reducing the partials.
    const bool narrowRows = p.width >= 64 && p.width <= 256 && p.rows >= 32768;
    const bool wideRows = p.width >= 384 && p.width <= 2048 && p.rows >= 2048 && p.rows <= 65536;
    if (p.backward && (narrowRows || wideRows) && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
    {
        const uint32_t parts = (p.rows + 255) / 256;
        const size_t bytes = size_t(parts) * p.width * 2 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024 && (p.width + 31) / 32 <= limits.maxComputeWorkGroupCount[1])
        {
            plan.parts = parts;
            plan.bytes = bytes;
            plan.dxLanes = p.width >= 1536 ? 256 : p.width >= 1024 ? 128 :
                                                                     64;
        }
    }
    uint32_t lanes = 64;
    if (p.backward || p.width >= 1024) { lanes = 256; }
    else if (p.width >= 384) { lanes = 128; }
    // Prefer compact groups when a full row fits in the six cached values per lane.
    if (!p.backward && p.rows >= 4096 && ((p.stats && p.width <= 64 * 6) || p.width == 64 * 6)) { lanes = 64; }

    if (limits.maxComputeWorkGroupSize[0] < lanes || limits.maxComputeWorkGroupInvocations < lanes) { lanes = 64; }

    plan.lanes = lanes;
    return plan;
}
bool useRmsBackwardDx(ContextHandle context, uint32_t rows, uint32_t width)
{
    return width >= 32 && width <= 64 && rows <= context->properties.limits.maxComputeWorkGroupCount[0]
        && context->properties.limits.maxPerStageDescriptorStorageBuffers >= rmsBackwardDxBindings
        && context->properties.limits.maxDescriptorSetStorageBuffers >= rmsBackwardDxBindings
        && context->properties.limits.maxPerStageResources >= rmsBackwardDxBindings;
}

}    //namespace vkdnn
