#include "softmax_routes.h"
#include <algorithm>
#include <type_traits>
namespace vkdnn
{
static bool useSoftmaxLongRow(const OperatorDevice& device, uint32_t rows, uint32_t width, float alpha, float beta)
{
    const auto& limits = device.limits;
    return device.softmaxSubgroupSupported && width >= 8192 && width <= 20 * 1024 && alpha == 1 && beta == 0
        && rows <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 1024
        && limits.maxComputeWorkGroupInvocations >= 1024;
}
static bool useSoftmaxStrips(const OperatorDevice& device, uint32_t rows, uint32_t length, bool channel, float alpha)
{
    const auto vendor = device.vendor;
    return (vendor == DeviceVendor::Amd || (channel && vendor == DeviceVendor::Nvidia))
        && device.arithmeticSubgroupSupported && alpha != 0 && rows >= (channel ? 128u : 512u)
        && length >= 2 && length <= (channel ? 1024u : 256u);
}
static bool useSoftmaxSubgroup(const OperatorDevice& device, uint32_t rows, uint32_t width, uint32_t offsets)
{
    const bool nvidia = (device.vendor == DeviceVendor::Nvidia);
    return device.softmaxSubgroupSupported && width >= (nvidia ? softmaxLanes / 2 : softmaxLanes)
        && width <= softmaxLanes * (nvidia ? 12 : softmaxRegistersPerLane)
        && ((width | offsets) % softmaxVectorWidth == 0 || width % softmaxVectorWidth != 0) && rows >= 512;
}

template <typename Params>
static SoftmaxPlan planSoftmax(const OperatorDevice& device, const Params& p)
{
    constexpr bool backward = std::is_same_v<Params, ConvolutionParams>;
    const uint32_t area = p.h * p.w;
    const bool channel = p.mode == VKDNN_SOFTMAX_MODE_CHANNEL && area > 1;
    const uint32_t spatial = channel ? area : 1;
    const uint32_t length = channel ? p.c : p.c * area;
    const bool logMode = p.nan == VKDNN_SOFTMAX_LOG, accurate = p.nan == VKDNN_SOFTMAX_ACCURATE;
    const float alpha = p.alpha, beta = p.beta;
    uint32_t rows, offsets;
    bool stripLog;
    if constexpr (backward)
    {
        rows = p.n * spatial;
        offsets = p.aOffset | p.bOffset | p.cOffset;
        stripLog = logMode;
    }
    else
    {
        rows = p.count;
        offsets = p.xOffset | p.yOffset;
        stripLog = p.op == COMPUTE_SOFTMAX_LOG_FORWARD;
    }
    const uint32_t limit = device.limits.maxComputeWorkGroupCount[0];
    if (useSoftmaxStrips(device, rows, length, channel, alpha))
    {
        // Split channels between lanes while keeping neighboring spatial sites
        // contiguous. Instance rows use the whole workgroup for one reduction.
        uint32_t parts = 64;
        if (spatial > 1)
        {
            parts = 1;
            while (length > parts * 16) { parts *= 2; }
        }
        const uint32_t columns = 64 / parts;
        const uint32_t tiles = (rows - 1) / columns + 1;
        const uint32_t gx = std::min(tiles, device.limits.maxComputeWorkGroupCount[0]);
        const uint32_t config = length | (parts << 11) | (uint32_t(stripLog) << 18) | (uint32_t(!backward) << 19);

        return { SoftmaxKernel::Strips, rows, length, spatial, gx, (tiles - 1) / gx + 1, config };
    }
    if (!backward && channel && spatial >= 256 && p.c <= 32 && alpha == 1 && beta == 0)
    {
        const uint32_t tiles = (rows - 1) / 64 + 1, gx = std::min(tiles, limit);
        return { SoftmaxKernel::Channel, rows, length, spatial, gx, (tiles - 1) / gx + 1 };
    }
    if (!channel && alpha != 0 && (accurate || device.vendor == DeviceVendor::Nvidia))
    {
        const uint32_t width = length;
        if (accurate && useSoftmaxLongRow(device, rows, width, alpha, beta))
        {
            return { SoftmaxKernel::LongRow, rows, width, spatial, rows, 1 };
        }
        if (useSoftmaxSubgroup(device, rows, width, offsets))
        {
            const uint32_t packing = width % softmaxVectorWidth == 0 ? softmaxVectorWidth : 1;
            // Overlap independent reductions for short unaligned rows. Four-row groups require a full final quartet.
            const bool paired = (backward || !logMode) && packing == 1 && width > softmaxLanes && width <= (backward ? 3u : 2u) * softmaxLanes
                && (device.vendor == DeviceVendor::Nvidia);
            const bool quad = paired && !backward && width > softmaxLanes + softmaxLanes / 2 && rows % 4 == 0;
            uint32_t groupRows = paired ? 2 * softmaxRowsPerGroup : softmaxRowsPerGroup;
            if (quad) { groupRows *= 2; }
            uint32_t groups = (rows - 1) / groupRows + 1;
            uint32_t groupsX = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
            uint32_t groupsY = (groups - 1) / groupsX + 1;
            const bool tail = !backward && !logMode && packing == 1 && width > 8 * softmaxLanes && width <= 9 * softmaxLanes - 7 && (device.vendor == DeviceVendor::Nvidia);
            uint32_t spec = (uint32_t(quad) << 16) | (width << 3) | (uint32_t(paired || tail) << 2) | (uint32_t(logMode) << 1) | uint32_t(beta != 0);

            return { SoftmaxKernel::Subgroup, rows, width, spatial, groupsX, groupsY, spec, packing };
        }
    }
    const auto gx = std::min(rows, limit);
    return { SoftmaxKernel::Direct, rows, length, spatial, gx, rows > limit ? (rows - 1) / limit + 1 : 1 };
}
SoftmaxPlan planSoftmaxForward(const OperatorDevice& d, const ComputeParams& p)
{
    return planSoftmax(d, p);
}
SoftmaxPlan planSoftmaxBackward(const OperatorDevice& d, const ConvolutionParams& p)
{
    return planSoftmax(d, p);
}
SoftmaxBf16Plan planSoftmaxBf16(uint32_t limit, const ConvolutionParams& p)
{
    if (!p.n || !p.count)
    {
        return {};
    }
    const uint32_t stride = p.mode == VKDNN_SOFTMAX_MODE_INSTANCE ? 1 : p.h * p.w;
    const uint32_t width = p.mode == VKDNN_SOFTMAX_MODE_INSTANCE ? p.count / p.n : p.c;
    if (!width || width > 1024 || !limit) { return {}; }
    const uint32_t rows = p.count / width;
    const bool paired = stride == 1 && width <= 64 && ((rows | p.aOffset | p.bOffset | p.cOffset) & 1u) == 0;
    uint32_t perGroup = stride > 1 && width <= 128 ? 128 : 4;
    if (paired) { perGroup = 8; }
    if (stride >= 16 && width > 64 && width <= 256) { perGroup = 16; }
    const uint32_t groups = (rows - 1) / perGroup + 1, gx = std::min(groups, limit);

    return { width, stride, rows, gx, (groups - 1) / gx + 1, paired };
}

}    // namespace vkdnn
