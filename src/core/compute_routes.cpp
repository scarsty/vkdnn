#include "compute_routes.h"
#include <algorithm>
namespace vkdnn
{
ComputeVendorPlan classifyComputeVendorRoute(const OperatorDevice& device, const ComputeParams& p)
{
    const auto& limits = device.limits;
    const auto vendor = device.vendor;
    ComputeVendorPlan result{};
    // Fold cyclic axis rotations into a single matrix transpose.
    if (vendor == DeviceVendor::Amd && p.op == COMPUTE_PERMUTE_GENERAL && p.beta == 0 && !p.sh && p.w > 1 && p.h > 1 && p.c > 1
        && limits.maxComputeSharedMemorySize >= 8192)
    {
        uint32_t width = 0;
        if (p.sw == 1 && p.kw == p.c && p.kh == p.c * p.w) { width = p.h * p.w; }
        if (p.kh == 1 && p.sw == p.h && p.kw == p.c * p.h) { width = p.w; }
        if (width && p.count >= 262144)
        {
            const uint32_t height = p.count / width, channels = std::min(width, height), span = std::max(width, height);
            const uint32_t gx = (span + 63) / 64;
            if (channels < 16 && gx <= limits.maxComputeWorkGroupCount[0])
            {
                result.route = ComputeVendorRoute::AmdPermuteChannel;
                result.width = width;
                result.height = height;
                result.groups = gx;
                result.mode = width < height ? LAYOUT_ROUTE_CHANNEL_PACK : LAYOUT_ROUTE_CHANNEL_PLANAR;
                return result;
            }
            if (width >= 16 && height >= 16 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
            {
                const uint32_t gx = (width + 31) / 32, gy = (height + 31) / 32;
                if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
                {
                    result.route = ComputeVendorRoute::AmdPermuteTile;
                    result.width = width;
                    result.height = height;
                    result.groups = gx;
                    result.groupsY = gy;
                    return result;
                }
            }
        }
    }
    if (vendor == DeviceVendor::Nvidia && p.op == COMPUTE_BLOCK_LAYOUT && p.mode == VKDNN_SPACE_TO_DEPTH && p.kw == 2 && !p.sh
        && p.alpha == 1 && p.beta == 0 && ((p.w | p.xOffset) & 3u) == 0 && p.yOffset % 2 == 0)
    {
        const uint32_t count = (p.count - 1) / 512 + 1, gx = std::min(count, limits.maxComputeWorkGroupCount[0]);
        result.route = ComputeVendorRoute::NvidiaBlockPair;
        result.groups = gx;
        result.groupsY = (count - 1) / gx + 1;
        return result;
    }
    if (vendor == DeviceVendor::Nvidia && p.op == COMPUTE_POWER && ((p.count | p.xOffset | p.yOffset) & 3u) == 0)
    {
        const uint32_t count = (p.count - 1) / 256 + 1, gx = std::min(count, limits.maxComputeWorkGroupCount[0]);
        result.route = ComputeVendorRoute::NvidiaPowerAligned;
        result.groups = gx;
        result.groupsY = (count - 1) / gx + 1;
        return result;
    }
    if (device.preserveFloat32 && vendor == DeviceVendor::Amd && p.op == COMPUTE_ELEMENTWISE && p.alpha != 0 && p.beta == 0 && p.c == p.outputC && p.h == 1 && p.w == 1)
    {
        const uint32_t plane = p.oh * p.ow;
        if (plane >= 4 && ((plane | p.yOffset) & 3u) == 0 && uint64_t(p.n) * p.c * plane == p.count)
        {
            const uint32_t blocks = (p.count - 1) / 512 + 1;
            result.route = ComputeVendorRoute::AmdElementwiseBroadcast;
            result.groups = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
            result.groupsY = (blocks - 1) / result.groups + 1;
        }
    }
    return result;
}
}    //namespace vkdnn
