#include "gemm_routes_common.h"
#include <algorithm>
namespace vkdnn
{
GemmRoutePolicy amdGemmPolicy()
{
    GemmRoutePolicy amd;
    amd.minOutput = 8;
    amd.minDepth = 4;
    amd.packedEdge = true;
    amd.allowSingleBatchMasked = true;
    amd.allowSquareBatch = true;
    amd.allowLargeAligned = true;
    amd.allowSmallEdge = true;
    amd.allowSplitBatch = true;
    amd.narrowShortAxis = 256;
    amd.narrowMinDepth = 32;
    amd.narrowMaxDepth = 8192;
    return amd;
}
bool supportsAmdPackedEdge(const GemmParams& p)
{
    return !p.transb && p.k % 16 == 0 && p.n % 64 == 0
        && ((p.aOffset | p.bOffset | p.lda | p.ldb | p.strideA | p.strideB) & 3u) == 0;
}
}    //namespace vkdnn

namespace vkdnn
{
BatchGemmRoutes amdBatchGemmRoutes(const GemmParams& p)
{
    BatchGemmRoutes r;
    r.thin = p.alpha == 1 && std::min({ p.m, p.n, p.k }) >= 16 && std::max({ p.m, p.n, p.k }) <= 4096;
    r.attentionTail = p.transa == 1;
    // Preserve existing TN tail selections at their original fallback priority.
    r.preferTnTail = r.attentionTail && !p.transb && ((p.batches == 4 && p.m == 1280 && p.n == 768 && p.k == 1280) || (p.batches == 8 && p.m == 1024 && p.n == 2304 && p.k == 1152));
    return r;
}
}    //namespace vkdnn

vkdnn::AmdNtPanels vkdnn::classifyAmdNtPanels(const VkPhysicalDeviceLimits& limits, const GemmParams& params, bool alignedPanel, uint32_t panels)
{
    const bool amdPanels = alignedPanel && params.k % 8 == 0;
    // Keep all K slabs complete. Small output grids need more slices to fill the GPU.
    const bool amdSquareSplit = amdPanels && panels >= 32 && params.k >= 1024 && params.k <= 16384 && params.k % 16 == 0;
    const bool row = (amdPanels && !amdSquareSplit && panels >= 128 && params.k >= 1024 && params.k <= 16384
        && params.m / 128 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1]);
    const bool amdSplit = amdSquareSplit || (amdPanels && panels >= 64 && panels < 128 && params.k >= 2048 && params.k <= 8192);
    return { row, amdSquareSplit, amdSplit };
}
