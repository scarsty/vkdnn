#include "gemm_routes_common.h"
#include <algorithm>
namespace vkdnn
{
GemmRoutePolicy gemmRoutePolicy(DeviceVendor vendor)
{
    if (vendor == DeviceVendor::Amd) { return amdGemmPolicy(); }
    GemmRoutePolicy policy;
    policy.ntPanels = vendor == DeviceVendor::Nvidia;
    return policy;
}
GemmRouteFlags classifyCommonGemmRoutes(const VkPhysicalDeviceLimits& limits, bool scratchAvailable,
    const GemmParams& p, const GemmRoutePolicy& policy)
{
    GemmRouteFlags r;
    r.batches = std::max(p.batches, 1u);
    r.scalarX = (p.m - 1) / 128 + 1;
    r.scalarY = (p.n - 1) / 128 + 1;
    r.panelX = (p.m - 1) / 32 + 1;
    r.panelY = (p.n - 1) / 32 + 1;
    r.edgeX = (p.m - 1) / 64 + 1;
    r.edgeY = (p.n - 1) / 64 + 1;
    r.batchTiles = uint64_t(r.edgeX) * r.edgeY * r.batches;
    r.splitElements = uint64_t(p.m) * p.n * r.batches;
    r.elements = uint64_t(r.batches - 1) * p.strideC + uint64_t(p.n - 1) * p.ldc + p.m;
    const bool tail = (p.n & 31u) != 0;
    r.scalar = std::min(p.m, p.n) >= 96 && std::max(p.m, p.n) >= 512 && p.k >= 96 && p.k <= 8192
        && (((p.m | p.n) & 127u) || (p.k & 7u))
        && uint64_t(r.scalarX) * r.scalarY * r.batches >= 16
        && r.scalarX <= limits.maxComputeWorkGroupCount[0] && uint64_t(r.scalarY) * r.batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeSharedMemorySize >= 16384;
    r.vector = (p.m | p.k) % 32 == 0 && (!tail || (!p.transa && !p.transb))
        && (std::max(p.m, p.n) <= 1024 || (std::min(p.m, p.n) <= 256 && std::max(p.m, p.n) <= 8192 && p.k <= 1024)) && p.k <= 4096
        && ((p.aOffset | p.bOffset | p.cOffset | p.lda | p.ldb | p.ldc | p.strideA | p.strideB | p.strideC) & 3u) == 0
        && r.panelX <= limits.maxComputeWorkGroupCount[0] && uint64_t(r.panelY) * r.batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 64 && limits.maxComputeWorkGroupInvocations >= 64 && limits.maxComputeSharedMemorySize >= 9216;
    r.maskedBatch = (r.batches > 1 || policy.allowSingleBatchMasked) && p.ldc == p.m && p.k <= 2048
        && (std::max(p.m, p.n) <= 1024 || (std::min(p.m, p.n) <= 256 && std::max(p.m, p.n) <= 8192))
        && (p.m - 1) / 64 + 1 <= limits.maxComputeWorkGroupCount[0]
        && uint64_t((p.n - 1) / 32 + 1) * r.batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float);
    const uint32_t edgeK = p.k;
    const bool amdSquareBatch = policy.allowSquareBatch && r.batches > 1 && std::max(p.m, p.n) <= 1024 && std::min(p.m, p.n) > 512;
    const bool largeAligned = policy.allowLargeAligned && r.batches == 1 && !p.transa && !p.transb && p.k <= 4096 && p.m % 64 == 0 && p.n % 64 == 0;
    r.edge = edgeK >= 16 && (largeAligned || edgeK <= 2048)
        && (largeAligned || amdSquareBatch || ((p.m | p.n | p.k) & 31u) || (std::min(p.m, p.n) <= 512 && (r.batches > 1 || std::max(p.m, p.n) <= 1024)))
        && (policy.allowSmallEdge || uint64_t(r.edgeX) * r.edgeY * r.batches >= 16u)
        && r.edgeX <= limits.maxComputeWorkGroupCount[0] && uint64_t(r.edgeY) * r.batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeSharedMemorySize >= 8192;
    const bool oddPanel = ((p.m | p.n | p.k) & 3u) != 0;
    const bool denseBatch = r.batches == 1 || uint64_t(p.m) * p.n == p.strideC;
    r.largeTail = r.edge && oddPanel && r.batches == 1 && ((p.aOffset | (p.transa ? p.k : p.m) | p.lda) & 3u) == 0
        && p.m >= 160 && p.n >= 160 && p.k >= 128;
    const auto shortAxis = std::min(p.m, p.n);
    r.narrowTail = r.edge && oddPanel && !p.transa && shortAxis >= 64 && shortAxis <= 256 && p.k >= 192 && p.k <= 1024 && denseBatch;
    const bool vectorTranspose = p.transa && ((p.k | p.m | p.lda | p.aOffset | p.strideA) & 3u) == 0;
    r.deepBatch = denseBatch && (r.edge || r.batches > 1) && (!p.transa || vectorTranspose) && shortAxis >= 64 && shortAxis <= 512
        && p.k >= 192 && p.k <= 4096 && r.batchTiles <= 512;
    r.deepSingle = r.batches == 1 && (!p.transa || vectorTranspose) && p.k >= 4096 && p.k <= 16384
        && shortAxis >= 64 && shortAxis <= 256 && std::max(p.m, p.n) <= 512;
    r.maxSlices = 8;
    if (r.largeTail && p.k <= 512 && uint64_t(r.edgeX) * r.edgeY <= 64)
    {
        constexpr uint32_t waveGroups = 170;
        r.maxSlices = 2 * ((waveGroups + r.edgeX * r.edgeY - 1) / (r.edgeX * r.edgeY));
    }
    if (r.narrowTail || r.deepBatch) { r.maxSlices = 4; }
    if (r.deepBatch && r.batchTiles <= 128) { r.maxSlices = 6; }
    if (r.deepBatch && r.batchTiles < 64) { r.maxSlices = std::min(32u, uint32_t(340 / r.batchTiles)); }
    if (r.deepSingle) { r.maxSlices = std::min(64u, p.k / 128); }
    r.splitEdge = (r.largeTail || r.narrowTail || r.deepBatch || r.deepSingle) && p.ldc == p.m
        && r.splitElements <= std::min<uint64_t>(limits.maxStorageBufferRange, 64ull * 1024 * 1024) / (r.maxSlices * sizeof(float))
        && uint64_t(r.edgeY) * r.batches * r.maxSlices <= limits.maxComputeWorkGroupCount[1]
        && (r.splitElements + 255) / 256 <= limits.maxComputeWorkGroupCount[0]
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256
        && limits.maxComputeSharedMemorySize >= 12288 && scratchAvailable;
    r.maskedVector = r.maskedBatch && !p.transb && ((p.k | p.ldb | p.bOffset | p.strideB) & 3u) == 0;
    const bool splitBatch = policy.allowSplitBatch && denseBatch && r.batches > 1 && r.batchTiles <= 128;
    r.narrowSplit = (r.batches == 1 || splitBatch) && p.ldc == p.m && shortAxis <= policy.narrowShortAxis
        && p.k >= policy.narrowMinDepth && p.k <= policy.narrowMaxDepth && uint64_t(p.m) * p.n <= 131072
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float)
        && scratchAvailable;
    const bool ordinaryBatch = p.m <= 256 && p.n <= 256 && p.k <= 256;
    const uint32_t narrow = std::min({ p.m, p.n, p.k });
    const uint32_t wide = std::max({ p.m, p.n, p.k });
    r.wantsSlices = r.batches > 1 && !ordinaryBatch && !(wide <= 4096 && narrow <= 160) && !compactSplitReduction(p);
    return r;
}

}    //namespace vkdnn

namespace vkdnn
{
BatchGemmRoutes classifyBatchGemm(DeviceVendor vendor, bool preserveFloat32, const GemmParams& p)
{
    BatchGemmRoutes r;
    switch (vendor)
    {
    case DeviceVendor::Amd: r = amdBatchGemmRoutes(p); break;
    case DeviceVendor::Nvidia: r = nvidiaBatchGemmRoutes(p); break;
    default: return {};
    }
    if (!preserveFloat32 || p.alpha == 0 || p.beta != 0)
    {
        r.thin = false;
        return r;
    }
    if (!r.thin && p.transa + p.transb <= 1)
    {
        const auto shortSide = std::min(p.m, p.n), longSide = std::max(p.m, p.n);
        const auto low = std::min(shortSide, p.k), high = std::max(longSide, p.k);
        r.thin = (shortSide >= 32 && shortSide <= 256 && longSide > 4096 && longSide <= 8192 && p.k >= 32 && p.k <= 1024)
            || (low >= 64 && high <= 1024) || (low <= 64 && high <= 4096 && p.k <= 2048);
    }
    r.thin = r.thin || compactSplitReduction(p);
    return r;
}
}    //namespace vkdnn
