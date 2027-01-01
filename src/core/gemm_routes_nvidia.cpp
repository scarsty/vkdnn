#include "gemm_routes_common.h"
#include <algorithm>
namespace vkdnn
{
NvidiaPanelPlan selectNvidiaPanel(const VkPhysicalDeviceLimits& limits, const GemmParams& params)
{
    // This entry is called only after the single vendor dispatch in gemmBuffers.
    // Keep the input pitch when distributing partial slabs across full output panels.
    if (params.batches <= 1 && params.alpha == 1 && params.beta == 0 && !params.transa && params.m % 128 == 0 && params.m >= 128 && params.n >= 128 && params.lda == params.m && params.ldc == params.m && params.ldb == (params.transb ? params.n : params.k) && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        const uint64_t grid = uint64_t(params.m / 128) * ((params.n - 1) / 128 + 1);
        const bool aligned = (params.n % 128 == 0 && params.k % 32 == 0);
        // A 256 x 128 group uses 48 KiB and occupies one SM. Avoid a
        // partial last wave by splitting K only when the extra writes amortize.
        const bool tallPanel = aligned && params.m % 256 == 0 && limits.maxComputeSharedMemorySize >= 49152
            && params.k >= 1024 && params.k <= 8192 && params.n / 128 <= limits.maxComputeWorkGroupCount[1];
        constexpr uint32_t groupsPerWave = 170;
        constexpr uint32_t occupancyScale = 100;
        constexpr uint32_t occupancyThreshold = 82;
        constexpr uint32_t wideOccupancyThreshold = 93;
        const auto tallGroups = grid / 2;
        if (tallPanel && !params.cOffset && tallGroups <= 2 * groupsPerWave
            && tallGroups * occupancyScale >= ((tallGroups + groupsPerWave - 1) / groupsPerWave) * groupsPerWave * occupancyThreshold)
        {
            return { NvidiaPanel::Tall };
        }
        if (!params.transb && aligned && grid >= 576 && grid <= 672 && params.k >= 6144 && params.k <= 8192)
        {
            return { NvidiaPanel::TnSquare };
        }
        if (params.transb && aligned && params.k >= 4096 && params.k <= 8192 && ((grid >= 320 && grid <= 336) || (grid >= 960 && grid <= 1024)))
        {
            return { NvidiaPanel::NtSquare };
        }
        uint32_t slices = 0;
        if (params.transb && aligned && grid >= 96 && grid <= 102 && params.k >= 1024 && params.k <= 2048) { slices = 5; }
        // Split around partially occupied waves. Five wide slices cover
        // roughly three waves on a 170-SM device.
        if (params.transb && aligned && params.k >= 5120 && params.k <= 8192)
        {
            if (grid >= 192 && grid <= 224) { slices = 3; }
            if (grid >= 272 && grid <= 304) { slices = 4; }
        }
        if (!params.transb && params.n % 128 == 0 && params.k % 32 != 0 && params.k >= 1536 && params.k <= 3072 && grid >= 224 && grid <= 288) { slices = 3; }
        if (params.transb && params.n % 128 != 0 && params.k % 128 == 0 && params.k >= 1536 && params.k <= 3072 && grid >= 224 && grid <= 288) { slices = 4; }
        bool wideNT = slices == 3 && params.transb && aligned && params.m % 256 == 0 && limits.maxComputeSharedMemorySize >= 49152;
        if (wideNT) { slices = 5; }
        if (tallPanel && tallGroups >= 32 && tallGroups <= 256 && params.k >= 1536)
        {
            for (uint32_t parts = 2; parts <= 5 && parts * 512 <= params.k; ++parts)
            {
                const auto groups = tallGroups * parts;
                const auto waves = (groups + groupsPerWave - 1) / groupsPerWave;
                if (groups * occupancyScale >= waves * groupsPerWave * wideOccupancyThreshold)
                {
                    wideNT = true;
                    slices = parts;
                    break;
                }
            }
        }
        if (slices) { return { wideNT ? NvidiaPanel::WideSplit : NvidiaPanel::Split, slices }; }
    }
    return {};
}
}    //namespace vkdnn

vkdnn::NvidiaDefaultPanels vkdnn::classifyNvidiaDefaultPanels(const VkPhysicalDeviceLimits& limits, const GemmParams& params, uint32_t groupsM, uint32_t groupsN)
{
    constexpr uint32_t outputTile = 64, reductionTile = 32;
    constexpr uint32_t sharedBytes = 2 * outputTile * reductionTile * sizeof(float);
    constexpr uint32_t nnSharedBytes = sharedBytes + 4 * reductionTile * sizeof(float);
    const uint64_t tiles = uint64_t(groupsM) * groupsN;
    const bool fullPanels = params.k % reductionTile == 0
        && (params.m | params.n) % 128 == 0 && groupsM >= 4 && groupsN >= 4
        && limits.maxComputeSharedMemorySize >= 2 * sharedBytes;
    const bool preferVector = (params.m | params.n) % outputTile == 0
        && groupsM >= 4 && groupsN >= 4 && tiles >= 256 && tiles <= 288 && params.k >= 512 && params.k <= 1536
        && limits.maxComputeSharedMemorySize >= nnSharedBytes;
    const bool preferSquare = fullPanels && tiles / 4 >= 496 && tiles / 4 <= 672 && params.k >= 512 && params.k <= 2048;
    // Keep a single wave of 104-column panels for aligned NT products. Longer
    // reductions stop benefiting once the inputs outgrow the measured cache window.
    constexpr uint64_t ntColumnInputLimit = 88ull * 1024 * 1024 / sizeof(float);
    // A 128-panel grid with a long, narrow reduction leaves the 5090
    // under-occupied in the column schedule. The regular prefetch panel keeps
    // more independent 128x128 tiles active for this range of shapes.
    const bool narrowLongGrid = tiles / 4 == 128 && params.n <= 1024 && params.k >= 3584 && params.k <= 4608;
    const bool preferColumn = fullPanels && !narrowLongGrid
        && tiles / 4 >= 128 && tiles / 4 <= 168 && params.k >= 1024 && params.k <= 7168
        && uint64_t(params.m) + params.n <= ntColumnInputLimit / params.k && uint64_t(groupsM / 2) * ((uint64_t(params.n) + ntPanelColumns - 1) / ntPanelColumns) <= 170;
    const bool splitLinear = params.m <= 128 && params.n >= 32 && params.n <= 64
        && params.k >= 3072 && params.k <= 5120 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256;
    const bool narrowNnLinear = params.m >= 32 && params.m < 128 && params.k >= 512;

    return { preferVector, preferSquare, preferColumn, splitLinear, narrowNnLinear };
}

namespace vkdnn
{
BatchGemmRoutes nvidiaBatchGemmRoutes(const GemmParams& p)
{
    BatchGemmRoutes r;
    r.thin = p.alpha == 1 && p.transb && ((!p.transa && p.k >= 256 && p.k <= 1024 && p.k % 32 == 0 && (p.m | p.n) % 128 == 0 && p.m <= 2048 && p.n <= 2048) || (p.transa && std::min({ p.m, p.n, p.k }) >= 16 && std::max({ p.m, p.n, p.k }) <= 4096));
    r.attentionTail = true;
    r.deepTnTail = p.k > 64 && p.n % 32 != 0;
    if (p.batches >= 32 && !p.transa && p.n >= 64)
    {
        r.columnsTail = !p.transb && p.n <= 256 && p.n % 32 != 0 && p.m <= 128 && p.k <= 256;
        r.compactNt = p.transb && p.m >= 64;
    }
    return r;
}
}    //namespace vkdnn

vkdnn::NvidiaNtPanels vkdnn::classifyNvidiaNtPanels(const VkPhysicalDeviceLimits& limits, const GemmParams& params, bool alignedPanel, uint32_t panels, uint32_t elements)
{
    const bool tailMPanel = !alignedPanel && params.m >= 1024 && params.m % 128 == 64 && params.n % 128 == 0 && params.k >= 4096 && params.k <= 16384 && limits.maxComputeSharedMemorySize >= 32768;
    // Two waves can use a half-depth slab to reduce shared storage.
    const bool twoWaves = alignedPanel && panels >= 30 && panels <= 112 && params.k >= 4096 && params.k <= 8192 && params.k % 32 == 0;
    const bool middleWave = alignedPanel && panels >= 86 && panels <= 112 && params.k >= 2048 && params.k < 4096 && params.k % 16 == 0;
    const bool splitWave = twoWaves || middleWave || (alignedPanel && panels >= 16 && panels <= 85 && ((params.k >= 2048 && params.k <= 8192 && params.k % 64 == 0) || (elements >= 1048576 && params.k > 512 && params.k < 2048 && params.k % 16 == 0)));
    const bool singlePanel = alignedPanel && elements >= 1048576 && params.k <= 8192 && params.k > 512;
    // Full 256 by 128 tiles can fill three waves with fewer depth slices
    // on the RTX 5090. Keep the direct panel if scratch cannot grow.
    const uint32_t mediumSlices = panels < 128 ? 9 : 7;
    const uint32_t mediumGroups = panels / 2 * mediumSlices;
    const bool mediumWide = (singlePanel && (params.m % 256 == 0 || params.n % 256 == 0)
        && params.k >= 5120 && (mediumSlices == 7 || params.k >= 7168) && params.k % 16 == 0 && mediumGroups >= 480 && mediumGroups <= 510
        && limits.maxComputeSharedMemorySize >= 49152);
    return { tailMPanel, twoWaves, middleWave, splitWave, mediumWide ? mediumSlices : 0u };
}
namespace vkdnn
{
NvidiaNtExecution planNvidiaNtSplit(const VkPhysicalDeviceLimits& limits, const GemmParams& params, const NvidiaNtPanels& nv, uint32_t parts, bool mediumWide)
{
    uint32_t elements = params.m * params.n;
    const bool alignedPanel = params.m % 128 == 0 && params.n % 128 == 0 && limits.maxComputeSharedMemorySize >= 32768;
    const uint32_t panels = elements / (128 * 128);
    const bool narrow = elements < 16384 && params.k >= 8192 && params.m % 32 == 0;

    if (params.k > 8192)
    {
        // Limit partial writes on mid-sized grids. Preserve the original
        // partition count for longer or wider reductions.
        if (alignedPanel && params.k <= 16384 && panels >= 24 && panels <= 48)
        {
            parts = std::min(parts, 340u / panels);
        }
    }
    const uint32_t panelGrid = nv.tail ? ((params.m + 127) / 128) * (params.n / 128) : panels;
    if (((alignedPanel && params.k > 8192) || nv.tail) && panelGrid >= 56 && panelGrid <= 128 && params.k <= 16384)
    {
        parts = std::max(2u, 340u / panelGrid);
    }
    // Long NT reductions are sensitive to cancellation. Size the grid in
    // waves and round the slice depth to a complete FP32 vector, as in
    // cuBLAS SGEMM. A half-width row tail uses the smaller tile grid.
    // Small, nearly square outputs need the extra parallelism of shorter slices.
    const bool rectangularGrid = std::max(params.m, params.n) >= 2 * std::min(params.m, params.n);
    const bool longGrid = params.k % 16 == 0
        && ((alignedPanel && panels >= 32 && params.k > 8192 && (panels > 85 || params.k >= 16384))
            || (rectangularGrid && params.k >= 32768 && elements >= 32768 && elements <= 196608 && params.m % 32 == 0 && params.n % 32 == 0));
    if (longGrid)
    {
        uint32_t grid = ((params.m + 127) / 128) * ((params.n + 127) / 128);
        if (params.m % 128 == 64 && params.m >= 128 && params.n % 128 == 0) { grid = params.m / 64 * (params.n / 128); }
        uint32_t waves = grid <= 8 ? 1 : 2;
        if (grid > 48) { waves = params.k < 16384 && grid <= 112 ? 6 : 8; }
        parts = std::max(2u, 170 * waves / grid);
    }
    // Merge four interleaved sums in registers when enough tiles remain.
    bool fold = alignedPanel && panels >= 32 && params.k > 8192 && parts >= 12;
    if (longGrid) { fold = alignedPanel && panels >= 32 && parts >= 8 && parts % 4 == 1; }
    // A 32 by 96 strip avoids half-empty column tiles. Target four
    // waves of work without increasing the scratch allocation for tails.
    const bool fullStrip = narrow && params.n % 96 == 0 && params.k >= 32768;
    if (fullStrip) { parts = 672 / ((params.m / 32) * (params.n / 96)); }
    // Wide tiles trade extra partial writes for independent K slices.
    // Retain the folded path when the larger scratch buffer is unavailable.
    if (mediumWide) { parts = nv.mediumSlices; }
    const uint32_t wideTiles = panels * parts / 2;
    const bool swapWide = mediumWide && params.m % 256 != 0;
    bool wideNt = mediumWide || (longGrid && alignedPanel && params.m % 256 == 0 && panels > 85 && params.k <= 32768 && wideTiles >= 480 && wideTiles <= 680 && limits.maxComputeSharedMemorySize >= 49152);
    const bool usePanel = nv.splitWave || (((alignedPanel && params.k > 8192) || nv.tail) && elements >= 24 * 128 * 128);
    const bool shortSlab = !longGrid && usePanel && (params.k >= 4096 || nv.middleWave) && params.k <= 16384
        && panelGrid * parts >= 240 && panelGrid * parts <= 340;
    const bool exchange = (!longGrid || params.m < 128) && (params.k >= 32768 || (params.k >= 12288 && (params.m / 96) * (params.n / 128) * parts <= 170))
        && params.m % 96 == 0 && params.m % 128 != 0 && params.n % 128 == 0
        && limits.maxComputeSharedMemorySize >= 28672
        && params.m / 96 * parts <= limits.maxComputeWorkGroupCount[1]
        && params.n / 128 <= limits.maxComputeWorkGroupCount[0]
        && (elements + 63) / 64 <= limits.maxComputeWorkGroupCount[0];
    const bool parallelMerge = parts >= 64 && elements <= 65536
        && (elements + 63) / 64 <= limits.maxComputeWorkGroupCount[0];

    return { parts, longGrid, fold, fullStrip, swapWide, wideNt, shortSlab, exchange, parallelMerge };
}
NvidiaEdgePlan classifyNvidiaEdge(const GemmParams& p, uint32_t slices)
{
    const uint32_t batches = std::max(1u, p.batches);
    const bool packed = (p.transb && !p.transa && ((p.m | p.n) % 64) == 0 && ((p.aOffset | p.bOffset | p.lda | p.ldb | p.strideA | p.strideB) & 3u) == 0);
    // The 32-row kernel masks the final K slab, but requires complete column tiles.
    const bool thin = p.transb && p.n % 64 == 0 && batches == 1 && ((p.m <= 32 && p.k % (16 * slices) == 0) || (p.m > 32 && p.m <= 512 && p.k <= 320 && (p.n <= 1024 || p.transa)));
    return { packed, thin };
}
NvidiaReductionPlan classifyNvidiaReduction(const VkPhysicalDeviceLimits& limits, const GemmParams& params, bool vectorA)
{
    const bool panel = params.m >= 16 && params.n >= 16
        && limits.maxComputeSharedMemorySize >= 32 * (17 + 9) * 4 * sizeof(float)
        && (params.m <= 128 || params.k < 6144 || (vectorA && params.m <= 160 && params.n <= 96))
        && (params.k >= 12288 ? (params.m >= 32 && params.n >= 32) || params.m * params.n >= 1536 : params.m * params.n >= 3072 || (params.m >= 64 && params.n >= 32 && params.k >= 6144));
    const bool wide = params.n > 96 && params.n <= 128
        && params.k >= 12288 && params.m > 64 && params.m <= 160 && ((params.m - 1) % 64 < 32 || (params.transa && params.m <= 128 && params.k >= 65536))
        && limits.maxComputeSharedMemorySize >= 32 * (9 + 33) * 4 * sizeof(float);
    return { panel, wide };
}
}    //namespace vkdnn
