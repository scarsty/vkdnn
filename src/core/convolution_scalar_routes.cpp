#include "convolution_scalar_routes.h"
// Bound the K reduction per workgroup without multiplying scratch traffic on wide grids.
uint32_t patchParts(uint64_t blocks, uint32_t depth)
{
    if (depth <= 96 || blocks >= 320 || (blocks >= 160 && depth < 320))
    {
        return 1;
    }
    if (blocks <= 64 && depth >= 320)
    {
        return 8;
    }
    if (blocks <= 128 && depth >= 896)
    {
        return 8;
    }
    if (blocks <= 128 || depth >= 384)
    {
        return 4;
    }
    return 2;
}

namespace vkdnn
{
std::optional<ScalarPanelPlan> planScalarPanel(const ConvolutionRoutes& routes, bool general, bool batchPanel)
{
    const auto& params = routes.p;
    const bool batchFilter = batchPanel && params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const bool batchForward = batchPanel && params.op == uint32_t(ConvolutionOperation::Forward);
    const bool spatial = general || params.kh == 3;
    const bool sampled = params.sh == 2 && params.kh == 1;
    auto stageParams = params;
    if (spatial)
    {
        stageParams.c = params.fc * params.kh * params.kw;
        stageParams.fc = params.groups;
    }
    const uint32_t groupsY = params.groups * ((params.k / params.groups + 63) / 64);
    const auto area = params.oh * params.ow;
    const auto columns = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k : params.c;
    // Large grouped patches already provide enough independent work.
    // A split requires one merge workgroup per 64 output values.
    const auto patchBlocks = uint64_t(params.n) * groupsY * ((area + 63) / 64);
    const bool groupedSplit = (params.fc >= 64 || (params.fc >= 32 && patchBlocks < 224)) && area <= 4096 && uint64_t(params.count) <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64;
    // Combine short planes to keep 64-site tiles full. Long planes already
    // have enough independent tiles without remapping their image index.
    const bool packValid = routes.vendor == DeviceVendor::Amd && params.groups == 1 && params.fc >= 32 && params.k >= 32 && routes.matchesSquare(3, 1, 0) && params.dh == 1 && params.dw == 1 && area <= 768;
    const bool packBand = general && routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.groups == 1 && params.kh == 1 && params.kw == 7 && !params.ph && params.pw == 3 && params.dh == 1 && params.dw == 1 && params.sh == 1 && params.sw == 1
        && params.c >= 128 && params.c <= 256 && params.k >= 96 && params.k <= 160 && params.n >= 2 && params.n <= 4 && area >= 2048 && area <= 4096;
    const bool packImages = packBand || (batchForward && params.n > 1 && (packValid || area <= 384 || (area <= 768 && stageParams.c >= 1536)));
    uint32_t generalParts = general ? patchParts(patchBlocks, stageParams.c) : 1;
    if (packImages)
    {
        const uint32_t grid = groupsY * ((params.n * area + 63) / 64);
        generalParts = std::min({ 32u, (720u + grid - 1) / grid, (stageParams.c + 63) / 64 });
    }
    if (packBand) { generalParts = 4; }
    // With enough output tiles a split only adds scratch traffic and a merge.
    // A sampled 3x3 patch has a deeper reduction than a dense 1x1 projection.
    const bool splitDense = params.groups == 1 ? params.fc > 32 && patchBlocks < 320 : groupedSplit;
    if (batchForward && area < 4 && (!packImages || generalParts <= 1)) { return std::nullopt; }
    const bool splitPatch = spatial && params.op == uint32_t(ConvolutionOperation::Forward) && (general ? generalParts > 1 : splitDense);
    const bool narrow = splitPatch || (!spatial && !sampled && params.op <= uint32_t(ConvolutionOperation::BackwardData) && (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.c >= 256) && params.n * ((area + 63) / 64) * ((columns + 63) / 64) < 160);
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && !narrow)
    {
        return ScalarPanelPlan{ stageParams, groupsY, 0, 0, spatial, sampled };
    }
    uint32_t chunks = 1;
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const uint32_t blocks = ((stageParams.c + 63) / 64) * groupsY * params.n;
        while (chunks < 32 && chunks * blocks < 320 && chunks * 128 <= area) { chunks *= 2; }
        // Split long spatial reductions on mid-sized grids to limit the time per workgroup.
        const uint32_t minBlocks = area >= 896 ? 320u : 512u;
        if (!general && routes.vendor == DeviceVendor::Nvidia && params.groups == 1 && params.sh == 2 && params.kh == 3 && area >= 768 && blocks >= minBlocks && blocks < 1024)
        {
            chunks = 2;
        }
        if (params.groups > 1 && params.fc >= 96 && area >= 1024 && params.k / params.groups >= 64) { chunks = 4; }
    }
    if (general && routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1 && params.n <= 2 && params.kh == 7 && params.kw == 7 && params.fc >= 64 && params.k / params.groups >= 32 && area >= 512 && area <= 1024) { chunks = std::max(chunks, 2u); }
    // On short grouped planes one image cannot fill a reduction tile.
    // Combine images before accumulating the weight gradients.
    const bool amdFilter = general && params.dh == 1 && params.dw == 1 && routes.vendor == DeviceVendor::Amd
        && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.sh == 1 && params.sw == 1;
    // Split long reductions over three independent spatial partitions per image.
    const bool groupedPanel = amdFilter && params.groups > 1 && params.n <= 4 && params.fc >= 64 && params.fc <= 128
        && params.k / params.groups > 32 && params.k / params.groups <= 48 && params.kh == 7 && params.kw == 7
        && area >= 512 && area <= 1024 && routes.limits.maxComputeSharedMemorySize >= 16 * (32 + 12) * 4 * sizeof(float)
        && uint64_t(params.n) * 3 * params.groups <= routes.limits.maxComputeWorkGroupCount[1];
    const bool shortGroupedPlane = amdFilter && params.groups > 1 && params.n >= 16 && area <= 32 && params.kh * params.kw >= 36;
    // Spread long planes from small batches over more workgroups.
    const bool longPlane = amdFilter && params.groups == 1 && params.n == 2 && area >= 3000 && area <= 4096
        && params.c >= 80 && params.kh * params.kw >= 12;
    if (longPlane) { chunks = 8; }
    // Split long valid 8x8 reductions while retaining the four-tap input reuse.
    if (amdFilter && params.groups == 1 && params.n == 2 && params.kh == 8 && params.kw == 8 && !params.ph && !params.pw
        && params.c >= 64 && params.k >= 64 && area >= 1024 && area <= 2048)
    {
        chunks = 2;
    }
    uint32_t parts = narrow ? 4 : params.n * chunks;
    const bool crossImage = batchFilter && (shortGroupedPlane || params.n == 1 || uint64_t(parts) * params.count >= 4ull * 1024 * 1024 || uint64_t(parts) * groupsY > routes.limits.maxComputeWorkGroupCount[1]);
    // Stage a short plane in LDS. Large filters also amortize multiple
    // gradient strips over the same padded input.
    const auto& tileLimits = routes.limits;
    const bool amdStrideFilter = crossImage && routes.vendor == DeviceVendor::Amd
        && params.groups == 1 && params.sh == 2 && params.sw == 2 && params.kh >= 5 && params.kw >= 5;
    const bool groupedDw = general && routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1;
    const bool smallGroupPlane = groupedDw
        && params.k / params.groups >= 4 && params.k / params.groups <= 8 && params.sh == 1 && params.sw == 1
        && params.dh == 1 && params.dw == 1 && params.ph > 0 && params.kh >= 8 && params.kw >= 8 && params.kh <= 11 && params.kw <= 11
        && area > 144 && area <= 512 && params.ow <= 32 && params.n >= 16 && params.c <= tileLimits.maxComputeWorkGroupCount[0]
        && params.ph < params.kh && params.pw < params.kw
        && ((params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 8ull * area) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize;
    const bool wideGroup = groupedDw
        && params.k / params.groups <= 36 && params.k / params.groups >= 24 && params.sh == 2 && params.sw == 2
        && params.dh == 1 && params.dw == 1 && !params.ph && !params.pw && params.kh >= 9 && params.kw >= 9
        && params.kh <= 11 && params.kw <= 11 && area > 144 && params.ow <= 32 && params.n >= 16 && params.c <= tileLimits.maxComputeWorkGroupCount[0]
        && (uint64_t(params.h) * params.w + 36ull * params.ow) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize;
    const bool groupPlane = wideGroup || smallGroupPlane;
    // A full strip also pays off for small batches with many output filters,
    // or a compact filter panel with enough images to fill the device.
    const bool denseStrip = general && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.sh == 1 && params.sw == 1
        && params.c >= 16 && params.n >= 4 && ((params.k >= 64 && params.kh * params.kw >= 81) || (params.n >= 16 && params.k <= 24 && params.kh * params.kw >= 64));
    const bool stripTile = groupPlane || (routes.vendor == DeviceVendor::Amd && params.groups == 1 && (denseStrip || (batchFilter && params.n >= 16 && params.kh * params.kw >= 81)) && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && area > 80 && area <= 144 && params.k >= 16 && params.c && params.c <= tileLimits.maxComputeWorkGroupCount[0] && (2 * (params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 32 * 33) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize);
    const bool singlePlane = groupPlane || (stripTile && (params.n < 16 || params.c < 16));
    const bool planeTile = stripTile || (amdStrideFilter && params.n >= 32 && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && params.kh * params.kw >= 49 && area <= 80 && params.k >= 16 && params.c && params.c <= tileLimits.maxComputeWorkGroupCount[0] && (2 * (params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 32 * area) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize);
    if (crossImage || stripTile)
    {
        // Bound scratch traffic by splitting the entire batch, independent of image boundaries.
        const uint32_t tiles = ((stageParams.c + 63) / 64) * groupsY;
        const uint32_t depthTiles = params.n * ((area + 31) / 32);
        parts = std::min({ 128u, (640u + tiles - 1) / tiles, (depthTiles + 3) / 4 });
        if (planeTile)
        {
            const uint32_t panels = groupPlane ? 1 : (params.k + 31) / 32;
            const uint64_t grid = uint64_t(singlePlane ? params.c : (params.c + 1) / 2) * panels;
            parts = std::min(params.n, uint32_t(1 + 2047 / grid));
            // Limit merge traffic on multi-panel strips and preserve even batch splits.
            if (stripTile && !singlePlane) { parts = std::min(parts, 32u); }
            if (uint64_t(parts) * panels > tileLimits.maxComputeWorkGroupCount[1]) { return std::nullopt; }
        }
        else if (amdStrideFilter && params.n >= 64)
        {
            parts = std::min(64u, parts * 2);
        }
        if (uint64_t(parts) * groupsY > routes.limits.maxComputeWorkGroupCount[1]) { return std::nullopt; }
    }
    if (groupedPanel) { parts = 3 * params.n; }
    if (splitPatch)
    {
        parts = patchBlocks >= 224 ? 2 : 4;
        if (params.fc >= 160 && patchBlocks < 256) { parts = 8; }
        if (general)
        {
            parts = generalParts;
        }
    }
    if (batchForward || packBand)
    {
        const auto& limits = routes.limits;
        if (uint64_t(groupsY) * parts * (packImages ? 1 : params.n) > limits.maxComputeWorkGroupCount[1]
            || (packImages && (area * params.n + 63) / 64 > limits.maxComputeWorkGroupCount[0])
            || params.count > uint64_t(limits.maxComputeWorkGroupCount[0]) * 64) { return std::nullopt; }
    }
    return ScalarPanelPlan{ stageParams, groupsY, parts, chunks, spatial, sampled, packImages, narrow, splitPatch, groupedPanel, planeTile, singlePlane, groupPlane, crossImage };
}
}    //namespace vkdnn
