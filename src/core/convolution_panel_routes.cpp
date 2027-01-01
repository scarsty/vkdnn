#include "convolution_panel_routes.h"
#include <algorithm>
namespace vkdnn
{
bool pointBatchResources(ContextHandle context)
{
    const auto& limits = context->properties.limits;
    return context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 8320 && limits.maxComputeWorkGroupInvocations >= 256
        && limits.maxComputeWorkGroupSize[0] >= 16 && limits.maxComputeWorkGroupSize[1] >= 16;
}

static uint32_t pointFilterParts(ContextHandle context, const ConvolutionParams& p, uint32_t block, uint64_t extent)
{
    // Increase parallelism when few channel tiles share a long reduction.
    if (p.groups == 1 && p.count <= 8192 && context->isNvidiaVendor())
    {
        for (uint32_t parts = 512; parts > 32; parts /= 2)
        {
            if (extent >= parts * 512 && extent % (parts * 32) == 0) { return parts; }
        }
    }
    return p.groups > 1 && block == 32 && p.count < 16384 && extent >= 16384 ? 256 : 32;
}

std::optional<PointFilterPlan> planPointFilter(ContextHandle context, const ConvolutionParams& p)
{
    const uint64_t area = uint64_t(p.oh) * p.ow, extent = uint64_t(p.n) * area;

    if (!pointBatchResources(context) || !p.c || !p.k || !p.n || !p.count || !p.groups || !p.fc || p.kh != 1 || p.kw != 1 || p.sh != 1 || p.sw != 1 || p.ph != 0 || p.pw != 0
        || p.h != p.oh || p.w != p.ow || !area || area > UINT32_MAX - 31 || extent > UINT32_MAX
        || (p.groups > 1 && (p.fc < 8 || p.k / p.groups < 8 || extent < 1024)))
    {
        return std::nullopt;
    }
    const auto& limits = context->properties.limits;
    const uint32_t block = p.groups > 1 && p.fc >= 64 && p.k / p.groups >= 64 ? 64 : 32;
    const auto parts = pointFilterParts(context, p, block, extent);
    if (p.groups == 1 && (area % 32 || extent < parts * 512 || extent % (parts * 32))) { return std::nullopt; }
    const uint64_t tilesX = (uint64_t(p.fc) + block - 1) / block, tilesY = ((uint64_t(p.k / p.groups) + block - 1) / block) * p.groups * parts;
    const uint64_t elements = uint64_t(p.count) * parts;
    const uint64_t bytes = elements * sizeof(float);
    const uint32_t maxX = limits.maxComputeWorkGroupCount[0];

    const uint32_t mergeGroups = block == 64 ? (p.count - 1) / 64 + 1 : (p.groups > 1 && parts == 32 ? (p.count - 1) / 4 + 1 : p.count);
    const uint32_t finalRows = (mergeGroups - 1) / maxX + 1;
    if (tilesX > maxX || tilesY > limits.maxComputeWorkGroupCount[1] || finalRows > limits.maxComputeWorkGroupCount[1]
        || elements > UINT32_MAX || bytes > limits.maxStorageBufferRange)
    {
        return std::nullopt;
    }

    return PointFilterPlan{ block, parts, uint32_t(tilesX), uint32_t(tilesY), std::min(mergeGroups, maxX), finalRows, bytes };
}
std::optional<StrideFilterPlan> planStrideFilter(ContextHandle context, const ConvolutionParams& p)
{
    const bool point = p.kh == 1 && p.kw == 1 && !p.ph && !p.pw && p.c % 64 == 0 && p.k % 64 == 0 && uint64_t(p.n) * p.oh * p.ow >= 4096;
    if (p.groups != 1 || (!point && (p.kh != 3 || p.kw != 3)) || p.sh != 2 || p.sw != 2 || p.dh != 1 || p.dw != 1
        || p.c < 32 || p.k < 32 || p.fc != p.c || !p.n || !p.h || !p.w || !p.oh || !p.ow || !p.count
        || std::max({ p.h, p.w, p.oh, p.ow, p.ph, p.pw }) > INT32_MAX / 2 || !context->preserveFloat32)
    {
        return std::nullopt;
    }
    const auto& limits = context->properties.limits;
    constexpr uint32_t channelTile = 64, sharedBytes = 16384;
    if (limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < sharedBytes)
    {
        return std::nullopt;
    }
    const uint64_t inputArea = uint64_t(p.h) * p.w, gradArea = uint64_t(p.oh) * p.ow;
    if (inputArea > UINT32_MAX || gradArea > UINT32_MAX - 15 || uint64_t(p.n) * gradArea > UINT32_MAX - 15
        || uint64_t(p.n) * inputArea > UINT32_MAX / p.c || uint64_t(p.n) * gradArea > UINT32_MAX / p.k)
    {
        return std::nullopt;
    }
    const uint64_t tiles = ((uint64_t(p.c) + channelTile - 1) / channelTile) * ((uint64_t(p.k) + 63) / 64) * (point ? 1 : 9);
    const uint64_t reduction = uint64_t(p.n) * gradArea;
    // Reduce adjacent taps together when the number of independent channel
    // tiles is small. Each extra partition requires a full filter in scratch.
    const bool useChannelVector = tiles < 64 && reduction >= 4096 && p.c % channelTile == 0 && p.k % channelTile == 0
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 17024;
    // A partial output tile needs complete input tiles for the transposed merge.
    const bool vectorTile = ((p.c % 32 == 0 && p.k % 64 == 0) || (p.c % 64 == 0 && p.k >= 64 && !point)) && limits.maxComputeSharedMemorySize >= 17408;
    if (point && !vectorTile) { return std::nullopt; }
    uint32_t parts = 8;
    if (tiles < 64 && reduction >= 4096) { parts = vectorTile ? 32 : 16; }
    if (point) { parts = 32; }
    else if (context->isNvidiaVendor() && vectorTile && tiles >= 320 && reduction <= 4096) { parts = 4; }
    // Avoid a large partial tensor when the reduction is short.
    if (uint64_t(p.count) * parts * sizeof(float) > 256ull * 1024 * 1024) { return std::nullopt; }
    const bool shortStride = p.c % 32 == 0 && p.k % 32 == 0 && p.ow % 8 == 0 && reduction <= 16 * 128 && reduction % (16 * 16) == 0;
    if (!shortStride && p.count >= 65536 && (reduction + 255) / 256 < parts && (!vectorTile || reduction < 512)) { return std::nullopt; }
    const uint64_t partialGroups = tiles * parts, finalGroups = (uint64_t(p.count) + 63) / 64;
    const uint64_t elements = uint64_t(p.count) * parts;
    const uint32_t limit = limits.maxComputeWorkGroupCount[0];
    auto shapeFits = [&](uint64_t groups, uint32_t invocations)
    {
        const uint64_t rows = (groups - 1) / limit + 1;
        return rows <= limits.maxComputeWorkGroupCount[1] && rows * std::min(groups, uint64_t(limit)) <= UINT32_MAX / invocations;
    };
    if (elements > UINT32_MAX || elements * sizeof(float) > limits.maxStorageBufferRange
        || !shapeFits(partialGroups, 1) || !shapeFits(finalGroups, 64))
    {
        return std::nullopt;
    }
    const size_t bytes = size_t(elements) * sizeof(float);
    if (context->convolutionPartial && context->convolutionPartial->size >= bytes
        && context->convolutionPartial->size > limits.maxStorageBufferRange)
    {
        return std::nullopt;
    }

    return StrideFilterPlan{ parts, limit, partialGroups, finalGroups, bytes, point, vectorTile, useChannelVector };
}
std::optional<ProjectionPlan> planProjection(ContextHandle context, const ConvolutionParams& p)
{
    const auto& limits = context->properties.limits;
    const uint64_t tokens = uint64_t(p.n) * p.oh * p.ow;
    const uint64_t pitch = (tokens + 63) / 64 * 64;
    const uint32_t taps = p.kh * p.kw;
    const uint64_t tiles = (uint64_t(p.fc) * taps + 63) / 64;
    const uint64_t sites = p.dh > 1 ? uint64_t(p.n) * p.h * p.w : uint64_t(p.n) * ((p.h + p.ph % p.sh + p.sh - 1) / p.sh) * ((p.w + p.pw % p.sw + p.sw - 1) / p.sw);
    if (!tokens || pitch / 64 > limits.maxComputeWorkGroupCount[0] || tiles * p.groups > limits.maxComputeWorkGroupCount[1]
        || (sites + 63) / 64 > limits.maxComputeWorkGroupCount[0] || p.c > limits.maxComputeWorkGroupCount[1]
        || tokens * p.k > UINT32_MAX - p.bOffset || uint64_t(p.k) * p.fc * taps > UINT32_MAX - p.aOffset
        || uint64_t(p.n) * p.c * p.h * p.w > UINT32_MAX - p.cOffset) { return std::nullopt; }
    const uint64_t bytes = pitch * tiles * 64 * p.groups * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 && (p.groups == 1 || taps != 9)) { return std::nullopt; }
    if (taps < 6 && p.groups == 1)
    {
        if (p.kh != p.kw && p.sh == 1 && p.sw == 1 && tokens >= 32768 && p.k < 64 && !context->isAmdVendor()) { return std::nullopt; }
        if (p.kh == 2 && p.kw == 2 && p.sh == 2 && p.sw == 2 && p.k <= 256) { return std::nullopt; }
    }
    if (p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.n <= 16 && p.oh * uint64_t(p.ow) <= 16384 && tokens >= 16384) { return std::nullopt; }
    // Preserve direct panels when a large matrix has little channel reuse.
    if (p.groups == 1 && p.kh != p.kw && p.fc >= 16)
    {
        if (p.sh == 1 && p.sw == 1 && p.k < 32 && bytes >= 64ull * 1024 * 1024 && !context->isAmdVendor()) { return std::nullopt; }
        if (p.dh == 1 && p.sh == 2 && p.sw == 2 && bytes >= 96ull * 1024 * 1024) { return std::nullopt; }
    }
    if (p.fc <= 3 && p.k <= 32 && tokens >= 262144) { return std::nullopt; }
    if (p.dh == 1 && p.sh == 1 && p.sw == 1 && p.fc >= 128 && tokens < 256 && taps >= 6 && taps < 25) { return std::nullopt; }
    // Fold batches while their intermediate rows still fit in cache.
    uint32_t batch = p.n;
    while (batch > 1 && bytes * batch > 48ull * 1024 * 1024 * p.n) { batch = (batch + 1) / 2; }
    const uint64_t chunkPitch = (uint64_t(batch) * p.oh * p.ow + 63) / 64 * 64;
    if (chunkPitch * tiles * 64 * p.groups * sizeof(float) > std::min<uint64_t>(256ull * 1024 * 1024, limits.maxStorageBufferRange)) { return std::nullopt; }

    const bool splitColumns = context->isNvidiaVendor() && p.groups == 1 && p.k >= 256 && p.fc * taps % 64 == 0 && tiles * 2 <= limits.maxComputeWorkGroupCount[1];
    auto grid = [&](uint32_t images)
    {
        const uint32_t pitch = (images * p.oh * p.ow + 63) / 64 * 64;
        const bool narrow = splitColumns && taps == 4 && uint64_t(images) * p.oh * p.ow < 512 && pitch / 32 <= limits.maxComputeWorkGroupCount[0];
        const bool halfColumns = splitColumns && taps == 5 && p.k % 16 == 0 && pitch <= 384;
        const uint32_t variant = narrow ? DX_PROJECTION_NARROW_TILE : halfColumns ? DX_PROJECTION_HALF_COLUMNS :
                                                                                    DX_PROJECTION_FULL_TILE;
        return ProjectionGrid{ pitch, pitch / (narrow ? 32u : 64u), uint32_t(tiles * p.groups) * ((narrow || halfColumns) ? 2u : 1u), variant };
    };
    const auto full = grid(batch);
    const auto tail = p.n % batch;
    return ProjectionPlan{ batch, chunkPitch * tiles * 64 * p.groups * sizeof(float), full, tail ? grid(tail) : full };
}
std::optional<PaddedPanelPlan> planPaddedPanel(ContextHandle context, const ConvolutionParams& p, bool fold)
{
    const auto& limits = context->properties.limits;
    const uint32_t width = p.fc * p.kh * p.kw;
    const uint32_t filters = p.k / p.groups;
    const bool grouped = p.groups > 1;
    const uint32_t rows = (width + 63) / 64 * 64, cols = p.op == uint32_t(ConvolutionOperation::BackwardData) ? (filters + 31) / 32 * 32 : (filters + 63) / 64 * 64;
    const uint64_t tokens = uint64_t(p.n) * p.oh * p.ow;
    const uint32_t maxOffset = std::max({ p.aOffset, p.bOffset, p.cOffset });
    if (tokens > 65536 || std::max({ uint64_t(p.n) * p.c * p.h * p.w, tokens * p.k, uint64_t(width) * p.k }) > UINT32_MAX - maxOffset
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896
        || std::max(rows, cols) * p.groups > limits.maxComputeWorkGroupCount[1]) { return std::nullopt; }
    uint32_t slices = 1;
    const bool wideGradient = p.op == uint32_t(ConvolutionOperation::BackwardFilter) && !grouped && tokens <= 640 && width >= 4096 && filters >= 64 && context->isNvidiaVendor();
    if (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && !wideGradient)
    {
        while (slices < 16 && uint64_t(rows) * cols / 4096 * slices * p.groups < 320 && slices * 64 <= tokens) { slices *= 2; }
    }
    const uint32_t alignment = std::max(64u, slices * 32);
    const uint32_t pitch = uint32_t((tokens + alignment - 1) / alignment * alignment);
    const uint64_t matrix = uint64_t(pitch) * (rows + cols);
    const uint64_t panelSize = matrix + uint64_t(rows) * cols * slices;
    // Read dY and filters directly on long dense reductions. Only the
    // per-tap output matrix is needed by the final overlap sum.
    const bool projectFold = fold && p.c >= 8 && tokens >= 256;
    const bool projectDx = context->isAmdVendor() && p.op == uint32_t(ConvolutionOperation::BackwardData) && !grouped
        && p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.sh == 2 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.fc == p.c && p.c >= 32 && p.k >= 96 && tokens >= 2048;
    const uint64_t bytes = (projectDx || projectFold ? uint64_t(pitch) * rows : panelSize * p.groups) * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 || bytes > limits.maxStorageBufferRange || uint64_t(rows) * cols / 64 > limits.maxComputeWorkGroupCount[0] || cols / 64 * slices * p.groups > limits.maxComputeWorkGroupCount[1]) { return std::nullopt; }

    return PaddedPanelPlan{ width, filters, rows, cols, slices, pitch, tokens, matrix, panelSize, bytes, grouped, wideGradient, projectDx, projectFold };
}
}    //namespace vkdnn
