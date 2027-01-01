#include "linear_routes.h"
#include <algorithm>
namespace vkdnn
{
ShortLinearPlan planShortLinear(ContextHandle context, const ConvolutionParams& p, bool bias)
{
    ShortLinearPlan r{};
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const uint32_t tiles = (p.w + 63) / 64;
    uint32_t groups = tiles * ((p.k + 63) / 64);
    uint32_t parts = 1;
    while (parts * groups < (bias ? 256u : 512u) && p.c % (parts * 64) == 0 && parts < 32) { parts *= 2; }
    // A narrow batch leaves few output tiles. Split only on complete K32 panels.
    if (bias && p.k <= 128 && p.c >= 2048 && p.c <= 8192 && p.w >= 2048 && parts <= 4 && p.c % 256 == 0)
    {
        parts = (p.k <= 32 && p.c % 512 == 0) ? 16 : 8;
    }
    if (bias && vendor == DeviceVendor::Nvidia && p.w % 128 == 0 && p.k % 128 == 0 && groups >= 16 && groups <= 20
        && p.c >= 4096 && p.c <= 8192 && p.c % 1024 == 0 && context->properties.limits.maxComputeSharedMemorySize >= 32768
        && context->properties.limits.maxComputeWorkGroupInvocations >= 256 && context->properties.limits.maxComputeWorkGroupSize[0] >= 256)
    {
        r.panelParts = 32;
    }
    // Odd multiples of K64 may also admit a non-power-of-two partition count.
    if (groups * parts < 128 && p.c <= 2048 && parts <= 2)
    {
        uint32_t target = std::min(32u, (256 + groups - 1) / groups);
        while (target > parts && p.c % (target * 32)) { --target; }
        parts = std::max(parts, target);
    }
    if (bias && p.c > 8192)
    {
        const auto capacity = uint32_t(16777216ull / (uint64_t(p.w) * p.k));
        parts = std::min({ 128u, p.c / 256, capacity });

        const auto& device = context->properties;
        const auto& limits = device.limits;
        if (p.w % 128 == 0 && p.k > 96 && p.k <= 128 && vendor == DeviceVendor::Nvidia && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
        {
            // Estimate useful workgroups per wave on the 170-SM reference device.
            // Bound serial accumulation to fewer than 64 slabs and prefer fewer
            // partial writes when two divisors give the same utilization.
            constexpr uint32_t wave = 170;
            uint32_t best = 0, bestGrid = 0, bestWaves = 1;
            for (uint32_t count = 2; count <= parts; count++)
            {
                if (p.c % (count * 32) != 0 || p.c / count >= 64 * 32)
                {
                    continue;
                }
                const uint32_t grid = p.w / 128 * count;
                const uint32_t waves = (grid + wave - 1) / wave;
                if (grid * bestWaves > bestGrid * waves)
                {
                    best = count;
                    bestGrid = grid;
                    bestWaves = waves;
                }
            }
            r.panelParts = best;
        }
        while (parts > 1 && p.c % (parts * 32) != 0) { --parts; }
    }
    // Round short linear reductions up to full 32-element panels and mask the final panel.
    const bool padded = bias && p.c % 64 != 0;
    // One workgroup per K32 panel keeps small output grids occupied.
    const bool splitFeature = padded && p.c < 256 && p.w % 64 == 0 && p.k >= 128 && context->isAmdVendor();
    if (splitFeature) { parts = (p.c + 31) / 32; }
    else if (padded) { parts = std::min(32u, (p.c + 255) / 256); }
    r.tiles = tiles;
    r.parts = parts;
    if (parts <= 1) { return r; }
    uint32_t fixedDepth = 0;
    uint32_t variant = p.w % 64 ? LINEAR_VECTOR_KIND_SPLIT_TAIL : LINEAR_VECTOR_KIND_SPLIT;
    if (bias && variant == LINEAR_VECTOR_KIND_SPLIT_TAIL && !padded && p.c / parts <= 256 && vendor == DeviceVendor::Nvidia)
    {
        fixedDepth = p.c / parts;
    }
    if (splitFeature)
    {
        variant = LINEAR_VECTOR_KIND_FEATURE;
        fixedDepth = p.c;
    }
    if (bias && p.w % 64 == 0 && p.k <= 32) { variant = padded ? LINEAR_VECTOR_KIND_COMPACT_MASKED : LINEAR_VECTOR_KIND_COMPACT; }
    r.variant = variant;
    r.fixedDepth = fixedDepth;
    return r;
}

LinearPanelPlan planLinearPanel(ContextHandle context, const ConvolutionParams& p, bool rows96, bool addresses)
{
    LinearPanelPlan r{};
    if (rows96)
    {
        r.kind = LinearPanelKind::Rows96;
        return r;
    }
    const auto& limits = context->properties.limits;
    const bool resources = limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256;
    const bool tail = resources && limits.maxComputeSharedMemorySize >= 17408 && p.k <= 512 && (p.k - 1) / 68 < (p.k - 1) / 64;
    const bool prefetch = resources && limits.maxComputeSharedMemorySize >= 32768 && p.c <= 65536 && p.k >= 256 && !tail && p.w % 128 == 0;

    // Direct buffer addresses help shallow reductions and large grids.
    // Mid-sized grids can instead reuse prefetched weights across row panels.
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const uint32_t columns = (p.k - 1) / 128 + 1;
    const uint64_t panels = uint64_t(p.w / 128) * columns;
    // Reuse input panels across output tiles in strips of eight sequence tiles.
    const bool deepSequence = p.w >= 768 && p.w <= 1024 && p.c >= 2560 && p.c <= 4096 && p.k >= 12288;
    const bool wideSequence = p.w >= 2048 && p.w <= 4096 && p.c >= 512 && p.c <= 1024 && p.c % 32 == 0 && p.k >= 4096;
    if (vendor == DeviceVendor::Nvidia && prefetch && (deepSequence || wideSequence) && p.k <= 32768 && p.k % 64 == 0)
    {
        r.kind = LinearPanelKind::Sequence;
        r.columns = columns;
        return r;
    }
    // Shift only incomplete row panels. Keep the existing path for small
    // grids where the extra shared storage reduces parallelism.
    if (vendor == DeviceVendor::Nvidia && resources && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 49152
        && p.w % 256 == 0 && p.w >= 2048 && p.c >= 512 && p.c <= 1024 && p.k % 128 != 0 && p.k % 4 == 0
        && panels >= 1680 && panels <= 2380 && p.w / 256 <= limits.maxComputeWorkGroupCount[0] && columns <= limits.maxComputeWorkGroupCount[1])
    {
        r.kind = LinearPanelKind::DoubleBuffer;
        r.columns = columns;
        return r;
    }
    const bool shallowWide = p.w >= 512 && p.c >= 128 && p.c < 256 && panels >= 1024;
    const bool prefetchGrid = p.k % 128 == 0 && p.c <= 1024 && panels >= 832 && panels <= 1360;
    const bool deepWide = p.w >= 2048 && p.c >= 512 && p.c <= 2048 && panels >= 832 && !prefetchGrid;
    if (vendor == DeviceVendor::Nvidia && !tail && p.w % 128 == 0 && p.k >= 1024 && p.k % 64 == 0 && p.c % 16 == 0
        && (shallowWide || deepWide) && addresses
        && limits.maxComputeSharedMemorySize >= 2 * 16 * (136 + 128) * sizeof(float) && context->preserveFloat32)
    {
        uint32_t mode = GEMM_SHORT_PANEL_FULL;
        if (p.k % 128 != 0) { mode = GEMM_SHORT_PANEL_TAIL; }
        else if (deepWide) { mode = GEMM_SHORT_PANEL_PREFETCH; }
        r.kind = LinearPanelKind::Address;
        r.addressMode = mode;
        r.columns = columns;
        return r;
    }
    r.columns = columns;
    r.split = prefetch && vendor == DeviceVendor::Nvidia && p.c >= 512 && p.c % 64 == 0 && panels >= 64 && panels <= 85;
    // Compare the 64-row kernel with an overlapping last 128-row panel.
    const bool shifted = vendor == DeviceVendor::Nvidia && resources && limits.maxComputeSharedMemorySize >= 32768 && p.c <= 65536 && p.w % 128 == 64 && p.k >= 2048;
    GemmAlgorithm alternative = GemmAlgorithm::LinearPrefetch;
    if (tail) { alternative = GemmAlgorithm::LinearTail; }
    else if (shifted) { alternative = GemmAlgorithm::LinearShifted; }
    const bool fullWave = vendor == DeviceVendor::Nvidia && p.k % 128 == 0 && panels >= 128 && panels <= 170;
    const uint32_t tile = panels <= 256 && !fullWave ? 96 : 128;
    r.tile = tile;
    r.alternative = alternative;
    r.preferAlternative = prefetch && vendor == DeviceVendor::Nvidia && p.w >= 2048 && p.c >= 512 && prefetchGrid;
    r.variantMask = uint32_t(tail) | (uint32_t(prefetch) << 1) | (uint32_t(shifted) << 2);
    return r;
}

LinearRoutes classifyLinearRoutes(ContextHandle context, const SpatialParams& p)
{
    LinearRoutes r{};
    const auto& limits = context->properties.limits;
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    r.biasVector = vendor == DeviceVendor::Nvidia && p.w % 4 == 0 && p.count <= 32768 && p.c <= 128 && p.c % 8 == 0;
    if (r.biasVector) { return r; }
    const bool splitLinear = vendor == DeviceVendor::Nvidia || vendor == DeviceVendor::Amd;
    const bool narrowLinear = splitLinear && p.w >= 16 && p.w < 128 && p.h <= 128 && p.c >= 1024 && p.c % 64 == 0;
    r.shortGrid = p.w % 4 == 0 && (p.w >= 128 || narrowLinear) && p.w <= 4096 && p.c >= 256 && (p.c <= 8192 || (p.c <= 65536 && p.h <= 128)) && (p.c % 64 == 0 || (p.c % 4 == 0 && p.c >= 1024 && p.c <= 8192 && p.h <= 32 && p.w % 64 == 0 && vendor == DeviceVendor::Nvidia)) && p.h >= 9 && p.h <= 8192 && ((p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384;
    // Full output vectors allow the bias to be applied directly in the register tile.
    // A residual 32-row block leaves half of a 64-row tile idle.
    // For long sequences use three row vectors per lane instead.
    const bool rows96 = vendor == DeviceVendor::Nvidia && p.w % 32 == 0 && p.w % 64 != 0 && p.w >= 96 && p.h >= 8192 && p.c <= 65536 && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && (p.w - 1) / 96 < limits.maxComputeWorkGroupCount[0] && (p.h - 1) / 128 < limits.maxComputeWorkGroupCount[1];
    r.rows96 = rows96;
    r.panel = (rows96 || (p.w % 64 == 0 && p.w >= 128)) && p.c % 32 == 0 && p.c >= 128 && p.h >= 128 && p.h <= UINT32_MAX - 64 && ((p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3) == 0 && limits.maxComputeSharedMemorySize >= 16384;
    if (r.panel) { return r; }
    r.shortBatch = p.h <= 8 && p.w >= 512 && p.w <= 16384 && p.c >= 256 && p.c <= 65536;
    r.narrowRows = vendor == DeviceVendor::Nvidia && p.w < 128 && p.w % 4 != 0 && p.h <= 128 && p.c >= 1024 && p.c <= 32768 && !(p.w >= 16 && p.h >= 16 && p.h <= 64 && p.c >= 4096 && p.c <= 16384);
    const bool narrowOutput = p.w >= 16 && p.w <= 128 && p.h >= 16 && p.h <= 512;
    const bool partialOutput = p.w > 128 && p.w < 256 && p.w % 64 != 0 && p.h >= 256 && p.h <= 768 && p.c <= 256;
    r.narrowSplit = splitLinear && (narrowOutput || partialOutput)
        && p.c >= 192 && (p.c <= 1024 || (p.h <= 64 && p.w % 4 != 0 && p.c >= 4096 && p.c <= 16384))
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float);
    r.featureTail = (vendor == DeviceVendor::Nvidia || (vendor == DeviceVendor::Amd && p.c < 256)) && p.w >= 64 && p.w % 64 == 0 && p.h >= 128
        && p.c >= 96 && p.c <= 8192 && p.c % 32 != 0 && ((p.offset[0] | p.offset[2] | p.offset[3]) & 3u) == 0
        && limits.maxComputeSharedMemorySize >= 16384 && p.w / 64 <= limits.maxComputeWorkGroupCount[0]
        && (p.h - 1) / 64 < limits.maxComputeWorkGroupCount[1];
    r.wideTail = r.featureTail && p.w % 128 == 0 && p.c >= 512 && p.h >= 512 && limits.maxComputeSharedMemorySize >= 32768
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256;
    r.shortTail = r.featureTail && vendor == DeviceVendor::Amd && uint64_t(p.h) * p.w <= 131072;
    uint32_t kind = LINEAR_ROUTE_PADDED;
    if (p.c % 24 == 0 && p.offset[1] % 4 == 0)
    {
        // Complete depth panels need only the row bound check for a partial output tile.
        kind = LINEAR_KIND_BASE;
        if (p.h % 64 == 0) { kind = LINEAR_ROUTE_TAIL; }
    }
    r.fallback = kind;
    return r;
}
}    //namespace vkdnn
