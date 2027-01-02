#pragma once
#include "compute_internal.h"
#include "context_internal.h"
#include "descriptor_routes_bf16.h"
#include <algorithm>
#include <array>

namespace vkdnn
{
// Selection is independent of FP32 candidates. Resource checks run on every dispatch.
inline Bf16ConvolutionFlags classifyBf16Convolution(const ConvolutionParams& p, uint32_t workgroupDepth, bool subgroupSupported, uint32_t directBatchLimit = 32)
{
    const bool patch = p.kh > 1 || p.kw > 1;
    const bool dw = p.op == CONV_OP_FILTER;
    const bool dx = p.op == CONV_OP_DX;
    const uint32_t kg = p.k / p.groups;
    const uint32_t depth = p.fc * p.kh * p.kw;
    const bool narrowFilter = dw && depth >= 64 && (kg >= 4 || p.kh > 7 || p.kw > 7);
    const bool sparseGroup = patch && dx && kg <= 8 && (kg < 8 || p.fc < 16) && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1 && p.kh * p.kw <= 49 && (kg <= 4 || p.kh * p.kw <= 9 || p.kh != p.kw);
    const bool longForward = p.op == CONV_OP_DIRECT && kg >= 2 && depth >= 64 && (kg >= 4 || uint64_t(p.n) * p.oh * p.ow <= 32768);
    const bool shortPointFilter = dw && p.n == 1 && kg <= 64 && p.fc <= 64 && p.oh * p.ow <= 128;
    const bool scalar = patch ? (sparseGroup || (kg < 8 && !narrowFilter && !longForward) || depth < 16) : (shortPointFilter || (p.fc <= 4 && kg <= 4));
    const uint32_t plane = p.oh * p.ow;
    const uint32_t sites = p.n * plane;
    // One warp covers 16 channels. For larger filters, transpose once to
    // make the channel vector contiguous across overlapping image windows.
    const uint32_t taps = p.kh * p.kw;
    const uint32_t inputChannels = dx ? kg : p.fc;
    const uint32_t outputChannels = dx ? p.fc : kg;
    const uint32_t rowWidth = dx ? p.w : p.ow;
    constexpr uint32_t largeFilterTapThreshold = 100;
    constexpr uint32_t wideOutputSiteThreshold = 32768;
    const bool smallPatch = taps == 9 && std::min(kg, p.fc) <= 16 && std::max(kg, p.fc) <= 32 && (!dx || (p.n >= 8 && plane < 8192 && (kg <= 16 || sites >= 16384)));
    // A packed row is rounded up to 16 pixels. When the halo or the channel
    // tail dominates the input, keep the existing gather or panel product.
    const bool narrowInput = inputChannels <= 32 && outputChannels <= 64 && (taps <= 49 || outputChannels <= 32 || dx);
    const bool mediumInput = inputChannels <= 48 && (outputChannels <= 32 || outputChannels % 16 == 0)
        && (dx ? ((p.n >= 8 && (plane >= 256 || outputChannels > 48)) || taps >= largeFilterTapThreshold) : (outputChannels <= 32 && (p.n >= 8 || sites >= wideOutputSiteThreshold) && p.dw == 1));
    const bool wideInput = !dx && inputChannels <= 64 && outputChannels <= 32 && sites >= 16384 && inputChannels % 16 == 0;
    const bool packedPatch = !smallPatch && taps >= 9 && rowWidth >= 12 && p.h >= 9 && (narrowInput || mediumInput || wideInput)
        && (!dx || (p.dh == 1 || kg <= 16 || sites >= 4096)) && (p.n >= 8 || sites >= 4096 || taps >= largeFilterTapThreshold || !dx)
        && !(dx && taps == 9 && p.fc < kg && kg > 16);
    const bool subgroupPatch = patch && !dw && !scalar && p.sh == 1 && p.sw == 1 && subgroupSupported && sites >= 1024 && kg >= 16 && p.fc >= 16 && p.fc <= 96 && kg <= 96 && (smallPatch || packedPatch) && p.groups == 1;
    // Packing amortizes its extra reads when a patch is reused by several
    // channel tiles, or when a deep filter spans enough reduction panels.
    const bool vectorPanels = kg >= 32 && sites >= 768 && (sites >= 4096 || depth >= 1024 || (kg >= 96 && sites >= 2048));
    const bool reusePatches = vectorPanels || (plane % 4 == 0 && kg >= 64 && depth >= 1024 && (sites >= 384 || depth >= 3072)) || kg >= 256 || (kg >= 192 && sites >= 512)
        || (kg >= 112 && ((sites >= 1024 && depth >= 1024) || (sites >= 512 && depth >= 3072)))
        || (kg >= 128 && sites >= 768 && p.kh == 3 && p.kw == 3);
    const bool packForward = p.op == CONV_OP_DIRECT && ((kg >= 128 && (kg >= 384 || depth >= 3072 || (kg >= 192 && sites >= 512) || sites >= 2304 || plane < 16)) || (vectorPanels && (kg > 32 || depth >= 1024) && p.kh * p.kw >= 4 && (depth >= 512 || sites <= 32768 || kg >= 96)));
    const bool packPoint = !patch && !dx && p.sh == 2 && kg >= 128 && depth >= 128 && sites >= 128 && (dw ? (kg >= 192 || depth >= 192) : (depth >= 192 || plane <= 32));
    const bool packedProduct = packPoint || (patch && ((dw && reusePatches) || packForward) && (depth >= 512 || (vectorPanels && depth >= 256)) && sites >= 128);
    // At unit stride each image already stores both pointwise operands as contiguous matrices.
    const bool directProduct = !patch && dw && p.sh == 1 && p.sw == 1 && kg >= 64 && p.fc >= 64 && (kg >= 96 || p.fc >= 96) && (plane >= 256 || (p.n >= 4 && plane >= 128)) && p.n <= directBatchLimit;
    const bool regularGrid = kg % 32 == 0 && p.sh == p.sw;
    const bool asymmetricGrid = p.sh != p.sw && sites >= 4096;
    const bool dilatedGrid = p.sh == 1 && p.sw == 1 && (p.dh > 1 || p.dw > 1);
    // On narrow images, padding channel and spatial tails together wastes most of a tile.
    const bool wideImage = p.w >= 24 * p.sw && (kg <= 64 || p.fc >= 64);
    const bool shortRow = kg <= 32 && p.w >= 24 && p.fc >= 24;
    const bool evenDilation = (p.sh == 2 && !(p.dh % 2)) || (p.sw == 2 && !(p.dw % 2));
    const bool stridedGrid = (p.sh == 2 || p.sw == 2) && p.fc >= 16 && sites >= 2048 && p.kh * p.kw <= 49
        && (wideImage || (shortRow && !evenDilation) || (evenDilation && p.w >= 32 && sites >= 8192));
    const bool fullGrid = (regularGrid || asymmetricGrid || dilatedGrid) && !evenDilation && p.fc % 32 == 0 && p.w >= 24 * p.sw && p.kh * p.kw <= 49;
    // Repack filters only when enough images reuse the same spatial patch.
    // Narrow gradient rows leave most lanes idle in a 1x32 tile.
    const bool compactChannels = kg >= 16 && kg <= 32 && p.fc >= 24;
    const bool compactDilated = kg > 32 && kg <= 64 && p.fc >= 32 && evenDilation && sites >= 16384;
    const bool patchDx = patch && dx && !scalar && (compactChannels || compactDilated) && p.sh == 2 && p.sw <= 2 && p.n >= 64 && sites >= 4096 && p.kh * p.kw >= 9 && p.w < 24 * p.sw && plane >= 32;
    const bool tiledDx = (subgroupPatch && dx) || patchDx || (patch && dx && !scalar && (fullGrid || stridedGrid) && kg >= 16 && kg <= 128 && p.sh <= 2 && p.sw <= 2 && plane >= 64);
    // Form dY * W as a stack of FP32 patches, then fold overlapping taps into dX.
    const bool parityFold = p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1;
    constexpr uint32_t patchLimit = 16u * 1024 * 1024;
    const uint64_t elements = uint64_t(sites) * depth;
    const bool splitFold = parityFold && elements > patchLimit && elements <= 4ull * patchLimit && kg >= 32;
    const bool denseFold = p.kh * p.kw <= 49 && (kg >= 64 || (p.kh * p.kw <= 9 && (kg >= 32 || uint64_t(sites) * depth <= 4u * 1024 * 1024)) || (kg >= 32 && p.sh == 1));
    bool phases = false;
    if (patch && dx && !scalar && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1 && p.fc >= 16 && kg >= 8)
    {
        const uint64_t phaseDepth = uint64_t(kg) * ((p.kh + 1) / 2) * ((p.kw + 1) / 2);
        const uint64_t phaseSites = uint64_t((p.h + 1) / 2) * ((p.w + 1) / 2);
        const uint64_t phaseTiles = uint64_t(p.n) * p.groups * ((p.fc + 31) / 32) * ((phaseSites + 31) / 32);
        phases = phaseDepth <= 128 || (phaseTiles <= 64 && phaseDepth <= 256);
    }
    const bool wideFilter = patch && dw && !scalar && kg >= 64 && depth >= 1024 && p.kh * p.kw >= 12 && uint64_t(p.n) * p.oh * p.ow >= 1024;
    // Avoid a half-empty second panel on widths divisible by three compact tiles.
    const bool tripleFilter = wideFilter && workgroupDepth >= 96 && kg % 96 == 0 && kg % 64 != 0;
    // Reuse each spatial input panel for two output channel tiles.
    const bool wideForward = patch && p.op == CONV_OP_DIRECT && workgroupDepth >= 64 && kg > 32 && (kg <= 48 || (kg % 64 == 0 && depth >= 768 && sites > 8192)) && depth >= 128 && sites >= 512;
    const bool tiledForward = (subgroupPatch && !dx) || (patch && p.op == CONV_OP_DIRECT && p.fc % 32 == 0 && p.fc <= 128 && kg >= 8 && kg <= 128 && p.sw == 1 && p.ow >= 24 && sites >= 2048 && (sites >= 4096 || depth >= 1024) && (p.kh * p.kw < 49 || sites >= 16384));
    uint32_t rowTile = wideFilter || wideForward ? 64 : 32;
    if (tripleFilter) { rowTile = 96; }
    const bool product = !subgroupPatch && workgroupDepth >= 64 && p.groups == 1 && (packedProduct || directProduct);
    const bool fold = !subgroupPatch && !(tiledDx && (p.sh == 2 || p.sw == 2 || plane >= 8192)) && patch && dx && p.groups == 1 && kg >= 16 && p.fc >= 8 && plane >= 32
        && (splitFold || (elements <= patchLimit && (denseFold || (parityFold && (plane >= 96 || p.n <= 32)))));
    return { patch, dw, dx, kg, depth, sparseGroup, scalar, plane, sites, taps, inputChannels, outputChannels, rowWidth, packedPatch, subgroupPatch, packedProduct, directProduct, patchDx, tiledDx, parityFold, patchLimit, phases, wideFilter, tripleFilter, wideForward, tiledForward, rowTile, product, fold };
}

inline bool supportsBf16Direct(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    if (flags.patch && flags.dx && !flags.scalar && !flags.phases && !flags.tiledDx)
    {
        // Strided dX creates a sparse panel. Keep the gather kernel for sparse or underfilled tiles.
        const uint64_t reduction = uint64_t(flags.kg) * p.kh * p.kw;
        const bool dilated = p.dh != 1 || p.dw != 1;
        const bool wideSpatial = uint64_t(p.h) * p.w >= 1024;
        const bool narrowChannels = p.fc >= 8 && p.fc <= 32 && flags.kg >= 8 && flags.kg <= 16 && (reduction <= 512 || (flags.kg < 16 && reduction <= 1024));
        const bool fullChannels = p.fc >= 16 && flags.kg >= 16 && (reduction <= 512 || (dilated && wideSpatial && reduction <= 1024));
        if (p.sh != 1 || p.sw != 1 || !(narrowChannels || fullChannels)) { return false; }
    }
    if (flags.patch && flags.dx && flags.scalar && !flags.sparseGroup && flags.kg > 4) { return false; }
    if (flags.patch && flags.scalar)
    {
        const uint64_t scalarTaps = p.kh * p.kw;
        if (flags.dw && uint64_t(p.n) * p.oh * p.ow > 8192 && !(flags.kg == 1 && scalarTaps <= 16)) { return false; }
        if (p.op == CONV_OP_DIRECT && p.fc * scalarTaps > 64) { return false; }
        if (p.op == CONV_OP_DX && !flags.sparseGroup && !(flags.kg <= 2 && p.sh <= 2 && p.sw <= 2 && scalarTaps <= 9) && uint64_t(p.count) * (p.k / p.groups) * scalarTaps > 1024 * 1024) { return false; }
    }
    return true;
}

inline Bf16ConvPlan makeBf16ConvPlan(const ConvolutionParams& p, uint32_t workgroupDepth, bool subgroupSupported, uint32_t directBatchLimit = 32)
{
    Bf16ConvPlan plan{ classifyBf16Convolution(p, workgroupDepth, subgroupSupported, directBatchLimit) };
    if (plan.flags.product) { plan.routes[plan.count++] = Bf16ConvRoute::Product; }
    if (plan.flags.fold) { plan.routes[plan.count++] = Bf16ConvRoute::Fold; }
    if (supportsBf16Direct(p, plan.flags)) { plan.routes[plan.count++] = Bf16ConvRoute::Direct; }
    return plan;
}

inline bool bf16ShortPointTiles(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    return !flags.patch && p.op == CONV_OP_DIRECT && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && p.n >= 2 && flags.sites < 128 && flags.plane > 16 && flags.plane < 32 && flags.plane % 2 == 0
        && p.fc >= 256 && p.fc <= 768 && p.k >= 256 && p.k <= 1024 && ((p.fc | p.k) & 63u) == 0;
}

// Combine short spatial planes before computing complete 64-channel filter tiles.
inline bool bf16ShortFilterPanel(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    return flags.dw && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && flags.plane >= 32 && flags.sites >= 128 && flags.sites <= 768
        && flags.sites % 4 == 0 && p.c >= 64 && p.k >= 128 && p.c <= 384 && p.k <= 768 && (p.c | p.k) % 64 == 0;
}

inline bool bf16ShortDenseFilterRows(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    return flags.dw && p.groups == 1 && flags.sites <= 224 && p.kw >= 2 && p.kw <= 8 && p.count <= 8192;
}

inline bool bf16SplitDenseFilterRows(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    return flags.dw && p.groups == 1 && p.k == 4 && p.fc >= 32 && p.fc <= 64
        && p.kh >= 9 && p.kh <= 11 && p.kw == p.kh && p.sh == 2 && p.sw == 2
        && flags.sites >= 8192 && flags.sites <= 16384;
}

// One subgroup accumulates a filter row in up to 15 registers per lane.
inline bool bf16DepthwiseFilterRows(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    if (!flags.dw || p.fc != 1 || flags.kg != 1 || p.kw < 5 || p.kw > 15) { return false; }
    if (p.kh >= 8 && p.kh <= 15) { return flags.sites >= 1024; }
    // Small filters need enough spatial work to amortize the partial reduction.
    return p.kh >= 5 && p.kh <= 7 && p.c <= 128 && flags.sites >= 768 && flags.sites <= 8192;
}

// Only immutable classification is cached. Buffer alignment, scratch limits and dispatch errors are per call.
inline bool bf16AxisRows(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags, uint32_t workgroupDepth)
{
    if ((!flags.dx && p.op != CONV_OP_DIRECT) || p.groups != 1 || p.dh != 1 || p.dw != 1 || flags.sites > 131072) { return false; }
    if (flags.dx && p.kw == 1 && p.sw == 2 && p.sh == 1 && p.kh == 3 && p.ph == 1 && !p.pw)
    {
        return (p.c == 16 || p.c == 32) && (p.k == 8 || p.k == 64);
    }
    return p.kh == 1 && p.sh == 2 && p.sw == 1 && (p.kw == 5 || p.kw == 7) && p.pw == p.kw / 2 && !p.ph
        && ((flags.dx && p.c == 16 && p.k == 8) || (workgroupDepth >= 64 && p.c == 32 && p.k == 64 && p.n >= 32 && p.ow >= 32 && p.ow % 8 == 0));
}

// Reuse each sampled strip across two complete output tiles.
inline bool bf16SampledOutputRows(const ConvolutionParams& p, uint32_t depth)
{
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    if (p.op == CONV_OP_DIRECT && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.kh == 5 && p.kw == 5 && depth >= 96 && p.c == 96 && p.k % 32 == 0 && p.k >= 64 && p.k <= 128
        && p.ow >= 12 && p.ow <= 14 && p.oh >= 8 && sites >= 4096 && sites <= 16384) { return true; }
    if (p.op == CONV_OP_DIRECT && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.kh == 5 && p.kw >= 6 && p.kw <= 10 && p.c > 32 && p.c <= 64 && p.k > 32 && p.k <= 64
        && p.ow >= 12 && p.ow + p.kw / 2 <= 32 && sites >= 8192 && sites <= 32768) { return true; }
    return p.op == CONV_OP_DIRECT && p.groups == 1 && p.c == 32 && p.k == 64
        && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.kh == p.kw && (p.kh == 3 || p.kh == 5)
        && p.ow >= 12 && p.ow + p.kw / 2 <= 32 && sites >= 8192 && sites <= 32768;
}

inline bool bf16ShortForwardRows(const ConvolutionParams& p)
{
    return p.op == CONV_OP_DIRECT && p.groups == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.kh == 3 && p.ph == 1 && p.c == 32
        && ((p.sh == 1 && p.kw == 3 && p.pw == 1 && p.k == 64)
            || (p.sh == 2 && p.kw == 7 && p.pw == 3 && p.k == 32))
        && p.ow >= 12 && p.ow <= 16 && p.oh >= 8 && p.oh <= 16 && p.n >= 32 && p.n <= 128;
}

inline bool bf16SmallGroupedGradient(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    const bool singlePlane = flags.kg == 1 && p.fc <= 4 && flags.taps >= 15 && flags.taps <= 49;
    const bool smallTile = p.kh == 2 && p.kw == 2 && p.fc <= 8 && flags.kg >= 2 && flags.kg <= 8;
    return flags.dx && (singlePlane || smallTile) && p.groups > 1 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w >= 4 && p.w <= 32 && p.h <= 32 && p.count <= 256 * 1024;
}

inline bool bf16FlatPhases(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    // With deep channel reductions the four phases amortize their separate halos.
    const bool deepThree = p.kh == 3 && p.c >= 1024 && p.k >= 1024 && p.h >= 24 && p.w >= 24;
    const bool deepFive = p.kh == 5 && p.c >= 768 && p.k >= 768 && p.h >= 14 && p.w >= 28;
    if (flags.dx && flags.parityFold && p.groups == 1 && (deepThree || deepFive) && p.kw == p.kh
        && p.ph == p.kh / 2 && p.pw == p.ph && p.dh == 1 && p.dw == 1 && p.h <= 64 && p.w <= 64
        && (p.c | p.k) % 64 == 0 && flags.sites >= 3072)
    {
        const uint64_t pitch = (p.w + 1) / 2 + 2;
        return (uint64_t(p.n) * (((p.h + 1) / 2 + p.kh / 2 + 1) * pitch + 130) + flags.depth) * p.k <= 64ull * 1024 * 1024;
    }
    // Full channel tiles amortize the packed halo across deep reductions.
    if (flags.dx && flags.parityFold && p.groups == 1 && p.kh == p.kw && (p.kh == 3 || p.kh == 5)
        && p.ph == p.kh / 2 && p.pw == p.ph && p.h >= 48 && p.h <= 112 && p.w >= 96 && p.w <= 224
        && p.c >= 128 && p.c <= 512 && p.k >= 192 && p.k <= 512 && (p.c | p.k) % 64 == 0
        && flags.sites >= 4096 && flags.sites <= 40960
        && (p.kh == 5 || p.w > p.h || p.c == p.k))
    {
        const uint64_t pitch = (p.w + 1) / 2 + p.kw / 2 + p.pw % 2;
        return (uint64_t(p.n) * (((p.h + 1) / 2 + p.kh / 2 + 1) * pitch + 132) + flags.depth) * p.k <= 32ull * 1024 * 1024;
    }
    return flags.dx && flags.parityFold && p.groups == 1 && p.kh >= 3 && p.kh <= 9 && p.kw >= 3 && p.kw <= 9
        && p.ph <= p.kh / 2 && p.pw <= p.kw / 2 && p.c >= 32 && p.c <= 128 && p.k >= 32 && p.k <= 128
        && p.h <= 256 && p.w <= 256 && flags.sites >= 1024 && flags.sites <= 65536
        && p.kh != 7 && !(p.kh == 5 && p.n >= 64 && p.oh < 64)
        && ((p.kh != p.kw && p.c >= 96) || (p.kh == 5 && (p.h >= 128 || p.h <= 8 || p.c == 32))
            || (p.kh == 3 && p.c == 48 && p.k == 48));
}

inline bool bf16CompactGradient(const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    return flags.dx && flags.parityFold
        && p.groups == 1 && p.kh == 7 && p.kw == 7 && p.ph == 3 && p.pw == 3
        && p.w >= 6 && p.w <= 8 && p.h >= 8 && p.h <= 32 && p.n >= 32 && p.n <= 128
        && p.c >= 64 && p.c <= 128 && p.k >= 64 && p.k <= 128 && (p.c | p.k) % 32 == 0;
}

inline Bf16ConvPlan bf16ConvPlan(ContextHandle context, const ConvolutionParams& p)
{
    const auto depth = context->bf16WorkgroupDepth;
    const bool subgroup = context->pointDwSubgroupSupported;
    return context->bf16ConvRoutes.lookup({ p.count, p.dh, p.dw, p.fc, p.groups, p.h, p.k, p.kh, p.kw, p.n, p.oh, p.op,
                                              p.ow, p.sh, p.sw, p.w, depth, uint32_t(subgroup) },
        [&]
        {
            auto plan = makeBf16ConvPlan(p, depth, subgroup, context->isNvidiaVendor() ? 64u : 32u);
            auto& flags = plan.flags;
            // A full channel tile can amortize the unused columns of short dilated rows.
            if (context->isNvidiaVendor() && !plan.count && flags.dx && p.groups > 1 && p.sh == 1 && p.sw == 1
                && p.dh > 1 && p.dw > 1 && p.kh == 3 && p.kw == 3 && p.w >= 16 && p.w < 24
                && p.fc % 32 == 0 && flags.kg % 32 == 0 && flags.kg <= 128 && flags.plane >= 64)
            {
                flags.tiledDx = true;
                plan.routes[plan.count++] = Bf16ConvRoute::Direct;
            }
            // Small grouped outputs cannot fill matrix tiles even with long filters.
            if (context->isNvidiaVendor() && subgroup && p.op == CONV_OP_DIRECT && p.groups > 1 && flags.scalar
                && flags.kg == 1 && p.fc >= 2 && p.fc <= 4 && flags.depth > 64 && flags.depth <= 112
                && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.count <= 131072)
            {
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && flags.dx && p.groups == 1 && p.kh == 2 && p.kw == 2
                && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.fc >= 16 && p.fc <= 32 && flags.kg >= 4 && flags.kg <= 16
                && p.w >= 32 && p.h >= 32 && flags.sites >= 8192)
            {
                flags.tiledDx = flags.subgroupPatch = true;
                flags.scalar = flags.fold = flags.patchDx = flags.packedPatch = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && flags.dx && p.groups > 1 && p.kh == p.kw
                && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
                && ((p.kh >= 7 && p.kh <= 11 && p.fc >= 6 && p.fc <= 16 && flags.kg >= 6 && flags.kg <= 16)
                    || (p.kh >= 3 && p.kh <= 5 && p.fc >= 24 && p.fc <= 32 && flags.kg == 32 && p.w >= 32 && p.h >= 32))
                && p.w >= 12 && p.h >= 24 && uint64_t(p.n) * p.groups * (p.w + 32ull) * (p.h + 16ull) <= 1048576)
            {
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.fold = flags.patchDx = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && p.op == CONV_OP_DIRECT && p.groups == 1 && p.kh == 5 && p.kw == 5
                && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.fc == 16 && p.k >= 8 && p.k <= 16 && flags.sites >= 16384)
            {
                flags.tiledForward = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && depth >= 64 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1)
            {
                // Long spatial reductions fill implicit filter tiles even with few output channels.
                const bool narrowFilter = flags.dw && flags.scalar && flags.kg > 1 && flags.kg < 4 && p.fc >= 32 && flags.sites >= 16384;
                // The subgroup store masks the incomplete channel tile.
                const bool narrowDx = subgroup && flags.dx && p.fc >= 8 && p.fc < 16 && flags.kg >= 16 && flags.kg <= 32 && flags.sites >= 4096;
                const bool narrowForward = p.op == CONV_OP_DIRECT && flags.kg == 3 && p.fc == 64 && flags.sites > 32768;
                if (narrowFilter || narrowDx || narrowForward)
                {
                    flags.scalar = false;
                    flags.fold = flags.packedPatch = false;
                    flags.subgroupPatch = flags.tiledDx = narrowDx;
                    plan.count = 1;
                    plan.routes[0] = Bf16ConvRoute::Direct;
                }
                // For short spatial reductions, pack the spatial tail before the product.
                if (flags.dw && (p.n == 1 || flags.plane == 16) && flags.sites >= 32 && (flags.sites < 128 || p.fc < 256) && flags.sites <= 256 && p.fc >= 192 && flags.kg >= 256)
                {
                    flags.product = flags.packedProduct = true;
                    plan.count = 2;
                    plan.routes[0] = Bf16ConvRoute::Product;
                    plan.routes[1] = Bf16ConvRoute::Direct;
                }
            }
            // Reuse each gathered patch across both 32-channel gradient tiles.
            if (context->isNvidiaVendor() && depth >= 64 && flags.dw && p.groups > 1 && p.kh == 3 && p.kw == 3
                && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.fc == 64 && p.k >= 512 && flags.kg == 64 && flags.sites >= 1024 && flags.sites <= 4096)
            {
                flags.wideFilter = true;
                flags.rowTile = 64;
            }
            if (context->isNvidiaVendor() && subgroup && p.op == CONV_OP_DIRECT && p.groups == 1
                && flags.parityFold && p.kh >= 7 && p.kh <= 11 && p.kw >= 5 && p.kw <= 11
                && p.fc >= 8 && p.fc <= 48 && p.k >= 4 && p.k <= 8 && flags.sites >= 1024)
            {
                flags.tiledForward = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            const bool evenGrid = p.sh == 2 && p.sw == 2 && p.dh == 2 && p.dw == 2
                && p.k >= 8 && p.k <= 64 && p.fc <= 64 && flags.sites >= 8192;
            // Four, two or one packed rows fill a 64-pixel fragment in each phase.
            const bool narrowPhase = p.ow >= 7 && p.ow <= 16 - p.kw / 2 && p.oh >= 12 && p.oh <= 32
                && (p.kh == 7 || (p.kh == 5 && p.ph == 2 && p.pw == 2 && p.ow <= 8 && p.k == 64))
                && p.n >= 16 && p.n <= 64 && p.c >= 128 && p.c <= 384
                && p.k >= 64 && p.k <= 128 && p.c % 64 == 0 && p.k % 32 == 0;
            const bool tailPhase = p.kh >= 4 && p.kh <= 7 && p.kw >= 8 && p.kw <= 10
                && p.ow >= 16 && p.ow <= 26 && p.oh >= 16 && p.oh <= 32 && p.n >= 16 && p.n <= 64
                && p.c > 48 && p.c <= 64 && p.k > 32 && p.k <= 48;
            // Use half-width channel tiles when the last phase block has only 32 channels.
            const bool halfPhase = p.kh == 5 && p.ph == 2 && p.pw == 2 && p.n >= 16
                && ((p.c == 96 && p.k == 96 && p.n <= 64 && p.oh >= 12 && p.oh <= 32 && p.ow >= 8 && p.ow <= 14)
                    || (p.c == 32 && p.k == 64 && p.n <= 128 && p.oh >= 32 && p.oh <= 60 && p.ow >= 33 && p.ow <= 60));
            const bool widePhase = (p.kh == 3 || p.kh == 5) && p.oh >= 12 && p.oh <= 32 && p.n <= 64
                && ((p.ow >= 24 && p.ow <= 28 && p.n >= 16 && p.c >= 128 && p.k >= 128 && p.c <= 384 && p.k <= 384 && (p.c | p.k) % 64 == 0)
                    || (p.kh == 5 && p.n >= 2 && p.c >= 128 && p.c <= 384 && p.c % 64 == 0 && p.k >= 64 && p.k <= 128 && p.k % 32 == 0
                        && ((p.ow >= 24 && p.ow <= 28) || (p.ow >= 48 && p.ow <= 60))));
            if (context->isNvidiaVendor() && subgroup && depth >= 64 && flags.dx && flags.parityFold && p.groups == 1
                && p.w == 2 * p.ow && p.h == 2 * p.oh && (tailPhase || (p.kh == p.kw && (narrowPhase || widePhase || halfPhase)))
                && (uint64_t(p.n) * (p.ow > 32 ? 64 : 32) * ((p.oh + 1) / 2 * 2 + p.kh) + uint64_t(flags.taps) * p.c) * p.k <= 32ull * 1024 * 1024)
            {
                flags.widePhase = flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && depth >= 64 && flags.dx && bf16StemGradient(p))
            {
                flags.fold = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Fold;
            }
            // Vertical stride two keeps every column but only alternate filter rows.
            if (context->isNvidiaVendor() && subgroup && flags.dx && p.groups == 1 && p.sh == 2 && p.sw == 1
                && p.dh == 1 && p.dw == 1 && p.kh >= 3 && p.kh <= 9 && p.kw >= 3 && p.kw <= 9
                && p.fc >= 16 && p.fc <= 128 && p.k >= 8 && p.k <= 48 && flags.sites >= 1024 && flags.sites <= 131072
                && p.h <= 4096 && p.w <= 4096 && uint64_t(p.n) * ((p.h + 1) / 2 + p.kh) * ((p.w + 15) / 16 * 16 + p.kw - 1) <= 512 * 1024)
            {
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            // Flatten adjacent rows of each horizontal phase into 32-site tiles.
            if (context->isNvidiaVendor() && subgroup && depth >= 32 && flags.dx && p.groups == 1 && p.sh == 1 && p.sw == 2
                && p.dh == 1 && p.dw == 1 && p.kh >= 1 && p.kh <= 7 && p.kw >= 3 && p.kw <= 10 && p.pw <= p.kw / 2
                && p.fc >= 48 && p.fc <= 192 && flags.kg >= 24 && flags.kg <= 96
                && flags.sites >= 1536 && p.w <= 256 && p.h <= 256
                && uint64_t(p.n) * ((p.w + 1) / 2 + p.kw / 2) * (p.h + p.kh + 3) <= 256 * 1024)
            {
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            // Pack dY once across all four phases, including short reductions for large filters.
            const bool largePatch = flags.parityFold && p.kh >= 4 && p.kw >= 4 && (p.kh >= 7 || p.kw >= 7)
                && ((p.kh >= 7 && p.kw >= 7 && p.k >= 4 && p.k < 16 && (p.fc <= 48 || flags.sites >= 8192) && p.fc <= 80)
                    || (p.fc > 80 && p.fc <= 128 && p.k >= 16 && p.k <= 48 && flags.sites >= 4096));
            const bool standardPatch = (flags.parityFold || evenGrid)
                && ((p.kh >= 5 && p.kw >= 5) || (evenGrid && p.kh >= 3 && p.kw >= 3))
                && p.fc <= 80 && (p.fc <= 48 || flags.sites >= 8192 || (flags.parityFold && p.w <= 8 && p.kh == 7 && p.kw == 7 && p.ph == 3 && p.pw == 3 && p.fc % 32 == 0 && p.k <= 32 && p.k % 16 == 0 && p.n >= 32))
                && (evenGrid || (p.k >= 16 && (p.k <= 32 || (p.k <= 48 && p.fc >= 28 && flags.sites >= 8192))));
            if (context->isNvidiaVendor() && subgroup && flags.dx && p.groups == 1 && (largePatch || standardPatch)
                && p.kh <= 15 && p.kw <= 15 && p.fc >= 16 && flags.sites >= 1024 && flags.sites <= 65536
                && p.h <= 4096 && p.w <= 4096
                && uint64_t(p.n) * ((p.w + 31) / 32 * 16 + p.kw) * ((p.h + 1) / 2 + p.kh) <= 512 * 1024)
            {
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && depth >= 64 && !flags.dw && bf16CompactRows(p, flags.dx))
            {
                flags.tiledDx = flags.dx;
                flags.tiledForward = !flags.dx;
                flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            // Batch short asymmetric rows into full spatial tiles.
            if (context->isNvidiaVendor() && depth >= 64 && p.op == CONV_OP_DIRECT && p.groups == 1 && flags.taps == 3
                && flags.plane <= 128 && flags.sites >= 4096 && p.fc >= 96 && p.k >= 64 && p.k < 128)
            {
                flags.product = flags.packedProduct = true;
                plan.count = 2;
                plan.routes[0] = Bf16ConvRoute::Product;
                plan.routes[1] = Bf16ConvRoute::Direct;
            }
            // Pack spatially short images into one reduction instead of writing a full filter per image.
            const bool compactPointFilter = p.sh == 1 && p.sw == 1 && (flags.plane <= 8 || (flags.plane <= 64 && (p.fc | p.k) % 64 == 0 && std::max(p.fc, p.k) >= 768));
            const bool sampledPointFilter = p.sh == 2 && p.sw == 2 && flags.sites < 128 && p.fc >= 512 && p.k >= 512;
            if (context->isNvidiaVendor() && depth >= 64 && flags.dw && !flags.patch && p.groups == 1
                && (compactPointFilter || sampledPointFilter) && flags.sites >= 32 && p.fc >= 256 && p.k >= 256)
            {
                flags.product = flags.packedProduct = true;
                plan.count = 2;
                plan.routes[0] = Bf16ConvRoute::Product;
                plan.routes[1] = Bf16ConvRoute::Direct;
            }
            const bool shortWideForward = p.sh == 1 && p.sw == 1 && ((p.kh == 3 && p.kw == 3 && flags.sites >= 16) || (!flags.patch && (flags.plane < 16 || (flags.plane < 32 && p.n >= 2 && p.fc >= 768 && p.k >= 768)) && flags.sites >= 32));
            const bool shortWideNvidia = !flags.patch && p.sh == 1 && p.sw == 1 && flags.plane >= 8 && flags.plane < 16
                && flags.sites >= 128 && flags.sites <= 256 && p.fc >= 768 && p.k >= 768 && (p.fc | p.k) % 64 == 0;
            if (context->isNvidiaVendor() && depth >= 64 && p.op == CONV_OP_DIRECT && p.groups == 1 && (flags.sites < 128 || shortWideNvidia) && p.fc >= 256 && p.k >= 256
                && !(context->pointDwSubgroupSupported && bf16ShortPointTiles(p, flags))
                && (shortWideForward || (!flags.patch && p.sh == 2 && p.sw == 2)))
            {
                flags.product = flags.packedProduct = true;
                plan.count = 2;
                plan.routes[0] = Bf16ConvRoute::Product;
                plan.routes[1] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && flags.dw && !flags.patch && p.groups == 1 && p.sh == 1 && p.sw == 1 && flags.kg <= 2 && p.fc <= 32 && flags.sites >= 8192)
            {
                flags.scalar = true;
            }
            if (context->isNvidiaVendor() && !flags.dw && (bf16SlidingRows(p, flags.dx) || bf16SampledRows(p, flags.dx)))
            {
                flags.tiledForward = !flags.dx;
                flags.tiledDx = flags.dx;
                flags.subgroupPatch = flags.patchDx = flags.scalar = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && flags.dx && p.groups == 1 && p.sh == 2 && p.sw == 2
                && p.kh == 3 && p.kw == 3 && p.dh == 1 && p.dw == 1 && p.fc >= 8 && p.fc <= 16
                && p.k >= 16 && p.k <= 32 && flags.sites >= 16384 && p.w >= 64)
            {
                flags.tiledDx = flags.subgroupPatch = true;
                flags.scalar = flags.packedPatch = flags.patchDx = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && depth >= 64 && flags.dw && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1
                && p.dh == 1 && p.dw == 1 && p.c >= 4 && p.c <= 8 && p.k >= 96 && p.k <= 128 && flags.sites >= 32768 && flags.sites <= 65536)
            {
                flags.product = flags.packedProduct = true;
                plan.count = 2;
                plan.routes[0] = Bf16ConvRoute::Product;
                plan.routes[1] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && depth >= 64 && bf16ShortFilterPanel(p, flags))
            {
                flags.product = flags.packedProduct = true;
                plan.count = 2;
                plan.routes[0] = Bf16ConvRoute::Product;
                plan.routes[1] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && flags.dw && bf16FilterRows(p))
            {
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            // Slice dense dX by image when the full patch buffer exceeds the workspace.
            // Small 3x3 planes also benefit when no direct candidate is available.
            const bool smallPlane = flags.taps == 9 && (flags.plane <= 8 || (flags.plane < 32 && flags.sites >= 24 && flags.sites % 8 == 0));
            const bool unitFold = p.sh == 1 && p.sw == 1 && (smallPlane || flags.plane >= 32);
            const bool shortStride = ((smallPlane && flags.sites >= 64) || flags.plane >= 16) && flags.plane < 32
                && ((flags.taps == 9 && flags.kg >= 256 && p.fc >= 256) || (flags.sites >= 128 && (flags.taps == 9 || flags.taps == 25)));
            const bool strideFold = flags.parityFold && (shortStride || (flags.plane >= 32 && uint64_t(flags.sites) * flags.depth > 4ull * flags.patchLimit));
            if (!plan.count && context->isNvidiaVendor() && depth >= 64 && flags.dx && flags.patch && p.groups == 1
                && (unitFold || strideFold) && p.dh == 1 && p.dw == 1 && flags.taps <= 49
                && flags.kg >= 128 && p.fc >= 128 && flags.depth
                && (flags.plane <= flags.patchLimit / flags.depth
                    || (strideFold && p.fc % 64 == 0 && flags.plane <= flags.patchLimit / 64 / flags.taps))
                && (flags.plane * flags.kg) % 8 == 0)
            {
                flags.fold = true;
                plan.routes[plan.count++] = Bf16ConvRoute::Fold;
            }
            // A single gradient channel per group needs no channel reduction.
            if (context->isNvidiaVendor() && flags.dx && flags.scalar && flags.kg == 1 && p.groups > 1
                && p.fc <= 4 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
                && flags.taps >= 25 && flags.taps <= 64 && p.fc >= 2)
            {
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && flags.dw && flags.patch && p.groups == 1
                && flags.sites <= 512 && flags.taps <= 9
                && ((p.fc <= 16 && flags.kg <= 16) || (p.fc <= 8 && flags.kg <= 32 && p.count <= 1024)))
            {
                flags.scalar = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && (bf16DepthwiseFilterRows(p, flags) || bf16ShortDenseFilterRows(p, flags) || bf16SplitDenseFilterRows(p, flags)))
            {
                flags.scalar = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && depth >= 64 && bf16CompactGradient(p, flags))
            {
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                flags.scalar = flags.patchDx = flags.fold = false;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            const bool verticalForward = p.op == CONV_OP_DIRECT && p.groups == 1 && p.sh == 2 && p.sw == 1
                && p.dh == 1 && p.dw == 1 && p.kh >= 3 && p.kh <= 7 && p.kw >= 3 && p.kw <= 7
                && p.fc >= 16 && p.fc <= 48 && p.fc % 16 == 0 && p.k >= 16 && p.k <= 32
                && p.oh >= 16 && p.ow >= 32 && flags.sites >= 8192 && flags.sites <= 65536;
            if (context->isNvidiaVendor() && subgroup && depth >= 64 && (verticalForward || bf16ShortForwardRows(p)))
            {
                flags.scalar = flags.fold = false;
                flags.tiledForward = flags.subgroupPatch = flags.packedPatch = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && ((subgroup && bf16AxisRows(p, flags, depth)) || bf16SmallGroupedGradient(p, flags) || (flags.dx && bf16ThreePlaneGradient(p))))
            {
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && subgroup && depth >= (p.k >= 192 ? 64u : 32u) && bf16FlatPhases(p, flags))
            {
                flags.widePhase = flags.scalar = flags.fold = flags.patchDx = false;
                flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            if (context->isNvidiaVendor() && depth >= 64 && flags.dx && flags.parityFold && p.groups == 1
                && p.kh == 5 && p.kw == 5 && flags.plane < 16 && flags.sites >= 128 && flags.sites % 8 == 0
                && p.fc == 64 && flags.kg == 128 && uint64_t(flags.sites) * flags.depth <= flags.patchLimit)
            {
                flags.fold = true;
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Fold;
            }
            if (context->isNvidiaVendor() && subgroup && depth >= 64 && bf16SampledOutputRows(p, depth))
            {
                plan.count = 1;
                plan.routes[0] = Bf16ConvRoute::Direct;
            }
            return plan;
        });
}
}    // namespace vkdnn
