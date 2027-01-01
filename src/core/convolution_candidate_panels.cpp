#include "convolution_candidate.h"
using namespace vkdnn;
namespace vkdnn::convolution
{
DispatchResult CandidateExecution::tryPanels(const ConvolutionPanelPolicy& panelPolicy)
{
    if (panelPolicy.projectInput && x->size <= routes.limits.maxStorageBufferRange
        && w->size <= routes.limits.maxStorageBufferRange && y->size <= routes.limits.maxStorageBufferRange)
    {
        const auto status = projectInputPatches(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Reuse each gradient across a small patch or a strip of larger filters.
    const uint64_t reductionSites = uint64_t(params.n) * params.oh * params.ow;
    // Keep the 64-feature tile busy across images. A second output block
    // pays off primarily for short reductions or compact input patches.
    const bool shortPlane = uint64_t(params.oh) * params.ow <= 144 && params.fc <= 56 && params.k <= 96;
    const bool compactFilter = params.fc <= 16 && params.k >= 128 && reductionSites <= 8192;
    const bool panelGradient = params.k >= 25 && params.k <= 256 && params.fc >= 3 && params.kh * params.kw >= 12 && reductionSites >= 1024 && (params.k <= 32 || reductionSites <= 1536 || shortPlane || compactFilter);
    const bool narrowGradient = reductionSites >= 2048 && params.count <= 524288 && params.k >= 7 && params.k <= 48 && (params.kh * params.kw != 9 || params.dh > 1) && ((params.kh == 1 && params.kw >= 5 && params.dh == 1 && params.k > 32) || (params.k <= 16 && (params.kh > 1 || params.dh > 1)) || (params.k <= 24 && ((params.kh >= 5 && params.kw >= 5) || (params.fc <= 8 && params.kh > 1) || (params.kh == params.kw && !params.ph && !params.pw && params.dh == 1))) || (params.kh >= 9 && params.kw >= 9 && params.sh == 2 && params.fc >= 32 && params.k <= 32) || (params.dh > 1 && params.fc <= 16 && params.kh == 1 && params.k <= 32));
    if (panelPolicy.filterGradient && routeFlags.panelEligible && routeFlags.backwardFilter && routes.workgroup(16896) && params.groups == 1 && (panelGradient || narrowGradient) && params.c && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dw == params.dh && params.dh <= 4 && params.n && params.h && params.w && params.oh && params.ow && params.count >= 512 && params.count <= 1048576 && params.kh * params.kw >= 4
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w && reductionSites <= (UINT32_MAX - params.bOffset) / params.k && params.count <= UINT32_MAX - params.cOffset)
    {
        const uint32_t blocks = panelGradient ? (params.k + 31) / 32 : 1;
        const uint32_t tiles = (params.c * params.kh * params.kw + 63) / 64;
        uint32_t parts = std::min({ params.kh == 1 ? 1024u : 256u, (2048u + tiles * blocks - 1) / (tiles * blocks), uint32_t((reductionSites + 127) / 128) });
        const bool prepad = !panelGradient && (((params.kh * params.kw >= 64 && params.c >= 16) || (params.kh != params.kw && params.c >= 64) || (params.c <= 4 && params.kh <= 5 && params.kw <= 5)) && params.kh >= 5 && params.kw >= 5 && (params.ph || params.pw) && params.oh <= 1024 && params.ow <= 1024 && uint64_t(params.n) * params.c <= routes.limits.maxComputeWorkGroupCount[1]);
        const uint32_t height = (params.oh - 1) * params.sh + (params.kh - 1) * params.dh + 1;
        const uint32_t width = (params.ow - 1) * params.sw + (params.kw - 1) * params.dw + 1;
        const uint64_t extra = prepad ? uint64_t(height) * width * params.n * params.c : 0;
        uint64_t bytes = (uint64_t(parts) * params.count + extra) * sizeof(float);
        if ((!prepad || (height * width + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]) && tiles <= routes.limits.maxComputeWorkGroupCount[0] && parts * blocks <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= std::min<uint64_t>(routes.limits.maxStorageBufferRange, 128ull << 20) && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess) { return err; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.mode = parts;
                // This dense kernel uses the group specialization for output-channel blocks.
                stage.groups = blocks;
                stage.fc = 0;
                vkdnnMemory_t partial[] = { x, w, scratch }, merge[] = { scratch, scratch, y };
                if (prepad)
                {
                    auto e = dispatchBuffers(context, partial, 3, convolutionScalarSpirv, &params, sizeof(params), (height * width + 127) / 128, params.n * params.c, uint32_t(POINT_VARIANT_SCALAR_WIDE));
                    if (e != vkdnnSuccess) { return e; }
                    partial[0] = scratch;
                    stage.aOffset = 0;
                    stage.h = height;
                    stage.w = width;
                    stage.ph = 0;
                    stage.pw = 0;
                    stage.fc = uint32_t(extra);
                }
                const uint32_t variant = prepad ? POINT_VARIANT_SCALAR_VECTOR_TAIL : POINT_VARIANT_SCALAR_DEPTHWISE_PACKED;
                auto status = dispatchBuffers(context, partial, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, parts * blocks, variant);
                if (status != vkdnnSuccess) { return status; }
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
            }
        }
    }
    const bool smallForward = routeFlags.forward && params.groups && params.k / params.groups >= 2 && params.k / params.groups <= 4 && params.fc <= 4 && (params.kh >= 6 || (routeFlags.grouped && params.kh == 2 && params.kw == 2));
    // Amortize padding across a large spatial grid. Short planes retain the direct path.
    const bool largeKernel = params.kh >= 3 && params.kw >= 3 && params.k <= 48 && params.fc <= 128 && (params.kh * params.kw >= 25 || (params.dh > 1 && params.k >= 16) || (params.fc <= 48 && params.dh == 1 && ((params.sh == 1 && params.kh * params.kw > 9) || params.k >= 48)));
    const bool wideStride = params.sh == 2 && params.kh >= 3 && params.kw >= 3 && params.n <= 32 && ((params.kh > params.kw && params.kh >= 7) || (params.fc >= 64 && params.k >= 48 && params.kh == 3 && params.kw == 3 && params.n >= 8));
    const bool multiTile = routeFlags.forward && params.groups == 1 && ((params.fc >= 2 && params.fc <= 8 && params.k > 64 && params.k <= 128 && params.kh * params.kw >= 25) || (params.sh == 2 && params.sw == 2 && params.kh == 1 && params.fc >= 128 && params.fc <= 256 && params.k >= 256 && params.k <= 512 && params.kw <= 3 && reductionSites <= 8192 && params.oh * params.ow <= 256)) && reductionSites >= 2048 && params.n <= 256 && params.oh <= 1024 && params.ow <= 1024;
    const bool tileForward = multiTile || (routeFlags.forward && params.groups == 1 && params.fc >= 8 && params.fc <= 128 && params.k >= 8 && params.k <= 64 && (reductionSites >= 8192 || (reductionSites >= 4096 && params.kh * params.kw >= 36 && params.fc >= 64)) && params.n <= 256 && params.oh <= 1024 && params.ow <= 1024 && ((params.fc >= 64 && params.kh * params.kw >= 16 && params.kh * params.kw < 25 && params.sh == 1 && params.sw == 1 && params.k > 48 && params.dh == 1) || largeKernel || wideStride || (params.sh == 2 && params.kh >= 3 && params.kw > params.kh && params.fc <= 32)));
    const bool largeDx = routeFlags.backwardData && params.groups == 1 && params.c >= 16 && params.c <= 64 && params.k >= 8 && params.k <= 48 && (params.c <= 40 || uint64_t(params.oh) * params.ow >= 384)
        && reductionSites >= 8192 && params.n <= 256 && params.h <= 1024 && params.w <= 1024 && params.kh >= 5 && params.kw >= 5 && (params.kh > 5 || params.kw > 5 || params.h * uint64_t(params.w) >= 256)
        && params.sh == 1 && params.sw == 1 && params.ph < params.kh && params.pw < params.kw;
    const bool tileDx = routeFlags.backwardData && params.groups == 1 && params.c >= 8 && params.c >= params.k && uint64_t(params.oh) * params.ow >= 4096 && params.c <= 16 && params.k <= 16 && params.sh == 1 && params.sw == 1
        && params.h == params.oh && params.w == params.ow && params.kh == 5 && params.kw == 5;
    if (panelPolicy.spatialTile && routeFlags.panelEligible && routes.workgroup(16896) && (smallForward || tileForward || tileDx || largeDx)
        && (multiTile || (params.kh >= 2 && params.kw >= 2)) && params.kh <= 11 && params.kw <= 11 && params.h && params.w && params.oh && params.ow
        && params.sh <= 2 && params.sw <= 2 && params.dh == params.dw && (params.dh == 1 || (tileForward && params.dh <= 4)) && params.n && params.c && params.k && params.groups
        && uint64_t(params.n) * params.c <= (UINT32_MAX - (routeFlags.backwardData ? params.cOffset : params.aOffset)) / params.h / params.w
        && uint64_t(params.n) * params.k <= (UINT32_MAX - (routeFlags.backwardData ? params.bOffset : params.cOffset)) / params.oh / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (routeFlags.backwardData ? params.aOffset : params.bOffset))
    {
        uint32_t channels = routeFlags.backwardData ? params.c : params.k / params.groups;
        uint64_t gy = uint64_t(params.n) * params.groups * ((channels + 15) / 16);
        uint64_t gx = (uint64_t(params.oh) * params.ow + 127) / 128;
        if (tileForward || largeDx)
        {
            gy = multiTile ? params.n * ((params.k + 31) / 32) : params.n;
            gx = (uint64_t(largeDx ? params.h : params.oh) * (largeDx ? params.w : params.ow) + 63) / 64;
        }
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            if (!tileForward && !largeDx) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), pointDirection(params.op, POINT_VARIANT_DW_PACKED, POINT_VARIANT_DW_COMPACT)); }
            auto tiled = params;
            if (largeDx)
            {
                // dX is a unit-stride correlation with flipped, transposed filters.
                std::swap(io[0], io[1]);
                std::swap(tiled.aOffset, tiled.bOffset);
                std::swap(tiled.c, tiled.k);
                std::swap(tiled.h, tiled.oh);
                std::swap(tiled.w, tiled.ow);
                tiled.ph = tiled.kh - 1 - params.ph;
                tiled.pw = tiled.kw - 1 - params.pw;
            }
            const uint32_t area = ((tiled.oh - 1) * tiled.sh + (tiled.kh - 1) * tiled.dh + 1) * ((tiled.ow - 1) * tiled.sw + (tiled.kw - 1) * tiled.dw + 1);
            const uint32_t planes = tiled.n * tiled.c;
            const bool combine = tileForward && tiled.c * tiled.kh * tiled.kw >= 1536 && tiled.oh * tiled.ow < 192 && tiled.n > 1 && gx * gy < 640;
            if (combine)
            {
                gx = (uint64_t(tiled.n) * tiled.oh * tiled.ow + 63) / 64;
                gy = 1;
            }
            const uint64_t grid = gx * gy;
            uint32_t parts = 1;
            if ((tileForward || (largeDx && tiled.k > 48)) && tiled.c * tiled.kh * tiled.kw >= 1536 && grid < 640 && uint64_t(tiled.count) <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64)
            {
                parts = uint32_t(std::min<uint64_t>(16, (1024 + grid - 1) / grid));
                if (tileForward && tiled.k <= 32 && tiled.kh != tiled.kw) { parts = 6; }
            }
            const uint64_t extra = parts > 1 ? uint64_t(parts) * tiled.count : 0;
            const uint64_t bytes = (uint64_t(area) * planes + extra) * sizeof(float);
            if ((!combine || parts > 1) && gy * parts <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= UINT32_MAX && bytes <= routes.limits.maxStorageBufferRange && planes <= routes.limits.maxComputeWorkGroupCount[1] && (area + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0])
            {
                if (auto e = reservePartial(context, bytes, PartialPolicy::AllowEmpty); e != vkdnnSuccess) { return e; }
                if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t prep[] = { io[0], io[1], scratch };
                    auto status = dispatchBuffers(context, prep, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), (area + 127) / 128, planes, uint32_t(POINT_VARIANT_SCALAR_WIDE));
                    if (status != vkdnnSuccess) { return status; }
                    io[0] = scratch;
                    tiled.aOffset = 0;
                    tiled.h = (tiled.oh - 1) * tiled.sh + (tiled.kh - 1) * tiled.dh + 1;
                    tiled.w = (tiled.ow - 1) * tiled.sw + (tiled.kw - 1) * tiled.dw + 1;
                    tiled.ph = 0;
                    tiled.pw = 0;
                    if (parts > 1)
                    {
                        const uint32_t pointMerge = combine ? POINT_VARIANT_SCALAR_MERGE : POINT_VARIANT_SCALAR_REDUCE;
                        const uint32_t splitVariant = largeDx ? POINT_VARIANT_SCALAR_VECTOR_MERGE : pointMerge;
                        io[2] = scratch;
                        tiled.groups = parts;
                        tiled.cOffset = area * planes;
                        status = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), uint32_t(gx), uint32_t(gy) * parts, splitVariant);
                        if (status != vkdnnSuccess) { return status; }
                        auto reduce = params;
                        reduce.fc = tiled.cOffset;
                        reduce.mode = parts;
                        vkdnnMemory_t merge[] = { scratch, scratch, y };
                        return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                    }
                    return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), uint32_t(gx), uint32_t(gy), largeDx ? POINT_VARIANT_PADDED_INPUT_GRADIENT : POINT_VARIANT_DW_REDUCE);
                }
            }
        }
    }
    // Clip sampled cells at odd boundaries and incomplete four-column strips.
    if (panelPolicy.pointInput && routeFlags.backwardData && routeFlags.panelEligible && routes.workgroup(16896)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && params.kh == 1 && params.kw == 1
        && params.sh == params.sw && (params.sh == 1 || params.sh == 2) && !params.ph && !params.pw && params.n && params.k && params.oh && params.ow
        && (params.h + 1ull * params.sh - 1) / params.sh == params.oh && (params.w + 1ull * params.sw - 1) / params.sw == params.ow && params.k <= UINT32_MAX - params.aOffset
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.cOffset) / params.c / params.n)
    {
        const uint32_t gx = (params.oh * params.ow - 1) / 128 + 1;
        const uint32_t gy = params.n * params.c;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, uint32_t(POINT_VARIANT_SCALAR_GROUP));
        }
    }
    // Keep the point and 3x3 specializations on short reductions. Large batches
    // and unpadded groups benefit from the general per-tap panel.
    const uint64_t filterSites = uint64_t(params.n) * params.oh * params.ow;
    const bool longPoint = params.kh == 1 && params.kw == 1 && params.groups == 1 && params.sh == 1 && params.sw == 1 && params.n >= 32 && filterSites >= 1024;
    const bool strideFilter = params.kh == 3 && params.kw == 3 && params.dh == 1 && ((params.sh == 2 && params.sw == 2 && filterSites >= 1024) || routeFlags.grouped || (params.ph == 0 && params.pw == 0));
    const bool otherFilter = params.kh * params.kw >= 2 && (params.kh != 3 || params.kw != 3 || params.dh > 1);
    // Reduce across images for large filters with subsampled gradients.
    if (panelPolicy.filter && routeFlags.panelEligible && routeFlags.backwardFilter && routes.workgroup(16896)
        && params.groups && params.groups <= 64 && params.fc && params.fc <= 512 && params.k / params.groups >= 4
        && params.kh <= 11 && params.kw <= 11 && (panelPolicy.denseFilter || longPoint || strideFilter || otherFilter || panelPolicy.filterTail || (params.kh == 1 && params.kw == 1 && params.sh == 2 && params.sw == 2))
        && params.dh == params.dw && params.dh >= 1 && params.dh <= 4 && params.sh && params.sw && params.sh <= 2 && params.sw <= 2
        && params.n <= 256 && params.h <= 65535 && params.w <= 65535 && uint64_t(params.oh) * params.ow <= 1048576
        && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh * params.ow <= UINT32_MAX - params.bOffset
        && params.count <= UINT32_MAX - params.cOffset
        && params.n && params.oh && params.ow && params.ph < params.kh * params.dh && params.pw < params.kw * params.dw
        // Keep the dedicated non-overlapping and halo pair kernels for dense stride two.
        && !(params.groups == 1 && params.kh == params.kw && (params.kh == 2 || (params.kh == 4 && params.ph)) && params.sh == 2 && params.sw == 2 && params.dh == 1))
    {
        // Very short output planes waste most of each 32-site tile. Pack across images instead.
        if (params.groups == 1 && ((params.dh == 1 && params.n >= 4 && params.oh * params.ow <= 16 && params.count >= 65536) || (params.kh >= 5 && params.kw >= 5 && params.fc >= 256 && filterSites <= 256)))
        {
            auto status = convolutionPaddedPanel(context, x, w, y, params);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        if (params.count <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64)
        {
            auto status = convolutionScalarPanel(context, x, w, y, params, true, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    if (panelPolicy.output && routeFlags.panelEligible && params.op <= uint32_t(ConvolutionOperation::BackwardData) && routes.workgroup(routeFlags.backwardData ? 8192 : 16896)
        && params.groups && params.groups <= 64 && params.fc && params.fc <= 512 && (params.k / params.groups >= 2)
        && params.kh <= 11 && params.kw <= 11 && params.kh && params.kw
        && params.dh == params.dw && params.dh >= 1 && params.dh <= 4 && params.sh && params.sw && params.sh <= 2 && params.sw <= 2 && params.ph < params.kh * params.dh && params.pw < params.kw * params.dw
        && params.n <= 256 && params.h <= 65535 && params.w <= 65535)
    {
        // Preserve the dense point and padded unit-stride 3x3 specializations.
        const bool point = params.kh == 1 && params.kw == 1;
        const bool paddedThree = params.kh == 3 && params.kw == 3 && params.dh == 1 && (params.ph || params.pw);
        const bool project = point ? true : routeFlags.grouped || !paddedThree || (params.sh == 2 && params.sw == 2 && filterSites >= 8192);
        if (routeFlags.backwardData && project && !(params.groups == 1 && (point && params.sh == 2 && params.c >= 128 && params.k >= 128)))
        {
            auto status = projectInputPatches(context, x, w, y, params);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        const bool usePointPanel = params.sh == 2 || (routeFlags.grouped && params.fc >= 8) || (params.n >= 32 && params.fc >= 64 && params.sh == 1 && params.sw == 1);
        const bool forward = point ? usePointPanel : !paddedThree || (panelPolicy.groupForward && params.groups >= 8 && (params.k / params.groups > 8 || !routes.groupTile())) || ((routeFlags.grouped || (params.n >= 32 && params.fc <= 32)) && params.sh == 2 && params.sw == 2);
        // The halo pair kernel skips invalid taps even for non-finite weights.
        const bool haloPair = params.groups == 1 && routes.matchesSquare(4, 2, 1) && params.dh == 1 && params.h == 2 * params.oh && params.w == 2 * params.ow;
        // Small padded inputs use the direct kernel, which skips out-of-image products.
        const bool smallPadded = (params.ph || params.pw) && params.fc <= 3 && params.k <= 16 && params.kh <= 5;
        const bool narrowFive = routes.matchesSquare(5, 1, 2) && params.dh == 1 && params.fc <= 16 && params.k <= 24;
        const bool largeDilated = params.kh == 3 && params.kw == 3 && params.dh > 1 && params.fc >= 64 && params.oh * uint64_t(params.ow) >= 4096;
        if (routeFlags.forward && forward && !haloPair && !smallPadded && !narrowFive && !largeDilated)
        {
            const uint64_t area = uint64_t(params.oh) * params.ow;
            const uint64_t panels = uint64_t(params.n) * params.groups * ((params.k / params.groups + 63) / 64);
            const uint64_t tiles = (area + 63) / 64;
            // Only the cross-image shader can read planes shorter than a vec4.
            const bool shortPlane = area > 0 && area < 4 && params.n > 1 && panels <= 256 && params.fc * params.kh * params.kw >= 128;
            if ((area >= 4 || shortPlane) && tiles <= routes.limits.maxComputeWorkGroupCount[0]
                && panels <= routes.limits.maxComputeWorkGroupCount[1]
                && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset
                && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
                && params.count <= UINT32_MAX - params.cOffset)
            {
                auto status = convolutionScalarPanel(context, x, w, y, params, true, true);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
    }
    return std::nullopt;
}

DispatchResult CandidateExecution::tryGroupedStride(const ConvolutionPatchPolicy& patch)
{
    static constexpr uint32_t groupPlaneSpirv32[] =
#include "group_plane_spv.inc"
        ;
    static constexpr uint32_t groupPlaneSpirv64[] =
#include "group_plane_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary groupPlaneSpirv[] = { groupPlaneSpirv32, groupPlaneSpirv64 };
    if (patch.strideMatrix && x != y && w != y)
    {
        auto status = convolutionPatchPanel(context, x, w, y, params, true);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    // A lane reuses the two halo values across four adjacent sites.
    const bool fourSites = routeFlags.backwardFilter && params.w % 4 == 0 && patch.wideFilterPair && routes.groupPlane() && routes.workgroup(16384);
    if (fourSites || routes.groupFilterPair())
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, groupPlaneSpirv, &params, sizeof(params), params.fc / 2 * 3, params.k / 2,
            fourSites ? GROUP_PLANE_FILTER_PAIR_WIDE : GROUP_PLANE_FILTER_PAIR);
    }
    // One 32x8 output patch shares eight RGB filters across 64 lanes.
    if (patch.rgb)
    {
        const uint64_t tiles = uint64_t(params.oh / 8) * (params.ow / 32), panels = uint64_t(params.n) * ((params.k + 7) / 8);
        const uint32_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1] && params.count <= room && params.k <= room / 75)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionFirstFwdSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels), patch.rgbStride ? 5 : 4);
        }
    }
    // Winograd F(2,3) for the four parity classes of a stride-two filter.
    if (routeFlags.forward && params.nan == uint32_t(CONV_ALGO_FORWARD_WINOGRAD) && params.kh == 5)
    {
        if (!vkdnn::phaseWinogradGeometry(params) || !routes.workgroup(10240) || !context->preserveFloat32) { return vkdnnErrorNotSupported; }
        const uint64_t blocks = uint64_t(params.n) * (params.oh / 8) * (params.ow / 16) * ((params.k + 7) / 8);
        const uint32_t limit = routes.limits.maxComputeWorkGroupCount[0];
        const uint64_t gy = (blocks + limit - 1) / limit;
        const uint32_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (blocks && gy <= routes.limits.maxComputeWorkGroupCount[1] && gy * limit <= UINT32_MAX && room / params.n / params.c / params.h >= params.w && room / 75 >= params.k && room >= params.count)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionFirstFwdSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(blocks, limit)), uint32_t(gy), params.c);
        }
        return vkdnnErrorNotSupported;
    }
    if (routes.groupTile())
    {
        const uint32_t filters = routeFlags.forward ? params.k / params.groups : params.fc;
        // With just two gradients per group use the extra lanes for spatial positions.
        const bool pairInput = routeFlags.backwardData && params.sh == 1 && filters == 2;
        const uint32_t height = pairInput ? 16 : 4;
        const uint64_t gridX = uint64_t((params.w + 16 - 1) / 16) * ((params.h + height - 1) / height);
        uint32_t variant = GROUP_PLANE_TILED;
        uint32_t span = 32;
        if (pairInput)
        {
            span = 2;
            variant = GROUP_PLANE_DX_PAIR;
        }
        else if (filters <= 8)
        {
            if (routeFlags.forward) { variant = GROUP_PLANE_FORWARD_8; }
            else if (params.sh == 2) { variant = GROUP_PLANE_DX_STRIDE2; }
            else
            {
                variant = GROUP_PLANE_DX_STRIDE1;
            }
            span = 8;
        }
        else if (routeFlags.backwardData && params.sh == 2)
        {
            // The 32-channel tile must also sample the expanded gradient lattice.
            variant = GROUP_PLANE_DX_STRIDE2_EXPANDED;
        }
        else if (routeFlags.forward && filters <= 16)
        {
            variant = GROUP_PLANE_FORWARD_16;
            span = 16;
        }
        else if (routeFlags.forward && filters <= 24)
        {
            variant = GROUP_PLANE_FORWARD_24;
            span = 24;
        }
        const uint64_t gridY = uint64_t(params.n) * params.groups * ((filters + span - 1) / span);
        const uint64_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (gridX <= routes.limits.maxComputeWorkGroupCount[0] && gridY <= routes.limits.maxComputeWorkGroupCount[1] && room / params.n / params.c / params.h >= params.w && room / params.n / params.k / params.oh >= params.ow && room / params.fc / 9 >= params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, groupPlaneSpirv, &params, sizeof(params), uint32_t(gridX), uint32_t(gridY), variant);
        }
    }
    // Process four channels at a time within each symmetric group.
    // A long reduction with few channel pairs needs more parallel work than one group per filter tap.
    if (!patch.splitPlane && routes.groupPlane())
    {
        vkdnnMemory_t buffers[] = { x, w, y };
        uint32_t gx = routeFlags.backwardFilter ? params.fc * 3 : ((params.w + 15) / 16) * ((params.h + 15) / 16);
        uint32_t gy = routeFlags.backwardFilter ? params.k : params.n * params.k / 4;
        return dispatchBuffers(context, buffers, 3, groupPlaneSpirv, &params, sizeof(params), gx, gy, GROUP_PLANE_BASE);
    }
    return std::nullopt;
}

}    //namespace vkdnn::convolution
