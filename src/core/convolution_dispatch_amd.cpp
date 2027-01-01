#include "convolution_dispatch.h"
#include <cmath>
using namespace vkdnn;
vkdnnError_t tryAmdSpecialConvolutionRoutes(
    ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    // Fold groups into the batch while retaining a separate filter base per group.
    const bool groupedPoint = routeFlags.grouped && params.fc >= 16 && params.fc <= 32 && params.fc % 8 == 0
        && params.k / params.groups == 12 && params.n >= 16;
    // A short reduction fits in registers. Each lane reuses dY across eight input channels.
    if (routeFlags.backwardData
        && routes.matchesSquare(1, 1, 0)
        && (groupedPoint || (params.groups == 1 && (params.k == 16 || params.k == 24))) && params.c >= 16 && params.c % 8 == 0 && params.alpha == 1 && params.beta == 0
        && params.h == params.oh && params.w == params.ow && params.n && params.h && params.w && routes.workgroup(12288)
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256)
    {
        const uint64_t spatial = uint64_t(params.h) * params.w;
        const uint64_t panels = uint64_t(params.n) * (params.c / 8);
        if (((groupedPoint && spatial >= 2048) || spatial >= 16384) && spatial % 256 == 0 && spatial / 256 <= routes.limits.maxComputeWorkGroupCount[0]
            && panels <= routes.limits.maxComputeWorkGroupCount[1] && spatial <= (UINT32_MAX - params.cOffset) / params.n / params.c
            && spatial <= (UINT32_MAX - params.bOffset) / params.n / params.k && params.c <= (UINT32_MAX - params.aOffset) / params.k)
        {
            struct ShortPanel
            {
                uint32_t area, channels, outputs, groups, srcOffset, weightOffset, dstOffset;
                float alpha, beta;
            } panel{ uint32_t(spatial), params.fc, params.k / params.groups, params.groups, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionPointDxTransposeSpirv, &panel, sizeof(panel), uint32_t(spatial / 256), uint32_t(panels));
        }
    }
    // Pack complete channel panels across images so short tile rows do not waste a workgroup.
    const bool validGradient = !params.ph && !params.pw && params.c >= 64 && params.c <= 96 && params.k >= 64 && params.k <= 192
        && params.n >= 8 && params.w >= 12 && params.w <= 24 && params.h >= 16 && params.h <= 48;
    const bool wideGradient = params.ph == 1 && params.pw == 1 && params.c > 256 && params.c <= 512 && params.k >= 128 && params.k <= 256
        && params.n <= 4 && params.w >= 24 && params.w <= 64 && params.h >= 24 && params.h <= 64;
    if (routeFlags.backwardData && params.groups == 1
        && routeFlags.squareThree && routeFlags.unitStride && params.dh == 1 && params.dw == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0
        && params.c % 32 == 0 && params.k % 32 == 0 && (validGradient || wideGradient))
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }

    if (routeFlags.dense && routeFlags.backwardFilter
        && params.alpha == 1 && params.beta == 0 && routes.matchesSquare(3, 2, 1) && params.c >= 256 && params.k >= 256 && params.c % 64 == 0 && params.k % 64 == 0
        && params.n && params.h && params.w && params.oh && params.ow && params.n <= 128 && params.oh <= 128 && params.ow <= 128
        && uint64_t(params.n) * params.oh * params.ow >= 512 && uint64_t(params.n) * params.oh * params.ow <= 2048
        && params.count <= UINT32_MAX - params.cOffset && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        auto status = convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }

    // F(2x2, 3x3) keeps four filters and a single spatial tile in registers.
    if (routeFlags.forward
        && params.nan == CONV_ALGO_DIRECT && routeFlags.dense && routeFlags.unitStride && params.alpha == 1 && params.beta == 0
        && routeFlags.squareThree && params.ph == 1 && params.pw == 1
        && params.c >= 16 && params.c <= 48 && params.k >= 4 && params.k <= 16 && params.k % 4 == 0
        && params.oh == params.h && params.ow == params.w && params.h >= 32 && params.w >= 32 && params.h % 2 == 0 && params.w % 2 == 0
        && uint64_t(params.h) * params.w >= 4096 && routes.workgroup(0)
        && uint64_t(params.n) * (params.k / 4) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 9 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 511) / 512;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionNarrowWinogradSpirv, &params, sizeof(params), uint32_t(tiles), params.n * (params.k / 4));
        }
    }
    if (routeFlags.backwardData && routeFlags.dense && routeFlags.unitStride
        && params.kh == 1 && params.kw == 3 && !params.ph && !params.pw && params.alpha == 1 && params.beta == 0
        && params.c >= 16 && params.c <= 32 && params.c % 8 == 0 && params.k >= 32 && params.k <= 64 && params.n >= 16
        && params.w >= 4 && params.w % 4 == 0 && params.h && params.ow == params.w - 2 && params.oh == params.h && routes.workgroup(0)
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.k * params.h <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && params.k * params.c * 3 <= UINT32_MAX - params.aOffset)
    {
        const uint32_t tiles = (params.h * params.w - 1) / 512 + 1;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), tiles, params.n * (params.c / 8));
        }
    }

    auto dispatchPointPlane = [&]()
    {
        static constexpr uint32_t point32[] =
#include "point_plane_vector_spv.inc"
            ;
        static constexpr uint32_t point64[] =
#include "point_plane_vector_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary pointPlane[] = { point32, point64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, pointPlane, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * ((params.k + 63) / 64));
    };
    // Multiple images fill the 128-pixel vector grid even on short planes.
    if (routeFlags.forward && params.groups == 1
        && params.fc == params.c && params.dh == 1 && params.dw == 1 && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.mode == VKDNN_CROSS_CORRELATION
        && routes.matchesSquare(1, 1, 0)
        && params.n >= 4 && params.n <= 128 && params.c >= 128 && params.c <= 256 && params.k >= 128 && params.k <= 256
        && (params.c | params.k) % 64 == 0 && (params.aOffset | params.cOffset) % 4 == 0 && x != y && w != y
        && params.h && params.w && params.h == params.oh && params.w == params.ow && routes.workgroup(6272))
    {
        const auto area = uint64_t(params.h) * params.w;
        if (area % 4 == 0 && area <= 16384 && area * params.n >= 8192
            && area * params.n * params.c <= UINT32_MAX - params.aOffset && area * params.n * params.k <= UINT32_MAX - params.cOffset
            && params.c * params.k <= UINT32_MAX - params.bOffset && (area + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
            && params.n * (params.k / 64) <= routes.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchPointPlane();
        }
    }
    // Aligned stride-two depthwise gradients write complete pairs of rows.
    if (routeFlags.backwardData && routeFlags.panelEligible && routes.workgroup(16896)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && routes.matchesSquare(1, 2, 0) && params.n && params.k && params.oh && params.ow
        && params.h % 2 == 0 && params.w % 4 == 0 && params.h / 2 == params.oh && params.w / 2 == params.ow
        && params.alpha == 1 && params.beta == 0 && params.cOffset % 4 == 0 && params.k <= UINT32_MAX - params.aOffset
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.cOffset) / params.c / params.n)
    {
        const uint32_t gx = (params.oh * params.ow / 2 - 1) / 128 + 1;
        const uint32_t gy = params.n * params.c;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, POINT_VARIANT_DEPTHWISE_EXPAND_ROWS);
        }
    }

    const bool amdShortSpatialDwPatch = routeFlags.backwardFilter && params.groups == 1 && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1
        && params.h <= 2 && params.w <= 8 && params.c >= 4 * params.k && params.k >= 128 && params.n >= 32;
    if (amdShortSpatialDwPatch)
    {
        const auto status = convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routeFlags.backwardData
        && params.nan == CONV_ALGO_FORWARD_PANEL && params.groups == 1 && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1
        && params.c >= 32 && params.c <= 64 && params.k >= 128 && params.k <= 192
        && uint64_t(params.n) * params.h * params.w >= 16384)
    {
        const auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // A valid vertical filter walks contiguous output planes, including partial channel panels.
    if (routeFlags.panelEligible && routeFlags.unitStride && routes.workgroup(0)
        && routeFlags.forward && params.alpha == 1 && params.beta == 0
        && params.kw == 1 && params.kh >= 6 && params.kh <= 11 && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && params.ow == params.w && params.n && params.groups && params.fc >= 16 && params.fc <= 64
        && params.k / params.groups >= 16 && params.k / params.groups <= 96)
    {
        const uint64_t sites = uint64_t(params.ow) * params.oh;
        const uint64_t panels = uint64_t(params.n) * params.groups * ((params.k / params.groups + 7) / 8);
        if (sites >= 4 && (sites + 511) / 512 <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1]
            && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.n / params.c
            && uint64_t(params.k) * params.fc * params.kh <= UINT32_MAX - params.bOffset
            && sites <= (UINT32_MAX - params.cOffset) / params.n / params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t((sites + 511) / 512), uint32_t(panels));
        }
    }
    // Accumulate each sampled site in registers when enough sites can fill the GPU.
    if (routeFlags.panelEligible && routes.workgroup(0) && routeFlags.forward
        && params.groups == 1 && params.kh == 1 && (params.kw == 1 || (params.kw <= 11 && params.k <= 16)) && routeFlags.strideTwo && !params.ph && !params.pw && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.alpha == 1 && params.beta == 0
        && params.c >= 8 && params.c <= 64 && params.k >= 8 && params.k <= 32 && uint64_t(params.n) * params.oh * params.ow >= 1024
        && params.n <= routes.limits.maxComputeWorkGroupCount[1] && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.n / params.c
        && params.c * params.k * params.kw <= UINT32_MAX - params.bOffset && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.cOffset) / params.n / params.k)
    {
        const uint32_t tiles = (params.oh * params.ow + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), tiles, params.n);
        }
    }
    // Each gradient contributes to four stride phases. Share the weights across four images.
    const uint64_t phaseArea = uint64_t(params.h) * params.w;
    const bool shortPhasePlane = params.groups == 1 && params.c >= 96 && params.c <= 160 && params.c % 4 == 0 && params.k >= 48 && params.k <= 80
        && params.h % 2 == 0 && params.w % 2 == 0 && phaseArea >= 256 && phaseArea <= 512;
    const bool shortPhaseReduction = params.groups && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 40
        && phaseArea >= 128 && phaseArea <= 8192;
    const bool squarePhase = params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && (shortPhasePlane || shortPhaseReduction);
    const bool validPhase = params.kh == 5 && params.kw == 5 && !params.ph && !params.pw && params.groups == 1
        && params.c >= 16 && params.c <= 32 && params.k >= 32 && params.k <= 64 && phaseArea >= 1024 && phaseArea <= 4096;
    const bool tallPhase = params.kh == 9 && params.kw == 4 && params.ph == 4 && params.pw == 1 && params.groups == 1
        && params.c >= 64 && params.c <= 128 && params.k >= 16 && params.k <= 48 && phaseArea >= 512 && phaseArea <= 2048;
    if (routeFlags.backwardData && (squarePhase || tallPhase || validPhase)
        && params.n >= 32 && params.n <= 128 && params.n % 4 == 0 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && routeFlags.strideTwo
        && params.dh == 1 && params.dw == 1 && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t sites = (params.n / 4) * ((params.h + 1) / 2) * ((params.w + 1) / 2);
        const uint32_t channelTile = 3;
        const uint32_t panels = params.groups * ((params.fc + channelTile - 1) / channelTile);
        if ((sites + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (sites + 127) / 128, panels);
        }
    }
    // Reuse each vertical sample across eight adjacent output channels.
    const bool groupedTriplet = params.kh == 3 && routeFlags.grouped && params.fc >= 8 && params.fc <= 32 && params.fc % 8 == 0
        && params.k / params.groups >= 8 && params.k / params.groups <= 16 && (params.k / params.groups) % 8 == 0
        && (routeFlags.forward || routeFlags.backwardData);
    const bool verticalFive = params.kh == 5 && params.groups == 1 && routeFlags.forward
        && params.fc >= 16 && params.fc <= 48 && params.k >= 8 && params.k <= 48 && params.k % 8 == 0;
    if (routeFlags.panelEligible && routeFlags.unitStride && routes.workgroup(0)
        && (groupedTriplet || verticalFive) && params.kw == 1 && params.ph == params.kh / 2 && !params.pw && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.w % 4 == 0 && params.h == params.oh && params.w == params.ow
        && params.alpha == 1 && params.beta == 0 && uint64_t(params.n) * (std::max(params.c, params.k) / 8) <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = routeFlags.backwardData;
        const uint32_t in = dx ? params.k : params.c;
        const uint32_t out = dx ? params.c : params.k;
        const uint32_t srcOffset = dx ? params.bOffset : params.aOffset;
        const uint32_t filterOffset = dx ? params.aOffset : params.bOffset;
        const uint64_t area = uint64_t(params.h) * params.w;
        if (area <= (UINT32_MAX - srcOffset) / params.n / in && area <= (UINT32_MAX - params.cOffset) / params.n / out
            && uint64_t(params.k) * params.fc * params.kh <= UINT32_MAX - filterOffset && (area + 511) / 512 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t((area + 511) / 512), params.n * (out / 8));
        }
    }
    // Four adjacent sites share filter loads on aligned, long reductions.
    const bool vectorGradient = params.k > 48 && params.k <= 96 && params.c >= 48 && params.w % 8 == 0
        && (params.bOffset | params.cOffset) % 4 == 0 && uint64_t(params.h) * params.w >= 16384;
    const uint32_t gradientSites = vectorGradient ? 512 : 128;
    if (params.groups == 1 && params.dh == 1 && params.dw == 1 && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && routes.workgroup(0)
        && routeFlags.backwardData && params.alpha == 1 && params.beta == 0
        && routes.matchesSquare(3, 2, 1)
        && params.c >= 24 && params.c <= 96 && params.c % 8 == 0 && params.k >= 16
        && (vectorGradient || (params.k <= 48 && ((params.k <= 32 && uint64_t(params.n) * params.h * params.w >= 65536) || (params.c <= 32 && uint64_t(params.h) * params.w >= 16384))))
        && params.n && params.w && params.h && params.w % 2 == 0 && params.h % 2 == 0 && params.ow == params.w / 2 && params.oh == params.h / 2
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.c) * params.k * 9 <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && (params.oh * params.ow - 1) / gradientSites < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.oh * params.ow - 1) / gradientSites + 1, params.n * (params.c / 8));
    }
    const bool pairedColumns = routes.amdPairedColumns();
    // A 16-site strip reuses the odd input columns for both outer taps.
    if (routeFlags.dense && routeFlags.backwardFilter
        && params.alpha == 1 && params.beta == 0 && routeFlags.strideTwo && params.kh == 1 && params.kw == 3 && !params.ph && params.pw == 1
        && params.c >= 128 && params.c % 32 == 0 && params.k >= 256 && params.k % 64 == 0 && params.w && params.w % 32 == 0
        && !((params.aOffset | params.bOffset) % 4) && params.n >= 8 && params.n <= 128 && params.h && params.ow && params.oh
        && uint64_t(params.n) * params.oh * params.ow >= 2048 && uint64_t(params.n) * params.oh * params.ow <= 16384
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.count <= UINT32_MAX - params.cOffset && routes.workgroup(8192))
    {
        constexpr uint32_t slices = 12;
        const auto bytes = uint64_t(params.count) * slices * sizeof(float);
        const auto& limits = routes.limits;
        if (bytes <= limits.maxStorageBufferRange && bytes <= 256ull * 1024 * 1024 && params.c / 32 <= limits.maxComputeWorkGroupCount[0]
            && params.k / 64 <= limits.maxComputeWorkGroupCount[1] / slices && params.count / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.groups = slices;
                vkdnnMemory_t io[] = { x, w, scratch };
                auto status = dispatchBuffers(context, io, 3, convolutionDwHorizontalStripSpirv, &stage, sizeof(stage), params.c / 32, params.k / 64 * slices);
                if (status != vkdnnSuccess) { return status; }
                stage = params;
                stage.mode = slices;
                stage.fc = 0;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    // With two filter rows and vertical stride two, each dX row uses just one dY row.
    const bool horizontalStrip = params.kh == 2 && params.kw >= 6 && params.kw <= 12 && !params.ph
        && params.pw < params.kw && params.fc >= 4 && params.fc <= 8 && params.k >= 8 && params.k <= 48;
    const bool verticalStrip = params.kh >= 8 && params.kh <= 10 && params.kh % 2 == 0 && params.kw == 2
        && params.ph == params.kh / 2 - 1 && !params.pw && params.fc >= 32 && params.fc <= 42 && params.k >= 32 && params.k <= 96;
    if (routeFlags.backwardData
        && params.nan == CONV_ALGO_DX_GATHER && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION
        && params.alpha == 1 && params.beta == 0 && params.groups == 1 && params.dh == 1 && params.dw == 1
        && params.sh == 2 && params.sw == 1 && (horizontalStrip || verticalStrip)
        && params.n >= 16 && params.h && params.w && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t span = horizontalStrip ? 4 : 2;
        const uint64_t sites = uint64_t(params.n) * ((params.h + 1) / 2) * ((params.w + span - 1) / span);
        const uint64_t gx = ((sites + 127) / 128) * 2;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxNarrowPairSpirv, &params, sizeof(params), uint32_t(gx), (params.fc + 13) / 14);
        }
    }
    const bool shortSquarePair = routeFlags.strideTwo && params.kh == params.kw && params.groups
        && ((params.kh == 7 && routeFlags.grouped && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 24)
            || (params.kh == 4 && params.groups == 1 && params.c >= 32 && params.c <= 96 && params.k >= 32 && params.k <= 96))
        && params.ph == (params.kh - 1) / 2 && params.pw == params.ph && phaseArea >= 256 && phaseArea <= 4096;
    if (routeFlags.backwardData
        && (shortSquarePair || params.nan == CONV_ALGO_DX_GATHER || (routeFlags.grouped && params.nan == CONV_ALGO_GATHER)) && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION
        && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1
        && params.n >= 16 && params.n % 2 == 0 && params.groups && std::max(params.sh, params.sw) == 2
        && (shortSquarePair || (params.fc >= 12 && params.fc <= 128 && params.k / params.groups >= 12 && params.k / params.groups <= 128))
        && params.h && params.w && params.ph <= UINT32_MAX - params.h && params.pw <= UINT32_MAX - params.w && params.oh && params.ow && routes.workgroup(0))
    {
        const uint32_t shortSide = std::min(params.kh, params.kw), longSide = std::max(params.kh, params.kw);
        const bool strip = params.groups == 1 && ((params.kh > params.kw && params.sh == 2) || (params.kw > params.kh && params.sw == 2)) && shortSide <= 2 && longSide >= 7 && longSide <= 11 && uint64_t(params.h) * params.w >= 256;
        const bool grouped = routeFlags.grouped && shortSide >= 5 && longSide <= 7;
        const bool asymmetric = std::min(params.sh, params.sw) == 1 && (strip || grouped);
        const bool square = grouped && routeFlags.strideTwo && shortSide == 5 && longSide == 5 && params.fc % 16 == 0 && params.k / params.groups <= 32;
        // Pair images across stride phases for large filters with a short reduction.
        const bool pairedPhases = params.groups == 1 && routeFlags.strideTwo && shortSide >= 4
            && longSide >= 8 && longSide <= 9 && params.k <= 48 && params.ph < params.kh && params.pw < params.kw;
        if ((shortSquarePair || pairedPhases || pairedColumns || (params.fc <= 64 && (asymmetric || square)))
            && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
            && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
        {
            const uint64_t sites = uint64_t((params.h - 1) / params.sh + 1) * ((params.w - 1) / params.sw + 1);
            const uint64_t pairsPerGrid = params.n / 2;
            const uint64_t gx = ((sites * pairsPerGrid + 127) / 128) * params.sh * params.sw;
            // Match the reduced register panel in convolution_dx_phase_pair.
            const uint32_t block = phasePairChannels(params);
            const uint64_t gy = uint64_t(params.groups) * ((params.fc + block - 1) / block);
            if (gx <= UINT32_MAX / 128 && gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
            {
                vkdnnMemory_t io[] = { x, w, y };
                return dispatchBuffers(context, io, 3, convolutionDxPhasePairSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
            }
        }
    }
    // For a single input channel, compute all four stride phases in one lane.
    if (routeFlags.backwardData
        && routeFlags.dense && params.alpha == 1 && params.beta == 0 && params.c == 1 && params.groups == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.dh == 1 && params.dw == 1 && context->preserveFloat32
        && routes.matchesSquare(3, 2, 1)
        && params.k >= 16 && params.k <= 96 && params.h % 2 == 0 && params.w % 2 == 0 && params.n && params.h && params.w
        && uint64_t(params.oh) * params.ow >= 4096 && routes.workgroup(0)
        && uint64_t(params.n) * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && params.k * 9 <= UINT32_MAX - params.aOffset && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.n <= routes.limits.maxComputeWorkGroupCount[1] && (params.oh * params.ow - 1) / 128 < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.oh * params.ow - 1) / 128 + 1, params.n);
    }
    // Two horizontal residues share the same transformed input. Each occupies half a 32-filter panel.
    // A complete filter panel fits in registers for RGB or narrow valid stride-two convolutions.
    const bool rgbBand = params.c == 3 && params.k >= 32 && params.k <= 64 && params.k % 16 == 0
        && params.kh == params.kw && (params.kh == 3 || params.kh == 7) && params.ph == params.kh / 2 && params.pw == params.ph
        && uint64_t(params.oh) * params.ow >= 16384;
    const bool validBand = params.c >= 12 && params.c <= 20 && params.k == 8 && params.kh == 7 && params.kw == 5 && !params.ph && !params.pw
        && params.n >= 16 && uint64_t(params.oh) * params.ow >= 1024;
    if (routeFlags.forward
        && params.groups == 1 && routeFlags.strideTwo && (rgbBand || validBand)
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.n && params.w && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        const auto tiles = (params.ow * params.oh - 1) / 64 + 1;
        const auto panels = params.n * ((params.k + 15) / 16);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionStrideBandSpirv, &params, sizeof(params), tiles, panels);
        }
    }
    // A single full channel panel can reuse each coefficient across four images.
    if (routeFlags.backwardData
        && params.nan == CONV_ALGO_GATHER && routeFlags.dense && params.alpha == 1 && params.beta == 0
        && !pairedColumns && params.c == 16 && params.k >= 24 && params.k <= 48 && params.n >= 32 && params.n % 4 == 0
        && routeFlags.strideTwo && params.kh == params.kw && params.kh == 11
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.h && params.w && params.oh && params.ow
        && routes.workgroup(0) && uint64_t(params.h) * params.w >= 2048
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint64_t sites = uint64_t((params.h + 1) / 2) * ((params.w + 1) / 2) * (params.n / 4);
        const uint64_t gx = ((sites + 127) / 128) * 4;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), uint32_t(gx), 1);
        }
    }
    // One workgroup covers a single stride parity, 16 local channels and an 8x8 gradient tile.
    const auto& latticeLimits = routes.limits;
    const bool accumulateLattice = params.beta == 1 && params.groups == 1 && params.fc <= 16
        && params.k >= 8 && params.k <= 64 && params.n >= 16 && x != y && w != y;
    if (routeFlags.backwardData && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && (params.beta == 0 || accumulateLattice) && routeFlags.strideTwo && params.dh == 1 && params.dw == 1
        && params.kh >= 5 && params.kw >= 5 && params.kh <= 12 && params.kw <= 12
        && (params.kh * params.kw >= 49 || (params.kh * params.kw >= 30 && params.fc < 32 && params.groups && params.k / params.groups >= 4))
        && params.ph < params.kh && params.pw < params.kw && params.fc >= 4 && params.groups && params.n
        && params.h && params.w && params.oh && params.ow && params.k
        && latticeLimits.maxComputeWorkGroupSize[0] >= 64 && latticeLimits.maxComputeWorkGroupInvocations >= 64
        && latticeLimits.maxComputeSharedMemorySize >= 2980 && params.count <= UINT32_MAX - params.cOffset
        && uint64_t(params.k) * params.fc <= (UINT32_MAX - params.aOffset) / params.kh / params.kw
        && uint64_t(params.n) * params.k <= (UINT32_MAX - params.bOffset) / params.oh / params.ow
        && x->size <= latticeLimits.maxStorageBufferRange && w->size <= latticeLimits.maxStorageBufferRange && y->size <= latticeLimits.maxStorageBufferRange)
    {
        const uint64_t gx = ((uint64_t(params.h) + 15) / 16) * ((uint64_t(params.w) + 15) / 16) * 4;
        const uint64_t gy = ((uint64_t(params.fc) + 15) / 16) * params.groups * params.n;
        if (gx <= latticeLimits.maxComputeWorkGroupCount[0] && gy <= latticeLimits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t lattice32[] =
#include "convolution_dx_lattice_spv.inc"
                ;
            static constexpr uint32_t lattice64[] =
#include "convolution_dx_lattice_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary lattice[] = { lattice32, lattice64 };
            vkdnnMemory_t io[] = { x, w, y };
            const auto status = dispatchBuffers(context, io, 3, lattice, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
            return status;
        }
    }
    return vkdnnErrorNotSupported;
}

static std::optional<vkdnnError_t> tryAmdFilterRows(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    // Keep the padded plane resident across all output columns. Stride two
    // benefits on narrow planes where a row needs at most four windows.
    const bool validRows = routes.matchesSquare(5, 1, 0) && params.ow <= 12;
    const bool paddedRows = params.sh == 2 && params.sw == 2 && params.kh == params.kw && (params.kh == 5 || params.kh == 7)
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.w <= 8 && params.h <= 16;
    // A fifth filter per wave avoids a second mostly empty 32-filter panel.
    const bool pairedStripe = params.groups == 1 && params.k > 32 && params.k <= 40 && routes.matchesSquare(5, 2, 2) && params.oh % 2 == 0
        && params.n >= 32 && params.fc >= 16 && params.fc <= 48 && params.h >= 24 && params.h <= 64
        && params.w >= 24 && params.w <= 48 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256 && routes.limits.maxComputeSharedMemorySize >= 18432;
    // A small padded plane can be reused across all gradient rows without reloading the halo.
    const bool smallPlane = params.groups == 1 && params.n >= 32 && params.k >= 8 && params.k <= 40 && params.kh == params.kw
        && params.kh >= 7 && params.kh <= 11 && params.kh % 2 == 1 && params.sh == 2 && params.sw == 2
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.h <= 24 && params.w <= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 32768;
    // A single output panel can mask missing filters while keeping all waves active.
    const bool tailWave = smallPlane && context->waveRowShuffleSupported && params.fc >= 48 && params.w > 8
        && params.k > 16 && params.k <= 32 && params.kh == 9;
    const bool planeStripe = smallPlane && !tailWave;
    // With at most four output channels, both input planes and all gradient rows fit in 32 KiB.
    const bool narrowStripe = params.groups == 1 && params.n >= 8 && params.k >= 2 && params.k <= 4
        && routes.matchesSquare(11, 2, 5)
        && params.h <= 48 && params.w <= 28 && routes.limits.maxComputeSharedMemorySize >= 32768
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool wideStripe = params.groups == 1 && params.n >= 8 && params.k >= 8 && params.k <= 32
        && routes.matchesSquare(7, 2, 3)
        && params.oh % 2 == 0 && params.h >= 20 && params.w > 16 && params.w <= 64 && routes.limits.maxComputeSharedMemorySize >= 32768
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool mixedStripe = params.groups == 1 && params.k >= 16 && params.k <= 40
        && params.kh >= 5 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11
        && (params.kh != params.kw || params.kh % 2 == 0) && params.sh == 2 && params.sw == 2
        && params.ph == (params.kh - 1) / 2 && params.pw == (params.kw - 1) / 2 && params.w <= 48 && params.h <= 48
        // Each workgroup covers floor(32 / kh) input channels and one or more images.
        && uint64_t(params.n) * ((uint64_t(params.fc) + 32 / params.kh - 1) / (32 / params.kh)) >= 32
        && routes.limits.maxComputeSharedMemorySize >= 32768 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool horizontalStride = params.groups == 1 && params.fc >= 48 && params.k >= 64 && params.k <= 128
        && params.kh >= 4 && params.kh <= 6 && params.kw >= 7 && params.kw <= 9 && params.sh == 1 && params.sw == 2
        && params.ph == (params.kh - 1) / 2 && params.pw == (params.kw - 1) / 2 && params.w <= 48 && params.h <= 48
        && routes.limits.maxComputeSharedMemorySize >= 32768 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    // Five waves share the input band across one short output panel.
    const bool fiveWaveRows = pairedStripe && context->waveRowShuffleSupported && params.n >= 96
        && params.fc <= 32 && routes.limits.maxComputeWorkGroupInvocations >= 320
        && routes.limits.maxComputeWorkGroupSize[0] >= 320 && routes.limits.maxComputeSharedMemorySize >= 32768;
    const bool stripeRows = (pairedStripe && !fiveWaveRows) || planeStripe || narrowStripe || wideStripe || mixedStripe || horizontalStride;
    // Each wave caches at most 64 gradients. Taller planes reuse the same input tile storage.
    const bool unitWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 16
        && ((params.fc >= 64 && params.k >= 32 && params.k % 16 == 0) || (params.fc >= 32 && params.fc < 64 && params.k >= 64 && params.k <= 96))
        && routes.matchesSquare(7, 1, 3) && params.w >= 9 && params.w <= 16 && params.h <= 16;
    const bool strideWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 32 && params.fc >= 48
        && params.k >= 64 && params.k % 32 == 0 && params.sh == 2 && params.sw == 2 && params.kh == params.kw
        && (params.kh == 5 || params.kh == 7) && params.ph == params.kh / 2 && params.pw == params.kw / 2
        && params.w >= 6 && params.w <= 16 && params.h <= 32 && params.ow <= 8 && params.oh <= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 20160;
    // One 16-filter panel per group keeps short grouped reductions independent.
    // A padded 3x3 plane fits one subgroup. Two waves cover one complete filter group.
    const bool shortGroupRows = params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1
        && params.groups > 1 && params.k / params.groups == 16 && params.h <= 8 && params.w <= 8 && params.fc <= 32;
    const bool groupWaveRows = context->waveRowShuffleSupported && params.groups > 1 && params.k % params.groups == 0
        && params.k / params.groups >= 8 && params.k / params.groups <= 16 && params.fc >= 16
        && routeFlags.unitStride && (shortGroupRows || (params.kh == 9 && params.kw == 9 && params.ph == 4 && params.pw == 4 && params.h <= 16 && params.w > 8 && params.w <= 16));
    const bool squareWaveRows = context->waveRowShuffleSupported && params.groups == 1 && routes.matchesSquare(11, 1, 5) && params.n <= 16 && params.fc >= 16 && params.fc <= 32 && params.k >= 32 && params.k <= 64
        && params.h >= 12 && params.h <= 20 && params.w >= 20 && params.w <= 28 && routes.limits.maxComputeSharedMemorySize >= 5 * (30 * 39 + 31) * sizeof(float);
    const bool tallWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 16 && params.fc <= 32
        && params.k >= 64 && params.sh == 1 && params.sw == 2 && params.kh == 11 && params.kw >= 5 && params.kw <= 9
        && params.ph == 5 && params.kw == 2 * params.pw + 1 && params.h <= 24 && params.w >= 10 && params.w <= 24
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 5 * (34 * 33 + 31) * sizeof(float);
    // Seven waves cover up to 56 filters. Stage the entire padded plane once per input channel.
    const bool longRows = context->waveRowShuffleSupported && params.groups == 1 && params.kh == 10 && params.kw == 2
        && params.sh == 2 && params.sw == 1 && params.ph == 4 && !params.pw && params.k <= 56 && params.n >= 16
        && params.w >= 16 && params.w <= 24 && params.h >= 16 && params.h <= 36 && params.k >= 48
        && routes.limits.maxComputeWorkGroupInvocations >= 448 && routes.limits.maxComputeWorkGroupSize[0] >= 448
        && routes.limits.maxComputeSharedMemorySize >= 6 * (44 * 25 + 31) * sizeof(float);
    // A short rectangular filter fits one gradient plane in a wave.
    const bool rectangularRows = context->waveRowShuffleSupported && routeFlags.unitStride && params.groups == 1
        && params.kh == 5 && params.kw == 3 && params.ph == 2 && params.pw == 1 && params.h <= 8 && params.w <= 8
        && params.c >= 64 && params.k >= 128 && params.k % 32 == 0 && params.n >= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool wideWaveRows = rectangularRows || longRows || fiveWaveRows || unitWaveRows || strideWaveRows || tailWave || groupWaveRows || tallWaveRows || squareWaveRows;
    const bool wholePlane = (validRows || paddedRows) && params.groups && params.k / params.groups % 32 == 0
        && uint64_t(params.oh) * params.ow <= 64;
    if (routes.panel() && (wholePlane || stripeRows || wideWaveRows) && params.mode == VKDNN_CROSS_CORRELATION
        && params.dh == 1 && params.dw == 1 && params.groups && params.fc >= 8
        && params.c / params.groups == params.fc && params.n >= 8 && params.n <= 512
        && params.oh && params.ow
        && params.k && params.count && params.alpha != 0 && routes.workgroup(17408)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.count <= UINT32_MAX - params.cOffset && (params.count - 1) / 64 < routes.limits.maxComputeWorkGroupCount[0])
    {
        // A subgroup owns eight filters. Each lane supplies one spatial gradient.
        const bool denseWaveRows = validRows && params.groups == 1 && params.fc >= 128 && params.n >= 32 && params.k % 32 == 0 && params.h <= 8 && params.w <= 16 && routes.limits.maxComputeSharedMemorySize >= 12 * 8 * 17 * sizeof(float);
        const bool validWaveRows = validRows && params.groups > 1 && params.k / params.groups == 32 && params.fc >= 48 && params.n >= 32 && params.h <= 20 && params.w <= 12 && routes.limits.maxComputeSharedMemorySize >= 12 * 20 * 13 * sizeof(float);
        const bool waveRows = (denseWaveRows || validWaveRows || paddedRows) && !stripeRows && context->waveRowShuffleSupported;
        const auto channelBlock = ((waveRows || wideWaveRows) ? 64 : 32) / params.kh;
        const auto blocks = (params.fc + channelBlock - 1) / channelBlock;
        auto panels = stripeRows ? 1u : params.k / 32;
        if (waveRows) { panels = params.k / 16; }
        if (horizontalStride) { panels = (params.k + 31) / 32; }
        auto target = paddedRows && !stripeRows ? 512u : 1024u;
        // Large 5x5 panels benefit from another batch split. Keep short reductions on the smaller grid.
        if (waveRows && params.kh == 5 && blocks * panels >= 128 && params.n >= 32) { target = 704u; }
        if (wideWaveRows)
        {
            const auto threads = wideRowThreads(params, routes.limits);
            panels = (params.k + threads / 8 - 1) / (threads / 8);
            target = threads == 512 ? 256u : 512u;
            if (unitWaveRows) { target = 768u; }
            if (groupWaveRows) { panels = params.groups; }
        }
        if (planeStripe) { target = 384u; }
        auto maxParts = stripeRows ? 64u : 32u;
        if (fiveWaveRows || longRows) { maxParts = 128u; }
        if (tallWaveRows || squareWaveRows)
        {
            maxParts = 64u;
            target = 768u;
        }
        const auto parts = std::min({ params.n, maxParts, 1 + (target - 1) / (blocks * panels) });
        const auto bytes = uint64_t(parts) * params.count * sizeof(float);
        if (blocks <= routes.limits.maxComputeWorkGroupCount[0] && parts * panels <= routes.limits.maxComputeWorkGroupCount[1]
            && bytes <= routes.limits.maxStorageBufferRange && bytes <= 256ull * 1024 * 1024)
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.groups = parts;
                vkdnnMemory_t io[] = { x, w, scratch };
                const auto* shader = stripeRows ? convolutionDwStripeSpirv : convolutionDwSlidingRowsSpirv;
                if (waveRows) { shader = convolutionDwWaveRowsSpirv; }
                if (wideWaveRows) { shader = convolutionDwWaveRowsWideSpirv; }
                auto status = dispatchBuffers(context, io, 3, shader, &stage, sizeof(stage), blocks, parts * panels);
                if (status != vkdnnSuccess) { return status; }
                stage = params;
                stage.fc = 0;
                stage.mode = parts;
                vkdnnMemory_t reduce[] = { scratch, scratch, y };
                return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    // A tap reduction avoids padding both channel axes to a dense matrix tile.
    const bool depthwiseFilter = params.fc == 1 && params.c == params.groups && params.k == params.c && params.kh * params.kw >= 9;
    const bool smallGroupFilter = params.groups >= 32 && params.fc && params.fc <= 8 && params.k >= params.groups
        && params.k / params.groups <= 5 && params.n >= 4 && params.kh * params.kw >= 7
        && uint64_t(params.n) * params.oh * params.ow <= 65536;
    if (routes.panel()
        && (depthwiseFilter || smallGroupFilter)
        && params.mode == VKDNN_CROSS_CORRELATION && params.dh == 1 && params.dw == 1
        && params.c && params.n && params.n <= 128 && uint64_t(params.oh) * params.ow >= 64)
    {
        const auto& limits = context->properties.limits;
        if (params.count <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 4096
            && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
            && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
            && params.count <= UINT32_MAX - params.cOffset && x->size <= limits.maxStorageBufferRange
            && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            // Split batches on small grids to keep the GPU occupied while bounding merge traffic.
            const bool filterRow = params.kh == 3 && params.kw == 3;
            const bool fullFilter = depthwiseFilter && filterRow && params.sh == 2 && params.sw == 2 && context->depthwiseFilterSubgroupSupported;
            const auto* kernel = fullFilter ? convolutionDwDepthwise3Spirv : convolutionDwStride2DepthwiseSpirv;
            auto blocks = filterRow ? params.count / 3 : params.count;
            if (fullFilter) { blocks = params.c; }
            const bool largeDepthwise = fullFilter && params.n >= 32 && params.oh * params.ow >= 512 && params.c >= 64;
            const auto parts = largeDepthwise ? 4u : std::min({ params.n, 32u, (2048u + blocks - 1) / blocks });
            if (parts > 1 && uint64_t(parts) * params.count * sizeof(float) <= limits.maxStorageBufferRange)
            {
                const auto bytes = size_t(parts) * params.count * sizeof(float);
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                auto& scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t buffers[] = { x, w, scratch };
                    if (auto error = dispatchBuffers(context, buffers, 3, kernel, &params, sizeof(params), blocks, parts); error != vkdnnSuccess) { return error; }
                    auto stage = params;
                    stage.fc = 0;
                    stage.mode = parts;
                    vkdnnMemory_t reduce[] = { scratch, scratch, y };
                    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                }
            }
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, kernel, &params, sizeof(params), blocks, 1);
        }
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> tryAmdSpatialRoutes(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, bool narrowPlane)
{
    const uint64_t phaseArea = uint64_t(params.h) * params.w;
    // Reuse four adjacent samples across two output rows. For short reductions
    // this avoids the transform and its rounding error on large feature maps.
    const bool slidingDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.c >= 8 && params.c <= 48
        && params.k >= 8 && params.k <= 32 && (phaseArea >= 16384 || (params.n >= 16 && phaseArea >= 1024))
        && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow
        && params.h % 2 == 0 && params.w % 4 == 0;
    // Small valid images and single-image wide filters are cheaper on the existing patch path.
    const bool slidingForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 3 && params.k >= 16
        && params.kh == params.kw && params.ph == params.pw && params.ph <= params.kh / 2 && params.oh && params.ow
        && params.h >= params.oh && params.w >= params.ow
        && (phaseArea >= 768 || (phaseArea >= 384 && params.n >= 32 && params.c <= 16 && params.ph))
        && (params.ph || params.n >= 2)
        && ((params.kh == 3 && params.c <= 32 && params.k <= 64)
            || (params.kh >= 4 && params.kh <= 5 && params.c <= 8 && params.k <= 128 && phaseArea >= 2048 && params.n >= 2 && phaseArea * params.n >= 16384));
    if ((slidingDx || slidingForward) && routeFlags.dense && routeFlags.unitStride && x != y && w != y
        && params.alpha == 1 && params.beta == 0 && params.n && routes.workgroup(0))
    {
        const uint32_t outputs = slidingDx ? params.c : params.k;
        const uint32_t depth = slidingDx ? params.k : params.c;
        const uint64_t tiles = ((uint64_t(params.ow) + 3) / 4) * ((uint64_t(params.oh) + 1) / 2);
        const uint64_t gx = (tiles + 127) / 128;
        const uint64_t gy = uint64_t(params.n) * ((outputs + 3) / 4);
        const auto inputOffset = slidingDx ? params.bOffset : params.aOffset;
        const auto weightOffset = slidingDx ? params.aOffset : params.bOffset;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1]
            && phaseArea <= (UINT32_MAX - inputOffset) / depth / params.n && phaseArea <= (UINT32_MAX - params.cOffset) / outputs / params.n
            && depth * outputs * params.kh * params.kw <= UINT32_MAX - weightOffset)
        {
            auto stage = params;
            stage.aOffset = weightOffset;
            stage.bOffset = inputOffset;
            vkdnnMemory_t io[] = { slidingDx ? x : w, slidingDx ? w : x, y };
            return dispatchBuffers(context, io, 3, convolutionSlidingRowsSpirv, &stage, sizeof(stage), uint32_t(gx), uint32_t(gy));
        }
    }
    // Horizontal subsampling shares eleven samples across three columns and six filters.
    // Vertical subsampling keeps the contiguous four-column, eight-filter layout.
    // The Y grid repeats the batch for each input-channel partition.
    auto splitForwardChannels = [&](const vkdnn::ShaderBinary* kernel, uint64_t tiles, uint64_t panels, uint32_t parts) -> vkdnnError_t
    {
        const uint64_t bytes = uint64_t(params.count) * parts * sizeof(float);
        if (!params.count || !tiles || tiles > routes.limits.maxComputeWorkGroupCount[0] || panels * parts > routes.limits.maxComputeWorkGroupCount[1]
            || bytes > routes.limits.maxStorageBufferRange || (params.count - 1) / 64 >= routes.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
        auto scratch = context->convolutionPartial;
        if (!scratch || scratch->size < bytes) { return vkdnnErrorNotSupported; }
        auto stage = params;
        stage.cOffset = 0;
        vkdnnMemory_t partial[] = { x, w, scratch };
        auto status = dispatchBuffers(context, partial, 3, kernel, &stage, sizeof(stage), uint32_t(tiles), uint32_t(panels * parts));
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        stage.fc = 0;
        stage.mode = parts;
        vkdnnMemory_t merge[] = { scratch, scratch, y };
        return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
    };
    const bool deepBand = routeFlags.unitStride && params.c >= 128 && params.c <= 256 && params.k >= 96 && params.k <= 160
        && params.k % 8 == 0 && params.w % 4 == 0 && params.n >= 2 && params.n <= 4 && uint64_t(params.h) * params.w >= 2048 && uint64_t(params.h) * params.w <= 4096;
    const bool horizontalStep = params.sh == 1 && params.sw == 2 && params.c >= 8 && params.c <= 24
        && params.k <= 120 && params.k % 6 == 0 && params.ow % 3 == 0;
    const bool verticalStep = params.nan == CONV_ALGO_DIRECT && params.sh == 2 && params.sw == 1 && params.c >= 24 && params.c <= 48
        && params.k <= 96 && params.k % 8 == 0 && params.ow == params.w && params.w % 4 == 0;
    const uint32_t filterBlock = horizontalStep ? 6 : 8;
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && routeFlags.dense && params.alpha == 1 && params.beta == 0 && (horizontalStep || verticalStep || deepBand)
        && params.kh == 1 && params.kw == 7 && !params.ph && params.pw == 3
        && (deepBand || params.n >= 16) && params.k >= 48 && params.w >= 32 && params.oh >= 24 && routes.workgroup(0)
        && uint64_t(params.n) * (params.k / filterBlock) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint32_t sites = 128 * (horizontalStep ? 3 : 4);
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + sites - 1) / sites;
        if (deepBand)
        {
            auto status = splitForwardChannels(convolutionHorizontalVectorSpirv, tiles, params.n * (params.k / filterBlock), 8);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        else if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t(tiles), params.n * (params.k / filterBlock));
        }
    }
    // Short reductions can keep an entire sliding row in registers.
    const bool smallStrideFilter = params.sh == 2 && params.sw == 2 && params.kh == params.kw
        && ((params.kh == 3 && params.groups > 1 && !params.ph && !params.pw) || (params.kh == 5 && params.ph == 2 && params.pw == 2));
    const bool largeUnitFilter = routeFlags.unitStride && params.kh >= 7 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.groups == 1;
    if (params.op == uint32_t(ConvolutionOperation::Forward) && context->preserveFloat32
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0 && (smallStrideFilter || largeUnitFilter)
        && params.fc >= 8 && params.fc <= 24 && params.groups && params.k / params.groups >= 16 && params.k / params.groups <= 48
        && (params.k / params.groups) % 8 == 0 && params.n >= 8 && params.dh == 1 && params.dw == 1 && params.h && params.w && params.oh && params.ow >= 12
        && uint64_t(params.oh) * params.ow >= 256 && routes.workgroup(0) && params.k / 8 <= routes.limits.maxComputeWorkGroupCount[0]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.n) * params.oh * ((params.ow + 3) / 4) + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / 8, uint32_t(tiles));
        }
    }
    // Complete four-column strips reuse overlapping samples. Pair images for other narrow planes.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0
        && routes.matchesSquare(5, 1, 0) && params.dh == 1 && params.dw == 1
        && params.groups && params.k && params.n >= 8 && params.fc >= 8 && params.fc <= 64 && params.h && params.w && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 25 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const auto filters = params.k / params.groups;
        const auto area = uint64_t(params.oh) * params.ow;
        const bool quad = params.ow % 4 == 0 && filters % 8 == 0;
        const bool pair = params.ow % 4 != 0 && params.nan == CONV_ALGO_DIRECT && params.groups > 1 && params.n >= 32 && params.n % 2 == 0
            && uint64_t(params.n) * params.groups >= 256 && params.fc >= 48 && filters >= 16 && filters <= 48 && filters % 16 == 0 && area >= 32 && area <= 64;
        const uint32_t sitesPerLane = quad ? 4 : 2;
        const uint32_t panel = quad ? 8 : 16;
        const uint64_t tiles = (uint64_t(params.n) * area / sitesPerLane + 127) / 128;
        if ((quad || pair) && params.k / panel <= routes.limits.maxComputeWorkGroupCount[0] && tiles <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / panel, uint32_t(tiles));
        }
    }
    // Pair images to reuse the same filter across both spatial planes.
    // Limit inactive lanes on small planes and retain other algorithm candidates.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routeFlags.dense && params.alpha == 1 && params.beta == 0
        && routes.matchesSquare(5, 2, 2)
        && params.n >= 32 && params.n % 2 == 0 && params.c >= 32 && params.c <= 64 && params.k >= 80 && params.k <= 128 && params.k % 16 == 0
        && params.w && params.h && uint64_t(params.oh) * params.ow >= 112 && uint64_t(params.oh) * params.ow <= 128
        && routes.workgroup(0) && params.n / 2 <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 25 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / 16, params.n / 2);
    }
    // Reuse one filter panel across two images on large, shallow planes.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routeFlags.dense && params.alpha == 1 && params.beta == 0
        && params.kh == 6 && params.sh == 2 && params.ph == 2 && params.pw == 2
        && ((params.kw == 5 && params.sw == 1) || (params.kw == 6 && params.sw == 2))
        && params.n >= 16 && params.n % 2 == 0 && params.c >= 3 && params.c <= 8 && params.k >= 48 && params.k <= 64
        && params.h && params.w && uint64_t(params.oh) * params.ow >= 1536 && routes.workgroup(0)
        && uint64_t(params.n / 2) * ((params.k + 15) / 16) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionShallowPairSpirv, &params, sizeof(params), uint32_t(tiles), params.n / 2 * ((params.k + 15) / 16));
        }
    }
    const bool pairedColumns = routes.amdPairedColumns();
    // A lane owns all four stride residues and reuses the gradient across one small filter group.
    if (params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.groups > 1 && params.fc >= 8 && params.fc <= 16 && params.k / params.groups >= 16 && params.k / params.groups <= 32
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0 && context->preserveFloat32
        && routes.matchesSquare(3, 2, 0) && params.dh == 1 && params.dw == 1
        && params.n && params.oh && params.ow && params.h % 2 == 0 && params.w % 2 == 0 && routes.workgroup(0)
        && uint64_t(params.h) * params.w >= 1024 && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.k) * params.fc * 9 <= UINT32_MAX - params.aOffset && (params.h * params.w - 1) / 512 < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.h * params.w - 1) / 512 + 1, params.n * params.groups);
    }
    // On small planes a deep dX reduction needs multiple channel slices.
    const bool shortImageDx = params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.nan == CONV_ALGO_DX_GATHER && params.groups == 1 && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.k >= 256 && params.k <= 512 && params.c >= 128 && params.c <= 256 && params.n >= 8 && params.n <= 32 && uint64_t(params.h) * params.w <= 256 && params.alpha == 1 && params.beta == 0;
    const bool splitImageDx = shortImageDx && params.k > 256;
    if (shortImageDx && !splitImageDx)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // The entire horizontal footprint fits in one cooperative load. Leave
    // wider channel reductions to the existing panel candidates.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routeFlags.dense && params.alpha == 1 && params.beta == 0
        && params.kh == 1 && params.kw >= 5 && params.kw <= 9 && params.sh == 1 && params.sw == 2
        && !params.ph && params.pw == params.kw / 2 && params.n >= 8 && params.h >= 16 && params.oh == params.h
        && params.ow >= 40 && params.ow <= 48 && params.w && params.fc >= 8 && params.fc <= 16
        && params.k >= 96 && params.k <= 112 && routes.workgroup(128 * sizeof(float))
        && params.oh <= routes.limits.maxComputeWorkGroupCount[0] && params.n <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionHorizontalRowSpirv, &params, sizeof(params), params.oh, params.n);
    }
    // Two output rows share one input patch. Horizontal stride two nearly
    // doubles the footprint, so keep that case on the existing candidates.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routeFlags.dense && params.alpha == 1 && params.beta == 0
        && params.kh == 6 && params.kw >= 5 && params.kw <= 6 && params.sh == 2 && params.sw == 1
        && params.ph <= 3 && params.pw <= 3 && params.n >= 8 && params.fc >= 3 && params.fc <= 6
        && params.k >= 56 && params.k <= 64 && params.ow >= 80 && params.ow <= 96 && params.oh >= 32
        && params.h && params.w && routes.workgroup(16384)
        && params.n <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = ((uint64_t(params.oh) + 1) / 2) * ((params.ow + 47) / 48);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionShallowPatchSpirv, &params, sizeof(params), uint32_t(tiles), params.n);
        }
    }
    // Two small images from the same group share a single filter panel.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.panel() && params.alpha == 1 && params.beta == 0
        && params.groups > 1 && params.fc >= 4 && params.fc <= 8 && params.k / params.groups >= 8 && params.k / params.groups <= 12
        && routes.matchesSquare(5, 2, 2) && params.dh == 1 && params.dw == 1 && params.oh == 4 && params.ow >= 7 && params.ow <= 8
        && params.n >= 16 && params.h && params.w && routes.workgroup(4096)
        && params.groups <= routes.limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 2 < routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionGroupPairSpirv, &params, sizeof(params), params.groups, (params.n - 1) / 2 + 1);
    }
    // The complete group fits in one register panel. Lanes share the input
    // patch and read the same coefficient for each output channel.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.panel() && params.alpha == 1 && params.beta == 0
        && params.groups > 1 && params.fc >= 8 && params.fc <= 16 && params.k / params.groups >= 20 && params.k / params.groups <= 24
        && params.kh == params.kw && params.sh == params.sw && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && ((params.kh == 5 && params.sh == 1) || (params.kh == 3 && params.sh == 2))
        && params.n >= 16 && params.h && params.w && params.oh >= 16 && params.ow >= 10 && routes.workgroup(2048)
        // Require at least three quarters of the 12-column lanes to carry useful work.
        && params.ow >= 9 * ((uint64_t(params.ow) + 11) / 12)
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = ((uint64_t(params.oh) + 4) / 5) * ((uint64_t(params.ow) + 11) / 12);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionGroupPatchSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups);
        }
    }
    if (routeFlags.backwardFilter)
    {
        if (auto status = tryAmdFilterRows(context, x, w, y, params, routes, routeFlags)) { return *status; }
    }
    // Keep dedicated 3x3 and square stride-two kernels. Project overlapping patches with enough channel reuse.
    // Rectangular stride phases need fewer channels per tile to amortize partial filter blocks.
    const bool rectangularWindow = params.groups && params.fc > 8 && params.fc <= 16
        && params.k / params.groups >= 6 && params.k / params.groups <= 16
        && params.kh != params.kw && (params.kh & 1u) && (params.kw & 1u)
        && std::min(params.kh, params.kw) >= 3 && std::max(params.kh, params.kw) <= 9
        && uint64_t(params.n) * params.h * params.w >= 32768;
    const bool wideFilterWindow = params.groups == 1 && params.fc >= 32 && params.fc <= 64 && params.k >= 3 && params.k <= 8
        && params.kh == 11 && params.kw == 11 && params.ph == 5 && params.pw == 5
        && params.n >= 8 && uint64_t(params.n) * params.h * params.w >= 16384;
    // Short stride-two reductions fit a single 16-channel panel per group.
    const bool narrowGroupGradient = params.groups > 1 && params.fc >= 12 && params.fc <= 16 && params.k / params.groups == 8 && params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && params.n >= 16 && params.w >= 96 && params.w <= 128 && params.h >= 32 && params.h <= 64;
    const bool shortWindow = params.groups && params.fc >= 12 && params.fc <= 16 && params.kh == params.kw
        && (params.kh == 3 || params.kh == 5) && params.k / params.groups >= 16 && params.k / params.groups <= 24
        && params.n >= 16 && params.w >= 48 && params.w <= 96 && params.h >= 32 && params.h <= 96;
    const bool fewChannelWindow = params.op == uint32_t(ConvolutionOperation::BackwardData)
        && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && (rectangularWindow || wideFilterWindow || shortWindow || narrowGroupGradient)
        && params.sh == 2 && params.sw == 2 && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1;
    // Reuse each gradient across adjacent channels when the per-group reduction is short.
    if (routes.panel() && !fewChannelWindow && routes.workgroup(16896)
        && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups && params.fc > 8 && params.fc % 2 == 0 && params.kh * params.kw >= 9
        && params.k && params.k / params.groups <= 4 && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.dh == 1 && params.dw == 1 && params.n && params.c && params.w && params.ow && params.h && params.oh
        && uint64_t(params.n) * params.c / 2 <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset)
    {
        const uint32_t tiles = (params.h * params.w - 1) / 128 + 1;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles, params.n * (params.c / 2), POINT_VARIANT_GROUPED_INPUT_GRADIENT);
        }
    }
    // Pack images to fill the last transform tile on short rows.
    const bool packedForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 16 && params.c <= 48
        && params.k >= 32 && params.k <= 48 && params.k >= params.c && params.c % 16 == 0 && params.k % 16 == 0;
    const bool packedGradient = params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.c >= 48 && params.c <= 128 && params.c % 16 == 0 && params.k >= 48 && params.k <= 64 && params.k % 16 == 0;
    if ((packedForward || packedGradient) && params.groups == 1 && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.n >= 32 && uint64_t(params.h) * params.w >= 256 && uint64_t(params.h) * params.w <= 8192
        && params.alpha == 1 && params.beta == 0)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Split dX and sampled forward filters into subfilters before the shared inverse transform.
    const bool pairDx = params.op == uint32_t(ConvolutionOperation::BackwardData);
    const bool phaseDx = pairDx && params.sh == 2 && params.sw == 2 && params.groups == 1 && params.dh == 1 && params.dw == 1
        && params.kh >= 3 && params.kw >= 3 && (params.kh * params.kw >= 25 || (params.kh == 5 && params.kw == 3 && params.c >= 24 && params.c <= 48 && params.k >= 24 && params.k <= 48 && params.n <= 8)) && params.c >= 14 && params.c <= 256 && params.k >= 20 && params.k <= 128
        && (params.ph || params.pw) && (params.kh * params.kw >= 49 || uint64_t(params.h) * params.w >= 1024)
        && uint64_t(params.n) * params.h * params.w >= 4096;
    // Use sampled pairs on aligned valid 3x3 filters with a deep channel reduction.
    const bool validSamples = params.groups == 1 && params.kh == 3 && params.kw == 3 && !params.ph && !params.pw && params.n >= 32 && params.c >= 64 && params.c <= 96 && params.k >= 96 && params.k <= 128 && params.c % 32 == 0 && params.k % 32 == 0 && uint64_t(params.oh) * params.ow >= 192 && uint64_t(params.oh) * params.ow <= 256;
    const bool alignedSamples = params.kh == 3 && params.kw == 3 && !params.ph && !params.pw
        && params.groups == 1 && params.c >= 64 && params.c <= 128 && params.k >= 64 && params.k <= 128
        && params.c % 32 == 0 && params.k % 32 == 0 && params.n <= 8 && uint64_t(params.oh) * params.ow >= 1024;
    // Interleave stride phases for short output panels and wide rectangular filters.
    const bool shortSamples = params.groups == 1 && params.n >= 16 && params.c >= 16 && params.c <= 32
        && params.k >= 12 && params.k <= 16 && params.kh == params.kw && params.kh >= 7 && params.kh <= 9;
    const bool evenSamples = params.groups == 1 && params.n <= 4 && params.c >= 24 && params.c <= 64
        && params.k >= 96 && params.k <= 160 && params.kh == 4 && params.kw == 6;
    // Deep stride-two reductions benefit from independent channel slices even
    // when the input plane is too small for the usual sampled grid.
    const uint64_t sampledSites = uint64_t(params.n) * params.oh * params.ow;
    const bool deepSamples = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.sh == 2 && params.sw == 2 && params.n >= 4 && sampledSites >= 512 && sampledSites <= 8192
        && ((params.kh == 3 && params.kw == 3 && params.c >= 256 && params.k >= 256)
            || (params.c >= 80 && params.c <= 128 && params.k >= 64 && params.k <= 256
                && params.kh >= 5 && params.kw >= 5 && (params.kh != params.kw || (params.k <= 96 && params.c > params.k))));
    // Four interleaved 3x3 subfilters cover a stride-two 5x5 window.
    const bool interleaved = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2
        && params.c >= 32 && params.c <= 128 && params.k >= 48 && params.k <= 256
        && (params.c | params.k) % 8 == 0 && uint64_t(params.n) * params.h * params.w >= 4096;
    // Narrow input channels leave room to transform two rows of six taps.
    const bool shortSeven = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.sh == 2 && params.sw == 2 && params.kh == 7 && params.kw == 7 && params.c >= 64 && params.c <= 128
        && params.k >= 64 && params.k <= 128 && params.n >= 32 && uint64_t(params.h) * params.w <= 256;
    const bool shallowPhases = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups > 1
        && params.sh == 2 && params.sw == 2 && params.kh >= 8 && params.kw >= 4 && params.kw < params.kh
        && params.fc <= 4 && params.k / params.groups >= 16 && params.k / params.groups <= 32 && sampledSites >= 8192;
    const uint32_t transformSlices = routes.amdForwardTransformSlices();
    const bool spatialTriplets = transformSlices && routeFlags.unitStride;
    const bool widePhases = (transformSlices && !spatialTriplets) || shallowPhases || shortSeven || (params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.sh == 2 && params.sw == 2 && params.kh >= 10 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11 && params.c >= 8 && params.c <= 16 && (params.k == 32 || (params.k >= 64 && params.k <= 192)) && sampledSites >= 1024);
    const bool phaseForward = widePhases || interleaved || deepSamples || (params.op == uint32_t(ConvolutionOperation::Forward) && params.sh == 2 && params.sw == 2 && params.kh >= 3 && params.kw >= 3 && params.c >= 4 && params.c <= 128 && (params.k >= 24 || shortSamples) && params.k <= 192 && (params.n >= 8 || params.k >= 32) && (validSamples || alignedSamples || params.kh * params.kw > 9 || (params.n >= 32 && params.k <= 32)) && uint64_t(params.n) * params.h * params.w >= 4096);
    // Combine short output planes so a workgroup can span image boundaries.
    // Use a half-width filter panel for short groups with enough channels
    // to amortize the transform. The two panels together occupy 32 KiB.
    const bool slimGroups = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups > 1 && routeFlags.unitStride
        && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 16
        && params.n >= 8 && params.kh == params.kw && params.kh >= 7 && params.kh <= 11
        && params.h <= 24 && params.w <= 24 && uint64_t(params.n) * params.h * params.w >= 512
        && routes.limits.maxComputeSharedMemorySize >= 32768;
    // Interleave the four sampling phases of stride-two filters and keep
    // up to 36 outputs per group in a single transformed filter panel.
    // One 36-filter panel replaces two partially occupied 32-filter panels.
    // Interleaved filters use 32 channels per panel, including the tail.
    const bool extendedSample = !widePhases && !interleaved && phaseForward && params.groups == 1 && params.k > 32 && params.k <= 36
        && params.c >= 12 && params.c <= 128 && params.kh >= 5 && params.kw >= 4 && params.n >= 16 && uint64_t(params.h) * params.w <= 4096;
    const bool sampledGroups = extendedSample || (phaseForward && params.groups > 1 && params.n >= 16 && params.fc >= 6 && params.fc <= 12 && params.k / params.groups >= 28 && params.k / params.groups <= 36 && params.kh == params.kw && params.kh >= 7);
    const bool shallowGroupPairs = params.op == uint32_t(ConvolutionOperation::Forward) && routeFlags.unitStride && params.groups > 1 && params.kh == 5 && params.kw == 8 && !params.ph && !params.pw && params.n >= 16 && params.fc >= 4 && params.fc <= 8 && params.k / params.groups >= 32 && params.k / params.groups <= 48 && uint64_t(params.oh) * params.ow >= 768 && uint64_t(params.oh) * params.ow <= 1536;
    // For valid 3x3 dX the groups already supply independent workgroups.
    // One transform per tile can write the inverse transform directly.
    const bool groupedValidDx = pairDx && params.groups > 1 && routes.matchesSquare(3, 1, 0)
        && params.fc >= 32 && params.k / params.groups >= 32 && params.n >= 8
        && uint64_t(params.h) * params.w <= 512;
    const bool groupedPairs = shallowPhases || groupedValidDx || shallowGroupPairs || sampledGroups || slimGroups || (params.groups > 1 && routeFlags.unitStride && params.fc >= 6 && params.k / params.groups >= 8 && params.kh * params.kw >= 16 && uint64_t(params.n) * params.h * params.w >= 512 && (pairDx ? params.fc >= 20 : params.k / params.groups >= 20) && (params.kh * params.kw >= 36 || uint64_t(params.h) * params.w >= 1024));
    // Valid filters can use paired Winograd tiles even when a small batch
    // leaves too few output sites for the general selection threshold.
    const uint64_t validSites = uint64_t(params.n) * params.oh * params.ow;
    // Short padded planes with a deep reduction need more independent
    // workgroups. The last depth panel is zero-filled by the transform.
    const bool paddedPairs = routeFlags.dense && routeFlags.unitStride && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.kh == params.kw && params.kh >= 6 && params.kh <= 11 && params.ph == (params.kh - 1) / 2 && params.pw == params.ph
        && params.c >= 24 && params.c <= 112 && params.k >= 32 && params.k <= 96
        && params.c * ((params.kh + 1) / 2) * ((params.kw + 1) / 2) >= 640
        && uint64_t(params.n) * ((params.oh + 2) / 3) * ((params.ow + 2) / 3) * ((params.k + 31) / 32) <= 3072;
    // A single packed grid amortizes the filter transform on shallow input planes.
    const bool shallowPairs = routeFlags.dense && routeFlags.unitStride && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.c <= 3 && params.kh == 11 && params.kw == 11 && params.k >= 48 && params.k <= 96
        && params.n >= 4 && validSites >= 32768;
    const bool widePairs = params.kh == 5 && params.kw >= 9 && params.kw <= 11 && params.c >= 32 && params.k >= 96;
    const bool validPairs = routeFlags.dense && routeFlags.unitStride && !params.ph && !params.pw
        && params.n <= 4 && params.c >= 8 && params.c <= 112 && params.k >= 80 && params.k <= 192
        && (widePairs || (params.kh >= 6 && params.kh <= 8 && (params.kw == params.kh || (params.kw == 3 && params.c <= 48))))
        && validSites >= 2048 && validSites <= 8192 && params.op == uint32_t(ConvolutionOperation::Forward);
    // F(2,3) needs fewer subfilters on short rectangles, even with a partial edge tile.
    const bool rectangularGradient = pairDx && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2
        && params.n <= 4 && params.c >= 96 && params.c <= 128 && params.k >= 80 && params.k <= 128 && validSites >= 4096;
    const bool shortForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 5 && params.ph == 2
        && ((params.kw == 3 && params.pw == 1 && params.c >= 96 && params.c <= 160 && params.k >= 128 && params.k <= 256
                && params.h <= 8 && params.w <= 8 && params.n >= 16)
            || (params.kw == 5 && params.pw == 2 && params.c >= 24 && params.c <= 40 && params.k >= 48 && params.k <= 64
                && params.n >= 32 && uint64_t(params.h) * params.w >= 192 && uint64_t(params.h) * params.w <= 320));
    // A valid 3x5 window needs only two transformed 3x3 blocks.
    const bool validRectangle = !pairDx && params.kh == 3 && params.kw == 5 && !params.ph && !params.pw
        && params.c >= 32 && params.c <= 96 && params.k >= 32 && params.k <= 128 && params.n >= 8;
    const bool rectangularTiles = routeFlags.unitStride && params.groups == 1 && (validRectangle || rectangularGradient || shortForward || (validPairs && widePairs));
    const bool groupedTriplets = groupedPairs && routeFlags.unitStride && params.kh == params.kw && params.ph == params.kh / 2 && params.pw == params.ph
        && ((pairDx && params.kh == 9 && params.n >= 4 && params.n <= 16 && params.fc <= 32 && params.k / params.groups <= 16 && params.h <= 16 && params.w <= 16)
            || (!pairDx && params.kh == 7 && params.n <= 4 && params.fc >= 64 && params.fc <= 128 && params.k / params.groups >= 32 && params.k / params.groups <= 64 && validSites >= 1024 && validSites <= 4096));
    const bool deepGroupGradient = groupedPairs && pairDx && routes.matchesSquare(7, 1, 3) && params.n <= 4 && params.fc >= 64 && params.fc <= 128 && params.k / params.groups >= 32 && params.k / params.groups <= 64 && validSites >= 1024 && validSites <= 4096;
    const bool horizontalTriplets = params.op == uint32_t(ConvolutionOperation::Forward) && routeFlags.unitStride && params.groups == 1 && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2 && params.n <= 4 && params.c >= 96 && params.c <= 128 && params.k >= 80 && params.k <= 128 && validSites >= 4096 && validSites <= 8192;
    // F(2,3) reduces filter panels for large windows. Avoid the extra output
    // tiles on long planes and the merge overhead on tiny valid outputs.
    const auto shortSide = std::min(params.kh, params.kw);
    const auto longSide = std::max(params.kh, params.kw);
    const bool largeWindowForward = params.op == uint32_t(ConvolutionOperation::Forward)
        && params.c >= 16 && params.k >= 12 && validSites >= 1024 && validSites <= 32768
        && ((shortSide >= 6 && longSide >= 7 && longSide <= 10 && params.c <= 112 && params.k <= 144
                && (params.k <= 32 || (!params.ph && !params.pw && params.c >= 32)))
            || (shortSide >= 3 && shortSide <= 5 && longSide >= 7 && longSide <= 9 && params.c <= 64 && params.k <= 128));
    const bool paddedWindowGradient = pairDx && params.kh == params.kw && params.kh >= 6 && params.kh <= 9
        && params.ph && params.pw && params.c >= 24 && params.c <= 112 && params.k >= 12 && params.k <= 48;
    const bool windowTriplets = routeFlags.unitStride && params.groups == 1 && (largeWindowForward || paddedWindowGradient);
    // Split deep centered filters across the batch when a small spatial
    // grid would otherwise leave most compute units idle.
    // A large grid can write complete 3x3 results without a second dispatch.
    const bool singlePass = routeFlags.dense && routeFlags.unitStride && params.kh == 3 && params.kw == 3
        && ((pairDx && params.ph == 1 && params.pw == 1 && params.c >= 32 && params.c <= 64
                && params.k >= 16 && params.k <= 32 && uint64_t(params.h) * params.w >= 16384)
            || (!pairDx && params.n >= 16 && params.c % 32 == 0 && params.k % 32 == 0
                && params.c >= 64 && params.c <= 128 && params.k >= 64 && params.k <= 128
                && uint64_t(params.h) * params.w >= 256 && uint64_t(params.h) * params.w <= 1024
                && ((params.c > params.k && params.ph == 1 && params.pw == 1) || (params.c < params.k && !params.ph && !params.pw))));
    // Split long channel reductions across a small batch of 3x3 images.
    const bool largeReduction = routeFlags.dense && routeFlags.unitStride && !pairDx && params.kh == 3 && params.kw == 3
        && params.ph == 1 && params.pw == 1 && params.c >= 384 && params.k >= 128 && params.n <= 4;
    const bool deepPlane = (splitImageDx || routeFlags.dense) && routes.matchesSquare(3, 1, 1) && params.n >= 8 && uint64_t(params.h) * params.w <= 256
        && std::min(params.c, params.k) >= 128 && std::max(params.c, params.k) > 256;
    // A 9x9 filter decomposes into complete 3x3 blocks without padded taps.
    const bool compactTriplets = slimGroups && params.kh == 9 && params.ph == 4 && params.pw == 4 && params.fc % 8 == 0;
    // Four 3x3 subfilters keep full channel panels for medium depth groups.
    const bool balancedGroups = groupedPairs && routes.matchesSquare(5, 1, 2) && params.fc % 8 == 0 && params.fc >= 24 && params.fc <= 32
        && params.k / params.groups >= 24 && params.k / params.groups <= 32 && (params.k / params.groups) % 8 == 0;
    const bool triplets = spatialTriplets || largeReduction || singlePass || balancedGroups || compactTriplets || groupedValidDx || deepPlane || windowTriplets || horizontalTriplets || deepGroupGradient || groupedTriplets || rectangularTiles || (routeFlags.dense && routeFlags.unitStride && params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 5 && params.kw == 5 && !params.ph && !params.pw && params.oh % 2 == 0 && params.ow % 2 == 0 && params.n >= 8 && params.c >= 64 && params.c <= 192 && params.k >= 32 && params.k <= 96 && validSites >= 2048 && validSites <= 18432);
    // Split the reduction when small batches or short planes leave too few output tiles.
    const bool shortPlaneGradient = params.kh == 5 && params.kw == 5 && params.c >= 24 && params.c <= 48
        && params.k >= 48 && params.k <= 80 && params.n >= 32 && params.ph == 2 && params.pw == 2
        && uint64_t(params.h) * params.w >= 192 && uint64_t(params.h) * params.w <= 384;
    const bool smallBatchGradient = params.kh == 6 && params.kw == 6 && params.c >= 64 && params.c <= 128
        && params.k >= 32 && params.k <= 48 && params.n <= 2 && params.ph == 2 && params.pw == 2
        && uint64_t(params.h) * params.w >= 2048 && uint64_t(params.h) * params.w <= 4096;
    const bool splitGradient = pairDx && routeFlags.unitStride && params.groups == 1 && (shortPlaneGradient || smallBatchGradient);
    const bool splitValid = !pairDx && params.groups == 1 && routes.matchesSquare(10, 1, 0) && params.c >= 16 && params.c <= 32 && params.k >= 64 && params.k <= 96
        && params.n <= 4 && validSites >= 1024 && validSites <= 4096;
    const bool splitGroupGradient = groupedPairs && pairDx && params.kh == 9 && params.kw == 9 && params.n >= 4 && params.n <= 16
        && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 16
        && params.h <= 16 && params.w <= 16;
    // Two spatial panels amortize the long reduction for dense valid 2x2 filters.
    const bool splitTwoByTwo = !pairDx && params.groups == 1 && routes.matchesSquare(2, 1, 0)
        && params.n >= 2 && params.n <= 4 && params.c >= 256 && params.c % 8 == 0 && params.k >= 128 && validSites >= 4096 && validSites <= 8192;
    const bool packedPlane = splitTwoByTwo || splitValid || splitGradient || shallowPairs || triplets || paddedPairs || validPairs || groupedPairs || (routeFlags.unitStride && params.n >= 4 && params.kh * params.kw > 9 && params.c >= 4 && params.c <= 256 && params.k >= 12 && params.k <= 256 && uint64_t(params.h) * params.w < 512 && uint64_t(params.n) * params.h * params.w >= 2048);
    // Small batches with a single output panel per group can share transformed
    // filters across the spatial tiles without splitting the channel reduction.
    const bool compactGroupedForward = groupedPairs && params.nan == CONV_ALGO_DIRECT && params.n <= 4
        && params.fc >= 8 && params.fc <= 32 && params.k / params.groups <= 32
        && params.kh == params.kw && params.kh >= 5 && params.kh <= 10 && params.ph == (params.kh - 1) / 2 && params.pw == params.ph
        && uint64_t(params.h) * params.w >= 2048;
    // A shallow grid can amortize channel reduction across multiple workgroups.
    // Keep the sampled filter depth constant for aligned panels. Three slices
    // balance register use and output traffic on the larger spatial grids.
    const bool alignedGrid = params.c >= 32 && params.c <= 96 && params.k >= 64 && params.k <= 128
        && (params.c | params.k) % 32 == 0 && params.kh >= 3 && params.kh <= 5
        && ((!params.ph && !params.pw) || params.kh == 4) && sampledSites >= 4096 && sampledSites <= 16384;
    const bool shallowGrid = params.kh >= 9 && params.c >= 16 && params.c <= 24 && params.k == 32
        && params.n >= 16 && sampledSites >= 16384;
    const bool fixedSample = phaseForward && params.groups == 1 && params.kh == params.kw && (alignedGrid || shallowGrid);
    const bool splitSampled = widePhases || interleaved || fixedSample || deepSamples || (phaseForward && params.groups == 1 && params.kh == params.kw && params.kh % 2 == 1 && params.ph == params.kh / 2 && params.pw == params.ph && params.c >= 32 && params.c <= 112 && params.k <= 96 && ((params.kh == 5 && params.n == 1 && params.c % 8 == 0) || (params.kh >= 7 && params.n >= 16)) && uint64_t(params.n) * ((params.oh + 2) / 3) * ((params.ow + 2) / 3) * ((params.k + 31) / 32) <= 4096);
    if ((pairDx || (params.op == uint32_t(ConvolutionOperation::Forward) && (((validSamples || alignedSamples || shortSamples || evenSamples) && phaseForward) || splitValid || triplets || paddedPairs || splitSampled || sampledGroups || slimGroups || params.nan == CONV_ALGO_FORWARD_LOCAL || shallowGroupPairs || compactGroupedForward || (validPairs && params.nan == CONV_ALGO_DIRECT))))
        && (routes.panel() || splitImageDx) && (phaseForward || phaseDx || routeFlags.unitStride) && (params.groups == 1 || groupedPairs) && params.dh == 1 && params.dw == 1
        && params.kh >= 2 && params.kw >= 2 && params.kh <= 11 && params.kw <= 11 && (spatialTriplets || largeReduction || singlePass || groupedValidDx || deepPlane || phaseForward || params.kh * params.kw > 9 || (params.kh == 2 && params.kw == 2)) && (packedPlane || phaseForward || phaseDx || (uint64_t(params.n) * params.oh * params.ow >= 5500 && uint64_t(params.h) * params.w >= 160))
        && params.ph < params.kh && params.pw < params.kw && params.mode == VKDNN_CROSS_CORRELATION && params.n
        && params.alpha == 1 && params.beta == 0 && params.k >= 8 && (packedPlane || phaseForward || params.c >= 8) && params.k <= 512 && params.c <= 512 && (pairDx || groupedPairs || params.k >= 12)
        && params.h && params.w && params.oh && params.ow && params.h <= 65535 && params.w <= 65535
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 16384)
    {
        auto t = params;
        t.nan = WINOGRAD_WEIGHTS_FORWARD;
        if (pairDx)
        {
            std::swap(t.aOffset, t.bOffset);
            std::swap(t.c, t.k);
            std::swap(t.h, t.oh);
            std::swap(t.w, t.ow);
            t.ph = t.kh - 1 - t.ph;
            t.pw = t.kw - 1 - t.pw;
            t.nan = WINOGRAD_WEIGHTS_DX;
        }
        // Each group has independent weights. Keep its tiles together across images.
        t.c /= params.groups;
        t.k /= params.groups;
        t.fc = t.c;
        // Split dX into four disjoint spatial phases, each with dense gradient samples.
        const uint32_t step = phaseDx ? 2 : 1;
        t.groups = groupedPairs ? params.groups : step * step;
        // Pack both horizontal residues when a single residue occupies half a panel.
        const bool shortColumns = params.c >= 14 && params.c <= 16 && params.k >= 24 && params.k <= 48 && params.n >= 16
            && params.kh == 8 && params.kw == 8 && params.ph == 3 && params.pw == 3 && phaseArea >= 512 && phaseArea <= 4096;
        const bool mergeColumns = phaseDx && (pairedColumns || shortColumns);
        if (mergeColumns) { t.groups = step; }
        const bool columnTriplets = phaseDx && pairedColumns;
        const bool phaseTriplets = phaseDx && params.kh == 5 && params.kw == 5 && params.c >= 32 && params.c <= 96
            && params.k >= 32 && params.k <= 96 && uint64_t(params.h) * params.w >= 16384;
        if (widePhases)
        {
            // Each residue uses one subfilter per three taps on its axis.
            auto phaseBlocks = [](uint32_t extent)
            {
                return (extent + 5) / 6 + (extent + 4) / 6;
            };
            t.c *= phaseBlocks(t.kh) * phaseBlocks(t.kw);
        }
        else if (columnTriplets || phaseTriplets)
        {
            t.c *= ((t.kh + 5) / 6) * ((t.kw + 5) / 6);
        }
        else if (interleaved) { t.c *= 4; }
        else if (triplets) { t.c *= ((t.kh + 2) / 3) * ((t.kw + 2) / 3); }
        else if (phaseForward)
        {
            // Each output site consumes both even and odd input samples.
            auto pairsPerAxis = [](uint32_t extent)
            {
                return (extent + 3) / 4 + (extent + 2) / 4;
            };
            t.c *= pairsPerAxis(t.kh) * pairsPerAxis(t.kw);
        }
        else
        {
            t.c *= ((t.kh + 2 * step - 1) / (2 * step)) * ((t.kw + 2 * step - 1) / (2 * step));
        }
        uint32_t panelWidth = slimGroups && !compactTriplets ? 16 : 32;
        if (sampledGroups) { panelWidth = 36; }
        const uint32_t blocks = (t.k + panelWidth - 1) / panelWidth;
        const uint64_t pairs = uint64_t((t.c + 7) / 8) * 8 * blocks * panelWidth * t.groups;
        const uint32_t imagesPerGrid = (packedPlane || phaseDx || phaseForward) ? t.n : 1;
        const uint32_t tileSide = (phaseTriplets || widePhases || columnTriplets || interleaved || triplets) ? 2 * step : 3 * step;
        const uint32_t leadingColumn = mergeColumns && t.pw % 2 == 0 ? 1 : 0;
        const uint64_t tiles = (uint64_t((t.ow + leadingColumn + tileSide - 1) / tileSide) * ((t.oh + tileSide - 1) / tileSide) * imagesPerGrid + 31) / 32;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && uint64_t(blocks) * t.n * t.groups <= routes.limits.maxComputeWorkGroupCount[1]
            && pairs * 64 <= routes.limits.maxStorageBufferRange && pairs <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 256
            && uint64_t(t.n) * params.groups * t.fc * t.h <= (UINT32_MAX - t.aOffset) / t.w && uint64_t(t.n) * params.groups * t.k * t.oh <= (UINT32_MAX - t.cOffset) / t.ow
            && uint64_t(params.groups) * t.fc * t.k * t.kh * t.kw <= UINT32_MAX - t.bOffset)
        {
            // A small grid leaves compute units idle during long channel reductions.
            // Interleave channel slices and merge them after the inverse transform.
            const uint64_t outputs = uint64_t(t.n) * t.groups * t.k * t.oh * t.ow;
            uint32_t slices = paddedPairs ? 8 : 2;
            if (deepPlane && !pairDx) { slices = 4; }
            else if (deepGroupGradient) { slices = 3; }
            else if (triplets && !deepPlane) { slices = horizontalTriplets ? 6 : 4; }
            if (splitSampled)
            {
                slices = tiles * blocks <= 32 ? 12 : 8;
                if (params.kh == 5 || (params.kh == 7 && params.k > 64)) { slices = 4; }
            }
            if (validPairs && params.kw == 3 && params.kh == 7) { slices = 4; }
            // Tail channels are zero-filled in the sampled transform.
            const bool splitTail = (extendedSample && tiles * blocks <= 512) || (phaseForward && params.groups == 1 && params.kh == 5 && params.kw == 5 && params.c >= 64 && params.c <= 96 && params.k >= 64 && params.k <= 96 && params.c % 8 != 0 && tiles * blocks <= 512);
            if (splitTail || splitGradient || splitValid || splitGroupGradient) { slices = 4; }
            // A large tile grid already covers the device. Limit partial writes on short reductions.
            if (extendedSample && tiles >= 128 && params.c <= 32) { slices = 2; }
            if (groupedTriplets) { slices = 2; }
            if (compactTriplets || (shortForward && params.kw == 5) || (validPairs && widePairs)) { slices = 3; }
            const bool splitSampledValid = phaseForward && params.groups == 1 && !params.ph && !params.pw && params.kh == 5 && params.kw == 5 && params.n >= 16 && params.c >= 24 && params.c <= 40 && params.k >= 48 && params.k <= 64 && tiles * blocks <= 128;
            if (splitSampledValid) { slices = 4; }
            if (deepSamples) { slices = params.c <= 128 && params.c % 32 == 0 ? 8 : 6; }
            if (fixedSample) { slices = params.c >= 96 ? 4 : 3; }
            if (interleaved) { slices = params.c <= 48 ? 2 : 3; }
            if (widePhases) { slices = shortSeven ? 6 : 3; }
            if ((interleaved && params.c <= 48 && tiles * blocks >= 192) || (widePhases && tiles * blocks >= 192)) { slices = 1; }
            if (transformSlices) { slices = transformSlices; }
            const uint64_t splitBytes = pairs * 64 + outputs * slices * sizeof(float);
            const bool splitShortGrid = phaseForward && (shortSamples || evenSamples) && tiles * blocks <= 128;
            const bool splitGroups = !shallowPhases && !(validSamples && phaseForward) && slices > 1 && !singlePass && !balancedGroups && !groupedValidDx && (splitTwoByTwo || splitSampledValid || splitGroupGradient || splitValid || splitGradient || splitTail || splitShortGrid || triplets || paddedPairs || splitSampled || (groupedPairs && pairDx && t.c >= 640 && tiles * blocks * t.groups <= 96) || (validPairs && t.c >= 256 && (tiles * blocks * t.groups <= 192 || (params.kw == 3 && params.kh == 7))))
                && (triplets || paddedPairs || splitTail || splitValid || splitGradient || t.c % 8 == 0)
                && splitBytes <= routes.limits.maxStorageBufferRange && (outputs + 255) / 256 <= routes.limits.maxComputeWorkGroupCount[0]
                && blocks * t.groups * slices <= routes.limits.maxComputeWorkGroupCount[1];
            if (auto error = reservePartial(context, splitGroups ? splitBytes : pairs * 64); error != vkdnnSuccess) { return error; }
            static constexpr uint32_t pair32[] =
#include "narrow_pairs_spv.inc"
                ;
            static constexpr uint32_t pair64[] =
#include "narrow_pairs_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary paired[] = { pair32, pair64 };
            static constexpr uint32_t phase32[] =
#include "narrow_phase_spv.inc"
                ;
            static constexpr uint32_t phase64[] =
#include "narrow_phase_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phases[] = { phase32, phase64 };
            static constexpr uint32_t columns32[] =
#include "narrow_phase_columns_spv.inc"
                ;
            static constexpr uint32_t columns64[] =
#include "narrow_phase_columns_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary columnPhases[] = { columns32, columns64 };
            static constexpr uint32_t interleavedTiles32[] =
#include "narrow_interleaved_spv.inc"
                ;
            static constexpr uint32_t interleavedTiles64[] =
#include "narrow_interleaved_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary interleavedTiles[] = { interleavedTiles32, interleavedTiles64 };
            static constexpr uint32_t wideTiles32[] =
#include "narrow_wide_phases_spv.inc"
                ;
            static constexpr uint32_t wideTiles64[] =
#include "narrow_wide_phases_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary wideTiles[] = { wideTiles32, wideTiles64 };
            static constexpr uint32_t columnTiles32[] =
#include "narrow_column_triplets_spv.inc"
                ;
            static constexpr uint32_t columnTiles64[] =
#include "narrow_column_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary columnTiles[] = { columnTiles32, columnTiles64 };
            static constexpr uint32_t phaseTiles32[] =
#include "narrow_phase_triplets_spv.inc"
                ;
            static constexpr uint32_t phaseTiles64[] =
#include "narrow_phase_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phaseTiles[] = { phaseTiles32, phaseTiles64 };
            static constexpr uint32_t alignedTiles32[] =
#include "narrow_aligned_pairs_spv.inc"
                ;
            static constexpr uint32_t alignedTiles64[] =
#include "narrow_aligned_pairs_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary alignedTiles[] = { alignedTiles32, alignedTiles64 };
            static constexpr uint32_t sampled32[] =
#include "narrow_sampled_spv.inc"
                ;
            static constexpr uint32_t sampled64[] =
#include "narrow_sampled_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary sampled[] = { sampled32, sampled64 };
            static constexpr uint32_t packed32[] =
#include "narrow_packed_spv.inc"
                ;
            static constexpr uint32_t packed64[] =
#include "narrow_packed_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
            static constexpr uint32_t grouped32[] =
#include "narrow_grouped_spv.inc"
                ;
            static constexpr uint32_t grouped64[] =
#include "narrow_grouped_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary grouped[] = { grouped32, grouped64 };
            static constexpr uint32_t slimGrouped32[] =
#include "narrow_grouped_slim_spv.inc"
                ;
            static constexpr uint32_t slimGrouped64[] =
#include "narrow_grouped_slim_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary slimGrouped[] = { slimGrouped32, slimGrouped64 };
            static constexpr uint32_t sampledGrouped32[] =
#include "narrow_grouped_sampled_spv.inc"
                ;
            static constexpr uint32_t sampledGrouped64[] =
#include "narrow_grouped_sampled_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary sampledGrouped[] = { sampledGrouped32, sampledGrouped64 };
            static constexpr uint32_t tripletShader32[] =
#include "narrow_triplets_spv.inc"
                ;
            static constexpr uint32_t tripletShader64[] =
#include "narrow_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary tripletShader[] = { tripletShader32, tripletShader64 };
            const auto* shader = phaseDx ? phases : paired;
            if (mergeColumns) { shader = columnPhases; }
            if (phaseForward) { shader = sampled; }
            if (packedPlane) { shader = packed; }
            if (splitTwoByTwo || splitValid || splitGradient || groupedPairs || validPairs || paddedPairs) { shader = slimGroups ? slimGrouped : grouped; }
            if (sampledGroups) { shader = sampledGrouped; }
            if (triplets) { shader = tripletShader; }
            // Every lane loads and stores a complete horizontal pair. No partial images or channel panels.
            if (singlePass && !pairDx && params.ph == 1 && params.pw == 1 && (t.w | t.h | t.aOffset | t.cOffset) % 2 == 0
                && uint64_t(t.n) * t.h * t.w % 128 == 0)
            {
                shader = alignedTiles;
            }
            if (interleaved) { shader = interleavedTiles; }
            if (widePhases) { shader = wideTiles; }
            if (columnTriplets) { shader = columnTiles; }
            if (phaseTriplets) { shader = phaseTiles; }
            vkdnnMemory_t io[] = { pairDx ? w : x, pairDx ? x : w, y, context->convolutionPartial };
            const bool specializeFilter = largeReduction || phaseTriplets || (singlePass && params.ph == 1) || balancedGroups || groupedValidDx || deepGroupGradient || (deepPlane && pairDx) || (fixedSample && shader == sampled);
            // Specialize packed spatial indexing. Sampled forward tiles usually benefit
            // from the generic loop on strided inputs.
            const bool specializeGradient = pairDx && (params.sh == 1 || params.c <= 64 || params.k % 32 == 0)
                && (params.n > 1 || params.k <= 32) && (params.ph || params.kh == params.kw);
            const bool specializeForward = !pairDx && routeFlags.unitStride && params.kh <= 7 && params.kw <= 8
                && (params.kh != 4 || phaseArea >= 1024) && (phaseArea >= 512 || params.kh <= 5);
            const bool specializeTransform = transformSlices || specializeGradient || specializeForward;
            const uint32_t filterSide = specializeFilter ? t.kh : 0;
            const uint32_t filterChannels = specializeFilter ? t.fc : 0;
            auto result = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t((pairs + 255) / 256), 1, splitGroups ? NARROW_PATH_FILTER : NARROW_PATH_GROUP_FILTER, nullptr, filterSide, filterChannels, specializeTransform);
            if (result != vkdnnSuccess) { return result; }
            if (splitGroups)
            {
                t.sh = slices;
                t.sw = uint32_t(pairs * 16);
                t.count = uint32_t(outputs);
                result = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t(tiles), blocks * t.groups * t.sh, NARROW_PATH_SLICED, nullptr, filterSide, filterChannels, specializeTransform);
                if (result != vkdnnSuccess) { return result; }
                return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), (t.count + 255) / 256, 1, NARROW_PATH_MERGE);
            }
            return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t(tiles), blocks * (t.n / imagesPerGrid) * t.groups, NARROW_PATH_GROUP_FORWARD, nullptr, filterSide, filterChannels, specializeTransform);
        }
    }
    if (splitImageDx)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Stride-parity tiles pay off on wide input gradients. Grouped unit
    // stride uses the same window when a complete group fits in a tile.
    const bool strideWindow = params.sh == 2 && params.sw == 2 && params.fc >= 32 && params.kh * params.kw >= 12
        && (params.fc >= 96 || params.groups > 1 || uint64_t(params.h) * params.w >= 16384);
    const bool groupWindow = params.groups > 1 && routeFlags.unitStride && params.fc >= 16 && params.fc <= 32 && params.kh * params.kw >= 16;
    const bool regularDx = (strideWindow || groupWindow) && params.groups && params.fc >= 8 && params.fc <= 128
        && params.k / params.groups >= 12 && params.k / params.groups <= 48 && params.kh <= 11 && params.kw <= 11;
    // A horizontal kernel with vertical stride two contributes only to even rows.
    const bool rowDx = params.groups == 1 && params.kh == 1 && params.kw >= 5 && params.kw <= 9
        && params.sh == 2 && params.sw == 1 && !params.ph && params.pw < params.kw && params.fc >= 16 && params.fc <= 64
        && params.k >= 32 && params.k <= 128 && params.w % 16 == 0 && params.fc % 16 == 0
        && uint64_t(params.n) * params.h * params.w >= 65536 && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION;
    const bool compactDx = routeFlags.unitStride && params.groups > 1 && params.fc >= 8 && params.fc <= 16
        && params.k / params.groups >= 8 && params.k / params.groups <= 64 && params.kh >= 2 && params.kw >= 2
        && params.kh <= 3 && params.kw <= 3 && params.h <= 16 && params.w <= 8;
    if (params.op == uint32_t(ConvolutionOperation::BackwardData)
        && ((params.nan == CONV_ALGO_GATHER && routes.panel() && (compactDx || regularDx)) || fewChannelWindow || rowDx)
        && params.alpha == 1 && params.beta == 0 && params.groups && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(18432)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t tileWidth = fewChannelWindow ? 12u : 8u;
        uint64_t gx = uint64_t((params.w - 1) / (tileWidth * params.sw) + 1) * ((params.h - 1) / (8 * params.sh) + 1) * params.sh * params.sw;
        if (rowDx) { gx = uint64_t((params.w - 1) / 16 + 1) * ((params.oh - 1) / 4 + 1); }
        const uint32_t block = (compactDx || fewChannelWindow || rowDx) ? 16u : 32u;
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.fc + block - 1) / block);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            auto stage = params;
            std::swap(stage.aOffset, stage.bOffset);
            std::swap(stage.c, stage.k);
            std::swap(stage.h, stage.oh);
            std::swap(stage.w, stage.ow);
            stage.fc = stage.c / stage.groups;
            if (compactDx || rowDx)
            {
                // Transpose the channel axes and reverse the filter along the sampled axes.
                stage.ph = params.kh - 1 - params.ph;
                stage.pw = params.kw - 1 - params.pw;
            }
            vkdnnMemory_t io[] = { w, x, y };
            const auto* window = (compactDx || rowDx) ? convolutionForwardGroup4Spirv : convolutionForwardWindowSpirv;
            if (fewChannelWindow) { window = convolutionDxWideWindowSpirv; }
            return dispatchBuffers(context, io, 3, window, &stage, sizeof(stage), uint32_t(gx), uint32_t(gy));
        }
    }
    if (params.nan == CONV_ALGO_DIRECT && amdValidWinograd(params))
    {
        auto status = wideImage(context, x, w, y, params, false);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Flatten short tile rows across the batch without mixing filter groups.
    if (params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && params.groups > 1 && params.groups <= 16 && params.n >= 8 && params.n <= 64
        && routes.matchesSquare(3, 1, 0) && params.dh == 1 && params.dw == 1
        && params.fc >= 48 && params.fc <= 96 && params.k / params.groups >= 48 && params.k / params.groups <= 96
        && params.oh >= 8 && params.ow >= 8 && params.oh <= 24 && params.ow <= 24 && params.alpha == 1 && params.beta == 0)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Horizontal filters reuse neighboring samples across four output columns.
    const bool channelSlices = routes.matchesSquare(3, 2, 0)
        && params.fc >= 8 && params.fc <= 128 && params.groups && params.k / params.groups <= 4
        && (params.groups == 1 || params.fc >= 16);
    const bool fewFilters = params.groups && params.k / params.groups <= 4 && params.fc >= 16 && params.kh * params.kw >= 12
        && params.kh >= 2 && params.kw >= 2 && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.mode == VKDNN_CROSS_CORRELATION;
    const bool strip = params.kh == 1 && params.kw >= 3 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.groups && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 16 && params.k / params.groups <= 128
        && params.ow >= 12 && (params.fc <= 24 || params.sh > 1 || params.groups > 1);
    const bool compactGroup = params.groups > 1 && params.fc >= 8 && params.fc <= 32
        && params.k / params.groups >= 8 && params.k / params.groups <= 32 && params.kh >= 2 && params.kw >= 2
        && params.kh <= 3 && params.kw <= 3 && params.ow <= 8 && params.oh <= 16 && routeFlags.unitStride;
    if (params.op == uint32_t(ConvolutionOperation::Forward) && context->preserveFloat32
        && params.mode == VKDNN_CROSS_CORRELATION && ((params.nan == CONV_ALGO_DIRECT && (strip || compactGroup || fewFilters || channelSlices)) || (channelSlices && params.nan == CONV_ALGO_FORWARD_PANEL_BATCH))
        && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(5504)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        uint64_t gx = strip ? ((uint64_t(params.ow) + 15) / 16) * ((uint64_t(params.oh) + 3) / 4) : ((uint64_t(params.ow) + 7) / 8) * ((uint64_t(params.oh) + 7) / 8);
        // Match the 60 spatial lanes in smallOutput for large stride-two windows.
        if (fewFilters && params.kh == 11 && params.kw == 11 && params.sh == 2 && params.sw == 2)
        {
            gx = ((uint64_t(params.ow) + 11) / 12) * ((uint64_t(params.oh) + 4) / 5);
            // Long reductions over a few filters leave too few spatial workgroups.
            // Partition input channels only when the partial grid fits in scratch.
            constexpr uint32_t parts = 4;
            const uint64_t images = uint64_t(params.n) * params.groups;
            if (params.fc >= 32 && gx * images <= 512)
            {
                auto status = splitForwardChannels(convolutionForwardGroup4Spirv, gx, images, parts);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
        if (channelSlices) { gx = (uint64_t(params.ow) * params.oh + 15) / 16; }
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.k / params.groups + 15) / 16);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionForwardGroup4Spirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
        }
    }
    // Share a window across filters when direct sampling would reload overlapping patches.
    const auto windowArea = uint64_t(params.h) * params.w;
    // Wide filters with few input channels reuse the same patch across multiple filter blocks.
    // Use a 12-column tile when a group has at most sixteen output filters.
    const bool narrowPlaneWindow = params.groups == 1 && routeFlags.unitStride && params.n >= 32
        && params.fc >= 16 && params.fc <= 32 && params.k >= 9 && params.k <= 16
        && params.kh == params.kw && ((params.kh == 5 && !params.ph && !params.pw) || (params.kh == 9 && params.ph == 4 && params.pw == 4)) && windowArea >= 384 && windowArea <= 1024;
    const bool shortGroupWindow = params.groups > 1 && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 9
        && params.k / params.groups <= 16 && params.sh == 2 && params.sw == 2 && params.kh >= 3 && params.kw >= 3
        && params.kh <= 11 && params.kw <= 11 && params.kh * params.kw >= 21 && params.n >= 4;
    const bool pointTailWindow = params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.c >= 96 && params.c <= 160 && params.k > 128 && params.k <= 144
        && params.c % 4 != 0 && windowArea >= 2048;
    const bool shallowWindow = params.groups == 1 && routeFlags.unitStride && params.n >= 4 && windowArea >= 384
        && params.k >= 48 && params.k <= 192 && params.kh <= 11 && params.kw <= 11
        && ((params.fc <= 4 && params.kh >= 9 && params.kw >= 9)
            || (params.fc <= 32 && params.k >= 96 && windowArea < 1024 && std::min(params.kh, params.kw) == 3 && std::max(params.kh, params.kw) >= 5));
    const bool singleBlockWindow = params.groups && params.fc <= 56
        && params.k / params.groups >= 9 && params.k / params.groups <= 32 && params.kh <= 11 && params.kw <= 11
        && params.kh >= 2 && params.kw >= 2 && params.kh * params.kw >= 16 && params.sh <= 2 && params.sw <= 2
        && (windowArea >= 192 || params.fc <= 8) && (params.kh * params.kw > 16 || windowArea <= 1024)
        && (params.sh == 1 || params.fc <= 8 || params.k / params.groups >= 16 || params.kh * params.kw > 25);
    if (params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT
        && routes.panel() && params.alpha == 1 && params.beta == 0 && params.groups && params.fc && params.dh == 1 && params.dw == 1
        && (singleBlockWindow || shallowWindow || shortGroupWindow || narrowPlaneWindow || pointTailWindow)
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(18432)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const bool wideTile = shortGroupWindow || narrowPlaneWindow;
        const uint32_t columns = wideTile ? 12 : 8;
        const uint32_t panel = wideTile ? 16 : 32;
        // One padded plane fits in 32 rows, with two output sites per lane.
        const bool smallBand = !wideTile && params.kh == 8 && params.kw == 8 && params.fc <= 2 && params.sh == 2 && params.sw == 2 && params.k / params.groups >= 16 && params.k / params.groups <= 24 && params.ow <= 13 && params.oh <= 13;
        const uint64_t gx = smallBand ? 1 : ((uint64_t(params.ow) + columns - 1) / columns) * ((uint64_t(params.oh) + 7) / 8);
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.k / params.groups + panel - 1) / panel);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, wideTile ? convolutionDxWideWindowSpirv : convolutionForwardWindowSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
        }
    }
    // Try one output-channel panel per workgroup alongside the regular projection.
    const uint64_t registerArea = uint64_t(params.h) * params.w;
    const bool narrowOutput = params.k <= 24 && registerArea >= 1024 && (params.fc <= 8 || params.k <= 16 || params.sh == 2);
    const bool registerForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_FORWARD_LOCAL && (params.fc <= 8 || params.kh * params.kw != 9 || params.sh != 1) && (narrowOutput || params.fc == 1 || (std::min(params.kh, params.kw) == 1 && params.n >= 4 && params.fc % 2 == 0));
    const bool registerDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_DX_GATHER && params.k <= 32 && registerArea <= 16384 && (params.k <= 16 || registerArea >= 512);
    const bool denseForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT && routeFlags.unitStride
        && ((params.k <= 16 && ((params.fc <= 8 && params.kh * params.kw <= 25) || params.kh * params.kw == 4)) || (registerArea < 128 && params.k <= 48 && params.kh * params.kw <= 25));
    const bool denseDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_GATHER
        && registerArea > 16384 && params.sh == 2 && params.sw == 2 && params.kh * params.kw >= 10 && params.k > 4 && params.k <= 32 && params.fc >= 16;
    const uint32_t groupFilters = params.groups ? params.k / params.groups : 0;
    // Short planes favor the shared panel unless a narrow group can reuse padded inputs.
    const bool shortKernel = params.kh * params.kw <= 9;
    const bool narrowGroup = groupFilters <= 8 && (registerArea >= 256 || (params.ph && params.pw && routeFlags.unitStride));
    const bool groupForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT
        && (narrowGroup || (params.fc <= 2 && registerArea >= 1024) || (shortKernel && params.fc <= 16 && groupFilters <= 16 && registerArea >= 256));
    const bool groupDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_GATHER
        && (narrowGroup || (params.fc <= 8 && registerArea >= 256 && (params.sh == 2 || params.fc == 8))
            || (shortKernel && groupFilters <= 16 && registerArea >= 256));
    const bool groupedRegister = params.groups > 1 && params.fc >= 2 && groupFilters > 4 && groupFilters <= 32
        && (params.fc > 8 || groupFilters > 8) && (groupForward || groupDx);
    if (context->preserveFloat32 && params.alpha != 0 && params.mode == VKDNN_CROSS_CORRELATION && routes.workgroup(16896)
        && (groupedRegister || ((registerForward || registerDx || denseForward || denseDx) && params.groups == 1 && params.k <= 64))
        && params.fc >= 1 && params.fc <= 32 && params.k >= 1 && params.kh * params.kw >= 4 && (!registerDx || params.k > 4)
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t panels = ((dx ? params.fc : params.k / params.groups) + 7) / 8;
        const auto inputArea = uint64_t(params.h) * params.w;
        const auto outputArea = uint64_t(params.oh) * params.ow;
        const auto tiles = ((dx ? inputArea : outputArea) + 127) / 128;
        if (uint64_t(panels) * params.n * params.groups <= routes.limits.maxComputeWorkGroupCount[1] && tiles <= routes.limits.maxComputeWorkGroupCount[0]
            && inputArea <= (UINT32_MAX - (dx ? params.cOffset : params.aOffset)) / params.c / params.n
            && outputArea <= (UINT32_MAX - (dx ? params.bOffset : params.cOffset)) / params.k / params.n
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (dx ? params.aOffset : params.bOffset))
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups * panels, pointDirection(params.op, POINT_VARIANT_SCALAR_LINE, POINT_VARIANT_GROUPED_INPUT_GRADIENT));
        }
    }
    // Keep a whole group in registers before considering patch projection.
    if (routes.panel() && routes.workgroup(16896)
        && params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.groups > 1
        && params.fc >= 2 && params.fc <= 8 && params.k / params.groups >= 1 && params.k / params.groups <= 8
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const auto inputArea = uint64_t(params.h) * params.w;
        const auto outputArea = uint64_t(params.oh) * params.ow;
        const auto tiles = ((dx ? inputArea : outputArea) + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0]
            && inputArea <= (UINT32_MAX - (dx ? params.cOffset : params.aOffset)) / params.c / params.n
            && outputArea <= (UINT32_MAX - (dx ? params.bOffset : params.cOffset)) / params.k / params.n
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (dx ? params.aOffset : params.bOffset))
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups, pointDirection(params.op, POINT_VARIANT_SCALAR_LINE, POINT_VARIANT_GROUPED_INPUT_GRADIENT));
        }
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> tryAmdStrideRoutes(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    // Rectangular dX uses a separate parity origin on each axis.
    if (routeFlags.dense && routeFlags.backwardData
        && routeFlags.strideTwo && params.kh != params.kw && params.kh && params.kw
        && params.kh <= 11 && params.kw <= 11 && params.ph <= params.kh / 2 && params.pw <= params.kw / 2
        && params.c >= 4 && params.k >= 8 && params.n && params.h && params.w && params.oh && params.ow
        && (32ull * 1024 * 1024) / params.n / params.oh / params.ow / params.c / params.kh >= params.kw)
    {
        const uint64_t sites = uint64_t(params.n) * ((uint64_t(params.h) + params.ph % 2 + 1) / 2) * ((uint64_t(params.w) + params.pw % 2 + 1) / 2);
        if ((sites + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            auto status = convolutionPaddedPanel(context, x, w, y, params, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // Tile the four stride phases independently, including unpadded input borders.
    if (routeFlags.panelEligible && routeFlags.backwardData && routes.workgroup(6144)
        && routeFlags.strideTwo && params.dh == 1 && params.dw == 1
        && params.kh == params.kw && (params.kh == 5 || (params.kh == 3 && params.ph == 0))
        && params.ph == params.pw && params.ph <= params.kh / 2 && params.n && params.groups && params.fc
        && params.k && params.k % params.groups == 0 && uint64_t(params.fc) * params.groups == params.c
        && params.h && params.w && params.oh && params.ow && params.k / params.groups >= 8
        && (params.fc >= 4 || (params.fc >= 3 && params.kh == 5 && (params.ph == 0 || (params.groups == 1 && params.k > 32)))))
    {
        const bool narrow = routeFlags.grouped && params.fc <= 16 && params.fc % 4 == 0 && params.k / params.groups <= 32;
        const bool smallGrid = !narrow && params.fc >= 16 && uint64_t(params.n) * params.h * params.w <= 8192;
        uint32_t channels = smallGrid || params.fc <= 16 ? 16 : 32;
        if (narrow) { channels = 4; }
        uint32_t sites = smallGrid ? 32 : 64;
        if (narrow) { sites = 128; }
        const uint64_t gx = (((uint64_t(params.h) + 1) / 2) * ((uint64_t(params.w) + 1) / 2) * params.n + sites - 1) / sites;
        const uint64_t gy = ((uint64_t(params.fc) + channels - 1) / channels) * params.groups * 4;
        const auto& limits = routes.limits;
        if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1]
            && (UINT32_MAX - params.aOffset) / params.k / params.fc / params.kh >= params.kw
            && (UINT32_MAX - params.bOffset) / params.n / params.k / params.oh >= params.ow
            && (UINT32_MAX - params.cOffset) / params.n / params.c / params.h >= params.w
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            static constexpr uint32_t phase32[] =
#include "convolution_dx_phase_strip_spv.inc"
                ;
            static constexpr uint32_t phase64[] =
#include "convolution_dx_phase_strip_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phase[] = { phase32, phase64 };
            vkdnnMemory_t io[] = { x, w, y };
            // For even padding each 2x2 tap group shares a dY coordinate. Bound
            // the projected patch matrix before falling back to the phase kernel.
            const uint64_t tokens = uint64_t(params.n) * params.oh * params.ow;
            const bool foldChannels = params.c >= 8 || (params.ph == 2 && params.k > 32);
            if (routeFlags.dense && foldChannels && params.k >= 32 && params.ph % 2 == 0
                && tokens * params.c * params.kh * params.kw <= 16ull * 1024 * 1024)
            {
                // Short, aligned reductions can use the existing packed GEMM.
                const bool aligned = params.k % 64 == 0 && params.c % 64 == 0 && tokens < 256;
                auto status = aligned ? convolutionPatchPanel(context, x, w, y, params, false, true) : convolutionPaddedPanel(context, x, w, y, params, true);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            uint32_t route = DX_PHASE_DEFAULT32;
            if (narrow) { route = DX_PHASE_NARROW; }
            else if (smallGrid) { route = DX_PHASE_SMALL16; }
            else if (channels == 16) { route = DX_PHASE_DEFAULT16; }
            // Transpose the taps once so adjacent channels load consecutive coefficients.
            const uint32_t rows = params.k * params.fc, taps = params.kh * params.kw;
            const size_t bytes = size_t(rows) * taps * sizeof(float);
            if (params.fc >= 32 && params.k >= 64 && bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024
                && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && (rows + 31) / 32 <= limits.maxComputeWorkGroupCount[0])
            {
                auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                if (status == vkdnnSuccess)
                {
                    static constexpr uint32_t tile32[] =
#include "layout_matrix_tile_spv.inc"
                        ;
                    static constexpr uint32_t tile64[] =
#include "layout_matrix_tile_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
                    uint32_t push[] = { rows, taps, params.aOffset, 0 };
                    vkdnnMemory_t pack[] = { x, context->convolutionPartial };
                    status = dispatchBuffers(context, pack, 2, tile, push, sizeof(push), (rows + 31) / 32, 1);
                    if (status != vkdnnSuccess) { return status; }
                    io[0] = pack[1];
                    uint32_t packedRoute = DX_PHASE_DEFAULT32_PACKED;
                    if (route == DX_PHASE_NARROW) { packedRoute = DX_PHASE_NARROW_PACKED; }
                    else if (route == DX_PHASE_SMALL16) { packedRoute = DX_PHASE_SMALL16_PACKED; }
                    else if (route == DX_PHASE_DEFAULT16) { packedRoute = DX_PHASE_DEFAULT16_PACKED; }
                    return dispatchBuffers(context, io, 3, phase, &params, sizeof(params), uint32_t(gx), uint32_t(gy), packedRoute);
                }
            }
            return dispatchBuffers(context, io, 3, phase, &params, sizeof(params), uint32_t(gx), uint32_t(gy), route);
        }
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0 && params.n && params.groups && params.fc && params.k && params.c)
    {
        const auto& limits = context->properties.limits;
        const bool dx = routeFlags.backwardData;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint32_t kg = params.k / params.groups;
        // The forward transform trades arithmetic for LDS traffic. Use it on
        // compact grids, where the existing panel setup dominates execution.
        const bool smallOutput = area <= 128 && params.k >= 16 && params.k < 40 && params.c <= 128;
        const bool compactForward = !dx && params.groups == 1 && (params.c <= 64 || smallOutput) && params.k <= 96
            && area <= (1u << 23) / params.n / params.c / params.k;
        // A narrow reduction can still amortize the paired prefetch when
        // the spatial grid is large enough to reuse each filter panel.
        bool denseForward = !dx && routeFlags.dense && !compactForward && area >= 256
            && params.c >= 16 && params.k >= 24;
        // Split the nine taps between two half waves. For medium planes
        // the shorter reduction needs enough batches to fill the device.
        const bool splitTaps = area >= 1024 || (area >= 512 && (kg > 32 || area * params.n >= 6144));
        const bool longGrid = splitTaps && params.fc >= 96 && kg <= 64;
        const bool wideDx = dx && routeFlags.dense && area >= 256 && (longGrid || (params.fc >= 128 && kg <= 48));
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
        if (forcePhaseForward) { denseForward = false; }
#endif
        if (denseForward && routes.workgroup(9216))
        {
            // A short output tile also avoids computing mostly masked channels.
            const uint64_t channelBlocks = (uint64_t(params.k) + 63) / 64;
            const bool halfTail = (params.k - 1) % 64 < 32;
            const bool longReduction = params.c >= 128 || (params.c >= 96 && halfTail);
            const bool shortPanel = params.k < 40 || (longReduction && (area + 63) / 64 <= 192 / params.n / channelBlocks);
            const uint32_t panel = shortPanel ? 32 : 64;
            const uint64_t blocks = (area + panel - 1) / panel;
            const uint64_t gy = (uint64_t(params.k) + panel - 1) / panel;
            if (blocks && blocks <= limits.maxComputeWorkGroupCount[0] / params.n && gy <= limits.maxComputeWorkGroupCount[1]
                && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
                && params.k <= (UINT32_MAX - params.bOffset) / params.c / 9 && params.count <= UINT32_MAX - params.cOffset
                && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
            {
                vkdnnMemory_t io[] = { x, w, y };
                // Amortize the filter transpose across spatial blocks. Retain the
                // original panel for short reductions and scratch allocation limits.
                if (shortPanel && longReduction && blocks * params.n >= 64 && blocks * params.n * gy >= 512)
                {
                    static constexpr uint32_t packed32[] =
#include "convolution_stride2_dense_packed_spv.inc"
                        ;
                    static constexpr uint32_t packed64[] =
#include "convolution_stride2_dense_packed_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
                    const uint64_t depth = ((uint64_t(params.c) + 1) / 2) * 18;
                    const uint64_t bytes = depth * gy * 32 * sizeof(float);
                    const uint64_t packGrid = (depth + 7) / 8;
                    if (bytes <= limits.maxStorageBufferRange && packGrid <= limits.maxComputeWorkGroupCount[0])
                    {
                        auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext);
                        if (status == vkdnnSuccess)
                        {
                            vkdnnMemory_t tensors[] = { x, w, y, context->convolutionPartial };
                            status = dispatchBuffers(context, tensors, 4, packed, &params, sizeof(params), uint32_t(packGrid), uint32_t(gy), STRIDE2_STAGE_PACK_FILTER);
                            if (status != vkdnnSuccess) { return status; }
                            return dispatchBuffers(context, tensors, 4, packed, &params, sizeof(params), uint32_t(blocks * params.n), uint32_t(gy), STRIDE2_STAGE_PRODUCT);
                        }
                        if (status != vkdnnErrorNotSupported) { return status; }
                    }
                }
                const auto& shader = shortPanel ? convolutionStride2DenseShortSpirv : convolutionStride2DenseSpirv;
                return dispatchBuffers(context, io, 3, shader, &params, sizeof(params), uint32_t(blocks * params.n), uint32_t(gy));
            }
        }
        // Reuse a gradient quad across channels within one group. Depthwise
        // and long dense reductions waste most lanes or stall on barriers.
        const uint32_t groupPanelLimit = kg <= 64 ? 96 : 80;
        const bool groupedInput = dx && routeFlags.grouped && params.fc >= 8 && params.fc <= groupPanelLimit && kg <= 96;
        const bool compactInput = dx && params.groups == 1 && ((area <= 128 && params.fc >= 64 && kg >= 128) || (params.fc <= 8 && kg <= 8));
        bool usePhase = wideDx || (routeFlags.panelEligible && (compactForward || groupedInput || compactInput))
            || (compactForward && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.k < 16 && context->preserveFloat32);
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
        if (!dx && forcePhaseForward && params.groups == 1) { usePhase = true; }
#endif
        if (usePhase)
        {
            const uint64_t tiles = ((uint64_t(params.oh) + 1) / 2) * ((uint64_t(params.ow) + 1) / 2);
            const uint32_t panel = wideDx && !longGrid ? 32 : 16;
            const bool longDx = wideDx && longGrid;
            const uint32_t span = wideDx ? 32 : 16;
            const uint64_t blocks = dx ? (area + span - 1) / span : (tiles + 7) / 8;
            const uint64_t gy = dx ? params.groups * ((uint64_t(params.fc) + panel - 1) / panel) : (uint64_t(params.k) + 7) / 8;
            const uint32_t lanes = dx && !longDx ? 128u : 64u;
            const uint32_t inputRoom = UINT32_MAX - (dx ? params.bOffset : params.aOffset);
            const uint32_t weightRoom = UINT32_MAX - (dx ? params.aOffset : params.bOffset);
            const bool fitsInput = dx ? area <= inputRoom / params.k / params.n : uint64_t(params.h) * params.w <= inputRoom / params.c / params.n;
            uint32_t requiredShared = 6400u;
            if (longDx) { requiredShared = 2176u; }
            else if (dx) { requiredShared = 52u * lanes; }
            if (blocks && blocks <= limits.maxComputeWorkGroupCount[0] / params.n && gy <= limits.maxComputeWorkGroupCount[1]
                && limits.maxComputeSharedMemorySize >= requiredShared
                && lanes <= limits.maxComputeWorkGroupInvocations && lanes <= limits.maxComputeWorkGroupSize[0]
                && fitsInput && params.k <= weightRoom / params.fc / 9 && params.count <= UINT32_MAX - params.cOffset
                && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
            {
                vkdnnMemory_t io[] = { x, w, y };
                const auto gx = uint32_t(blocks * params.n);
                const vkdnn::ShaderBinary* dxShader = convolutionDxStride2PhaseSpirv;
                if (longDx) { dxShader = convolutionDxStride2PhaseLongSpirv; }
                else if (wideDx) { dxShader = convolutionDxStride2PhaseWideSpirv; }
                const auto status = dx ? dispatchBuffers(context, io, 3, dxShader, &params, sizeof(params), gx, uint32_t(gy)) : dispatchBuffers(context, io, 3, convolutionStride2WinogradSpirv, &params, sizeof(params), gx, uint32_t(gy));
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
                if (status == vkdnnSuccess && !dx && forcePhaseForward) { ++phaseDispatches; }
#endif
                return status;
            }
        }
    }
    if ((params.nan == uint32_t(CONV_ALGO_STRIDE2_PROTOTYPE) || (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.k < 16))
        && routeFlags.forward && params.groups == 1 && routes.matchesSquare(3, 2, 1) && params.mode == VKDNN_CROSS_CORRELATION)
    {
        vkdnnMemory_t io[] = { x, w, y };
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 63) / 64;
        const uint64_t gridX = uint64_t(params.n) * tiles, gridY = (params.k + 1) / 2;
        if (gridX && gridX <= context->properties.limits.maxComputeWorkGroupCount[0]
            && gridY <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, io, 3, convolutionStride2ProtoSpirv, &params, sizeof(params), uint32_t(gridX), uint32_t(gridY));
        }
        return vkdnnErrorNotSupported;
    }

    return std::nullopt;
}
