#include "convolution_dispatch.h"
#include <cmath>
using namespace vkdnn;
vkdnnError_t tryNvidiaSpecialConvolutionRoutes(
    ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    // Small groups can reuse each spatial load across all destination channels.
    const bool groupedLine = routeFlags.forward && std::min(params.kh, params.kw) == 1
        && std::max(params.kh, params.kw) >= 3 && std::max(params.kh, params.kw) <= 7
        && params.sh <= 2 && params.sw <= 2;
    const bool groupedSquare = (params.kh == 3 || (params.kh == 5 && routeFlags.forward)) && params.kh == params.kw && params.ph == params.kh / 2 && params.pw == params.ph
        && params.sh == params.sw && (params.sh == 1 || (routeFlags.forward && params.sh == 2));
    const bool shortGroup = routeFlags.grouped && params.c != params.groups && params.fc <= 8 && params.k / params.groups <= 8 && params.sh <= 2 && params.sw <= 2 && params.kh <= 11 && params.kw <= 11 && (params.kh * params.kw <= 3 || (routeFlags.backwardData && params.k == params.groups && params.fc <= 4 && params.kh * params.kw <= 36) || (routeFlags.forward && params.fc <= 2 && params.k / params.groups <= 3 && !params.ph && !params.pw));
    if (routeFlags.panelEligible && routes.workgroup(16896)
        && params.op <= uint32_t(ConvolutionOperation::BackwardData) && routeFlags.grouped && (groupedLine || groupedSquare || shortGroup) && params.dh == 1 && params.dw == 1
        && params.fc >= 1 && params.fc <= 8 && params.k / params.groups >= 1 && (params.k / params.groups <= 4 || shortGroup)
        && (shortGroup || (params.fc >= 2 && params.k / params.groups >= 2) || (params.n > 64 && routeFlags.squareThree && params.sh == 1))
        && params.n && params.h && params.w && params.oh && params.ow
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - (routeFlags.forward ? params.aOffset : params.cOffset)) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - (routeFlags.forward ? params.cOffset : params.bOffset)) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (routeFlags.forward ? params.bOffset : params.aOffset))
    {
        const uint64_t sites = routeFlags.forward ? uint64_t(params.oh) * params.ow : uint64_t(params.h) * params.w;
        if (sites && (sites + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            if (shortGroup) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((sites + 127) / 128), params.n * params.groups, routeFlags.forward ? POINT_VARIANT_SCALAR_LINE : POINT_VARIANT_GROUPED_INPUT_GRADIENT); }
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((sites + 127) / 128), params.n * params.groups, (groupedLine || params.kh == 5) ? POINT_VARIANT_SCALAR_LINE : pointDirection(params.op, POINT_VARIANT_DW_DIRECT, POINT_VARIANT_DW_WIDE));
        }
    }

    // Aligned point-filter gradients use the padded panel on NVIDIA only.
    const uint64_t nvidiaFilterSites = uint64_t(params.n) * params.oh * params.ow;
    const bool nvidiaWideStridePointFilter = routeFlags.strideTwo && params.c >= 256 && params.k >= 256;
    const bool nvidiaLongAlignedPoint = params.sh == 1 && params.sw == 1 && nvidiaFilterSites >= 16384;
    if (routeFlags.panelEligible && routeFlags.backwardFilter
        && routeFlags.pointwise && params.groups == 1
        && params.c >= 64 && params.k >= 64 && params.n >= 8 && params.c % 64 == 0 && params.k % 64 == 0
        && (nvidiaWideStridePointFilter || nvidiaLongAlignedPoint))
    {
        auto status = convolutionPaddedPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    constexpr uint32_t stripSpan = 64;
    const bool compactStrip = params.fc >= 8 && params.fc <= 16 && params.groups && params.k / params.groups >= 16 && params.k / params.groups <= 32
        && ((routeFlags.grouped && routeFlags.unitStride && params.dh == 2 && params.dw == 2 && params.ph == 2 && params.pw == 2)
            || (params.groups == 1 && routeFlags.strideTwo && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1));
    if (context->preserveFloat32 && params.op == CONV_OP_DIRECT
        && (params.nan == CONV_ALGO_DIRECT || (params.beta != 0 && params.nan == CONV_ALGO_FORWARD_PANEL_WIDE))
        && routeFlags.squareThree && uint64_t(params.n) * params.h * params.w >= 65536
        && (compactStrip || (params.groups == 1 && routeFlags.unitStride && params.c <= 8 && params.k >= 64 && params.k <= 256 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1)) && params.mode == VKDNN_CROSS_CORRELATION && params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && params.alpha != 0 && x != y && w != y && routes.workgroup(8192)
        && uint64_t(params.n) * params.oh * params.ow <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * stripSpan)
    {
        static constexpr uint32_t strip32[] =
#include "convolution_shallow_strip_spv.inc"
            ;
        static constexpr uint32_t strip64[] =
#include "convolution_shallow_strip_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary strip[] = { strip32, strip64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, strip, &params, sizeof(params), (params.n * params.oh * params.ow + stripSpan - 1) / stripSpan, compactStrip ? params.groups : (params.k + stripSpan - 1) / stripSpan, unsigned(compactStrip));
    }
    if (context->preserveFloat32 && params.op <= CONV_OP_FILTER && x != y && w != y
        && (params.nan == CONV_ALGO_DIRECT || (params.op != CONV_OP_DIRECT && params.nan == CONV_ALGO_GATHER)))
    {
        if (params.c == params.groups && params.k == params.c && params.fc == 1
            && params.kw == params.kh && params.kw >= 13 && params.kw <= 31 && params.kw % 2 == 1
            && params.ph == params.kh / 2 && params.pw == params.kw / 2 && routeFlags.unitStride && params.dh == 1 && params.dw == 1
            && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0 && routes.workgroup(5 * 1024 * sizeof(float))
            && uint64_t(params.n) * params.c <= routes.limits.maxComputeWorkGroupCount[1]
            && uint64_t((params.h + 31) / 32) * ((params.w + 31) / 32) <= routes.limits.maxComputeWorkGroupCount[0])
        {
            static constexpr uint32_t large32[] =
#include "depthwise_large_spv.inc"
                ;
            static constexpr uint32_t large64[] =
#include "depthwise_large_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary largeCode[] = { large32, large64 };
            const uint32_t side = params.op == CONV_OP_FILTER && params.kh <= 17 ? 16 : 32;
            const auto tiles = ((params.h + side - 1) / side) * ((params.w + side - 1) / side);
            if (params.op != CONV_OP_FILTER)
            {
                vkdnnMemory_t tensors[] = { x, w, y };
                return dispatchBuffers(context, tensors, 3, largeCode, &params, sizeof(params), tiles, params.n * params.c);
            }
            const auto parts = uint64_t(tiles) * params.n;
            const auto bytes = parts * params.count * sizeof(float);
            if (parts <= 2048 && tiles <= routes.limits.maxComputeWorkGroupCount[0] && bytes <= routes.limits.maxStorageBufferRange && bytes <= 128ull * 1024 * 1024
                && x != context->convolutionPartial && w != context->convolutionPartial && y != context->convolutionPartial)
            {
                auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext);
                if (status == vkdnnSuccess)
                {
                    auto scratch = context->convolutionPartial;
                    vkdnnMemory_t tensors[] = { x, w, scratch };
                    status = dispatchBuffers(context, tensors, 3, largeCode, &params, sizeof(params), tiles, params.n * params.c);
                    if (status != vkdnnSuccess) { return status; }
                    auto stage = params;
                    stage.fc = 0;
                    stage.mode = uint32_t(parts);
                    vkdnnMemory_t reduce[] = { scratch, scratch, y };
                    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
                }
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
        const bool depthPlane = params.groups == params.c && params.k == params.c && params.ph == params.dh && params.pw == params.dw;
        const uint32_t dxPanels = depthPlane ? params.c : params.c / 16;
        if (params.op == CONV_OP_DX && routeFlags.grouped && (depthPlane || (params.fc % 16 == 0 && (params.k / params.groups) % 16 == 0)) && routeFlags.squareThree
            && params.mode == VKDNN_CROSS_CORRELATION && routeFlags.unitStride && (params.dh > 1 || params.dw > 1) && params.alpha != 0 && routes.workgroup(1024)
            && uint64_t(params.h) * params.w <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64 && uint64_t(params.n) * dxPanels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t group32[] =
#include "convolution_dilated_group_dx_spv.inc"
                ;
            static constexpr uint32_t group64[] =
#include "convolution_dilated_group_dx_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary groupCode[] = { group32, group64 };
            vkdnnMemory_t tensors[] = { x, w, y };
            return dispatchBuffers(context, tensors, 3, groupCode, &params, sizeof(params), (params.h * params.w + 63) / 64, params.n * dxPanels);
        }
        // One subgroup per four coefficients avoids packing short planes. Larger filters reuse the packed panels better.
        if (params.op == CONV_OP_FILTER && params.n == 1 && params.groups == 1 && routes.matchesSquare(1, 1, 0)
            && params.count <= 256 * 1024 && params.c % 4 == 0 && params.alpha != 0 && uint64_t(params.h) * params.w <= 256 && context->biasChunkSupported && routes.workgroup(0)
            && params.count <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 16)
        {
            static constexpr uint32_t dot32[] =
#include "convolution_point_dot_spv.inc"
                ;
            static constexpr uint32_t dot64[] =
#include "convolution_point_dot_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary dots[] = { dot32, dot64 };
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, dots, &params, sizeof(params), (params.count + 15) / 16, 1);
        }
        if (params.op == CONV_OP_FILTER && params.groups == 1 && routes.matchesSquare(1, 1, 0)
            && params.alpha != 0 && params.n <= 128 && params.c >= 64 && params.k >= 64 && params.c <= 512 && params.k <= 512 && (params.c | params.k) % 64 == 0
            && (params.aOffset | params.bOffset) % 4 == 0 && uint64_t(params.h) * params.w >= 128 && uint64_t(params.h) * params.w <= 65536 && params.h * params.w % 4 == 0
            && x != context->convolutionPartial && w != context->convolutionPartial && y != context->convolutionPartial
            && uint64_t(params.h) * params.w * params.n * params.c <= UINT32_MAX - params.aOffset && uint64_t(params.h) * params.w * params.n * params.k <= UINT32_MAX - params.bOffset)
        {
            auto result = convolutionPointMatrix(context, x, w, y, params);
            if (result != vkdnnErrorNotSupported) { return result; }
        }
        if (params.op == CONV_OP_DIRECT && params.n > 1 && params.n <= 16 && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.alpha != 0 && params.c >= 256 && params.k >= 128 && (params.c | params.k) % 64 == 0 && (params.aOffset | params.bOffset | params.cOffset) % 4 == 0 && uint64_t(params.h) * params.w >= 8192 && uint64_t(params.h) * params.w <= 65536 && params.h * params.w % 4 == 0 && routes.workgroup(16896) && uint64_t(params.n) * params.k / 64 <= routes.limits.maxComputeWorkGroupCount[1] && uint64_t(params.h) * params.w * params.n * params.c <= UINT32_MAX - params.aOffset && uint64_t(params.h) * params.w * params.n * params.k <= UINT32_MAX - params.cOffset && uint64_t(params.k) * params.c <= UINT32_MAX - params.bOffset)
        {
            return convolutionPointMatrix(context, x, w, y, params);
        }
        // A single NCHW image is already column-major for a pointwise product.
        const uint64_t plane = uint64_t(params.h) * params.w;
        if (params.op == CONV_OP_DX && params.n == 1 && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.alpha != 0 && x != y && w != y
            && params.c >= 128 && params.k >= 128 && (params.c | params.k) % 64 == 0 && routes.workgroup(16384)
            && plane >= 256 && plane <= 4096 && plane % 4 == 0 && (params.aOffset | params.bOffset | params.cOffset) % 4 == 0
            && params.c / 64 <= routes.limits.maxComputeWorkGroupCount[1] && plane * params.k <= UINT32_MAX - params.bOffset
            && plane * params.c <= UINT32_MAX - params.cOffset && uint64_t(params.k) * params.c <= UINT32_MAX - params.aOffset)
        {
            GemmParams g{};
            g.m = g.lda = g.ldc = uint32_t(plane);
            g.n = g.ldb = params.c;
            g.k = params.k;
            g.alpha = params.alpha;
            g.beta = params.beta;
            g.aOffset = params.bOffset;
            g.bOffset = params.aOffset;
            g.cOffset = params.cOffset;
            vkdnnMemory_t io[] = { w, x, y };
            return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, g.n / 64, params.beta == 0 ? GEMM_NT_REGISTER_TAIL_NARROW : GEMM_NT_REGISTER_TAIL_WIDE);
        }
        if (params.op == CONV_OP_DIRECT && params.n == 1 && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.alpha != 0 && x != y && w != y
            && params.c >= 128 && params.k >= 64 && (params.c | params.k) % 64 == 0 && routes.workgroup(16896)
            && plane >= 8192 && plane <= 131072 && plane % 4 == 0 && (params.aOffset | params.bOffset | params.cOffset) % 4 == 0
            && params.k / 64 <= routes.limits.maxComputeWorkGroupCount[1] && plane * params.c <= UINT32_MAX - params.aOffset
            && plane * params.k <= UINT32_MAX - params.cOffset && uint64_t(params.k) * params.c <= UINT32_MAX - params.bOffset)
        {
            GemmParams g{};
            g.m = g.lda = g.ldc = uint32_t(plane);
            g.n = params.k;
            g.k = g.ldb = params.c;
            g.alpha = params.alpha;
            g.beta = params.beta;
            g.aOffset = params.aOffset;
            g.bOffset = params.bOffset;
            g.cOffset = params.cOffset;
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, gemmNnRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, g.n / 64, GEMM_BETA_MASKED);
        }
        const bool sampleFilter = params.op == CONV_OP_FILTER && params.k == 16 && params.sh >= params.kh && params.sw >= params.kw
            && uint64_t(params.n) * params.oh * params.ow <= 65536 && x != context->convolutionPartial && w != context->convolutionPartial && y != context->convolutionPartial;
        const bool stripVector = (params.op == CONV_OP_DIRECT || params.op == CONV_OP_DX) && params.groups == 1 && params.kw == 1 && params.kh >= 3 && params.kh <= 7 && params.w % 4 == 0 && (params.aOffset | params.bOffset | params.cOffset) % 4 == 0 && routeFlags.unitStride && !params.ph && !params.pw && params.c % 8 == 0 && params.k % 8 == 0 && params.c <= 16 && params.k <= 16 && uint64_t(params.n) * params.h * params.w <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 512;
        const bool rectangle = params.op == CONV_OP_DIRECT && routeFlags.grouped && params.fc <= 16 && params.k / params.groups <= 8 && routeFlags.strideTwo && params.kh <= 6 && params.kw <= 6 && params.kh != params.kw && params.groups <= routes.limits.maxComputeWorkGroupCount[1];
        if ((stripVector || rectangle || ((params.op == CONV_OP_DIRECT || sampleFilter) && params.groups == 1 && params.c <= 16 && params.k % 16 == 0 && params.k <= 64 && params.kh == params.kw && params.kh >= 3 && params.kh <= 7 && params.sh >= 2 && params.sw >= 2))
            && params.dh == 1 && params.dw == 1 && params.alpha != 0 && params.mode == VKDNN_CROSS_CORRELATION
            && routes.workgroup(10240) && uint64_t(params.n) * params.oh * params.ow <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * (stripVector ? 512 : 16))
        {
            static constexpr uint32_t sample32[] =
#include "convolution_sampled_tile_spv.inc"
                ;
            static constexpr uint32_t sample64[] =
#include "convolution_sampled_tile_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary sampled[] = { sample32, sample64 };
            if (stripVector || rectangle)
            {
                vkdnnMemory_t io[] = { x, w, y };
                uint32_t sites = params.n * params.oh * params.ow;
                uint32_t panels = params.groups;
                if (stripVector)
                {
                    panels = (params.op == CONV_OP_DX ? params.c : params.k) / 8;
                    sites = params.count / (panels * 32);
                }
                return dispatchBuffers(context, io, 3, sampled, &params, sizeof(params), (sites + 127) / 128, panels);
            }
            if (sampleFilter)
            {
                const uint32_t parts = (params.n * params.oh * params.ow + 127) / 128;
                auto status = reservePartial(context, size_t(parts) * params.count * 4, PartialPolicy::TryNext);
                if (status == vkdnnSuccess)
                {
                    auto scratch = context->convolutionPartial;
                    vkdnnMemory_t tensors[] = { x, w, scratch };
                    status = dispatchBuffers(context, tensors, 3, sampled, &params, sizeof(params), parts, params.c);
                    if (status != vkdnnSuccess) { return status; }
                    auto stage = params;
                    stage.fc = 0;
                    stage.mode = parts;
                    vkdnnMemory_t reduce[] = { scratch, scratch, y };
                    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
                }
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            else
            {
                vkdnnMemory_t io[] = { x, w, y };
                const uint32_t span = params.kw == 7 ? 32 : 128;
                return dispatchBuffers(context, io, 3, sampled, &params, sizeof(params), (params.n * params.oh * params.ow + span - 1) / span, params.k / 16);
            }
        }
        const auto transformed = tileTransform(context, x, w, y, params);
        if (transformed != vkdnnErrorNotSupported)
        {
            return transformed;
        }
        const auto packed = denseConvolutionProduct(context, x, w, y, params);
        if (packed != vkdnnErrorNotSupported) { return packed; }
    }
    const uint64_t reductionSites = uint64_t(params.n) * params.oh * params.ow;
    const bool narrowPatch = routeFlags.squareThree && params.ph <= 1 && params.pw <= 1
        && params.sh == params.sw && params.fc && params.fc <= 8 && params.groups && (params.fc >= 2 || params.groups == 1)
        && params.k / params.groups <= 64 && params.k / params.groups >= 2
        && reductionSites >= (routeFlags.grouped ? 2048u : 16384u);
    const bool squareFilter = params.groups == 1 && params.fc <= 2 && params.k <= 96 && params.kh == params.kw && (params.kh == 4 || params.kh == 5) && reductionSites >= 4096;
    const bool rectPatch = params.kh >= 2 && params.kw >= 2 && params.kh * params.kw <= 25 && params.kh * params.kw >= 10 && params.fc <= 8 && params.groups && params.k / params.groups <= 16 && reductionSites >= 4096;
    const bool lineFilter = ((params.groups == 1 && params.fc <= 24 && params.k <= 16 && reductionSites >= 16384) || (routeFlags.grouped && params.fc == 1 && params.k == params.groups && reductionSites >= 1024))
        && std::min(params.kh, params.kw) == 1 && (params.kh + params.kw == 6 || params.kh + params.kw == 8);
    const bool stripFilter = ((params.kh >= 5 && params.kw >= 5) || (params.groups == params.c && params.groups == params.k && params.kh >= 2 && params.kw >= 2 && (params.kh != params.kw || (!params.ph && !params.pw && reductionSites <= 8192)))) && params.kh <= 11 && params.kw <= 11
        && ((params.groups >= 4 && params.fc <= 4 && params.k / params.groups <= 3)
            || (params.groups == 1 && params.fc <= 64 && params.k <= 4))
        && reductionSites >= 1024;
    if (routeFlags.backwardFilter && routeFlags.panelEligible && context->pointDwSubgroupSupported
        && (rectPatch || narrowPatch || stripFilter || lineFilter || squareFilter) && params.dh == 1 && params.dw == 1 && params.sh <= 2 && params.sw <= 2
        && params.n && params.c && params.k && params.oh && params.ow
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && params.count <= UINT32_MAX - params.cOffset && params.count <= 65536 && routes.workgroup(512))
    {
        uint32_t span = stripFilter && params.groups == 1 ? 2048 : 512;
        if (narrowPatch && params.groups == 1 && params.fc <= 4 && params.k >= 48 && params.sh == 2 && reductionSites >= 131072) { span = 1024; }
        const uint32_t parts = std::min(1024u, (params.n * params.oh * params.ow - 1) / span + 1);
        const uint32_t tiles = (params.k / params.groups + 3) / 4;
        const uint32_t strips = params.k * params.fc * params.kh * ((params.kw + 3) / 4);
        const uint32_t blocks = ((stripFilter ? strips : params.c * tiles) * parts + 3) / 4;
        const uint64_t bytes = uint64_t(params.count) * parts * sizeof(float);
        const uint32_t gx = std::min(blocks, routes.limits.maxComputeWorkGroupCount[0]);
        const uint32_t gy = (blocks - 1) / gx + 1;
        if (gy <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= routes.limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.nan = parts;
                vkdnnMemory_t partial[] = { x, w, scratch };
                uint32_t kind = stripFilter ? 1 : params.kh * params.kw;
                if (!stripFilter && (rectPatch || narrowPatch)) { kind += params.kw * 32; }
                auto status = dispatchBuffers(context, partial, 3, convolutionPointDwSubgroupSpirv, &stage, sizeof(stage), gx, gy, kind);
                if (status != vkdnnSuccess) { return status; }
                stage.op = uint32_t(CONV_OP_REDUCE);
                vkdnnMemory_t finalBuffers[] = { scratch, w, y };
                return dispatchBuffers(context, finalBuffers, 3, convolutionPointDwSubgroupSpirv, &stage, sizeof(stage), (params.count + 15) / 16, 1);
            }
        }
    }
    // With unit accumulation, untouched positions already contain the correct result.
    if (params.kh == 1 && routeFlags.backwardData && routeFlags.strideTwo && params.n <= 16 && params.c <= 512 && params.k <= 512 && uint64_t(params.n) * params.oh * params.ow <= 65536 && routes.strideMatrix() && routes.workgroup(16896) && params.beta == 1 && params.oh * params.ow >= 64 && params.oh * params.ow <= 2048 && (params.c % 64 != 0 || params.k % 64 != 0 || params.oh * params.ow < 256) && std::isfinite(params.alpha) && x != y && w != y)
    {
        const auto room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (room / params.n / std::max(params.c, params.k) / params.h >= params.w && room / params.c >= params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.oh * params.ow + 63) / 64, params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_BETA_MERGE));
        }
    }
    // Split shallow launch grids across four channel slices per 32 output sites.
    if (routeFlags.forward && routeFlags.panelEligible && routes.workgroup(16896)
        && params.groups == 1 && params.c >= 4 && params.c <= 32 && params.k >= 4 && params.k <= 32
        && params.kh == params.kw && params.kh >= 3 && params.kh <= 5 && params.sh == params.sw && params.sh <= 2
        && params.dh == 1 && params.dw == 1 && params.n && params.oh && params.ow && params.h && params.w
        && params.c * params.k <= 128 && reductionSites <= 16384
        && (params.kh != 3 || reductionSites <= 2048) && (params.kh != 5 || params.sh == 1)
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
        && params.count <= UINT32_MAX - params.cOffset && params.k * params.c * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        const uint32_t gx = (params.oh * params.ow - 1) / 32 + 1;
        const uint32_t gy = params.n * params.k;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, uint32_t(POINT_VARIANT_SCALAR_POINT));
        }
    }
    // Reuse a sampled value across a short output vector, including edge tiles.
    if (routeFlags.forward && routeFlags.panelEligible && routes.workgroup(16896) && params.groups && params.fc >= 1 && params.fc <= 24 && params.k / params.groups <= 8 && params.k && params.c
        && params.n && params.h && params.w && params.oh && params.ow && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dw == params.dh && params.dw <= 4 && (params.dh == 1 || params.fc > 8)
        && (params.groups == 1 || (params.k == params.groups && params.fc > 1) || (params.fc <= 5 && params.kh * params.kw >= 30) || (params.groups == params.c && params.k == params.c && routeFlags.squareThree && routeFlags.strideTwo && params.w % 2))
        && (params.kh * params.kw * params.fc <= 320 || params.k == params.groups) && (params.fc <= 8 || params.kh * params.kw <= 16 || params.k == params.groups) && reductionSites >= 1024
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1] && (uint64_t(params.oh) * params.ow + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w && reductionSites <= (UINT32_MAX - params.cOffset) / params.k && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.oh * params.ow + 127) / 128, params.n * params.groups, uint32_t(POINT_VARIANT_SCALAR_DEPTHWISE));
    }
    if (routeFlags.backwardData && routeFlags.panelEligible && routes.workgroup(16896) && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.c >= 8 && params.c <= 16 && params.k >= 16 && params.k <= 32 && params.n && params.h == params.oh && params.w == params.ow && reductionSites >= 8192 && params.c % 8 == 0
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1] && (uint64_t(params.h) * params.w + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
        && params.c * params.k <= UINT32_MAX - params.aOffset && reductionSites <= (UINT32_MAX - params.bOffset) / params.k && reductionSites <= (UINT32_MAX - params.cOffset) / params.c)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * (params.c / 8), uint32_t(POINT_VARIANT_SCALAR_VECTOR));
    }
    if (params.groups == 1 && flatSpatialTile(params) && (params.dh > 1 || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)))
    {
        auto status = narrowConvolution(context, x, w, y, params, false);
        if (status != vkdnnErrorNotSupported && status != vkdnnErrorMemoryAllocation)
        {
            return status;
        }
    }
    return vkdnnErrorNotSupported;
}
