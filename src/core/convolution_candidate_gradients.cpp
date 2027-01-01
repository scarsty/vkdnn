#include "convolution_candidate.h"
#include "gemm_dispatch.h"
#include <cmath>
using namespace vkdnn;
namespace vkdnn::convolution
{
DispatchResult CandidateExecution::tryDataAndFive(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers, bool fullFive, bool sameFive, bool strideTwoFive)
{
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.k == 1 && routes.matchesSquare(1, 1, 0) && params.h * params.w % 256 == 0)
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_IMPLICIT_DX);
        uint32_t groups = params.count / 256, limit = context->properties.limits.maxComputeWorkGroupCount[0];
        if ((groups - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t dxBuffers[] = { x, w, y, y };
            return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && ((params.c == 3 && (params.kh == 3 || params.kh == 5)) || (params.c == 1 && params.kh == 3 && params.k >= 32)) && params.kw == params.kh && params.ph == params.kh / 2 && params.pw == params.ph && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.alpha != 0 && params.w % 4 == 0 && uint64_t(params.w) * params.h % 64 == 0)
    {
        // Eight channel slices reduce four adjacent pixels per lane and all three input planes.
        if (patch.channelSlices)
        {
            const uint32_t outputsPerGroup = 16 * 4 * params.c;
            uint32_t tiles = params.count / outputsPerGroup, limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (tiles && (tiles - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1])
            {
                vkdnnMemory_t buffers[] = { x, w, y };
                return dispatchBuffers(context, buffers, 3, convolutionDxRgbWindowSpirv, &params, sizeof(params), std::min(limit, tiles), (tiles - 1) / limit + 1, params.kh, nullptr, params.c);
            }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == 3 && routes.matchesSquare(5, 1, 2) && params.dh == 1 && params.dw == 1 && params.alpha != 0 && params.w % 32 == 0 && params.h % 8 == 0)
    {
        if (implementation < 0) { return chooseImplementation(4); }
        if (implementation >= 2)
        {
            auto stage = params;
            const bool paired = implementation == 3;
            stage.op = paired ? CONV_OP_DX_PAIRED : CONV_OP_DX_RGB_WINDOW;
            uint32_t groups = params.count / (paired ? 48 : 24), limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if ((groups - 1) / limit >= context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            vkdnnMemory_t dxBuffers[] = { x, w, y, y };
            return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.n > 1 && params.alpha != 0 && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.c >= 32 && params.k >= 32 && params.h == params.oh && params.w == params.ow && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)))
    {
        uint32_t area = params.h * params.w;
        GemmParams g{ area, params.c, params.k, area, params.c, area, 0, 1, params.bOffset, params.aOffset, params.cOffset, params.alpha, params.beta, area * params.k, 0, area * params.c, params.n };
        if (uint64_t((params.c + 15) / 16) * params.n <= context->properties.limits.maxComputeWorkGroupCount[1] && (area + 15) / 16 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto status = gemmBuffers(context, w, x, y, g);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && params.kh == params.sh && params.kw == params.sw && params.ph == 0 && params.pw == 0 && params.dh == 1 && params.dw == 1)
    {
        uint64_t columns = uint64_t(params.fc) * params.kh * params.kw;
        uint64_t tiles = ((columns + 15) / 16) * ((uint64_t(params.k) + 15) / 16);
        if (tiles <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1)
            {
                auto tiled = params;
                tiled.op = uint32_t(CONV_OP_TILED_INPUT);
                return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled, sizeof(tiled), uint32_t(tiles), 1);
            }
        }
    }
    // A stride-two RGB input has four disjoint parity classes. One lane
    // gathers all three channel gradients for a single pixel without atomics.
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups > 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1
        && patch.groupedDx
        && params.k % params.groups == 0)
    {
        uint64_t gridX = uint64_t(params.n) * ((uint64_t(params.h) * params.w + 63) / 64);
        // Each group owns its partial four-channel tile.
        const uint64_t gridY = uint64_t(params.groups) * ((uint64_t(params.fc) + 3) / 4);
        if (gridX <= context->properties.limits.maxComputeWorkGroupCount[0]
            && gridY <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStride2GroupedSpirv,
                &params, sizeof(params), uint32_t(gridX), uint32_t(gridY));
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == params.kw && (params.kh == 4 || params.kh == 7) && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == params.pw && params.ph == 3
        && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h % 2 == 0 && params.w % 2 == 0
        && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        // Pair both output phases so all twelve RGB components share the input reads.
        if (params.kh == 4 && params.aOffset % 4 == 0 && params.k >= 64 && params.oh == params.h / 2 + 2 && params.ow == params.w / 2 + 2)
        {
            const uint64_t tiles = (uint64_t((params.h / 2 + 2) / 2) * (params.w / 2 + 1) + 31) / 32;
            if (limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeSharedMemorySize >= 9216 && tiles * params.n <= limits.maxComputeWorkGroupCount[0] && params.k <= (UINT32_MAX - params.aOffset) / 48 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
            {
                return dispatchBuffers(context, buffers, 3, convolutionDxCropRgbSpirv, &params, sizeof(params), uint32_t(tiles * params.n), 1);
            }
        }
        const uint64_t grid = ((uint64_t(params.h / 2) * (params.w / 2) + 31) / 32) * 4 * params.n;
        if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
            && params.k <= (UINT32_MAX - params.aOffset) / 147 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStrideRgbSpirv, &params, sizeof(params), uint32_t(grid), 1, params.kh);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1
        && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2
        && uint64_t(params.oh) * params.ow % 32 == 0 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t grid = params.count / 3 / 32;
        if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
            && params.k <= (UINT32_MAX - params.aOffset) / 27 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStrideRgbSpirv, &params, sizeof(params), uint32_t(grid), 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1 && params.h == params.oh * 2 && params.w == params.ow * 2 && params.c % 16 == 0 && params.k % 16 == 0 && params.oh * params.ow % 16 == 0)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        // Split spatial tiles when the full phase grid leaves too few workgroups.
        const uint64_t fullGroups = uint64_t(params.count) / 2048;
        const bool compactPhase = fullGroups >= 128 && fullGroups <= 352;
        const uint64_t phaseGroups = compactPhase ? fullGroups * 2 : fullGroups;
        const uint32_t limit = limits.maxComputeWorkGroupCount[0];
        const uint64_t phaseX = std::min<uint64_t>(phaseGroups, limit);
        uint64_t phaseY = 0;
        if (phaseX) { phaseY = (phaseGroups - 1) / phaseX + 1; }
        // Short reductions can also amortize packing when the phase grid fills the device.
        const bool shortPacked = params.k % 64 == 0 && params.count / 1024 >= 256 && params.count / 1024 <= limit
            && patch.transformShared;
        const bool phaseEligible = params.ow % 2 == 0 && area % 64 == 0 && params.c % 32 == 0 && (params.k >= 128 || shortPacked) && phaseX && phaseY <= limits.maxComputeWorkGroupCount[1]
            && phaseX * phaseY <= UINT32_MAX && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 12288
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
            && uint64_t(params.h) == uint64_t(params.oh) * 2 && uint64_t(params.w) == uint64_t(params.ow) * 2
            && (uint64_t(UINT32_MAX) + 1 - params.aOffset) / params.c / 9 >= params.k
            && (uint64_t(UINT32_MAX) + 1 - params.bOffset) / params.n / params.k >= area
            && uint64_t(params.cOffset) + params.count <= uint64_t(UINT32_MAX) + 1
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange;
        if (phaseEligible)
        {
            if (implementation < 0) { return chooseImplementation(2, true, uint32_t(context->asynchronous) << 2); }
            if (implementation == 1)
            {
                auto stage = params;
                // Repack on every call. Bound temporary storage to twice the output size and preserve the direct fallback.
                const uint64_t pairs = uint64_t(params.c) * params.k;
                const uint64_t packedBytes = pairs * 9 * sizeof(float);
                const uint32_t packedGroups = params.count / 1024;
                if (params.k % 64 == 0 && packedGroups >= 256 && packedGroups <= limit && pairs / 128 <= limit
                    && packedBytes <= uint64_t(params.count) * 2 * sizeof(float) && packedBytes <= limits.maxStorageBufferRange && limits.maxComputeSharedMemorySize >= 16384)
                {
                    vkdnnMemory_t scratch = nullptr;
                    auto status = packStrideWeights(context, x, w, params, params.aOffset, scratch);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    if (scratch)
                    {
                        vkdnnMemory_t packed[] = { scratch, w, y };
                        stage.op = uint32_t(CONV_OP_FUSED_TAIL);
                        stage.aOffset = 0;
                        return dispatchBuffers(context, packed, 3, convolutionDxStridePackedPhaseSpirv, &stage, sizeof(stage), packedGroups, 1);
                    }
                }
                stage.op = uint32_t(CONV_OP_FUSED_WIDE);
                if (compactPhase) { return dispatchBuffers(context, buffers, 3, convolutionDxStrideCompactPhaseSpirv, &stage, sizeof(stage), uint32_t(phaseX), uint32_t(phaseY)); }
                return dispatchBuffers(context, buffers, 3, convolutionDxStrideOrderedPhaseSpirv, &stage, sizeof(stage), uint32_t(phaseX), uint32_t(phaseY));
            }
        }
        auto stage = params;
        stage.op = CONV_OP_DX_STRIDE2;
        uint32_t groups = params.count / 256;
        if (params.oh * params.ow % 32 == 0 && params.k >= 128)
        {
            stage.op = uint32_t(CONV_OP_DW_PACKED);
            groups /= 2;
        }
        vkdnnMemory_t dxBuffers[] = { x, w, y, y };
        if ((groups - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1]) { return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1); }
    }
    if ((sameFive || strideTwoFive) && !(sameFive && params.k == 1 && params.w % 4 == 0) && params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)))
    {
        bool fourSlices = strideTwoFive && params.c == 3 && params.k >= 32 && params.k <= 128
            && params.w % 32 == 0 && params.h % 2 == 0 && params.ow == params.w / 2 && params.oh == params.h / 2;
        uint64_t fourSliceGroups = uint64_t(params.n) * params.c * (params.ow / 16) * params.oh;
        if (fourSlices && fourSliceGroups <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (implementation < 0) { return chooseImplementation(3); }
            if (implementation == 2) { return dispatchBuffers(context, buffers, 3, convolutionDxSplitChannelsSpirv, &params, sizeof(params), uint32_t(fourSliceGroups), 1); }
        }
        uint64_t groups = uint64_t(params.n) * ((params.c + 3) / 4) * ((params.w + 31) / 32) * ((params.h + 7) / 8);
        bool splitChannels = false;
        if (strideTwoFive)
        {
            splitChannels = params.k >= 32 && params.ow % 32 == 0;
            groups = uint64_t(params.n) * params.c * ((params.ow + 31) / 32) * (splitChannels ? params.oh : (params.oh + 1) / 2);
        }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (groups - 1) / limit + 1;
        if (rows <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(groups, limit)), uint32_t(rows), uint32_t(splitChannels)); }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.kh == 5 && params.kw == 5 && ((params.ph == 2 && params.pw == 2) || (params.ph == 0 && params.pw == 0)) && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0)
    {
        uint64_t tiles = uint64_t(params.n) * ((params.k + 15) / 16) * ((params.ow + 31) / 32) * ((params.oh + 1) / 2);
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (tiles - 1) / limit + 1;
        if (rows <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(tiles, limit)), uint32_t(rows)); }
        }
    }
    uint64_t fiveGroups = uint64_t(params.n) * params.k * params.oh * ((uint64_t(params.ow) + 15) / 16);
    if (fullFive && params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_DIRECT) && fiveGroups <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        if (implementation < 0) { return chooseImplementation(); }
        if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(fiveGroups), 1); }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.k == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == 5 && params.kw == 5 && ((params.ph == 4 && params.pw == 4) || (params.ph == 2 && params.pw == 2)) && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
        && params.w % 4 == 0 && params.alpha != 0 && (uint64_t(params.count) + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        if (implementation < 0) { return chooseImplementation(); }
        if (implementation != 0)
        {
            auto direct = params;
            direct.op = uint32_t(CONV_OP_DIRECT_TILE);
            return dispatchBuffers(context, buffers, 3, convolutionSpirv, &direct, sizeof(direct), ((params.count / 4 - 1) / 64) + 1, 1);
        }
    }
    return std::nullopt;
}

DispatchResult CandidateExecution::tryGradientTransforms(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers)
{
    if (params.nan == uint32_t(CONV_ALGO_DIRECT_FALLBACK) && params.alpha != 0)
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_GATHER);
        uint64_t groups = (uint64_t(params.count) + 63) / 64;
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (groups - 1) / limit + 1;
        if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
        vkdnnMemory_t fusedBuffers[] = { x, w, y, y };
        return dispatchBuffers(context, fusedBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows));
    }
    if (params.nan == uint32_t(CONV_ALGO_FFT) || params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM))
    {
        uint64_t width = 1, height = 1;
        uint64_t firstWidth = params.w, firstHeight = params.h, secondWidth = params.kw, secondHeight = params.kh;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData))
        {
            firstWidth = params.ow;
            firstHeight = params.oh;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
        {
            secondWidth = params.ow;
            secondHeight = params.oh;
        }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM))
        {
            if (params.kh > 5 || params.kw > 5) { return vkdnnErrorNotSupported; }
            firstWidth = 8 + params.kw - 1;
            firstHeight = 8 + params.kh - 1;
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
            {
                secondWidth = 8;
                secondHeight = 8;
            }
        }
        while (width < firstWidth + secondWidth - 1) { width *= 2; }
        while (height < firstHeight + secondHeight - 1) { height *= 2; }
        if (width * height > 1024) { return vkdnnErrorNotSupported; }
        uint64_t planes = uint64_t(params.n) * params.k;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { planes = uint64_t(params.n) * params.c; }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { planes = uint64_t(params.k) * params.c; }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM) && params.op == uint32_t(ConvolutionOperation::Forward)) { planes *= uint64_t((params.oh + 7) / 8) * ((params.ow + 7) / 8); }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM) && params.op == uint32_t(ConvolutionOperation::BackwardData)) { planes *= uint64_t((params.h + 7) / 8) * ((params.w + 7) / 8); }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (planes - 1) / limit + 1;
        if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
        return dispatchBuffers(context, buffers, 3, convolutionFftSpirv, &params, sizeof(params), uint32_t(std::min(planes, uint64_t(limit))), uint32_t(rows));
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && params.alpha != 0)
    {
        uint64_t tiles = uint64_t((params.oh + 1) / 2) * ((params.ow + 1) / 2);
        uint64_t transformedTiles = tiles * params.n * (uint64_t(params.c) + params.k);
        uint32_t partitions = 32;
        if (tiles * params.n >= 2048) { partitions = 128; }
        uint64_t blocks = (tiles * params.n + 31) / 32;
        const auto& limits = context->properties.limits;
        bool padPaired = (params.ph == 2 || params.pw == 2) && blocks >= 32 && limits.maxComputeSharedMemorySize >= 49152 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        if ((params.ph == 2 || params.pw == 2) && blocks >= 32)
        {
            if (implementation < 0) { return chooseImplementation(3); }
            if (implementation == 1) { partitions = padPaired ? uint32_t((blocks + 3) / 4) : 16; }
            if (implementation == 2) { partitions = 32; }
        }
        if (blocks > 0)
        {
            uint64_t blocksPerPartition = (blocks + partitions - 1) / partitions;
            partitions = uint32_t(std::max<uint64_t>(2, (blocks + blocksPerPartition - 1) / blocksPerPartition));
        }
        bool extraPaired = params.ph < 2 && params.pw < 2 && blocks >= 32 && limits.maxComputeSharedMemorySize >= 49152 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        const bool shortSpan = blocks <= 128;
        const uint64_t fusedPartitions = (blocks + (shortSpan ? 1 : 3)) / (shortSpan ? 2 : 4);
        bool fused = blocks >= 32 && params.fc == params.c && params.groups == 1 && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1
            && params.mode == VKDNN_CROSS_CORRELATION && limits.maxComputeSharedMemorySize >= 36864;

        // A component panel requires complete 32-sample blocks and eight-channel vectors.
        const bool componentPanel = patch.componentPanel && blocks < 32 && partitions > 1 && uint64_t(partitions) * 32 == tiles * params.n;
        // Combine four blocks before writing partial filters when at least two partitions remain.
        if (componentPanel && partitions >= 8 && partitions % 4 == 0) { partitions /= 4; }

        // Full channel panels allow each input transform to serve multiple channel blocks.
        uint32_t passes = blocks >= 8 ? 8u : 4u;
        const bool longPanel = blocks >= 512 && params.c % 64 == 0 && params.k % 64 == 0;
        if (longPanel)
        {
            // Bound partial writes by assigning several complete blocks to each panel.
            for (uint32_t width = 48; width >= 8; --width)
            {
                if (blocks % width == 0 && (blocks / width) * (params.c / 64) * (params.k / 64) * 16 >= 512)
                {
                    passes = width;
                    break;
                }
            }
        }
        const uint64_t productGroups = uint64_t(params.c / 64) * (params.k / 64) * 16 * (blocks / passes);
        const uint64_t partialElements = uint64_t(params.c) * params.k * 16 * (blocks / passes);
        const uint64_t transformedElements = transformedTiles * 16;
        const uint64_t capacity = limits.maxStorageBufferRange / sizeof(float);
        const uint64_t gridLimit = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
        const bool productEligible = blocks >= 4 && blocks % passes == 0 && tiles * params.n == blocks * 32
            && (longPanel || (params.c >= 128 && params.k >= 128)) && params.c % 64 == 0 && params.k % 64 == 0 && params.ph == 1 && params.pw == 1 && params.kh == 3 && params.kw == 3 && params.groups == 1
            && params.mode == VKDNN_CROSS_CORRELATION && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
            && patch.transformProduct
            && productGroups > 0 && productGroups <= gridLimit && productGroups <= UINT32_MAX - limits.maxComputeWorkGroupCount[0] && (longPanel || partialElements <= uint64_t(params.count) * partitions)
            && transformedElements <= capacity && partialElements <= capacity - transformedElements
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        bool paired = fused && limits.maxComputeSharedMemorySize >= 49152
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        int extraIndex = 1 + int(fused) + int(paired);

        // Keep all existing algorithms in the measured set, including the original unfused implementation.
        const int productIndex = extraIndex + int(extraPaired);
        // F(4,3) reduces the number of transformed components per output pixel.
        // Keep F(2,3) and the other candidates in the measured set.
        const bool narrow = narrowConvolution(context, x, w, y, params, true) == vkdnnSuccess;
        const bool wideEligible = wideFilter(context, x, w, y, params, true) == vkdnnSuccess;
        const int wideIndex = productIndex + int(productEligible);
        const bool useProduct = productEligible && implementation == productIndex;
        if (useProduct)
        {
            partitions = uint32_t(blocks / passes);
        }
        const int narrowIndex = wideIndex + int(wideEligible);
        if ((fused || extraPaired || productEligible || wideEligible || narrow) && implementation < 0)
        {
            return chooseImplementation(narrowIndex + int(narrow), false, (uint32_t(productEligible) << 2) | ((uint32_t(narrow) << 4) | (uint32_t(wideEligible) << 3)));
        }
        if ((wideEligible && implementation == wideIndex) || (narrow && implementation == narrowIndex))
        {
            auto status = implementation == narrowIndex ? narrowConvolution(context, x, w, y, params, false) : wideFilter(context, x, w, y, params, false);
            if (status == vkdnnErrorMemoryAllocation || status == vkdnnErrorNotSupported)
            {
                return convolutionCandidate(context, x, w, y, params, splits, 0);
            }
            return status;
        }
        extraPaired = extraPaired && implementation == extraIndex;
        if (extraPaired)
        {
            partitions = uint32_t((blocks + 3) / 4);
        }
        fused = fused && implementation != 0 && !extraPaired && !useProduct;
        paired = paired && implementation == 2 && !useProduct;
        padPaired = (padPaired && implementation == 1) || extraPaired;
        if (fused) { partitions = uint32_t(fusedPartitions); }

        // Fused kernels read the image and dY directly. Only reserve their partial filters.
        const uint64_t partialBase = fused || padPaired ? 0 : transformedElements;
        const uint64_t elements = partialBase + (useProduct ? partialElements : uint64_t(params.count) * partitions);
        if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
        const size_t bytes = size_t(elements) * sizeof(float);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto stage = params;

        vkdnnMemory_t transformedBuffers[] = { x, w, context->convolutionPartial, context->convolutionPartial };
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto dispatchStage = [&](uint64_t elements)
        {
            uint64_t groups = (elements + 63) / 64, rows = (groups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            const vkdnn::ShaderBinary* code = convolutionImplicitBackwardSpirv;

            if (stage.op == uint32_t(CONV_OP_DW_PRODUCT))
            {
                code = convolutionDwProductSpirv;
            }
            if (stage.op == uint32_t(CONV_OP_DW_FOLD))
            {
                code = convolutionDwFoldSpirv;
            }
            if (componentPanel && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = convolutionDwComponentBlockSpirv;
            }
            if (padPaired && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = convolutionDwPadPairedSpirv;
            }
            if (fused && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = shortSpan ? convolutionDwWinogradFusedSpirv : convolutionDwFusedSpirv;
                if (paired)
                {
                    code = shortSpan ? convolutionDwWinogradFusedPairedSpirv : convolutionDwPairedSpirv;
                }
            }
            return dispatchBuffers(context, transformedBuffers, 4, code, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows), stage.op == uint32_t(CONV_OP_DW_PRODUCT) ? passes : 0);
        };
        stage.op = uint32_t(CONV_OP_TRANSFORM_INPUT);
        auto status = vkdnnSuccess;
        if (!fused && !padPaired) { status = dispatchStage(transformedTiles); }
        if (status != vkdnnSuccess) { return status; }
        stage.op = useProduct ? CONV_OP_DW_PRODUCT : CONV_OP_PRODUCT_OUTPUT;
        stage.groups = partitions;
        stage.cOffset = uint32_t(partialBase);
        const uint32_t outputBlocks = (paired || padPaired) ? (params.k + 15) / 16 : (params.k + 7) / 8;
        status = dispatchStage(useProduct ? productGroups * 64 : uint64_t((params.c + 7) / 8) * outputBlocks * partitions * 64);
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        stage.op = useProduct ? CONV_OP_DW_FOLD : CONV_OP_FOLD_OUTPUT;
        // The filter reduction uses fc for the partial buffer offset in floats.
        if (!useProduct) { stage.fc = uint32_t(partialBase); }
        stage.groups = partitions;
        transformedBuffers[2] = y;
        return dispatchStage(useProduct ? params.count / 9 : params.count);
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == CONV_ALGO_POINT_DW_SUBGROUP)
    {
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = CONV_ALGO_GATHER;
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        const auto grid = pointDwSubgroupGrid(context, params);
        if (!grid) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, grid->bytes); error != vkdnnSuccess) { return error; }
        auto stage = params;
        stage.nan = grid->parts;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial };
        auto status = dispatchBuffers(context, partialBuffers, 3, convolutionPointDwSubgroupSpirv,
            &stage, sizeof(stage), grid->groupsX, grid->groupsY);
        if (status != vkdnnSuccess) { return status; }
        stage.op = uint32_t(CONV_OP_REDUCE);
        vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
        return dispatchBuffers(context, finalBuffers, 3, convolutionPointDwSubgroupSpirv,
            &stage, sizeof(stage), grid->mergeX, grid->mergeY);
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.alpha != 0)
    {
        bool selected = false;
        auto status = convolutionDwStrideDirectWide(context, x, w, y, params, selected);
        if (selected) { return status; }
    }
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (params.nan == uint32_t(CONV_ALGO_DX_GATHER) || params.nan == uint32_t(CONV_ALGO_DX_PACKED) || params.nan == uint32_t(CONV_ALGO_DW_DIRECT) || params.nan == uint32_t(CONV_ALGO_DW_WIDE) || params.nan == uint32_t(CONV_ALGO_DW_SLIM)) && params.alpha != 0)
    {
        uint64_t indexElements = 0;
        if (params.nan == uint32_t(CONV_ALGO_DW_SLIM)) { indexElements = uint64_t(params.kh) * params.kw * params.oh * params.ow; }
        bool deterministic = params.nan == uint32_t(CONV_ALGO_DX_PACKED) || params.nan == uint32_t(CONV_ALGO_DW_WIDE);
        uint32_t partitions = 32;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { partitions = 8; }
        else if (deterministic && params.count >= 65536)
        {
            uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
            partitions = uint32_t(std::min<uint64_t>(32, (reduction + 255) / 256));
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.c % 4 == 0 && params.k % 2 == 0 && params.oh * params.ow % 64 == 0)
        {
            uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
            if (reduction % 256 == 0) { partitions = uint32_t(std::min<uint64_t>(partitions, reduction / 256)); }
        }
        const uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
        bool shortStrideDw = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 3 && params.kw == 3
            && params.sh == 2 && params.sw == 2 && params.c % 32 == 0 && params.k % 32 == 0 && params.ow % 8 == 0
            && reduction <= 16 * 128 && reduction % (16 * 16) == 0;
        if (shortStrideDw)
        {
            partitions = 16;
        }
        uint64_t partialElements = params.count;
        if (deterministic) { partialElements *= partitions; }
        if (indexElements + partialElements > UINT32_MAX) { return vkdnnErrorNotSupported; }
        size_t bytes = size_t(indexElements + partialElements) * sizeof(uint32_t);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto stage = params;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial, context->convolutionPartial };
        auto dispatchStage = [&](uint64_t groups)
        {
            uint64_t rows = (groups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, partialBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows));
        };
        stage.op = CONV_OP_CLEAR_GRADIENT;
        auto status = dispatchStage((uint64_t(params.count) + 63) / 64);
        if (status != vkdnnSuccess) { return status; }
        if (indexElements)
        {
            stage.op = uint32_t(CONV_OP_PARTIAL);
            stage.nan = CONV_ALGO_DW_DIRECT;
            status = dispatchStage((indexElements + 63) / 64);
            if (status != vkdnnSuccess) { return status; }
        }
        stage = params;
        stage.op = uint32_t(CONV_OP_DW_VECTOR);
        stage.cOffset = partitions;
        uint64_t groups = uint64_t((params.k + 15) / 16) * ((params.fc * params.kh * params.kw + 15) / 16);
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.c % 32 == 0 && params.k % 32 == 0 && params.ow % 8 == 0 && (params.n * params.oh * params.ow) % (partitions * 16) == 0)
        {
            stage.op = uint32_t(CONV_OP_DW_GROUP);
            groups = uint64_t(params.k / 32) * (params.c / 32) * 9;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && routes.matchesSquare(1, 1, 0) && params.c % 4 == 0 && params.k % 2 == 0 && params.oh * params.ow % 64 == 0 && uint64_t(params.n) * params.oh * params.ow >= partitions * 256 && (params.n * params.oh * params.ow) % (partitions * 64) == 0)
        {
            stage.op = uint32_t(CONV_OP_DW_PANEL_WIDE);
            groups = uint64_t(params.c / 4) * (params.k / 2);
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.c == 3 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.k % 4 == 0
            && (uint64_t(params.oh) * params.ow) % 64 == 0 && reduction % (partitions * 64) == 0)
        {
            stage.op = uint32_t(CONV_OP_RGB_PANEL);
            groups = uint64_t(params.k / 4) * 9;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardData))
        {
            stage.op = uint32_t(CONV_OP_DW_ROWS);
            groups = uint64_t(params.n) * ((params.c + 15) / 16) * ((params.h * params.w + 15) / 16);
            partitions = 8;
        }
        // An incomplete 32-channel tile can still use full 16-channel panels. Keep the original 32 reduction partitions.
        const bool slim = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1 && params.c == params.fc && params.c % 16 == 0 && params.c % 32 != 0 && params.k % 32 == 0 && partitions == 32 && reduction <= UINT32_MAX && reduction % (32 * 32) == 0 && uint64_t(params.n) * params.h * params.w <= (UINT32_MAX - params.aOffset) / params.c && reduction <= (UINT32_MAX - params.bOffset) / params.k && params.count <= UINT32_MAX - params.cOffset && params.ow % 32 == 0 && context->properties.limits.maxComputeSharedMemorySize >= 6272 && context->preserveFloat32 && params.count / 16 / 32 <= limit / 32;
        const bool rgbPanel = stage.op == uint32_t(CONV_OP_RGB_PANEL) && params.mode == VKDNN_CROSS_CORRELATION && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
            && partitions == 32 && params.k % 16 == 0 && reduction <= UINT32_MAX && reduction % (32 * 64 * 2) == 0 && params.fc == params.c
            && uint64_t(params.n) * params.h * params.w <= (UINT32_MAX - params.aOffset) / params.c && reduction <= (UINT32_MAX - params.bOffset) / params.k
            && params.count <= UINT32_MAX - params.cOffset && context->preserveFloat32 && context->properties.limits.maxComputeSharedMemorySize >= 16 * 3 * 72 * sizeof(float)
            && params.k / 16 <= limit / (9 * 32);
        if (rgbPanel)
        {
            status = dispatchBuffers(context, partialBuffers, 3, convolutionDwStrideRgbPanelSpirv, &stage, sizeof(stage), params.k / 16 * 9 * 32, 1);
        }
        else if (slim)
        {
            status = dispatchBuffers(context, partialBuffers, 3, convolutionDwStrideSlimSpirv, &stage, sizeof(stage), params.count / 16 / 32 * 32, 1);
        }
        else
        {
            status = dispatchStage(groups * partitions);
        }
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        if (deterministic)
        {
            stage.op = uint32_t(CONV_OP_REDUCE);
            stage.nan = partitions;
            stage.aOffset = 0;
            vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
            uint32_t finalGroups = params.count;
            if (slim || rgbPanel)
            {
                stage.op = uint32_t(CONV_OP_MERGE_COMPACT);
                finalGroups /= 4;
            }
            if (partitions < 32) { finalGroups = (params.count + 63) / 64; }
            uint32_t rows = (finalGroups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, finalBuffers, 3, convolutionSpirv, &stage, sizeof(stage), std::min(limit, finalGroups), rows);
        }
        stage.op = uint32_t(CONV_OP_MERGE);
        partialBuffers[0] = context->convolutionPartial;
        partialBuffers[2] = y;
        return dispatchStage((uint64_t(params.count) + 63) / 64);
    }
    return std::nullopt;
}

}    //namespace vkdnn::convolution
