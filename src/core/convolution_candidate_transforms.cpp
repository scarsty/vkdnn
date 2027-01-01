#include "convolution_candidate.h"
using namespace vkdnn;
namespace vkdnn::convolution
{
DispatchResult CandidateExecution::tryWinograd(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers)
{
    if ((params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == uint32_t(CONV_ALGO_FORWARD_WINOGRAD) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE))) || (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        auto transformed = winogradImageParams(params, buffers, 1, 1);
        uint64_t batches = transformed.count / (uint64_t(transformed.k) * transformed.oh * transformed.ow);
        uint64_t tiles = batches * transformed.k * ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
        if ((tiles + 63) / 64 > context->properties.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        const bool usePanelTransform = params.op == uint32_t(ConvolutionOperation::Forward) ? params.nan == CONV_ALGO_FORWARD_PANEL_WIDE : params.nan == CONV_ALGO_FORWARD_PANEL;
        if (usePanelTransform && params.alpha != 0)
        {
            transformed.n = uint32_t(batches);
            uint64_t inputTiles = batches * transformed.fc * ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
            uint64_t kernelTiles = uint64_t(transformed.k) * transformed.fc;
            bool snapshotInput = buffers[0] == buffers[2];
            uint64_t padTiles = ((uint64_t(transformed.ow) + 1) / 2) * ((uint64_t(transformed.oh) + 1) / 2);
            uint64_t padGroups = batches * ((transformed.k + 15) / 16) * ((padTiles + 15) / 16);
            bool localInput = ((params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)) || (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))) && !snapshotInput
                && params.groups == 1 && padGroups <= context->properties.limits.maxComputeWorkGroupCount[0]
                && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1
                && params.mode == VKDNN_CROSS_CORRELATION && context->properties.limits.maxComputeSharedMemorySize >= 24584u
                && context->properties.limits.maxComputeWorkGroupInvocations >= 256
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 256;
            transformed.groups = snapshotInput ? 1 : 0;
            bool padLocal = !snapshotInput && padGroups <= context->properties.limits.maxComputeWorkGroupCount[0] && context->properties.limits.maxComputeSharedMemorySize >= 24584 && context->properties.limits.maxComputeWorkGroupInvocations >= 256 && context->properties.limits.maxComputeWorkGroupSize[0] >= 256;
            bool dxF43 = false;
            uint64_t f43Tiles = uint64_t(transformed.ow / 4) * (transformed.oh / 4);
            uint64_t f43Groups = batches * ((transformed.k + 7) / 8) * ((f43Tiles + 15) / 16);
#ifdef VKDNN_HXGD_F43
            // F(4,3) uses rounded thirds. Keep the dyadic F(2,3) candidates for short AMD reductions.
            dxF43 = patch.allowF43 && localInput && params.op == uint32_t(ConvolutionOperation::BackwardData) && context->preserveFloat32 && f43Tiles >= 16
                && (transformed.ow | transformed.oh) % 4 == 0 && transformed.k % 2 == 0
                && context->properties.limits.maxComputeSharedMemorySize >= 27656u
                && context->properties.limits.maxComputeWorkGroupInvocations >= 288
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 288
                && f43Groups <= context->properties.limits.maxComputeWorkGroupCount[0];
#endif
            int padIndex = 1 + int(localInput) + int(dxF43);
            const uint64_t registerGroups = batches * ((uint64_t(transformed.k) + 3) / 4) * ((padTiles + 63) / 64);
            const bool canRegister = (params.op == uint32_t(ConvolutionOperation::Forward) || params.op == uint32_t(ConvolutionOperation::BackwardData)) && localInput && padLocal && transformed.fc <= 4
                && registerGroups <= context->properties.limits.maxComputeWorkGroupCount[0];
            const int registerIndex = padIndex + 2 * int(padLocal);
            const int imageIndex = registerIndex + int(canRegister);
            const bool narrow = narrowConvolution(context, x, w, y, params, true) == vkdnnSuccess;
            // Preserve other public algorithms for Find. Small Winograd images
            // otherwise spend more time measuring alternatives than executing this tile.
            if (narrow && ((padLocal && patch.narrowPadded) || (patch.narrowSplit && splitSpatialTile(params))))
            {
                auto status = narrowConvolution(context, x, w, y, params, false);
                if (status != vkdnnErrorMemoryAllocation && status != vkdnnErrorNotSupported)
                {
                    return status;
                }
            }
            // Narrow channel tiles and wide transforms can both fit. Let the
            // tuner compare them when their eligibility overlaps.
            const bool wide = wideImage(context, x, w, y, params, true) == vkdnnSuccess;
            const bool imageEligible = narrow || wide;
            if ((localInput || padLocal || imageEligible) && implementation < 0)
            {
                return chooseImplementation(imageIndex + int(narrow) + int(wide), canRegister && transformed.ow % 2 == 0, (uint32_t(narrow) << 4) | (uint32_t(localInput) << 5) | (uint32_t(padLocal) << 6) | (uint32_t(canRegister) << 7) | (uint32_t(dxF43) << 8));
            }
            if (imageEligible && implementation >= imageIndex)
            {
                auto status = narrow && implementation == imageIndex ? narrowConvolution(context, x, w, y, params, false) : wideImage(context, x, w, y, params, false);
                if (status == vkdnnErrorMemoryAllocation || status == vkdnnErrorNotSupported)
                {
                    return convolutionCandidate(context, x, w, y, params, splits, 0);
                }
                return status;
            }
            const bool registerTile = canRegister && implementation == registerIndex;
            bool transposeKernel = padLocal && implementation == padIndex + 1;
            padLocal = padLocal && (implementation == padIndex || transposeKernel);
            localInput = padLocal || (localInput && implementation != 0);
            dxF43 = dxF43 && implementation == 2;
            uint64_t elements = dxF43 ? kernelTiles * 36 : inputTiles * (snapshotInput ? 32 : 16) + kernelTiles * 16;
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (elements > UINT32_MAX || (inputTiles + 63) / 64 > limit || (kernelTiles + 63) / 64 > limit) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(float);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto stage = transformed;
            stage.op = uint32_t(CONV_OP_TRANSFORM);
            stage.cOffset = 0;
            vkdnnMemory_t transformBuffers[] = { buffers[0], buffers[1], context->convolutionPartial };
            auto status = vkdnnSuccess;
            if (dxF43)
            {
                status = dispatchBuffers(context, transformBuffers, 3, convolutionDxF43WeightsSpirv,
                    &stage, sizeof(stage), uint32_t((kernelTiles + 63) / 64), 1);
                if (status != vkdnnSuccess) { return status; }
                vkdnnMemory_t productBuffers[] = { context->convolutionPartial, buffers[1], buffers[2], buffers[0] };
                return dispatchBuffers(context, productBuffers, 4, convolutionDxF43Spirv,
                    &transformed, sizeof(transformed), uint32_t(f43Groups), 1);
            }
            if (!localInput) { status = dispatchBuffers(context, transformBuffers, 3, convolutionTileSpirv, &stage, sizeof(stage), uint32_t((inputTiles + 63) / 64), 1); }
            if (status != vkdnnSuccess) { return status; }
            stage.op = uint32_t(CONV_OP_PRODUCT);

            // A full 16x16 dX panel transforms one filter per lane directly into shared memory.
            const bool localWeights = padLocal && transformed.nan == WINOGRAD_WEIGHTS_DX && transformed.c % 16 == 0 && transformed.k % 16 == 0
                && transformed.c >= 128 && transformed.k >= 128 && patch.localWeights;
            if (!localWeights)
            {
                status = dispatchBuffers(context, transformBuffers, 3, convolutionTileSpirv, &stage, sizeof(stage), uint32_t((kernelTiles + 63) / 64), 1);
                if (status != vkdnnSuccess) { return status; }
            }
            transformed.op = uint32_t(CONV_OP_FOLD);
            vkdnnMemory_t productBuffers[] = { context->convolutionPartial, buffers[1], buffers[2], buffers[0] };
            if (localInput)
            {
                if (registerTile)
                {
                    if (!scalarOutput && (transformed.ow | transformed.cOffset) % 2 == 0)
                    {
                        return dispatchBuffers(context, productBuffers, 4, padLocalRegisterVec2Spirv, &transformed, sizeof(transformed), uint32_t(registerGroups), 1, PAD_REGISTER_TILE_2X2);
                    }
                    return dispatchBuffers(context, productBuffers, 4, padLocalRegisterSpirv, &transformed, sizeof(transformed), uint32_t(registerGroups), 1, PAD_REGISTER_TILE_2X2);
                }
                if (padLocal)
                {
                    uint32_t layout = transposeKernel ? PAD_WEIGHTS_TRANSPOSED : PAD_WEIGHTS_STANDARD;
                    if (localWeights) { layout = transposeKernel ? PAD_WEIGHTS_LOCAL_TRANSPOSED : PAD_WEIGHTS_LOCAL; }
                    return dispatchBuffers(context, productBuffers, 4, padLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1, layout);
                }
                if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { return dispatchBuffers(context, productBuffers, 4, convolutionDxLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1); }
                return dispatchBuffers(context, productBuffers, 4, convolutionFwdLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1);
            }
            uint64_t spatialTiles = ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
            tiles = batches * ((transformed.k + 3) / 4) * ((spatialTiles + 15) / 16) * 64;
            if (tiles / 64 > limit) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, productBuffers, 4, convolutionWinogradSpirv, &transformed, sizeof(transformed), uint32_t(tiles / 64), 1);
        }
        return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &transformed, sizeof(transformed), uint32_t((tiles + 63) / 64), 1);
    }
    return std::nullopt;
}

DispatchResult CandidateExecution::tryForwardTiles(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers)
{
    if (params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) || params.nan == uint32_t(CONV_ALGO_FORWARD_STRIDE2) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH)))
    {
        constexpr uint32_t stridePanelSpatial = 64, stridePanelOutputs = 32;
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t plane = uint64_t(params.h) * params.w;
        const uint64_t spatialGroups = (area + stridePanelSpatial - 1) / stridePanelSpatial * params.n;
        const uint64_t xLimit = UINT32_MAX - params.aOffset;
        const uint64_t wLimit = UINT32_MAX - params.bOffset;
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
            && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1
            && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2
            && area % 32 == 0 && context->preserveFloat32)
        {
            const uint64_t grid = params.count / 8 / 32;
            if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
                && params.k <= wLimit / 27 && plane <= xLimit / 3 / params.n && params.count <= UINT32_MAX - params.cOffset)
            {
                return dispatchBuffers(context, buffers, 3, convolutionStrideForwardRgbSpirv, &params, sizeof(params), uint32_t(grid), 1);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.mode == VKDNN_CROSS_CORRELATION && params.groups == 1 && params.alpha != 0 && params.fc == params.c
            && routes.matchesSquare(3, 2, 1) && params.dh == 1 && params.dw == 1
            && params.h == 2 * uint64_t(params.oh) && params.w == 2 * uint64_t(params.ow)
            && area <= UINT32_MAX && plane <= UINT32_MAX && params.n && params.c >= 16
            && plane <= xLimit / params.n / params.c && params.k && params.k <= wLimit / 9 / params.c
            && params.count <= UINT32_MAX - params.cOffset && spatialGroups && spatialGroups <= limits.maxComputeWorkGroupCount[0]
            && (params.k + stridePanelOutputs - 1) / stridePanelOutputs <= limits.maxComputeWorkGroupCount[1] && context->preserveFloat32
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
            && limits.maxComputeSharedMemorySize >= 16 * (stridePanelSpatial + stridePanelOutputs) * sizeof(float)
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            if (implementation < 0) { return chooseImplementation(); }
            const bool usePanel = implementation == 1;
            if (usePanel)
            {
                auto stage = params;
                stage.op = uint32_t(CONV_OP_SCALAR_WIDE);
                const uint64_t panels = spatialGroups * (params.k / stridePanelOutputs);
                uint32_t lanes = 0;
                if ((patch.wideBlock || (area % stridePanelSpatial == 0 && params.c >= 128))
                    && params.c % 32 == 0 && params.k % 64 == 0
                    && panels <= 336 && limits.maxComputeSharedMemorySize >= 12288) { lanes = 128; }
                else if (area % stridePanelSpatial == 0 && params.c < 128 && params.c % 32 == 0 && params.k % 64 == 0
                    && panels >= 512 && limits.maxComputeSharedMemorySize >= 8192 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256) { lanes = 256; }
                if (lanes && params.c % 32 == 0 && limits.maxComputeSharedMemorySize >= 32 * (stridePanelSpatial + lanes / 4) * sizeof(float))
                {
                    const uint64_t pairs = uint64_t(params.c) * params.k;
                    const uint64_t bytes = pairs * 9 * sizeof(float);
                    if (pairs / 128 <= limits.maxComputeWorkGroupCount[0] && bytes <= limits.maxStorageBufferRange && bytes <= plane * params.n * params.c * 2 * sizeof(float))
                    {
                        vkdnnMemory_t panel = nullptr;
                        auto status = packStrideWeights(context, w, x, params, params.bOffset, panel);
                        if (status != vkdnnSuccess)
                        {
                            return status;
                        }
                        if (panel)
                        {
                            vkdnnMemory_t packed[] = { x, panel, y };
                            stage.op = uint32_t(CONV_OP_SCALAR_TAIL);
                            stage.bOffset = 0;
                            return dispatchBuffers(context, packed, 3, convolutionStrideForwardPackedSpirv, &stage, sizeof(stage), uint32_t(spatialGroups), params.k / (lanes / 4), lanes);
                        }
                    }
                }
                if (lanes) { return dispatchBuffers(context, buffers, 3, convolutionStrideForwardBlockSpirv, &stage, sizeof(stage), uint32_t(spatialGroups), params.k / (lanes / 4), lanes); }
                // The generic panel masks reads and stores for the final partial channel tile.
                const uint32_t outputBlocks = (params.k + stridePanelOutputs - 1) / stridePanelOutputs;
                return dispatchBuffers(context, buffers, 3, convolutionStrideForwardPanelSpirv,
                    &stage, sizeof(stage), uint32_t(spatialGroups), outputBlocks);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.groups == 1 && params.alpha != 0 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.c % 8 == 0 && params.k % 8 == 0 && params.oh * params.ow % 64 == 0)
        {
            uint64_t groups = uint64_t(params.n) * (params.oh * params.ow / 64) * (params.k / 8);
            if (groups <= context->properties.limits.maxComputeWorkGroupCount[0])
            {
                auto stage = params;
                // Three resident tap rows, each holding 3 x C x 8 weights in 1024 shared elements.
                stage.op = params.c <= 1024 / (3 * 8) ? CONV_OP_IMPLICIT_DX_WIDE : CONV_OP_DX_WIDE;
                vkdnnMemory_t tiledBuffers[] = { x, w, y, y };
                return dispatchBuffers(context, tiledBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(groups), 1, stage.op == CONV_OP_IMPLICIT_DX_WIDE ? params.c : 0);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.groups == 1 && params.alpha != 0 && routes.matchesSquare(1, 1, 0) && params.c % 8 == 0 && params.k % 2 == 0 && params.h * params.w % 128 == 0)
        {
            auto stage = params;
            stage.op = uint32_t(CONV_OP_DX_PACKED);
            uint64_t groups = uint64_t(params.n) * (params.h * params.w / 128) * ((params.k + 7) / 8);
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (groups <= limit)
            {
                vkdnnMemory_t pointBuffers[] = { x, w, y, y };
                return dispatchBuffers(context, pointBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(groups), 1);
            }
        }
        auto tiled = params;
        tiled.op = uint32_t(CONV_OP_DW_PANEL);
        uint64_t batches = params.count / (uint64_t(params.k) * params.oh * params.ow);
        uint64_t tileGroups = batches * ((uint64_t(params.oh) * params.ow + 15) / 16) * ((uint64_t(params.k) + 15) / 16);
        if (tileGroups > context->properties.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.alpha != 0)
        {
            uint64_t elements = uint64_t(params.oh) * params.ow * params.kh * params.kw;
            if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(uint32_t);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto indexed = params;
            indexed.op = uint32_t(CONV_OP_EXPANDED_PANEL);
            indexed.count = uint32_t(elements);
            vkdnnMemory_t indexBuffers[] = { x, w, context->convolutionPartial };
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            uint32_t indexGroups = uint32_t((elements + 63) / 64), indexRows = (indexGroups - 1) / limit + 1;
            if (indexRows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            auto status = dispatchBuffers(context, indexBuffers, 3, convolutionTileSpirv, &indexed, sizeof(indexed), std::min(indexGroups, limit), indexRows);
            if (status != vkdnnSuccess) { return status; }
            vkdnnMemory_t indexedBuffers[] = { x, w, y, context->convolutionPartial };
            return dispatchBuffers(context, indexedBuffers, 4, convolutionPrecompSpirv, &tiled, sizeof(tiled), uint32_t(tileGroups), 1);
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_STRIDE2) && params.alpha != 0)
        {
            uint64_t elements = batches * params.oh * params.ow * params.fc * params.kh * params.kw;
            if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(float);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto expanded = params;
            expanded.op = uint32_t(CONV_OP_EXPANDED);
            expanded.count = uint32_t(elements);
            expanded.cOffset = 0;
            vkdnnMemory_t expandBuffers[] = { x, w, context->convolutionPartial };
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            uint32_t expandGroups = uint32_t((elements + 63) / 64);
            uint32_t expandRows = (expandGroups - 1) / limit + 1;
            if (expandRows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            auto status = dispatchBuffers(context, expandBuffers, 3, convolutionTileSpirv, &expanded, sizeof(expanded), std::min(expandGroups, limit), expandRows);
            if (status != vkdnnSuccess) { return status; }
            buffers[0] = context->convolutionPartial;
            tiled.aOffset = 0;
        }
        return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled, sizeof(tiled), uint32_t(tileGroups), 1);
    }
    return std::nullopt;
}

}    //namespace vkdnn::convolution
