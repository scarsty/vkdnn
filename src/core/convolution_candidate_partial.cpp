#include "convolution_candidate.h"
using namespace vkdnn;
namespace vkdnn::convolution
{
DispatchResult CandidateExecution::tryPartialReduction(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers, bool fullFive, bool sameFive, bool strideTwoFive)
{
    const uint32_t route = plan.algorithm;
    if (params.op != uint32_t(ConvolutionOperation::Bias)) { splits = plan.partitionCount; }
    if (splits == 0) { splits = 1; }
    const bool directGradientRoute = route == CONV_ALGO_DIRECT_FALLBACK
        || route == CONV_ALGO_DX_GATHER || route == CONV_ALGO_DX_PACKED
        || route == CONV_ALGO_DW_DIRECT || route == CONV_ALGO_DW_WIDE
        || route == CONV_ALGO_DW_SLIM || route == CONV_ALGO_WINOGRAD;
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (route == CONV_ALGO_GATHER || directGradientRoute))
    {
        splits = 1;
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && route == CONV_ALGO_DX_SPLIT2)
    {
        splits = 2;
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && route == CONV_ALGO_DX_SPLIT3)
    {
        splits = 3;
    }
    bool tiledFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_TILED;
    bool fiveChannelTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_FIVE_CHANNEL32 || route == CONV_ALGO_DW_FIVE_CHANNEL64);
    bool firstDwTarget = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_FIVE_CHANNEL64
        && params.c == 3 && params.fc == 3 && routes.matchesSquare(5, 2, 2) && params.dh == 1 && params.dw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && params.w == 2 * uint64_t(params.ow);
    const uint64_t ownerGroups = ((uint64_t(params.k) + 3) / 4) * 5 * 64;
    bool firstDwOwners = firstDwTarget && params.ow <= 64 && params.oh <= 64 && context->preserveFloat32
        && context->properties.limits.maxComputeWorkGroupInvocations >= 384
        && context->properties.limits.maxComputeWorkGroupSize[0] >= 384
        && context->properties.limits.maxComputeSharedMemorySize >= 25600
        && ownerGroups <= context->properties.limits.maxComputeWorkGroupCount[0];
    bool firstDwShuffle = firstDwTarget && params.ow % 64 == 0 && context->firstDwShuffleSupported;
    if ((firstDwOwners || firstDwShuffle) && implementation < 0 && params.alpha != 0)
    {
        return chooseImplementation(firstDwOwners && firstDwShuffle ? 3 : 2);
    }
    firstDwOwners = firstDwOwners && implementation == (firstDwShuffle ? 2 : 1);
    firstDwShuffle = firstDwShuffle && implementation == 1;
    bool fiveTapFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_FIVE_TAP;
    bool channelTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_THREE_TAP32 || route == CONV_ALGO_DW_THREE_TAP8 || route == CONV_ALGO_DW_THREE_TAP64);
    bool matrixTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_MATRIX_TILE32 || route == CONV_ALGO_DW_MATRIX_TILE64);
    if (matrixTile)
    {
        if (route == CONV_ALGO_DW_MATRIX_TILE64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (tiledFilter)
    {
        splits = 8;
    }
    if (fiveTapFilter)
    {
        splits = 32;
    }
    if (fiveChannelTile)
    {
        if (route == CONV_ALGO_DW_FIVE_CHANNEL64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (channelTile)
    {
        if (route == CONV_ALGO_DW_THREE_TAP8) { splits = 8; }
        else if (route == CONV_ALGO_DW_THREE_TAP64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (splits == 2 || splits == 3))
    {
        auto specialized = params;
        specialized.op = uint32_t(CONV_OP_DX_SPLIT);
        uint32_t count = params.count;
        if (splits == 3)
        {
            specialized.op = uint32_t(CONV_OP_DX_SPLIT_WIDE);
            count = params.n * ((params.c + 1) / 2) * params.h * params.w;
        }
        return dispatchBuffers(context, buffers, 3, convolutionSpirv, &specialized,
            sizeof(specialized), (count + 63u) / 64u, 1);
    }
    if (splits > 1 && params.alpha != 0 && !(params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        bool pairedFive = sameFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (splits == 8 || splits == 32 || splits == 64) && !fiveTapFilter && !fiveChannelTile && !tiledFilter && !channelTile && !matrixTile;
        uint64_t fiveBlocks = uint64_t((params.k + 3) / 4) * params.c * 5;
        pairedFive = pairedFive && fiveBlocks * splits <= context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t owners = uint64_t((params.k + 3) / 4) * params.c;
        bool batchSpan = sameFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
            && (params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64)
            && owners * params.n <= context->properties.limits.maxComputeWorkGroupCount[0] && uint64_t(params.count) * params.n <= UINT32_MAX;
        bool wideSpan = pairedFive && fiveBlocks * 256 <= context->properties.limits.maxComputeWorkGroupCount[0] && uint64_t(params.count) * 256 <= UINT32_MAX;

        // Reuse eight adjacent gradients across all five rows, with enough tiles per partition.
        constexpr uint32_t vectorSplits = 16;
        const auto& limits = context->properties.limits;
        const uint64_t pixels = uint64_t(params.n) * params.oh * params.ow;
        const bool vectorFive = batchSpan && params.c == 3 && params.k >= 32 && params.k <= 128 && params.w % 8 == 0 && params.ow == params.w && params.oh == params.h
            && patch.vectorFilter
            && pixels >= 65536 && pixels <= (UINT32_MAX - params.aOffset) / params.c && pixels <= (UINT32_MAX - params.bOffset) / params.k
            && owners * vectorSplits <= limits.maxComputeWorkGroupCount[0] && (uint64_t(params.count) + 63) / 64 <= limits.maxComputeWorkGroupCount[0]
            && uint64_t(params.count) * vectorSplits * sizeof(float) <= limits.maxStorageBufferRange
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        int batchVariant = 1 + int(pairedFive) + int(wideSpan);
        if ((pairedFive || batchSpan) && implementation < 0) { return chooseImplementation(batchVariant + int(batchSpan), false, uint32_t(vectorFive) << 2); }
        if (wideSpan && implementation == 2) { splits = 256; }
        bool useBatchSpan = batchSpan && implementation == batchVariant;
        if (useBatchSpan)
        {
            splits = vectorFive ? vectorSplits : params.n;
            fiveBlocks = owners;
        }
        uint64_t strideTwoBlocks = uint64_t((params.k + 3) / 4) * params.c;
        bool pairedStrideTwo = strideTwoFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
            && (params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64)
            && strideTwoBlocks * std::max(splits, 32u) <= context->properties.limits.maxComputeWorkGroupCount[0]
            && uint64_t(params.count) * std::max(splits, 32u) <= UINT32_MAX;
        uint64_t spatialPairs = uint64_t(params.n) * params.oh * ((params.ow + 1u) / 2u);
        uint64_t strideTwoPartitions = std::max(splits, 32u);
        bool rowStrideTwo = pairedStrideTwo && spatialPairs >= strideTwoPartitions * 64u
            && 5 * strideTwoBlocks * strideTwoPartitions <= context->properties.limits.maxComputeWorkGroupCount[0];
        const uint64_t packedElements = uint64_t(params.count) * strideTwoPartitions;
        const uint64_t packedGroups = (uint64_t(params.count) + 63) / 64;
        const bool alignedRowStrideTwo = rowStrideTwo && params.ow % 8 == 0 && 2 * uint64_t(params.ow) == params.w
            && spatialPairs <= UINT32_MAX / 2 && (params.aOffset | params.bOffset) % 4 == 0 && context->preserveFloat32
            && packedElements * sizeof(float) <= limits.maxStorageBufferRange && packedGroups <= limits.maxComputeWorkGroupCount[0]
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        if (pairedStrideTwo && implementation < 0)
        {
            return chooseImplementation(2 + 2 * int(rowStrideTwo) + int(alignedRowStrideTwo), false, uint32_t(alignedRowStrideTwo) << 2);
        }
        if (pairedStrideTwo && implementation > 0) { splits = std::max(splits, 32u); }
        size_t bytes = size_t(params.count) * splits * sizeof(float);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto partialParams = params;
        partialParams.op = uint32_t(CONV_OP_PARTIAL_REDUCE);
        if (tiledFilter) { partialParams.op = uint32_t(CONV_OP_DW_TILED); }
        if (fiveTapFilter) { partialParams.op = uint32_t(CONV_OP_DW_FIVE_TAP); }
        if (channelTile) { partialParams.op = uint32_t(CONV_OP_DW_CHANNEL_TILE); }
        if (fiveChannelTile) { partialParams.op = uint32_t(CONV_OP_DW_FIVE_CHANNEL); }
        if (params.op == uint32_t(ConvolutionOperation::Bias)) { partialParams.op = uint32_t(CONV_OP_BIAS_ROWS); }
        partialParams.nan = splits;
        partialParams.cOffset = 0;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial };
        uint32_t partialGroups = params.count * splits;
        if (tiledFilter) { partialGroups /= 3; }
        if (fiveTapFilter) { partialGroups /= 5; }
        if (channelTile) { partialGroups = ((params.k + 3) / 4) * params.fc * 3 * splits; }
        if (fiveChannelTile) { partialGroups = ((params.k + 3) / 4) * params.fc * 5 * splits; }
        if (matrixTile) { partialGroups = ((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * splits; }
        const vkdnn::ShaderBinary* shader = convolutionSpirv;
        uint32_t rowsPerGroup = 1;
        if (pairedStrideTwo && implementation > 0)
        {
            partialGroups = uint32_t(strideTwoBlocks * splits);
            shader = convolutionDirectTiledSpirv;
            if (rowStrideTwo && implementation >= 2)
            {
                partialParams.op = uint32_t(CONV_OP_DX_COMPACT);
                partialGroups *= 5;
                if (alignedRowStrideTwo && implementation == 4)
                {
                    // Share each vector of output gradients across the five rows of the filter.
                    if (patch.rgbReduction && uint64_t(params.n) * params.oh * params.ow >= uint64_t(splits) * 512)
                    {
                        rowsPerGroup = 5;
                        partialGroups /= rowsPerGroup;
                    }
                    shader = convolutionDwRowAlignedSpirv;
                }
                else if (implementation == 3)
                {
                    shader = convolutionDwRowReduceSpirv;
                }
            }
        }
        if ((pairedFive && implementation > 0) || useBatchSpan)
        {
            if (useBatchSpan) { partialParams.op = uint32_t(CONV_OP_BATCH_SPAN); }
            partialGroups = uint32_t(fiveBlocks * splits);
            shader = convolutionDirectTiledSpirv;
        }

        // The 3x3 split path reduces adjacent spatial pairs. The 5x5 path keeps the selected partition layout.
        const bool rgbFilter = patch.rgbFilter
            && params.n > 0 && params.n <= UINT32_MAX / (params.oh * params.ow) && uint64_t(params.n) * params.oh * params.ow <= UINT32_MAX - 65536;
        if (useBatchSpan && vectorFive)
        {
            rowsPerGroup = 5;
            partialParams.op = uint32_t(CONV_OP_DX_COMPACT);
            shader = convolutionDwRowAlignedSpirv;
        }
        else if (rgbFilter && sameFive && shader == convolutionDirectTiledSpirv && (partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE) || partialParams.op == uint32_t(CONV_OP_BATCH_SPAN)))
        {
            shader = convolutionDwRgbWindowSpirv;
        }
        if (rgbFilter && params.nan == CONV_ALGO_DW_SPLIT32 && splits == 32 && partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE) && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
            && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.oh == params.h && params.ow == params.w)
        {
            const uint32_t work = ((params.k + 3) / 4) * params.c * splits;
            if (work <= context->properties.limits.maxComputeWorkGroupCount[0])
            {
                partialGroups = work;
                shader = convolutionDwRgbWindowSpirv;
                partialParams.op = uint32_t(CONV_OP_BATCH_SPAN);
            }
        }
        if (fullFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (splits == 8 || splits == 32 || splits == 64) && partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE))
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1)
            {
                shader = convolutionDirectTiledSpirv;
            }
        }
        if (matrixTile || fiveChannelTile)
        {
            shader = convolutionDwSpirv;
        }
        if (firstDwOwners)
        {
            partialGroups = uint32_t(ownerGroups);
            shader = convolutionFirstDwSpirv;
        }
        else if (firstDwShuffle)
        {
#ifdef VKDNN_WINDOW_TIMING
            if (!context->firstDwShuffleReported)
            {
                std::fprintf(stderr, "FIRST_DW_SHUFFLE explicit132 independent pipeline op16; original64split/64lane/20sum/merge\n");
                context->firstDwShuffleReported = true;
            }
#endif
            shader = convolutionDwShuffleSpirv;
        }
        vkdnnError_t status;
        const bool splitRoute = params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64;
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && splitRoute && (splits == 8 || splits == 32 || splits == 64) && params.kw == 3 && params.kh == 3 && params.fc == 1 && params.c == params.k && params.groups == params.c && params.mode == VKDNN_CROSS_CORRELATION && params.sw == 1 && params.sh == 1 && params.dw == 1 && params.dh == 1 && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow && params.c <= context->properties.limits.maxComputeWorkGroupCount[1] && context->properties.limits.maxComputeWorkGroupInvocations >= 128 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32 && uint64_t(params.n) * params.h * params.w >= 16384 && uint64_t(params.n) * params.h * params.w <= 1048576)
        {
            status = dispatchBuffers(context, partialBuffers, 3, depthwisePlaneSpirv, &params, sizeof(params), 3 * splits, params.c, DEPTHWISE_PLANE_FILTER_GRADIENT);
        }
        else
        {
            status = dispatchBuffers(context, partialBuffers, 3, shader,
                &partialParams, sizeof(partialParams), partialGroups, 1, shader == convolutionDwRowAlignedSpirv ? rowsPerGroup : 0);
        }
        if (status != vkdnnSuccess) { return status; }
        auto finalParams = params;
        finalParams.op = uint32_t(CONV_OP_REDUCE);
        finalParams.nan = splits;
        finalParams.aOffset = 0;
        bool compactMerge = partialParams.op == uint32_t(CONV_OP_DX_COMPACT) && (splits == 32 || splits == 64);
        if (compactMerge) { finalParams.op = uint32_t(CONV_OP_MERGE_COMPACT); }
        vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
        uint32_t mergeGroups = (params.count + 63u) / 64u, mergeGroupsY = 1;
        if (shader == convolutionDwRowAlignedSpirv)
        {
            finalParams.op = uint32_t(CONV_OP_FUSED);
            return dispatchBuffers(context, finalBuffers, 3, convolutionDwStridePackedMergeSpirv,
                &finalParams, sizeof(finalParams), mergeGroups, 1);
        }
        if (splits >= 32)
        {
            mergeGroups = compactMerge ? (params.count + 3) / 4 : params.count;
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (mergeGroups > limit)
            {
                mergeGroupsY = (mergeGroups - 1) / limit + 1;
                mergeGroups = limit;
            }
        }
        return dispatchBuffers(context, finalBuffers, 3, convolutionSpirv,
            &finalParams, sizeof(finalParams), mergeGroups, mergeGroupsY);
    }
    return std::nullopt;
}

}    //namespace vkdnn::convolution
