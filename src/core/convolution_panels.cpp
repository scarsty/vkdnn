#include "convolution_candidates.h"
#include "convolution_execution.h"
#include "convolution_panel_routes.h"
#include "gemm_dispatch.h"
#include "pooling_routes.h"
#include "softmax_routes.h"
#include <cmath>
#include <limits>
using namespace vkdnn;

bool pointPanelGeometry(const ConvolutionParams& p)
{
    return p.op <= uint32_t(ConvolutionOperation::BackwardData) && p.groups == 1 && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1
        && p.ph == 0 && p.pw == 0 && p.h == p.oh && p.w == p.ow;
}

bool pointPanelGrid(ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY)
{
    if (!pointPanelGeometry(p)) { return false; }
    const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
    const uint32_t reduction = dx ? p.k : p.c, outputs = dx ? p.c : p.k;
    const uint64_t area = uint64_t(p.h) * p.w;
    const auto& limits = context->properties.limits;
    const uint32_t panelReduction = dx ? std::min(reduction, 128u) : reduction;
    if (!area || !reduction || !outputs || !p.n || area > UINT32_MAX - 63 || outputs > UINT32_MAX - 15
        || !context->preserveFloat32 || uint64_t(panelReduction) * (64 + 16) * sizeof(float) > limits.maxComputeSharedMemorySize
        || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128)
    {
        return false;
    }
    const uint64_t groups = ((area + 63) / 64) * ((uint64_t(outputs) + 15) / 16) * p.n;
    groupsX = uint32_t(std::min(groups, uint64_t(limits.maxComputeWorkGroupCount[0])));
    const uint64_t rows = (groups - 1) / groupsX + 1;
    if (rows > limits.maxComputeWorkGroupCount[1] || groupsX * rows > UINT32_MAX) { return false; }
    groupsY = uint32_t(rows);
    return true;
}

bool pointBatchGrid(ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY)
{
    if (!pointPanelGeometry(p) || !pointBatchResources(context)) { return false; }
    const uint64_t area = uint64_t(p.h) * p.w;
    const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
    const uint32_t reduction = dx ? p.k : p.c, outputs = dx ? p.c : p.k;
    if (!area || area % 128 || !p.n || !outputs || !reduction || area > UINT32_MAX || outputs > UINT32_MAX - 31 || reduction > UINT32_MAX - 7) { return false; }
    // The historical dx variant targeted long spatial planes, not short dispatches already served by batched GEMM.
    if (dx && (area < 2048 || p.n < 2 || p.c < 32 || p.k < 32)) { return false; }
    const uint64_t gy = ((uint64_t(outputs) + 31) / 32) * p.n;
    const auto& limits = context->properties.limits;
    if (area / 128 > limits.maxComputeWorkGroupCount[0] || gy > limits.maxComputeWorkGroupCount[1]) { return false; }
    groupsX = uint32_t(area / 128);
    groupsY = uint32_t(gy);
    return true;
}

std::optional<PointDwSubgroupGrid> pointDwSubgroupGrid(ContextHandle context, const ConvolutionParams& p)
{
    const uint64_t area = uint64_t(p.oh) * p.ow, reduction = uint64_t(p.n) * area;
    if (!context->pointDwSubgroupSupported || !p.count || !p.groups || !p.fc || p.k < p.groups || p.kh != 1 || p.kw != 1 || p.sh != 1 || p.sw != 1
        || p.ph != 0 || p.pw != 0 || !area || area % 32 || p.h != p.oh || p.w != p.ow
        || !reduction || reduction > UINT32_MAX || p.count > UINT32_MAX - 15)
    {
        return std::nullopt;
    }
    constexpr uint32_t spatialChunk = 256;
    const uint32_t parts = uint32_t((reduction + spatialChunk - 1) / spatialChunk);
    const uint64_t groups = ((uint64_t(p.fc) + 7) / 8) * ((uint64_t(p.k / p.groups) + 7) / 8) * p.groups * parts;
    const uint64_t finalGroups = (uint64_t(p.count) + 15) / 16;
    const uint32_t maxX = context->properties.limits.maxComputeWorkGroupCount[0];
    const uint32_t maxY = context->properties.limits.maxComputeWorkGroupCount[1];
    const uint64_t rows = (groups - 1) / maxX + 1, finalRows = (finalGroups - 1) / maxX + 1;
    const uint64_t elements = uint64_t(p.count) * parts;
    const uint64_t bytes = elements * sizeof(float);
    if (elements > UINT32_MAX || bytes > context->properties.limits.maxStorageBufferRange || rows > maxY || finalRows > maxY
        || groups > UINT32_MAX || finalGroups > UINT32_MAX)
    {
        return std::nullopt;
    }
    return PointDwSubgroupGrid{ parts, std::min(uint32_t(groups), maxX), uint32_t(rows), std::min(uint32_t(finalGroups), maxX), uint32_t(finalRows), bytes };
}

vkdnnError_t convolutionPointBatchFilter(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t dy, vkdnnMemory_t dst, const ConvolutionParams& p)
{
    const auto plan = planPointFilter(context, p);
    if (!plan) { return vkdnnErrorNotSupported; }
    const auto& [block, parts, gx, gy, mergeX, mergeY, bytes] = *plan;
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    const uint32_t inputs[] = { p.oh * p.ow, p.c, p.k, p.n, parts, p.aOffset, p.bOffset, p.groups, block };
    vkdnnMemory_t partial[] = { x, dy, context->convolutionPartial };
    const auto status = dispatchBuffers(context, partial, 3, convolutionPointBatchFilterSpirv,
        inputs, sizeof(inputs), gx, gy);
    if (status != vkdnnSuccess) { return status; }
    auto merge = p;
    merge.op = p.groups > 1 && parts == 32 ? CONV_OP_MERGE_COMPACT : CONV_OP_REDUCE;
    merge.nan = parts;
    merge.aOffset = 0;
    vkdnnMemory_t outputs[] = { context->convolutionPartial, dy, dst };
    // Wide tiles write partition-major partials. Narrow tiles keep each weight's splits together.
    const auto* code = block == 64 ? convolutionDwStridePackedMergeSpirv : convolutionSpirv;
    return dispatchBuffers(context, outputs, 3, code, &merge, sizeof(merge), mergeX, mergeY);
}

vkdnnError_t vkdnn::checkPointPanel(ContextHandle context, const ConvolutionParams& p)
{
    uint32_t groupsX, groupsY;
    if (p.nan == CONV_ALGO_POINT_BATCH) { return pointBatchGrid(context, p, groupsX, groupsY) ? vkdnnSuccess : vkdnnErrorNotSupported; }
    if (p.nan == CONV_ALGO_POINT_BATCH_FILTER)
    {
        return planPointFilter(context, p) ? vkdnnSuccess : vkdnnErrorNotSupported;
    }
    if (p.nan == CONV_ALGO_POINT_DW_SUBGROUP)
    {
        return pointDwSubgroupGrid(context, p) ? vkdnnSuccess : vkdnnErrorNotSupported;
    }
    return pointPanelGrid(context, p, groupsX, groupsY) ? vkdnnSuccess : vkdnnErrorNotSupported;
}

vkdnnError_t convolutionDwStrideDirectWide(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& p, bool& selected)
{
    const auto plan = planStrideFilter(context, p);
    if (!plan) { return vkdnnErrorNotSupported; }
    const auto& [parts, limit, partialGroups, finalGroups, bytes, point, vectorTile, useChannelVector] = *plan;
    selected = true;
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    auto stage = p;
    stage.cOffset = parts;
    vkdnnMemory_t scratch = context->convolutionPartial;
    vkdnnMemory_t stageBuffers[] = { x, w, scratch, scratch };
    auto dispatchStage = [&](uint64_t groups, const vkdnn::ShaderBinary* code, uint32_t bindings = 3)
    {
        return dispatchBuffers(context, stageBuffers, bindings, code, &stage, sizeof(stage),
            uint32_t(std::min(groups, uint64_t(limit))), uint32_t((groups - 1) / limit + 1), code == convolutionDwStrideTransposeMergeSpirv ? parts : 0);
    };
    stage.op = uint32_t(CONV_OP_FUSED_PAIR);
    const auto* code = useChannelVector ? convolutionDwStrideChannelVectorSpirv : convolutionDwStrideDirectWideSpirv;
    // Each vector holds four adjacent channels. A half tile omits the upper stores.
    if (vectorTile)
    {
        code = convolutionDwStrideVectorPartialSpirv;
    }
    auto status = dispatchStage(partialGroups, code);
    if (status != vkdnnSuccess) { return status; }
    stage = p;
    stage.op = uint32_t(CONV_OP_FUSED);
    stage.nan = parts;
    stageBuffers[0] = scratch;
    stageBuffers[2] = y;
    if (point) { return dispatchStage(finalGroups, convolutionDwStridePackedMergeSpirv); }
    if (vectorTile && parts > 8) { return dispatchStage(finalGroups, convolutionDwStrideTapMergeSpirv); }
    if (vectorTile) { return dispatchStage(finalGroups / 9, convolutionDwStrideTransposeMergeSpirv); }
    if (useChannelVector) { return dispatchStage(finalGroups, convolutionDwStrideTapMergeSpirv); }
    return dispatchStage(finalGroups, convolutionDwStridePackedMergeSpirv);
}

// Rebuild the panel on every call because the filter may have changed. A null panel selects direct loads.
vkdnnError_t packStrideWeights(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, const ConvolutionParams& params, uint32_t offset, vkdnnMemory_t& panel)
{
    auto stage = params;
    stage.aOffset = offset;
    const auto& limits = context->properties.limits;
    const uint64_t pairs = uint64_t(params.c) * params.k;
    const uint64_t packedBytes = pairs * 9 * sizeof(float);
    auto& scratch = context->convolutionPartial;
    if (!scratch || scratch->size < packedBytes)
    {
        vkdnnMemory_t replacement = nullptr;
        auto status = allocateMemory(context, &replacement, size_t(packedBytes));
        if (status == vkdnnSuccess)
        {
            if (scratch)
            {
                status = freeMemory(context, scratch);
                if (status != vkdnnSuccess)
                {
                    freeMemory(context, replacement);
                    return status;
                }
            }
            scratch = replacement;
        }
        else if (status != vkdnnErrorMemoryAllocation) { return status; }
    }
    if (scratch && scratch->size >= packedBytes && scratch->size <= limits.maxStorageBufferRange)
    {
        vkdnnMemory_t packing[] = { x, w, scratch };
        stage.op = uint32_t(CONV_OP_FUSED_LONG);
        auto status = dispatchBuffers(context, packing, 3, convolutionDxStrideWeightPanelSpirv, &stage, sizeof(stage), uint32_t(pairs / 128), 1);
        if (status != vkdnnSuccess) { return status; }

        panel = scratch;
    }
    return vkdnnSuccess;
}

// DIRECT and GATHER use the same private panels during Find and execution.
// Unsupported geometry or insufficient scratch leaves the original route available.
// Stride two allows two adjacent input samples to be read together.
// Keep arbitrary strides and offsets on the general spatial panel.
vkdnnError_t stridePair(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    const bool halo = params.kh == 4 && params.ph == 1 && params.pw == 1;
    const bool pair = params.kh == 2 && params.ph == 0 && params.pw == 0;
    const uint64_t area = uint64_t(params.oh) * params.ow;
    if ((!halo && !pair) || params.kh != params.kw || params.sh != 2 || params.sw != 2 || params.dh != 1 || params.dw != 1 || params.groups != 1 || params.mode != VKDNN_CROSS_CORRELATION || params.fc != params.c || params.h != 2ull * params.oh || params.w != 2ull * params.ow || params.n > 32 || area < 512 || area > 262144 || params.c > 1024 || params.k > 2048 || x == y || w == y
        || !context->preserveFloat32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896 || x->size > limits.maxStorageBufferRange || w->size > limits.maxStorageBufferRange || y->size > limits.maxStorageBufferRange)
    {
        return vkdnnErrorNotSupported;
    }
    if (halo && (params.c < 16 || params.c % 4 || params.k < 32 || params.k % 4 || params.ow % 4))
    {
        return vkdnnErrorNotSupported;
    }
    if (pair && (params.c < 64 || params.c % 16 || params.k < 64 || params.k % 64))
    {
        return vkdnnErrorNotSupported;
    }
    auto stage = params;
    const uint32_t offsets = params.aOffset | params.bOffset | params.cOffset;
    if (params.op < uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t columns = back ? params.c * 4 : params.k;
        const uint32_t groups = params.n * ((columns + 63) / 64);
        if ((halo && back) || params.ow % 4 || area % 64 || offsets % 4 || area / 64 > limits.maxComputeWorkGroupCount[0] || groups > limits.maxComputeWorkGroupCount[1])
        {
            return vkdnnErrorNotSupported;
        }
        static constexpr uint32_t code32[] =
#include "stride_pair_image_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "stride_pair_image_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t io[] = { x, w, y };
        uint32_t path = halo ? STRIDE_PAIR_IMAGE_HALO : STRIDE_PAIR_IMAGE_BASE;
        if (back)
        {
            path = STRIDE_PAIR_IMAGE_BACKWARD;
            std::swap(io[0], io[1]);
            std::swap(stage.aOffset, stage.bOffset);
        }
        return dispatchBuffers(context, io, 3, code, &stage, sizeof(stage), uint32_t(area / 64), groups, path);
    }
    const uint32_t rows = halo ? params.c / 4 : params.c / 16;
    const uint32_t cols = (params.k + 63) / 64;
    const uint32_t samples = uint32_t(area * params.n);
    const bool tail = params.ow % 4 || samples % 32 || offsets % 4;
    if (samples < 4096 || (tail && (halo || params.aOffset % 2)) || params.count % 64 || params.count / 64 > limits.maxComputeWorkGroupCount[0])
    {
        return vkdnnErrorNotSupported;
    }
    uint32_t parts = std::max(1u, 4096 / (rows * cols));
    if (halo)
    {
        parts = 384;
    }
    if (tail)
    {
        parts = 128;
    }
    parts = std::min(parts, samples / 64);
    uint64_t bytes = uint64_t(params.count) * parts * 4;
    if (rows > limits.maxComputeWorkGroupCount[0] || cols * parts > limits.maxComputeWorkGroupCount[1] || bytes > limits.maxStorageBufferRange || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    static constexpr uint32_t product32[] =
#include "stride_pair_filter_spv.inc"
        ;
    static constexpr uint32_t product64[] =
#include "stride_pair_filter_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
    static constexpr uint32_t remainder32[] =
#include "stride_pair_tail_spv.inc"
        ;
    static constexpr uint32_t remainder64[] =
#include "stride_pair_tail_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary remainder[] = { remainder32, remainder64 };
    stage.mode = parts;
    stage.fc = 0;
    vkdnnMemory_t io[] = { x, w, scratch, scratch };
    auto status = dispatchBuffers(context, io, tail ? 3 : 4, tail ? remainder : product, &stage, sizeof(stage), rows, cols * parts,
        halo ? STRIDE_PAIR_FILTER_HALO : STRIDE_PAIR_FILTER_BASE);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    if (halo)
    {
        io[2] = y;
        return dispatchBuffers(context, io, 4, product, &stage, sizeof(stage), (params.count / 4 + 127) / 128, 1, STRIDE_PAIR_FILTER_TAIL);
    }
    vkdnnMemory_t merge[] = { scratch, scratch, y };
    return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
}
vkdnnError_t convolutionSpatialPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const bool directForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL);
    const bool gatherBackward = (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER));
    if ((directForward || gatherBackward) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == params.fc && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const bool dilated = params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.dh > 1 && params.dw > 1 && params.dh < params.h && params.dw < params.w && params.ph == params.dh && params.pw == params.dw && params.h == params.oh && params.w == params.ow && params.c >= 64 && params.k >= 64;
        const bool nonOverlapping = params.kh == 2 && params.kw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 0 && params.pw == 0 && params.sh == 2 && params.sw == 2 && params.h == params.oh * uint64_t(2) && params.w == params.ow * uint64_t(2) && params.c >= 64 && params.k >= 64;
        const bool sameFivePanel = !directForward && params.kh == 5 && params.kw == 5 && params.dh == 1 && params.dw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2 && params.h > 2 && params.w > 2 && params.c >= 64 && params.k >= 64;
        // Pointwise planes with a partial spatial tile cannot use the aligned batch route.
        const bool unalignedPoint = params.kh == 1 && params.kw == 1 && params.ph == 0 && params.pw == 0 && params.sh == 1 && params.sw == 1 && params.c >= 96 && params.k >= 96 && (!directForward || params.c >= 128) && (params.h * uint64_t(params.w)) % 32 != 0 && (params.op != uint32_t(ConvolutionOperation::BackwardData) || params.h * uint64_t(params.w) >= 1024);
        const bool rgbFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.c == 3 && params.k >= 32 && params.kh == params.kw && (params.kh == 4 || params.kh == 7) && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 3 && params.pw == 3;
        const bool strideTwo4x4 = params.kh == 4 && params.kw == 4 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2 && params.c >= 16 && params.k >= 32;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        if ((dilated || strideTwo4x4 || nonOverlapping || sameFivePanel || unalignedPoint || rgbFilter) && area >= 128 && limits.maxComputeWorkGroupInvocations >= 64 && limits.maxComputeWorkGroupSize[0] >= 64 && limits.maxComputeSharedMemorySize >= 8320 && area * params.n <= UINT32_MAX - 63 && params.c <= UINT32_MAX - 63 && params.k <= UINT32_MAX - 63 && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            const bool dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
            const uint64_t rows = params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.c : params.k;
            const uint64_t cols = dw ? params.c : area;
            const uint64_t planes = dw ? params.kh * params.kw : params.n;
            uint64_t grid = ((rows + 63) / 64) * ((cols + 63) / 64) * planes;
            // Specialization IDs match convolution_spatial_panel.comp.
            uint32_t path = SPATIAL_PATH_FORWARD;
            if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { path = SPATIAL_PATH_INPUT_GRAD; }
            else if (dw) { path = SPATIAL_PATH_FILTER_GRAD; }
            if (dw && params.c <= 32) { path = SPATIAL_PATH_NARROW_FILTER; }
            // Pack all RGB taps into the column dimension, reusing dY across taps.
            if (rgbFilter)
            {
                path = SPATIAL_PATH_RGB;
                grid = ((rows + 63) / 64) * ((uint64_t(params.c) * params.kh * params.kw + 63) / 64);
            }
            if ((strideTwo4x4 || nonOverlapping) && params.op == uint32_t(ConvolutionOperation::BackwardData))
            {
                grid *= 4;
                path = SPATIAL_PATH_INPUT_GRAD_PARITY;
            }
            uint32_t partitions = 1;
            if (dw)
            {
                // Partition long spatial reductions until there are enough independent panels.
                while (grid * partitions < (params.count < (1u << 20) && !strideTwo4x4 ? 2048u : 8192u) && partitions < (rgbFilter ? 1024u : 256u) && area * params.n >= uint64_t(partitions) * 512 && uint64_t(params.count) * 8 * partitions <= limits.maxStorageBufferRange) { partitions *= 2; }
                grid *= partitions;
            }
            const uint64_t limit = limits.maxComputeWorkGroupCount[0];
            const uint64_t merge = (uint64_t(params.count) + 63) / 64;
            const uint64_t weightCount = uint64_t(params.c) * params.k * params.kh * params.kw;
            uint64_t packGroups = (weightCount + 63) / 64;
            if (directForward) { packGroups = ((params.c + 15) / 16) * uint64_t((params.k + 15) / 16) * params.kh * params.kw; }
            if (grid <= limit && (dw || (weightCount * sizeof(float) <= limits.maxStorageBufferRange && packGroups <= limit)) && (partitions == 1 || merge <= limit))
            {
                auto stage = params;
                stage.groups = partitions;
                vkdnnMemory_t output = y;
                if (partitions > 1 || !dw)
                {
                    const size_t bytes = (dw ? size_t(params.count) * partitions : size_t(weightCount)) * sizeof(float);
                    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
                    if (dw)
                    {
                        output = context->convolutionPartial;
                    }
                    else
                    {
                        vkdnnMemory_t packing[] = { x, w, context->convolutionPartial, x };
                        auto status = dispatchBuffers(context, packing, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(packGroups), 1, SPATIAL_PATH_PACK + params.op);
                        if (status != vkdnnSuccess)
                        {
                            return status;
                        }
                    }
                }
                vkdnnMemory_t panels[] = { x, w, output, dw ? x : context->convolutionPartial };
                auto status = dispatchBuffers(context, panels, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(grid), 1, path);
                if (status != vkdnnSuccess || partitions == 1)
                {
                    return status;
                }
                vkdnnMemory_t buffers[] = { output, w, y, w };
                return dispatchBuffers(context, buffers, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(merge), 1, SPATIAL_PATH_MERGE);
            }
        }
    }

    return vkdnnErrorNotSupported;
}

// Pad channel tiles independently inside each group. External strides stay dense.
vkdnnError_t convolutionPaddedPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, bool fold)
{
    const auto plan = planPaddedPanel(context, p, fold);
    if (!plan) { return vkdnnErrorNotSupported; }
    const auto& [width, filters, rows, cols, slices, pitch, tokens, matrix, panelSize, bytes, grouped, wideGradient, projectDx, projectFold] = *plan;
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto stage = p;
    // Grouped transforms use the two unit dilation fields for the
    // group count and scratch distance. External tensor strides stay global.
    if (grouped)
    {
        stage.dh = p.groups;
        stage.dw = uint32_t(panelSize);
    }
    stage.groups = pitch;
    stage.mode = slices;
    stage.fc = pitch * rows;
    stage.nan = uint32_t(matrix);
    vkdnnMemory_t pack[] = { x, w, scratch }, io[] = { scratch, scratch, scratch }, unpack[] = { scratch, scratch, y };
    auto transform = [&](uint32_t mode, uint32_t gx, uint32_t gy)
    {
        return dispatchBuffers(context, (mode == PATCH_PACK_INPUT || mode == PATCH_PACK_GRADIENT || mode == PATCH_PACK_FILTER || mode == PATCH_GROUP_INPUT || mode == PATCH_GROUP_GRADIENT || mode == PATCH_GROUP_FILTER) ? pack : unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), gx, gy * p.groups, mode);
    };
    if (projectDx || projectFold)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionDxStride2PackedSpirv, &stage, sizeof(stage), pitch / 64, rows / 64, DX_PROJECTION_FULL_TILE, nullptr, 1); e != vkdnnSuccess) { return e; }
        if (projectFold) { return foldStridePatches(context, scratch, y, stage); }
        // Only odd axes have a clipped parity at the trailing boundary.
        const uint32_t merge = ((p.h | p.w) & 1u) ? PATCH_FOLD_STRIDE_ODD : PATCH_FOLD_STRIDE;
        return transform(merge, pitch / 64, p.c);
    }
    // Adjacent lanes read contiguous taps. Each stores one vector of output positions.
    if (wideGradient && rows == width && p.ow % 4 == 0 && pitch == tokens && !p.ph && !p.pw && p.dh == 1 && p.dw == 1)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), rows / 64, pitch / 4, PATCH_PACK_VECTOR); e != vkdnnSuccess) { return e; }
    }
    else if (wideGradient && rows == width)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), rows / 16, pitch / 16, PATCH_PACK_TRANSPOSE); e != vkdnnSuccess) { return e; }
    }
    else if (p.op != uint32_t(ConvolutionOperation::BackwardData))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_INPUT : PATCH_PACK_INPUT, pitch / 64, rows); e != vkdnnSuccess) { return e; }
    }
    if (p.op != uint32_t(ConvolutionOperation::Forward))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_GRADIENT : PATCH_PACK_GRADIENT, pitch / 64, cols); e != vkdnnSuccess) { return e; }
    }
    if (p.op != uint32_t(ConvolutionOperation::BackwardFilter))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_FILTER : PATCH_PACK_FILTER, rows / 64, cols); e != vkdnnSuccess) { return e; }
    }

    {
        const uint32_t input = 0, grad = input + stage.fc, filter = input + stage.nan;
        if (p.op == uint32_t(ConvolutionOperation::BackwardFilter))
        {
            if (wideGradient && rows == width && p.cOffset % 4 == 0)
            {
                GemmParams direct{ rows, filters, pitch, pitch, pitch, rows, 1, 0, input, grad, p.cOffset, p.alpha, p.beta, 0, 0, 0, 1 };
                vkdnnMemory_t output[] = { scratch, scratch, y };
                return dispatchBuffers(context, output, 3, gemmTnRegisterTileSpirv, &direct, sizeof(direct), rows / 64, cols / 64, GEMM_TN_REGISTER_DIRECT);
            }
            GemmParams g{ rows, cols, pitch / slices, pitch, pitch, rows, 1, 0, input, grad, filter, 1, 0, uint32_t(panelSize), 0, 0, p.groups };
            const uint32_t route = grouped ? GEMM_TN_REGISTER_BATCH_GROUP : GEMM_TN_REGISTER_SPLIT;
            if (auto e = dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), rows / 64, cols / 64 * slices * p.groups, route); e != vkdnnSuccess) { return e; }
        }
        else
        {
            const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
            GemmParams g{ pitch, cols, rows, pitch, rows, pitch, 0, 0, input, filter, grad, 1, 0, uint32_t(panelSize), 0, 0, p.groups };
            if (dx) { g = { pitch, rows, cols, pitch, rows, pitch, 0, 1, grad, filter, input, 1, 0, uint32_t(panelSize), 0, 0, p.groups }; }
            uint32_t route = grouped ? GEMM_BETA_SPECIAL : GEMM_BETA_FIXED;
            if (dx) { route = grouped ? GEMM_NT_REGISTER_BATCH_GROUP : GEMM_NT_REGISTER_FIXED_PANEL; }
            if (auto e = dispatchBuffers(context, io, 3, dx ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), pitch / 64, g.n / 64 * p.groups, route); e != vkdnnSuccess) { return e; }
        }
    }
    if (fold) { return foldStridePatches(context, scratch, y, stage); }
    if (p.op == uint32_t(ConvolutionOperation::BackwardFilter)) { return transform(grouped ? PATCH_GROUP_DW : PATCH_MERGE_DW, rows / 64, filters); }

    if (grouped)
    {
        if (p.op == uint32_t(ConvolutionOperation::Forward)) { return transform(PATCH_GROUP_FORWARD, pitch / 64, filters); }
        return transform(PATCH_GROUP_DX, uint32_t((uint64_t(p.n) * p.h * p.w + 63) / 64), p.fc);
    }
    if (p.op == uint32_t(ConvolutionOperation::Forward)) { return transform(PATCH_STORE_OUTPUT, pitch / 64, p.k); }
    return transform(p.kh == 1 ? PATCH_EXPAND_POINT : PATCH_FOLD_STRIDE, pitch / 64, p.c);
}
// Pack patches and output gradients in disjoint regions. Overlapping 3x3 and 5x5 patches
// also use a partial filter gradient per reduction slice.
vkdnnError_t convolutionPatchPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool wideTile, bool fold)
{
    static constexpr uint32_t code32[] =
#include "gemm_patch_tile_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "gemm_patch_tile_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary patchCode[] = { code32, code64 };

    const auto& limits = context->properties.limits;
    const uint64_t features = uint64_t(params.c) * params.kh * params.kw;
    const uint64_t tokens = uint64_t(params.n) * params.oh * params.ow;
    uint32_t slices = params.kh == 5 && params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? 4 : 1;
    if (params.kh == 3 && params.sh == 1 && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        slices = 2;
    }
    // Fill the device when small patch filters leave few independent output tiles.
    if (params.sh == 2 && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const uint64_t blocks = features * params.k / 4096;
        const uint32_t targetGroups = params.kh == 3 && tokens >= 2048 && features * params.k >= 262144 ? 640 : 256;
        while (slices < 32 && slices * blocks < targetGroups && slices * 64 <= tokens)
        {
            slices *= 2;
        }
    }
    if (wideTile && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        slices = 4;
    }
    const uint32_t alignment = std::max(64u, slices * 32);
    const uint64_t stride = (tokens + alignment - 1) / alignment * alignment;
    const uint32_t imageOffset = params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.cOffset : params.aOffset;
    uint32_t filterOffset = params.cOffset;
    if (params.op != uint32_t(ConvolutionOperation::BackwardFilter)) { filterOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.bOffset : params.aOffset; }
    const uint32_t outputOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.cOffset : params.bOffset;
    // Small spatial grids still fill a panel when the filter is wide.
    const bool smallPanel = params.sh == 2 && (params.kh != 2 || (params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 192 && params.k >= 256));
    uint32_t minTokens = smallPanel ? 32 : 128;
    if (params.sh == 2 && params.kh == 3 && params.op == uint32_t(ConvolutionOperation::Forward)) { minTokens = 1; }
    const uint32_t featureAlignment = params.sh == 2 && params.kh == 3 && params.op == uint32_t(ConvolutionOperation::Forward) ? 32 : 64;
    if (params.sh == 2 && params.kh != 2 && (UINT32_MAX - imageOffset) / params.n / params.c / params.h < params.w) { return vkdnnErrorNotSupported; }
    if ((features < 256 && params.kh != 1) || params.k < (params.kh <= 5 ? 64u : 256u) || tokens < minTokens || features % featureAlignment || params.k % 64 || filterOffset % 4
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896
        || features > limits.maxComputeWorkGroupCount[1] || params.k > limits.maxComputeWorkGroupCount[1]
        || stride / 16 > limits.maxComputeWorkGroupCount[0] || features / 64 > limits.maxComputeWorkGroupCount[0]
        || tokens > (UINT32_MAX - imageOffset) / features || params.k > (UINT32_MAX - filterOffset) / features || tokens > (UINT32_MAX - outputOffset) / params.k
        || stride > limits.maxStorageBufferRange / sizeof(float) / (features + params.k)) { return vkdnnErrorNotSupported; }
    uint32_t panels = params.kh == 3 && params.sh == 1 && params.op == uint32_t(ConvolutionOperation::Forward) && features % (4 * 32) == 0 ? 4 : 1;
    // A short spatial grid may benefit from additional independent channel reductions.
    if (params.kh == 3 && params.sh == 2 && params.op == uint32_t(ConvolutionOperation::Forward) && features % (2 * 32) == 0 && features <= 768 && tokens >= 2048 && tokens <= 8192) { panels = 2; }
    if (wideTile && params.op == uint32_t(ConvolutionOperation::Forward))
    {
        panels = 4;
    }
    const uint64_t extra = slices > 1 ? features * params.k * slices : 0;
    const uint64_t bytes = (stride * (features + params.k * panels) + extra) * sizeof(float);
    // Bound the staging cost of downsampling. Larger problems keep the direct paths.
    if (params.sh == 2 && params.kh != 2 && bytes > 256ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
    if (bytes > limits.maxStorageBufferRange || params.k / 64 * panels > limits.maxComputeWorkGroupCount[1] || (slices > 1 && (features * params.k / 64 > limits.maxComputeWorkGroupCount[0] || params.k / 64 * slices > limits.maxComputeWorkGroupCount[1])))
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto stage = params;
    const uint32_t pitch = uint32_t(stride), featureCount = uint32_t(features), offset = pitch * featureCount;
    stage.groups = pitch;
    stage.fc = offset;
    vkdnnMemory_t pack[] = { x, w, scratch };
    if (params.op != uint32_t(ConvolutionOperation::BackwardData))
    {
        uint32_t packMode = params.kh == 3 ? PATCH_PACK_3X3 : PATCH_TRANSPOSE_INPUT;
        if (params.kh == 5)
        {
            packMode = PATCH_PACK_5X5;
        }
        auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), packMode != PATCH_TRANSPOSE_INPUT ? pitch / 64 : pitch / 16, packMode != PATCH_TRANSPOSE_INPUT ? featureCount / params.kh : featureCount / 16, packMode);
        if (status != vkdnnSuccess) { return status; }
    }
    if (params.op != uint32_t(ConvolutionOperation::Forward))
    {
        auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.k, PATCH_PACK_OUTPUT);
        if (status != vkdnnSuccess) { return status; }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        GemmParams g{ featureCount, params.k, pitch, pitch, pitch, featureCount, 1, 0, 0, offset, params.cOffset, params.alpha, params.beta };
        if (slices > 1)
        {
            g.k = pitch / slices;
            g.cOffset = offset + pitch * params.k;
            g.alpha = 1;
            g.beta = 0;
            vkdnnMemory_t io[] = { scratch, scratch, scratch };
            auto status = wideTile ? dispatchBuffers(context, io, 3, patchCode, &g, sizeof(g), featureCount / 128, params.k / 64 * slices, GEMM_PATCH_TRANSPOSE_A) : dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), featureCount / 64, params.k / 64 * slices, GEMM_TN_REGISTER_SPLIT);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            stage.fc = g.cOffset;
            stage.mode = slices;
            vkdnnMemory_t reduce[] = { scratch, scratch, y };
            return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
        }
        vkdnnMemory_t matrices[] = { scratch, scratch, y };

        return dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), featureCount / 64, params.k / 64, uint32_t(params.beta == 0));
    }
    const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
    GemmParams g{ pitch, params.k, featureCount, pitch, featureCount, pitch, 0, 0, 0, params.bOffset, offset, 1, 0 };
    if (dx) { g = { pitch, featureCount, params.k, pitch, featureCount, pitch, 0, 1, offset, params.aOffset, 0, 1, 0 }; }
    if (panels > 1)
    {
        g.k /= panels;
        stage.mode = panels;
    }
    vkdnnMemory_t matrices[] = { scratch, dx ? x : w, scratch };
    vkdnnError_t status;
    if (wideTile)
    {
        uint32_t route = GEMM_PATCH_DEEP_K16;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { route = GEMM_PATCH_TRANSPOSE_B; }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { route = GEMM_PATCH_TRANSPOSE_A; }
        status = dispatchBuffers(context, matrices, 3, patchCode, &g, sizeof(g), pitch / 128, g.n / 64 * panels, route);
    }
    else
    {
        uint32_t route = GEMM_BETA_FIXED;
        if (panels > 1) { route = GEMM_BETA_MASKED; }
        status = dispatchBuffers(context, matrices, 3, dx ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (pitch + 63) / 64, (g.n + 63) / 64 * panels, route);
    }
    if (status != vkdnnSuccess) { return status; }
    stage.fc = dx ? 0 : offset;
    vkdnnMemory_t unpack[] = { scratch, scratch, y };
    if (fold) { return foldStridePatches(context, scratch, y, stage); }
    if (dx && params.sh == 2 && params.kh != 2)
    {
        return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.c, params.kh == 1 ? PATCH_EXPAND_POINT : PATCH_FOLD_STRIDE);
    }
    if (dx && params.kh >= 3 && params.kh <= 5)
    {
        return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.c, params.kh == 3 ? PATCH_FOLD_3X3 : PATCH_FOLD_5X5);
    }
    uint32_t outputMode = dx ? PATCH_TRANSPOSE_OUTPUT : PATCH_STORE_OUTPUT;
    if (panels > 1) { outputMode = PATCH_MERGE_OUTPUT; }
    return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), dx ? pitch / 16 : pitch / 64, dx ? featureCount / 16 : params.k, outputMode);
}

// Pad output channels to one 64-column panel. Each forward reduction
// processes 64 input channels and all three horizontal taps.
vkdnnError_t convolutionLinePanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    // Pad only the packed matrices. External tensors keep their original strides.
    const uint32_t paddedChannels = (params.c + 63) / 64 * 64;
    const uint32_t features = paddedChannels * 3;
    const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData), dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const uint32_t slices = dw ? 4 : 1;
    const uint32_t panels = params.op == uint32_t(ConvolutionOperation::Forward) ? paddedChannels / 64 : 1;
    const uint32_t align = std::max(64u, slices * 32);
    const uint32_t pitch = ((params.n * params.oh * params.ow + align - 1) / align) * align;
    const uint32_t dyOffset = pitch * features;
    const uint32_t wOffset = dyOffset + pitch * 64 * panels;
    const size_t bytes = (wOffset + slices * features * 64) * sizeof(float);
    if (bytes > limits.maxStorageBufferRange || limits.maxComputeSharedMemorySize < 16896 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128)
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

    auto p = params;
    p.groups = pitch;
    p.fc = dyOffset;
    p.nan = wOffset;    // Unused selector slot carries the packed filter offset.
    vkdnnMemory_t pack[] = { x, w, scratch };
    auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), pitch / 64, dx ? 64 : paddedChannels, PATCH_HORIZONTAL_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), dw ? pitch / 64 : features / 64, 64, dw ? PATCH_HORIZONTAL_GRADIENT : PATCH_HORIZONTAL_FILTER);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    vkdnnMemory_t matrices[] = { scratch, scratch, scratch };
    if (dw)
    {
        GemmParams g{ features, 64, pitch / slices, pitch, pitch, features, 1, 0, 0, dyOffset, wOffset, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), features / 64, slices, GEMM_TN_REGISTER_SPLIT);
        p.mode = slices;
        p.fc = wOffset;
    }
    else if (dx)
    {
        GemmParams g{ pitch, features, 64, pitch, features, pitch, 0, 1, dyOffset, wOffset, 0, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), pitch / 64, features / 64, GEMM_NT_REGISTER_FIXED_PANEL);
    }
    else
    {
        GemmParams g{ pitch, 64, features / panels, pitch, features, pitch, 0, 0, 0, wOffset, dyOffset, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmNnVectorPanelSpirv, &g, sizeof(g), pitch / 64, panels, GEMM_BETA_MASKED);
        p.mode = panels;
    }
    if (status != vkdnnSuccess)
    {
        return status;
    }
    vkdnnMemory_t unpack[] = { scratch, scratch, y };
    uint32_t outputMode = dx ? PATCH_HORIZONTAL_DX : PATCH_HORIZONTAL_FORWARD;
    if (dw) { outputMode = PATCH_HORIZONTAL_DW; }
    return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), dw ? features / 64 : pitch / 64, dx ? params.c : params.k, outputMode);
}
// Pointwise convolution maps each image directly to a column-major spatial matrix.
// For dW, reduce per-image products after the GEMM so beta is applied only once.
vkdnnError_t convolutionPointMatrix(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    if (limits.maxComputeSharedMemorySize < 16896 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128)
    {
        return vkdnnErrorNotSupported;
    }
    const bool channelTail = (params.c | params.k) % 64 != 0;
    const uint32_t area = params.h * params.w;
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData))
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t columns = back ? params.c : params.k;
        const uint32_t depth = back ? params.k : params.c;
        GemmParams g{ area, columns, depth, area, depth, area, 0, 0, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        if (back)
        {
            g.ldb = columns;
            g.aOffset = params.bOffset;
            g.bOffset = params.aOffset;
            g.transb = 1;
        }
        vkdnnMemory_t io[] = { back ? w : x, back ? x : w, y };
        uint32_t variant;
        if (back)
        {
            variant = params.beta == 0 ? GEMM_NT_REGISTER_SPLIT_PANEL : GEMM_NT_REGISTER_ACCUMULATE;
            if (channelTail) { variant = params.beta == 0 ? GEMM_NT_REGISTER_TAIL_NARROW : GEMM_NT_REGISTER_TAIL_WIDE; }
        }
        else
        {
            variant = params.beta == 0 ? GEMM_BETA_WIDE : GEMM_BETA_ACCUMULATE;
            if (channelTail) { variant = params.beta == 0 ? GEMM_BETA_TAIL : GEMM_BETA_TAIL_ACCUMULATE; }
        }
        return dispatchBuffers(context, io, 3, back ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (area + 63) / 64, params.n * ((columns + 63) / 64), variant);
    }

    uint32_t parts = 1;
    const uint32_t tiles = ((params.c + 63) / 64) * ((params.k + 63) / 64) * params.n;
    while (parts < 32 && parts * tiles < 320 && parts * 128 <= area) { parts *= 2; }
    if (parts * params.n * ((params.k + 63) / 64) > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    const size_t bytes = size_t(parts) * params.n * params.c * params.k * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 || bytes > limits.maxStorageBufferRange || (params.count + 63) / 64 > limits.maxComputeWorkGroupCount[0])
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

    GemmParams g{ params.c, params.k, (area + parts * 32 - 1) / (parts * 32) * 32, area, area, params.c, 1, 0, params.aOffset, params.bOffset, 0, 1, 0 };
    g.batches = 1;
    g.strideA = parts;
    uint32_t mode = channelTail ? GEMM_TN_REGISTER_MASKED_IMAGE : GEMM_TN_REGISTER_IMAGE_REDUCTION;
    if (parts > 1) { mode = GEMM_TN_REGISTER_PARTITION_IMAGE; }
    vkdnnMemory_t matrices[] = { x, w, scratch };
    auto status = dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (params.c + 63) / 64, parts * params.n * ((params.k + 63) / 64), mode);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    auto stage = params;
    stage.fc = 0;
    stage.mode = parts * params.n;
    vkdnnMemory_t reduce[] = { scratch, scratch, y };
    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
}

#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
thread_local bool forcePhaseForward = false;
thread_local uint64_t phaseDispatches = 0;
// Diagnostic build only. Return the previous interval's actual dispatch count.
extern "C" __declspec(dllexport) uint64_t vkDiagnosticForcePhaseForward(int enabled)
{
    const auto previous = phaseDispatches;
    phaseDispatches = 0;
    forcePhaseForward = enabled != 0;
    return previous;
}
#endif

uint32_t pointDirection(uint32_t operation, uint32_t forward, uint32_t inputGradient)
{
    return operation == uint32_t(ConvolutionOperation::Forward) ? forward : inputGradient;
}

// Four-by-four Winograd tiles use one matrix product per transform component.
vkdnnError_t tileTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, ConvolutionParams p)
{
    const bool dx = p.op == CONV_OP_DX;
    // Split a stride-two 5x5 kernel into four parity planes. Each is a
    // zero-extended 3x3 filter on the half-resolution grid.
    const bool phaseGradient = p.op == CONV_OP_FILTER && p.kh == 5 && p.kw == 5 && p.ph == 2 && p.pw == 2 && p.c >= 64 && p.k >= 64 && p.c <= 512 && p.k <= 512 && uint64_t(p.n) * p.h * p.w >= 16384;
    const bool phase = (phaseGradient && p.sh == 2 && p.sw == 2 && p.h % 2 == 0 && p.w % 2 == 0) || ((p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.op == CONV_OP_DIRECT) || (p.kh == 5 && p.kw == 5 && p.ph == 2 && p.pw == 2)) && p.sh == 2 && p.sw == 2 && p.h % 2 == 0 && p.w % 2 == 0 && p.c >= 128 && p.k >= 128 && p.c <= 512 && p.k <= 512 && (p.n >= 16 || uint64_t(p.n) * p.h * p.w >= 65536);
    const bool three = phase || (p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.op != CONV_OP_DIRECT && p.c >= 96 && p.k >= 96 && p.n >= 16);
    const bool validGradient = dx && !p.ph && !p.pw;
    const bool five = p.kh == 5 && p.kw == 5 && (validGradient || (p.ph == 2 && p.pw == 2)) && ((p.c >= 48 && p.k >= 48) || (p.op != CONV_OP_FILTER && p.c == 32 && p.k == 32));
    const uint32_t components = three ? 36 : 64;
    const bool smallFilter = five && p.op == CONV_OP_FILTER && p.c >= 192 && p.k >= 192;
    uint32_t maxSites = 131072;
    if (three) { maxSites = 458752; }
    else if (five && p.c <= 32) { maxSites = 393216; }
    if ((!three && !five) || p.op > CONV_OP_FILTER || p.groups != 1 || (!phase && (p.sh != 1 || p.sw != 1)) || p.dh != 1 || p.dw != 1
        || p.mode != VKDNN_CROSS_CORRELATION || p.c > (three ? 2048u : 1024u) || p.k > (three ? 2048u : 1024u) || p.alpha == 0 || p.h < 7 || p.w < 7
        || uint64_t(p.n) * p.h * p.w > maxSites || uint64_t(p.n) * p.h * p.w < (smallFilter ? 1024u : 2048u))
    {
        return vkdnnErrorNotSupported;
    }
    // Keep both transformed operands within L2 for moderate channel counts.
    if (five && !phase && p.op == CONV_OP_FILTER && p.c <= 128 && p.k <= 128 && p.n % 2 == 0 && uint64_t(p.n) * p.h * p.w >= 49152 && uint64_t(p.n) * p.h * p.w * (p.c + p.k) <= 12582912 && uint64_t(p.n) * p.h * p.w * p.c <= UINT32_MAX - p.aOffset && uint64_t(p.n) * p.oh * p.ow * p.k <= UINT32_MAX - p.bOffset)
    {
        auto b = p;
        b.n /= 2;
        auto status = tileTransform(context, x, w, y, b);
        if (status != vkdnnSuccess) { return status; }
        b.aOffset += b.n * p.c * p.h * p.w;
        b.bOffset += b.n * p.k * p.oh * p.ow;
        b.beta = 1;
        return tileTransform(context, x, w, y, b);
    }
    if (five && !phase && p.op != CONV_OP_FILTER && p.n >= 8 && p.n % 8 == 0 && p.c >= 128 && p.k >= 128 && p.c <= 256 && p.k <= 256 && uint64_t(p.n) * p.h * p.w >= 65536 && p.ph == 2 && p.pw == 2
        && uint64_t(p.n) * p.h * p.w * (dx ? p.k : p.c) <= UINT32_MAX - (dx ? p.bOffset : p.aOffset) && p.count <= UINT32_MAX - p.cOffset)
    {
        auto b = p;
        b.n /= 8;
        b.count /= 8;
        for (unsigned i = 0; i < 8; ++i)
        {
            auto status = tileTransform(context, x, w, y, b);
            if (status != vkdnnSuccess) { return status; }
            if (dx) { b.bOffset += b.n * b.h * b.w * b.k; }
            else
            {
                b.aOffset += b.n * b.h * b.w * b.c;
            }
            b.cOffset += b.count;
        }
        return vkdnnSuccess;
    }
    if (dx)
    {
        std::swap(x, w);
        std::swap(p.aOffset, p.bOffset);
        p.ph = p.kh - 1 - p.ph;
        p.pw = p.kw - 1 - p.pw;
    }
    const uint32_t tiles = p.n * (((phase ? p.oh : p.h) + 3) / 4) * (((phase ? p.ow : p.w) + 3) / 4);
    const uint32_t channels = phase ? 4 * p.c : p.c;
    const bool dw = p.op == CONV_OP_FILTER;
    const uint32_t m = ((dw ? channels : tiles) + 31) / 32 * 32;
    const uint32_t n = ((dx ? channels : p.k) + 31) / 32 * 32;
    uint32_t reduction = dx ? p.k : channels;
    if (dw)
    {
        reduction = tiles;
    }
    uint32_t parts = 1;
    if (dw && m <= 128 && n <= 128)
    {
        if (five && reduction >= 1536) { parts = 2; }
        if (three && reduction >= 8192) { parts = 4; }
    }
    const uint32_t slab = parts * 32;
    const uint32_t k = (reduction + slab - 1) / slab * slab;
    const auto& limits = context->properties.limits;
    const bool fused = five && !dw && !validGradient && p.c == 32 && p.k == 32 && limits.maxComputeSharedMemorySize >= 32768 && (tiles + 3) / 4 <= limits.maxComputeWorkGroupCount[0];
    const uint64_t bytes = uint64_t(fused ? n * k : m * k + n * k + m * n * parts) * components * sizeof(float);
    if (bytes > limits.maxStorageBufferRange || bytes > 1024ull * 1024 * 1024 || limits.maxComputeSharedMemorySize < 16384
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || n > limits.maxComputeWorkGroupCount[1]
        || x == context->convolutionPartial || w == context->convolutionPartial || y == context->convolutionPartial)
    {
        return vkdnnErrorNotSupported;
    }
    auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    static constexpr uint32_t code32[] =
#include "convolution_five_transform_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "convolution_five_transform_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    static constexpr uint32_t three32[] =
#include "convolution_three_transform_spv.inc"
        ;
    static constexpr uint32_t three64[] =
#include "convolution_three_transform_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary threeCode[] = { three32, three64 };
    struct Stage
    {
        ConvolutionParams p;
        uint32_t rows, cols, depth, parts;
    };
    const Stage stage{ p, fused ? 0u : m, n, k, parts };
    auto tmp = context->convolutionPartial;
    vkdnnMemory_t io[] = { x, w, y, tmp };
    auto convert = [&](uint32_t count, uint32_t mode)
    {
        const uint32_t blocks = count / 64;
        const uint32_t width = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, io, 4, three ? threeCode : code, &stage, sizeof(stage), width, (blocks - 1) / width + 1, mode, nullptr, dw ? parts : 0);
    };
    if (fused)
    {
        static constexpr uint32_t fused32[] =
#include "convolution_five_fused_spv.inc"
            ;
        static constexpr uint32_t fused64[] =
#include "convolution_five_fused_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary fusedCode[] = { fused32, fused64 };
        status = convert(n * k, WINOGRAD_IMAGE_FILTER);
        if (status != vkdnnSuccess) { return status; }
        return dispatchBuffers(context, io, 4, fusedCode, &stage, sizeof(stage), (tiles + 3) / 4, 1);
    }
    status = convert(m * k, WINOGRAD_IMAGE_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    status = convert(n * k, WINOGRAD_IMAGE_FILTER);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    GemmParams g{};
    g.m = m;
    g.n = n;
    g.k = k;
    g.lda = m;
    g.ldb = n;
    g.ldc = m;
    g.alpha = 1;
    g.k = k / parts;
    g.strideA = k * components;
    g.bOffset = m * k * components;
    g.cOffset = g.bOffset + n * k * components;
    vkdnnMemory_t mat[] = { tmp, tmp, tmp };
    if (n % 96 == 0 && n <= 192 && ((dw && five && m <= 192 && k >= 1024) || (!dw && n == 96)))
    {
        status = dispatchBuffers(context, mat, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), m / 32, n / 96 * components * parts, GEMM_NT_REGISTER_SMALL_GRADIENT_WIDE, nullptr, g.k);
    }
    else if (dw && three && n % 64 == 0 && m <= 192 && n <= 192 && k >= 8192)
    {
        status = dispatchBuffers(context, mat, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), m / 32, n / 64 * components * parts, GEMM_NT_REGISTER_SMALL_GRADIENT);
    }
    else
    {
        status = dispatchBuffers(context, mat, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), (m + 63) / 64, (n + 63) / 64 * components * parts, n % 64 == 0 ? GEMM_NT_REGISTER_SAMPLED_INPUT : GEMM_NT_REGISTER_MASKED_PANEL);
    }
    if (status != vkdnnSuccess)
    {
        return status;
    }
    return convert(m * n, WINOGRAD_IMAGE_OUTPUT);
}
// Dense NCHW panels concatenate spatial sites across images. For dW the
// reduction runs over those sites, while dX exchanges input and output channels.
vkdnnError_t denseConvolutionProduct(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    const bool dx = p.op == CONV_OP_DX, filter = p.op == CONV_OP_FILTER;
    const auto& limits = context->properties.limits;
    const bool paddedForward = !dx && !filter && p.sh >= 2 && p.sw >= 2 && p.kh == p.kw && (p.kh == 3 || p.kh == 5) && p.c >= 16 && p.c <= 64 && p.k >= 32 && p.k <= 64;
    const bool narrowPanel = paddedForward && p.kh == 3 && p.n == 1 && (p.k % 16 != 0 || p.k == 64) && p.sh == 2 && p.sw == 2 && uint64_t(p.oh) * p.ow >= 4096;
    // Disjoint windows can use the padded filter panel even with a partial channel block.
    const bool sampledFilter = filter && p.c >= 16 && p.c < 32 && p.kh >= 3 && p.kh <= 7 && p.kw >= 3 && p.kw <= 7 && p.sh >= p.kh && p.sw >= p.kw;
    const bool sampledPoint = dx && p.kh == 1 && p.kw == 1 && !p.ph && !p.pw && p.sh == 2 && p.sw == 2 && p.c % 128 == 0 && p.k % 128 == 0 && p.c >= 256 && p.k >= 512 && p.aOffset % 4 == 0 && p.n >= 8 && (uint64_t(p.n) * p.oh * p.ow) % 64 == 0 && uint64_t(p.n) * p.oh * p.ow <= 32768;
    // A sampled pointwise gradient can write the stride lattice directly.
    if (!sampledPoint && dx && p.kh == 1 && p.kw == 1 && (p.sh != 1 || p.sw != 1) && (p.n == 1 || p.k < 512)) { return vkdnnErrorNotSupported; }
    if (p.groups != 1 || p.mode != VKDNN_CROSS_CORRELATION || p.fc != p.c || p.dh != 1 || p.dw != 1
        || (!paddedForward && !sampledFilter && (p.kh > 7 || p.kw > 7 || p.c % 16 || p.c < 32) && !(dx && p.c <= 4 && p.kh <= 11 && p.kw <= 11 && p.sh >= 3 && p.sw >= 3)) || (!paddedForward && (p.k < 48 || p.k % 16)) || p.c > 4096 || p.k > 4096
        || (!dx && !filter && p.bOffset % 4)
        || p.alpha == 0 || limits.maxComputeSharedMemorySize < 32768 || limits.maxComputeWorkGroupInvocations < 256 || limits.maxComputeWorkGroupSize[0] < 256
        || x == context->convolutionPartial || w == context->convolutionPartial || y == context->convolutionPartial)
    {
        return vkdnnErrorNotSupported;
    }
    // Keep the original direct kernels for small reductions and rectangular filters.
    const bool sparse = p.sh >= 3 || p.sw >= 3;
    const bool splitSpatial = sparse && ((p.sh >= p.kh && p.sw >= p.kw) || (filter && p.kh == 7 && p.kw == 7 && p.sh >= 4 && p.sw >= 4));
    if (!sparse && (p.kh != p.kw || (p.kh != 1 && p.kh != 3 && p.kh != 5))) { return vkdnnErrorNotSupported; }
    const uint64_t outputSites = uint64_t(p.n) * p.oh * p.ow;
    const bool shortPoint = p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && outputSites <= 512 && p.k >= 256;
    const bool shortGradient = sampledPoint || dx && (shortPoint || ((outputSites <= 192 || (p.kh == 3 && p.kw == 3 && outputSites <= 1024 && p.k >= 256) || (p.sh == 2 && p.sw == 2 && outputSites <= 512 && p.k >= 256)) && p.c % 64 == 0)) && p.aOffset % 4 == 0;
    const bool point = !dx && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && p.c >= 128 && p.k >= 64 && (p.c | p.k) % (filter ? 32u : 64u) == 0;
    const bool wideFold = dx && p.sh == 2 && p.sw == 2 && p.kh == 5 && p.kw == 5 && p.c <= 64 && p.k <= 128;
    if (!paddedForward && !sparse && !point && !shortGradient && !wideFold && (p.c < 128 || p.k < 128 || (filter && p.kh == 1 && p.sh * p.sw != 1))) { return vkdnnErrorNotSupported; }
    const bool fold = dx && (shortGradient || p.sh != 1 || p.sw != 1);
    const uint64_t sites = dx && !fold ? uint64_t(p.n) * p.h * p.w : uint64_t(p.n) * p.oh * p.ow;
    if ((!shortGradient && !filter && !point && sites < 256) || !sites || sites > (wideFold ? 524288u : 131072u)) { return vkdnnErrorNotSupported; }
    uint32_t alignment = 128;
    if (shortGradient)
    {
        alignment = 32;
        if (sites > 192 && sites <= 224 && p.kh == 3 && p.kw == 3 && p.k >= 512 && p.c % 64 == 0) { alignment = 64; }
    }
    else if (filter)
    {
        alignment = sites < 512 ? 16 : 128;
        if ((point && sites >= 512) || splitSpatial) { alignment = 1024; }
        if (splitSpatial && p.kh >= 5 && p.k == 64) { alignment = 256; }
    }
    const uint32_t rows = (uint32_t(sites) + alignment - 1) / alignment * alignment;
    const uint32_t patchChannels = dx ? p.k : p.c;
    uint32_t features = fold ? p.k : patchChannels * p.kh * p.kw;
    if (narrowPanel) { features = (features + 31) / 32 * 32; }
    else if (filter || paddedForward)
    {
        features = (features + 127) / 128 * 128;
    }
    const uint32_t outputChannels = dx ? p.c : p.k;
    uint32_t outputs = fold ? p.c * p.kh * p.kw : outputChannels;
    if (narrowPanel) { outputs = 64; }
    const uint64_t patches = uint64_t(rows) * features;
    const uint64_t product = patches + (filter ? uint64_t(rows) * p.k : 0) + ((dx && !shortGradient) || paddedForward ? uint64_t(outputs) * features : 0);
    uint32_t slices = 1;
    if (shortGradient)
    {
        const uint32_t tiles = (rows / 32) * ((outputs + 63) / 64);
        while (rows > 64 && tiles * slices < 320 && slices < 16 && p.k % (16 * slices) == 0 && p.k / slices >= 256)
        {
            slices *= 2;
        }
    }
    else if (!fold)
    {
        const uint32_t tiles = ((filter ? features : rows) / 128) * ((outputs + 127) / 128);
        const uint32_t depth = filter ? rows : features;
        const uint32_t maxSlices = (point || splitSpatial) && filter ? 128 : 16;
        uint32_t minDepth = (point || splitSpatial) ? 128 : 512;
        if (paddedForward) { minDepth = 64; }
        if (paddedForward && p.kh == 3) { minDepth = 1024; }
        while (tiles * slices < (point ? 384u : 256u) && slices < maxSlices && depth % (32 * slices) == 0 && depth / slices >= minDepth) { slices *= 2; }
    }
    const bool thinFilter = filter && splitSpatial && outputs == 64 && rows % 256 == 0;
    if (thinFilter) { slices = 8; }
    if (filter && p.kh == 3 && p.kw == 3 && sites >= 256 && sites <= 512 && rows % 80 == 0) { slices = 5; }
    if (narrowPanel || sampledPoint) { slices = 1; }
    const bool splitPlane = shortGradient && rows == 64 && p.kh == 3 && p.kw == 3 && outputs % 64 == 0 && p.k >= 1024 && p.k % 128 == 0;
    if (splitPlane) { slices = 4; }
    if (shortGradient && ((rows / 32) * slices > limits.maxComputeWorkGroupCount[1] || (outputs + 63) / 64 > limits.maxComputeWorkGroupCount[0])) { return vkdnnErrorNotSupported; }
    const uint64_t size = product + uint64_t(filter ? features : rows) * outputs * slices;
    if (size * 4 > limits.maxStorageBufferRange || size * 4 > 1536ull * 1024 * 1024 || (!fold && p.count > size) || !p.count) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t pack32[] =
#include "convolution_dense_pack_spv.inc"
        ;
    static constexpr uint32_t pack64[] =
#include "convolution_dense_pack_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary pack[] = { pack32, pack64 };
    struct PackParams
    {
        ConvolutionParams conv;
        uint32_t rows, patchSize, productOffset, slices;
    };
    // Keep the expanded gradient and its fold in cache. Use equal image blocks
    // so every dispatch reuses the same workspace and launch geometry.
    constexpr uint32_t blockElements = 12 * 1024 * 1024;
    if (wideFold && !shortGradient && size > blockElements && p.n >= 2 && p.oh * p.ow >= 256 && p.k <= 128
        && uint64_t(p.bOffset) + sites * p.k <= UINT32_MAX && uint64_t(p.cOffset) + p.count <= UINT32_MAX)
    {
        uint32_t block = uint32_t(blockElements * uint64_t(p.n) / size);
        while (block && p.n % block) { --block; }
        if (block && block < p.n && block * p.oh * p.ow > 512)
        {
            auto batch = p;
            batch.n = block;
            batch.count = p.count / p.n * block;
            for (uint32_t first = 0; first < p.n; first += block)
            {
                auto result = denseConvolutionProduct(context, x, w, y, batch);
                if (result != vkdnnSuccess) { return result; }
                batch.bOffset += block * p.k * p.oh * p.ow;
                batch.cOffset += batch.count;
            }
            return vkdnnSuccess;
        }
    }
    const PackParams stage{ p, rows, uint32_t(patches), uint32_t(product), slices };
    auto status = reservePartial(context, size * 4, PartialPolicy::TryNext);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    const auto scratch = context->convolutionPartial;
    auto convert = [&](bool store)
    {
        vkdnnMemory_t io[] = { store ? scratch : x, w, store ? y : scratch };
        uint32_t count = store ? p.count : stage.productOffset;
        if (!store && narrowPanel) { count = ((features + 2) / 3) * rows + stage.productOffset - stage.patchSize; }
        if (!store && filter && (p.kh == 7 || p.kh == 5) && p.kh == p.kw)
        {
            count = ((features + p.kw - 1) / p.kw + p.k) * rows;
        }
        if (store && shortGradient && p.kh == 1 && p.kw == 1 && p.sh == 2 && p.sw == 2 && !p.ph && !p.pw && p.beta == 1 && p.w % 2 == 0 && p.h % 2 == 0 && rows >= 256 && slices == 1 && outputs % 64 == 0) { count /= 4; }
        if (store && wideFold && !shortGradient && p.w % 2 == 0 && p.ph == 2 && p.pw == 2) { count /= 2; }
        uint32_t groups = (count - 1) / 256 + 1;
        uint32_t gx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, io, 3, pack, &stage, sizeof(stage), gx, (groups - 1) / gx + 1, uint32_t(store));
    };
    status = convert(false);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    // On longer site panels, write the spatial dimension contiguously for the fold.
    if (splitPlane || (shortGradient && outputs % 64 == 0 && (rows >= 256 || (rows == 64 && p.k >= 1024)) && slices == 1))
    {
        GemmParams g{};
        g.m = g.lda = g.ldc = rows;
        g.n = g.ldb = outputs;
        g.k = p.k;
        g.bOffset = p.aOffset;
        g.cOffset = stage.productOffset;
        g.alpha = 1;
        vkdnnMemory_t inputs[] = { scratch, x, scratch };
        if (splitPlane)
        {
            g.k /= slices;
            status = dispatchBuffers(context, inputs, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), 1, outputs / 64 * slices, GEMM_NT_REGISTER_SAMPLED_INPUT);
        }
        else if (sampledPoint && rows >= 4096 && rows % 128 == 0)
        {
            status = dispatchBuffers(context, inputs, 3, gemmNtSquarePanelSpirv, &g, sizeof(g), rows / 128, outputs / 128, GEMM_NT_SQUARE_WIDE_WRITE);
        }
        else
        {
            status = dispatchBuffers(context, inputs, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), (rows + 63) / 64, outputs / 64, GEMM_NT_REGISTER_TAIL_NARROW);
        }
        if (status != vkdnnSuccess) { return status; }
        return convert(true);
    }
    if (shortGradient)
    {
        static constexpr uint32_t short32[] =
#include "convolution_short_dx_spv.inc"
            ;
        static constexpr uint32_t short64[] =
#include "convolution_short_dx_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { short32, short64 };
        vkdnnMemory_t buffers[] = { x, scratch };
        status = dispatchBuffers(context, buffers, 2, code, &stage, sizeof(stage), (outputs + 63) / 64, (rows / 32) * slices);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return convert(true);
    }
    GemmParams g{};
    g.m = filter ? features : rows;
    g.n = outputs;
    g.k = filter ? rows : features;
    g.transa = uint32_t(filter || slices > 1);
    g.lda = !filter && slices > 1 ? features : rows;
    g.ldb = g.k;
    g.k /= slices;
    g.ldc = g.m;
    g.alpha = 1;
    g.bOffset = filter || dx || paddedForward ? stage.patchSize : p.bOffset;
    g.cOffset = stage.productOffset;
    vkdnnMemory_t io[] = { scratch, filter || dx || paddedForward ? scratch : w, scratch };
    if (thinFilter)
    {
        status = dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), g.m / 64, slices, GEMM_TN_REGISTER_SPLIT);
        if (status != vkdnnSuccess) { return status; }
        return convert(true);
    }
    // A single image with no spatial padding already has the final NCHW pitch.
    if (narrowPanel && p.k < outputs && sites == rows && p.cOffset % 4 == 0)
    {
        g.n = p.k;
        g.cOffset = p.cOffset;
        g.alpha = p.alpha;
        g.beta = p.beta;
        io[2] = y;
        return dispatchBuffers(context, io, 3, gemmNnRegisterTileSpirv, &g, sizeof(g), g.m / 64, 1, GEMM_BETA_MASKED);
    }
    if (narrowPanel && p.k == outputs && sites == rows && p.cOffset % 4 == 0)
    {
        g.cOffset = p.cOffset;
        g.alpha = p.alpha;
        g.beta = p.beta;
        io[2] = y;
        g.ldb = outputs;
        return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), g.m / 64, 1, p.beta == 0 ? GEMM_NT_REGISTER_TAIL_NARROW : GEMM_NT_REGISTER_ACCUMULATE);
    }
    if (narrowPanel)
    {
        status = dispatchBuffers(context, io, 3, gemmNnRegisterTileSpirv, &g, sizeof(g), g.m / 64, 1, GEMM_BETA_FIXED);
        if (status != vkdnnSuccess) { return status; }
        return convert(true);
    }
    uint32_t writeMode = GEMM_TN_SQUARE_OVERWRITE;
    if (slices > 1) { writeMode = GEMM_TN_SQUARE_WIDE_WRITE; }
    else if (outputs % 128) { writeMode = GEMM_TN_SQUARE_MASKED_WRITE; }
    status = dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &g, sizeof(g), g.m / 128, ((g.n + 127) / 128) * slices, writeMode);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    return convert(true);
}
