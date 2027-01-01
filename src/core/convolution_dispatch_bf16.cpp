#include "context_internal.h"
#include "convolution_routes_bf16.h"
#include <optional>

namespace vkdnn
{
namespace
{
static constexpr uint32_t bf32[] =
#include "point_conv_bf16_spv.inc"
    ;
static constexpr uint32_t bf64[] =
#include "point_conv_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

static constexpr uint32_t group32[] =
#include "group_conv_bf16_spv.inc"
    ;
static constexpr uint32_t group64[] =
#include "group_conv_bf16_index64_spv.inc"
    ;
static constexpr uint32_t subgroup32[] =
#include "subgroup_conv_bf16_spv.inc"
    ;
static constexpr uint32_t subgroup64[] =
#include "subgroup_conv_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary subgroupCode[] = { subgroup32, subgroup64 };
static constexpr vkdnn::ShaderBinary groupCode[] = { group32, group64 };

struct TensorConvPush
{
    ConvolutionParams params;
    uint32_t parts;
};
std::optional<vkdnnError_t> dispatchProduct(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    const auto& limits = context->properties.limits;
    // Pack the spatial and batch axes contiguously, with output partials at the start of scratch.
    const uint64_t packedRows = uint64_t(flags.depth) + (flags.dw ? flags.kg : 0);
    // Reuse the packed panel across equal batch slices. dW accumulates a
    // distinct FP32 partial per slice and rounds only after the final sum.
    constexpr uint64_t scratchLimit = 64ull * 1024 * 1024;
    uint32_t slices = 1;
    if (flags.packedProduct && flags.patch)
    {
        const uint64_t estimate = uint64_t(flags.sites) * packedRows * sizeof(uint16_t) + uint64_t(p.count) * sizeof(float);
        while (slices < 4 && estimate > scratchLimit * slices && p.n % (2 * slices) == 0) { slices *= 2; }
    }
    const uint32_t sliceSites = flags.sites / slices;
    const uint32_t sliceCount = flags.dw ? p.count : p.count / slices;
    const uint32_t packedPitch = flags.plane >= 4 ? (sliceSites + 3) / 4 * 4 : sliceSites;
    const uint64_t packed = flags.directProduct ? 0 : uint64_t(packedPitch) * packedRows;
    const uint64_t resultPitch = (uint64_t(sliceCount) + 3) / 4 * 4;
    const uint32_t rows = flags.dw ? flags.depth : sliceSites;
    uint32_t reduction = flags.dw ? packedPitch : flags.depth;
    if (flags.directProduct) { reduction = flags.plane; }
    constexpr uint32_t panel = 64;
    const uint32_t gx = (rows - 1) / panel + 1, gy = (flags.kg - 1) / panel + 1;
    // Interleave K tiles when the output grid alone cannot fill the GPU.
    constexpr uint32_t targetGroups = 512;
    constexpr uint32_t panelDepth = 384;
    const uint32_t batches = flags.directProduct ? p.n : 1;
    const uint32_t desired = std::min(1u + (targetGroups - 1) / (gx * gy) / batches, 1u + (reduction - 1) / panelDepth);
    const uint64_t panelBytes = packed * sizeof(uint16_t);
    const uint64_t available = scratchLimit - std::min(panelBytes, scratchLimit);
    const uint64_t partitionBytes = batches * resultPitch * sizeof(float) * (flags.dw ? slices : 1);
    const uint32_t partitions = std::max(1u, std::min(desired, uint32_t(available / partitionBytes)));
    const uint32_t gridParts = partitions * batches;
    const uint32_t parts = flags.dw ? gridParts * slices : gridParts;
    TensorConvPush packedStage{ p, parts };
    packedStage.params.n /= slices;
    packedStage.params.count = sliceCount;
    const uint64_t bytes = parts * resultPitch * sizeof(float) + packed * sizeof(uint16_t);
    if (gx <= limits.maxComputeWorkGroupCount[0] && uint64_t(gy) * gridParts <= limits.maxComputeWorkGroupCount[1]
        && bytes <= scratchLimit && bytes <= limits.maxStorageBufferRange)
    {
        auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext);
        if (status == vkdnnSuccess)
        {
            vkdnnMemory_t buffers[] = { x, w, y, context->convolutionPartial };
            for (uint32_t slice = 0; slice < slices; ++slice)
            {
                const uint32_t first = slice * packedStage.params.n;
                packedStage.params.aOffset = p.aOffset + first * p.c * p.h * p.w;
                if (flags.dw) { packedStage.params.bOffset = p.bOffset + first * p.k * flags.plane; }
                else
                {
                    packedStage.params.cOffset = p.cOffset + slice * sliceCount;
                }
                if (flags.packedProduct)
                {
                    const uint32_t elementsPerBlock = flags.plane >= 4 ? 512 : 128;
                    const uint32_t blocks = (uint32_t(packed) + elementsPerBlock - 1) / elementsPerBlock;
                    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                    status = dispatchBuffers(context, buffers, 4, groupCode, &packedStage, sizeof(packedStage), mx, (blocks - 1) / mx + 1, CONV_OP_EXPANDED, nullptr, p.kh, p.kw, false, p.ow);
                    if (status != vkdnnSuccess) { return status; }
                }
                GemmParams product{};
                product.m = product.ldc = rows;
                product.lda = flags.directProduct ? flags.plane : packedPitch;
                product.n = flags.kg;
                product.k = product.ldb = reduction;
                product.transa = flags.dw;
                product.aOffset = flags.directProduct ? p.aOffset : uint32_t(parts * resultPitch * 2);
                product.strideC = uint32_t(resultPitch);
                if (flags.dw) { product.cOffset = slice * gridParts * product.strideC; }
                product.bOffset = flags.dw && flags.packedProduct ? product.aOffset + flags.depth * packedPitch : p.bOffset;
                product.alpha = 1;
                product.batches = batches;
                if (flags.directProduct)
                {
                    product.strideA = flags.plane * flags.depth;
                    product.strideB = flags.plane * flags.kg;
                }
                vkdnnMemory_t inputs[] = { flags.directProduct ? x : context->convolutionPartial, flags.dw && flags.packedProduct ? context->convolutionPartial : w, context->convolutionPartial };
                const auto* matrix = reduction % 64 == 0 ? gemmBf16WorkgroupWideKSpirv : gemmBf16WorkgroupSpirv;
                status = dispatchBuffers(context, inputs, 3, matrix, &product, sizeof(product), gx, gy * gridParts, product.transa, nullptr, 0, partitions);
                if (status != vkdnnSuccess) { return status; }
                if (flags.dw && slice + 1 < slices) { continue; }
                const uint32_t resultBlocks = (sliceCount + 127) / 128;
                const uint32_t nx = std::min(resultBlocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, buffers, 4, groupCode, &packedStage, sizeof(packedStage), nx, (resultBlocks - 1) / nx + 1, CONV_OP_FOLD_OUTPUT, nullptr, p.kh, p.kw);
                if (status != vkdnnSuccess) { return status; }
            }
            return vkdnnSuccess;
        }
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> dispatchFold(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    const auto& limits = context->properties.limits;
    const TensorConvPush single{ p, 1 };
    const uint32_t gx = (flags.plane + 63) / 64;
    const uint32_t capacity = flags.patchLimit / flags.plane / flags.taps;
    const uint32_t channels = capacity >= p.fc ? p.fc : capacity / 64 * 64;
    if (!channels || (channels < p.fc && (!context->isNvidiaVendor() || !flags.parityFold))) { return std::nullopt; }
    const uint32_t images = std::min(p.n, capacity / channels);
    const uint32_t columns = channels * flags.taps;
    const uint64_t gy = uint64_t(images) * ((columns + 63) / 64);
    const size_t bytes = size_t(images) * flags.plane * columns * sizeof(float);
    if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1] && bytes <= limits.maxStorageBufferRange)
    {
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status == vkdnnSuccess)
        {
            GemmParams product{};
            product.m = product.lda = product.ldc = flags.plane;
            product.ldb = flags.depth;
            product.k = flags.kg;
            product.transb = 1;
            product.alpha = 1;
            product.strideA = flags.plane * flags.kg;
            vkdnnMemory_t inputs[] = { w, x, context->convolutionPartial };
            vkdnnMemory_t buffers[] = { x, w, y, context->convolutionPartial };
            const uint32_t kernel = flags.parityFold && p.kh * p.kw >= 6 ? CONV_OP_DX_FOLD_STRIDED : CONV_OP_FOLD;
            // Only split channels when an image cannot fit. Keep the original filter row stride.
            for (uint32_t first = 0; first < p.n; first += images)
            {
                product.batches = std::min(p.n - first, images);
                product.aOffset = p.bOffset + first * product.strideA;
                for (uint32_t base = 0; base < p.fc; base += channels)
                {
                    const uint32_t width = std::min(channels, p.fc - base);
                    product.n = width * flags.taps;
                    product.bOffset = p.aOffset + base * flags.taps;
                    product.strideC = flags.plane * product.n;
                    const uint32_t groupsY = product.batches * ((product.n + 63) / 64);
                    status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupSpirv, &product, sizeof(product), gx, groupsY, 0, nullptr, 1);
                    if (status != vkdnnSuccess) { return status; }
                    auto fold = single;
                    fold.params.n = product.batches;
                    fold.params.c = fold.params.fc = width;
                    fold.params.count = product.batches * width * p.h * p.w;
                    fold.params.cOffset += (first * p.c + base) * p.h * p.w;
                    const uint32_t blocks = (fold.params.count - 1) / 128 + 1;
                    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                    status = dispatchBuffers(context, buffers, 4, groupCode, &fold, sizeof(fold), mx, (blocks - 1) / mx + 1, kernel, nullptr, p.kh, p.kw);
                    if (status != vkdnnSuccess) { return status; }
                }
            }
            return vkdnnSuccess;
        }
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    return std::nullopt;
}

vkdnnError_t dispatchDirect(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    const auto& limits = context->properties.limits;
    const TensorConvPush single{ p, 1 };
    const uint32_t spatial = flags.patch && flags.dx ? p.h * p.w : p.oh * p.ow;
    uint32_t parts = 1;
    uint64_t jobs = 0;
    if (flags.dw)
    {
        const uint32_t tiles = flags.scalar ? p.count : p.groups * ((p.fc * p.kh * p.kw + 31) / 32) * ((flags.kg + flags.rowTile - 1) / flags.rowTile);
        const uint32_t chunks = (spatial + 31) / 32;
        const uint32_t target = flags.patch || tiles < 16 ? 1024 : 4096;
        parts = std::min((target - 1) / tiles + 1, p.n * chunks);
        if (flags.patch && !flags.scalar && (spatial < 16 || (p.n * p.groups > 1 && flags.kg * flags.plane % 8))) { parts = std::min(parts, (p.n * spatial + 31) / 32); }
        if (flags.scalar) { parts = std::min(parts, (p.n * spatial - 1) / 512 + 1); }
        jobs = uint64_t(tiles) * parts;
        // One output per group lets every input channel reuse its gradient across all taps.
        if (flags.patch && flags.scalar && flags.kg == 1 && p.kh * p.kw <= 16)
        {
            parts = std::min(1 + (p.n * spatial - 1) / 512, 1 + 8191 / p.c);
            jobs = uint64_t(p.c) * parts;
        }
    }
    else if (flags.subgroupPatch)
    {
        const uint32_t height = flags.dx ? p.h : p.oh;
        jobs = (uint64_t(p.n) * ((flags.outputChannels + 15) / 16) * height * ((flags.rowWidth + 15) / 16) + 3) / 4;
    }
    else if (flags.tiledForward)
    {
        jobs = uint64_t(p.n) * p.groups * ((flags.kg + 31) / 32) * p.oh * ((p.ow + 31) / 32);
    }
    else if (flags.patchDx)
    {
        jobs = uint64_t(p.n) * p.groups * ((p.fc + 31) / 32) * ((p.h - 1) / (4 * p.sh) + 1) * ((p.w - 1) / (8 * p.sw) + 1) * p.sh * p.sw;
    }
    else if (flags.tiledDx)
    {
        jobs = uint64_t(p.n) * p.groups * ((p.fc + 31) / 32) * ((p.h - 1) / p.sh + 1) * ((p.w - 1) / (32 * p.sw) + 1) * p.sh * p.sw;
    }
    else if (flags.scalar) { jobs = (p.count - 1) / 128 + 1; }
    else
    {
        const uint32_t channels = p.op == CONV_OP_DIRECT ? p.k / p.groups : p.fc;
        // Group input pixels by parity. Each phase needs only the corresponding filter taps.
        const uint32_t phaseArea = flags.phases ? ((p.h + 1) / 2) * ((p.w + 1) / 2) : spatial;
        jobs = uint64_t(p.n) * p.groups * ((channels + flags.rowTile - 1) / flags.rowTile) * ((phaseArea + 31) / 32) * (flags.phases ? 4 : 1);
        if (flags.patch)
        {
            const uint32_t channelsIn = flags.dx ? flags.kg : p.fc;
            if (uint64_t(channelsIn) * p.kh * p.kw > INT32_MAX) { return vkdnnErrorNotSupported; }
            const uint32_t chunks = (channelsIn * p.kh * p.kw + 31) / 32;
            parts = std::min(uint32_t(1023 / jobs + 1), (chunks + 3) / 4);
            jobs *= parts;
        }
    }
    if (jobs > UINT32_MAX) { return vkdnnErrorNotSupported; }
    const TensorConvPush stage{ p, parts };
    vkdnnMemory_t io[] = { x, w, y, y };
    if (flags.tiledDx || flags.tiledForward)
    {
        const size_t paddedWeights = size_t(p.groups) * ((flags.kg + 31) / 32 * 32) * ((p.fc + 31) / 32 * 32) * p.kh * p.kw;
        size_t inputElements = 0;
        if (flags.subgroupPatch && flags.packedPatch)
        {
            const uint64_t width = (flags.rowWidth + 15ull) / 16 * 16 + (p.kw - 1ull) * p.dw;
            const uint64_t height = (flags.dx ? p.h : p.oh) + (p.kh - 1ull) * p.dh;
            if (width > 65536 || height > 65536) { return vkdnnErrorNotSupported; }
            inputElements = (width * height * p.n + 15) / 16 * 16 * ((flags.inputChannels + 15) / 16 * 16);
        }
        const size_t bytes = (paddedWeights + inputElements) * sizeof(uint16_t);
        if (bytes > limits.maxStorageBufferRange || bytes > 64ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
        if (inputElements)
        {
            const uint32_t groups = uint32_t(inputElements / 256 + paddedWeights / flags.taps / 16 * ((flags.taps + 15) / 16));
            const uint32_t nx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
            status = dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), nx, (groups - 1) / nx + 1, p.kh, nullptr, p.kw, CONV_OP_TRANSFORM_INPUT, false, flags.inputChannels);
        }
        else
        {
            const uint32_t blocks = uint32_t((paddedWeights + 127) / 128);
            const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
            vkdnnMemory_t weights[] = { flags.tiledForward ? w : x, w, y, context->convolutionPartial };
            status = dispatchBuffers(context, weights, 4, groupCode, &single, sizeof(single), mx, (blocks - 1) / mx + 1, CONV_OP_TRANSFORM, nullptr, p.kh, p.kw);
        }
        if (status != vkdnnSuccess) { return status; }
    }
    if (parts > 1)
    {
        const size_t bytes = size_t(parts) * p.count * sizeof(float);
        if (bytes > limits.maxStorageBufferRange || bytes > 64ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
    }
    const uint32_t gx = std::min(uint32_t(jobs), limits.maxComputeWorkGroupCount[0]);
    vkdnnError_t status;
    if (flags.patch && flags.scalar)
    {
        status = dispatchBuffers(context, io, 4, groupCode, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, flags.sparseGroup ? CONV_OP_DX_SPLIT : p.op, nullptr, p.kh, p.kw);
    }
    else if (flags.patch)
    {
        static constexpr uint32_t bf32[] =
#include "implicit_conv_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "implicit_conv_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary implicit[] = { bf32, bf64 };

        uint32_t kernel = p.op;
        if (flags.patchDx) { kernel = CONV_OP_DX_PATCH; }
        else if (flags.tiledDx) { kernel = p.sh == 1 && p.sw == 1 ? CONV_OP_IMPLICIT_DX_WIDE : CONV_OP_DX_SPLIT_WIDE; }
        else if (flags.phases) { kernel = CONV_OP_DX_SPLIT; }
        if (flags.tripleFilter) { kernel = CONV_OP_DW_PANEL_WIDE; }
        else if (flags.wideFilter) { kernel = CONV_OP_DW_PANEL; }
        else if (flags.tiledForward) { kernel = CONV_OP_TILED_INPUT; }
        else if (flags.wideForward) { kernel = CONV_OP_DIRECT_TILE; }
        if (flags.subgroupPatch)
        {
            kernel = flags.dx ? CONV_OP_DX_SUBGROUP : CONV_OP_FORWARD_SUBGROUP;
            if (flags.packedPatch) { kernel = flags.dx ? CONV_OP_DX_SUBGROUP_PACKED : CONV_OP_FORWARD_SUBGROUP_PACKED; }
        }
        const bool offsetSlices = flags.dw ? (p.n * p.groups > 1 && flags.kg * flags.plane % 8) : (!flags.dx && p.groups > 1 && flags.kg * flags.depth % 8);
        const uint32_t gy = (uint32_t(jobs) - 1) / gx + 1;
        if (flags.subgroupPatch) { status = dispatchBuffers(context, io, 4, subgroupCode, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, flags.inputChannels); }
        else
        {
            status = dispatchBuffers(context, io, 4, implicit, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, offsetSlices);
        }
    }
    else
    {
        const bool offsetSlices = (p.groups > 1 && flags.kg * p.fc % 8) || (p.n * p.groups > 1 && ((p.fc * p.h * p.w) | (flags.kg * flags.plane)) % 8);
        status = dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, p.op, nullptr, p.sh, uint32_t(flags.scalar), false, offsetSlices);
    }
    if (status != vkdnnSuccess || parts == 1) { return status; }
    const uint32_t blocks = (p.count - 1) / (parts >= 64 ? 8 : 128) + 1;
    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), mx, (blocks - 1) / mx + 1, CONV_OP_PARTIAL_REDUCE, nullptr, p.sh);
}

}    // namespace
vkdnnError_t tensorConvBf16Buffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    if (!p.groups || !context->bf16CompactTile || !context->softmaxSubgroupSupported || ((p.aOffset | p.bOffset) & 7u)) { return vkdnnErrorNotSupported; }
    const auto plan = bf16ConvPlan(context, p);
    // Only a declined candidate may fall through. A submitted operation owns its result, including errors.
    for (uint32_t i = 0; i < plan.count; ++i)
    {
        switch (plan.routes[i])
        {
        case Bf16ConvRoute::Product:
            if (auto result = dispatchProduct(context, x, w, y, p, plan.flags)) { return *result; }
            break;
        case Bf16ConvRoute::Fold:
            if (auto result = dispatchFold(context, x, w, y, p, plan.flags)) { return *result; }
            break;
        case Bf16ConvRoute::Direct:
            return dispatchDirect(context, x, w, y, p, plan.flags);
        }
    }
    return vkdnnErrorNotSupported;
}
}    // namespace vkdnn
