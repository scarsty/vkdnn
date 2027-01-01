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
    // Store complete filter tiles directly, so scratch only holds patches and dY.
    // Schedule adjacent output channels together to keep the same patch tile in L2.
    const uint64_t panelElements = packedRows * flags.sites;
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dw && flags.packedProduct
        && p.groups == 1 && p.kh == p.kw && p.kh == 5 && p.fc >= 1024 && p.k >= 768
        && flags.plane >= 4 && flags.sites >= 4096 && ((p.fc | p.k | flags.sites) & 63u) == 0 && p.cOffset % 8 == 0
        && panelElements <= 256ull * 1024 * 1024 && panelElements * sizeof(uint16_t) <= limits.maxStorageBufferRange
        && flags.depth / 64 <= limits.maxComputeWorkGroupCount[1] && p.k / 64 <= limits.maxComputeWorkGroupCount[0])
    {
        auto status = reservePartial(context, size_t(panelElements * sizeof(uint16_t)), PartialPolicy::TryNext);
        if (status == vkdnnSuccess)
        {
            TensorConvPush pack{ p, 0 };
            vkdnnMemory_t buffers[] = { x, w, y, context->convolutionPartial };
            const uint32_t blocks = (uint32_t(panelElements) + 511) / 512;
            const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
            status = dispatchBuffers(context, buffers, 4, groupCode, &pack, sizeof(pack), mx, (blocks - 1) / mx + 1, CONV_OP_EXPANDED, nullptr, p.kh, p.kw, false, p.ow);
            if (status != vkdnnSuccess) { return status; }
            TensorConvPush gradient{ p, 1 };
            gradient.params.fc = flags.depth;
            gradient.params.aOffset = 0;
            gradient.params.bOffset = flags.depth * flags.sites;
            vkdnnMemory_t io[] = { context->convolutionPartial, context->convolutionPartial, y, y };
            return dispatchBuffers(context, io, 4, narrow, &gradient, sizeof(gradient), p.k / 64, flags.depth / 64, CONV_OP_DW_PANEL_WIDE);
        }
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Reuse the packed panel across equal batch slices. dW accumulates a
    // distinct FP32 partial per slice and rounds only after the final sum.
    // Large 3x3 gradients can exceed the ordinary workspace with the FP32 result alone.
    const bool largeFilter = context->isNvidiaVendor() && flags.dw && (flags.plane <= 64 || (flags.plane <= 400 && flags.sites <= 2048)) && p.count > 16u * 1024 * 1024
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1;
    const bool strideFilter = context->isNvidiaVendor() && flags.dw && flags.sites >= 1024 && (flags.sites >= 2048 || p.beta == 0) && flags.plane <= 400
        && (flags.plane <= 64 || flags.kg > p.fc) && p.count >= (flags.plane > 196 ? 4u : 8u) * 1024 * 1024
        && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1;
    const bool widePatchFilter = context->isNvidiaVendor() && flags.dw && p.kh == 5 && p.kw == 5 && (p.fc >= 64 || (p.sh == 2 && p.sw == 2 && p.fc >= 32 && flags.sites >= 131072)) && flags.kg >= 64
        && p.fc <= 128 && flags.kg <= 128 && flags.sites >= 16384;
    const bool deepFilter = context->isNvidiaVendor() && flags.dw && p.kh == 5 && p.kw == 5 && ((flags.plane <= 128 && flags.sites >= 8192 && flags.kg >= 512 && p.fc >= 512) || (flags.plane <= 512 && flags.sites >= 1024 && flags.sites < 4096 && p.fc > flags.kg && flags.kg >= 384));
    const bool longFilter = context->isNvidiaVendor() && flags.dw && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && ((flags.sites >= 65536 && flags.plane <= 1024 && p.fc == flags.kg && p.fc >= 128 && p.fc <= 192)
            || (flags.sites >= 262144 && p.n >= 64 && p.fc == flags.kg && p.fc >= 64 && p.fc <= 128)
            || (flags.plane <= 256 && flags.sites >= 16384 && p.fc >= 256 && p.fc <= 384 && flags.kg >= 128 && flags.kg < p.fc));
    uint64_t scratchLimit = (longFilter || deepFilter || largeFilter || strideFilter || widePatchFilter) ? 320ull * 1024 * 1024 : 64ull * 1024 * 1024;
    // Preserve the per-image product when the FP32 batch of partial filters exceeds 64 MiB.
    if (context->isNvidiaVendor() && flags.directProduct && flags.plane >= 1024 && p.n <= 8)
    {
        scratchLimit = std::max<uint64_t>(scratchLimit, 128ull * 1024 * 1024);
    }
    // Avoid partial filter reductions when a single stride-two panel fits the extended workspace.
    if (context->isNvidiaVendor() && flags.dw && flags.packedProduct && p.sh == 2 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.kh == p.kw && flags.plane >= 512 && flags.plane <= 1024
        && ((p.kh == 3 && flags.sites >= 16384 && p.fc <= 256 && p.fc >= flags.kg && flags.kg >= 128)
            || (p.kh == 5 && p.fc >= 512 && flags.kg > p.fc)))
    {
        constexpr uint64_t panelLimit = 192ull * 1024 * 1024;
        const uint64_t pitch = (uint64_t(flags.sites) + 3) / 4 * 4;
        const uint64_t bytes = pitch * packedRows * sizeof(uint16_t) + uint64_t(p.count) * sizeof(float);
        if (bytes <= panelLimit && bytes <= limits.maxStorageBufferRange) { scratchLimit = std::max(scratchLimit, panelLimit); }
    }
    uint32_t slices = 1;
    if (flags.packedProduct && flags.patch)
    {
        const uint64_t estimate = uint64_t(flags.sites) * packedRows * sizeof(uint16_t) + uint64_t(p.count) * sizeof(float);
        // Short wide 3x3 projections benefit from packing the entire reduction in one pass.
        if (context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
            && flags.sites > 2048 && flags.sites <= 4096 && p.fc >= 192 && flags.kg >= 192)
        {
            scratchLimit = std::max<uint64_t>(scratchLimit, 96ull * 1024 * 1024);
        }
        if (context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && bf16WideForwardPanel(p))
        {
            scratchLimit = std::max<uint64_t>(scratchLimit, 224ull * 1024 * 1024);
        }
        while (slices < 4 && estimate > scratchLimit * slices && p.n % (2 * slices) == 0) { slices *= 2; }
        const bool wideForward = !flags.dw && ((flags.plane >= 1024 && p.fc >= 256 && flags.kg >= 128) || (flags.plane >= 512 && p.fc >= 128 && p.fc < 256 && flags.kg >= 192));
        const bool wideFilter = flags.dw && p.fc >= 256 && flags.kg >= 128
            && (flags.plane >= 16384 || (p.n >= 32 && p.fc == flags.kg && flags.plane >= 3072));
        const bool deepPanel = flags.dw && p.fc >= flags.kg && flags.kg >= 384
            && (flags.plane >= 1024 || p.n <= 16 || p.n % 64 == 0);
        const bool stridedPanel = p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2 && flags.plane >= 1024
            && ((p.fc >= 512 && flags.kg >= 512) || (!flags.dw && p.fc >= 384 && flags.kg >= 384));
        const bool largePanel = context->isNvidiaVendor() && p.dh == 1 && p.dw == 1 && flags.sites >= 4096
            && ((p.kh == 5 && p.kw == 5 && (wideForward || wideFilter || deepPanel)) || stridedPanel);
        const uint64_t sliceBytes = uint64_t(flags.sites / slices) * packedRows * sizeof(uint16_t)
            + (flags.dw ? uint64_t(p.count) * slices : p.count / slices) * sizeof(float);
        const bool splitForward = context->isNvidiaVendor() && !flags.dw && p.kh == 5 && p.kw == 5
            && p.sh == 2 && p.sw == 2 && flags.plane >= 512 && flags.sites >= 16384 && p.fc >= 128 && p.fc <= 256 && flags.kg >= 128;
        if ((largePanel || splitForward) && sliceBytes > scratchLimit)
        {
            // Each dW slice needs its own full FP32 result, while forward slices reuse the same output buffer.
            const uint64_t limit = std::min<uint64_t>((splitForward ? 96ull : 512ull) * 1024 * 1024, limits.maxStorageBufferRange);
            for (uint32_t count = 1; count <= std::min(p.n, 32u); ++count)
            {
                if (p.n % count) { continue; }
                const uint64_t pitch = (uint64_t(flags.sites / count) + 3) / 4 * 4;
                const uint64_t output = flags.dw ? uint64_t(p.count) * count : p.count / count;
                if (pitch * packedRows * sizeof(uint16_t) + output * sizeof(float) <= limit)
                {
                    scratchLimit = limit;
                    slices = count;
                    break;
                }
            }
        }
        // For large dense forward panels, use equal whole-image slices even for non-power-of-two batches.
        if (estimate > scratchLimit * slices && context->isNvidiaVendor() && p.op == CONV_OP_DIRECT
            && p.kh == 5 && p.kw == 5 && flags.plane <= 1024 && p.fc >= 256 && flags.kg >= 256)
        {
            for (uint32_t count = slices + 1; count <= std::min(p.n, 32u); ++count)
            {
                if (estimate <= scratchLimit * count && p.n % count == 0)
                {
                    slices = count;
                    break;
                }
            }
        }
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
    // A short output grid needs more independent reductions to overlap reads of the packed columns.
    const bool shortGrid = longFilter && flags.packedProduct && flags.plane <= 256 && gx * gy <= 96 && p.count % 4 == 0 && p.dh == 1 && p.dw == 1 && p.ow % 2 == 0 && sliceSites % 4 == 0;
    const uint32_t targetGroups = shortGrid ? 1024 : 512;
    const bool shortPoint = context->isNvidiaVendor() && !flags.patch && !flags.dw && flags.sites < 128 && flags.depth >= 768;
    const uint32_t panelDepth = shortPoint ? 128 : 384;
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
                    // Each lane expands two adjacent output sites across a full horizontal filter row.
                    const bool rowPack = context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && ((p.kh == 5 && p.kw == 5) || bf16WideForwardPanel(p))
                        && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.ow % 2 == 0 && flags.plane <= 784
                        && flags.sites >= 4096 && p.fc >= 192 && p.k >= 192 && sliceSites % 4 == 0;
                    const uint32_t elementsPerBlock = rowPack ? 128 * 2 * p.kw : flags.plane >= 4 ? 512 :
                                                                                                    128;
                    const uint32_t blocks = shortGrid ? ((p.fc * p.kh + p.k) * (sliceSites / 2) + 127) / 128 : (uint32_t(packed) + elementsPerBlock - 1) / elementsPerBlock;
                    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                    status = dispatchBuffers(context, buffers, 4, groupCode, &packedStage, sizeof(packedStage), mx, (blocks - 1) / mx + 1, shortGrid ? CONV_OP_DW_PACKED : rowPack ? CONV_OP_EXPANDED_PANEL :
                                                                                                                                                                                     CONV_OP_EXPANDED,
                        nullptr, p.kh, p.kw, false, p.ow);
                    if (status != vkdnnSuccess) { return status; }
                }
                // Short 1x1 reductions can round the complete dW tile directly into the destination.
                if (context->isNvidiaVendor() && flags.dw && !flags.patch && flags.packedProduct && parts == 1
                    && p.sh == 1 && p.sw == 1 && flags.plane <= 64 && flags.sites <= 128 && packedPitch % 4 == 0 && p.fc >= 256 && p.k >= 256
                    && std::max(p.fc, p.k) >= 768 && ((p.fc | p.k) & 63u) == 0 && p.cOffset % 8 == 0)
                {
                    TensorConvPush filterGradient{ p, 1 };
                    filterGradient.params.aOffset = uint32_t(resultPitch * 2);
                    filterGradient.params.bOffset = filterGradient.params.aOffset + flags.depth * packedPitch;
                    vkdnnMemory_t io[] = { context->convolutionPartial, context->convolutionPartial, y, y };
                    return dispatchBuffers(context, io, 4, narrow, &filterGradient, sizeof(filterGradient), gx, gy, CONV_OP_DW_PANEL);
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
    const bool packStrided = context->isNvidiaVendor() && flags.parityFold && flags.plane < 32 && flags.sites >= 128;
    const bool packedSmallImage = context->isNvidiaVendor() && flags.plane >= 32 && flags.plane <= 64 && p.sh == 1 && p.sw == 1
        && p.kh == 5 && p.kw == 5 && p.n >= 64 && p.fc >= 128 && p.k >= 128 && uint64_t(flags.sites) * (2ull * flags.depth + flags.kg) <= 48ull * 1024 * 1024;
    const uint32_t patchLimit = (packStrided || packedSmallImage) ? 24u * 1024 * 1024 : flags.patchLimit;
    const uint32_t capacity = patchLimit / flags.plane / flags.taps;
    const uint32_t channels = capacity >= p.fc ? p.fc : capacity / 64 * 64;
    if (!channels || (channels < p.fc && (!context->isNvidiaVendor() || !flags.parityFold))) { return std::nullopt; }
    const uint32_t images = std::min(p.n, capacity / channels);
    const uint32_t columns = channels * flags.taps;
    const uint64_t gy = uint64_t(images) * ((columns + 63) / 64);
    // Combine short dY planes into one matrix so an entire tile spans multiple images.
    const uint32_t sites = flags.sites;
    constexpr uint32_t foldedBatchLayout = 2;
    const bool packedDx = context->isNvidiaVendor() && (flags.plane < 32 || packedSmallImage) && sites >= 24 && sites % 8 == 0
        && flags.kg % 8 == 0 && images == p.n && channels == p.fc && ((p.sh == 1 && p.sw == 1) || packStrided)
        && uint64_t(sites) * (2ull * columns + flags.kg) <= 2ull * patchLimit;
    const size_t bytes = size_t(images) * flags.plane * columns * sizeof(float)
        + (packedDx ? size_t(sites) * flags.kg * sizeof(uint16_t) : 0);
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
            if (packedDx)
            {
                const uint32_t blocks = (sites * flags.kg + 127) / 128;
                const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, buffers, 4, groupCode, &single, sizeof(single), mx, (blocks - 1) / mx + 1, CONV_OP_EXPANDED, nullptr, p.kh, p.kw);
                if (status != vkdnnSuccess) { return status; }
                product.m = product.lda = product.ldc = sites;
                product.n = columns;
                product.aOffset = 2 * sites * columns;
                product.bOffset = p.aOffset;
                product.batches = 1;
                inputs[0] = context->convolutionPartial;
                status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupSpirv, &product, sizeof(product), (sites + 63) / 64, (columns + 63) / 64, 0, nullptr, 1);
                if (status != vkdnnSuccess) { return status; }
                const uint32_t outputBlocks = (p.count + 127) / 128;
                const uint32_t nx = std::min(outputBlocks, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, buffers, 4, groupCode, &single, sizeof(single), nx, (outputBlocks - 1) / nx + 1, CONV_OP_FOLD, nullptr, p.kh, p.kw, false, foldedBatchLayout);
            }
            const uint32_t kernel = flags.parityFold && p.kh * p.kw >= 6 ? CONV_OP_DX_FOLD_STRIDED : CONV_OP_FOLD;
            const uint32_t foldStride = context->isNvidiaVendor() && p.sh == p.sw && p.sh > 2 && p.dh == 1 && p.dw == 1 ? p.sh : 0;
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
                    status = dispatchBuffers(context, buffers, 4, groupCode, &fold, sizeof(fold), mx, (blocks - 1) / mx + 1, kernel, nullptr, p.kh, p.kw, false, foldStride);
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
    // Each warp covers two short rows without padding the channel group to 32.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.dx && p.groups > 1
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.fc == 16 && flags.kg == 16
        && p.h <= 32 && p.w <= 32 && p.n >= 4 && p.cOffset % 8 == 0)
    {
        const size_t weights = size_t(p.groups) * ((p.fc + 31) / 32 * 32) * ((flags.kg + 31) / 32 * 32) * 9;
        if (weights <= 32ull * 1024 * 1024 && weights * sizeof(uint16_t) <= limits.maxStorageBufferRange)
        {
            auto status = reservePartial(context, weights * sizeof(uint16_t), PartialPolicy::TryNext);
            if (status == vkdnnSuccess)
            {
                vkdnnMemory_t io[] = { x, w, y, context->convolutionPartial };
                const uint32_t blocks = (uint32_t(weights) + 127) / 128;
                const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), mx, (blocks - 1) / mx + 1, CONV_OP_TRANSFORM, nullptr, p.kh, p.kw);
                if (status != vkdnnSuccess) { return status; }
                const uint32_t jobs = (p.n * (p.c / 16) * ((p.w + 7) / 8) * ((p.h + 3) / 4) + 3) / 4;
                const uint32_t nx = std::min(jobs, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), nx, (jobs - 1) / nx + 1, p.kh, nullptr, p.kw, CONV_OP_GATHER, false, flags.kg);
            }
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    const bool widePhase = flags.widePhase;
    const bool longRows = (!flags.dx || widePhase) && p.ow > 32;
    const uint32_t compactHeight = longRows ? 1 : p.ow > 14 ? 2 :
                                                              4;
    const uint32_t compactStrips = ((flags.dx && !widePhase ? p.h : p.oh) + compactHeight - 1) / compactHeight;
    const bool compactRows = widePhase || (flags.subgroupPatch && flags.packedPatch && !flags.dw && bf16CompactRows(p, flags.dx));
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && !flags.patch && flags.dx && p.groups == 1
        && p.n == 1 && p.sh == p.sw && ((p.sh == 2 && p.h == p.oh * 2 && p.w == p.ow * 2) || (p.sh == 1 && p.h == p.oh && p.w == p.ow && p.k >= 768 && p.k <= 1024 && p.k % 128 == 0))
        && flags.plane >= 32 && flags.plane <= 64 && p.fc >= 256 && p.fc <= 1024 && p.k >= 512 && p.k <= 2048
        && ((p.fc | p.k) & 15u) == 0)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (flags.plane + 15) / 16, p.fc / 16, p.sh == 1 ? CONV_OP_DX_SPLIT_WIDE : CONV_OP_DX_SPLIT, nullptr, p.k, 1, false, p.sh == 1 ? flags.plane : 0);
    }
    // One warp per 16x16 tile gives short pointwise projections more independent work.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && !flags.patch && !flags.dw
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && p.n == 1 && flags.plane >= 32 && flags.plane <= 784 && (flags.dx ? (p.k <= 512 || (flags.plane <= 64 && p.fc <= 512 && p.k <= 1024)) : p.fc <= 1024)
        && uint64_t(flags.plane) * (flags.dx ? p.fc : p.k) <= 131072
        && p.fc >= 32 && p.k >= 32 && ((p.fc | p.k) & 15u) == 0 && p.cOffset % 8 == 0)
    {
        const uint32_t gx = (flags.plane + 63) / 64;
        const uint32_t gy = (flags.dx ? p.fc : p.k) / 16;
        if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y, y };
            return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), gx, gy, flags.dx ? CONV_OP_DX_WIDE : CONV_OP_DIRECT_TILE, nullptr, flags.dx ? p.k : p.fc, 1);
        }
    }
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && !flags.dw
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && p.n > 1 && flags.plane >= 49 && p.fc >= 128 && p.k >= 128
        && ((flags.dx ? p.k : p.fc) >= 768 || (flags.plane <= 128 && p.fc >= 384 && p.k >= 384))
        && ((p.fc | p.k) & 63u) == 0 && p.cOffset % 8 == 0)
    {
        const uint32_t gx = (flags.plane + 63) / 64;
        const uint32_t gy = p.n * ((flags.dx ? p.fc : p.k) / 64);
        if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y, y };
            return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), gx, gy, flags.dx ? CONV_OP_DX_WIDE : CONV_OP_DIRECT_TILE);
        }
    }
    // At a single site, reduce one weight row per workgroup. dX uses the transposed layout.
    if (context->isNvidiaVendor() && !flags.patch && !flags.dw && p.groups == 1 && p.sh == 1 && p.sw == 1
        && p.h == 1 && p.w == 1 && flags.sites == 1 && p.count <= 1024 && (flags.dx ? p.k : p.fc) >= 64)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), p.count, 1, p.op, nullptr, 1, 1);
    }
    const uint32_t spatial = flags.patch && flags.dx ? p.h * p.w : p.oh * p.ow;
    uint32_t parts = 1;
    const bool sliding = context->isNvidiaVendor() && !flags.dw && (bf16SlidingRows(p, flags.dx) || bf16SampledRows(p, flags.dx)) && p.cOffset % 8 == 0;
    const bool doubleRows = sliding && context->bf16WorkgroupDepth >= 64 && (flags.dx ? p.fc : p.k) % 64 == 0
        && (p.kh == 3 || flags.sites >= 32768)

        && !(p.h <= 28 && p.w > 32 && p.c == p.k && p.c == 256 && p.n > 32);
    uint64_t jobs = 0;
    // Reduce a complete depthwise filter row per warp, reusing dY across adjacent taps.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.dw && flags.scalar
        && flags.kg == 1 && p.fc == 1 && p.kh >= 5 && p.kh <= 7 && p.kw >= 5 && p.kw <= 7
        && p.c * p.kh >= 1024 && flags.sites <= 4096)
    {
        const uint32_t blocks = (p.c * p.kh + 3) / 4;
        const uint32_t gx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), gx, (blocks - 1) / gx + 1, CONV_OP_DW_PANEL, nullptr, p.kh, p.kw, false, p.ow);
    }
    const bool groupedRows = p.groups > 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh > 1 && p.dw > 1 && flags.sites >= 131072 && p.fc >= 16 && p.fc <= 64 && flags.kg % 32 == 0
        && flags.kg <= 128 && (p.w | p.ow) % 8 == 0;
    const bool filterRows = context->isNvidiaVendor() && flags.dw && (bf16FilterRows(p) || groupedRows);
    const bool packColumns = filterRows && p.sw == 2;
    const bool splitRows = context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.scalar && bf16DepthwiseFilterRows(p, flags);
    if (splitRows)
    {
        const uint32_t rows = p.c * p.kh;
        parts = std::min(1 + 32767 / rows, 1 + (flags.sites - 1) / 256);
        jobs = (uint64_t(rows) * parts + 3) / 4;
    }
    else if (filterRows)
    {
        const uint32_t tiles = ((p.fc + 31) / 32) * ((p.k + 31) / 32) * p.kh;
        const uint32_t target = packColumns ? 1024 : p.kh == 3 && flags.sites < 65536 && tiles <= 12 ? 512 :
                                                                                                       2048;
        parts = std::min(1 + (target - 1) / tiles, p.n * p.oh);
        jobs = uint64_t(tiles) * parts;
    }
    else if (flags.dw)
    {
        const uint32_t tiles = flags.scalar ? p.count : p.groups * ((p.fc * p.kh * p.kw + 31) / 32) * ((flags.kg + flags.rowTile - 1) / flags.rowTile);
        const uint32_t chunks = (spatial + 31) / 32;
        const bool narrowSpatialFilter = context->isNvidiaVendor() && p.groups == 1 && p.kh == 3 && p.kw == 3 && !flags.scalar && flags.kg < 4 && flags.sites >= 16384;
        const bool dilatedGroups = context->isNvidiaVendor() && p.groups > 1 && p.kh == 3 && p.kw == 3
            && p.dh > 1 && p.dw > 1 && flags.kg >= 16 && flags.sites >= 131072;
        const uint32_t target = dilatedGroups || narrowSpatialFilter || (!flags.patch && tiles >= 16) ? 4096 : 1024;
        parts = std::min((target - 1) / tiles + 1, p.n * chunks);
        if (flags.patch && !flags.scalar && (spatial < 16 || (p.n * p.groups > 1 && flags.kg * flags.plane % 8))) { parts = std::min(parts, (p.n * spatial + 31) / 32); }
        if (flags.scalar) { parts = std::min(parts, (p.n * spatial - 1) / 512 + 1); }
        if (context->isNvidiaVendor() && !flags.patch && p.groups == 1 && p.sh == 1 && p.sw == 1
            && p.fc >= 16 && p.k >= 16 && p.fc <= 64 && p.k <= 64 && flags.sites >= 8192 && flags.sites <= 65536 && flags.plane >= 32)
        {
            parts = std::min(parts, 1 + (flags.sites - 1) / 128);
        }
        jobs = uint64_t(tiles) * parts;
        // One output per group lets every input channel reuse its gradient across all taps.
        if (flags.patch && flags.scalar && flags.kg == 1 && p.kh * p.kw <= 16)
        {
            parts = std::min(1 + (p.n * spatial - 1) / 512, 1 + 8191 / p.c);
            jobs = uint64_t(p.c) * parts;
        }
    }
    else if (sliding)
    {
        const uint32_t width = flags.dx ? p.w : p.ow;
        const uint32_t height = flags.dx ? p.h : p.oh;
        jobs = uint64_t(p.n) * (1 + ((flags.dx ? p.fc : p.k) - 1) / (doubleRows ? 64 : 32)) * ((width + 31) / 32) * ((height + 3) / 4);
    }
    else if (compactRows)
    {
        jobs = uint64_t(p.n) * p.groups * (flags.outputChannels / 64) * compactStrips * (widePhase ? 4 : longRows ? (p.ow + 63) / 64 :
                                                                                                                    1);
    }
    else if (flags.subgroupPatch)
    {
        const uint32_t height = flags.dx ? p.h : p.oh;
        const uint32_t columns = p.sw == 2 ? 2 * ((flags.rowWidth + 31) / 32) : (flags.rowWidth + 15) / 16;
        jobs = (uint64_t(p.n) * ((flags.outputChannels + 15) / 16) * height * columns + 3) / 4;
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
    else if (flags.scalar)
    {
        jobs = (p.count - 1) / 128 + 1;
    }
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
    if (jobs > UINT32_MAX)
    {
        return vkdnnErrorNotSupported;
    }
    TensorConvPush stage{ p, parts };
    vkdnnMemory_t io[] = { x, w, y, y };
    if (flags.tiledDx || flags.tiledForward)
    {
        const size_t paddedWeights = size_t(p.groups) * ((flags.kg + 31) / 32 * 32) * ((p.fc + 31) / 32 * 32) * p.kh * p.kw;
        size_t inputElements = 0;
        if (flags.subgroupPatch && flags.packedPatch)
        {
            const uint64_t width = compactRows ? (longRows ? (p.ow + 67) / 64 * 64 : 64 / compactHeight) : flags.dx && p.sw == 2 ? (p.w + 31ull) / 32 * 16 + p.kw :
                                                                                                                                   (flags.rowWidth + 15ull) / 16 * 16 + (p.kw - 1ull) * p.dw;
            const uint64_t height = compactRows ? compactStrips * compactHeight + p.kh : flags.dx && p.sh == 2 ? (p.h + 1ull) / 2 + p.kh :
                                                                                                                 (flags.dx ? p.h : p.oh) + (p.kh - 1ull) * p.dh;
            if (width > 65536 || height > 65536) { return vkdnnErrorNotSupported; }
            inputElements = (width * height * p.n * p.groups + 15) / 16 * 16 * ((flags.inputChannels + 15) / 16 * 16);
        }
        const size_t bytes = (paddedWeights + inputElements) * sizeof(uint16_t);
        const bool twoRowPanel = compactRows && !widePhase && p.kh == 3 && compactHeight == 2;
        const uint64_t workspaceMiB = twoRowPanel ? 112 : compactRows && ((!flags.dx && p.c > 1024) || (p.kh == 5 && (p.c > 768 || p.k > 768))) ? 96 :
                                                                                                                                                  64;
        if (bytes > limits.maxStorageBufferRange || bytes > workspaceMiB * 1024 * 1024) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
        if (inputElements)
        {
            const uint32_t groups = uint32_t(inputElements / 256 + paddedWeights / flags.taps / 16 * ((flags.taps + 15) / 16));
            const uint32_t nx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
            status = dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), nx, (groups - 1) / nx + 1, p.kh, nullptr, p.kw, compactRows ? CONV_OP_TRANSFORM : CONV_OP_TRANSFORM_INPUT, false, flags.inputChannels);
        }
        else
        {
            const uint32_t blocks = uint32_t((paddedWeights + 127) / 128);
            const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
            vkdnnMemory_t weights[] = { flags.tiledForward ? w : x, w, y, context->convolutionPartial };
            constexpr uint32_t transposedFilter = 2;
            status = dispatchBuffers(context, weights, 4, groupCode, &single, sizeof(single), mx, (blocks - 1) / mx + 1, CONV_OP_TRANSFORM, nullptr, p.kh, p.kw, false, sliding && flags.dx ? transposedFilter : 0u);
        }
        if (status != vkdnnSuccess) { return status; }
    }
    if (packColumns)
    {
        const uint32_t elements = p.n * p.c * p.h * p.w;
        const size_t bytes = size_t(parts) * p.count * sizeof(float) + size_t(elements) * sizeof(uint16_t);
        if (bytes > limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
        const uint32_t blocks = (elements + 511) / 512;
        const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
        status = dispatchBuffers(context, io, 4, groupCode, &stage, sizeof(stage), mx, (blocks - 1) / mx + 1, CONV_OP_TRANSFORM_INPUT, nullptr, p.kh, p.kw, false, p.ow);
        if (status != vkdnnSuccess) { return status; }
        io[0] = io[3];
        stage.params.aOffset = 2 * parts * p.count;
    }
    else if (parts > 1)
    {
        const size_t bytes = size_t(parts) * p.count * sizeof(float);
        if (bytes > limits.maxStorageBufferRange || bytes > 64ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
    }
    const uint32_t gx = std::min(uint32_t(jobs), limits.maxComputeWorkGroupCount[0]);
    vkdnnError_t status;
    if (splitRows)
    {
        status = dispatchBuffers(context, io, 4, groupCode, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, CONV_OP_DW_PANEL, nullptr, p.kh, p.kw, false, p.ow);
    }
    else if (flags.patch && flags.scalar)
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
            if (widePhase) { kernel = CONV_OP_DX_PATCH; }
            else if (compactRows && longRows) { kernel = CONV_OP_TILED_INPUT; }
            else if (compactRows && compactHeight == 4) { kernel = flags.dx ? CONV_OP_IMPLICIT_DX_WIDE : CONV_OP_DIRECT_TILE; }
            else if (compactRows) { kernel = flags.dx ? CONV_OP_DX_WIDE : CONV_OP_FUSED_WIDE; }
            else if (p.sw == 2) { kernel = flags.packedPatch ? CONV_OP_DX_SPLIT_WIDE : CONV_OP_DX_SPLIT; }
            else if (flags.dx && flags.packedPatch && p.sh == 2 && p.sw == 1) { kernel = CONV_OP_DX_FOLD_STRIDED; }
            else if (flags.packedPatch) { kernel = flags.dx ? CONV_OP_DX_SUBGROUP_PACKED : CONV_OP_FORWARD_SUBGROUP_PACKED; }
        }
        if (filterRows) { kernel = packColumns ? CONV_OP_DW_PACKED : CONV_OP_DW_ROWS; }
        if (sliding) { kernel = flags.dx ? CONV_OP_DX_WIDE : p.sw == 2 ? CONV_OP_FORWARD_SUBGROUP :
                                                                         CONV_OP_FUSED_WIDE; }
        const bool offsetSlices = filterRows ? (p.w | p.ow) % 8 != 0 : flags.dw ? (p.n * p.groups > 1 && flags.kg * flags.plane % 8) :
                                                                                  (!flags.dx && p.groups > 1 && flags.kg * flags.depth % 8);
        const uint32_t gy = (uint32_t(jobs) - 1) / gx + 1;
        if (flags.subgroupPatch) { status = dispatchBuffers(context, io, 4, subgroupCode, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, flags.inputChannels); }
        else
        {
            status = dispatchBuffers(context, io, 4, implicit, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, sliding ? doubleRows : offsetSlices);
        }
    }
    else
    {
        const bool offsetSlices = (p.groups > 1 && flags.kg * p.fc % 8) || (p.n * p.groups > 1 && ((p.fc * p.h * p.w) | (flags.kg * flags.plane)) % 8);
        status = dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, p.op, nullptr, p.sh, uint32_t(flags.scalar), false, offsetSlices);
    }
    if (status != vkdnnSuccess || parts == 1)
    {
        return status;
    }
    const uint32_t blocks = (p.count - 1) / (parts >= 64 ? 8 : 128) + 1;
    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), mx, (blocks - 1) / mx + 1, CONV_OP_PARTIAL_REDUCE, nullptr, p.sh);
}

}    // namespace
vkdnnError_t tensorConvBf16Buffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    if (!p.groups || !context->bf16CompactTile || !context->softmaxSubgroupSupported || ((p.aOffset | p.bOffset) & 7u)) { return vkdnnErrorNotSupported; }
    // Unaligned tensor stores need the ordinary plan, independent of cached geometry.
    const bool unaligned = context->isNvidiaVendor() && p.cOffset % 8 && p.op != CONV_OP_FILTER
        && (bf16SampledRows(p, p.op == CONV_OP_DX) || bf16CompactRows(p, p.op == CONV_OP_DX) || (((p.fc | p.k) & 31u) && bf16SlidingRows(p, p.op == CONV_OP_DX)));
    const auto plan = unaligned ? makeBf16ConvPlan(p, context->bf16WorkgroupDepth, context->pointDwSubgroupSupported) : bf16ConvPlan(context, p);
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
