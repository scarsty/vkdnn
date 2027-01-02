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
std::optional<vkdnnError_t> dispatchPaddedFilter(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& p, bool paddedThree, bool paddedFive, bool rectangularFive)
{
    const auto& limits = context->properties.limits;
    const uint32_t side = (p.fc | p.k) % 64 == 0 ? 64 : 96;
    const uint32_t tiles = (p.fc / side) * (p.k / side) * p.kh * p.kw;
    const bool spatialSplit = paddedThree && p.n == 1 && p.h >= 96;
    const uint32_t groups = side == 96 ? 400 : spatialSplit ? 2048 :
        p.groups > 1                                        ? 288 :
        paddedFive                                          ? (p.n <= 8 ? 800 : 1600) :
        p.h >= 28 && p.c <= 768                             ? 1024 :
                                                              288;
    const uint32_t parts = std::min(spatialSplit ? 8u : p.n, (groups + tiles - 1) / tiles);
    const uint32_t pitch = p.groups > 1 ? 12 : (paddedThree || rectangularFive) ? (p.w + p.kw - 1 + 15) / 16 * 16 :
                                                                                  16;
    const uint32_t elements = p.n * (paddedFive ? 64 * (62 * p.c + 56 * p.k) : pitch >= 32 ? pitch * ((p.h + p.kh + 1) * p.c + p.h * p.k) :
                                      pitch == 12                                          ? 256 * p.c + 192 * p.k :
                                                                                             320 * p.c + 256 * p.k);
    const size_t bytes = size_t(elements) * sizeof(uint16_t) + size_t(parts) * p.count * sizeof(float);
    if (bytes <= limits.maxStorageBufferRange)
    {
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status == vkdnnSuccess)
        {
            TensorConvPush stage{ p, parts };
            vkdnnMemory_t io[] = { x, w, y, context->convolutionPartial };
            auto run = [&](uint32_t blocks, uint32_t op)
            {
                const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, io, 4, subgroupCode, &stage, sizeof(stage), mx, (blocks - 1) / mx + 1, p.kh, nullptr, p.kw, op, false, pitch | uint32_t(side == 96));
            };
            status = run(elements / 256, CONV_OP_DW_ROWS);
            if (status != vkdnnSuccess) { return status; }
            status = run(tiles * parts, CONV_OP_DW_PANEL);
            if (status != vkdnnSuccess) { return status; }
            return run(p.count / 128, CONV_OP_PARTIAL_REDUCE);
        }
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> dispatchProduct(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, const Bf16ConvolutionFlags& flags)
{
    const auto& limits = context->properties.limits;
    // Accumulate across images in registers when per-image FP32 partials exceed the workspace.
    if (context->isNvidiaVendor() && flags.dw && flags.directProduct && p.groups == 1 && !p.ph && !p.pw
        && p.fc >= 1024 && p.k >= 1024 && ((p.fc | p.k) & 63u) == 0 && p.cOffset % 8 == 0
        && flags.plane % 16 == 0 && flags.plane >= 512 && flags.plane <= 4096
        && uint64_t(p.count) * p.n > 16ull * 1024 * 1024)
    {
        const TensorConvPush stage{ p, 1 };
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), p.fc / 64, p.k / 64, CONV_OP_DW_PANEL_WIDE, nullptr, flags.plane);
    }
    // Pack the spatial and batch axes contiguously, with output partials at the start of scratch.
    const uint64_t packedRows = uint64_t(flags.depth) + (flags.dw ? flags.kg : 0);
    // Store complete filter tiles directly, so scratch only holds patches and dY.
    // Schedule adjacent output channels together to keep the same patch tile in L2.
    const uint64_t panelElements = packedRows * flags.sites;
    // Each packed channel block supplies all taps of a single filter.
    const bool paddedFive = p.kh == 5 && p.kw == 5 && p.ph == 2 && p.pw == 2 && p.w == 56 && p.h == 56
        && p.n >= 4 && p.n <= 32 && p.c >= 64 && p.c <= 256 && p.k >= 128 && p.k <= 256 && (p.c == p.k || p.n <= 8);
    const bool rectangularFive = p.kh == 5 && p.kw == 5 && p.ph == 2 && p.pw == 2 && p.n >= 3 && p.n <= 16
        && (((p.h == 14 || p.h == 28) && p.w == 28 && p.c >= 512 && p.c <= 1024 && p.k >= 384 && p.k <= 1024)
            || (p.h >= 96 && p.h <= 112 && p.h % 4 == 0 && p.w >= 192 && p.w <= 224 && p.c == 256 && p.k == 256 && p.n == 3));
    const bool paddedThree = bf16LargePaddedFilter(p) || (p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.h == 14 && p.w == 14 && p.n >= 64 && p.n <= 128 && p.c >= 128 && p.c <= 384 && p.k >= 128 && p.k <= 384);
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dw && p.groups == 1
        && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && (paddedThree || paddedFive || rectangularFive) && (p.c | p.k) % 64 == 0)
    {
        if (auto status = dispatchPaddedFilter(context, x, w, y, p, paddedThree, paddedFive, rectangularFive)) { return *status; }
    }
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dw && flags.packedProduct
        && ((p.groups == 1 && p.kh == p.kw && p.kh == 5 && p.fc >= 1024 && p.k >= 768
                && flags.sites >= 4096 && ((p.fc | p.k | flags.sites) & 63u) == 0)
            || bf16BalancedFilterPanel(p, flags.sites) || bf16ShortFilterPanel(p, flags))
        && flags.plane >= 4 && p.cOffset % 8 == 0
        && panelElements <= 256ull * 1024 * 1024 && panelElements * sizeof(uint16_t) <= limits.maxStorageBufferRange
        && flags.depth / 64 <= limits.maxComputeWorkGroupCount[1] && p.k / 64 <= limits.maxComputeWorkGroupCount[0])
    {
        auto status = reservePartial(context, size_t(panelElements * sizeof(uint16_t)), PartialPolicy::TryNext);
        if (status == vkdnnSuccess)
        {
            TensorConvPush pack{ p, 0 };
            vkdnnMemory_t buffers[] = { x, w, y, context->convolutionPartial };
            const bool packRows = p.sh == 1 && p.sw == 1 && p.ow % 2 == 0 && flags.sites % 64 != 0;
            const uint32_t blocks = packRows ? ((p.fc * p.kh + p.k) * (flags.sites / 2) + 127) / 128 : (uint32_t(panelElements) + 511) / 512;
            const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
            status = dispatchBuffers(context, buffers, 4, groupCode, &pack, sizeof(pack), mx, (blocks - 1) / mx + 1, packRows ? CONV_OP_DW_PACKED : CONV_OP_EXPANDED, nullptr, p.kh, p.kw, false, p.ow);
            if (status != vkdnnSuccess) { return status; }
            TensorConvPush gradient{ p, 1 };
            gradient.params.fc = flags.depth;
            gradient.params.aOffset = 0;
            gradient.params.bOffset = flags.depth * flags.sites;
            vkdnnMemory_t io[] = { context->convolutionPartial, context->convolutionPartial, y, y };
            // Tensor loads mask the last spatial fragment. Both output tiles must be complete.
            const bool pairedFive = p.kh == 5 && p.kw == 5 && p.fc >= 768 && p.k >= 768 && flags.sites >= 4096;
            const bool pairedThree = p.kh == 3 && p.kw == 3 && bf16BalancedFilterPanel(p, flags.sites) && p.fc >= 1024 && p.k >= 1024;
            if ((pairedFive || pairedThree) && flags.sites % 4 == 0
                && p.k % 128 == 0 && flags.depth % 64 == 0)
            {
                return dispatchBuffers(context, io, 4, narrow, &gradient, sizeof(gradient), p.k / 128, flags.depth / 64, CONV_OP_DW_PANEL_WIDE, nullptr, 1, 0, false, 128);
            }
            return dispatchBuffers(context, io, 4, narrow, &gradient, sizeof(gradient), p.k / 64, flags.depth / 64, CONV_OP_DW_PANEL_WIDE);
        }
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Reuse the packed panel across equal batch slices. dW accumulates a
    // distinct FP32 partial per slice and rounds only after the final sum.
    // Large 3x3 gradients can exceed the ordinary workspace with the FP32 result alone.
    const bool largeFilter = context->isNvidiaVendor() && flags.dw && (flags.plane <= 64 || (flags.plane <= 400 && flags.sites <= 2048)) && p.count > 16u * 1024 * 1024
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1;
    const bool strideFilter = context->isNvidiaVendor() && flags.dw && flags.sites >= 1024 && (flags.sites >= 2048 || p.beta == 0 || (flags.plane <= 64 && flags.sites <= 1280 && flags.sites % 4 == 0 && p.fc >= 1024 && flags.kg >= 1024)) && flags.plane <= 400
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
    // Fit a complete stride-two reduction for wide output tiles without splitting the batch.
    if (context->isNvidiaVendor() && flags.dw && flags.packedProduct && p.groups == 1
        && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && p.ow >= 28 && p.ow <= 56 && p.ow % 4 == 0
        && p.c >= 256 && p.k > p.c && p.k <= 512 && (p.c | p.k) % 64 == 0 && flags.sites >= 8192
        && panelElements * sizeof(uint16_t) + uint64_t(p.count) * sizeof(float) <= 128ull * 1024 * 1024)
    {
        scratchLimit = std::max<uint64_t>(scratchLimit, 128ull * 1024 * 1024);
    }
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
    // Pad a short pointwise reduction once so all output tiles use full matrix loads.
    const bool fullPointTile = context->isNvidiaVendor() && flags.dw && !flags.patch && flags.packedProduct
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && flags.plane >= 4 && flags.plane <= 8
        && flags.sites >= 32 && flags.sites <= 64 && p.fc >= 1024 && p.k >= 1024
        && ((p.fc | p.k) & 63u) == 0 && p.cOffset % 8 == 0;
    const uint32_t packedPitch = fullPointTile ? 64 : flags.plane >= 4 ? (sliceSites + 3) / 4 * 4 :
                                                                         sliceSites;
    const uint64_t packed = flags.directProduct ? 0 : uint64_t(packedPitch) * packedRows;
    const uint64_t resultPitch = (uint64_t(sliceCount) + 3) / 4 * 4;
    const uint32_t rows = flags.dw ? flags.depth : sliceSites;
    uint32_t reduction = flags.dw ? packedPitch : flags.depth;
    if (flags.directProduct) { reduction = flags.plane; }
    constexpr uint32_t panel = 64;
    const uint32_t gx = (rows - 1) / panel + 1, gy = (flags.kg - 1) / panel + 1;
    // Interleave K tiles when the output grid alone cannot fill the GPU.
    // A short output grid needs more independent reductions to overlap reads of the packed columns.
    const bool compactReduction = context->isNvidiaVendor() && flags.dw && bf16CompactFilterReduction(p, flags.sites);
    const bool largeKernelRows = context->isNvidiaVendor() && flags.dw && flags.packedProduct && p.groups == 1
        && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.kh >= 5 && p.kh <= 9 && p.kw == p.kh
        && p.ow >= 8 && p.ow <= 32 && p.ow % 2 == 0 && sliceSites % 4 == 0 && flags.sites >= 1024
        && p.c >= 48 && p.c <= 128 && p.k >= 48 && p.k <= 128 && (p.c | p.k) % 16 == 0 && flags.sites <= 4096;
    const bool shortGrid = (longFilter || compactReduction) && flags.packedProduct && flags.plane <= 256 && gx * gy <= 96 && p.count % 4 == 0 && p.dh == 1 && p.dw == 1 && p.ow % 2 == 0 && sliceSites % 4 == 0;
    const bool shortRow = p.kh == 7 && p.ow == 4 && p.w <= 8 && p.oh >= 6 && p.oh <= 8 && p.n >= 16;
    const bool wideRow = (p.kh == 3 || p.kh == 5) && p.ow >= 28 && p.ow <= 56 && p.ow % 4 == 0
        && p.c >= 128 && p.c <= 384 && p.k >= 96 && p.k <= 512 && p.n >= 3 && flags.sites <= 38400
        && (p.kh == 3 ? p.k >= 192 : p.k <= 128);
    const bool contractingRow = p.kh == 3 && p.ow >= 28 && p.ow <= 56 && p.ow % 4 == 0
        && p.c == 2 * p.k && p.k >= 128 && p.k < 192 && flags.sites >= 16384 && flags.sites <= 40960;
    const bool sampledRows = context->isNvidiaVendor() && flags.dw && flags.packedProduct && p.groups == 1
        && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1 && p.kw == p.kh && p.ph == p.kh / 2 && p.pw == p.ph
        && (p.c | p.k) % 32 == 0 && (shortRow || wideRow || contractingRow);
    const bool wideSampledForward = p.kh == 5 && p.kw == 5 && p.ow >= 24 && p.ow <= 64 && p.ow % 4 == 0
        && flags.sites >= 4096 && flags.sites <= 16384 && p.fc >= 128 && p.fc <= 192 && flags.kg == 96;
    const bool squareSampledForward = p.kh == 3 && p.kw == 3 && p.h == 2 * p.oh && p.w == 2 * p.ow
        && p.ow >= 24 && p.ow <= 30 && p.ow % 4 == 0 && p.oh >= 24 && p.oh <= 32
        && flags.sites >= 8192 && flags.sites <= 16384 && p.fc == flags.kg && p.fc >= 192 && p.fc <= 384 && p.fc % 64 == 0;
    const bool sampledForward = context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && flags.packedProduct
        && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && (p.kw == 3 || p.kw == 5) && (p.kh == 3 || p.kh == 5) && p.ph == p.kh / 2 && p.pw == p.kw / 2
        && sliceSites % 16 == 0 && p.fc % 32 == 0
        && ((p.ow % 4 == 0 && p.ow <= 16 && flags.sites >= 8192 && flags.kg >= 32 && flags.kg <= 64)
            || wideSampledForward || squareSampledForward
            || (p.kh == 5 && p.kw == 5 && p.ow >= 4 && p.ow <= 8 && flags.sites >= 1024 && p.fc >= 128 && flags.kg >= 256));
    const bool largeWindow = (slices == 1 || p.kw >= 7) && flags.packedProduct && context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && p.groups == 1
        && p.kh >= 5 && p.kh <= 11 && p.kw >= 5 && p.kw <= 11 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.k > 32 && p.k < 128 && flags.depth >= 1024 && flags.sites >= 2048 && flags.sites <= 16384
        && p.ow % 2 == 0 && sliceSites % 4 == 0;
    uint32_t targetGroups = largeKernelRows ? 2048 : shortGrid ? 1024 :
                                                                 512;
    if (largeWindow && flags.depth >= 3072) { targetGroups = 768; }
    if (sampledForward && (wideSampledForward || squareSampledForward)) { targetGroups = 1024; }
    if (sampledForward && flags.kg < 64 && flags.depth >= 1024) { targetGroups = 768; }
    if (sampledRows && reduction >= 3072) { targetGroups = p.k % 64 == 0 ? 1024 : 1280; }
    const bool shortPoint = context->isNvidiaVendor() && !flags.patch && !flags.dw && flags.sites < 128 && flags.depth >= 768;
    const uint32_t panelDepth = (compactReduction || shortPoint) ? 128 : 384;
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
                    const bool deepWindow = ((p.kh == 5 && p.kw == 5) || bf16WideForwardPanel(p))
                        && flags.plane <= 784 && flags.sites >= 4096 && p.fc >= 192 && p.k >= 192;
                    const bool rowPack = context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && (largeWindow || deepWindow)
                        && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.ow % 2 == 0 && sliceSites % 4 == 0;
                    const uint32_t elementsPerBlock = rowPack ? 128 * 2 * p.kw : flags.plane >= 4 ? 512 :
                                                                                                    128;
                    const uint32_t blocks = sampledForward ? (p.fc * p.kh * (sliceSites / 4) + 127) / 128 : sampledRows ? ((p.fc * p.kh + p.k) * (sliceSites / 4) + 127) / 128 :
                        (shortGrid || largeKernelRows)                                                                  ? ((p.fc * p.kh + p.k) * (sliceSites / 2) + 127) / 128 :
                                                                                                                          (uint32_t(packed) + elementsPerBlock - 1) / elementsPerBlock;
                    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                    status = dispatchBuffers(context, buffers, 4, groupCode, &packedStage, sizeof(packedStage), mx, (blocks - 1) / mx + 1, fullPointTile ? CONV_OP_DW_ROWS : (shortGrid || largeKernelRows || sampledRows || sampledForward) ? CONV_OP_DW_PACKED :
                            rowPack                                                                                                                                                                                                          ? CONV_OP_EXPANDED_PANEL :
                                                                                                                                                                                                                                               CONV_OP_EXPANDED,
                        nullptr, p.kh, p.kw, false, p.ow);
                    if (status != vkdnnSuccess) { return status; }
                }
                // A single sampled image also fits one reduction and needs no FP32 partials.
                const bool sampledImage = p.n == 1 && p.sh == 2 && flags.plane >= 128 && flags.plane < 256 && p.fc >= 512 && p.k >= 512;
                if (context->isNvidiaVendor() && flags.dw && !flags.patch && flags.packedProduct && parts == 1
                    && p.sh == p.sw && (p.sh == 1 || p.sh == 2) && ((flags.plane <= 64 && flags.sites <= 128) || sampledImage)
                    && packedPitch % 4 == 0 && p.fc >= 256 && p.k >= 256
                    && std::max(p.fc, p.k) >= 768 && ((p.fc | p.k) & 63u) == 0 && p.cOffset % 8 == 0)
                {
                    TensorConvPush filterGradient{ p, 1 };
                    filterGradient.params.aOffset = uint32_t(resultPitch * 2);
                    filterGradient.params.bOffset = filterGradient.params.aOffset + flags.depth * packedPitch;
                    vkdnnMemory_t io[] = { context->convolutionPartial, context->convolutionPartial, y, y };
                    return dispatchBuffers(context, io, 4, narrow, &filterGradient, sizeof(filterGradient), gx, gy, CONV_OP_DW_PANEL, nullptr, 1, 0, false, fullPointTile ? 64 : 0);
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
                const bool vectorFold = ((largeKernelRows && p.k <= 64) || sampledRows || compactReduction) && p.cOffset % 4 == 0 && parts > 1 && parts <= 16;
                const uint32_t resultBlocks = vectorFold ? (sliceCount + 511) / 512 : (sliceCount + 127) / 128;
                const uint32_t nx = std::min(resultBlocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, buffers, 4, groupCode, &packedStage, sizeof(packedStage), nx, (resultBlocks - 1) / nx + 1, CONV_OP_FOLD_OUTPUT, nullptr, p.kh, p.kw, false, vectorFold ? parts : 1);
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
    const bool packStrided = context->isNvidiaVendor() && flags.parityFold && flags.plane < 32
        && (flags.sites >= 128 || (flags.plane < 16 && flags.sites >= 64 && flags.taps == 9 && flags.kg >= 256 && p.fc >= 256));
    // Keep dY contiguous across short images so consecutive lanes can fold a full row.
    const bool shortBatch = context->isNvidiaVendor() && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && flags.plane >= 32 && flags.plane <= 128 && p.kh >= 3 && p.kh <= 5 && p.kw >= 3 && p.kw <= 5
        && p.n >= 64 && p.fc >= 48 && p.fc <= 128 && p.k >= 48 && p.k <= 64 && flags.sites % 8 == 0
        && uint64_t(flags.sites) * (2ull * flags.depth + flags.kg) <= 48ull * 1024 * 1024;
    const bool packedSmallImage = context->isNvidiaVendor() && flags.plane >= 32 && flags.plane <= 64 && p.sh == 1 && p.sw == 1
        && p.kh == 5 && p.kw == 5 && p.n >= 64 && p.fc >= 128 && p.k >= 128 && uint64_t(flags.sites) * (2ull * flags.depth + flags.kg) <= 48ull * 1024 * 1024;
    const uint32_t patchLimit = (packStrided || shortBatch || packedSmallImage) ? 24u * 1024 * 1024 : flags.patchLimit;
    const uint32_t capacity = patchLimit / flags.plane / flags.taps;
    const uint32_t channels = capacity >= p.fc ? p.fc : capacity / 64 * 64;
    if (!channels || (channels < p.fc && (!context->isNvidiaVendor() || !flags.parityFold))) { return std::nullopt; }
    const uint32_t images = std::min(p.n, capacity / channels);
    const uint32_t columns = channels * flags.taps;
    const uint64_t gy = uint64_t(images) * ((columns + 63) / 64);
    // Combine short dY planes into one matrix so an entire tile spans multiple images.
    const uint32_t sites = flags.sites;
    constexpr uint32_t foldedBatchLayout = 2;
    const bool packedDx = context->isNvidiaVendor() && (flags.plane < 32 || shortBatch || packedSmallImage) && sites >= 24 && sites % 8 == 0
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
                return dispatchBuffers(context, buffers, 4, groupCode, &single, sizeof(single), nx, (outputBlocks - 1) / nx + 1, shortBatch ? CONV_OP_DX_PACKED : CONV_OP_FOLD, nullptr, p.kh, p.kw, false, foldedBatchLayout);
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

vkdnnError_t dispatchDirect(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, const Bf16ConvolutionFlags& flags, bool shortPhases = false)
{
    const auto& limits = context->properties.limits;
    const TensorConvPush single{ p, 1 };
    if (context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && p.groups == 1 && p.c == 1
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && p.k >= 16 && p.k <= 64 && p.k % 4 == 0
        && flags.plane % 128 == 0 && flags.plane / 128 <= limits.maxComputeWorkGroupCount[0]
        && p.n * (p.k / 4) <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), flags.plane / 128, p.n * (p.k / 4), CONV_OP_FUSED_PAIR, nullptr, p.kh, p.kw, false, p.w);
    }
    // Share one padded input and gradient panel across all filter taps.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dw && p.groups == 1
        && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.kh == p.kw
        && p.ph == p.kh / 2 && p.pw == p.ph && (p.c | p.k) % 64 == 0
        && ((p.kh == 5 && p.c >= 512 && p.c <= 768 && p.k >= 384 && p.k <= 512 && p.n <= 8 && p.h == 56 && p.w >= 56 && p.w <= 112)
            || (p.kh == 3 && p.c == p.k && p.c == 384 && p.n >= 64 && p.n <= 128 && p.h == 28 && p.w == 56)))
    {
        if (auto status = dispatchPaddedFilter(context, x, w, y, p, false, false, true)) { return *status; }
    }
    // A 96-wide tile avoids a partial second channel block on both axes.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 96 && flags.dw && p.groups == 1
        && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 2 && p.pw == 2 && p.c == 96 && p.k == 96 && p.h % 2 == 0
        && p.h >= 16 && p.h <= 56 && p.w >= 24 && p.w <= 60 && p.n >= 8 && p.n <= 128 && flags.sites >= 32768)
    {
        if (auto status = dispatchPaddedFilter(context, x, w, y, p, false, false, true)) { return *status; }
    }
    // Each group owns complete channel tiles. Pack both tensors once for all nine taps.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dw && p.groups > 1
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && !p.ph && !p.pw && p.h <= 14 && p.w <= 14 && p.oh >= 8 && p.ow >= 8
        && p.fc == 64 && flags.kg == 64 && p.n >= 4 && p.n <= 64 && p.groups <= 32)
    {
        if (auto status = dispatchPaddedFilter(context, x, w, y, p, true, false, false)) { return *status; }
    }
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && bf16AxisRows(p, flags, context->bf16WorkgroupDepth))
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        // Pack each tap once for all horizontal strips.
        if (p.kh == 1 && p.k == 64)
        {
            const uint32_t elements = p.c * p.k * p.kw;
            auto status = reservePartial(context, elements * sizeof(uint16_t), PartialPolicy::TryNext);
            if (status != vkdnnSuccess) { return status; }
            io[3] = context->convolutionPartial;
            constexpr uint32_t transposedFilter = 2;
            io[0] = flags.dx ? x : w;
            status = dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), elements / 128, 1,
                CONV_OP_TRANSFORM, nullptr, p.kh, p.kw, false, flags.dx ? transposedFilter : 0u);
            if (status != vkdnnSuccess) { return status; }
            io[0] = x;
            const uint32_t tiles = (p.w + 31) / 32 * (flags.dx ? 1 : 2);
            return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), tiles, p.n * p.oh,
                flags.dx ? CONV_OP_DX_FOLD_STRIDED : CONV_OP_FORWARD_VERTICAL, nullptr, flags.dx ? p.k : p.c, 0, false, flags.taps);
        }
        const uint32_t strips = p.kw == 1 ? (flags.plane + 15) / 16 : p.oh * ((p.ow + 15) / 16);
        const uint32_t jobs = (p.n * (p.c / 16) * strips + 3) / 4;
        const uint32_t gx = std::min(jobs, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), gx, (jobs - 1) / gx + 1, CONV_OP_DX_FOLD_STRIDED, nullptr, p.k, 0, false, flags.taps);
    }
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && p.op == CONV_OP_DIRECT && p.n == 1
        && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw && p.dh == 1 && p.dw == 1
        && p.c >= 64 && p.c <= 128 && p.c % 32 == 0 && p.k == 3 && p.ow % 64 == 0 && p.ow <= 256 && p.oh <= 256)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), p.ow / 32, p.oh, CONV_OP_RGB_PANEL, nullptr, p.kh, p.kw, false, p.c);
    }
    // Each workgroup computes four rows of one stride-two phase.
    if (context->isNvidiaVendor() && flags.subgroupPatch && bf16CompactGradient(p, flags))
    {
        const uint32_t pixels = p.n * ((p.h + 7) / 8 * 4 + p.kh) * 8;
        const size_t bytes = size_t((pixels + 15) / 16 * 16 + p.c * flags.taps) * p.k * sizeof(uint16_t);
        if (bytes > limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        vkdnnMemory_t io[] = { x, w, y, context->convolutionPartial };
        const uint32_t blocks = ((pixels + 15) / 16 + p.c * ((flags.taps + 15) / 16)) * (p.k / 16);
        const uint32_t gx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
        status = dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), gx, (blocks - 1) / gx + 1, p.kh, nullptr, p.kw, CONV_OP_DX_PAIRED, false, p.k);
        if (status != vkdnnSuccess) { return status; }
        return dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), (p.h + 7) / 8 * 4, p.n * (p.c / 32), p.kh, nullptr, p.kw, CONV_OP_DX_COMPACT, false, p.k);
    }
    if (context->isNvidiaVendor() && flags.dx && bf16ThreePlaneGradient(p))
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), (p.w * p.h + 127) / 128, p.c / 4, CONV_OP_DX_PAIRED, nullptr, p.kh, p.kw, false, p.w);
    }
    const bool pairedDepthwise = p.sh == 1 ? p.kw == 5 && p.ow >= 14 && p.ow <= 48 && p.count >= 65536 :
                                             p.sh == 2 && (p.kw == 5 || p.kw == 7) && p.ow >= 20 && p.ow <= 40;
    if (context->isNvidiaVendor() && p.op == CONV_OP_DIRECT && p.groups == p.c && p.k == p.c && pairedDepthwise
        && p.sh == p.sw && p.dh == 1 && p.dw == 1 && p.kh == 5 && p.ow % 2 == 0 && p.count <= 256 * 1024)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), (p.count + 255) / 256, 1,
            p.sh == 1 ? CONV_OP_FUSED_WIDE : CONV_OP_FUSED, nullptr, p.kh, p.kw, false, p.ow);
    }
    if (context->isNvidiaVendor() && flags.dx && p.groups == p.c && p.k == p.c && p.sh == 2 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && (p.kh == 1 || p.kh == 3) && p.kw >= 3 && p.kw <= 7
        && p.ph == p.kh / 2 && p.w == p.ow && p.h == 2 * p.oh && p.count <= 512 * 1024)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), (p.count + 255) / 256, 1,
            CONV_OP_DX_STRIDE2, nullptr, p.kh, p.kw, false, p.w);
    }
    if (context->isNvidiaVendor() && flags.dx && p.groups == p.c && p.k == p.c && p.sh == 1 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.kh == 1 && p.kw >= 5 && p.kw <= 10 && p.h == p.oh
        && p.w >= 8 && p.w <= 64 && p.count <= 2 * 1024 * 1024)
    {
        const uint32_t pairs = (p.count / p.w) * ((p.w + 1) / 2);
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), (pairs + 127) / 128, 1,
            CONV_OP_DX_WIDE, nullptr, p.kh, p.kw, false, p.w);
    }
    if (context->isNvidiaVendor() && bf16SmallGroupedGradient(p, flags))
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), (p.count + 127) / 128, 1, CONV_OP_DX_COMPACT, nullptr, p.kh, p.kw, false, flags.kg);
    }
    // Pack a whole row including the horizontal halo when only the vertical axis is sampled.
    const bool verticalTail = p.sh == 2 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.kh >= 3 && p.kh <= 9
        && p.kw >= 5 && p.kw <= 10 && p.ow >= 16 && p.ow + p.kw - 1 <= 32 && p.c > 96 && p.c <= 128 && context->bf16WorkgroupDepth >= 64;
    const bool squareTail = flags.parityFold && p.kh == p.kw && p.kh >= 7 && p.kh <= 11
        && p.ow + p.kw / 2 <= 10 && p.oh <= 32 && p.c >= 64 && p.c <= 128
        && (p.c == 64 || p.c > 96 || context->bf16WorkgroupDepth >= 96);
    const bool sampledRows = context->bf16WorkgroupDepth >= 64 && bf16SampledOutputRows(p, context->bf16WorkgroupDepth);
    const bool tail = (verticalTail || squareTail) && p.k > 16 && p.k <= 32 && flags.sites >= 4096 && flags.sites <= 16384;
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 32 && p.op == CONV_OP_DIRECT
        && p.groups == 1 && (sampledRows || tail))
    {
        const uint32_t pitch = sampledRows ? (p.ow + p.kw / 2 <= 16 ? 16 : 32) : verticalTail ? 32 :
            p.ow + p.kw / 2 <= 8 + p.pw / 2 && p.w + p.pw <= 16                               ? 8 :
                                                                                                10;
        const uint32_t outputs = (p.k + 31) / 32 * 32;
        const uint32_t rows = 32 / pitch;
        const uint32_t strips = (p.oh + rows - 1) / rows;
        const TensorConvPush panel{ p, pitch };
        const uint32_t channels = (p.c + 31) / 32 * 32;
        const uint64_t pixels = uint64_t(p.n) * pitch * (verticalTail ? 2 * p.oh + p.kh : 4 * (strips * rows + p.kh / 2 + 1));
        const size_t bytes = ((pixels + 15) / 16 * 16 + outputs * flags.taps) * channels * sizeof(uint16_t);
        if (bytes <= 64ull * 1024 * 1024 && bytes <= limits.maxStorageBufferRange)
        {
            auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
            if (status == vkdnnSuccess)
            {
                vkdnnMemory_t io[] = { x, w, y, context->convolutionPartial };
                const uint32_t blocks = uint32_t((pixels + 15) / 16 + outputs * ((flags.taps + 15) / 16)) * (channels / 16);
                const uint32_t gx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, io, 4, subgroupCode, &panel, sizeof(panel), gx, (blocks - 1) / gx + 1, p.kh, nullptr, p.kw, CONV_OP_FUSED_LONG, false, p.c);
                if (status != vkdnnSuccess) { return status; }
                return dispatchBuffers(context, io, 4, subgroupCode, &panel, sizeof(panel), strips, sampledRows && p.kh == 5 && p.kw >= 6 && channels == 64 ? p.n : p.n * (outputs / 32), p.kh, nullptr, p.kw, verticalTail ? CONV_OP_FORWARD_VERTICAL : CONV_OP_FUSED_TAIL, false, channels);
            }
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // Each warp covers four rows of eight pixels using the same packed group filter.
    const bool groupForward = p.op == CONV_OP_DIRECT && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2
        && (p.fc == 16 || p.fc == 32) && (flags.kg == 16 || flags.kg == 32)
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow <= 16 && p.oh <= 16 && p.n >= 4;
    const bool dilatedGroup = p.dh == 2 && p.dw == 2 && flags.kg == 32 && p.h <= 128 && p.w <= 128;
    const bool dilatedForward = context->bf16WorkgroupDepth >= 64 && p.op == CONV_OP_DIRECT
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == p.dw && p.dh >= 2 && p.dh <= 4
        && p.fc == 32 && flags.kg == 64 && p.ow % 16 == 0 && p.oh % 4 == 0 && flags.sites >= 8192;
    const bool smallGroupForward = p.op == CONV_OP_DIRECT && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.fc == 16 && flags.kg == 16
        && p.h <= 16 && p.w <= 16 && p.n >= 4;
    const bool groupGradient = flags.dx && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.fc == 16 && p.n >= 4 && (dilatedGroup || (p.dh == 1 && p.dw == 1 && flags.kg == 16 && p.h <= 32 && p.w <= 32));
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && p.groups > 1
        && p.cOffset % 8 == 0 && ((groupForward && p.dh == 1 && p.dw == 1) || dilatedForward || smallGroupForward || groupGradient))
    {
        const size_t weights = size_t(p.groups) * ((p.fc + 31) / 32 * 32) * ((flags.kg + 31) / 32 * 32) * p.kh * p.kw;
        if (weights <= 32ull * 1024 * 1024 && weights * sizeof(uint16_t) <= limits.maxStorageBufferRange)
        {
            auto status = reservePartial(context, weights * sizeof(uint16_t), PartialPolicy::TryNext);
            if (status == vkdnnSuccess)
            {
                vkdnnMemory_t io[] = { flags.dx ? x : w, w, y, context->convolutionPartial };
                const uint32_t blocks = (uint32_t(weights) + 127) / 128;
                const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), mx, (blocks - 1) / mx + 1, CONV_OP_TRANSFORM, nullptr, p.kh, p.kw);
                if (status != vkdnnSuccess) { return status; }
                io[0] = x;
                if (dilatedForward)
                {
                    const uint32_t tiles = p.count / (64 * 64);
                    const uint32_t gx = std::min(tiles, limits.maxComputeWorkGroupCount[0]);
                    return dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), gx, (tiles - 1) / gx + 1,
                        p.kh, nullptr, p.kw, CONV_OP_EXPANDED_PANEL, false, flags.inputChannels);
                }
                const uint32_t channels = flags.dx ? p.c : p.k;
                const uint32_t width = flags.dx ? p.w : p.ow;
                const uint32_t height = flags.dx ? p.h : p.oh;
                const uint32_t jobs = (p.n * (channels / 16) * ((width + 7) / 8) * ((height + 3) / 4) + 3) / 4;
                const uint32_t nx = std::min(jobs, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, io, 4, subgroupCode, &single, sizeof(single), nx, (jobs - 1) / nx + 1, p.kh, nullptr, p.kw, flags.dx ? CONV_OP_GATHER : CONV_OP_EXPANDED_PANEL, false, flags.inputChannels);
            }
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    const bool flatPhases = shortPhases || (flags.subgroupPatch && flags.packedPatch && bf16FlatPhases(p, flags));
    const bool pairColumns = flatPhases && context->isNvidiaVendor() && limits.maxComputeSharedMemorySize >= 36 * 1024
        && p.beta != 0 && p.kh == 3 && p.kw == 3 && p.k >= 512 && p.h <= 28 && p.h == p.w
        && p.cOffset % 2 == 0 && p.w % 2 == 0 && (p.c | p.k) % 64 == 0 && (p.n >= 64 || p.h >= 24);
    const uint32_t phaseSide = p.k >= 192 ? 64 : 32;
    const bool widePhase = flags.widePhase;
    const bool halfPhase = widePhase && p.c % 64 == 32;
    const bool horizontalPhase = flags.dx && flags.subgroupPatch && flags.packedPatch && p.sh == 1 && p.sw == 2;
    const uint32_t phasePitch = (p.w + 1) / 2 + p.kw / 2;
    const bool pairedPhase = context->isNvidiaVendor() && flags.dx && flags.subgroupPatch && flags.packedPatch
        && !flatPhases && !widePhase && flags.parityFold && p.groups == 1 && p.w <= 12 && p.kw >= 5 && p.kw <= 9 && p.kh >= 5;
    const bool longRows = (!flags.dx || widePhase || bf16WideGradientRows(p, flags.dx)) && p.ow > 32;
    const bool sampledPanel = !flags.dx && p.sw == 2 && !widePhase;
    const bool shiftedRows = p.ow == 7 && !widePhase && (p.groups == 1 || (!flags.dx && p.kw == 1));
    const uint32_t compactHeight = shiftedRows ? 8 : longRows ? 1 :
        p.ow > 14                                             ? 2 :
                                                                4;
    const uint32_t compactStrips = ((flags.dx && !widePhase ? p.h : p.oh) + compactHeight - 1) / compactHeight;
    const bool compactRows = widePhase || (flags.subgroupPatch && flags.packedPatch && !flags.dw && bf16CompactRows(p, flags.dx));
    const bool linearRows = compactRows && !flags.dx && longRows && p.kh == 3 && !p.pw;
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && !flags.patch && flags.dx && p.groups == 1
        && p.n == 1 && p.sh == p.sw && ((p.sh == 2 && p.h == p.oh * 2 && p.w == p.ow * 2) || (p.sh == 1 && p.h == p.oh && p.w == p.ow && p.k >= 768 && p.k <= 1024 && p.k % 128 == 0))
        && flags.plane >= 32 && flags.plane <= 64 && p.fc >= 256 && p.fc <= 1024 && p.k >= 512 && p.k <= 2048
        && ((p.fc | p.k) & 15u) == 0)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (flags.plane + 15) / 16, p.fc / 16, p.sh == 1 ? CONV_OP_DX_SPLIT_WIDE : CONV_OP_DX_SPLIT, nullptr, p.k, 1, false, p.sh == 1 ? flags.plane : 0);
    }
    // Four 16-site images share one full matrix tile and one weight load.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && flags.dx
        && p.groups == 1 && p.sh == 2 && p.sw == 2 && !p.ph && !p.pw && flags.plane == 16
        && p.n % 4 == 0 && p.fc >= 256 && p.k >= 512 && ((p.fc | p.k) & 63u) == 0
        && p.n / 4 <= limits.maxComputeWorkGroupCount[0] && p.fc / 64 <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), p.n / 4, p.fc / 64, CONV_OP_DX_SPLIT_WIDE, nullptr, p.ow);
    }
    // Compute the dense samples first and scatter each to its own 2x2 gradient block.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && flags.dx
        && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.h == 2 * p.oh && p.w == 2 * p.ow
        && p.cOffset % 2 == 0 && p.n > 1 && flags.plane >= 32 && flags.plane <= 128 && p.fc >= 256 && p.k >= 512
        && ((p.fc | p.k) & 63u) == 0)
    {
        const uint32_t gy = p.n * (p.fc / 64);
        if (gy <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y, y };
            return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (flags.plane + 63) / 64, gy, CONV_OP_DX_SPLIT, nullptr, p.ow);
        }
    }
    // Read the original single-image pitch and clamp incomplete channel and spatial tiles.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && flags.dw
        && p.groups == 1 && p.n == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && flags.plane >= 64 && flags.plane < 256 && flags.plane % 4 != 0 && p.fc >= 512 && p.k >= 512
        && p.fc <= 2048 && p.k <= 2048 && p.cOffset % 8 == 0)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (p.fc + 63) / 64, (p.k + 63) / 64, CONV_OP_DW_PANEL, nullptr, flags.plane);
    }
    // For one image the two operands already have the layout of packed dW panels.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && flags.dw
        && p.groups == 1 && p.n == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && flags.plane >= 64 && flags.plane < 256 && flags.plane % 4 == 0 && p.fc >= 128 && p.k >= 128
        && uint64_t(p.fc) * p.k >= 64ull * 64 * 64
        && ((p.fc | p.k) & 63u) == 0 && ((p.aOffset | p.bOffset | p.cOffset) & 7u) == 0
        && p.fc / 64 <= limits.maxComputeWorkGroupCount[0] && p.k / 64 <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), p.fc / 64, p.k / 64, CONV_OP_DW_PANEL);
    }
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && !flags.dw
        && p.n == 1 && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && p.fc >= 192 && p.fc <= 384 && p.k >= 64 && p.k <= 384 && (p.fc | p.k) % 64 == 0
        && flags.plane >= 1024 && flags.plane <= 32768 && flags.plane % 4 == 0 && p.cOffset % 8 == 0
        && (flags.plane % 64 || (flags.dx && flags.plane <= 1536)))
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (flags.plane + 63) / 64,
            flags.outputChannels / 64, flags.dx ? CONV_OP_DX_PACKED : CONV_OP_TILED_INPUT, nullptr, flags.inputChannels, 0, false, flags.plane);
    }
    // In dX only the last block handles the 32-column tail.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.dx && !flags.patch
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && ((p.n > 1 && flags.sites >= 131072) || (p.n == 1 && p.beta != 0 && flags.plane <= 4096))
        && flags.plane >= 1024 && flags.plane % 64 == 32
        && p.fc >= 128 && p.fc <= 256 && p.k >= 128 && p.k <= 256 && ((p.fc | p.k) & 63u) == 0
        && p.cOffset % 8 == 0 && (flags.plane + 63) / 64 <= limits.maxComputeWorkGroupCount[0]
        && uint64_t(p.n) * (p.fc / 64) <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (flags.plane + 63) / 64,
            p.n * (p.fc / 64), CONV_OP_DX_PACKED, nullptr, p.k, 0, false, 32);
    }
    // The spatial plane ends on a half tile. Keep the beta update in the matrix store.
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && p.op == CONV_OP_DIRECT && p.beta != 0
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw && p.n > 1
        && flags.sites >= 131072 && flags.plane >= 1024 && flags.plane % 64 == 32
        && p.fc >= 128 && p.fc <= 256 && p.k >= 128 && p.k <= 256 && ((p.fc | p.k) & 63u) == 0
        && ((p.aOffset | p.bOffset | p.cOffset) & 7u) == 0 && flags.plane / 32 <= limits.maxComputeWorkGroupCount[0]
        && uint64_t(p.n) * (flags.outputChannels / 64) <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), flags.plane / 32, p.n * (flags.outputChannels / 64), CONV_OP_TILED_INPUT, nullptr, flags.inputChannels, 0, false, 32);
    }
    // Each warp owns one 16x16 tile. Keep partial output tiles on small single images.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && !flags.patch && !flags.dw
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && p.c >= 16 && p.k >= 16 && p.c <= 128 && p.k <= 128 && (p.c | p.k) % 8 == 0
        && flags.plane >= 128 && flags.plane % 16 == 0 && ((p.aOffset | p.bOffset | p.cOffset) & 7u) == 0)
    {
        const uint32_t rows = flags.outputChannels;
        const uint32_t depth = flags.inputChannels;
        const bool singleImage = p.n == 1 && (flags.dx || rows < 128) && (std::max(rows, depth) <= 32 || flags.plane <= 8192)
            && (rows % 16 == 0 || flags.plane <= 1024);
        const bool expandTail = depth == 24 && rows >= 32 && rows <= 64 && rows % 16 == 0 && flags.plane <= 2048;
        const bool shortProjectionBatch = p.n <= 4 && flags.sites <= 4096 && flags.plane <= 1024
            && rows == 64 && depth == 64;
        const bool smallBatchTile = std::max(rows, depth) <= 32 && (rows | depth) % 16 == 0
            && (!flags.dx || rows == 16 || (depth == 16 && flags.plane <= 8192));
        const uint32_t gx = (flags.plane + 63) / 64;
        const uint64_t gy = uint64_t(p.n) * ((rows + 15) / 16);
        if ((singleImage || (p.n > 1 && (expandTail || smallBatchTile || shortProjectionBatch))) && gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y, y };
            return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), gx, uint32_t(gy), flags.dx ? CONV_OP_DX_WIDE : CONV_OP_DIRECT_TILE, nullptr, depth, 1, false, rows);
        }
    }
    // Fully aligned pointwise projections need no boundary masks.
    const bool shortProjection = flags.inputChannels >= 128 && flags.inputChannels <= 256
        && flags.outputChannels >= 192 && flags.outputChannels <= 256 && flags.plane >= 2048;
    if ((p.op == CONV_OP_DIRECT || (flags.dx && shortProjection)) && context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && !flags.patch && !flags.dw
        && p.n == 1 && p.groups == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && p.fc >= 64 && p.fc <= 1024 && p.k >= 64 && p.k <= 1024 && flags.plane >= 1024 && ((p.fc | p.k | flags.plane) & 63u) == 0
        && ((p.aOffset | p.bOffset | p.cOffset) & 7u) == 0 && flags.plane / 64 <= limits.maxComputeWorkGroupCount[0] && flags.outputChannels / 64 <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), flags.plane / 64, flags.outputChannels / 64, flags.dx ? CONV_OP_DX_PACKED : CONV_OP_TILED_INPUT, nullptr, flags.inputChannels);
    }
    // Use clamped tensor loads for short planes with a partial second tile.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && bf16ShortPointTiles(p, flags)
        && ((p.aOffset | p.bOffset | p.cOffset) & 7u) == 0)
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), 1, p.n * (p.k / 16), CONV_OP_DIRECT_TILE, nullptr, p.fc, 1, false, p.k);
    }
    // One warp per 16x16 tile gives short pointwise projections more independent work.
    const bool partialChannelTile = p.op == CONV_OP_DIRECT && (p.fc == p.k || 2 * p.fc == p.k) && p.fc >= 192 && p.fc <= 256
        && p.fc % 32 == 16 && flags.plane >= 384 && flags.plane <= 1024 && flags.plane % 32 == 0 && flags.plane * p.k <= 262144;
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && !flags.patch && !flags.dw
        && p.groups == 1 && p.sh == 1 && p.sw == 1 && p.n == 1 && flags.plane >= 32 && (flags.plane <= 784 || partialChannelTile) && (flags.dx ? (p.k <= 512 || (flags.plane <= 64 && p.fc <= 512 && p.k <= 1024)) : p.fc <= 1024)
        && (partialChannelTile || uint64_t(flags.plane) * (flags.dx ? p.fc : p.k) <= 131072)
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
        && ((flags.dx ? p.k : p.fc) >= 768 || (flags.plane <= 128 && p.fc >= 384 && p.k >= 384)
            || (p.beta != 0 && flags.sites >= 131072 && flags.plane >= 1024 && flags.plane % 64 == 0 && p.fc <= 256 && p.k <= 256))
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
    // Assign one warp to each output when the spatial plane is smaller than a matrix tile.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && p.op == CONV_OP_DIRECT
        && p.n == 1 && p.groups == 1 && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && flags.plane > 1 && flags.plane < 16 && p.fc >= 64 && p.fc <= 1024 && p.fc % 32 == 0
        && p.count <= 4 * limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &single, sizeof(single), (p.count + 3) / 4, 1, p.op, nullptr, p.fc, 1, false, flags.plane);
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
    // Each warp reuses the same gradient across a short filter row.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && bf16ShortDenseFilterRows(p, flags))
    {
        const uint32_t blocks = (p.count / p.kw + 3) / 4;
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, groupCode, &single, sizeof(single), blocks, 1, CONV_OP_DW_PANEL_WIDE, nullptr, p.kh, p.kw, false, p.ow);
    }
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
    const uint32_t tapCount = filterRows && (bf16AlignedInputFilterRows(p) || (p.kh == 1 && p.sw == 2) || bf16DilatedFilterRows(p) || bf16LongFilterRows(p) || p.kh >= 7 || (p.sh == 2 && p.sw == 1 && p.kw >= 5)) && (p.fc * p.k * p.kw) % 4 == 0 ? p.kh * p.kw : 0;
    const bool packColumns = filterRows && p.sw == 2;
    const bool evenGrid = packColumns && p.dw == 2 && p.dh == 2;
    const bool warpFilter = context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.dw && !flags.patch && flags.scalar
        && p.groups == 1 && p.n == 1 && flags.plane <= 64 && p.sh == 2 && p.sw == 2 && p.count >= 512;
    const bool denseRows = context->isNvidiaVendor() && context->pointDwSubgroupSupported && bf16SplitDenseFilterRows(p, flags);
    const bool splitRows = context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.scalar && bf16DepthwiseFilterRows(p, flags);
    const bool depthwisePoint = context->isNvidiaVendor() && context->pointDwSubgroupSupported && flags.dw
        && bf16DepthwisePointReduction(p) && p.count <= 65535;
    if (depthwisePoint)
    {
        parts = std::min(1u + 8191u / p.count, 1u + (flags.sites - 1) / 1024);
        jobs = uint64_t(p.count) * parts;
    }
    else if (warpFilter)
    {
        jobs = (p.count + 3) / 4;
    }
    else if (splitRows || denseRows)
    {
        const uint32_t rows = denseRows ? p.count / p.kw : p.c * p.kh;
        parts = std::min(1 + (denseRows ? 16383u : 32767u) / rows, 1 + (flags.sites - 1) / 256);
        jobs = (uint64_t(rows) * parts + 3) / 4;
    }
    else if (filterRows)
    {
        const uint32_t tiles = ((p.fc + 31) / 32) * ((p.k + 31) / 32) * p.kh;
        const uint32_t target = p.kh >= 7 ? (packColumns ? 256 : 512) : packColumns ? 1024 :
            p.kh == 3 && flags.sites < 65536 && tiles <= 12                         ? 512 :
                                                                                      2048;
        // Split narrow channel tiles into shorter strips to keep enough workgroups active.
        if (evenGrid) { parts = std::min(128u, p.n * p.oh); }
        else if (bf16AlignedInputFilterRows(p)) { parts = std::min(1 + 511u / tiles, p.n * p.oh); }
        else if (p.kh == 1 && packColumns) { parts = std::min(336u, p.n * p.oh); }
        else if (p.kh == 1 && p.sh == 2) { parts = std::min(1 + 511u / tiles, p.n * p.oh); }
        else if (bf16DilatedFilterRows(p)) { parts = std::min(128u, p.n * p.oh); }
        else if (bf16SmallStrideFilterRows(p)) { parts = std::min(96u, p.n * p.oh); }
        else if (bf16LongFilterRows(p)) { parts = (p.oh + 5) / 6; }
        else if (p.kw >= 5 && p.kh <= 5 && p.sh == 2 && p.sw == 1) { parts = std::min(16u, p.n * p.oh); }
        else if (p.kh == 3 && p.groups == 1 && p.w != p.ow) { parts = 1 + (p.oh - 1) / (p.fc == 32 ? 3 : 6); }
        else
        {
            parts = std::min(1 + (target - 1) / tiles, p.n * p.oh);
        }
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
    else if (linearRows)
    {
        jobs = ((uint64_t(p.oh) * p.w + 63) / 64) * (p.k / 64);
    }
    else if (compactRows)
    {
        jobs = uint64_t(p.n) * p.groups * ((widePhase ? (halfPhase ? p.c / 32 : (flags.outputChannels + 63) / 64) : flags.outputChannels / (((sampledPanel || shiftedRows) && flags.inputChannels % 64) || (longRows && flags.outputChannels == 32 && !widePhase) ? 32 : 64))) * compactStrips * (widePhase ? (halfPhase && p.k == 64 ? 2 : 4) : longRows ? (p.ow + 63) / 64 :
                                                                                                                                                                                                                                                                                                                                                            1);
    }
    else if (flatPhases)
    {
        jobs = (pairColumns ? 2ull : 4ull) * p.n * ((p.fc + phaseSide - 1) / phaseSide) * ((((p.h + 1) / 2) * (phasePitch + p.pw % 2) + phaseSide - 1) / phaseSide);
    }
    else if (horizontalPhase)
    {
        jobs = 2ull * p.n * ((p.fc + 31) / 32) * ((p.h * phasePitch + 31) / 32);
    }
    else if (flags.subgroupPatch)
    {
        const uint32_t height = pairedPhase ? 2 * ((p.h + 3) / 4) : flags.dx ? p.h :
                                                                               p.oh;
        const uint32_t columns = flags.dx && p.sw == 2 ? 2 * ((flags.rowWidth + 31) / 32) : (flags.rowWidth + 15) / 16;
        const uint64_t fragments = uint64_t(p.n) * p.groups * ((flags.outputChannels + 15) / 16) * height * columns;
        jobs = sampledPanel ? fragments : (fragments + 3) / 4;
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
    TensorConvPush stage{ p, flatPhases ? 4u : parts };
    vkdnnMemory_t io[] = { x, w, y, y };
    if (flags.tiledDx || flags.tiledForward)
    {
        const bool sampledWarp = sampledPanel && !compactRows && flags.subgroupPatch;
        const size_t paddedWeights = sampledWarp ? size_t(16) * ((p.fc + 15) / 16 * 16) * flags.taps : size_t(p.groups) * ((flags.kg + 31) / 32 * 32) * ((p.fc + 31) / 32 * 32) * p.kh * p.kw;
        size_t inputElements = 0;
        if (linearRows)
        {
            // Reserve one extra fragment for the final unmasked matrix load.
            inputElements = ((size_t(p.h) * p.w + 64 + 15) / 16 * 16) * p.c;
        }
        else if (flags.subgroupPatch && flags.packedPatch)
        {
            const bool shortHalo = compactRows && sampledPanel && longRows && p.c == 64;
            const uint64_t width = compactRows && longRows && !flags.dx && !sampledPanel && p.kh == 3 && p.pw ? p.w + 2 : shortHalo ? (p.ow + 63) / 64 * 64 + (p.kw == 1 ? 0 : 16) :
                sampledWarp                                                                                                         ? (p.ow + 15ull) / 16 * 16 + p.kw / 2 :
                pairedPhase                                                                                                         ? 16 :
                compactRows                                                                                                         ? (longRows ? (p.ow + 67) / 64 * 64 : 64 / compactHeight) :
                flags.dx && p.sw == 2                                                                                               ? (p.w + 31ull) / 32 * 16 + p.kw :
                                                                                                                                      (flags.rowWidth + 15ull) / 16 * 16 + (p.kw - 1ull) * p.dw;
            const uint64_t height = sampledWarp ? 4ull * (p.oh + p.kh / 2) : compactRows ? (compactStrips * compactHeight + p.kh) * (sampledPanel ? (p.kw == 1 ? 2 : 4) : shiftedRows ? (p.kw + 1) / 2 :
                                                                                                                                                                                        1) :
                flags.dx && p.sh == 2                                                    ? (p.h + 1ull) / 2 + p.kh :
                                                                                           (flags.dx ? p.h : p.oh * uint64_t(p.sh)) + (p.kh - 1ull) * p.dh;
            if (width > 65536 || height > 65536) { return vkdnnErrorNotSupported; }
            if (flatPhases)
            {
                const uint32_t rows = (p.h + 1) / 2 + p.kh / 2 + 1;
                inputElements = size_t(p.n) * ((rows * (phasePitch + p.pw % 2) + p.kw / 2 + 2 * phaseSide) / phaseSide * phaseSide) * ((p.k + 31) / 32 * 32);
            }
            else if (horizontalPhase)
            {
                // A final full fragment may read past the last padded row.
                inputElements = size_t(p.n) * (((p.h + p.kh - 1) * phasePitch + 63) / 32 * 32) * ((p.k + 31) / 32 * 32);
            }
            else
            {
                inputElements = (width * height * p.n * p.groups + 15) / 16 * 16 * ((flags.inputChannels + 15) / 16 * 16);
            }
        }
        const size_t bytes = (paddedWeights + inputElements) * sizeof(uint16_t);
        const bool twoRowPanel = compactRows && !widePhase && p.kh == 3 && compactHeight == 2;
        const uint64_t workspaceMiB = shortPhases || (flatPhases && p.c >= 768 && p.k >= 768) ? 128 : compactRows && flags.dx && bf16DeepGradientPanel(p) ? 96 :
            compactRows && sampledPanel                                                                                                                   ? 192 :
            compactRows && longRows && (flags.dx || bf16DeepRows(p))                                                                                      ? 128 :
            twoRowPanel || (compactRows && shiftedRows)                                                                                                   ? 112 :
            compactRows && ((!flags.dx && p.c > 1024) || (p.kh == 5 && p.c > 768))                                                                        ? 96 :
                                                                                                                                                            64;
        if (bytes > limits.maxStorageBufferRange || bytes > workspaceMiB * 1024 * 1024) { return vkdnnErrorNotSupported; }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        io[3] = context->convolutionPartial;
        if (inputElements)
        {
            const bool packShiftedRows = compactRows && shiftedRows && p.kh == 5 && p.kw == 5 && p.n >= 48;
            const bool warpFilter = context->isNvidiaVendor() && compactRows && (flags.dx || p.op == CONV_OP_DIRECT) && p.groups == 1
                && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.ph == 2 && p.pw == 2
                && p.ow >= 12 && p.ow <= 14 && p.oh >= 7 && p.oh <= 16 && p.n >= 16
                && p.c >= 384 && p.k >= 384 && (p.c | p.k) % 64 == 0;
            // The packed image keeps its 16x16 tiles. Each filter block transposes all 25 taps.
            const TensorConvPush pack{ p, warpFilter ? 32u : 1u };
            const uint32_t groups = warpFilter ? uint32_t(inputElements / 256 + p.c * (p.k / 32)) : shortPhases ? uint32_t(inputElements / 1024 + p.c * (p.k / 32)) :
                packShiftedRows                                                                                 ? (p.n + flags.outputChannels) * (flags.inputChannels / 32) :
                                                                                                                  uint32_t(inputElements / 256 + paddedWeights / flags.taps / 16 * ((flags.taps + 15) / 16));
            const uint32_t nx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
            status = dispatchBuffers(context, io, 4, subgroupCode, flatPhases ? &stage : &pack, sizeof(single), nx, (groups - 1) / nx + 1, p.kh, nullptr, p.kw, pairedPhase ? CONV_OP_DW_PACKED : compactRows ? CONV_OP_TRANSFORM :
                                                                                                                                                                                                                CONV_OP_TRANSFORM_INPUT,
                false, flags.inputChannels);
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
        const uint32_t elements = p.n * p.c * (evenGrid ? p.oh : p.h) * p.w;
        const size_t pitch = (p.ow + 7) / 8 * 8;
        const size_t bytes = size_t(parts) * p.count * sizeof(float) + size_t(p.n) * p.c * (evenGrid ? p.oh : 2 * p.h) * pitch * sizeof(uint16_t);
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
    // Amortize each padded spatial fragment across two complete channel tiles.
    if (context->isNvidiaVendor() && compactRows && !widePhase && !flags.dw && p.groups == 1
        && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 2 && p.pw == 2 && p.ow >= 12 && p.ow <= 14 && p.oh >= 7 && p.oh <= 16
        && flags.inputChannels >= 1024 && flags.outputChannels >= 768
        && flags.inputChannels % 64 == 0 && flags.outputChannels % 128 == 0)
    {
        jobs /= 2;
        stage.parts = 2;
    }
    const uint32_t gx = std::min(uint32_t(jobs), limits.maxComputeWorkGroupCount[0]);
    vkdnnError_t status;
    if (splitRows || denseRows)
    {
        status = dispatchBuffers(context, io, 4, groupCode, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, denseRows ? CONV_OP_DW_PANEL_WIDE : CONV_OP_DW_PANEL, nullptr, p.kh, p.kw, false, p.ow);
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
            if (widePhase) { kernel = halfPhase ? CONV_OP_DX_STRIDE2 : CONV_OP_DX_PATCH; }
            else if (compactRows && sampledPanel) { kernel = longRows ? CONV_OP_PRODUCT : compactHeight == 4 ? CONV_OP_EXPANDED :
                                                                                                               CONV_OP_FOLD; }
            else if (compactRows && shiftedRows) { kernel = flags.dx ? CONV_OP_DX : CONV_OP_DIRECT; }
            else if (compactRows && longRows && !flags.dx && p.kh == 3 && p.pw) { kernel = p.k == 32 ? CONV_OP_MERGE_COMPACT : CONV_OP_MERGE; }
            else if (compactRows && longRows) { kernel = flags.dx ? (p.fc == 32 ? CONV_OP_DX_PACKED_NARROW : CONV_OP_DX_PACKED) : CONV_OP_TILED_INPUT; }
            else if (compactRows && compactHeight == 4) { kernel = flags.dx ? CONV_OP_IMPLICIT_DX_WIDE : CONV_OP_DIRECT_TILE; }
            else if (compactRows) { kernel = flags.dx ? CONV_OP_DX_WIDE : CONV_OP_FUSED_WIDE; }
            else if (pairColumns) { kernel = CONV_OP_DX_PHASE_PAIR; }
            else if (pairedPhase) { kernel = CONV_OP_FOLD_OUTPUT; }
            else if (flags.dx && p.sw == 2) { kernel = flags.packedPatch ? CONV_OP_DX_SPLIT_WIDE : CONV_OP_DX_SPLIT; }
            else if (flags.dx && flags.packedPatch && p.sh == 2 && p.sw == 1) { kernel = CONV_OP_DX_FOLD_STRIDED; }
            else if (flags.packedPatch) { kernel = flags.dx ? CONV_OP_DX_SUBGROUP_PACKED : CONV_OP_FORWARD_SUBGROUP_PACKED; }
        }
        if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && flags.subgroupPatch && flags.packedPatch
            && p.op == CONV_OP_DIRECT && p.groups == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
            && (bf16ShortForwardRows(p) || (p.sh == 1 && p.kh == 7 && p.kw == 7 && p.ow >= 14 && p.ow <= 32 && p.c % 16 == 0 && p.c >= 32 && p.c <= 48 && p.k > 16 && p.k <= 32)) && p.n <= limits.maxComputeWorkGroupCount[1] && p.oh <= limits.maxComputeWorkGroupCount[0])
        {
            return dispatchBuffers(context, io, 4, subgroupCode, &stage, sizeof(stage), p.oh * ((p.k + 31) / 32), p.n, p.kh, nullptr, p.kw, p.ow <= 16 ? CONV_OP_FUSED : CONV_OP_FUSED_PAIR, false, p.c);
        }
        if (filterRows) { kernel = packColumns ? CONV_OP_DW_PACKED : CONV_OP_DW_ROWS; }
        if (sliding && p.dh == 2) { kernel = flags.dx ? CONV_OP_DX_SUBGROUP : CONV_OP_FORWARD_SUBGROUP_PACKED; }
        else if (sliding) { kernel = flags.dx ? CONV_OP_DX_WIDE : p.sw == 2 ? CONV_OP_FORWARD_SUBGROUP :
                                                                              CONV_OP_FUSED_WIDE; }
        const bool offsetSlices = filterRows ? (p.w | p.ow) % 8 != 0 : flags.dw ? (p.n * p.groups > 1 && flags.kg * flags.plane % 8) :
                                                                                  (!flags.dx && p.groups > 1 && flags.kg * flags.depth % 8);
        const uint32_t gy = (uint32_t(jobs) - 1) / gx + 1;
        if (flags.subgroupPatch) { status = dispatchBuffers(context, io, 4, subgroupCode, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, flags.inputChannels); }
        else
        {
            // A short gradient row need not force the aligned input onto four-dimensional slices.
            const bool alignedInput = filterRows && (p.kh >= 5 || p.n >= 8) && p.sw == 1 && p.w % 8 == 0 && p.ow % 8 != 0;
            const uint32_t layoutFlags = uint32_t(offsetSlices) | (tapCount ? 2u : 0u) | (alignedInput ? 4u : 0u) | (evenGrid ? 8u : 0u);
            status = dispatchBuffers(context, io, 4, implicit, &stage, sizeof(stage), gx, gy, p.kh, nullptr, p.kw, kernel, false, sliding ? uint32_t(doubleRows) : layoutFlags);
        }
    }
    else
    {
        const bool offsetSlices = (p.groups > 1 && flags.kg * p.fc % 8) || (p.n * p.groups > 1 && ((p.fc * p.h * p.w) | (flags.kg * flags.plane)) % 8);
        status = dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), gx, (uint32_t(jobs) - 1) / gx + 1, depthwisePoint ? CONV_OP_DW_PACKED : warpFilter ? CONV_OP_DW_ROWS :
                                                                                                                                                                     p.op,
            nullptr, p.sh, uint32_t(flags.scalar), false, offsetSlices);
    }
    if (status != vkdnnSuccess || parts == 1)
    {
        return status;
    }
    const uint32_t blocks = (p.count - 1) / (!tapCount && parts >= 64 ? 8 : 128) + 1;
    const uint32_t mx = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), mx, (blocks - 1) / mx + 1, CONV_OP_PARTIAL_REDUCE, nullptr, p.sh, 0, false, tapCount);
}

}    // namespace
vkdnnError_t tensorConvBf16Buffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    if (!p.groups || !context->bf16CompactTile || !context->softmaxSubgroupSupported || ((p.aOffset | p.bOffset) & 7u)) { return vkdnnErrorNotSupported; }
    // Unaligned tensor stores need the ordinary plan, independent of cached geometry.
    const bool unaligned = context->isNvidiaVendor() && p.cOffset % 8 && p.op != CONV_OP_FILTER
        && (bf16SampledRows(p, p.op == CONV_OP_DX) || bf16CompactRows(p, p.op == CONV_OP_DX) || (((p.fc | p.k) & 31u) && bf16SlidingRows(p, p.op == CONV_OP_DX)));
    const auto plan = unaligned ? makeBf16ConvPlan(p, context->bf16WorkgroupDepth, context->pointDwSubgroupSupported) : bf16ConvPlan(context, p);
    // Keep beta-dependent selection outside the geometry cache. Deep reductions amortize
    // the strided read of the previous gradient across the four phases.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && context->bf16WorkgroupDepth >= 64
        && plan.flags.dx && plan.flags.parityFold && p.groups == 1
        && (p.beta == 0 || (p.c >= 768 && p.k >= 1280 && p.n >= 64)
            || (p.h == p.w && p.n >= 64 && p.cOffset % 2 == 0 && context->properties.limits.maxComputeSharedMemorySize >= 36 * 1024))
        && p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.h == 2 * p.oh && p.w == 2 * p.ow
        && p.oh >= 7 && p.oh <= 14 && p.ow >= 7 && p.ow <= 14 && p.n >= 32 && p.n <= 128
        && p.c >= 512 && p.k >= 512 && p.c <= 2048 && p.k <= 1536 && (p.c | p.k) % 64 == 0)
    {
        const uint64_t stride = ((p.oh + 2) * (p.ow + 2) + 129) / 64 * 64;
        if ((p.n * stride + 9ull * p.c) * p.k <= 64ull * 1024 * 1024)
        {
            auto flags = plan.flags;
            flags.widePhase = flags.scalar = flags.fold = flags.patchDx = false;
            flags.tiledDx = flags.subgroupPatch = flags.packedPatch = true;
            return dispatchDirect(context, x, w, y, p, flags, true);
        }
    }
    // Short even planes can reduce BF16 pairs directly without a packed batch or a partial buffer.
    if (context->isNvidiaVendor() && context->pointDwSubgroupSupported && plan.flags.dw && p.groups == 1
        && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && !p.ph && !p.pw
        && plan.flags.plane >= 64 && plan.flags.plane <= 128 && plan.flags.plane % 2 == 0
        && plan.flags.sites >= 4096 && plan.flags.sites <= 8192 && p.count >= 512 && p.count < 2048 && (p.c | p.k) % 4 == 0)
    {
        const TensorConvPush stage{ p, 1 };
        vkdnnMemory_t io[] = { x, w, y, y };
        return dispatchBuffers(context, io, 4, narrow, &stage, sizeof(stage), p.count / 8, 1, CONV_OP_DW_PACKED, nullptr, plan.flags.plane, 0, false, p.n);
    }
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
