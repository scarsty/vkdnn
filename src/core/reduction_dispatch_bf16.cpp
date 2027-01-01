#include "context_internal.h"
#include "pooling_routes.h"
#include "softmax_routes.h"

vkdnnError_t vkdnn::bf16ReductionBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t dy, vkdnnMemory_t out, const ConvolutionParams& p, bool backward)
{
    if (!context->storageBuffer16BitAccess || !context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    vkdnnMemory_t buffers[] = { x, dy, out };
    const auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    if (p.op == CONV_OP_BIAS)
    {
        static constexpr uint32_t bf32[] =
#include "bias_rows_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "bias_rows_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

        const uint32_t parts = (p.n - 1) / 128 + 1;
        const size_t bytes = size_t(parts) * p.k * sizeof(float);
        if (bytes > context->properties.limits.maxStorageBufferRange || bytes > 64ull * 1024 * 1024 || parts > context->properties.limits.maxComputeWorkGroupCount[1] || (p.k - 1) / 32 >= limit) { return vkdnnErrorNotSupported; }
        if (parts > 1)
        {
            auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
            if (status != vkdnnSuccess) { return status; }
            buffers[1] = context->convolutionPartial;
        }
        uint32_t push[] = { p.n, p.aOffset, p.cOffset, parts };
        auto status = dispatchBuffers(context, buffers, 3, narrow, push, sizeof(push), (p.k - 1) / 32 + 1, parts, p.k);
        if (status != vkdnnSuccess || parts == 1) { return status; }
        const uint32_t mergeColumns = parts >= 256 && (p.k - 1) / 4 < limit ? 4 : 128;
        const uint32_t mergeGroups = (p.k - 1) / mergeColumns + 1;
        return dispatchBuffers(context, buffers, 3, narrow, push, sizeof(push), mergeGroups, 1, p.k, nullptr, 1, mergeColumns);
    }
    if (p.op == CONV_OP_POOL) { return dispatchPoolingBf16(context, limit, buffers, p, backward); }
    return dispatchSoftmaxBf16(context, limit, buffers, p, backward);
}
vkdnnError_t vkdnn::bf16SpatialMeanBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t dy, vkdnnMemory_t out, const ConvolutionParams& p, bool backward)
{
    if (!context->storageBuffer16BitAccess || !context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "spatial_mean_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "spatial_mean_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    vkdnnMemory_t buffers[] = { x, dy, out };
    const uint32_t rows = p.count / p.w;
    uint32_t rowsPerGroup = 1;
    if (p.w <= 8) { rowsPerGroup = 256; }
    else if (p.w <= 512 || (context->isNvidiaVendor() && rows >= 1024 && p.w <= 1024)) { rowsPerGroup = 8; }
    const bool packed = context->isNvidiaVendor() && (backward ? p.w >= 4 && ((p.count | p.aOffset | p.cOffset) & 3u) == 0 : rows < 128 && p.w >= 32768 && ((p.w | p.aOffset) & 3u) == 0);
    const uint32_t elements = packed ? 4 : 1;
    const uint32_t groups = backward ? (p.count - 1) / (256 * elements) + 1 : (rows - 1) / rowsPerGroup + 1;
    const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    uint32_t push[] = { p.count, p.aOffset, p.bOffset, p.cOffset, uint32_t(backward) };
    return dispatchBuffers(context, buffers, 3, code, push, sizeof(push), gx, (groups - 1) / gx + 1, p.w, nullptr, rowsPerGroup, elements);
}

vkdnnError_t vkdnn::bf16SoftmaxGradientBuffers(ContextHandle context, vkdnnMemory_t y, vkdnnMemory_t dy, vkdnnMemory_t dx, const ConvolutionParams& params)
{
    if (!context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "softmax_gradient_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "softmax_gradient_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    vkdnnMemory_t buffers[] = { y, dy, dx };
    const uint32_t pairs = params.n / 2;
    const uint32_t groups = (pairs - 1) / 4 + 1;
    const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    uint32_t push[] = { pairs, params.aOffset, params.bOffset, params.cOffset };
    return dispatchBuffers(context, buffers, 3, code, push, sizeof(push), gx, (groups - 1) / gx + 1, params.count / params.n);
}
