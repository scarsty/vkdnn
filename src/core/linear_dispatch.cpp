#include "context_internal.h"
#include "gemm_dispatch.h"
#include "gemm_routes_common.h"
#include "linear_routes.h"
#include "route_measurement.h"
#include <algorithm>
#include <cstring>
using namespace vkdnn;
static constexpr uint32_t gemmNnShortRowAddressBiasSpirv32[] =
#include "gemm_nn_short_row_panel_address_bias_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowAddressBiasSpirv64[] =
#include "gemm_nn_short_row_panel_address_bias_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnShortRowAddressBiasSpirv[] = { gemmNnShortRowAddressBiasSpirv32, gemmNnShortRowAddressBiasSpirv64 };
static constexpr uint32_t linearVector32[] =
#include "linear_vector_spv.inc"
    ;
static constexpr uint32_t linearVector64[] =
#include "linear_vector_index64_spv.inc"
    ;
const vkdnn::ShaderBinary linearVector[] = { linearVector32, linearVector64 };
static constexpr uint32_t linearPanel32[] =
#include "linear_prefetch_spv.inc"
    ;
static constexpr uint32_t linearPanel64[] =
#include "linear_prefetch_index64_spv.inc"
    ;
const vkdnn::ShaderBinary linearPanelCode[] = { linearPanel32, linearPanel64 };

// Each partition reads a full K32 slab sequence. Only the merge writes bias.
static vkdnnError_t splitLinearPanel(ContextHandle context, vkdnnMemory_t* buffers, ConvolutionParams p, uint32_t parts)
{
    const auto& limits = context->properties.limits;
    const size_t elements = size_t(p.w) * p.k;
    const size_t bytes = elements * parts * sizeof(float);
    const uint32_t columns = (p.k - 1) / 128 + 1;
    const size_t groups = (elements + 511) / 512;
    if (groups > limits.maxComputeWorkGroupCount[0] || columns > limits.maxComputeWorkGroupCount[1] / parts || bytes > limits.maxStorageBufferRange || bytes > 64 * 1024 * 1024) { return vkdnnErrorNotSupported; }
    auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->convolutionPartial;
    p.groups = parts;
    p.mode = ((p.c - 1) / (32 * parts) + 1) * 32;
    auto target = p;
    p.cOffset = 0;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch, buffers[3] };
    // Disable the panel bias and specialize on the reduction depth per partition.
    const uint32_t mode = 0xa0000000u | (p.mode << 8) | 128u;
    status = dispatchBuffers(context, io, 4, linearPanelCode, &p, sizeof(p), p.w / 128, columns * parts, mode, nullptr, p.c == parts * p.mode ? 0 : p.c);
    if (status != vkdnnSuccess) { return status; }
    vkdnnMemory_t out[] = { scratch, scratch, buffers[2], buffers[3] };
    return dispatchBuffers(context, out, 4, linearVector, &target, sizeof(target), uint32_t(groups), 1, LINEAR_VECTOR_KIND_REDUCE);
}
vkdnnError_t shortLinearGrid(ContextHandle context, vkdnnMemory_t* buffers, ConvolutionParams p, bool bias)
{
    p.mode = VKDNN_CONVOLUTION;
    const auto plan = planShortLinear(context, p, bias);
    if (plan.panelParts)
    {
        auto status = splitLinearPanel(context, buffers, p, plan.panelParts);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    const uint32_t tiles = plan.tiles, parts = plan.parts;
    p.groups = parts;
    if (parts <= 1) { return vkdnnErrorNotSupported; }
    const auto& limits = context->properties.limits;
    size_t bytes = size_t(p.w) * p.k * parts * sizeof(float);
    if (bytes > limits.maxStorageBufferRange || bytes > 64 * 1024 * 1024 || (p.w * p.k - 1) / 512 >= limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto scratch = context->convolutionPartial;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch, buffers[3] };
    const uint32_t fixedDepth = plan.fixedDepth, variant = plan.variant;
    auto status = dispatchBuffers(context, io, 4, linearVector, &p, sizeof(p), tiles, (p.k + 63) / 64 * parts, variant, nullptr, fixedDepth, uint32_t(fixedDepth != 0 && p.k <= 32));
    if (status != vkdnnSuccess) { return status; }
    vkdnnMemory_t out[] = { scratch, scratch, buffers[2], buffers[3] };
    return dispatchBuffers(context, out, 4, linearVector, &p, sizeof(p), (p.w * p.k - 1) / 512 + 1, 1, bias ? LINEAR_VECTOR_KIND_REDUCE : LINEAR_VECTOR_KIND_REDUCE_WIDE);
}
static vkdnnError_t linearPanel(ContextHandle context, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool rows96)
{
    static constexpr uint32_t extended32[] =
#include "linear_row_tail_spv.inc"
        ;
    static constexpr uint32_t extended64[] =
#include "linear_row_tail_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary extended[] = { extended32, extended64 };
    const auto panelPlan = planLinearPanel(context, p, rows96, buffers[0]->address && buffers[1]->address);
    const uint32_t columns = panelPlan.columns;
    if (panelPlan.kind == LinearPanelKind::Rows96)
    {
        return dispatchBuffers(context, buffers, 4, linearPanelCode, &p, sizeof(p), (p.w - 1) / 96 + 1, (p.k - 1) / 128 + 1, 0x40000000u | (p.c << 8) | 128u);
    }
    if (panelPlan.kind == LinearPanelKind::Sequence)
    {
        constexpr uint32_t groupSequenceTiles = 1u << 27;
        return dispatchBuffers(context, buffers, 4, linearPanelCode, &p, sizeof(p), p.w / 128, columns, groupSequenceTiles | (p.c << 8) | 128u);
    }
    if (panelPlan.kind == LinearPanelKind::DoubleBuffer)
    {
        static constexpr uint32_t linear32[] =
#include "linear_double_buffer_spv.inc"
            ;
        static constexpr uint32_t linear64[] =
#include "linear_double_buffer_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary linearWide[] = { linear32, linear64 };
        return dispatchBuffers(context, buffers, 4, linearWide, &p, sizeof(p), p.w / 256, columns);
    }
    if (panelPlan.kind == LinearPanelKind::Address)
    {
        struct PanelParams
        {
            GemmParams gemm;
            alignas(8) VkDeviceAddress inputA, inputB;
        };
        static_assert(sizeof(PanelParams) == 88);
        GemmParams gemm{};
        gemm.m = p.w;
        gemm.n = p.k;
        gemm.k = p.c;
        gemm.lda = p.w;
        gemm.ldb = p.c;
        gemm.ldc = p.w;
        gemm.aOffset = p.aOffset;
        gemm.bOffset = p.bOffset;
        gemm.cOffset = p.cOffset;
        gemm.alpha = 1.0f;
        gemm.beta = 0.0f;
        gemm.strideA = p.fc;
        const PanelParams panel{ gemm, buffers[0]->address, buffers[1]->address };
        const uint32_t mode = panelPlan.addressMode;
        return dispatchBuffers(context, buffers, 4, gemmNnShortRowAddressBiasSpirv, &panel, sizeof(panel), p.w / 128, columns, mode);
    }
    if (panelPlan.split)
    {
        auto status = splitLinearPanel(context, buffers, p, 2);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    const auto alternative = panelPlan.alternative;
    auto run = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
    {
        auto stage = p;
        stage.cOffset = uint32_t(offset);
        vkdnnMemory_t io[] = { buffers[0], buffers[1], out, buffers[3] };
        if (plan.algorithm == GemmAlgorithm::LinearTail)
        {
            return dispatchBuffers(context, io, 4, extended, &stage, sizeof(stage), p.w / 64, (p.k - 1) / 68 + 1);
        }
        if (plan.algorithm == GemmAlgorithm::LinearShifted)
        {
            return dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128 + 1, columns, 0x10000000u | (p.c << 8) | 128u);
        }
        if (plan.algorithm == GemmAlgorithm::LinearPrefetch)
        {
            // Smaller grids benefit from more column tiles. Specialize on the
            // reduction length and tile width so the row count can still vary.
            const uint32_t tile = panelPlan.tile;
            return dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128, (p.k - 1) / tile + 1, (p.c << 8) | tile);
        }
        stage.mode = VKDNN_CONVOLUTION;
        return dispatchBuffers(context, io, 4, linearVector, &stage, sizeof(stage), p.w / 64, (p.k - 1) / 64 + 1, p.k < 512 ? LINEAR_VECTOR_KIND_ROW_REMAP : LINEAR_VECTOR_DEFAULT);
    };
    if (panelPlan.preferAlternative)
    {
        return run({ alternative }, buffers[2], p.cOffset);
    }
    if (panelPlan.variantMask)
    {
        const uint32_t variantMask = panelPlan.variantMask;
        GemmCandidates routes;
        routes.add(GemmAlgorithm::LinearVector);
        routes.add(alternative);
        return measuredGemm(context, { MEASURED_GEMM_LINEAR, p.w, p.k, p.c, uint32_t(context->asynchronous), variantMask }, buffers[2], p.cOffset, size_t(p.k) * p.w * sizeof(float), false, routes, run, 16, 1);
    }
    return run({ GemmAlgorithm::LinearVector }, buffers[2], p.cOffset);
}

vkdnnError_t vkdnn::dispatchLinearForward(ContextHandle context, vkdnnMemory_t* buffers, const SpatialParams& p)
{
    static constexpr uint32_t code32[] =
#include "linear_forward_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "linear_forward_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    const auto& limits = context->properties.limits;
    if (!context->preserveFloat32 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeSharedMemorySize < 12288)
    {
        return vkdnnErrorNotSupported;
    }
    ConvolutionParams stage{};
    stage.h = 1;
    stage.w = p.w;
    stage.c = p.c;
    stage.k = p.h;
    stage.n = 1;
    stage.alpha = 1;
    stage.aOffset = p.offset[0];
    stage.bOffset = p.offset[1];
    stage.cOffset = p.offset[2];
    stage.fc = p.offset[3];
    const auto routes = classifyLinearRoutes(context, p);
    if (routes.biasVector)
    {
        return dispatchBuffers(context, buffers, 4, code, &stage, sizeof(stage), (p.count + 511) / 512, 1, LINEAR_KIND_BIAS_VECTOR);
    }
    if (routes.shortGrid)
    {
        auto status = shortLinearGrid(context, buffers, stage, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.panel)
    {
        return linearPanel(context, buffers, stage, routes.rows96);
    }
    // For short batches, split the reduction across workgroups and reuse
    // each weight across rows. Keep the tiled path if scratch is unavailable.
    if (routes.shortBatch)
    {
        uint32_t width = p.c >= 8192 ? 128 : 32;
        // Increase parallelism for short, low-depth batches with very few tiles.
        if (p.h > 1 && uint64_t(p.c) * p.w <= 1048576) { width = 16; }
        stage.kh = width;
        const uint32_t slices = (p.c + width - 1) / width;
        const uint32_t groups = (p.w + 127) / 128;
        const size_t bytes = size_t(p.h) * p.w * slices * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 128 * 1024 * 1024 && slices <= limits.maxComputeWorkGroupCount[1] && (p.w * p.h + 15) / 16 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                stage.groups = slices;
                vkdnnMemory_t partial[] = { buffers[0], buffers[1], scratch, buffers[3] };
                vkdnnMemory_t finalBuffers[] = { scratch, buffers[1], buffers[2], buffers[3] };
                uint32_t variant = p.h == 1 ? LINEAR_KIND_REDUCE : LINEAR_KIND_PANEL;
                if (p.h == 8) { variant = LINEAR_KIND_WIDE; }
                auto status = dispatchBuffers(context, partial, 4, code, &stage, sizeof(stage), groups, slices, variant);
                if (status != vkdnnSuccess) { return status; }
                return dispatchBuffers(context, finalBuffers, 4, code, &stage, sizeof(stage), (p.w * p.h + 15) / 16, 1, LINEAR_KIND_GROUP_REDUCE);
            }
        }
    }
    // Split long reductions for narrow outputs whose leading dimension is not vector-aligned.
    if (routes.narrowRows)
    {
        stage.kh = 32;
        stage.groups = (p.c - 1) / stage.kh + 1;
        const uint32_t rows = (p.h + 7) / 8;
        const size_t bytes = size_t(p.count) * stage.groups * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && rows * stage.groups <= limits.maxComputeWorkGroupCount[1])
        {
            if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
            {
                auto scratch = context->convolutionPartial;
                vkdnnMemory_t partial[] = { buffers[0], buffers[1], scratch, buffers[3] };
                auto result = dispatchBuffers(context, partial, 4, code, &stage, sizeof(stage), 1, rows * stage.groups, LINEAR_KIND_ROW_PANEL);
                if (result != vkdnnSuccess) { return result; }
                vkdnnMemory_t out[] = { scratch, buffers[1], buffers[2], buffers[3] };
                return dispatchBuffers(context, out, 4, code, &stage, sizeof(stage), (p.count + 15) / 16, 1, LINEAR_KIND_GROUP_REDUCE);
            }
            else if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    if (routes.narrowSplit)
    {
        static constexpr uint32_t split32[] =
#include "gemm_split_narrow_spv.inc"
            ;
        static constexpr uint32_t split64[] =
#include "gemm_split_narrow_index64_spv.inc"
            ;
        static constexpr ShaderBinary split[] = { split32, split64 };
        const bool compact = p.w <= 32 && p.h <= 32 && p.c >= 4096;
        const uint32_t depth = p.c >= 4096 ? 128 : 64;
        const uint32_t slices = (p.c - 1) / depth + 1;
        const uint32_t tileRows = compact ? 32 : 64, tileColumns = compact ? 16 : 32;
        const uint32_t gx = (p.w - 1) / tileRows + 1, gy = (p.h - 1) / tileColumns + 1;
        const size_t bytes = size_t(p.count) * slices * sizeof(float);
        if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
        {
            auto scratch = context->convolutionPartial;
            uint32_t work[] = { p.w, p.h, p.c, p.w, p.c, p.offset[0], p.offset[1], 0, 0, depth, 0, 0 };
            vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch };
            const uint32_t variant = compact ? SPLIT_NARROW_COMPACT : SPLIT_NARROW_NORMAL;
            auto result = dispatchBuffers(context, io, 3, split, work, sizeof(work), gx, gy * slices, variant);
            if (result != vkdnnSuccess) { return result; }
            work[6] = p.offset[3];
            work[7] = p.offset[2];
            work[9] = slices;
            vkdnnMemory_t out[] = { scratch, buffers[3], buffers[2] };
            return dispatchBuffers(context, out, 3, split, work, sizeof(work), (p.count - 1) / 128 + 1, 1, SPLIT_NARROW_MERGE);
        }
        else if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Preserve vector weight loads when only the input's reduction pitch has a tail.
    if (routes.featureTail)
    {
        if (routes.wideTail)
        {
            const uint32_t rows = (p.h - 1) / 128 + 1;
            const uint64_t panels = uint64_t(p.w / 128) * rows;
            if (panels >= 128)
            {
                return dispatchBuffers(context, buffers, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128, rows, (p.c << 8) | 128u, nullptr, p.c);
            }
            auto status = splitLinearPanel(context, buffers, stage, panels < 40 ? 4 : 2);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        if (routes.shortTail)
        {
            auto status = shortLinearGrid(context, buffers, stage, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        stage.mode = VKDNN_CONVOLUTION;
        return dispatchBuffers(context, buffers, 4, linearVector, &stage, sizeof(stage), p.w / 64, (p.h - 1) / 64 + 1, LINEAR_VECTOR_KIND_FEATURE, nullptr, p.c);
    }
    const uint32_t kind = routes.fallback;
    return dispatchBuffers(context, buffers, 4, code, &stage, sizeof(stage), (p.w - 1) / 64 + 1, (p.h - 1) / 64 + 1, kind);
}
