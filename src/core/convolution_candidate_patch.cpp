#include "convolution_candidate.h"
#include "gemm_dispatch.h"
#include <cmath>
using namespace vkdnn;
namespace vkdnn::convolution
{
DispatchResult CandidateExecution::tryImplicitPanels(const ConvolutionPatchPolicy& patch, const ConvolutionPanelPolicy& panelPolicy)
{
    static constexpr uint32_t smallCode32[] =
#include "stride3_small_input_spv.inc"
        ;
    static constexpr uint32_t smallCode64[] =
#include "stride3_small_input_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary smallCode[] = { smallCode32, smallCode64 };
    if (routes.phaseGradient() && !routes.lineGradient() && !routes.generalPatch())
    {
        vkdnnMemory_t io[] = { x, w, y };
        const bool tail = params.fc % 4 != 0;

        const bool phased = !tail && params.k / params.groups % 4 == 0 && params.sh <= 5 && params.sw <= 5 && params.h >= params.sh && params.w >= params.sw;
        uint32_t positions = params.h * params.w;

        if (phased) { positions = ((params.h + params.sh - 1) / params.sh * params.sh) * ((params.w + params.sw - 1) / params.sw * params.sw); }
        const uint32_t planes = params.n * params.c / (tail ? 1 : 4);
        uint32_t variant = STRIDE3_SMALL_VECTOR;
        if (tail) { variant = STRIDE3_SMALL_CHANNEL; }
        else if (phased) { variant = STRIDE3_SMALL_VECTOR_DX; }
        if ((positions - 1) / 128 < routes.limits.maxComputeWorkGroupCount[0]) { return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), (positions - 1) / 128 + 1, planes, variant); }
    }
    if (routes.lineGradient())
    {
        vkdnnMemory_t io[] = { x, w, y };
        if (routeFlags.backwardFilter) { return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), params.k * params.c * ((params.kw + 3) / 4), 1, STRIDE3_SMALL_DW); }
        const uint32_t span = 8 * params.sw;
        return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), (params.w + params.pw + span - 1) / span, params.n * params.c, STRIDE3_SMALL_LINE_DX, nullptr, params.sw);
    }
    const bool implicit = routes.implicitPanel();
    // A full spatial tile covers sixteen columns. Each input gradient lane writes one 2x2 cell.
    if (patch.shortRows || (routes.strideRows() && (!routes.strideMatrix() || (params.op == uint32_t(ConvolutionOperation::Forward) && uint64_t(params.n) * params.oh * params.ow >= 16384))))
    {
        auto dispatchRows = [&]() -> vkdnnError_t
        {
            static constexpr uint32_t denseCode32[] =
#include "stride3_rows_spv.inc"
                ;
            static constexpr uint32_t denseCode64[] =
#include "stride3_rows_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary denseCode[] = { denseCode32, denseCode64 };
            const bool small = params.c == 3;
            const bool smallShader = small && params.op != uint32_t(ConvolutionOperation::BackwardData);
            const auto* code = smallShader ? smallCode : denseCode;
            const uint32_t outputs = small ? 32 : 64, inputs = small ? 4 : 16;
            vkdnnMemory_t io[] = { x, w, y };
            if (patch.shortRows) { return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * (params.oh / 4), params.n, STRIDE3_ROWS_VECTOR); }
            if (params.op == uint32_t(ConvolutionOperation::Forward))
            {
                uint32_t mode = params.beta == 0 ? STRIDE3_ROWS_BASE : STRIDE3_ROWS_PAIR;
                if (smallShader) { mode = STRIDE3_SMALL_BASE; }
                return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * ((params.oh + 3) / 4), params.n * ((params.k + outputs - 1) / outputs), mode);
            }
            if (params.op == uint32_t(ConvolutionOperation::BackwardData))
            {
                return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * ((params.oh + 7) / 8), params.n * ((params.c + 3) / 4), STRIDE3_ROWS_DX);
            }
            const uint32_t partitions = small ? 512 : 256;
            const size_t bytes = size_t(params.count) * partitions * 4;
            if (bytes > context->properties.limits.maxStorageBufferRange) return vkdnnErrorNotSupported;
            auto& scratch = context->convolutionPartial;
            if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
            auto stage = params;
            stage.nan = partitions;
            vkdnnMemory_t partial[] = { x, w, scratch };
            auto status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), partitions, ((params.c + inputs - 1) / inputs) * ((params.k + 31) / 32), smallShader ? STRIDE3_SMALL_DW_PARTIAL : STRIDE3_ROWS_DW_PARTIAL);
            if (status != vkdnnSuccess) return status;
            vkdnnMemory_t reduce[] = { scratch, w, y };
            if (small)
            {
                // Divide each filter coefficient among independent partial sums.
                return dispatchBuffers(context, reduce, 3, code, &stage, sizeof(stage), (params.count + 15) / 16, 1, STRIDE3_SMALL_DW_MERGE);
            }
            return dispatchBuffers(context, reduce, 3, convolutionDwStridePackedMergeSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1);
        };
        auto result = dispatchRows();
        if (result != vkdnnErrorNotSupported)
        {
            return result;
        }
    }
    if (routes.sampledPoint())
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t area = params.oh * params.ow;
        const uint32_t cols = back ? params.c : params.k, depth = back ? params.k : params.c;
        if ((area + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0] && uint64_t(params.n) * cols / 64 <= routes.limits.maxComputeWorkGroupCount[1])
        {
            GemmParams g{ area, cols, depth, area, depth, area, 0, 0, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
            if (back)
            {
                g.ldb = cols;
                g.aOffset = params.bOffset;
                g.bOffset = params.aOffset;
                g.transb = 1;
            }
            // Mode 9 uses strideA for the sampled row width.
            g.strideA = params.ow;
            if (back)
            {
                // Accumulation can scatter directly into odd-sized input planes.
                g.strideB = params.w;
                g.strideC = params.h * params.w;
            }
            vkdnnMemory_t io[] = { back ? w : x, back ? x : w, y };
            return dispatchBuffers(context, io, 3, back ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (area + 63) / 64, params.n * cols / 64, back ? GEMM_NT_REGISTER_SCALAR_ADDRESS : GEMM_BETA_BIAS_PANEL);
        }
    }
    // Keep the reduction dense. Expand the stride-two lattice only once.
    if (routes.strideMatrix() && params.kh == 1 && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.n <= 16 && params.c <= 512 && params.k <= 512 && routes.workgroup(16896) && (params.c % 64 || params.k % 64))
    {
        const auto area = uint64_t(params.oh) * params.ow;
        const auto tokens = area * params.n;
        const auto room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (area >= 64 && tokens <= 65536 && room / params.n / params.c / params.h >= params.w && room / params.k >= std::max<uint64_t>(tokens, params.c))
        {
            // At beta=1 unsampled cells already hold the required accumulated gradient.
            if (patch.accumulatePoint && tokens * params.c >= 512 * 1024 && std::isfinite(params.alpha) && x != y && w != y)
            {
                vkdnnMemory_t io[] = { x, w, y };
                return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((area + 63) / 64), params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_BETA_MERGE));
            }
            const size_t bytes = size_t(tokens) * params.c * 4;
            if (bytes <= routes.limits.maxStorageBufferRange)
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                auto scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { x, w, scratch };
                    auto status = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((area + 63) / 64), params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_SAMPLED_INPUT));
                    if (status != vkdnnSuccess) { return status; }
                    auto stage = params;
                    stage.groups = uint32_t(tokens);
                    vkdnnMemory_t expand[] = { scratch, scratch, y };
                    return dispatchBuffers(context, expand, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), uint32_t((tokens + 63) / 64), params.c, PATCH_EXPAND_POINT);
                }
            }
        }
    }
    // The wider pointwise input gradient tile needs enough independent spatial blocks.
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.pointScalar() && patch.widePoint && params.c % 64 == 0 && params.k % 8 == 0 && params.k >= 256 && params.aOffset % 4 == 0 && params.c >= 64 && x != y && w != y)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * (params.c / 64), uint32_t(POINT_VARIANT_SCALAR_SPATIAL));
    }
    const bool general = routes.generalPatch() || panelPolicy.groupInput;
    // Gather one stride phase directly from dY and the original rectangular filter.
    if (general && patch.gather)
    {
        const bool centered = params.kh * params.kw == 15 && params.ph == params.kh / 2 && params.pw == params.kw / 2;
        const uint32_t plane = ((params.h + 1) / 2) * ((params.w + params.sw - 1) / params.sw);
        const uint32_t tiles = (plane + 63) / 64, panels = params.n * ((params.c + 31) / 32);
        if (centered && params.sw == 1 && params.c <= 4 && params.k <= 128)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), ((plane + 15) / 16) * 2, params.n, uint32_t(POINT_VARIANT_IMPLICIT_DX));
        }
        const bool phaseWork = (centered && params.c <= 64 && params.k <= 96)
            || (params.c >= 8 && params.k >= 16 && tiles * panels * 4 >= 128);
        if (params.sw == 2 && phaseWork && tiles * panels * 4 >= 64 && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles * 4, panels, uint32_t(POINT_VARIANT_SCALAR_TILE));
        }
        // Without horizontal decimation, distribute successive 16-element slabs among three groups.
        if (params.sw == 1 && params.c >= 16 && params.c <= 64 && params.k >= 32 && params.k <= 128 && (centered || tiles * panels >= 32) && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            constexpr uint32_t parts = 3;
            const size_t bytes = size_t(params.count) * parts * sizeof(float);
            if (bytes <= routes.limits.maxStorageBufferRange)
            {
                if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess)
                {
                    return err;
                }
                auto scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { x, w, scratch };
                    auto err = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles * 2, panels * parts, uint32_t(POINT_VARIANT_SCALAR_TILE));
                    if (err != vkdnnSuccess)
                    {
                        return err;
                    }
                    auto merge = params;
                    merge.fc = 0;
                    merge.mode = parts;
                    vkdnnMemory_t out[] = { scratch, scratch, y };
                    return dispatchBuffers(context, out, 3, convolutionPatchPanelSpirv, &merge, sizeof(merge), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                }
            }
        }
    }

    if (patch.pointPlane && x != y && w != y)
    {
        static constexpr uint32_t point32[] =
#include "point_plane_vector_spv.inc"
            ;
        static constexpr uint32_t point64[] =
#include "point_plane_vector_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary pointPlane[] = { point32, point64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, pointPlane, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * ((params.k + 63) / 64));
    }
    // Short vertical reductions can finish in one pass without a partial buffer.
    if (general && patch.vertical && x != y && w != y)
    {
        static constexpr uint32_t vertical32[] =
#include "vertical_patch_spv.inc"
            ;
        static constexpr uint32_t vertical64[] =
#include "vertical_patch_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary vertical[] = { vertical32, vertical64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, vertical, &params, sizeof(params), (params.h * params.w + 63) / 64, params.n * ((params.k + 31) / 32));
    }
    if ((general && params.op != uint32_t(ConvolutionOperation::BackwardData)) || implicit || routes.pointScalar())
    {
        auto result = convolutionScalarPanel(context, x, w, y, params, general);
        if (result != vkdnnErrorNotSupported) { return result; }
    }
    return tryPatchVectors(patch, general);
}

DispatchResult CandidateExecution::tryPatchVectors(const ConvolutionPatchPolicy& patch, bool general)
{
    // Reverse the taps and transpose channels within each group. With
    // unit stride and same padding, dX then uses the forward patch sampler.
    if ((general && params.op == uint32_t(ConvolutionOperation::BackwardData)) || routes.groupInputPanel())
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_DIRECT);
        std::swap(stage.aOffset, stage.bOffset);
        std::swap(stage.c, stage.k);
        if (general)
        {
            std::swap(stage.h, stage.oh);
            std::swap(stage.w, stage.ow);
            // Reverse the padding origin together with the taps.
            stage.ph = (stage.kh - 1) * stage.dh - params.ph;
            stage.pw = (stage.kw - 1) * stage.dw - params.pw;
        }
        const auto taps = params.kh * params.kw;
        stage.fc = stage.c / stage.groups;
        const uint64_t elements = uint64_t(stage.k) * stage.fc * taps;
        const uint32_t tiles = (stage.oh * stage.ow + 63) / 64;
        const uint32_t panels = stage.n * stage.groups * ((stage.k / stage.groups + 63) / 64);
        // Short input gradients have too few tiles to occupy the GPU.
        // Keep disjoint partials before the transposed filters in the same scratch buffer.
        uint32_t parts = general ? patchParts(tiles * panels, stage.fc * taps) : 4;
        // Keep the merge short once roughly two workgroups per SM are in flight.
        if (general && patch.splitTarget && stage.fc * taps >= 768 && tiles * panels >= 48 && tiles * panels <= 80)
        {
            parts = (patch.splitTarget + tiles * panels - 1) / (tiles * panels);
        }
        const bool split = (general ? parts > 1 : tiles * panels < 128 && stage.fc >= 32) && uint64_t(panels) * parts <= routes.limits.maxComputeWorkGroupCount[1] && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0]
            && (elements + uint64_t(params.count) * parts) * sizeof(float) <= routes.limits.maxStorageBufferRange;
        const uint32_t filterOffset = split ? params.count * parts : 0;
        const size_t bytes = (elements + filterOffset) * sizeof(float);
        if ((elements + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0] && bytes <= routes.limits.maxStorageBufferRange && (UINT32_MAX - std::max({ stage.aOffset, stage.bOffset, stage.cOffset })) / stage.n / std::max(stage.c, stage.k) / stage.h >= stage.w && UINT32_MAX - stage.bOffset >= elements)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                vkdnnMemory_t io[] = { x, x, scratch };
                auto transform = params;
                transform.cOffset = filterOffset;
                auto status = dispatchBuffers(context, io, 3, convolutionPatchPanelSpirv, &transform, sizeof(transform), uint32_t((elements + 63) / 64), 1, uint32_t(PATCH_TRANSPOSE_GROUP_FILTER));
                if (status != vkdnnSuccess) { return status; }
                stage.bOffset = filterOffset;
                stage.c = stage.fc * taps;
                stage.fc = stage.groups;
                vkdnnMemory_t back[] = { w, scratch, split ? scratch : y };
                if (!split) { return dispatchBuffers(context, back, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, panels, general ? POINT_VARIANT_GENERAL_DX : POINT_VARIANT_PATCH_FORWARD); }
                stage.groups = parts;
                status = dispatchBuffers(context, back, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, panels * parts, general ? POINT_VARIANT_GENERAL_SPLIT_DX : POINT_VARIANT_PATCH_SPLIT_FORWARD);
                if (status != vkdnnSuccess) { return status; }
                auto reduce = params;
                reduce.fc = 0;
                reduce.mode = parts;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
            }
        }
    }
    if (routes.groupPanel() && !patch.groupedStrideInput)
    {
        auto result = convolutionPaddedPanel(context, x, w, y, params);
        if (result != vkdnnErrorNotSupported) { return result; }
    }
    const bool preferPhase = params.kh == 1 && params.k >= 192 && uint64_t(params.oh) * params.ow <= 256 && routes.strideTail();
    if (!preferPhase && routes.strideMatrix())
    {
        const uint32_t alignment = params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 3 ? 32 : 64;
        const bool pad = params.c % alignment || params.k % 64;
        auto status = pad ? convolutionPaddedPanel(context, x, w, y, params) : convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.strideTail())
    {
        const auto& limits = routes.limits;
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 63) / 64;
        const uint64_t groups = tiles * ((params.c + 31) / 32) * params.n * 4;
        const uint64_t gx = std::min<uint64_t>(groups, limits.maxComputeWorkGroupCount[0]);
        const uint64_t gy = (groups + gx - 1) / gx;
        if (gy <= limits.maxComputeWorkGroupCount[1] && gx * gy <= UINT32_MAX && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxStrideOrderedPhaseSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), params.kh);
        }
    }

    if (routes.depthwiseStride())
    {
        vkdnnMemory_t io[] = { x, w, y };
        if (params.op != uint32_t(ConvolutionOperation::BackwardFilter))
        {
            return dispatchBuffers(context, io, 3, depthwisePlaneSpirv, &params, sizeof(params), (params.oh * params.ow + 127) / 128, params.n * params.c, DEPTHWISE_PLANE_STRIDE);
        }
        return dispatchBuffers(context, io, 3, depthwisePlaneSpirv, &params, sizeof(params), 3, params.c, DEPTHWISE_PLANE_STRIDE);
    }
    if (routes.depthwisePlane())
    {
        vkdnnMemory_t buffers[] = { x, w, y };
        uint32_t gx = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.kh : ((params.w + 15) / 16) * ((params.h + 15) / 16);
        uint32_t gy = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.c : params.n * params.c;
        return dispatchBuffers(context, buffers, 3, depthwisePlaneSpirv, &params, sizeof(params), gx, gy, DEPTHWISE_PLANE_BASE);
    }
    if (routes.pointMatrix())
    {
        auto status = convolutionPointMatrix(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.linePanel())
    {
        auto status = convolutionLinePanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.rgbStride())
    {
        auto rgb = [&]() -> vkdnnError_t
        {
            const auto& limits = context->properties.limits;
            if (limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < (1760 + 64 * 49 + 16 * 64) * sizeof(float) || ((params.ow + 15) / 16) * ((params.oh + 3) / 4) > limits.maxComputeWorkGroupCount[0] || (params.n + 3) * (params.k / 64) > limits.maxComputeWorkGroupCount[1])
            {
                return vkdnnErrorNotSupported;
            }
            const uint64_t image = uint64_t(params.n) * 3 * params.h * params.w, features = uint64_t(params.n) * params.k * params.oh * params.ow, weights = 147 * params.k;
            if ((params.op == uint32_t(ConvolutionOperation::BackwardData) ? weights : image) > UINT32_MAX - params.aOffset || (params.op == uint32_t(ConvolutionOperation::Forward) ? weights : features) > UINT32_MAX - params.bOffset || params.count > UINT32_MAX - params.cOffset)
            {
                return vkdnnErrorNotSupported;
            }
            static constexpr uint32_t code32[] =
#include "convolution_rgb_seven_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "convolution_rgb_seven_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
            {
                const uint32_t partitions = 224;
                const size_t bytes = size_t(params.count) * partitions * 4;
                if (bytes > limits.maxStorageBufferRange || params.count / 16 > limits.maxComputeWorkGroupCount[0] || partitions > limits.maxComputeWorkGroupCount[0]) return vkdnnErrorNotSupported;
                auto& scratch = context->convolutionPartial;
                if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

                auto p = params;
                p.groups = partitions;
                vkdnnMemory_t buffers[] = { x, w, scratch };
                auto status = dispatchBuffers(context, buffers, 3, code, &p, sizeof(p), partitions, 3 * (params.k / 64), RGB_SEVEN_PARTIAL);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                vkdnnMemory_t reduce[] = { scratch, w, y };
                return dispatchBuffers(context, reduce, 3, code, &p, sizeof(p), params.count / 16, 1, RGB_SEVEN_REDUCE);
            }
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t direction = RGB_SEVEN_FORWARD;
            if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { direction = RGB_SEVEN_DX; }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { direction = RGB_SEVEN_PARTIAL; }
            return dispatchBuffers(context, io, 3, code, &params, sizeof(params), ((params.ow + 15) / 16) * (params.op == uint32_t(ConvolutionOperation::Forward) ? (params.oh + 3) / 4 : (params.oh + 7) / 8), params.op == uint32_t(ConvolutionOperation::Forward) ? params.n * (params.k / 64) : params.n, direction);
        };
        auto status = rgb();
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.rgbCrop())
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t tiles = (area + 127) / 128;
        const uint64_t panels = uint64_t(params.n) * (params.k / 16);
        if (tiles <= limits.maxComputeWorkGroupCount[0] && panels <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128 && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / 3 / params.n && params.k <= (UINT32_MAX - params.bOffset) / 48 && params.count <= UINT32_MAX - params.cOffset)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionCropRgbSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels));
        }
    }
    if (routes.patchThree() || routes.patchFive() || routes.patchDisjoint())
    {
        auto status = convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.patchVector())
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow, tiles = (area + 63) / 64;
        const uint64_t panels = uint64_t(params.n) * (params.op == uint32_t(ConvolutionOperation::Forward) ? params.k / 32 : params.c);
        const uint32_t imageOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.aOffset : params.cOffset;
        const uint32_t weightOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.bOffset : params.aOffset;
        const uint32_t outputOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.cOffset : params.bOffset;
        if (area <= (UINT32_MAX - imageOffset) / 16 / params.c / params.n && area <= (UINT32_MAX - outputOffset) / params.k / params.n && params.k <= (UINT32_MAX - weightOffset) / 16 / params.c && area % 4 == 0 && tiles <= limits.maxComputeWorkGroupCount[0] && panels <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionPatchSmallSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels), params.op == uint32_t(ConvolutionOperation::Forward) ? PATCH_SMALL_FORWARD : PATCH_SMALL_BACKWARD);
        }
    }
    return std::nullopt;
}

DispatchResult CandidateExecution::tryPointBatch(const ConvolutionPatchPolicy& patch)
{
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == params.fc && params.c <= 8 && routes.matchesSquare(4, 4, 0) && params.dh == 1 && params.dw == 1 && params.h == uint64_t(params.oh) * 4 && params.w == uint64_t(params.ow) * 4 && params.aOffset % 4 == 0 && params.k % 32 == 0 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t grid = uint64_t(params.c) * (params.k / 32);
        constexpr uint64_t perPlane = 16;
        const uint64_t total = perPlane * params.n;
        if (area >= 256 && area % 16 == 0 && grid <= limits.maxComputeWorkGroupCount[0] && total <= limits.maxComputeWorkGroupCount[1] && params.count / 64 <= limits.maxComputeWorkGroupCount[0] && total * params.count <= limits.maxStorageBufferRange / sizeof(float) && area <= (UINT32_MAX - params.aOffset) / 16 / params.c / params.n && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            size_t bytes = size_t(total) * params.count * sizeof(float);
            auto& scratch = context->convolutionPartial;
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (scratch)
            {
                auto stage = params;
                stage.groups = uint32_t(perPlane);
                vkdnnMemory_t io[] = { x, w, scratch };
                auto status = dispatchBuffers(context, io, 3, convolutionDwPatchSmallSpirv, &stage, sizeof(stage), uint32_t(grid), uint32_t(total));
                if (status != vkdnnSuccess) { return status; }
                stage.groups = uint32_t(total);
                vkdnnMemory_t merge[] = { scratch, w, y, w };
                return dispatchBuffers(context, merge, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, uint32_t(SPATIAL_PATH_MERGE));
            }
        }
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardFilter) && params.alpha != 0 && params.kh == params.kw)
    {
        // Keep the spatial panel available for small channels and memory pressure.
        const bool direct = params.op == uint32_t(ConvolutionOperation::Forward) ? params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) : (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER));
        if (direct && params.dh > 1 && params.dw > 1 && params.ph == params.dh && params.pw == params.dw && params.c >= 64 && params.k >= 64 && x != y && w != y)
        {
            auto wide = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? wideFilter(context, x, w, y, params, false) : wideImage(context, x, w, y, params, false);
            if (wide != vkdnnErrorNotSupported && wide != vkdnnErrorMemoryAllocation)
            {
                return wide;
            }
        }
        if (direct && params.sh == 2 && params.sw == 2)
        {
            auto paired = stridePair(context, x, w, y, params);
            if (paired != vkdnnErrorNotSupported && paired != vkdnnErrorMemoryAllocation)
            {
                return paired;
            }
        }
        auto status = convolutionSpatialPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_POINT_BATCH)
    {
        uint32_t groupsX, groupsY;
        if (!pointBatchGrid(context, params, groupsX, groupsY)) { return vkdnnErrorNotSupported; }
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = uint32_t(params.op == uint32_t(ConvolutionOperation::BackwardData) ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER : 0);
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        PointBatchParams p{ params.h * params.w, dx ? params.k : params.c, dx ? params.c : params.k, params.n, uint32_t(dx),
            params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        vkdnnMemory_t buffers[] = { x, w, y };
        if (dx)
        {
            std::swap(buffers[0], buffers[1]);
            std::swap(p.srcOffset, p.weightOffset);
        }
        // Combine two output panels only when enough spatial tiles remain to fill the device.
        if (patch.widePointBatch && uint64_t(groupsX) * p.batches >= 256)
        {
            return dispatchBuffers(context, buffers, 3, convolutionPointWideSpirv, &p, sizeof(p), groupsX, p.batches);
        }
        return dispatchBuffers(context, buffers, 3, convolutionPointBatchSpirv, &p, sizeof(p), groupsX, groupsY);
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == CONV_ALGO_POINT_BATCH_FILTER)
    {
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = CONV_ALGO_GATHER;
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        return convolutionPointBatchFilter(context, x, w, y, params);
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_POINT_PANEL)
    {
        if (!pointPanelGeometry(params)) { return vkdnnErrorNotSupported; }
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = uint32_t(params.op == uint32_t(ConvolutionOperation::BackwardData) ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER : 0);
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        uint32_t groupsX, groupsY;
        if (!pointPanelGrid(context, params, groupsX, groupsY)) { return vkdnnErrorNotSupported; }
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t area = params.h * params.w;
        const uint32_t reduction = dx ? params.k : params.c, outputs = dx ? params.c : params.k;
        struct
        {
            uint32_t area, channels, outputs, batches, transposeWeights, totalChannels, srcOffset, weightOffset, dstOffset;
            float alpha, beta;
        } panel{ uint32_t(area), reduction, outputs, params.n, uint32_t(dx), reduction, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        vkdnnMemory_t buffers[] = { x, w, y };
        if (dx)
        {
            std::swap(buffers[0], buffers[1]);
            std::swap(panel.srcOffset, panel.weightOffset);
        }
        if (dx && reduction > 128)
        {
            panel.channels = 128;
        }
        // Transposed dX tile. It keeps a 16-channel weight panel and a 64-position
        // dY panel in shared memory, so each weight element is reused across four
        // contiguous output positions. Keep the original panel for tiny reductions
        // where its lower launch overhead wins.
        if (dx && area >= 256 && params.k >= 32 && params.c >= 16
            && params.k <= UINT32_MAX - 31 && params.c <= UINT32_MAX - 31
            && context->properties.limits.maxComputeWorkGroupInvocations >= 256
            && context->properties.limits.maxComputeWorkGroupSize[0] >= 256)
        {
            const uint32_t gx = (area + 63) / 64;
            const uint32_t gy = ((params.c + 31) / 32) * params.n;
            if (gx <= context->properties.limits.maxComputeWorkGroupCount[0]
                && gy <= context->properties.limits.maxComputeWorkGroupCount[1])
            {
                struct DxPanel
                {
                    uint32_t area, channels, outputs, batches, srcOffset, weightOffset, dstOffset;
                    float alpha, beta;
                } d{ area, params.c, params.k, params.n, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
                vkdnnMemory_t dxBuffers[] = { x, w, y };
                return dispatchBuffers(context, dxBuffers, 3, convolutionPointDxTransposeSpirv,
                    &d, sizeof(d), gx, gy);
            }
        }
        return dispatchBuffers(context, buffers, 3, convolutionPointPanelSpirv,
            &panel, sizeof(panel), groupsX, groupsY, panel.channels);
    }
    return std::nullopt;
}

}    //namespace vkdnn::convolution
