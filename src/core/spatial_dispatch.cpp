#include "context_internal.h"
#include "spatial_routes.h"
#include <algorithm>
#include <cstring>
using namespace vkdnn;
static constexpr uint32_t concatChannelsSpirv32[] =
#include "concat_channels_spv.inc"
    ;
static constexpr uint32_t concatChannelsSpirv64[] =
#include "concat_channels_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary concatChannelsSpirv[] = { concatChannelsSpirv32, concatChannelsSpirv64 };
static constexpr uint32_t spatialSpirv32[] =
#include "spatial_spv.inc"
    ;
static constexpr uint32_t spatialSpirv64[] =
#include "spatial_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary spatialSpirv[] = { spatialSpirv32, spatialSpirv64 };

vkdnnError_t vkdnn::spatialBuffers(ContextHandle context, vkdnnMemory_t* buffers, const SpatialParams& p, bool bf16)
{
    if (bf16 && ((p.op >= SPATIAL_ROPE_FORWARD && p.op <= SPATIAL_BILINEAR_BACKWARD) || p.op == SPATIAL_REFLECT_PAD_FORWARD || p.op == SPATIAL_REFLECT_PAD_BACKWARD))
    {
        if (!context->storageBuffer16BitAccess) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t code32[] =
#include "spatial_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "spatial_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        const bool packed = context->isNvidiaVendor() && p.op == SPATIAL_FIRST_TOKEN_BACKWARD && p.beta == 0
            && ((p.w | p.offset[0] | p.offset[1]) & 3u) == 0;
        const uint32_t elements = packed ? 4 : 1;
        const uint32_t groups = (p.count - 1) / (128 * elements) + 1;
        const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (groups - 1) / gx + 1, p.op, nullptr, p.w, p.h, false, elements);
    }
    if ((p.op >= spatialValue(SpatialOperation::WarpForward) && p.op <= spatialValue(SpatialOperation::WarpBackwardFlow)) || p.op == spatialValue(SpatialOperation::WarpBackward))
    {
        static constexpr uint32_t code32[] =
#include "flow_warp_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "flow_warp_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        static constexpr uint32_t native32[] =
#include "flow_warp_atomic_spv.inc"
            ;
        static constexpr uint32_t native64[] =
#include "flow_warp_atomic_index64_spv.inc"
            ;
        static constexpr ShaderBinary nativeCode[] = { native32, native64 };
        const bool fused = p.op == spatialValue(SpatialOperation::WarpBackward);
        const bool scatter = fused || p.op == spatialValue(SpatialOperation::WarpBackwardData);
        const auto* shader = scatter && context->storageFloat32AtomicAdd ? nativeCode : code;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], buffers[3], fused ? buffers[4] : buffers[1] };
        auto run = [&](const SpatialParams& params, uint32_t mode, const DispatchClear* clear)
        {
            const uint32_t groups = (params.count - 1) / 128 + 1;
            const auto grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, io, 5, shader, &params, sizeof(params), grid, (groups - 1) / grid + 1, mode, clear);
        };
        const DispatchClear clear{ 1, size_t(p.offset[1]) * 4, size_t(p.count) * 4 };
        if (scatter && p.beta != 0 && p.beta != 1)
        {
            if (auto error = run(p, FLOW_WARP_MODE_ZERO_OUTPUT, nullptr); error != vkdnnSuccess) { return error; }
        }
        auto stage = p;
        // Normalized sampling can use a different output area. Clear or scale the input gradient before scattering.
        if (p.interleaved != 0)
        {
            if (fused) { stage.count = p.count / p.c / (p.w * p.h) * p.n; }
            return run(stage, fused ? FLOW_WARP_MODE_JOINT_GRADIENT : FLOW_WARP_MODE_FORWARD_CHANNEL, fused && p.beta == 0 ? &clear : nullptr);
        }
        if (fused) { stage.count /= p.c; }
        uint32_t mode = FLOW_WARP_MODE_FORWARD;
        if (fused) { mode = FLOW_WARP_MODE_FLOW_GRADIENT_CHANNELS; }
        else if (scatter) { mode = FLOW_WARP_MODE_INPUT_GRADIENT; }
        else if (p.op == spatialValue(SpatialOperation::WarpBackwardFlow)) { mode = FLOW_WARP_MODE_FLOW_GRADIENT; }
        return run(stage, mode, scatter && p.beta == 0 ? &clear : nullptr);
    }
    if (p.op >= spatialValue(SpatialOperation::PReluForward) && p.op <= spatialValue(SpatialOperation::PReluBackwardSlope))
    {
        if (bf16 && !context->storageBuffer16BitAccess) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t narrow32[] =
#include "prelu_bf16_spv.inc"
            ;
        static constexpr uint32_t narrow64[] =
#include "prelu_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary narrow[] = { narrow32, narrow64 };
        static constexpr uint32_t code32[] =
#include "prelu_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "prelu_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        auto stage = p;
        const uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto run = [&](uint32_t groups, uint32_t mode, vkdnnMemory_t* io)
        {
            const auto grid = std::min(groups, limit);
            const bool packedSlope = bf16 && context->isNvidiaVendor() && mode == PRELU_ROUTE_SLOPE_GRADIENT
                && p.count / p.c == p.w && ((p.w | p.offset[0] | p.offset[3]) & 3u) == 0;
            return dispatchBuffers(context, io, 4, bf16 ? narrow : code, &stage, sizeof(stage), grid, (groups - 1) / grid + 1, mode, nullptr, packedSlope ? 4u : 0u);
        };
        if (p.op != spatialValue(SpatialOperation::PReluBackwardSlope))
        {
            const bool vec = ((p.w | p.offset[0] | p.offset[1] | p.offset[3]) & 3u) == 0;
            uint32_t mode = vec ? PRELU_ROUTE_VECTOR_FORWARD : PRELU_ROUTE_SCALAR_FORWARD;
            if (p.op == spatialValue(SpatialOperation::PReluBackwardData)) { mode = vec ? PRELU_ROUTE_VECTOR_BACKWARD : PRELU_ROUTE_SCALAR_BACKWARD; }
            return run((p.count - 1) / (vec ? 512 : 128) + 1, mode, buffers);
        }
        stage.position = (p.count / p.c - 1) / 1024 + 1;
        if (stage.position <= 2) { return run(p.c, PRELU_ROUTE_SLOPE_GRADIENT, buffers); }
        const uint32_t groups = p.c * stage.position;
        if (auto error = reservePartial(context, size_t(groups) * sizeof(float)); error != vkdnnSuccess) { return error; }
        vkdnnMemory_t io[] = { buffers[0], buffers[1], context->convolutionPartial, buffers[3] };
        if (auto error = run(groups, PRELU_ROUTE_SLOPE_GRADIENT_TILED, io); error != vkdnnSuccess) { return error; }
        return run(p.c, PRELU_ROUTE_SLOPE_REDUCTION, io);
    }
    if (p.op == spatialValue(SpatialOperation::ConcatMany))
    {
        static constexpr uint32_t code32[] =
#include "concat_many_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "concat_many_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto grid = planConcatMany(context, p);
        if (grid.status != vkdnnSuccess) { return grid.status; }
        uint32_t push[] = { p.w / 4, p.h / 4, p.position / 4, (p.w - 1) / 512 + 1, (p.h - 1) / 512 + 1, p.n };
        return dispatchBuffers(context, buffers, 32, code, push, sizeof(push), grid.x, grid.y, grid.route);
    }

    if (p.op == spatialValue(SpatialOperation::LinearForward)) { return dispatchLinearForward(context, buffers, p); }
    if (p.op == spatialValue(SpatialOperation::L1LossMean) || (p.op >= spatialValue(SpatialOperation::IndexedCrossEntropyForward) && p.op <= spatialValue(SpatialOperation::IndexedCrossEntropyBackward)))
    {
        static constexpr uint32_t code32[] =
#include "loss_mean_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "loss_mean_index64_spv.inc"
            ;
        static constexpr uint32_t bf32[] =
#include "loss_mean_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "loss_mean_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
        static constexpr vkdnn::ShaderBinary wide[] = { code32, code64 };
        const auto& code = bf16 ? narrow : wide;
        const auto plan = planSpatialLoss(context, p, bf16);
        if (!plan) { return vkdnnErrorNotSupported; }
        const uint32_t groups = plan->groups, mode = plan->mode;
        if (plan->gradient) { return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), groups, 1, mode); }
        size_t bytes = groups * 2 * sizeof(float);
        auto& scratch = context->convolutionPartial;
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto stage = p;
        stage.interleaved = groups;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
        auto status = dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), groups, 1, mode);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), 1, 1, plan->finish);
    }

    if (p.op == spatialValue(SpatialOperation::ConcatForward) || p.op == spatialValue(SpatialOperation::ConcatBackward))
    {
        const uint32_t groups = (p.count - 1) / 512 + 1;
        const uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        if (bf16)
        {
            if (!context->storageBuffer16BitAccess) { return vkdnnErrorNotSupported; }
            static constexpr uint32_t code32[] =
#include "concat_channels_bf16_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "concat_channels_bf16_index64_spv.inc"
                ;
            static constexpr ShaderBinary code[] = { code32, code64 };
            const uint32_t blocks = (p.count - 1) / 128 + 1;
            const uint32_t gx = std::min(blocks, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (blocks - 1) / gx + 1);
        }
        const uint32_t config = uint32_t(p.op == spatialValue(SpatialOperation::ConcatBackward)) | (uint32_t(p.beta != 0) << 1);
        return dispatchBuffers(context, buffers, 4, concatChannelsSpirv, &p, sizeof(p), grid, (groups - 1) / grid + 1, config);
    }
    if (p.op == spatialValue(SpatialOperation::SpatialNormalize) && p.w % 2 == 0 && p.h % 2 == 0 && p.w * p.h * p.c >= 1024)
    {
        auto q = p;
        uint32_t area = p.w * p.h * p.c / 4;
        q.position = (area - 1) / 256 + 1;
        uint32_t groups = q.position * p.n;
        auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
        if (groups <= limit)
        {
            // The pooled output is not live until the sampling dispatch; use its prefix for phase sums.
            q.op = spatialValue(SpatialOperation::WindowMergeForward);
            auto status = dispatchBuffers(context, buffers, 4, spatialSpirv, &q, sizeof(q), groups, 1);
            if (status != vkdnnSuccess) { return status; }
            q.op = spatialValue(SpatialOperation::WindowMergeBackward);
            return dispatchBuffers(context, buffers, 4, spatialSpirv, &q, sizeof(q), p.n, 1);
        }
    }
    const auto grid = planSpatialGrid(context, p);
    if (grid.status != vkdnnSuccess) { return grid.status; }
    if (grid.reflectRows)
    {
        auto stage = p;
        stage.op = uint32_t(CONV_OP_MERGE);
        return dispatchBuffers(context, buffers, 4, spatialSpirv, &stage, sizeof(stage), grid.x, grid.y);
    }
    return dispatchBuffers(context, buffers, 4, spatialSpirv, &p, sizeof(p), grid.x, grid.y, grid.route);
}
