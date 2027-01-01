#include "normalization_routes.h"
#include <algorithm>
namespace vkdnn
{
static constexpr uint32_t rmsSpirv32[] =
#include "rms_spv.inc"
    ;
static constexpr uint32_t rmsSpirv64[] =
#include "rms_index64_spv.inc"
    ;
static constexpr ShaderBinary rmsSpirv[] = { rmsSpirv32, rmsSpirv64 };
static constexpr uint32_t rmsBackwardDxSpirv32[] =
#include "rms_backward_dx_spv.inc"
    ;
static constexpr uint32_t rmsBackwardDxSpirv64[] =
#include "rms_backward_dx_index64_spv.inc"
    ;
static constexpr ShaderBinary rmsBackwardDxSpirv[] = { rmsBackwardDxSpirv32, rmsBackwardDxSpirv64 };

vkdnnError_t rmsBuffers(ContextHandle context, vkdnnMemory_t* buffers, const RmsParams& p, uint32_t count)
{
    const auto plan = planRms(context, p, count);
    return dispatchBuffers(context, buffers, 4, rmsSpirv, &p, sizeof(p), plan.groups, 1, plan.mode);
}

vkdnnError_t rmsBackwardDxBuffers(ContextHandle context, vkdnnMemory_t* buffers, const RmsBackwardDxParams& p, uint32_t rows)
{
    return dispatchBuffers(context, buffers, rmsBackwardDxBindings, rmsBackwardDxSpirv, &p, sizeof(p), rows, 1);
}
static vkdnnError_t layerRowsBf16(ContextHandle context, vkdnnMemory_t* buffers, const LayerRowsParams& p)
{
    const auto plan = planBf16LayerRows(context, p);
    if (!plan.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "layer_rows_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "layer_rows_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

    if (p.backward)
    {
        const auto parts = plan.parts;
        const auto bytes = plan.bytes;
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        auto scratch = context->convolutionPartial;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch, buffers[4], buffers[5], buffers[6] };
        status = dispatchBuffers(context, io, 7, narrow, &p, sizeof(p), parts, p.width / 32, p.width, nullptr, LAYER_STAGE_PARTIAL_PARAMETERS);
        if (status != vkdnnSuccess) { return status; }
        io[0] = scratch;
        io[3] = buffers[3];
        const bool parallelMerge = context->isNvidiaVendor() && parts >= 128;
        const uint32_t mergeGroups = parallelMerge ? p.width / 4 : (p.width + 127) / 128;
        status = dispatchBuffers(context, io, 7, narrow, &p, sizeof(p), mergeGroups, 1, p.width, nullptr, LAYER_STAGE_MERGE_PARAMETERS, parallelMerge ? 32u : 0u);
        if (status != vkdnnSuccess) { return status; }
    }
    return dispatchBuffers(context, buffers, 7, narrow, &p, sizeof(p), plan.x, plan.y, p.width, nullptr, p.backward ? LAYER_STAGE_INPUT_GRADIENT : LAYER_STAGE_FORWARD);
}
vkdnnError_t layerRows(ContextHandle context, vkdnnMemory_t* buffers, const LayerRowsParams& p, bool bf16)
{
    if (bf16) { return layerRowsBf16(context, buffers, p); }
    const auto plan = planLayerRows(context, p);
    if (!plan.groups) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "layer_rows_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "layer_rows_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    if (plan.compact)
    {
        static constexpr uint32_t compact32[] =
#include "layer_subgroup_spv.inc"
            ;
        static constexpr uint32_t compact64[] =
#include "layer_subgroup_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary compact[] = { compact32, compact64 };
        return dispatchBuffers(context, buffers, 7, compact, &p, sizeof(p), plan.groups, 1, plan.compact);
    }
    if (plan.warp)
    {
        static constexpr uint32_t warp32[] =
#include "layer_warp_spv.inc"
            ;
        static constexpr uint32_t warp64[] =
#include "layer_warp_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary warp[] = { warp32, warp64 };
        return dispatchBuffers(context, buffers, 7, warp, &p, sizeof(p), (p.rows + 3) / 4, 1, plan.warp);
    }
    if (plan.stripParts)
    {
        static constexpr uint32_t strip32[] =
#include "layer_gradient_strip_spv.inc"
            ;
        static constexpr uint32_t strip64[] =
#include "layer_gradient_strip_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary strip[] = { strip32, strip64 };
        const auto parts = plan.stripParts;
        const auto bytes = plan.stripBytes;
        const auto stripRows = plan.stripRows;
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
        if (status == vkdnnSuccess)
        {
            auto stage = p;
            stage.stats = stripRows;    // The strip kernel always uses saved statistics.
            auto scratch = context->convolutionPartial;
            vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch, buffers[4], buffers[5], buffers[6] };
            status = dispatchBuffers(context, io, 7, strip, &stage, sizeof(stage), (parts + 1) / 2, 1, (p.width + 63) / 64);
            if (status != vkdnnSuccess) { return status; }
            io[0] = scratch;
            io[3] = buffers[3];
            stage.backward = LAYER_STAGE_MERGE_PARAMETERS;
            return dispatchBuffers(context, io, 7, strip, &stage, sizeof(stage), p.width / 4, 1, (p.width + 63) / 64);
        }
    }
    if (plan.parts)
    {
        const auto parts = plan.parts;
        const auto bytes = plan.bytes;
        auto allocation = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (allocation != vkdnnSuccess && allocation != vkdnnErrorNotSupported) { return allocation; }
        if (allocation == vkdnnSuccess)
        {
            auto stage = p;
            auto scratch = context->convolutionPartial;
            vkdnnMemory_t partial[] = { buffers[0], buffers[1], buffers[2], scratch, buffers[4], buffers[5], buffers[6] };
            stage.backward = LAYER_STAGE_PARTIAL_PARAMETERS;    // Partial sums of dScale and dBias.
            auto status = dispatchBuffers(context, partial, 7, code, &stage, sizeof(stage), parts, (p.width + 31) / 32, 256);
            if (status != vkdnnSuccess) { return status; }
            partial[0] = scratch;
            partial[3] = buffers[3];
            stage.backward = LAYER_STAGE_MERGE_PARAMETERS;    // Merge the parameter gradients.
            status = dispatchBuffers(context, partial, 7, code, &stage, sizeof(stage), p.width, 1, 256);
            if (status != vkdnnSuccess) { return status; }
            stage.backward = LAYER_STAGE_INPUT_GRADIENT;    // Compute dX independently per row.
            return dispatchBuffers(context, buffers, 7, code, &stage, sizeof(stage), p.rows, 1, plan.dxLanes);
        }
    }
    return dispatchBuffers(context, buffers, 7, code, &p, sizeof(p), plan.groups, 1, plan.lanes);
}
}    //namespace vkdnn
