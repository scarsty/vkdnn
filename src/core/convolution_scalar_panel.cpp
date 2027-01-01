#include "convolution_execution.h"
#include "convolution_scalar_routes.h"
using namespace vkdnn;
// Scalar loads admit incomplete channels. Filter partials are owned by
// (partition, image) or a cross-image partition. The merge applies alpha and beta once.
vkdnnError_t convolutionScalarPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool general, bool batchPanel)
{
    const ConvolutionRoutes routes{ params, context->properties.limits, context->preserveFloat32, deviceVendorFromId(context->properties.vendorID) };
    if (!general && routes.vendor == DeviceVendor::Nvidia)
    {
        if (const auto stripPlan = planNvidiaGroupStrip(routes))
        {
            const auto& [panels, rows, slices, bytes] = *stripPlan;
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess)
            {
                return error;
            }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                static constexpr uint32_t stripe32[] =
#include "group_filter_strip_spv.inc"
                    ;
                static constexpr uint32_t stripe64[] =
#include "group_filter_strip_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary strip[] = { stripe32, stripe64 };
                vkdnnMemory_t io[] = { x, w, scratch };
                auto e = dispatchBuffers(context, io, 3, strip, &params, sizeof(params), rows, slices * params.groups * panels);
                if (e != vkdnnSuccess)
                {
                    return e;
                }
                auto reduce = params;
                reduce.fc = 0;
                reduce.mode = slices;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    const auto& code = convolutionScalarSpirv;
    const auto plan = planScalarPanel(routes, general, batchPanel);
    if (!plan) { return vkdnnErrorNotSupported; }
    const auto& [stageParams, groupsY, parts, chunks, spatial, sampled, packImages, narrow, splitPatch, groupedPanel, planeTile, singlePlane, groupPlane, crossImage] = *plan;
    const auto area = params.oh * params.ow;
    const auto columns = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k : params.c;
    if (!parts)
    {
        vkdnnMemory_t io[] = { x, w, y };
        const auto cols = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k : params.c;
        uint32_t variant = params.op == uint32_t(ConvolutionOperation::Forward) ? POINT_VARIANT_FORWARD : POINT_VARIANT_DX;
        if (variant == POINT_VARIANT_FORWARD && params.c % 32 == 0 && params.k % 64 == 0) { variant = POINT_VARIANT_ALIGNED; }
        if (sampled) { variant = POINT_VARIANT_SAMPLED_FORWARD; }
        if (spatial) { variant = general ? POINT_VARIANT_GENERAL_FORWARD : POINT_VARIANT_PATCH_FORWARD; }
        // A complete reduction tile and aligned filter rows allow four-wide weight reads.
        if (variant == POINT_VARIANT_PATCH_FORWARD && params.sh == 2 && params.c % 32 == 0 && params.groups == 1 && params.bOffset % 4 == 0) { variant = POINT_VARIANT_SPATIAL_POINT; }
        return dispatchBuffers(context, io, 3, code, &stageParams, sizeof(params), (area + 63) / 64, params.n * (spatial ? groupsY : (cols + 63) / 64), variant);
    }
    const size_t bytes = size_t(params.count) * parts * sizeof(float);
    if (bytes <= 256ull * 1024 * 1024 && bytes <= context->properties.limits.maxStorageBufferRange && (params.count + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto& scratch = context->convolutionPartial;
        if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
        if (scratch && scratch->size >= bytes)
        {
            vkdnnMemory_t partial[] = { x, w, scratch };
            auto stage = stageParams;
            stage.groups = parts;
            vkdnnError_t status;
            if (packImages)
            {
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (area * params.n + 63) / 64, groupsY * parts, POINT_VARIANT_BATCH_FORWARD);
            }
            else if (narrow)
            {
                uint32_t variant = params.op == uint32_t(ConvolutionOperation::Forward) ? POINT_VARIANT_SPLIT_FORWARD : POINT_VARIANT_SPLIT_DX;
                if (splitPatch) { variant = POINT_VARIANT_PATCH_SPLIT_FORWARD; }
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (area + 63) / 64, params.n * (splitPatch ? groupsY : (columns + 63) / 64) * parts, general ? POINT_VARIANT_GENERAL_SPLIT_FORWARD : variant);
            }
            else if (groupedPanel)
            {
                stage = params;
                stage.groups = parts;
                status = dispatchBuffers(context, partial, 3, convolutionDwGroupPanelSpirv, &stage, sizeof(stage), (stageParams.c + 127) / 128, parts * params.groups);
            }
            else if (planeTile)
            {
                stage = params;
                stage.groups = parts;
                status = dispatchBuffers(context, partial, 3, convolutionDwPlaneTileSpirv, &stage, sizeof(stage), singlePlane ? params.c : (params.c + 1) / 2, groupPlane ? parts : parts * ((params.k + 31) / 32));
            }
            else if (crossImage)
            {
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (stage.c + 63) / 64, parts * groupsY, POINT_VARIANT_GENERAL_BATCH_DW);
            }
            else
            {
                // A reduction partition contains all images, in batch order.
                stage = stageParams;
                stage.groups = chunks;
                stage.count = params.count * params.n;
                uint32_t variant = params.c % 64 == 0 && params.k % 64 == 0 ? POINT_VARIANT_ALIGNED_DW : POINT_VARIANT_DW;
                if (chunks > 1) { variant = POINT_VARIANT_SPLIT_DW; }
                if (sampled) { variant = POINT_VARIANT_SAMPLED_DW; }
                if (spatial) { variant = general ? POINT_VARIANT_GENERAL_DW : POINT_VARIANT_PATCH_DW; }
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (stageParams.c + 63) / 64, parts * groupsY, variant);
            }
            if (status != vkdnnSuccess)
            {
                return status;
            }
            stage = params;
            stage.fc = 0;
            stage.mode = parts;
            vkdnnMemory_t reduce[] = { scratch, scratch, y };
            return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
        }
    }

    return vkdnnErrorNotSupported;
}
