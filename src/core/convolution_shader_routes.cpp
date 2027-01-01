#include "convolution_shader_routes.h"
#include "convolution_execution.h"

namespace vkdnn
{
static void specializeAmdPatch(std::array<uint32_t, 14>& spec, const ConvolutionParams& p, uint32_t tileExtent)
{
    // The scalar panel packs group count in fc and patch depth in c.
    if (p.dh != 1 || p.dw != 1) { return; }
    const bool forwardPatch = tileExtent == POINT_VARIANT_GENERAL_FORWARD || tileExtent == POINT_VARIANT_GENERAL_SPLIT_FORWARD || tileExtent == POINT_VARIANT_BATCH_FORWARD;
    if (tileExtent == POINT_VARIANT_GENERAL_DW && p.fc == 1 && p.n <= 4 && uint64_t(p.oh) * p.ow >= 1024 && p.k >= 64 && p.c >= 64 * p.kh * p.kw && p.kh == p.kw && (p.kw == 2 || p.kw == 8)
        && !p.ph && !p.pw && p.sh == 1 && p.sw == 1 && p.oh && p.ow && uint64_t(p.oh - 1) + p.kh <= p.h && uint64_t(p.ow - 1) + p.kw <= p.w)
    {
        spec[11] = VK_TRUE;
    }
    if (forwardPatch && !p.ph && !p.pw && p.kh >= 2 && p.kw >= 2 && p.kh <= 11 && p.kw <= 11 && p.fc && p.c >= 4 * p.kh * p.kw && p.k / p.fc >= 2
        && (p.kh != p.kw || (p.n >= 8 && (p.kh != 3 || p.fc > 1 || (p.c >= 32 * p.kh * p.kw && p.k >= 32 && p.sh == 1 && p.sw == 1)) && ((p.sh == 1 && p.sw == 1 && p.k / p.fc > 32) || p.c >= 64 * p.kh * p.kw)))
        && p.oh && p.ow && uint64_t(p.oh - 1) * p.sh + p.kh <= p.h && uint64_t(p.ow - 1) * p.sw + p.kw <= p.w)
    {
        spec[11] = VK_TRUE;
    }
    const bool tinyRectangle = p.sh == 1 && p.sw == 1 && p.ph == 2 && p.pw == 1 && p.h <= 8 && p.w <= 8 && p.kh == 5 && p.kw == 3 && p.k >= 128;
    const bool shortSquare = p.sh == 2 && p.sw == 2 && p.ph == 2 && p.pw == 2 && p.kh == 5 && p.kw == 5 && p.h <= 16 && p.w <= 16 && p.k >= 128 && p.c >= 25 * 96;
    const bool horizontalBand = p.kh == 1 && p.kw == 7 && !p.ph && p.pw == 3 && p.sh == 1 && p.sw == 1 && p.c >= 7 * 128;
    if (tileExtent == POINT_VARIANT_BATCH_FORWARD && p.fc == 1 && (tinyRectangle || shortSquare || horizontalBand))
    {
        spec[12] = p.ph;
        spec[13] = p.pw;
    }
    if (forwardPatch && ((p.kh == 1 && p.kw >= 2 && p.kw <= 5) || (p.kw == 1 && p.kh >= 3 && p.kh <= 8))
        && p.n >= 4 && uint64_t(p.h) * p.w >= 256 && p.fc && p.c >= 16 * p.kh * p.kw)
    {
        spec[11] = !p.ph && !p.pw;
        spec[12] = p.ph;
        spec[13] = p.pw;
    }
    if (forwardPatch && (p.ph || p.pw) && p.sh == 2 && (p.kh != p.kw || (p.kh >= 5 && p.c >= 32 * p.kh * p.kw))
        && uint64_t(p.h) * p.w >= 1024 && p.fc && p.c >= 8 * p.kh * p.kw && p.k / p.fc <= 64)
    {
        spec[12] = p.ph;
        spec[13] = p.pw;
    }
}

uint32_t specializeConvolutionShader(std::array<uint32_t, 14>& spec, const ShaderBinary* code, const void* params, const VkPhysicalDeviceProperties& properties, uint32_t tileExtent, uint32_t secondSpecialization)
{
    const bool scalarSpec = (code == convolutionPointDwSubgroupSpirv && tileExtent >= 1) || code == convolutionDxPatchFoldSpirv || code == convolutionDxStride2PackedSpirv
        || (code == convolutionScalarSpirv && (tileExtent >= POINT_VARIANT_SAMPLED_FORWARD || tileExtent == POINT_VARIANT_DX || tileExtent == POINT_VARIANT_DW || tileExtent == POINT_VARIANT_SPLIT_DW || tileExtent == POINT_VARIANT_ALIGNED_DW))
        || (code == convolutionPatchPanelSpirv && (tileExtent == PATCH_EXPAND_POINT || tileExtent == PATCH_FOLD_STRIDE || tileExtent == PATCH_GROUP_DX || tileExtent == PATCH_FOLD_STRIDE_ODD || tileExtent == PATCH_PACK_VECTOR || tileExtent == PATCH_PACK_TRANSPOSE));
    if (scalarSpec)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        if (code == convolutionDxPatchFoldSpirv)
        {
            spec = { tileExtent, p.c, p.w, p.h, p.ow, p.oh, p.groups, p.n };
        }
        else if (code == convolutionDxStride2PackedSpirv)
        {
            spec = { tileExtent, p.c, p.k, p.ow, p.oh, p.groups, p.n, p.kh * p.kw, secondSpecialization };
        }
        else if (code == convolutionPointDwSubgroupSpirv)
        {
            spec = { tileExtent, p.w, p.h, p.ow, p.oh };
        }
        else if (code == convolutionPatchPanelSpirv)
        {
            spec = { tileExtent, p.c, p.k, p.w, p.h, p.ow, p.oh, p.groups, p.n };
        }
        else
        {
            spec = { tileExtent, p.c, p.k, p.w, p.h, p.ow, p.oh, p.fc, p.sh, p.groups, p.n };
        }
        // The patch shader reads the group count from fc and specializes the tap geometry.
        if (code == convolutionScalarSpirv && (tileExtent >= POINT_VARIANT_GENERAL_FORWARD && tileExtent != POINT_VARIANT_BETA_MERGE && tileExtent != POINT_VARIANT_SPATIAL_POINT && tileExtent != POINT_VARIANT_DW_DIRECT && tileExtent != POINT_VARIANT_DW_WIDE && tileExtent != POINT_VARIANT_SCALAR_GROUP))
        {
            spec[7] = (p.kh - 1) | ((p.kw - 1) << 4) | (p.dh << 8) | (p.dw << 12) | (p.sw << 16);
            if (isAmdVendor(properties.vendorID)) { specializeAmdPatch(spec, p, tileExtent); }
        }
    }
    const bool pointBatchSpec = code == convolutionPointBatchSpirv || code == convolutionPointWideSpirv;
    if (pointBatchSpec)
    {
        const auto& p = *static_cast<const PointBatchParams*>(params);
        spec = { p.area, p.outputs, p.channels, p.transposeWeights };
    }
    const bool padSpec = code == padLocalSpirv || code == padLocalRegisterSpirv || code == padLocalRegisterVec2Spirv;
    const bool f43Spec = code == convolutionDxF43Spirv || code == convolutionDxF43WeightsSpirv;
    const bool panelGeometrySpec = code == convolutionStrideBandSpirv || code == convolutionForwardGroup4Spirv || code == convolutionForwardWindowSpirv || code == convolutionDxNarrowPairSpirv || code == convolutionDxPhaseQuadSpirv || code == convolutionDxPhasePairSpirv || code == convolutionShallowPairSpirv || code == convolutionBatchPairSpirv || code == convolutionHorizontalVectorSpirv || code == convolutionSlidingRowsSpirv || code == convolutionNarrowWinogradSpirv || code == convolutionGroupPatchSpirv || code == convolutionGroupPairSpirv || code == convolutionShallowPatchSpirv || code == convolutionHorizontalRowSpirv || code == convolutionDxWideWindowSpirv;
    const bool dwPanelSpec = code == convolutionDwStripeSpirv || code == convolutionDwSlidingRowsSpirv || code == convolutionDwWaveRowsSpirv || code == convolutionDwWaveRowsWideSpirv || code == convolutionDwHorizontalStripSpirv || code == convolutionDwPlaneTileSpirv || code == convolutionDwGroupPanelSpirv;
    const bool convolutionSpec = panelGeometrySpec || dwPanelSpec || code == depthwisePlaneSpirv || code == convolutionDwStrideVectorPartialSpirv || code == convolutionDxStridePackedPhaseSpirv || code == convolutionDwPairedSpirv || code == convolutionDwPadPairedSpirv || padSpec || code == convolutionDwRgbWindowSpirv || code == convolutionDirectTiledSpirv
        || code == convolutionDwRowReduceSpirv || code == convolutionDwRowAlignedSpirv || f43Spec;
    if (convolutionSpec)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        if (code == depthwisePlaneSpirv)
        {
            const uint32_t route = p.sh == 2 && p.sw == 2 ? DEPTHWISE_PLANE_STRIDE : DEPTHWISE_PLANE_BASE;
            const uint32_t stepRoute = p.sh == 2 && p.sw == 2 ? DEPTHWISE_STEP_STRIDE : DEPTHWISE_STEP_UNIT;
            spec = { route, p.kh, p.dh, p.op, stepRoute };
        }
        else
        {
            const uint32_t specBatch = (padSpec || code == convolutionDirectTiledSpirv) ? 0u : p.n;
            spec = { p.w, p.h, p.ow, p.oh, p.c, p.k, p.ph, p.pw, specBatch };
            if (code == convolutionDwStrideVectorPartialSpirv)
            {
                spec[9] = p.kh;
                spec[10] = p.cOffset;
            }
            if (panelGeometrySpec)
            {
                spec = { p.w, p.h, p.ow, p.oh, p.fc, p.k / p.groups, p.sh, p.sw, p.op, p.kh, p.kw };
                if (code == convolutionDxPhasePairSpirv) { spec[8] = phasePairChannels(p); }
            }
            if (dwPanelSpec)
            {
                spec[9] = p.kh;
                spec[10] = code == convolutionDwWaveRowsWideSpirv ? wideRowThreads(p, properties.limits) : p.kw;
            }
            if (padSpec) { spec[9] = tileExtent; }
        }
        if (code == padLocalSpirv)
        {
            // The deeper panel needs another 8 KiB of shared memory.
            const bool dense = p.c >= 128 && p.k >= 128 && p.c % 16 == 0 && p.k % 16 == 0;
            const bool largeForward = p.nan == WINOGRAD_WEIGHTS_FORWARD && p.c >= 48 && p.k >= 48 && uint64_t(p.count) * p.c >= (1ull << 28);
            spec[10] = isNvidiaVendor(properties.vendorID) && properties.limits.maxComputeSharedMemorySize >= 32776 && (dense || largeForward) ? 16u : 8u;
        }
        if (code == convolutionDwRgbWindowSpirv || code == convolutionDirectTiledSpirv || code == convolutionDwRowReduceSpirv || code == convolutionDwRowAlignedSpirv)
        {
            if (code == convolutionDwRowAlignedSpirv)
            {
                spec[6] = tileExtent;
                spec[7] = p.n;
                spec[8] = p.sh;
            }
            else
            {
                spec[7] = tileExtent;
                spec[9] = p.op;
                spec[10] = p.sh;
            }
        }
    }
    if (code == convolutionDxSplitChannelsSpirv)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        spec = { p.w, p.h, p.ow, p.oh, p.k };
    }

    uint32_t specializationCount = pointBatchSpec ? 4u : 0u;
    if (scalarSpec)
    {
        if (code == convolutionDxPatchFoldSpirv) { specializationCount = 8u; }
        else if (code == convolutionDxStride2PackedSpirv) { specializationCount = 9u; }
        else if (code == convolutionPointDwSubgroupSpirv) { specializationCount = 5u; }
        else if (code == convolutionPatchPanelSpirv) { specializationCount = 9u; }
        else
        {
            specializationCount = spec[11] ? 12u : 11u;
            if (spec[12] || spec[13]) { specializationCount = 14u; }
        }
    }
    if (convolutionSpec)
    {
        if (code == depthwisePlaneSpirv) { specializationCount = 5u; }
        else if (code == convolutionDwPadPairedSpirv || code == convolutionDwPairedSpirv) { specializationCount = 9u; }
        else if (code == convolutionDwRowAlignedSpirv) { specializationCount = 9u; }
        else if (code == convolutionDxStridePackedPhaseSpirv || f43Spec) { specializationCount = 6u; }
        else if (padSpec && code != padLocalSpirv) { specializationCount = 10u; }
        else
        {
            specializationCount = 11u;
        }
    }
    if (code == convolutionDxSplitChannelsSpirv) { specializationCount = 5u; }
    return specializationCount;
}
}    //namespace vkdnn
