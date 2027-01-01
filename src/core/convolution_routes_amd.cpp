#include "convolution_candidates.h"

namespace vkdnn
{
ConvolutionPatchPolicy amdPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    const auto& params = routes.p;
    ConvolutionPatchPolicy policy;
    policy.wideFilterPair = true;
    policy.groupedDx = params.fc > 0 && params.c % params.fc == 0;
    policy.allowF43 = params.k >= 16;
    policy.narrowPadded = params.w % 16 == 0 && params.h % 8 == 0 && std::max(params.c, params.k) <= 64
        && routes.limits.maxComputeSharedMemorySize >= 32768;
    policy.wideBlock = params.c >= 32;
    policy.strideMatrix = params.kh == 3 && params.sh == 2 && params.c % 128 == 0 && params.k % 64 == 0 && uint64_t(params.n) * params.oh * params.ow % 128 == 0 && params.c >= 128 && params.k >= 128 && uint64_t(params.n) * params.oh * params.ow >= 1024 && routes.strideMatrix();
    if (routeFlags.forward)
    {
        const bool rgbUnit = params.kw == 5 && params.sh == 1 && params.ph == 2 && params.h == params.oh && params.w == params.ow;
        const bool rgbStride = params.kw == 3 && params.sh == 2 && params.ph == 1 && params.h == 2ull * params.oh && params.w == 2ull * params.ow;
        policy.rgbStride = rgbStride;
        policy.rgb = params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.alpha != 0 && params.groups == 1 && params.c == 3 && params.fc == 3 && params.mode == VKDNN_CROSS_CORRELATION && (rgbUnit || rgbStride) && params.kh == params.kw && params.sh == params.sw && params.dh == 1 && params.dw == 1 && params.ph == params.pw && params.ow % 32 == 0 && params.oh % 8 == 0 && params.k >= (rgbStride ? 16u : 24u) && routes.workgroup(10240) && routes.preserveFloat32;
        policy.pointPlane = routes.pointScalar()
            && params.c >= 64 && params.k >= 64 && (params.h * params.w) % 4 == 0
            && params.aOffset % 4 == 0 && params.cOffset % 4 == 0;
        policy.vertical = params.kh == 7 && params.kw == 1
            && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
            && params.c >= 16 && params.c <= 32 && params.k >= 32 && params.h * params.w >= 1024;
    }
    else if (routeFlags.backwardData)
    {
        policy.widePoint = params.c >= 128;
        policy.groupedStrideInput = routeFlags.strideTwo && routes.groupTile();
    }
    return policy;
}

ConvolutionPanelPolicy amdConvolutionPanels(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, bool narrowPlane)
{
    const auto& params = routes.p;
    ConvolutionPanelPolicy policy;
    if (routeFlags.backwardData)
    {
        policy.pointInput = params.sh == 2 && (params.h % 2 != 0 || params.w % 4 != 0);
        const bool amdLargeInputGradient = routeFlags.panelEligible
            && routes.workgroup(16896) && routeFlags.unitStride && params.dh == 1 && params.dw == 1
            && params.kh >= 5 && params.kw >= 5 && params.kh * params.kw >= 64 && params.kh <= 11 && params.kw <= 11
            && params.ph < params.kh && params.pw < params.kw && params.alpha == 1 && params.beta == 0;
        policy.spatialTile = amdLargeInputGradient && params.groups == 1 && params.c >= 16 && params.c <= 32
            && params.k >= 8 && params.k <= 16 && uint64_t(params.n) * params.oh * params.ow >= 8192
            && params.n <= 256 && params.h <= 1024 && params.w <= 1024;
        policy.groupInput = amdLargeInputGradient && params.groups > 1 && params.groups <= 64 && params.fc >= 16 && params.fc <= 512 && params.k / params.groups >= 4 && params.k / params.groups <= 16
            && params.n && params.n <= 32 && params.h && params.w && params.oh && params.ow
            && params.h <= 256 && params.w <= 256 && params.oh <= 256 && params.ow <= 256;
        const bool unitProjection = routeFlags.unitStride && !policy.spatialTile && !policy.groupInput && !narrowPlane && params.fc >= 8 && params.groups && params.k / params.groups >= 8
            && params.kh * params.kw >= 3 && (params.kh != 3 || params.kw != 3);
        const bool rectangularProjection = params.sh == 2 && params.sw == 2 && params.kh != params.kw
            && params.fc >= 8 && params.groups && params.k / params.groups >= 8
            && (params.kh == 1 || params.kw == 1 || (std::min(params.kh, params.kw) == 3 && std::max(params.kh, params.kw) >= 5));
        const bool smallGroupedProjection = routeFlags.unitStride && params.groups >= 8 && params.kh == 3 && params.kw == 3
            && params.fc >= 8 && params.k / params.groups >= 8 && uint64_t(params.oh) * params.ow <= 128;
        const bool lowChannelProjection = routeFlags.unitStride && params.groups == 1 && params.fc >= 4 && params.fc < 8
            && params.k >= 32 && params.kh * params.kw >= 12;
        const bool groupedStrideProjection = params.sh == 2 && params.sw == 2 && params.groups > 1 && params.fc >= 2
            && params.k / params.groups >= 4 && params.kh * params.kw >= 8 && (params.kh != 3 || params.kw != 3)
            && uint64_t(params.n) * params.oh * params.ow * params.c * params.kh * params.kw <= 64ull * 1024 * 1024;
        const bool narrowStrideProjection = params.sh == 2 && params.sw == 2 && params.groups == 1 && params.fc >= 2 && params.fc < 4
            && params.k >= 16 && params.kh * params.kw >= 25;
        const bool amdSmallInputProjection = params.groups && params.fc >= 1 && params.fc <= 8
            && params.k / params.groups >= 4 && params.kh * params.kw >= 3
            && ((params.sh == 1 && params.sw == 1) || (params.sh == 2 && params.sw == 2))
            && (params.kh != 3 || params.kw != 3) && ((params.h | params.w) & 1u) == 0;
        const bool amdShortStrideProjection = params.sh == 2 && params.sw == 2 && params.kh >= 2 && params.kw >= 2
            && (params.kh != 3 || params.kw != 3) && params.n <= 16 && params.fc >= 4 && params.groups && params.k / params.groups >= 4;
        const uint32_t projectedChannels = params.groups ? params.k / params.groups : 0;
        const uint32_t projectedTaps = params.kh * params.kw;
        const bool amdTailProjection = params.groups && params.fc >= 3 && projectedChannels >= 4
            && (routeFlags.unitStride || (params.sh == 2 && params.sw == 2))
            && (projectedTaps <= 4 || params.groups > 1 || params.sh == 2 || params.k >= 16);
        const bool amdNarrowGroupProjection = routeFlags.unitStride && params.groups > 1
            && params.fc >= 4 && projectedChannels >= 1 && projectedChannels < 4 && projectedTaps >= 3;
        policy.projectInput = params.mode == VKDNN_CROSS_CORRELATION && routes.preserveFloat32
            && params.alpha == 1 && params.beta == 0 && params.groups && params.groups <= 64
            && !policy.groupInput && (params.fc >= 4 || groupedStrideProjection || narrowStrideProjection || amdSmallInputProjection || amdTailProjection) && params.fc <= 512 && (projectedChannels >= 4 || amdNarrowGroupProjection)
            && (amdNarrowGroupProjection || amdTailProjection || amdSmallInputProjection || amdShortStrideProjection || smallGroupedProjection || lowChannelProjection || groupedStrideProjection || narrowStrideProjection || unitProjection || rectangularProjection || (params.sh == 1 && params.sw == 2) || (params.sh == 2 && params.sw == 1)
                || (params.sh == 2 && params.sw == 2 && params.kh >= 5 && params.kw >= 5 && !(params.kh % 2) && !(params.kw % 2)
                    && params.kh * params.kw < 49)
                || (params.sh == 1 && params.sw == 1 && !params.ph && !params.pw && params.groups > 1
                    && params.fc >= 16 && params.k / params.groups >= 16 && params.kh >= 3 && params.kw >= 3 && params.kh <= 5 && params.kw <= 5))
            && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && params.ph < params.kh && params.pw < params.kw
            && params.n && params.n <= 256 && params.h && params.w && params.h <= 65535 && params.w <= 65535
            && routes.workgroup(8192);
        if (policy.projectInput)
        {
            // A large padded 3x3 gradient expands to nine planes per channel.
            // Let Find time the native kernels, including non-fused Winograd.
            const uint64_t spatialSites = uint64_t(params.h) * params.w;
            const bool transformDx = routes.matchesSquare(3, 1, 1) && params.fc >= 16 && projectedChannels >= 16
                && projectedChannels <= 128 && spatialSites * params.n >= 2048 && (spatialSites >= 128 || params.fc >= 128);
            policy.projectInput = !transformDx;
        }
    }
    else if (routeFlags.backwardFilter && routeFlags.panelEligible)
    {
        policy.filterGradient = params.groups == 1 && params.kh == 11 && params.kw == 11 && params.sh == 2 && params.sw == 2
            && params.c == 16 && params.k == 32;
        const bool amdFilterPanel = params.groups == 1 && params.alpha == 1 && params.beta == 0
            && params.dh == 1 && ((params.kh >= 5 && params.kw >= 5) || (params.kh != params.kw && std::min(params.kh, params.kw) >= 1 && params.kh * params.kw >= 5)) && (params.sh == 2 || params.sw == 2) && params.fc >= 8 && params.k >= 8 && (params.fc > 16 || params.k > 16 || params.kh * params.kw > 25);
        const bool amdUnitFilterPanel = routeFlags.unitStride && params.dh == 1 && params.dw == 1
            && params.alpha == 1 && params.beta == 0 && params.groups && params.groups <= 16 && params.fc >= 8
            && params.k / params.groups >= 8 && params.kh * params.kw >= 3 && (params.kh != 3 || params.kw != 3);
        policy.filterTail = params.groups && (params.groups <= 16 || (params.groups <= 64 && params.fc >= 8 && params.kh * params.kw <= 9 && routeFlags.unitStride))
            && params.dh == 1 && params.dw == 1 && params.fc >= 2 && params.k / params.groups >= 4
            && params.alpha == 1 && params.beta == 0 && (routeFlags.grouped || (params.kh * params.kw >= 25 && params.k <= 8));
        policy.denseFilter = routeFlags.dense && params.alpha == 1 && params.beta == 0
            && params.k >= 16 && params.fc >= 2;
        policy.filter = policy.denseFilter || policy.filterTail || amdFilterPanel || amdUnitFilterPanel;
    }
    else if (routeFlags.forward && routeFlags.panelEligible)
    {
        policy.groupForward = params.alpha == 1 && params.beta == 0
            && params.groups && (params.fc >= 2 || (params.fc == 1 && params.kh >= 4 && params.kw >= 4)) && params.k / params.groups >= 4 && params.dh == 1 && params.dw == 1
            && (routeFlags.grouped || ((params.kh * params.kw >= 3 || (params.kh * params.kw == 2 && params.fc >= 16 && params.k >= 64)) && (params.kh != 3 || params.kw != 3 || (!params.ph && !params.pw))));
        policy.output = policy.groupForward;
    }
    return policy;
}

void makeAmdConvolutionCandidates(const ConvolutionParams& params, std::vector<uint32_t>& candidates)
{
    if (params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1)
    {
        candidates.erase(std::remove(candidates.begin(), candidates.end(), uint32_t(CONV_ALGO_FORWARD_STRIDE2)), candidates.end());
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 8 && params.kh == 11 && params.kw == 11
        && params.sh == 2 && params.sw == 2 && params.ph == 5 && params.pw == 5 && params.n == 1 && params.fc >= 16 && params.fc <= 32
        && params.k / params.groups >= 24 && params.k / params.groups <= 32 && uint64_t(params.oh) * params.ow >= 512
        && uint64_t(params.oh) * params.ow <= 1024)
    {
        const auto route = uint32_t(CONV_ALGO_FORWARD_PANEL);
        candidates.erase(std::remove(candidates.begin(), candidates.end(), route), candidates.end());
    }
}

ConvolutionFindPreference amdConvolutionFindPreference(const ConvolutionParams& params, ConvolutionOperation operation, DeviceVendor vendor)
{
    if (vendor != DeviceVendor::Amd || params.kh != 3 || params.kw != 3) { return {}; }
    // Keep small output tails on the precomputed route.
    if (operation == ConvolutionOperation::Forward && params.sh == 2 && params.sw == 2)
    {
        return { true, params.k >= 16 ? uint32_t(CONV_ALGO_FORWARD_LOCAL) : uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) };
    }
    if (operation == ConvolutionOperation::BackwardData && params.groups == 1
        && params.sh == 1 && params.sw == 1 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
        && params.c >= 32 && params.c <= 512 && params.k >= 32 && params.k <= 256
        && uint64_t(params.n) * params.h * params.w >= 16384)
    {
        return { true, uint32_t(CONV_ALGO_FORWARD_PANEL) };
    }
    return {};
}
}    // namespace vkdnn
