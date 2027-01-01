#include "convolution_candidates.h"

namespace vkdnn
{
ConvolutionPatchPolicy convolutionPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    ConvolutionPatchPolicy policy;
    if (routes.vendor == DeviceVendor::Amd) { policy = amdPatchPolicy(routes, routeFlags); }
    else if (routes.vendor == DeviceVendor::Nvidia) { policy = nvidiaPatchPolicy(routes, routeFlags); }
    else
    {
        policy.wideFilterPair = routes.p.fc <= 8;
        return policy;
    }
    policy.channelSlices = routes.preserveFloat32 && routes.p.k >= 32 && routes.p.k <= 128 && routes.workgroup(0);
    return policy;
}

ConvolutionPanelPolicy convolutionPanelPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, bool narrowPlane)
{
    if (routes.vendor == DeviceVendor::Amd) { return amdConvolutionPanels(routes, routeFlags, narrowPlane); }
    ConvolutionPanelPolicy policy;
    if (routes.vendor == DeviceVendor::Nvidia && routeFlags.panelEligible)
    {
        policy.filterGradient = policy.filter = routeFlags.backwardFilter;
        policy.pointInput = routeFlags.backwardData;
        policy.spatialTile = policy.output = routeFlags.forward || routeFlags.backwardData;
    }
    return policy;
}

static void appendForwardConvolutionCandidates(const ConvolutionParams& params, std::vector<uint32_t>& candidates)
{
    candidates = { uint32_t(CONV_ALGO_DIRECT) };
    if (params.groups != 1 || params.mode != VKDNN_CROSS_CORRELATION || params.dh != 1 || params.dw != 1) { return; }
    candidates.push_back(uint32_t(CONV_ALGO_FORWARD_LOCAL));
    candidates.push_back(uint32_t(CONV_ALGO_FORWARD_STRIDE2));
    candidates.push_back(uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH));
    if (vkdnn::phaseWinogradGeometry(params)) { candidates.push_back(uint32_t(CONV_ALGO_FORWARD_WINOGRAD)); }
    if (params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1)
    {
        candidates.push_back(uint32_t(CONV_ALGO_FORWARD_WINOGRAD));
        candidates.push_back(uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE));
    }
}

static void appendBackwardConvolutionCandidates(const ConvolutionParams& params, bool winogradBackward, std::vector<uint32_t>& candidates)
{
    if (winogradBackward && (params.ph == 2 || params.pw == 2))
    {
        candidates.push_back(params.op == uint32_t(ConvolutionOperation::BackwardData) ? uint32_t(CONV_ALGO_FORWARD_PANEL) : uint32_t(CONV_ALGO_WINOGRAD));
    }
    else if (winogradBackward && params.op == uint32_t(ConvolutionOperation::BackwardData))
    {
        candidates = { uint32_t(CONV_ALGO_DIRECT), uint32_t(CONV_ALGO_DX_SPLIT2), uint32_t(CONV_ALGO_DX_SPLIT3), uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE),
            uint32_t(CONV_ALGO_FORWARD_PANEL) };
    }
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.groups == 1)
    {
        if (params.op == uint32_t(ConvolutionOperation::BackwardData))
        {
            candidates.push_back(uint32_t(CONV_ALGO_DX_GATHER));
            candidates.push_back(uint32_t(CONV_ALGO_DX_PACKED));
        }
        else
        {
            candidates.push_back(uint32_t(CONV_ALGO_DW_DIRECT));
            candidates.push_back(uint32_t(CONV_ALGO_DW_WIDE));
            candidates.push_back(uint32_t(CONV_ALGO_DW_SLIM));
            if (params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0)
            {
                candidates.push_back(CONV_ALGO_POINT_DW_SUBGROUP);
            }
        }
    }
}

std::vector<uint32_t> makeConvolutionCandidates(const ConvolutionParams& params, const ConvolutionEligibility& eligible, bool winogradBackward, bool fastFind)
{
    // Common fallback routes. Direction-specific sections below only append
    // candidates that are valid for the current operation.
    std::vector<uint32_t> candidates{ CONV_ALGO_DIRECT, CONV_ALGO_DW_SPLIT8, CONV_ALGO_DW_SPLIT32, CONV_ALGO_DW_SPLIT64 };
    if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { candidates = { uint32_t(CONV_ALGO_DIRECT) }; }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1)
    {
        if (eligible.wideFilter) { candidates.push_back(uint32_t(CONV_ALGO_WINOGRAD)); }
    }

    // Backward-data and backward-filter routes for dense convolutions.
    appendBackwardConvolutionCandidates(params, winogradBackward, candidates);

    // Forward routes are kept in their own block so vendor-specific exclusions
    // cannot affect the backward directions.
    if (params.op == uint32_t(ConvolutionOperation::Forward)) { appendForwardConvolutionCandidates(params, candidates); }

    // Append shared grouped and pointwise candidates before backend adjustments.
    if (params.op < uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1
        && eligible.wideImage)
    {
        candidates.push_back(params.op == uint32_t(ConvolutionOperation::Forward) ? uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) : uint32_t(CONV_ALGO_FORWARD_PANEL));
    }
    if (eligible.pointPanel) { candidates.push_back(CONV_ALGO_POINT_PANEL); }
    if (eligible.pointBatch) { candidates.push_back(CONV_ALGO_POINT_BATCH); }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0
        && params.pw == 0 && params.groups == 1)
    {
        candidates.push_back(CONV_ALGO_POINT_BATCH_FILTER);
    }

    // Specialized filter-gradient kernels.
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2 && params.dh == 1
        && params.dw == 1 && params.ph == 2 && params.pw == 2 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION)
    {
        candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_TAP));
        candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32));
        candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64));
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.dh == 1
        && params.dw == 1 && params.ph <= 1 && params.pw <= 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.h >= 3 && params.w >= 3
        && params.oh == params.h + 2 * params.ph - 2 && params.ow == params.w + 2 * params.pw - 2)
    {
        candidates.push_back(uint32_t(CONV_ALGO_DW_TILED));
        candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP32));
        candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP8));
        candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP64));
        candidates.push_back(uint32_t(CONV_ALGO_DW_MATRIX_TILE32));
        candidates.push_back(uint32_t(CONV_ALGO_DW_MATRIX_TILE64));
        candidates.push_back(uint32_t(CONV_ALGO_WINOGRAD));
        if (!fastFind) { candidates.push_back(uint32_t(CONV_ALGO_DIRECT_FALLBACK)); }
    }

    // FFT is intentionally restricted to explicit, non-fast searches.
    if (!fastFind && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1)
    {
        candidates.push_back(uint32_t(CONV_ALGO_FFT));
        // Tiled FFT computes a transform pair per image tile and channel pair.
        // Limit the cost of a single search dispatch. Explicit FFT remains
        // available.
        const uint64_t imageTiles = uint64_t(params.n) * ((params.oh + 7) / 8) * ((params.ow + 7) / 8);
        constexpr uint64_t transformPairBudget = 1ull << 22;
        if (params.op != uint32_t(ConvolutionOperation::BackwardFilter) || imageTiles <= transformPairBudget / params.c / params.k)
        {
            candidates.push_back(uint32_t(CONV_ALGO_FUSED_TRANSFORM));
        }
    }
    switch (eligible.vendor)
    {
    case DeviceVendor::Amd: makeAmdConvolutionCandidates(params, candidates); break;
    case DeviceVendor::Nvidia: makeNvidiaConvolutionCandidates(params, candidates); break;
    default: break;
    }
    return candidates;
}
}    // namespace vkdnn
