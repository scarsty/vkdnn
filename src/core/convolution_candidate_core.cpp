#include "convolution_candidate.h"
#include "pooling_routes.h"
#include "softmax_routes.h"
using namespace vkdnn;
namespace vkdnn::convolution
{
vkdnnError_t CandidateExecution::run()
{
    if (auto status = tryCommonDepthwiseRoutes(context, x, w, y, params, routes, routeFlags); status != vkdnnErrorNotSupported) { return status; }
    const bool narrowPlane = params.groups == 1 && params.fc <= 16 && params.k <= 16
        && uint64_t(params.n) * params.oh * params.ow >= 32768 && params.kh == params.kw && (params.kh <= 5 || ((params.h | params.w) & 1u));
    if (routes.vendor == DeviceVendor::Amd)
    {
        if (auto status = tryAmdSpatialRoutes(context, x, w, y, params, routes, routeFlags, narrowPlane)) { return *status; }
    }
    const auto panelPolicy = convolutionPanelPolicy(routes, routeFlags, narrowPlane);

    if (auto status = tryPanels(panelPolicy))
    {
        return *status;
    }
    if (routes.vendor == DeviceVendor::Amd)
    {
        if (auto status = tryAmdStrideRoutes(context, x, w, y, params, routes, routeFlags)) { return *status; }
    }
    // Keep DIRECT and GATHER independent from the transform candidate.
    if (routeFlags.grouped && params.alpha != 0 && ((routeFlags.forward && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)) || (routeFlags.backwardData && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        return wideImage(context, x, w, y, params, false);
    }
    // Grouped Winograd reads all channels but reduces only within each group.
    if (routeFlags.grouped && routeFlags.backwardFilter && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && params.alpha != 0)
    {
        return wideFilter(context, x, w, y, params, false);
    }
    const auto patch = convolutionPatchPolicy(routes, routeFlags);

    if (auto status = tryGroupedStride(patch))
    {
        return *status;
    }
    if (auto status = tryImplicitPanels(patch, panelPolicy))
    {
        return *status;
    }

    if (auto status = tryPointBatch(patch))
    {
        return *status;
    }
    vkdnnMemory_t buffers[] = { x, w, y };
    bool fullFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && routes.matchesSquare(5, 1, 4) && params.dh == 1 && params.dw == 1 && params.alpha != 0;
    bool sameFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && routes.matchesSquare(5, 1, 2) && params.dh == 1 && params.dw == 1 && params.alpha != 0;
    bool strideTwoFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && routes.matchesSquare(5, 2, 2) && params.dh == 1 && params.dw == 1 && params.alpha != 0;

    if (auto status = tryDataAndFive(patch, buffers, fullFive, sameFive, strideTwoFive))
    {
        return *status;
    }
    if (auto status = tryGradientTransforms(patch, buffers))
    {
        return *status;
    }
    if (auto status = tryPartialReduction(patch, buffers, fullFive, sameFive, strideTwoFive))
    {
        return *status;
    }
    if (auto status = tryWinograd(patch, buffers))
    {
        return *status;
    }
    if (auto status = tryForwardTiles(patch, buffers))
    {
        return *status;
    }
    return fallback(buffers);
}

vkdnnError_t CandidateExecution::chooseImplementation(int variants, bool outputParityMatters, uint32_t inputFlags)
{
    // Trial scratch starts at zero; preserve the caller's scalar/paired choice.
    const bool oddOutput = outputParityMatters && params.cOffset % 2 != 0;
    // Winograd filter transforms and reductions are independent of beta.
    // Share their measured implementation across overwrite and accumulation.
    const bool filterTransform = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD);
    const uint32_t flags = uint32_t(!filterTransform && params.beta != 0) | (uint32_t(oddOutput) << 1) | inputFlags;
    // Bound tuning work for large image batches; all variants retain three timed samples.
    const bool longReduction = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && uint64_t(params.n) * params.oh * params.ow >= 65536 && params.c >= 32 && params.k >= 32;
    const int repetitions = longReduction ? 2 : 32;
    // Find uses candidate 1 for DIRECT/GATHER. Reuse its measurements when
    // the caller executes the corresponding public algorithm.
    uint32_t route = params.nan;
    if (params.op == uint32_t(ConvolutionOperation::Forward) && route == CONV_ALGO_DIRECT) { route = CONV_ALGO_FORWARD_LOCAL; }
    const uint32_t measuredKind = params.op == uint32_t(ConvolutionOperation::Forward) ? MEASURED_CONVOLUTION_FORWARD : (params.op == uint32_t(ConvolutionOperation::BackwardData) ? MEASURED_CONVOLUTION_BACKWARD_DATA : MEASURED_CONVOLUTION_BACKWARD_FILTER);
    ConvolutionCandidates routes;
    for (uint32_t i = 0; i < variants; ++i) { routes.add(i); }
    return measuredConvolution(context, { measuredKind, params.n, params.c, params.h, params.w, params.k, route, splits, flags, params.ph, params.pw, params.kh, params.sh, params.sw, params.kw, params.dh, params.dw, params.groups, params.mode, uint32_t(variants) }, y, params.cOffset, size_t(params.count) * 4, params.beta != 0, routes, [&](const ConvolutionPlan& specialized, vkdnnMemory_t out, size_t offset)
        {
            auto p = params;
            p.cOffset = uint32_t(offset);
            const auto base = ConvolutionPlan{ route, splits };
            return convolutionCandidate(context, x, w, out, p, base, int(specialized.algorithm), oddOutput, allowTuning);
        },
        repetitions, allowTuning, allowTuning ? -1 : 1, true, allowTuning);
}

vkdnnError_t CandidateExecution::fallback(vkdnnMemory_t* buffers)
{
    uint32_t groups = (params.count + 63u) / 64u, groupsY = 1;
    bool pair3x3 = params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.ph <= 1 && params.pw <= 1;
    bool pair5x5 = routes.matchesSquare(5, 2, 2);
    bool firstTile = pair5x5 && params.c == 3;
    auto direct = params;
    if (params.op == uint32_t(ConvolutionOperation::Forward) && (pair3x3 || pair5x5)
        && params.dh == 1 && params.dw == 1 && params.groups == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.k % 2 == 0 && !firstTile && params.alpha != 0)
    {
        if (implementation < 0 && groups <= context->properties.limits.maxComputeWorkGroupCount[0]) { return chooseImplementation(); }
        direct.gamma = float(implementation != 0);
        if (implementation != 0) { groups = (params.count / 2 + 63u) / 64u; }
    }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && pair5x5 && params.c == 3 && params.groups == 1
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION)
    {
        auto tiled = params;
        tiled.op = uint32_t(CONV_OP_DW_COMPACT);
        uint32_t batches = params.count / (params.k * params.oh * params.ow);
        groups = batches * ((params.oh * params.ow + 31) / 32) * ((params.k + 31) / 32);
        if (groups <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (params.fc == 3 && params.oh % 4 == 0 && params.ow % 8 == 0 && params.h == 2 * params.oh && params.w == 2 * params.ow
                && context->properties.limits.maxComputeWorkGroupInvocations >= 64
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 64
                && context->properties.limits.maxComputeSharedMemorySize >= 3532)
            {
                if (implementation < 0 && params.alpha != 0) { return chooseImplementation(); }
                if (implementation != 0) { return dispatchBuffers(context, buffers, 3, convolutionFirstFwdSpirv,
                    &tiled, sizeof(tiled), groups, 1); }
            }
            return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled,
                sizeof(tiled), groups, 1);
        }
        groups = (params.count + 63u) / 64u;
        if (params.k % 2 == 0)
        {
            direct.gamma = 1;
            groups = (params.count / 2 + 63u) / 64u;
        }
    }
    if (params.op == CONV_OP_POOL) { return dispatchPoolingBackward(context, operatorDevice(context), buffers, params); }
    if ((params.op == uint32_t(ConvolutionOperation::BackwardFilter) || params.op == uint32_t(ConvolutionOperation::Bias)) && params.count <= 65535)
    {
        groups = params.count;
    }
    if (params.op == CONV_OP_SOFTMAX_BACKWARD) { return dispatchSoftmaxBackward(context, operatorDevice(context), buffers, params); }
    return dispatchBuffers(context, buffers, 3, convolutionSpirv, &direct, sizeof(direct), groups, groupsY);
}

}    //namespace vkdnn::convolution
vkdnnError_t convolutionCandidateCore(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionPlan& plan, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, int implementation, bool scalarOutput, bool allowTuning)
{
    return vkdnn::convolution::CandidateExecution{ context, x, w, y, params, plan, routes, routeFlags, implementation, scalarOutput, allowTuning }.run();
}
