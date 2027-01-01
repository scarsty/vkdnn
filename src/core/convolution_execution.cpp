#include "convolution_execution.h"
#include "convolution_candidates.h"
#include "gemm_dispatch.h"
#include "pooling_routes.h"
#include "softmax_routes.h"
#include <cmath>
#include <limits>
using namespace vkdnn;

vkdnnError_t convolutionCandidate(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, const ConvolutionPlan& plan, int implementation,
    bool scalarOutput, bool allowTuning)
{
    const ConvolutionRoutes routes{ params, context->properties.limits, context->preserveFloat32,
        deviceVendorFromId(context->properties.vendorID) };
    const auto routeFlags = routes.classify();
    if (routes.vendor == DeviceVendor::Amd)
    {
        auto status = tryAmdSpecialConvolutionRoutes(context, x, w, y, params, routes, routeFlags);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.vendor == DeviceVendor::Nvidia)
    {
        auto status = tryNvidiaSpecialConvolutionRoutes(context, x, w, y, params, routes, routeFlags);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    return convolutionCandidateCore(context, x, w, y, params, plan, routes, routeFlags, implementation, scalarOutput, allowTuning);
}

vkdnnError_t convolutionCandidate(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t route, int implementation,
    bool scalarOutput, bool allowTuning)
{
    uint32_t partitions = 1;
    if (params.op == uint32_t(ConvolutionOperation::Bias)) { partitions = route; }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { partitions = filterPartitions(route); }
    const ConvolutionPlan plan{ route, partitions };
    return convolutionCandidate(context, x, w, y, params, plan, implementation, scalarOutput, allowTuning);
}
