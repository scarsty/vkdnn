#pragma once
#include "convolution_candidates.h"
#include "convolution_execution.h"
#include <optional>
namespace vkdnn::convolution
{
// Empty means no route claimed this candidate. A returned status, including
// NotSupported from a committed route, belongs to the caller.
using DispatchResult = std::optional<vkdnnError_t>;

struct CandidateExecution
{
    ContextHandle context;
    vkdnnMemory_t x, w, y;
    const ConvolutionParams& params;
    const ConvolutionPlan& plan;
    const ConvolutionRoutes& routes;
    const ConvolutionRouteFlags& routeFlags;
    int implementation;
    bool scalarOutput, allowTuning;
    uint32_t splits = plan.partitionCount ? plan.partitionCount : plan.algorithm;

    vkdnnError_t run();
    vkdnnError_t chooseImplementation(int variants = 2, bool outputParityMatters = false, uint32_t inputFlags = 0);
    DispatchResult tryPanels(const ConvolutionPanelPolicy& panelPolicy);
    DispatchResult tryGroupedStride(const ConvolutionPatchPolicy& patch);
    DispatchResult tryImplicitPanels(const ConvolutionPatchPolicy& patch, const ConvolutionPanelPolicy& panelPolicy);
    DispatchResult tryPatchVectors(const ConvolutionPatchPolicy& patch, bool general);
    DispatchResult tryPointBatch(const ConvolutionPatchPolicy& patch);
    DispatchResult tryDataAndFive(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers, bool fullFive, bool sameFive, bool strideTwoFive);
    DispatchResult tryGradientTransforms(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers);
    DispatchResult tryPartialReduction(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers, bool fullFive, bool sameFive, bool strideTwoFive);
    DispatchResult tryWinograd(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers);
    DispatchResult tryForwardTiles(const ConvolutionPatchPolicy& patch, vkdnnMemory_t* buffers);
    vkdnnError_t fallback(vkdnnMemory_t* buffers);
};
}    //namespace vkdnn::convolution
