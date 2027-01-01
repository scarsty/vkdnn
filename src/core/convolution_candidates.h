#pragma once
#include "convolution_routes.h"
namespace vkdnn
{
struct ConvolutionPatchPolicy
{
    bool strideMatrix = false, wideFilterPair = false, rgb = false, rgbStride = false;
    bool splitPlane = false, shortRows = false, accumulatePoint = false, widePoint = false;
    bool gather = false, pointPlane = false, vertical = false, groupedStrideInput = false;
    uint32_t splitTarget = 0;
    bool widePointBatch = false, channelSlices = false, groupedDx = false;
    bool transformShared = false, transformProduct = false, componentPanel = false;
    bool vectorFilter = false, rgbFilter = false, rgbReduction = false;
    bool narrowPadded = false, narrowSplit = false, allowF43 = true, localWeights = false;
    bool wideBlock = false;
};
ConvolutionPatchPolicy amdPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags);
ConvolutionPatchPolicy nvidiaPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags);
ConvolutionPatchPolicy convolutionPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags);

struct ConvolutionPanelPolicy
{
    bool projectInput = false, groupInput = false;
    bool filterGradient = false, spatialTile = false, pointInput = false;
    bool filter = false, filterTail = false, denseFilter = false;
    bool output = false, groupForward = false;
};
ConvolutionPanelPolicy amdConvolutionPanels(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, bool narrowPlane);
ConvolutionPanelPolicy convolutionPanelPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags, bool narrowPlane);

struct ConvolutionEligibility
{
    DeviceVendor vendor;
    bool wideFilter, wideImage, pointPanel, pointBatch;
};
std::vector<uint32_t> makeConvolutionCandidates(const ConvolutionParams& params, const ConvolutionEligibility& eligible, bool winogradBackward, bool fastFind);
void makeAmdConvolutionCandidates(const ConvolutionParams& params, std::vector<uint32_t>& candidates);
void makeNvidiaConvolutionCandidates(const ConvolutionParams& params, std::vector<uint32_t>& candidates);
}    // namespace vkdnn
