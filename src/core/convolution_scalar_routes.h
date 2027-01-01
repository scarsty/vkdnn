#pragma once
#include "convolution_routes.h"
#include <optional>

namespace vkdnn
{
struct ScalarStripPlan
{
    uint32_t panels, rows, slices;
    uint64_t bytes;
};
struct ScalarPanelPlan
{
    ConvolutionParams stage;
    uint32_t groupsY, parts, chunks;
    bool spatial, sampled, packImages, narrow, splitPatch;
    bool groupedPanel, planeTile, singlePlane, groupPlane, crossImage;
};
std::optional<ScalarStripPlan> planNvidiaGroupStrip(const ConvolutionRoutes& routes);
std::optional<ScalarPanelPlan> planScalarPanel(const ConvolutionRoutes& routes, bool general, bool batchPanel);
}    //namespace vkdnn
