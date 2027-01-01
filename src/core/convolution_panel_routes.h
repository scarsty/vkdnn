#pragma once
#include "context_internal.h"
#include <optional>
namespace vkdnn
{
struct PointFilterPlan
{
    uint32_t block, parts, gx, gy, mergeX, mergeY;
    uint64_t bytes;
};
struct StrideFilterPlan
{
    uint32_t parts, limit;
    uint64_t partialGroups, finalGroups;
    size_t bytes;
    bool point, vectorTile, useChannelVector;
};
struct ProjectionGrid
{
    uint32_t pitch, x, y, variant;
};
struct ProjectionPlan
{
    uint32_t batch;
    uint64_t bytes;
    ProjectionGrid full, tail;
};
struct PaddedPanelPlan
{
    uint32_t width, filters, rows, cols, slices, pitch;
    uint64_t tokens, matrix, panelSize, bytes;
    bool grouped, wideGradient, projectDx, projectFold;
};
bool pointBatchResources(ContextHandle context);
std::optional<PointFilterPlan> planPointFilter(ContextHandle context, const ConvolutionParams& p);
std::optional<StrideFilterPlan> planStrideFilter(ContextHandle context, const ConvolutionParams& p);
std::optional<ProjectionPlan> planProjection(ContextHandle context, const ConvolutionParams& p);
std::optional<PaddedPanelPlan> planPaddedPanel(ContextHandle context, const ConvolutionParams& p, bool fold);
}    //namespace vkdnn
