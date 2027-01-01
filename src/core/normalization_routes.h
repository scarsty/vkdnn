#pragma once
#include "context_internal.h"
namespace vkdnn
{
inline constexpr uint32_t rmsBackwardDxBindings = 5;
struct RmsPlan
{
    uint32_t groups, mode;
};
struct LayerPlan
{
    uint32_t groups = 0, lanes = 0, compact = 0, warp = 0;
    uint32_t stripRows = 0, stripParts = 0, parts = 0, dxLanes = 0;
    size_t stripBytes = 0, bytes = 0;
};
struct Bf16LayerPlan
{
    uint32_t x = 0, y = 0, parts = 0;
    size_t bytes = 0;
};
RmsPlan planRms(ContextHandle context, const RmsParams& p, uint32_t count);
LayerPlan planLayerRows(ContextHandle context, const LayerRowsParams& p);
Bf16LayerPlan planBf16LayerRows(ContextHandle context, const LayerRowsParams& p);
}    //namespace vkdnn
