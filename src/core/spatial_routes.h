#pragma once
#include "context_internal.h"
#include <optional>
namespace vkdnn
{
struct SpatialGrid
{
    uint32_t x, y, route;
    vkdnnError_t status = vkdnnSuccess;
    bool reflectRows = false;
};

struct SpatialLossPlan
{
    uint32_t groups, mode, finish;
    bool gradient;
};
SpatialGrid planConcatMany(ContextHandle context, const SpatialParams& p);
std::optional<SpatialLossPlan> planSpatialLoss(ContextHandle context, const SpatialParams& p, bool bf16);
SpatialGrid planSpatialGrid(ContextHandle context, const SpatialParams& p);
}    //namespace vkdnn
