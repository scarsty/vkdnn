#pragma once
#include "compute_internal.h"
#include "operator_dispatch.h"

namespace vkdnn
{
enum class ComputeVendorRoute
{
    None,
    AmdPermuteChannel,
    AmdPermuteTile,
    NvidiaBlockPair,
    NvidiaPowerAligned,
    AmdElementwiseBroadcast,
};
struct ComputeVendorPlan
{
    ComputeVendorRoute route = ComputeVendorRoute::None;
    uint32_t width = 0, height = 0, groups = 0, groupsY = 0, mode = 0;
};
ComputeVendorPlan classifyComputeVendorRoute(const OperatorDevice& device, const ComputeParams& params);
}    //namespace vkdnn
