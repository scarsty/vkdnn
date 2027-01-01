#pragma once
#include "operator_dispatch.h"
namespace vkdnn
{

enum class PoolKernel
{
    Direct,
    ReversePair,
    MaxOverlap,
    Pair,
    Window,
    Single,
    PlaneReduce,
    Wide,
    GradientPlane,
    GradientTile
};
struct PoolPlan
{
    PoolKernel kernel;
    uint32_t gx, gy, spec, bytes = 0;
    uint32_t push[11] = {};
};
PoolPlan planPoolingForward(const OperatorDevice&, const ComputeParams&);
PoolPlan planPoolingBackward(const OperatorDevice&, const ConvolutionParams&);
struct PoolBf16Plan
{
    uint32_t jobs, gx, gy;
    bool pairs, plane, averagePair;
};
PoolBf16Plan planPoolingBf16(uint32_t limit, const ConvolutionParams& p, bool backward, DeviceVendor vendor);

vkdnnError_t dispatchPoolingForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params);
vkdnnError_t dispatchPoolingBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ConvolutionParams& params);
vkdnnError_t dispatchPoolingBf16(ContextHandle context, uint32_t limit, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool backward);
}    //namespace vkdnn
