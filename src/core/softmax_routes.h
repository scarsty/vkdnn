#pragma once
#include "operator_dispatch.h"
namespace vkdnn
{
inline constexpr uint32_t softmaxLanes = 32, softmaxRowsPerGroup = 8, softmaxVectorWidth = 4, softmaxRegistersPerLane = 8;

enum class SoftmaxKernel
{
    Direct,
    Channel,
    Strips,
    LongRow,
    Subgroup
};
struct SoftmaxPlan
{
    SoftmaxKernel kernel;
    uint32_t rows, width, spatial, gx, gy, spec = 0, packing = 1;
};
SoftmaxPlan planSoftmaxForward(const OperatorDevice&, const ComputeParams&);
SoftmaxPlan planSoftmaxBackward(const OperatorDevice&, const ConvolutionParams&);
struct SoftmaxBf16Plan
{
    uint32_t width, stride, rows, gx, gy;
    bool paired;
};
SoftmaxBf16Plan planSoftmaxBf16(uint32_t limit, const ConvolutionParams& p);

vkdnnError_t dispatchSoftmaxForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params);
vkdnnError_t dispatchSoftmaxBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ConvolutionParams& params);
vkdnnError_t dispatchSoftmaxBf16(ContextHandle context, uint32_t limit, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool backward);
}    //namespace vkdnn
