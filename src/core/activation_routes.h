#pragma once
#include "operator_dispatch.h"

namespace vkdnn
{
enum class ActivationRoute : uint8_t
{
    Fallback,
    Vector,
    SineStep,
    Extended
};
struct ActivationRoutePlan
{
    ActivationRoute route = ActivationRoute::Fallback;
    bool amdPair = false;
    uint32_t sineMode = 0;
};
enum class ActivationGradient
{
    Standard,
    Adam,
    Extended,
    Saved
};
enum class ActivationVector
{
    Base,
    Pair,
    Wide
};
struct ActivationGrid
{
    uint32_t x, y, spec;
};
struct Bf16ActivationPlan
{
    bool wide, native;
};
struct ActivationGradientPlan
{
    ActivationVector variant;
    uint32_t x, y;
};
ActivationGradient classifyActivationGradient(const OperatorDevice& device, const ActivationBackwardParams& params);
ActivationGradientPlan planExtendedGradient(const OperatorDevice& device, uint32_t mode, uint32_t count);
ActivationGrid planExtendedForward(const OperatorDevice& device, const ComputeParams& params);
Bf16ActivationPlan planBf16Activation(const OperatorDevice& device, const ComputeParams& params);
Bf16ActivationPlan planBf16Gradient(const OperatorDevice& device, const ActivationBackwardParams& params);
ActivationRoutePlan classifyActivationRoutes(const OperatorDevice& device, const ComputeParams& params);
vkdnnError_t dispatchActivationBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t x, vkdnnMemory_t y, vkdnnMemory_t dy, vkdnnMemory_t dx, const ActivationBackwardParams& params, bool packed);
vkdnnError_t dispatchActivationBf16(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params);
vkdnnError_t dispatchActivationForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params);
}    //namespace vkdnn
