#include "activation_routes.h"
#include <algorithm>
namespace vkdnn
{
ActivationRoutePlan classifyActivationRoutes(const OperatorDevice& device, const ComputeParams& params)
{
    const auto vendor = device.vendor;
    const bool amdPair = vendor == DeviceVendor::Amd
        && (params.mode == VKDNN_ACTIVATION_ABS || params.mode == VKDNN_ACTIVATION_HARDSIGMOID
            || params.mode == VKDNN_ACTIVATION_TANH || params.mode == VKDNN_ACTIVATION_SIGMOID
            || params.mode == VKDNN_ACTIVATION_HARDSWISH);
    const bool aligned = ((params.count | params.xOffset | params.yOffset) & 3u) == 0;
    const auto& limits = device.limits;
    if (params.op == COMPUTE_ACTIVATION_FORWARD && (vendor == DeviceVendor::Amd || vendor == DeviceVendor::Nvidia)
        && device.preserveFloat32
        && (amdPair || (params.mode >= VKDNN_ACTIVATION_LEAKY_RELU && params.mode <= VKDNN_ACTIVATION_SIN_PLUS)
            || (params.mode >= VKDNN_ACTIVATION_ZIGZAG && params.mode <= VKDNN_ACTIVATION_SOFTPLUS))
        && params.alpha == 1 && params.beta == 0 && aligned && limits.maxComputeWorkGroupSize[0] >= 128
        && limits.maxComputeWorkGroupInvocations >= 128)
    {
        return { ActivationRoute::Vector, amdPair };
    }
    if (params.op == COMPUTE_ACTIVATION_FORWARD && params.mode == VKDNN_ACTIVATION_SIN_STEP && params.alpha != 0
        && (vendor == DeviceVendor::Amd || vendor == DeviceVendor::Nvidia) && device.preserveFloat32)
    {
        return { ActivationRoute::SineStep, false, vendor == DeviceVendor::Nvidia ? SINE_REDUCTION_QUADRANT : SINE_REDUCTION_POLYNOMIAL };
    }
    const bool extendedMode = params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_RELU
        || params.mode == VKDNN_ACTIVATION_CLIPPED_RELU || params.mode == VKDNN_ACTIVATION_ELU
        || params.mode == VKDNN_ACTIVATION_SILU || params.mode == VKDNN_ACTIVATION_HARDSWISH
        || params.mode == VKDNN_ACTIVATION_HARDSIGMOID || params.mode == VKDNN_ACTIVATION_GELU_ERF;
    if (params.op == COMPUTE_ACTIVATION_FORWARD && extendedMode && limits.maxComputeWorkGroupSize[0] >= 256
        && limits.maxComputeWorkGroupInvocations >= 256 && params.alpha == 1 && params.beta == 0 && aligned)
    {
        return { ActivationRoute::Extended, false };
    }
    return {};
}
static bool useExtendedActivationVectors(uint32_t mode, uint32_t count, uint32_t offsets, float alpha)
{
    return (mode == VKDNN_ACTIVATION_RELU || mode == VKDNN_ACTIVATION_CLIPPED_RELU || mode == VKDNN_ACTIVATION_ELU
               || (mode >= VKDNN_ACTIVATION_LEAKY_RELU && mode <= VKDNN_ACTIVATION_GELU_ERF))
        && ((count | offsets) & 3u) == 0 && alpha != 0;
}

ActivationGradient classifyActivationGradient(const OperatorDevice& device, const ActivationBackwardParams& params)
{
    // Sigmoid and tanh differentiate the saved, unscaled forward output.
    if ((params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_TANH)
        && (device.vendor == DeviceVendor::Amd)
        && params.alpha == 1 && params.beta == 0
        && ((params.count | params.yOffset | params.dyOffset | params.dxOffset) & 3u) == 0)
    {
        return ActivationGradient::Saved;
    }
    if (useExtendedActivationVectors(params.mode, params.count, params.xOffset | params.dyOffset | params.dxOffset, params.alpha))
    {
        return ActivationGradient::Extended;
    }
    const bool vectorAdam = params.mode == ACT_BACKWARD_ADAM && (device.vendor == DeviceVendor::Amd)
        && ((params.count | params.xOffset | params.yOffset | params.dyOffset | params.dxOffset) & 3u) == 0;

    return vectorAdam ? ActivationGradient::Adam : ActivationGradient::Standard;
}
Bf16ActivationPlan planBf16Gradient(const OperatorDevice& device, const ActivationBackwardParams& params)
{
    const uint32_t values = (params.count | params.xOffset | params.dyOffset | params.dxOffset) / 4;
    const bool wide = (values & 1u) == 0 && device.vendor == DeviceVendor::Nvidia;
    return { wide, wide && device.bf16CooperativeSupported };
}
Bf16ActivationPlan planBf16Activation(const OperatorDevice& device, const ComputeParams& params)
{
    // runtimeCompute counts offsets in 32-bit words, with two BF16 values per word.
    const bool wide = device.vendor == DeviceVendor::Nvidia && (params.count & 7u) == 0 && ((params.xOffset | params.yOffset) & 3u) == 0;
    const bool native = wide && device.bf16CooperativeSupported && params.mode != ACT_SIGMOID && params.mode != ACT_SIN && params.mode != ACT_COS && params.mode != ACT_SIN_PLUS;

    return { wide, native };
}
ActivationGrid planExtendedForward(const OperatorDevice& device, const ComputeParams& params)
{
    const auto count = params.count / 4;
    uint32_t vectorsPerGroup = 256;

    if (count >= 2097152 && params.mode == VKDNN_ACTIVATION_RELU) { vectorsPerGroup = 2048; }
    uint32_t groups = (count - 1u) / vectorsPerGroup + 1u;
    uint32_t groupsX = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
    uint32_t groupsY = (groups - 1u) / groupsX + 1u;
    uint32_t spec = ACT_FORWARD_ELU;
    if (params.mode == VKDNN_ACTIVATION_CLIPPED_RELU) { spec = ACT_FORWARD_CLIPPED_RELU; }
    if (params.mode == VKDNN_ACTIVATION_SIGMOID) { spec = ACT_FORWARD_SIGMOID; }
    if (params.mode == VKDNN_ACTIVATION_RELU) { spec = ACT_FORWARD_RELU; }
    if (params.mode == VKDNN_ACTIVATION_SILU) { spec = ACT_FORWARD_SILU; }
    if (params.mode == VKDNN_ACTIVATION_HARDSWISH) { spec = ACT_FORWARD_HARDSWISH; }
    if (params.mode == VKDNN_ACTIVATION_HARDSIGMOID) { spec = ACT_FORWARD_HARDSIGMOID; }
    if (params.mode == VKDNN_ACTIVATION_GELU_ERF) { spec = ACT_FORWARD_GELU_ERF; }
    if (vectorsPerGroup == 2048)
    {
        spec = ACT_FORWARD_RELU_WIDE;
        // Omit bounds checks only when the dispatch covers full strips without grid padding.
        if (params.mode == VKDNN_ACTIVATION_RELU && (device.vendor == DeviceVendor::Nvidia)
            && count % vectorsPerGroup == 0 && groupsY == 1) { spec = ACT_FORWARD_RELU_WIDE_FULL; }
    }

    return { groupsX, groupsY, spec };
}
ActivationGradientPlan planExtendedGradient(const OperatorDevice& device, uint32_t mode, uint32_t count)
{
    const auto& limits = device.limits;
    const bool largeGroup = mode == VKDNN_ACTIVATION_ELU || mode == VKDNN_ACTIVATION_CLIPPED_RELU || mode == VKDNN_ACTIVATION_RELU || mode == VKDNN_ACTIVATION_SILU || mode == VKDNN_ACTIVATION_HARDSWISH;
    constexpr uint32_t wideLanes = 512;
    uint32_t wideGroups = (count - 1u) / wideLanes + 1u;
    const bool savedOutput = mode == VKDNN_ACTIVATION_SIGMOID || mode == VKDNN_ACTIVATION_TANH;
    if ((largeGroup || savedOutput) && wideGroups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= wideLanes && limits.maxComputeWorkGroupSize[0] >= wideLanes)
    {
        return { ActivationVector::Wide, wideGroups, 1 };
    }
    constexpr uint32_t pairLanes = 128;
    constexpr uint32_t vectorsPerGroup = 2 * pairLanes;
    uint32_t pairGroups = (count - 1u) / vectorsPerGroup + 1u;
    if (largeGroup && pairGroups <= limits.maxComputeWorkGroupCount[0]
        && limits.maxComputeWorkGroupInvocations >= pairLanes && limits.maxComputeWorkGroupSize[0] >= pairLanes)
    {
        return { ActivationVector::Pair, pairGroups, 1 };
    }
    uint32_t groups = (count - 1u) / 64u + 1u;
    uint32_t groupsX = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    uint32_t groupsY = (groups - 1u) / groupsX + 1u;
    return { ActivationVector::Base, groupsX, groupsY };
}
}    //namespace vkdnn
