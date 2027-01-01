#include "activation_routes.h"
#include <algorithm>
namespace vkdnn
{
static constexpr uint32_t activationExtendedForwardSpirv32[] =
#include "activation_extended_forward_spv.inc"
    ;
static constexpr uint32_t activationExtendedForwardSpirv64[] =
#include "activation_extended_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedForwardSpirv[] = { activationExtendedForwardSpirv32, activationExtendedForwardSpirv64 };
static constexpr uint32_t activationExtendedBackwardSpirv32[] =
#include "activation_extended_backward_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardSpirv64[] =
#include "activation_extended_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardSpirv[] = { activationExtendedBackwardSpirv32, activationExtendedBackwardSpirv64 };
static constexpr uint32_t activationExtendedBackwardBfloat16Spirv32[] =
#include "activation_extended_backward_bf16_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardBfloat16Spirv64[] =
#include "activation_extended_backward_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardBfloat16Spirv[] = { activationExtendedBackwardBfloat16Spirv32, activationExtendedBackwardBfloat16Spirv64 };
static constexpr uint32_t activationExtendedBackwardPairSpirv32[] =
#include "activation_extended_backward_pair_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardPairSpirv64[] =
#include "activation_extended_backward_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardPairSpirv[] = { activationExtendedBackwardPairSpirv32, activationExtendedBackwardPairSpirv64 };
static constexpr uint32_t activationExtendedBackwardWideSpirv32[] =
#include "activation_extended_backward_wide_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardWideSpirv64[] =
#include "activation_extended_backward_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardWideSpirv[] = { activationExtendedBackwardWideSpirv32, activationExtendedBackwardWideSpirv64 };
static vkdnnError_t dispatchExtendedActivationBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ActivationBackwardParams& params, bool packed = false)
{
    struct Push
    {
        uint32_t count, xOffset, dyOffset, dxOffset, nan;
        float alpha, beta, coef;
    } push{ params.count / 4, params.xOffset / 4, params.dyOffset / 4, params.dxOffset / 4,
        params.nan == VKDNN_PROPAGATE_NAN ? 1u : 0u, params.alpha, params.beta, params.activationCoef };
    const auto& limits = device.limits;
    const uint32_t spec = params.mode;
    if (packed)
    {
        static constexpr uint32_t native32[] =
#include "activation_extended_backward_native_bf16_spv.inc"
            ;
        static constexpr uint32_t native64[] =
#include "activation_extended_backward_native_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary nativeCode[] = { native32, native64 };
        const auto [wide, native] = planBf16Gradient(device, params);
        if (wide)
        {
            push.count /= 2;
            push.xOffset /= 2;
            push.dyOffset /= 2;
            push.dxOffset /= 2;
        }
        const uint32_t groups = (push.count - 1) / 64 + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 3, native ? nativeCode : activationExtendedBackwardBfloat16Spirv, &push, sizeof(push), x, (groups - 1) / x + 1, spec, nullptr, uint32_t(wide));
    }
    const auto plan = planExtendedGradient(device, params.mode, push.count);
    const auto* code = plan.variant == ActivationVector::Wide ? activationExtendedBackwardWideSpirv :
        plan.variant == ActivationVector::Pair                ? activationExtendedBackwardPairSpirv :
                                                                activationExtendedBackwardSpirv;
    return dispatchBuffers(context, buffers, 3, code, &push, sizeof(push), plan.x, plan.y, spec);
}

vkdnnError_t dispatchActivationBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t x, vkdnnMemory_t y, vkdnnMemory_t dy, vkdnnMemory_t dx, const ActivationBackwardParams& params, bool packed)
{
    if (packed)
    {
        vkdnnMemory_t buffers[] = { x, dy, dx };
        auto derivative = params;
        if (params.mode == ACT_SIGMOID || params.mode == ACT_TANH)
        {
            buffers[0] = y;
            derivative.xOffset = params.yOffset;
        }
        return dispatchExtendedActivationBackward(context, device, buffers, derivative, true);
    }
    const auto gradient = classifyActivationGradient(device, params);
    if (gradient == ActivationGradient::Saved)
    {
        auto saved = params;
        saved.xOffset = params.yOffset;
        vkdnnMemory_t buffers[] = { y, dy, dx };
        return dispatchExtendedActivationBackward(context, device, buffers, saved);
    }
    if (gradient == ActivationGradient::Extended)
    {
        vkdnnMemory_t buffers[] = { x, dy, dx };
        return dispatchExtendedActivationBackward(context, device, buffers, params);
    }
    vkdnnMemory_t buffers[] = { x, y, dy, dx };
    uint32_t groups = (params.count - 1u) / 256u + 1u;
    uint32_t groupsX = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 4, backwardSpirv, &params, sizeof(params), groupsX, (groups - 1u) / groupsX + 1u,
        gradient == ActivationGradient::Adam ? BACKWARD_VECTOR_ADAM : BACKWARD_VECTOR_STANDARD);
}

static vkdnnError_t dispatchExtendedActivationForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    struct Push
    {
        uint32_t count, xOffset, yOffset, nan;
        float coef;
    } push{ params.count / 4, params.xOffset / 4, params.yOffset / 4,
        params.nan == VKDNN_PROPAGATE_NAN ? 1u : 0u, params.activationCoef };
    const auto plan = planExtendedForward(device, params);
    return dispatchBuffers(context, buffers, 2, activationExtendedForwardSpirv, &push, sizeof(push), plan.x, plan.y, plan.spec);
}

vkdnnError_t dispatchActivationBf16(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    static constexpr uint32_t code32[] =
#include "activation_unary_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "activation_unary_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    static constexpr uint32_t native32[] =
#include "activation_unary_native_bf16_spv.inc"
        ;
    static constexpr uint32_t native64[] =
#include "activation_unary_native_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary nativeCode[] = { native32, native64 };
    const auto [wide, native] = planBf16Activation(device, params);
    const uint32_t words = wide ? 4 : 2;
    struct Push
    {
        uint32_t count, src, dst, nan;
        float coef;
    } push{ params.count / (2 * words), params.xOffset / words, params.yOffset / words, params.nan, params.activationCoef };
    const uint32_t groups = (push.count - 1) / 128 + 1;
    const uint32_t gx = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 2, native ? nativeCode : code, &push, sizeof(push), gx, (groups - 1) / gx + 1, params.mode, nullptr, uint32_t(wide));
}
vkdnnError_t dispatchActivationForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    const auto activationPlan = classifyActivationRoutes(device, params);
    if (activationPlan.route == ActivationRoute::Vector)
    {
        static constexpr uint32_t unary32[] =
#include "activation_unary_vector_spv.inc"
            ;
        static constexpr uint32_t unary64[] =
#include "activation_unary_vector_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary unary[] = { unary32, unary64 };
        const uint32_t lanes = activationPlan.amdPair ? 2u : 4u;
        const uint32_t variant = params.mode;
        struct Push
        {
            uint32_t count, xOffset, yOffset, pair;
            float coef;
        } push{ params.count / lanes, params.xOffset / lanes, params.yOffset / lanes, activationPlan.amdPair ? 1u : 0u, params.activationCoef };
        const uint32_t groups = (push.count - 1) / 128 + 1;
        const uint32_t gx = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, unary, &push, sizeof(push), gx, (groups - 1) / gx + 1, variant);
    }
    if (activationPlan.route == ActivationRoute::SineStep)
    {
        static constexpr uint32_t sine32[] =
#include "activation_sine_step_spv.inc"
            ;
        static constexpr uint32_t sine64[] =
#include "activation_sine_step_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary sine[] = { sine32, sine64 };
        struct Push
        {
            uint32_t count, a, b;
            float alpha, beta;
        } push{ params.count, params.xOffset, params.yOffset, params.alpha, params.beta };
        const uint32_t blocks = (params.count - 1) / 64 + 1;
        const uint32_t gx = std::min(blocks, device.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, sine, &push, sizeof(push), gx, (blocks - 1) / gx + 1,
            activationPlan.sineMode);
    }
    if (activationPlan.route == ActivationRoute::Extended)
    {
        return dispatchExtendedActivationForward(context, device, buffers, params);
    }
    const uint32_t groups = (params.count - 1u) / 256u + 1u;
    const auto gx = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), gx, (groups - 1) / gx + 1);
}
}    //namespace vkdnn
