#include "context_internal.h"
#include "softmax_routes.h"
#include <algorithm>
namespace vkdnn
{
static constexpr uint32_t softmaxLongRowSpirv32[] =
#include "softmax_long_row_spv.inc"
    ;
static constexpr uint32_t softmaxLongRowSpirv64[] =
#include "softmax_long_row_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxLongRowSpirv[] = { softmaxLongRowSpirv32, softmaxLongRowSpirv64 };
static constexpr uint32_t softmaxForwardSpirv32[] =
#include "softmax_subgroup_forward_spv.inc"
    ;
static constexpr uint32_t softmaxForwardSpirv64[] =
#include "softmax_subgroup_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxForwardSpirv[] = { softmaxForwardSpirv32, softmaxForwardSpirv64 };
static constexpr uint32_t softmaxBackwardSpirv32[] =
#include "softmax_subgroup_backward_spv.inc"
    ;
static constexpr uint32_t softmaxBackwardSpirv64[] =
#include "softmax_subgroup_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxBackwardSpirv[] = { softmaxBackwardSpirv32, softmaxBackwardSpirv64 };

static constexpr uint32_t scalarSoftmaxForwardSpirv32[] =
#include "softmax_scalar_forward_spv.inc"
    ;
static constexpr uint32_t scalarSoftmaxForwardSpirv64[] =
#include "softmax_scalar_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary scalarSoftmaxForwardSpirv[] = { scalarSoftmaxForwardSpirv32, scalarSoftmaxForwardSpirv64 };
static constexpr uint32_t scalarSoftmaxBackwardSpirv32[] =
#include "softmax_scalar_backward_spv.inc"
    ;
static constexpr uint32_t scalarSoftmaxBackwardSpirv64[] =
#include "softmax_scalar_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary scalarSoftmaxBackwardSpirv[] = { scalarSoftmaxBackwardSpirv32, scalarSoftmaxBackwardSpirv64 };

static vkdnnError_t dispatchSoftmaxRows(ContextHandle context, vkdnnMemory_t* buffers, const SoftmaxPlan& plan, bool backward, uint32_t a, uint32_t b, uint32_t c, float alpha, float beta)
{
    const auto [kernel, rows, width, spatial, groupsX, groupsY, spec, packing] = plan;
    vkdnnMemory_t forwardIo[] = { buffers[0], buffers[0], buffers[1] };
    auto io = backward ? buffers : forwardIo;
    if (kernel == SoftmaxKernel::LongRow)
    {
        uint32_t push[] = { width, a, b, c, uint32_t(backward) };
        return dispatchBuffers(context, io, 3, softmaxLongRowSpirv, push, sizeof(push), groupsX, groupsY);
    }
    if (kernel == SoftmaxKernel::Strips)
    {
        static constexpr uint32_t strips32[] =
#include "softmax_strips_spv.inc"
            ;
        static constexpr uint32_t strips64[] =
#include "softmax_strips_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary strips[] = { strips32, strips64 };
        struct Push
        {
            uint32_t rows, spatial, a, b, c;
            float alpha, beta;
        } push{ rows, spatial, a, b, c, alpha, beta };

        return dispatchBuffers(context, io, 3, strips, &push, sizeof(push), groupsX, groupsY, spec);
    }
    struct Push
    {
        uint32_t rows, inputOffset, gradientOffset, outputOffset;
        float alpha, beta;
    } push{ rows, a / packing, b / packing, c / packing, alpha, beta };
    if (packing == 1)
    {
        if (backward)
        {
            return dispatchBuffers(context, buffers, 3, scalarSoftmaxBackwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
        }
        return dispatchBuffers(context, buffers, 2, scalarSoftmaxForwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
    }
    if (backward)
    {
        return dispatchBuffers(context, buffers, 3, softmaxBackwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
    }
    return dispatchBuffers(context, buffers, 2, softmaxForwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
}

vkdnnError_t dispatchSoftmaxForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    const auto plan = planSoftmaxForward(device, params);
    if (plan.kernel == SoftmaxKernel::Channel || plan.kernel == SoftmaxKernel::Direct)
    {
        auto p = params;
        if (plan.kernel == SoftmaxKernel::Channel)
        {
            p.op = params.op == COMPUTE_SOFTMAX_FORWARD ? COMPUTE_SOFTMAX_CHANNEL_FORWARD : COMPUTE_SOFTMAX_CHANNEL_LOG;
        }
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), plan.gx, plan.gy);
    }
    return dispatchSoftmaxRows(context, buffers, plan, false, params.xOffset, 0, params.yOffset, params.alpha, params.beta);
}
vkdnnError_t dispatchSoftmaxBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ConvolutionParams& params)
{
    const auto plan = planSoftmaxBackward(device, params);
    if (plan.kernel == SoftmaxKernel::Direct)
    {
        return dispatchBuffers(context, buffers, 3, convolutionSpirv, &params, sizeof(params), plan.gx, plan.gy);
    }
    return dispatchSoftmaxRows(context, buffers, plan, true, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta);
}
vkdnnError_t dispatchSoftmaxBf16(ContextHandle context, uint32_t limit, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool backward)
{
    const auto [width, stride, rows, gx, gy, paired] = planSoftmaxBf16(limit, p);
    if (!width)
    {
        return vkdnnErrorNotSupported;
    }
    static constexpr uint32_t bf32[] =
#include "softmax_rows_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "softmax_rows_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

    const bool rowsForward = context->isNvidiaVendor() && !backward && paired
        && width >= 16 && width < 64 && rows > 4096 && rows <= 8192 && rows % 4 == 0 && gy == 1;
    const uint32_t groups = rowsForward && width <= 32 ? (gx + 1) / 2 : gx;
    uint32_t push[] = { rows, p.aOffset, p.bOffset, p.cOffset, uint32_t(paired) };
    return dispatchBuffers(context, buffers, 3, narrow, push, sizeof(push), groups, gy, width, nullptr, stride, uint32_t(backward), false, (rowsForward ? 2u : 0u) | uint32_t(p.nan == VKDNN_SOFTMAX_LOG));
}

}    // namespace vkdnn
