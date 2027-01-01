#include "context_internal.h"
#include "pooling_routes.h"
#include <algorithm>
namespace vkdnn
{
static constexpr uint32_t poolMaxOverlapSpirv32[] =
#include "pool_max_overlap_spv.inc"
    ;
static constexpr uint32_t poolMaxOverlapSpirv64[] =
#include "pool_max_overlap_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolMaxOverlapSpirv[] = { poolMaxOverlapSpirv32, poolMaxOverlapSpirv64 };
static constexpr uint32_t poolBackwardWideSpirv32[] =
#include "pool_backward_wide_spv.inc"
    ;
static constexpr uint32_t poolBackwardWideSpirv64[] =
#include "pool_backward_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolBackwardWideSpirv[] = { poolBackwardWideSpirv32, poolBackwardWideSpirv64 };

static constexpr uint32_t reversePoolBackwardPairSpirv32[] =
#include "reverse_pool_backward_pair_spv.inc"
    ;
static constexpr uint32_t reversePoolBackwardPairSpirv64[] =
#include "reverse_pool_backward_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary reversePoolBackwardPairSpirv[] = { reversePoolBackwardPairSpirv32, reversePoolBackwardPairSpirv64 };

static constexpr uint32_t poolPairSpirv32[] =
#include "pool_pair_spv.inc"
    ;
static constexpr uint32_t poolPairSpirv64[] =
#include "pool_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolPairSpirv[] = { poolPairSpirv32, poolPairSpirv64 };

static constexpr uint32_t window32[] =
#include "pool_window_spv.inc"
    ;
static constexpr uint32_t window64[] =
#include "pool_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary window[] = { window32, window64 };
static constexpr uint32_t large32[] =
#include "pool_plane_reduce_spv.inc"
    ;
static constexpr uint32_t large64[] =
#include "pool_plane_reduce_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary large[] = { large32, large64 };
static constexpr uint32_t tile32[] =
#include "pool_gradient_tile_spv.inc"
    ;
static constexpr uint32_t tile64[] =
#include "pool_gradient_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
static constexpr uint32_t plane32[] =
#include "pool_gradient_plane_spv.inc"
    ;
static constexpr uint32_t plane64[] =
#include "pool_gradient_plane_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary planeCode[] = { plane32, plane64 };

static const ShaderBinary* poolingShader(PoolKernel kernel)
{
    switch (kernel)
    {
    case PoolKernel::ReversePair: return reversePoolBackwardPairSpirv;
    case PoolKernel::MaxOverlap: return poolMaxOverlapSpirv;
    case PoolKernel::Pair: return poolPairSpirv;
    case PoolKernel::Window: return window;
    case PoolKernel::Single: return channelElementwiseSpirv;
    case PoolKernel::PlaneReduce: return large;
    case PoolKernel::Wide: return poolBackwardWideSpirv;

    case PoolKernel::GradientPlane: return planeCode;
    case PoolKernel::GradientTile: return tile;
    default: return nullptr;
    }
}
vkdnnError_t dispatchPoolingForward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    const auto plan = planPoolingForward(device, params);
    if (plan.kernel == PoolKernel::Direct)
    {
        auto p = params;
        p.op = plan.spec;
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), plan.gx, plan.gy);
    }
    vkdnnMemory_t io[] = { buffers[0], buffers[0], buffers[1] };
    const bool two = plan.kernel == PoolKernel::ReversePair || plan.kernel == PoolKernel::Window;
    return dispatchBuffers(context, two ? buffers : io, two ? 2 : 3, poolingShader(plan.kernel), plan.push, plan.bytes, plan.gx, plan.gy, plan.spec);
}
vkdnnError_t dispatchPoolingBackward(ContextHandle context, const OperatorDevice& device, vkdnnMemory_t* buffers, const ConvolutionParams& params)
{
    const auto plan = planPoolingBackward(device, params);
    if (plan.kernel == PoolKernel::Direct)
    {
        auto p = params;
        p.op = plan.spec;
        return dispatchBuffers(context, buffers, 3, convolutionSpirv, &p, sizeof(p), plan.gx, plan.gy);
    }
    return dispatchBuffers(context, buffers, 3, poolingShader(plan.kernel), plan.push, plan.bytes, plan.gx, plan.gy, plan.spec);
}
vkdnnError_t dispatchPoolingBf16(ContextHandle context, uint32_t limit, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool backward)
{
    const auto [jobs, gx, gy, pairs, plane, averagePair] = planPoolingBf16(limit, p, backward, deviceVendorFromId(context->properties.vendorID));
    if (!gx)
    {
        return vkdnnErrorNotSupported;
    }
    static constexpr uint32_t bf32[] =
#include "pooling_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "pooling_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

    const bool wide = context->isNvidiaVendor() && !backward && pairs && p.mode == POOL_MAXIMUM
        && jobs >= 128 * 1024 && ((p.w | p.aOffset) & 7u) == 0 && p.cOffset % 4 == 0;
    uint32_t push[] = { jobs, p.aOffset, p.bOffset, p.cOffset, p.h, p.oh, p.ow, p.ph, p.pw, p.sh, p.sw, p.mode, uint32_t(pairs), uint32_t(plane), uint32_t(averagePair), uint32_t(wide) };
    if (wide)
    {
        const uint32_t groups = (jobs - 1) / 512 + 1;
        return dispatchBuffers(context, buffers, 3, narrow, push, sizeof(push), std::min(groups, limit), (groups - 1) / limit + 1, p.w, nullptr, p.kh, p.kw, false, p.ow);
    }
    return dispatchBuffers(context, buffers, 3, narrow, push, sizeof(push), gx, gy, p.w, nullptr, p.kh, p.kw, false, backward ? 0 : p.ow);
}

}    // namespace vkdnn
