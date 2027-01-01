#include "convolution_candidates.h"
#include "convolution_scalar_routes.h"

namespace vkdnn
{
ConvolutionPatchPolicy nvidiaPatchPolicy(const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    const auto& params = routes.p;
    ConvolutionPatchPolicy policy;
    policy.widePointBatch = routeFlags.forward && routes.limits.maxComputeSharedMemorySize >= 12288
        && params.k > 32 && params.k <= 64 && params.c >= 128;
    policy.transformShared = routes.limits.maxComputeSharedMemorySize >= 16384;
    policy.transformProduct = routes.workgroup(16384);
    policy.componentPanel = params.ph == 1 && params.pw == 1 && params.c % 8 == 0 && params.k % 8 == 0 && routes.workgroup(36864);
    policy.vectorFilter = routes.preserveFloat32 && (params.aOffset | params.bOffset) % 4 == 0;
    policy.rgbReduction = params.c == 3 && params.k >= 32;
    policy.rgbFilter = routeFlags.backwardFilter && (params.c == 1 || params.c == 3) && params.k >= 32 && params.k <= 128
        && params.w % 32 == 0 && params.h % 8 == 0;
    policy.localWeights = routes.limits.maxComputeSharedMemorySize >= 32776;
    policy.splitPlane = routeFlags.backwardFilter && params.groups >= 8 && params.fc >= 8 && params.w >= 32 && uint64_t(params.n) * params.h * params.w > 32768 && routes.implicitPanel();
    policy.shortRows = routeFlags.dense && routeFlags.forward && routes.matchesSquare(3, 2, 1) && params.h == params.oh * 2 && params.w == params.ow * 2 && params.oh % 4 == 0 && params.ow % 16 == 0 && params.c % 16 == 0 && params.k % 8 == 0 && params.k >= 16 && params.k <= 32 && params.c <= 64 && params.n <= 128 && params.oh <= 128 && params.ow <= 128 && params.oh && params.ow && params.c && params.n && routes.workgroup(20992) && params.count <= UINT32_MAX - params.cOffset && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset && params.c * params.k * 9 <= UINT32_MAX - params.bOffset;
    if (routeFlags.backwardData)
    {
        policy.narrowSplit = params.c >= 4 && params.k >= 64 && params.k <= 512 && routes.limits.maxComputeSharedMemorySize >= 32768;
        policy.narrowPadded = policy.narrowSplit && params.c <= 16 && params.h >= 16 && params.w >= 16;
        policy.accumulatePoint = params.beta == 1;
        policy.gather = params.groups == 1 && params.sh == 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1;
        policy.splitTarget = 320;
        if (params.c <= 128) { policy.widePoint = true; }
        else if (params.c <= 256)
        {
            const uint32_t grid = ((params.h * params.w + 127) / 128) * params.n * (params.c / 64);
            policy.widePoint = (grid >= 80 && grid <= 128) || grid >= 340;
        }
    }
    policy.wideFilterPair = params.fc <= 8;
    return policy;
}

void makeNvidiaConvolutionCandidates(const ConvolutionParams& params, std::vector<uint32_t>& candidates)
{
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1
        && params.ph == 0 && params.pw == 0 && params.groups > 1)
    {
        const auto insertion = std::find(candidates.begin(), candidates.end(), uint32_t(CONV_ALGO_DW_FIVE_TAP));
        const auto batch = candidates.insert(insertion, CONV_ALGO_POINT_BATCH_FILTER);
        if (params.fc <= 32 && params.k / params.groups <= 32 && uint64_t(params.oh) * params.ow % 32 == 0)
        {
            candidates.insert(batch, CONV_ALGO_POINT_DW_SUBGROUP);
        }
    }
}
}    // namespace vkdnn
namespace vkdnn
{
std::optional<ScalarStripPlan> planNvidiaGroupStrip(const ConvolutionRoutes& routes)
{
    const auto& params = routes.p;
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.matchesSquare(3, 1, 1) && params.dh == 1 && params.dw == 1 && params.groups > 1 && params.k / params.groups >= 8 && params.k / params.groups <= 96 && params.fc >= 8 && params.fc <= 128 && params.w >= 32 && ((params.fc >= 16 && params.k / params.groups >= 12) || (params.groups >= 8 && uint64_t(params.n) * params.h * params.w > 32768)))
    {
        const uint32_t panels = (params.k / params.groups + 15) / 16, rows = (params.fc + 15) / 16;
        const uint32_t slices = std::min({ 64u, (params.n * params.h * ((params.w + 31) / 32) + 7) / 8, (640u + rows * panels * params.groups - 1) / (rows * panels * params.groups) });
        const uint64_t bytes = uint64_t(slices) * params.count * 4;
        if (slices && bytes <= routes.limits.maxStorageBufferRange && slices * params.groups * panels <= routes.limits.maxComputeWorkGroupCount[1] && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            return ScalarStripPlan{ panels, rows, slices, bytes };
        }
    }
    return std::nullopt;
}
}    //namespace vkdnn
