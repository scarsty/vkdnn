#include "convolution_dispatch.h"
#include <cmath>
using namespace vkdnn;
vkdnnError_t tryCommonDepthwiseRoutes(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionRoutes& routes, const ConvolutionRouteFlags& routeFlags)
{
    if ((routes.vendor == DeviceVendor::Nvidia || routes.vendor == DeviceVendor::Amd) && routeFlags.panelEligible && routes.workgroup(20992) && params.op <= uint32_t(ConvolutionOperation::BackwardData)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && !(routeFlags.backwardData && routeFlags.pointwise) && (params.op != uint32_t(ConvolutionOperation::Forward) || uint64_t(params.oh) * params.ow > 32 || !params.ph || params.kh >= 5)
        && !(routeFlags.squareThree && params.sh == params.sw && (params.ph || params.pw || uint64_t(params.oh) * params.ow < 64))
        && !routes.depthwisePlane()
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.c && params.h && params.w && params.oh && params.ow
        && uint64_t(params.n) * params.c <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.h) * params.w <= (UINT32_MAX - (routeFlags.backwardData ? params.cOffset : params.aOffset)) / params.c / params.n
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - (routeFlags.backwardData ? params.bOffset : params.cOffset)) / params.k / params.n
        && uint64_t(params.k) * params.kh * params.kw <= UINT32_MAX - (routeFlags.backwardData ? params.aOffset : params.bOffset))
    {
        const uint32_t area = routeFlags.forward ? params.oh * params.ow : params.h * params.w;
        const uint32_t gx = (area - 1) / 128 + 1;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t variant = routeFlags.forward && !params.ph && !params.pw ? POINT_VARIANT_SCALAR_VECTOR_TAIL_BASE : pointDirection(params.op, POINT_VARIANT_SCALAR_LINE_TAIL, POINT_VARIANT_SCALAR_DEPTHWISE_DX);
            if (variant == POINT_VARIANT_SCALAR_LINE_TAIL && params.oh * params.ow > 32 && params.oh * params.ow <= 128 && (params.oh * params.sh + params.kh) * (params.ow * params.sw + params.kw) <= 1024) { variant = POINT_VARIANT_SCALAR_DEPTHWISE_VECTOR; }
            if (variant == POINT_VARIANT_SCALAR_LINE_TAIL && area <= 32) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), 1, (params.n * params.c + 3) / 4, POINT_VARIANT_SCALAR_TAIL); }
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, params.n * params.c, variant);
        }
    }
    return vkdnnErrorNotSupported;
}
