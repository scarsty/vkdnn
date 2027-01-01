#include "convolution_verify_routes.h"
namespace vkdnn
{
bool ConvolutionVerificationPolicy::recheckDirect(uint32_t winner) const
{
    if (directRoute || (gather && winner != 1))
    {
        return true;
    }
    return nvidiaPanel && (winner == CONV_ALGO_DX_GATHER || winner == CONV_ALGO_DX_PACKED || winner == CONV_ALGO_DW_DIRECT || winner == CONV_ALGO_DW_WIDE || winner == CONV_ALGO_DW_SLIM);
}
ConvolutionVerificationPolicy planConvolutionVerification(const ConvolutionRoutes& tuning, bool fastFind)
{
    const auto& params = tuning.p;
    const bool winogradBackward = (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.kh == 3 && params.kw == 3
        && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
        && params.ph <= 2 && params.pw <= 2 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.h >= 3 && params.w >= 3 && params.oh == params.h + 2 * params.ph - 2 && params.ow == params.w + 2 * params.pw - 2;

    ConvolutionVerificationPolicy plan{};
    // Find reports backward DIRECT as public GATHER. Time the same AMD path
    // that the caller will execute while retaining the DIRECT ranking key.
    const bool backward = params.op == uint32_t(ConvolutionOperation::BackwardData)
        || params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    plan.directAlgorithm = tuning.vendor == DeviceVendor::Amd && backward ? CONV_ALGO_GATHER : CONV_ALGO_DIRECT;
    plan.winogradBackward = winogradBackward;
    plan.transformAlgorithm = params.op == uint32_t(ConvolutionOperation::Forward) ? CONV_ALGO_FORWARD_PANEL_WIDE : (params.op == uint32_t(ConvolutionOperation::BackwardData) ? CONV_ALGO_FORWARD_PANEL : CONV_ALGO_WINOGRAD);
    // Avoid transform rounding on wide unpadded filters.
    plan.skipTransform = tuning.amdDirectPatchTransform();
    if (!fastFind)
    {
        return plan;
    }
    const bool verifyPlane = params.n <= 16 && params.c <= 256 && params.k <= 256 && uint64_t(params.h) * params.w <= 128 * 128;
    const auto shortSide = std::min(params.h, params.w);
    // Only thin forward transforms survive early pruning on a slow first sample.
    plan.keepThinForward = verifyPlane && params.op == uint32_t(ConvolutionOperation::Forward) && shortSide >= 4 && shortSide < 16 && params.c >= 64 && params.k >= 64;
    plan.groupedFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1;
    plan.recheckTransform = plan.keepThinForward || (verifyPlane && (winogradBackward || plan.groupedFilter));
    auto direct = params;
    direct.nan = plan.directAlgorithm;
    const ConvolutionRoutes routes{ direct, tuning.limits, tuning.preserveFloat32, tuning.vendor };
    plan.gather = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2;
    plan.nvidiaPanel = tuning.vendor == DeviceVendor::Nvidia && params.op != uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2;
    plan.directRoute = routes.phaseGradient() || routes.lineGradient() || routes.depthwisePlane() || routes.depthwiseStride() || routes.pointMatrix() || routes.pointScalar() || routes.strideMatrix() || routes.groupPanel() || routes.generalPatch() || routes.implicitPanel();
    return plan;
}
}    //namespace vkdnn
