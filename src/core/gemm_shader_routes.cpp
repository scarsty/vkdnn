#include "gemm_shader_routes.h"
#include "gemm_dispatch.h"
extern const vkdnn::ShaderBinary gemmNtRegisterTileSpirv[];
namespace vkdnn
{
static uint32_t specializeBf16GemmShader(std::array<uint32_t, 14>& spec, const ShaderBinary* code, const void* params, uint32_t tileExtent, uint32_t thirdSpecialization)
{
    const bool tensorLayoutSpec = code == gemmBf16WorkgroupSpirv || code == gemmBf16WorkgroupWideKSpirv || code == gemmBf16WorkgroupDeepKSpirv || code == gemmBf16Tail || code == gemmBf16Rect;
    if (tensorLayoutSpec)
    {
        const auto& g = *static_cast<const GemmParams*>(params);
        const bool multipleOutputs = g.batches > 1 || thirdSpecialization > 1;
        const bool offset = (g.aOffset | g.bOffset) % 8 || g.cOffset % 4;
        const bool stride = (g.batches > 1 && (g.strideA | g.strideB) % 8) || (multipleOutputs && g.strideC % 4);
        spec[2] = std::max(1u, thirdSpecialization);
        spec[3] = offset || stride;
        return 4;
    }
    const bool singleMatrixSpec = code == gemmBf16WorkgroupSplitNnSpirv || code == gemmBf16LinearWideCode || code == gemmBf16LinearCompactCode || code == gemmBf16WorkgroupSingleNtSpirv || code == gemmBf16WorkgroupSingleTnSpirv || code == gemmBf16WorkgroupRectNnSpirv || code == gemmBf16WorkgroupEdgeNnSpirv || code == gemmBf16WorkgroupShortPanelSpirv || code == gemmBf16WorkgroupCompactNnSpirv || code == gemmBf16WorkgroupCompactWideNnSpirv || code == gemmBf16WorkgroupSingleWideNnSpirv || code == gemmBf16WorkgroupSingleNnSpirv || code == gemmBf16WorkgroupFullPanelSpirv;
    if (code == gemmBf16Warp || code == gemmBf16Block || code == gemmBf16BlockBias)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { p.transa, p.transb, p.k, p.lda, p.ldb, p.ldc, code == gemmBf16Warp ? uint32_t(p.batches > 1) : p.batches, code == gemmBf16Warp ? p.m : tileExtent, p.n };
        return 9;
    }
    if (singleMatrixSpec)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { p.m, p.n, p.k, p.lda, p.ldb, p.ldc, uint32_t(p.alpha == 1 && p.beta == 0 && (code == gemmBf16WorkgroupRectNnSpirv || code == gemmBf16WorkgroupSplitNnSpirv)) };
        return 7;
    }

    return 0;
}
uint32_t specializeGemmShader(std::array<uint32_t, 14>& spec, const ShaderBinary* code, const void* params, const VkPhysicalDeviceProperties& properties, uint32_t tileExtent, uint32_t thirdSpecialization)
{
    const bool ntPanelSpec = code == gemmNtRegisterTileSpirv && (tileExtent == GEMM_NT_REGISTER_FIXED_PANEL || tileExtent == GEMM_NT_REGISTER_BATCH_GROUP);
    const bool ntSquareSpec = ntPanelSpec || code == gemmNtSquarePanelSpirv || code == gemmNtCompactPanelSpirv || code == gemmNtColumnPanelSpirv;
    if (code == gemmNtShallowPanelSpirv)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { p.k, p.lda, p.ldb, p.ldc };
        return 4;
    }
    if (ntSquareSpec)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { tileExtent, p.k, p.lda, p.ldb, p.ldc };
        if (code == gemmNtColumnPanelSpirv)
        {
            // Two buffers each hold 128 rows of A and 128 padded columns of B.
            constexpr uint32_t deepBytes = 2 * 24 * (128 + 128) * sizeof(float);
            spec[5] = isNvidiaVendor(properties.vendorID) && properties.limits.maxComputeSharedMemorySize >= deepBytes ? 24u : 16u;
            return 6;
        }
        return 5;
    }
    const bool squarePanelSpec = code == gemmTnSquarePanelSpirv;
    if (squarePanelSpec)
    {
        spec[1] = static_cast<const GemmParams*>(params)->transa;
        return 2;
    }

    return specializeBf16GemmShader(spec, code, params, tileExtent, thirdSpecialization);
}
}    //namespace vkdnn
