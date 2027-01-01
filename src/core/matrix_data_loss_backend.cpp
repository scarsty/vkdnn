#include "context_internal.h"
#include <cmath>
#include <cstring>

#include "matrix_data_loss_routes.h"

static constexpr uint32_t crossEntropySpirv32[] =
#include "cross_entropy_spv.inc"
    ;
static constexpr uint32_t crossEntropySpirv64[] =
#include "cross_entropy_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary crossEntropySpirv[] = { crossEntropySpirv32, crossEntropySpirv64 };
static constexpr uint32_t crossEntropyAlignedSpirv32[] =
#include "cross_entropy_aligned_spv.inc"
    ;
static constexpr uint32_t crossEntropyAlignedSpirv64[] =
#include "cross_entropy_aligned_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary crossEntropyAlignedSpirv[] = { crossEntropyAlignedSpirv32, crossEntropyAlignedSpirv64 };
static constexpr uint32_t crossEntropyBinaryAlignedSpirv32[] =
#include "cross_entropy_binary_aligned_spv.inc"
    ;
static constexpr uint32_t crossEntropyBinaryAlignedSpirv64[] =
#include "cross_entropy_binary_aligned_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary crossEntropyBinaryAlignedSpirv[] = { crossEntropyBinaryAlignedSpirv32, crossEntropyBinaryAlignedSpirv64 };
static constexpr uint32_t convertBf16AlignedSpirv32[] =
#include "convert_bf16_to_fp32_aligned_spv.inc"
    ;
static constexpr uint32_t convertBf16AlignedSpirv64[] =
#include "convert_bf16_to_fp32_aligned_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertBf16AlignedSpirv[] = { convertBf16AlignedSpirv32, convertBf16AlignedSpirv64 };

static constexpr uint32_t convertQuadF32Bf1632[] =
#include "convert_quad_f32_bf16_spv.inc"
    ;
static constexpr uint32_t convertQuadF32Bf1664[] =
#include "convert_quad_f32_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertQuadF32Bf16[] = { convertQuadF32Bf1632, convertQuadF32Bf1664 };
static constexpr uint32_t convertQuadF16F3232[] =
#include "convert_quad_f16_f32_spv.inc"
    ;
static constexpr uint32_t convertQuadF16F3264[] =
#include "convert_quad_f16_f32_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertQuadF16F32[] = { convertQuadF16F3232, convertQuadF16F3264 };
static constexpr uint32_t convertQuadF16Bf1632[] =
#include "convert_quad_f16_bf16_spv.inc"
    ;
static constexpr uint32_t convertQuadF16Bf1664[] =
#include "convert_quad_f16_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertQuadF16Bf16[] = { convertQuadF16Bf1632, convertQuadF16Bf1664 };
static constexpr uint32_t convertQuadBf16F1632[] =
#include "convert_quad_bf16_f16_spv.inc"
    ;
static constexpr uint32_t convertQuadBf16F1664[] =
#include "convert_quad_bf16_f16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertQuadBf16F16[] = { convertQuadBf16F1632, convertQuadBf16F1664 };

namespace vkdnn
{
namespace
{

vkdnnError_t dispatchMatrixDataLoss(ContextHandle context, vkdnnMemory_t* memory, uint32_t bufferCount,
    const vkdnn::ShaderBinary* code, const void* params, uint32_t paramSize, uint32_t jobs)
{
    const auto& limits = context->properties.limits;
    if (limits.maxComputeWorkGroupInvocations < matrixDataLossLanes || limits.maxComputeWorkGroupSize[0] < matrixDataLossLanes
        || limits.maxPerStageDescriptorStorageBuffers < bufferCount || limits.maxDescriptorSetStorageBuffers < bufferCount
        || limits.maxPerStageResources < bufferCount) { return vkdnnErrorNotSupported; }
    const auto groups = (jobs - 1) / matrixDataLossLanes + 1;
    const auto x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    const auto y = (groups - 1) / x + 1;
    return dispatchBuffers(context, memory, bufferCount, code, params, paramSize, x, y);
}
}    //namespace

vkdnnError_t convertDataBuffers(ContextHandle context, vkdnnMemory_t* memory, const ConvertDataParams& p)
{
    const auto plan = planConversion(context->properties.limits, p, memory[0]->size, memory[1]->size);
    const ShaderBinary* code = nullptr;
    switch (plan.kernel)
    {
    case ConversionKernel::Scalar: return dispatchMatrixDataLoss(context, memory, 2, convertDataSpirv, &p, sizeof(p), plan.jobs);
    case ConversionKernel::Bf16Aligned: code = convertBf16AlignedSpirv; break;
    case ConversionKernel::F32Bf16: code = convertQuadF32Bf16; break;
    case ConversionKernel::F16F32: code = convertQuadF16F32; break;
    case ConversionKernel::F16Bf16: code = convertQuadF16Bf16; break;
    case ConversionKernel::Bf16F16: code = convertQuadBf16F16; break;
    }
    const uint32_t width = plan.kernel == ConversionKernel::Bf16Aligned ? 1u : 4u;
    const uint32_t push[]{ p.count / width, p.srcOffset / width, p.dstOffset / width };
    return dispatchMatrixDataLoss(context, memory, 2, code, push, sizeof(push), plan.jobs);
}

vkdnnError_t crossEntropyBuffers(ContextHandle context, vkdnnMemory_t* memory, const CrossEntropyParams& p, bool bf16)
{
    const auto kernel = planCrossEntropy(context, p, bf16);
    if (kernel == EntropyKernel::Unsupported) { return vkdnnErrorNotSupported; }
    if (kernel == EntropyKernel::Bf16)
    {
        static constexpr uint32_t bf32[] =
#include "cross_entropy_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "cross_entropy_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
        return dispatchMatrixDataLoss(context, memory, 3, narrow, &p, sizeof(p), p.count);
    }
    if (kernel == EntropyKernel::Vector || kernel == EntropyKernel::BinaryVector)
    {
        constexpr uint32_t width = 4;
        const auto jobs = p.count / width;
        const CrossEntropyParams vector{ jobs, p.predictionOffset / width, p.targetOffset / width, p.outputOffset / width, p.binary, p.bias, p.scale };
        if (kernel == EntropyKernel::BinaryVector)
        {
            return dispatchMatrixDataLoss(context, memory, 3, crossEntropyBinaryAlignedSpirv, &vector, sizeof(vector), jobs);
        }
        return dispatchMatrixDataLoss(context, memory, 3, crossEntropyAlignedSpirv, &vector, sizeof(vector), jobs);
    }
    return dispatchMatrixDataLoss(context, memory, 3, crossEntropySpirv, &p, sizeof(p), p.count);
}
}    //namespace vkdnn
