#pragma once

#include "matrix_data_loss_internal.h"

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
constexpr uint32_t matrixDataLossLanes = 128;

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
    static_assert(VKDNN_DATA_FLOAT == DATA_FLOAT && VKDNN_DATA_DOUBLE == DATA_DOUBLE && VKDNN_DATA_HALF == DATA_HALF && VKDNN_DATA_BFLOAT16 == DATA_BFLOAT16);
    const auto packedOffset = p.dstType == VKDNN_DATA_FLOAT ? p.srcOffset : p.dstOffset;
    const auto jobs = (p.count - 1 + (packedOffset & 1u)) / 2 + 1;
    constexpr uint32_t fastPathMaxBytes = 4u * 1024u * 1024u;
    const auto& limits = context->properties.limits;
    if (p.srcType == VKDNN_DATA_BFLOAT16 && p.dstType == VKDNN_DATA_FLOAT
        && ((p.count | p.srcOffset | p.dstOffset) & 1u) == 0 && p.count <= fastPathMaxBytes / 6u
        && (jobs - 1) / matrixDataLossLanes < limits.maxComputeWorkGroupCount[0]
        && ((memory[0]->size + 3) & ~VkDeviceSize(3)) <= limits.maxStorageBufferRange
        && ((memory[1]->size + 3) & ~VkDeviceSize(3)) <= limits.maxStorageBufferRange)
    {
        const uint32_t push[]{ p.count, p.srcOffset, p.dstOffset };
        return dispatchMatrixDataLoss(context, memory, 2, convertBf16AlignedSpirv, push, sizeof(push), jobs);
    }
    const auto quadJobs = p.count / 4u;
    if (((p.count | p.srcOffset | p.dstOffset) & 3u) == 0 && p.count <= fastPathMaxBytes / 4u
        && (quadJobs - 1) / matrixDataLossLanes < limits.maxComputeWorkGroupCount[0]
        && ((memory[0]->size + 3) & ~VkDeviceSize(3)) <= limits.maxStorageBufferRange
        && ((memory[1]->size + 3) & ~VkDeviceSize(3)) <= limits.maxStorageBufferRange)
    {
        const vkdnn::ShaderBinary* code = nullptr;
        switch (p.srcType * 16u + p.dstType)
        {
        case VKDNN_DATA_FLOAT * 16u + VKDNN_DATA_BFLOAT16:
            code = convertQuadF32Bf16;
            break;
        case VKDNN_DATA_HALF * 16u + VKDNN_DATA_FLOAT:
            code = convertQuadF16F32;
            break;
        case VKDNN_DATA_HALF * 16u + VKDNN_DATA_BFLOAT16:
            code = convertQuadF16Bf16;
            break;
        case VKDNN_DATA_BFLOAT16 * 16u + VKDNN_DATA_HALF:
            code = convertQuadBf16F16;
            break;
        }
        const auto bytesPerElement = (p.srcType == VKDNN_DATA_FLOAT || p.dstType == VKDNN_DATA_FLOAT) ? 6u : 4u;
        if (code && p.count <= fastPathMaxBytes / bytesPerElement)
        {
            const uint32_t push[]{ quadJobs, p.srcOffset / 4u, p.dstOffset / 4u };
            return dispatchMatrixDataLoss(context, memory, 2, code, push, sizeof(push), quadJobs);
        }
    }
    return dispatchMatrixDataLoss(context, memory, 2, convertDataSpirv, &p, sizeof(p), jobs);
}

vkdnnError_t crossEntropyBuffers(ContextHandle context, vkdnnMemory_t* memory, const CrossEntropyParams& p, bool bf16)
{
    if (!context->preserveFloat32) { return vkdnnErrorNotSupported; }
    if (bf16)
    {
        if (!context->bf16CooperativeSupported) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t bf32[] =
#include "cross_entropy_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "cross_entropy_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
        return dispatchMatrixDataLoss(context, memory, 3, narrow, &p, sizeof(p), p.count);
    }
    constexpr uint32_t width = 4;
    const uint32_t jobs = p.count / width;
    // A tiny nonzero bias may cancel to a subnormal and uses the scalar slow path.
    constexpr uint32_t nearZeroLimit = 0x0c800000u;
    uint32_t biasBits;
    std::memcpy(&biasBits, &p.bias, sizeof(biasBits));
    const auto biasMagnitude = biasBits & 0x7fffffffu;
    if ((biasMagnitude == 0 || biasMagnitude > nearZeroLimit)
        && ((p.count | p.predictionOffset | p.targetOffset | p.outputOffset) % width) == 0
        && (jobs - 1) / matrixDataLossLanes < context->properties.limits.maxComputeWorkGroupCount[0])
    {
        const CrossEntropyParams vector{ jobs, p.predictionOffset / width, p.targetOffset / width, p.outputOffset / width, p.binary, p.bias, p.scale };
        if (p.binary)
        {
            return dispatchMatrixDataLoss(context, memory, 3, crossEntropyBinaryAlignedSpirv, &vector, sizeof(vector), jobs);
        }
        return dispatchMatrixDataLoss(context, memory, 3, crossEntropyAlignedSpirv, &vector, sizeof(vector), jobs);
    }
    return dispatchMatrixDataLoss(context, memory, 3, crossEntropySpirv, &p, sizeof(p), p.count);
}
}    //namespace vkdnn
