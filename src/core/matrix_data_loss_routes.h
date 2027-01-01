#pragma once
#include "context_internal.h"
#include "matrix_data_loss_internal.h"
#include <cstring>
namespace vkdnn
{
constexpr uint32_t matrixDataLossLanes = 128;
enum class ConversionKernel
{
    Scalar,
    Bf16Aligned,
    F32Bf16,
    F16F32,
    F16Bf16,
    Bf16F16
};
struct ConversionPlan
{
    ConversionKernel kernel;
    uint32_t jobs;
};
inline ConversionPlan planConversion(const VkPhysicalDeviceLimits& limits, const ConvertDataParams& p, VkDeviceSize src, VkDeviceSize dst)
{
    static_assert(VKDNN_DATA_FLOAT == DATA_FLOAT && VKDNN_DATA_DOUBLE == DATA_DOUBLE && VKDNN_DATA_HALF == DATA_HALF && VKDNN_DATA_BFLOAT16 == DATA_BFLOAT16);
    const auto packedOffset = p.dstType == VKDNN_DATA_FLOAT ? p.srcOffset : p.dstOffset;
    const auto jobs = (p.count - 1 + (packedOffset & 1u)) / 2 + 1;
    constexpr uint32_t fastPathMaxBytes = 4u * 1024u * 1024u;

    const ConversionPlan scalar{ ConversionKernel::Scalar, jobs };
    const uint32_t alignment = p.count | p.srcOffset | p.dstOffset;
    if ((alignment & 1u) || p.count > fastPathMaxBytes / 4u || ((src + 3) & ~VkDeviceSize(3)) > limits.maxStorageBufferRange
        || ((dst + 3) & ~VkDeviceSize(3)) > limits.maxStorageBufferRange) { return scalar; }
    if (p.srcType == VKDNN_DATA_BFLOAT16 && p.dstType == VKDNN_DATA_FLOAT && p.count <= fastPathMaxBytes / 6u
        && (jobs - 1) / matrixDataLossLanes < limits.maxComputeWorkGroupCount[0]) { return { ConversionKernel::Bf16Aligned, jobs }; }
    const auto quadJobs = p.count / 4u;
    const auto bytesPerElement = (p.srcType == VKDNN_DATA_FLOAT || p.dstType == VKDNN_DATA_FLOAT) ? 6u : 4u;
    if ((alignment & 3u) || (quadJobs - 1) / matrixDataLossLanes >= limits.maxComputeWorkGroupCount[0] || p.count > fastPathMaxBytes / bytesPerElement) { return scalar; }
    switch (p.srcType * 16u + p.dstType)
    {
    case VKDNN_DATA_FLOAT * 16u + VKDNN_DATA_BFLOAT16: return { ConversionKernel::F32Bf16, quadJobs };
    case VKDNN_DATA_HALF * 16u + VKDNN_DATA_FLOAT: return { ConversionKernel::F16F32, quadJobs };
    case VKDNN_DATA_HALF * 16u + VKDNN_DATA_BFLOAT16: return { ConversionKernel::F16Bf16, quadJobs };
    case VKDNN_DATA_BFLOAT16 * 16u + VKDNN_DATA_HALF: return { ConversionKernel::Bf16F16, quadJobs };
    default: return scalar;
    }
}
enum class EntropyKernel
{
    Unsupported,
    Bf16,
    Scalar,
    Vector,
    BinaryVector
};
inline EntropyKernel planCrossEntropy(ContextHandle context, const CrossEntropyParams& p, bool bf16)
{
    if (!context->preserveFloat32) { return EntropyKernel::Unsupported; }
    if (bf16) { return context->storageBuffer16BitAccess ? EntropyKernel::Bf16 : EntropyKernel::Unsupported; }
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
        return p.binary ? EntropyKernel::BinaryVector : EntropyKernel::Vector;
    }
    return EntropyKernel::Scalar;
}
}    //namespace vkdnn
