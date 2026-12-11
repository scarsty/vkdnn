#include "matrix_data_loss_internal.h"

static const uint32_t crossEntropySpirv[] =
#include "cross_entropy_spv.inc"
    ;

namespace vkdnnRuntime
{
namespace
{
constexpr uint32_t matrixDataLossLanes = 128;

vkdnnError_t dispatchMatrixDataLoss(ContextHandle context, vkdnnMemory_t* memory, uint32_t bufferCount,
    const uint32_t* code, size_t codeSize, const void* params, uint32_t paramSize, uint32_t jobs)
{
    const auto& limits = context->properties.limits;
    if (limits.maxComputeWorkGroupInvocations < matrixDataLossLanes || limits.maxComputeWorkGroupSize[0] < matrixDataLossLanes
        || limits.maxPerStageDescriptorStorageBuffers < bufferCount || limits.maxDescriptorSetStorageBuffers < bufferCount
        || limits.maxPerStageResources < bufferCount) { return vkdnnErrorNotSupported; }
    const auto groups = (jobs - 1) / matrixDataLossLanes + 1;
    const auto x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    const auto y = (groups - 1) / x + 1;
    return dispatchBuffers(context, memory, bufferCount, code, codeSize, params, paramSize, x, y);
}
}    //namespace

vkdnnError_t convertDataBuffers(ContextHandle context, vkdnnMemory_t* memory, const ConvertDataParams& p)
{
    const auto packedOffset = p.dstType == VKDNN_DATA_FLOAT ? p.srcOffset : p.dstOffset;
    const auto jobs = (p.count - 1 + (packedOffset & 1u)) / 2 + 1;
    return dispatchMatrixDataLoss(context, memory, 2, convertDataSpirv, sizeof(convertDataSpirv), &p, sizeof(p), jobs);
}

vkdnnError_t crossEntropyBuffers(ContextHandle context, vkdnnMemory_t* memory, const CrossEntropyParams& p)
{
    if (!context->preserveFloat32) { return vkdnnErrorNotSupported; }
    return dispatchMatrixDataLoss(context, memory, 3, crossEntropySpirv, sizeof(crossEntropySpirv), &p, sizeof(p), p.count);
}
}    //namespace vkdnnRuntime
