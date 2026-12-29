#pragma once

#include "absmax_internal.h"

static constexpr uint32_t absMaxSpirv32[] =
#include "absmax_spv.inc"
    ;
static constexpr uint32_t absMaxSpirv64[] =
#include "absmax_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary absMaxSpirv[] = { absMaxSpirv32, absMaxSpirv64 };

namespace vkdnn
{
vkdnnError_t absMaxDispatch(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y, const AbsMaxParams& params, bool bf16)
{
    vkdnnMemory_t buffers[] = { x, y };
    const uint32_t groupsX = std::min(params.columns, context->properties.limits.maxComputeWorkGroupCount[0]);
    if (bf16 && !context->bf16CooperativeSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "absmax_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "absmax_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
    return dispatchBuffers(context, buffers, 2, bf16 ? narrow : absMaxSpirv, &params, sizeof(params), groupsX,
        (params.columns - 1) / groupsX + 1);
}

vkdnnError_t absMaxIndex(ContextHandle context, vkdnnMemory_t x, const AbsMaxParams& params, int* result)
{
    static_assert(sizeof(int) == sizeof(uint32_t));
    auto& reduction = context->reduction;
    if (!reduction.buffer)
    {
        auto status = allocateBuffer(context, sizeof(uint32_t), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, reduction);
        if (status != vkdnnSuccess) { return status; }
    }
    auto status = absMaxDispatch(context, x, &reduction, params);
    if (status != vkdnnSuccess) { return status; }
    if (context->asynchronous)
    {
        status = synchronizeContext(context);
        if (status != vkdnnSuccess) { return status; }
    }
    void* mapped = nullptr;
    auto vkStatus = vkMapMemory(context->device, reduction.allocation, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (vkStatus != VK_SUCCESS) { return resultStatus(vkStatus); }
    VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
    range.memory = reduction.allocation;
    range.size = VK_WHOLE_SIZE;
    vkStatus = vkInvalidateMappedMemoryRanges(context->device, 1, &range);
    if (vkStatus == VK_SUCCESS) { std::memcpy(result, mapped, sizeof(uint32_t)); }
    vkUnmapMemory(context->device, reduction.allocation);
    return resultStatus(vkStatus);
}
}    //namespace vkdnn
