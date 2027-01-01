#pragma once
#include "device_vendor.h"
#include "runtime_internal.h"
#include <vulkan/vulkan.h>
namespace vkdnn
{
struct ShaderBinary
{
    const uint32_t* words;
    size_t bytes;
    template <size_t N>
    constexpr ShaderBinary(const uint32_t (&data)[N]) : words(data), bytes(sizeof(data)) {}
};
}    //namespace vkdnn

struct DispatchClear
{
    uint32_t binding;
    size_t offset, bytes;
};
vkdnnError_t dispatchBuffers(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t* memory, uint32_t bufferCount,
    const vkdnn::ShaderBinary* code, const void* params, uint32_t paramSize, uint32_t groups, uint32_t groupsY,
    uint32_t tileExtent = 0, const DispatchClear* clear = nullptr, uint32_t secondSpecialization = 0, uint32_t thirdSpecialization = 0, bool specializeTransform = false, uint32_t fourthSpecialization = 0);
extern const vkdnn::ShaderBinary backwardSpirv[];
extern const vkdnn::ShaderBinary forwardSpirv[];
extern const vkdnn::ShaderBinary channelElementwiseSpirv[];
extern const vkdnn::ShaderBinary convolutionSpirv[];
namespace vkdnn
{
struct OperatorDevice
{
    const VkPhysicalDeviceLimits& limits;
    DeviceVendor vendor;
    bool preserveFloat32;
    bool arithmeticSubgroupSupported;
    bool softmaxSubgroupSupported;
    bool bf16CooperativeSupported;
};
}    //namespace vkdnn
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupWideKSpirv[];
extern const vkdnn::ShaderBinary gemmBf16Block[];
extern const vkdnn::ShaderBinary gemmBf16BlockBias[];
extern const vkdnn::ShaderBinary gemmBf16CooperativeSpirv[];
extern const vkdnn::ShaderBinary gemmBf16LinearCompactCode[];
extern const vkdnn::ShaderBinary gemmBf16LinearWideCode[];
extern const vkdnn::ShaderBinary gemmBf16Rect[];
extern const vkdnn::ShaderBinary gemmBf16Spirv[];
extern const vkdnn::ShaderBinary gemmBf16Tail[];
extern const vkdnn::ShaderBinary gemmBf16Warp[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupColumnNtSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupColumnPanelSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupCompactNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupCompactWideNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupDeepKSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupEdgeNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupFullPanelSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupFullTileSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupLargeTileSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupRectNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupShallowNtSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupShortPanelSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSingleNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSingleNtSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSingleTnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSingleWideNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupSplitNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupStaticNnSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupStaticNtSpirv[];
extern const vkdnn::ShaderBinary gemmBf16WorkgroupStaticTnSpirv[];
extern const vkdnn::ShaderBinary gemmMergeSpirv[];

vkdnn::OperatorDevice operatorDevice(vkdnn::ContextHandle context);
namespace vkdnn
{
vkdnnError_t dispatchLinearForward(ContextHandle context, vkdnnMemory_t* buffers, const SpatialParams& p);
vkdnnError_t dispatchComputeBf16(ContextHandle context, vkdnnMemory_t* buffers, const ComputeParams& params);
}    //namespace vkdnn
