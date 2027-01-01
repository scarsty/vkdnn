#pragma once
#include "gemm_dispatch.h"
namespace vkdnn::gemm
{
using Result = std::optional<vkdnnError_t>;
struct DefaultExecution
{
    ContextHandle context;
    vkdnnMemory_t a, b, c;
    const GemmParams& params;
    const VkPhysicalDeviceProperties& properties = context->properties;
    const VkPhysicalDeviceLimits& limits = properties.limits;
    const DeviceVendor vendor = deviceVendorFromId(properties.vendorID);
    const bool amdDevice = vendor == DeviceVendor::Amd;
    const bool nvidiaDevice = vendor == DeviceVendor::Nvidia;
    static constexpr uint32_t outputTile = 64, reductionTile = 32, lanes = 128;
    static constexpr uint32_t sharedBytes = 2 * outputTile * reductionTile * sizeof(float);
    static constexpr uint32_t nnSharedBytes = sharedBytes + 4 * reductionTile * sizeof(float);
    const uint32_t groupsM = (params.m + outputTile - 1) / outputTile, groupsN = (params.n + outputTile - 1) / outputTile;
    const uint64_t tiles = uint64_t(groupsM) * groupsN;
    static constexpr uint64_t ntInputLimit = 80ull * 1024 * 1024 / sizeof(float);
    static constexpr size_t partialCapacity = size_t(4) * 1024 * 64 * sizeof(float);

    vkdnnError_t execute();
    Result tryLinearAndTn(const NvidiaDefaultPanels& flags);
    Result tryRegisterTiles(bool preferColumn);
    Result tryShortProducts();
    vkdnnError_t fallback();
    Result tryNtPanels(bool preferColumn);
    Result tryReduction();
    vkdnnError_t dispatchBatch();
};
}    //namespace vkdnn::gemm
