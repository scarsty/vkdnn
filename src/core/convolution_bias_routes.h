#pragma once
#include "compute_internal.h"
#include "device_vendor.h"
#include <algorithm>
#include <vulkan/vulkan.h>

namespace vkdnn
{
inline constexpr uint32_t biasChunkElements = 2048;
inline constexpr uint32_t biasPartialCapacity = 32768;

struct ConvolutionBiasPlan
{
    bool columns = false, rowSum = false, split = false, measure = false;
    uint32_t channels = 0, planeElements = 0, chunksPerPlane = 0, chunksPerChannel = 0, parts = 0;
};

inline ConvolutionBiasPlan planConvolutionBias(const ConvolutionParams& p, const VkPhysicalDeviceProperties& properties, bool preserve, bool chunkSupported)
{
    ConvolutionBiasPlan plan{};
    if (p.op != CONV_OP_BIAS) { return plan; }
    const auto& limits = properties.limits;
    const auto threads = std::min(limits.maxComputeWorkGroupSize[0], limits.maxComputeWorkGroupInvocations);
    const auto grid = limits.maxComputeWorkGroupCount[0];
    if (preserve && p.oh == 1 && p.ow == 1 && p.count == p.k && p.alpha == 1 && p.beta == 0 && threads >= 128)
    {
        const auto vendor = deviceVendorFromId(properties.vendorID);
        const bool amd = vendor == DeviceVendor::Amd;
        if (p.k >= 1024 && p.n <= 128)
        {
            plan.columns = amd && p.k % 16 == 0 && p.n >= 16 && threads >= 256 && limits.maxComputeSharedMemorySize >= 1024 && p.k / 16 <= grid;
            plan.rowSum = (p.k - 1) / 128 < grid;
        }
        // A missing split buffer falls through to the adjacent-channel reduction.
        if (p.n >= 1024 && p.k >= 64)
        {
            const bool wide = vendor == DeviceVendor::Nvidia && p.k <= 16384 && p.k % 32 == 0 && p.n <= 16384 && p.n % 64 == 0;
            plan.split = (p.k <= 4096 || wide) && (p.n <= 65536 || (p.n <= 1048576 && uint64_t(p.n) * p.k <= 256ull * 1024 * 1024 && (p.n - 1) / 64 < limits.maxComputeWorkGroupCount[1]));
        }
        if (p.k >= 512 && p.n >= 128 && threads >= 256)
        {
            const uint32_t channels = amd && p.k >= 4096 ? 16 : (p.k >= 8192 && p.n <= 512 ? 32 : 8);
            if ((p.k - 1) / channels < grid) { plan.channels = channels; }
        }
    }
    const auto sites = uint64_t(p.n) * p.oh * p.ow;
    if (p.count <= 256 && sites >= 8192)
    {
        plan.parts = p.count <= 8 && sites >= 65536 ? 64 : 32;
        plan.measure = p.alpha != 0 && uint64_t(p.oh) * p.ow == 2u * 64 * plan.parts;
    }
    if (preserve && chunkSupported && p.alpha != 0 && p.count <= 8 && threads >= 128)
    {
        plan.planeElements = p.oh * p.ow;
        plan.chunksPerPlane = (plan.planeElements + biasChunkElements - 1) / biasChunkElements;
        const uint64_t chunks = uint64_t(p.n) * plan.chunksPerPlane;
        if (plan.planeElements >= biasChunkElements && uint64_t(p.n) * plan.planeElements >= 256 * 1024
            && chunks * p.count <= biasPartialCapacity && chunks <= grid && p.k <= std::min(grid, limits.maxComputeWorkGroupCount[1])
            && limits.maxComputeSharedMemorySize >= 4 * sizeof(float) && limits.maxStorageBufferRange >= biasPartialCapacity * sizeof(float))
        {
            plan.chunksPerChannel = uint32_t(chunks);
        }
    }
    return plan;
}
}    //namespace vkdnn
