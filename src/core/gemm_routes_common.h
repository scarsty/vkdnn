#pragma once
#include "compute_internal.h"
#include "device_vendor.h"
#include <vulkan/vulkan.h>

namespace vkdnn
{
struct GemmRoutePolicy
{
    uint32_t minOutput = 32, minDepth = 16;
    bool packedEdge = false, ntPanels = false;
    bool allowSingleBatchMasked = false, allowSquareBatch = false;
    bool allowLargeAligned = false, allowSmallEdge = false, allowSplitBatch = false;
    uint32_t narrowShortAxis = 128, narrowMinDepth = 128, narrowMaxDepth = 2048;
};
struct GemmRouteFlags
{
    uint32_t batches = 1;
    uint32_t scalarX = 0, scalarY = 0, panelX = 0, panelY = 0, edgeX = 0, edgeY = 0;
    uint32_t maxSlices = 8;
    uint64_t batchTiles = 0, splitElements = 0, elements = 0;
    bool scalar = false, vector = false, maskedBatch = false, maskedVector = false, edge = false;
    bool largeTail = false, narrowTail = false, deepBatch = false, deepSingle = false;
    bool splitEdge = false, narrowSplit = false, wantsSlices = false;
};
inline bool compactSplitReduction(const GemmParams& p)
{
    return p.transa && !p.transb && p.m >= 16 && p.n >= 16 && p.m <= 64 && p.n <= 64
        && p.k >= 2048 && p.k <= 8192;
}
GemmRoutePolicy gemmRoutePolicy(DeviceVendor vendor);
GemmRouteFlags classifyCommonGemmRoutes(const VkPhysicalDeviceLimits& limits, bool scratchAvailable,
    const GemmParams& p, const GemmRoutePolicy& policy);
GemmRoutePolicy amdGemmPolicy();
bool supportsAmdPackedEdge(const GemmParams& p);
enum class NvidiaPanel
{
    Default,
    Tall,
    TnSquare,
    NtSquare,
    Split,
    WideSplit
};
struct NvidiaPanelPlan
{
    NvidiaPanel panel = NvidiaPanel::Default;
    uint32_t slices = 0;
};
NvidiaPanelPlan selectNvidiaPanel(const VkPhysicalDeviceLimits& limits, const GemmParams& params);
}    //namespace vkdnn

namespace vkdnn
{
struct NvidiaDefaultPanels
{
    bool preferVector = false, preferSquare = false, preferColumn = false, splitLinear = false, narrowNnLinear = false;
};
NvidiaDefaultPanels classifyNvidiaDefaultPanels(const VkPhysicalDeviceLimits& limits, const GemmParams& params, uint32_t groupsM, uint32_t groupsN);
}    //namespace vkdnn

inline constexpr uint32_t ntPanelColumns = 104;

namespace vkdnn
{
struct BatchGemmRoutes
{
    bool thin = false, columnsTail = false, compactNt = false;
    bool attentionTail = false, deepTnTail = false, preferTnTail = false;
};
BatchGemmRoutes classifyBatchGemm(DeviceVendor vendor, bool preserveFloat32, const GemmParams& p);
BatchGemmRoutes amdBatchGemmRoutes(const GemmParams& p);
BatchGemmRoutes nvidiaBatchGemmRoutes(const GemmParams& p);
}    //namespace vkdnn

namespace vkdnn
{
struct AmdNtPanels
{
    bool row = false, squareSplit = false, split = false;
};
struct NvidiaNtPanels
{
    bool tail = false, twoWaves = false, middleWave = false, splitWave = false;
    uint32_t mediumSlices = 0;
};
AmdNtPanels classifyAmdNtPanels(const VkPhysicalDeviceLimits&, const GemmParams&, bool alignedPanel, uint32_t panels);
NvidiaNtPanels classifyNvidiaNtPanels(const VkPhysicalDeviceLimits&, const GemmParams&, bool alignedPanel, uint32_t panels, uint32_t elements);

struct NvidiaNtExecution
{
    uint32_t parts;
    bool longGrid = false, fold = false, fullStrip = false, swapWide = false, wideNt = false;
    bool shortSlab = false, exchange = false, parallelMerge = false;
};
struct NvidiaEdgePlan
{
    bool packed = false, thin = false;
};
struct NvidiaReductionPlan
{
    bool panel = false, wide = false;
};
NvidiaNtExecution planNvidiaNtSplit(const VkPhysicalDeviceLimits& limits, const GemmParams& params, const NvidiaNtPanels& nv, uint32_t parts, bool mediumWide);
NvidiaEdgePlan classifyNvidiaEdge(const GemmParams& p, uint32_t slices);
NvidiaReductionPlan classifyNvidiaReduction(const VkPhysicalDeviceLimits& limits, const GemmParams& params, bool vectorA);
}    //namespace vkdnn
