#pragma once
#include "bf16_route_cache.h"
#include "operator_dispatch.h"
#include "profile_internal.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace vkdnn
{
struct RoutePlan
{
    uint32_t algorithm = 0;
};

struct ConvolutionPlan
{
    uint32_t algorithm = CONV_ALGO_DIRECT;
    uint32_t partitionCount = 0;
};
struct vkdnnMemory
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize capacity = 0;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
    bool coherent = false;
};

enum class GemmAlgorithm
{
    Default = 0,
    ScalarPanel = 1,
    VectorPanel = 2,
    EdgePanel = 3,
    SplitEdge = 4,
    MaskedBatch = 5,
    MaskedVector = 6,
    SplitNarrow = 7,
    PerBatch = 8,
    RegisterTile = 9,
    Prefetch = 10,
    LinearVector = 11,
    LinearTail = 12,
    LinearShifted = 13,
    LinearPrefetch = 14,
    Direct = 15,
    SplitFour = 16
};

struct GemmPlan
{
    GemmAlgorithm algorithm;
    uint32_t slices = 0;
    uint32_t columns = 0;
};

struct vkdnnContext
{
    bool isAmdVendor() const { return vkdnn::isAmdVendor(properties.vendorID); }
    bool isNvidiaVendor() const { return vkdnn::isNvidiaVendor(properties.vendorID); }

#ifdef VKDNN_GPU_LABELS
    PFN_vkCmdBeginDebugUtilsLabelEXT beginLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT endLabel = nullptr;
#endif
#ifdef VKDNN_PROFILE
    struct Timeline
    {
        uint64_t submitted = 0, collected = 0, previousEnd = 0;
        std::map<uint64_t, std::array<uint64_t, 3>> completed;
#ifdef VKDNN_BATCH_TIMELINE
        double workMs = 0, innerGapMs = 0, batchGapMs = 0;
        uint64_t batches = 0;
#endif
        void add(uint64_t sequence, const uint64_t* ticks, double period, uint64_t mask, bool batchStart)
        {
            completed.emplace(sequence, std::array<uint64_t, 3>{ ticks[0], ticks[1], uint64_t(batchStart) });
            auto& statistics = vkdnn::statistics();
            std::lock_guard<std::mutex> lock(statistics.mutex);
            while (completed.count(collected))
            {
                auto value = completed.at(collected);
#ifdef VKDNN_BATCH_TIMELINE
                workMs += double((value[1] - value[0]) & mask) * period / 1000000;
                batches += value[2];
                if (collected)
                {
                    auto& gap = value[2] ? batchGapMs : innerGapMs;
                    gap += double((value[0] - previousEnd) & mask) * period / 1000000;
                }
                if ((collected + 1) % 256 == 0)
                {
                    std::fflush(stdout);
                    auto hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    std::fprintf(stderr, "VKBATCH,%llu,%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", static_cast<unsigned long long>(collected + 1), static_cast<unsigned long long>(batches), workMs, innerGapMs, batchGapMs, statistics.entries["stage.fence_wait"].milliseconds, statistics.entries["stage.queue_submit"].milliseconds, hostMs);
                }
#endif
                if (collected)
                {
                    auto& entry = statistics.entries["timeline.dispatch_gap"];
                    ++entry.calls;
                    entry.milliseconds += double((value[0] - previousEnd) & mask) * period / 1000000;
                }
                previousEnd = value[1];
                completed.erase(collected++);
            }
        }
    } timeline;
#endif
    struct Submission
    {
        VkDevice device = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkFence completionFence = VK_NULL_HANDLE;
        VkDescriptorPool descriptors = VK_NULL_HANDLE;
        bool pending = false;
#ifdef VKDNN_PROFILE
        VkQueryPool queries = VK_NULL_HANDLE;
        double timestampPeriod = 0;
        uint64_t timestampMask = 0;
        std::string category;
        bool measured = false;
        Timeline* timeline = nullptr;
        uint64_t sequence = 0;
        bool batchStart = false;
        void collect()
        {
            if (!measured) { return; }
            uint64_t ticks[2]{};
            auto result = vkGetQueryPoolResults(device, queries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            if (result != VK_SUCCESS)
            {
                std::fprintf(stderr, "GPU timestamp read failed: %d\n", int(result));
                return;
            }
            timeline->add(sequence, ticks, timestampPeriod, timestampMask, batchStart);
            auto& statistics = vkdnn::statistics();
            std::lock_guard<std::mutex> lock(statistics.mutex);
            auto& entry = statistics.entries[category];
            ++entry.calls;
            entry.milliseconds += double((ticks[1] - ticks[0]) & timestampMask) * timestampPeriod / 1000000;
#ifdef VKDNN_STAGE_PROFILE
            ++statistics.entries["queries.collected"].calls;
#endif
            measured = false;
        }
#endif
        ~Submission()
        {
#ifdef VKDNN_PROFILE
            if (queries) { vkDestroyQueryPool(device, queries, nullptr); }
#endif
            if (descriptors) { vkDestroyDescriptorPool(device, descriptors, nullptr); }
            if (fence) { vkDestroyFence(device, fence, nullptr); }
            if (pool) { vkDestroyCommandPool(device, pool, nullptr); }
        }
    };
    struct ComputeResources
    {
        VkDevice device;
        const vkdnn::ShaderBinary* code;
        uint32_t bufferCount, paramSize;
        bool wideIndexing = false;
        std::array<uint32_t, 14> specialization{};
        VkShaderModule shader = VK_NULL_HANDLE;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        ~ComputeResources()
        {
            if (pool) { vkDestroyDescriptorPool(device, pool, nullptr); }
            if (pipeline) { vkDestroyPipeline(device, pipeline, nullptr); }
            if (layout) { vkDestroyPipelineLayout(device, layout, nullptr); }
            if (setLayout) { vkDestroyDescriptorSetLayout(device, setLayout, nullptr); }
            if (shader) { vkDestroyShaderModule(device, shader, nullptr); }
        }
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    bool preserveFloat32 = false;
    bool storageFloat32AtomicAdd = false;
    bool biasChunkSupported = false;
    std::atomic<uintptr_t> denseInputHint{ 0 };
    bool batchTrainPlaneSupported = false;
    bool softmaxSubgroupSupported = false;
    bool arithmeticSubgroupSupported = false;
    bool depthwiseFilterSubgroupSupported = false;
    bool layerStripSupported = false;
    bool pointDwSubgroupSupported = false;
    bool wideIndexingSupported = false;
    bool gemmInputAddresses = false;
    bool storageBuffer16BitAccess = false;
    bool bf16CooperativeSupported = false;
    uint32_t bf16WorkgroupDepth = 0;
    bool bf16ColumnPanel = false;
    bool bf16CompactTile = false;
    bool firstDwShuffleSupported = false;
    bool waveRowShuffleSupported = false;

    bool firstDwShuffleReported = false;
    vkdnnContext* primary = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::mutex* queueMutex = nullptr;
    std::vector<VkQueue> queues;
    std::vector<std::unique_ptr<std::mutex>> queueMutexes;
    std::atomic<uint32_t> nextQueue{ 1 };
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t family = 0;
    bool asynchronous = true;
    size_t nextSubmission = 0;
    std::array<std::unique_ptr<Submission>, 64> submissions;
    std::array<Submission*, 32> queuedSubmissions{};
    uint32_t queuedSubmissionCount = 0;
    VkPipeline recordingPipeline = VK_NULL_HANDLE;
    struct ConvolutionChoice
    {
        uint32_t candidate = uint32_t(CONV_ALGO_DIRECT);
        std::map<uint32_t, double> microseconds;
    };
    VkQueryPool tuningQueries = VK_NULL_HANDLE;
    uint64_t tuningTimestampMask = 0;
    double tuningMicroseconds = 0;
    bool tuning = false;
    // Per-context command recording serial, including work queued before a later stage fails.
    uint64_t recordedWork = 0;
    using RouteKey = std::array<uint32_t, 20>;
    std::map<RouteKey, RoutePlan> measuredRoutes;
    std::map<RouteKey, ConvolutionPlan> convolutionRoutes;
    std::map<RouteKey, GemmPlan> gemmRoutes;
    Bf16RouteCache<Bf16GemmPlan, 25> bf16GemmRoutes;
    Bf16RouteCache<Bf16ConvPlan, 18> bf16ConvRoutes;
    VkQueryPool windowQueries = VK_NULL_HANDLE;
    uint64_t windowMask = 0;
    bool windowActive = false;
    bool windowStarted = false;
    vkdnnMemory staging;
    bool stagingBusy = false;
    vkdnnMemory reduction;
    vkdnnMemory_t biasPartial = nullptr;
    vkdnnMemory_t convolutionPartial = nullptr;
    vkdnnMemory_t bf16Accumulator = nullptr;
    vkdnnMemory_t findTemporary = nullptr;
    vkdnnMemory_t gemmPartial = nullptr;
    vkdnnMemory_t batchNormPartial = nullptr;
    int index = -1;
    std::unordered_set<vkdnnMemory_t> allocations;
    // Runtime calls serialize and wait for the fence before reusing descriptors.
    // Contexts are explicitly reset, not deleted by DLL process-detach cleanup.
    std::vector<std::unique_ptr<ComputeResources>> compute;

    ~vkdnnContext()
    {
        if (device)
        {
            for (auto& submission : submissions) { submission.reset(); }
            compute.clear();
            if (tuningQueries) { vkDestroyQueryPool(device, tuningQueries, nullptr); }
            if (windowQueries) { vkDestroyQueryPool(device, windowQueries, nullptr); }
            if (staging.mapped && staging.allocation) { vkUnmapMemory(device, staging.allocation); }
            if (staging.buffer) { vkDestroyBuffer(device, staging.buffer, nullptr); }
            if (staging.allocation) { vkFreeMemory(device, staging.allocation, nullptr); }
            if (reduction.buffer) { vkDestroyBuffer(device, reduction.buffer, nullptr); }
            if (reduction.allocation) { vkFreeMemory(device, reduction.allocation, nullptr); }
            if (fence) { vkDestroyFence(device, fence, nullptr); }
            if (pool) { vkDestroyCommandPool(device, pool, nullptr); }
            if (!primary) { vkDestroyDevice(device, nullptr); }
        }
        if (!primary && instance) { vkDestroyInstance(instance, nullptr); }
    }
};

}    //namespace vkdnn
namespace vkdnn
{
// Only allocation failure can skip an optional algorithm. Always propagate
// errors from releasing the previous allocation, including pending work.
enum class PartialPolicy
{
    Required,
    TryNext,
    KeepExisting,
    AllowEmpty
};
vkdnnError_t reservePartial(ContextHandle context, size_t bytes, PartialPolicy policy = PartialPolicy::Required);

}    //namespace vkdnn
extern const vkdnn::ShaderBinary convertDataSpirv[];
