#include "context_internal.h"
#include "operator_dispatch.h"
#include <optional>

#include <algorithm>

namespace vkdnn
{
namespace
{
struct CtcPlan
{
    uint32_t x, y;
    size_t scratchBytes;
};
std::optional<CtcPlan> planCtc(const VkPhysicalDeviceLimits& cap, const CtcParams& p)
{
    if (!p.batch || !cap.maxComputeWorkGroupCount[0])
    {
        return std::nullopt;
    }
    const uint32_t x = std::min(p.batch, cap.maxComputeWorkGroupCount[0]);
    const uint32_t y = (p.batch - 1) / x + 1;
    const uint64_t rows = uint64_t(p.batch) * (p.backward ? p.steps + 2u : 2u);
    const uint64_t pitch = 2ull * p.capacity + 1;
    if (rows > UINT32_MAX / pitch || rows * pitch * sizeof(float) > cap.maxStorageBufferRange
        || y > cap.maxComputeWorkGroupCount[1] || cap.maxComputeWorkGroupInvocations < 128 || cap.maxComputeWorkGroupSize[0] < 128
        || cap.maxPerStageDescriptorStorageBuffers < 7 || cap.maxDescriptorSetStorageBuffers < 7 || cap.maxPerStageResources < 7)
    {
        return std::nullopt;
    }

    return CtcPlan{ x, y, size_t(rows * pitch) * sizeof(float) };
}
}    //namespace
vkdnnError_t ctcBuffers(ContextHandle context, vkdnnMemory_t* buffers, const CtcParams& p)
{
    static constexpr uint32_t code32[] =
#include "ctc_loss_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "ctc_loss_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };

    const auto plan = planCtc(context->properties.limits, p);
    if (!plan)
    {
        return vkdnnErrorNotSupported;
    }
    if (auto error = reservePartial(context, plan->scratchBytes); error != vkdnnSuccess) { return error; }
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], context->convolutionPartial };
    return dispatchBuffers(context, io, 7, code, &p, sizeof(p), plan->x, plan->y);
}
}    // namespace vkdnn
