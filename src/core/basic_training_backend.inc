#include "basic_training_internal.h"

static const uint32_t basicTrainingSpirv[] =
#include "basic_training_spv.inc"
    ;
static const uint32_t basicTrainingPairSpirv[] =
#include "basic_training_pair_spv.inc"
    ;

namespace vkdnnRuntime
{
vkdnnError_t basicTrainingDispatch(ContextHandle context, vkdnnMemory_t* memory, const BasicTrainingParams& p)
{
    constexpr uint32_t lanes = 128;
    const auto& limits = context->properties.limits;
    const auto groups = (p.count - 1) / lanes + 1;
    const auto x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    const auto y = (groups - 1) / x + 1;
    const bool pair = p.op == BasicTrainingOp::maximumBackward || p.op == BasicTrainingOp::reparamBackward;
    const uint32_t buffers = pair ? 5 : 4;
    if (limits.maxPerStageDescriptorStorageBuffers < buffers || limits.maxDescriptorSetStorageBuffers < buffers
        || limits.maxPerStageResources < buffers) { return vkdnnErrorNotSupported; }
    if (pair) { return dispatchBuffers(context, memory, buffers, basicTrainingPairSpirv, sizeof(basicTrainingPairSpirv), &p, sizeof(p), x, y); }
    return dispatchBuffers(context, memory, buffers, basicTrainingSpirv, sizeof(basicTrainingSpirv), &p, sizeof(p), x, y);
}
}    //namespace vkdnnRuntime
