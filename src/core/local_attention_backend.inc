#include "local_attention_internal.h"
static const uint32_t localAttentionSpirv[] =
#include "local_attention_spv.inc"
    ;
namespace vkdnnRuntime
{
vkdnnError_t localAttentionDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const LocalAttentionParams& p)
{
    auto groups = (p.count - 1) / 64 + 1;
    auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    return dispatchBuffers(ctx, memory, 4, localAttentionSpirv, sizeof(localAttentionSpirv), &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1);
}
}    //namespace vkdnnRuntime
