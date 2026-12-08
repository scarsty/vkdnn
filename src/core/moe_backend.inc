#include "moe_internal.h"
vkdnnError_t moeDispatch(vkdnnRuntime::vkdnnHandle_t ctx, vkdnnRuntime::vkdnnMemory_t memory, const MoePush& params)
{
    static const uint32_t code[] =
#include "moe_spv.inc"
        ;
    uint32_t groups = (params.count - 1) / 64 + 1, limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    return dispatchBuffers(ctx, &memory, 1, code, sizeof(code), &params, sizeof(params), std::min(limit, groups), (groups - 1) / limit + 1);
}
