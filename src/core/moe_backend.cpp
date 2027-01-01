#include "context_internal.h"
#include <cmath>
#include <cstring>

#include "moe_internal.h"
vkdnnError_t moeDispatch(vkdnn::ContextHandle ctx, vkdnn::vkdnnMemory_t memory, const MoePush& params)
{
    static constexpr uint32_t code32[] =
#include "moe_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "moe_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    uint32_t groups = (params.count - 1) / 64 + 1, limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    return dispatchBuffers(ctx, &memory, 1, code, &params, sizeof(params), std::min(limit, groups), (groups - 1) / limit + 1);
}
