#pragma once

#include "local_attention_internal.h"
static constexpr uint32_t localAttentionSpirv32[] =
#include "local_attention_spv.inc"
    ;
static constexpr uint32_t localAttentionSpirv64[] =
#include "local_attention_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary localAttentionSpirv[] = { localAttentionSpirv32, localAttentionSpirv64 };
namespace vkdnn
{
vkdnnError_t localAttentionDispatch(ContextHandle ctx, vkdnnMemory_t* memory, const LocalAttentionParams& p, bool bf16)
{
    auto groups = (p.count - 1) / 64 + 1;
    auto limit = ctx->properties.limits.maxComputeWorkGroupCount[0];
    if (bf16)
    {
        if (!ctx->bf16CooperativeSupported) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t bf32[] =
#include "local_attention_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "local_attention_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

        return dispatchBuffers(ctx, memory, 4, narrow, &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1, p.op);
    }
    return dispatchBuffers(ctx, memory, 4, localAttentionSpirv, &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1);
}
}    //namespace vkdnn
