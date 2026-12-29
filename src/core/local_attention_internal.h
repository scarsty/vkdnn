#pragma once
#include "../ops/shader_constants.h"
#include "compute_internal.h"
struct LocalAttentionParams
{
    uint32_t op, count, tokens, width, slots, heads, edges, offset[4];
    float beta;
};
vkdnnError_t runtimeLocalAttention(int device, LocalAttentionParams p, const void* const* addr, const float* beta, bool backward, bool bf16);
