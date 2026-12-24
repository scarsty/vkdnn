#pragma once
#include "compute_internal.h"
enum class LocalAttentionOp : uint32_t
{
    Score = 0, Normalize = 1, Value = 2, ScoreBiased = 3, NormalizeStrided = 4,
    GradientScore = 5, GradientValue = 6, GradientAccumulate = 7, GradientNormalize = 8
};

struct LocalAttentionParams
{
    uint32_t op, count, tokens, width, slots, heads, edges, offset[4];
    float beta;
};
vkdnnError_t runtimeLocalAttention(int device, LocalAttentionParams p, const void* const* addr, const float* beta, bool backward);
