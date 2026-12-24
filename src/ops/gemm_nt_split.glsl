#include "shader_constants.h"
#ifndef VKDNN_GEMM_NT_SPLIT_GLSL
#define VKDNN_GEMM_NT_SPLIT_GLSL
layout(binding = 0) readonly buffer MatrixA { vec4 a[]; };
layout(binding = 1) readonly buffer MatrixB { vec4 b[]; };
layout(binding = 2) writeonly buffer Partial { vec4 partial[]; };
layout(push_constant) uniform Parameters
{
    uint m, n, k, lda, ldb, ldc, transa, transb;
    uint aOffset, bOffset, cOffset;
    float alpha, beta;
    uint strideA, strideB, strideC, batches;
}
p;

shared vec4 tileA[sharedDepth][rowVectors];
shared vec4 tileB[sharedDepth][32];

// Visit the four corners of a 2x2 outer product, reusing one input per step.
void accumulatePair(vec2 a, vec2 b, inout vec2 u, inout vec2 v)
{
    u.x = fma(a.x, b.x, u.x);
    v.x = fma(a.x, b.y, v.x);
    v.y = fma(a.y, b.y, v.y);
    u.y = fma(a.y, b.x, u.y);
}

void accumulate(uint k, uint rowLane, uint colLane, inout vec4 sums[32])
{
    // Reverse the order for the second pair. Each sum still visits K in order.
    vec4 front = tileA[k][rowLane], back = tileA[k][rowLane + rowVectors / 2];
    [[unroll]] for (uint t = 0; t < 4; t++)
    {
        vec4 values = tileB[k][colLane + t * 8];
        accumulatePair(front.xy, values.xy, sums[4 * t + 0].xy, sums[4 * t + 1].xy);
        accumulatePair(front.zw, values.xy, sums[4 * t + 0].zw, sums[4 * t + 1].zw);
        accumulatePair(back.xy, values.xy, sums[4 * t + 16].xy, sums[4 * t + 17].xy);
        accumulatePair(back.zw, values.xy, sums[4 * t + 16].zw, sums[4 * t + 17].zw);
        accumulatePair(back.zw, values.zw, sums[4 * t + 18].zw, sums[4 * t + 19].zw);
        accumulatePair(back.xy, values.zw, sums[4 * t + 18].xy, sums[4 * t + 19].xy);
        accumulatePair(front.zw, values.zw, sums[4 * t + 2].zw, sums[4 * t + 3].zw);
        accumulatePair(front.xy, values.zw, sums[4 * t + 2].xy, sums[4 * t + 3].xy);
    }
}

void storePanel(uint row, uint col, uint part, uint rowLane, uint colLane, vec4 sums[32])
{
    [[unroll]] for (uint r = 0; r < 2; r++)
    {
        [[unroll]] for (uint t = 0; t < 4; t++)
        {
            [[unroll]] for (uint v = 0; v < 4; v++)
            {
                uint x = row + rowLane + r * (rowVectors / 2);
                uint y = (col + colLane + t * 8) * 4 + v;
                partial[VKDNN_INDEX(x + (part * p.n + y) * (p.m / 4))] = sums[r * 16 + t * 4 + v];
            }
        }
    }
}
#endif
