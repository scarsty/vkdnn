#ifndef VKDNN_GEMM_NN_SHORT_ROW_PANEL_GLSL
#define VKDNN_GEMM_NN_SHORT_ROW_PANEL_GLSL
#include "indexing.glsl"
#include "shader_constants.h"
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 128) in;
#ifdef VKDNN_PANEL_ADDRESS
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer MatrixA { vec4 a[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer MatrixB { vec4 b[]; };
#define PANEL_INPUT_A p.inputA.a
#define PANEL_INPUT_B p.inputB.b
#else
layout(binding = 0) readonly buffer MatrixA { vec4 a[]; };
layout(binding = 1) readonly buffer MatrixB { vec4 b[]; };
#define PANEL_INPUT_A a
#define PANEL_INPUT_B b
#endif
layout(binding = 2) buffer MatrixC { vec4 c[]; };
#ifdef VKDNN_PANEL_BIAS
layout(binding = 3) readonly buffer Bias { vec4 bias[]; };
#endif
layout(push_constant) uniform Parameters
{
    uint m, n, k, lda, ldb, ldc, transa, transb;
    uint aOffset, bOffset, cOffset;
    float alpha, beta;
    uint strideA, strideB, strideC, batches;
#ifdef VKDNN_PANEL_ADDRESS
    MatrixA inputA;
    MatrixB inputB;
#endif
}
p;
layout(constant_id = 0) const uint panelMode = GEMM_SHORT_PANEL_BETA;

// Each K step uses 32 vectors of B followed by 32 vectors of A.
const int panelB = 0, panelA = 32;
shared vec4 panel[32 * 64];
shared float tail[32][8];

// Alternate the order of independent outputs to reuse one operand between adjacent FMAs.
void accumulatePair(vec2 a, vec2 b, inout vec2 u, inout vec2 v)
{
    u.x = fma(a.x, b.x, u.x);
    v.x = fma(a.x, b.y, v.x);
    v.y = fma(a.y, b.y, v.y);
    u.y = fma(a.y, b.x, u.y);
}

void accumulatePairReverse(vec2 a, vec2 b, inout vec2 u, inout vec2 v)
{
    u.y = fma(a.y, b.x, u.y);
    v.y = fma(a.y, b.y, v.y);
    v.x = fma(a.x, b.y, v.x);
    u.x = fma(a.x, b.x, u.x);
}

// Mode three carries both input fragments across the K loop on full panels.
void loadInputs(uint rowGroup, uint colGroup, uint coordinate, uint bStart, uint start, out vec4 left[4], out vec4 right[4])
{
    uint lane = gl_LocalInvocationIndex, lda = p.lda / 4, ldb = p.ldb / 4;
    [[unroll]] for (uint i = 0; i < 4; i++)
    {
        uint k = lane / 32 + i * 4;
        left[i] = PANEL_INPUT_A[VKDNN_INDEX(p.aOffset / 4 + rowGroup + lane % 32 + (start + k) * lda)];
    }
#ifdef VKDNN_PANEL_BIAS
    if (panelMode == GEMM_SHORT_PANEL_TAIL && 4 * (colGroup + coordinate) >= p.n)
    {
        [[unroll]] for (uint i = 0; i < 4; ++i) { right[i] = vec4(0.0); }
        return;
    }
#endif
    uint bOffset = bStart + start / 4;
    vec4 b0 = PANEL_INPUT_B[VKDNN_INDEX(bOffset)], b1 = PANEL_INPUT_B[VKDNN_INDEX(bOffset + ldb)], b2 = PANEL_INPUT_B[VKDNN_INDEX(bOffset + 2 * ldb)], b3 = PANEL_INPUT_B[VKDNN_INDEX(bOffset + 3 * ldb)];
    [[unroll]] for (uint i = 0; i < 4; ++i) { right[i] = vec4(b0[i], b1[i], b2[i], b3[i]); }
}

// A panel has 128 rows plus an optional strip of eight rows. Constant arguments
// let the compiler omit strip loads and FMAs from the smaller panel's K loop.
void computePanel(uint rowGroup, uint colGroup, bool extended, uint steps)
{
    uint lane = gl_LocalInvocationIndex;
    uint columnVector = lane % 4 + lane / 32 * 4, rowLane = lane / 4 % 8;
    uint lda = p.lda / 4, ldb = p.ldb / 4, ldc = p.ldc / 4;
    precise vec4 sums[17], upper[17];
    [[unroll]] for (uint i = 0; i < 17; i++)
    {
        sums[i] = vec4(0.0);
        upper[i] = vec4(0.0);
    }
    // Alternate K panels. The next barrier also completes all reads before a panel is reused.
    // Permute the four K vectors across adjacent shared-memory columns.
    // The global read and shared store use the same column coordinate.
    uint loadK = lane % 4, coordinate = (lane / 4) ^ (loadK * 2);
    uint bStart = p.bOffset / 4 + 4 * (colGroup + coordinate) * ldb + loadK;
    // Prefetch the extra eight rows one panel ahead.
    float nextTail = 0.0;
    if (extended)
    {
        nextTail = PANEL_INPUT_A[VKDNN_INDEX(p.aOffset / 4 + rowGroup + 32 + lane % 8 / 4 + (lane / 8) * lda)][lane % 4];
    }
    vec4 left[4], right[4];
    if (panelMode == GEMM_SHORT_PANEL_PREFETCH) { loadInputs(rowGroup, colGroup, coordinate, bStart, 0, left, right); }
    for (uint start = 0; start < p.k; start += 16)
    {
        uint ping = start % 32;
        if (panelMode != GEMM_SHORT_PANEL_PREFETCH) { loadInputs(rowGroup, colGroup, coordinate, bStart, start, left, right); }
        [[unroll]] for (uint i = 0; i < 4; i++)
        {
            uint q = lane % 32, k = lane / 32 + i * 4;
            panel[(ping + k) * 64 + panelA + q] = left[i];
        }
        [[unroll]] for (uint i = 0; i < 4; ++i)
        {
            panel[(ping + 4 * loadK + i) * 64 + panelB + coordinate] = right[i];
        }
        if (extended)
        {
            tail[ping + lane / 8][lane % 8] = nextTail;
            uint nextK = start + 16;
            if (nextK >= p.k)
            {
                nextK = 0;
            }
            nextTail = PANEL_INPUT_A[VKDNN_INDEX(p.aOffset / 4 + rowGroup + 32 + lane % 8 / 4 + (nextK + lane / 8) * lda)][lane % 4];
        }
        barrier();
        [[dont_unroll]] for (uint block = 0; block < 16; block += steps)
        {
            [[unroll]] for (uint l = 0; l < steps; l++)
            {
                uint k = block + l;
                vec4 leftColumns = panel[(ping + k) * 64 + panelB + columnVector], rightColumns = panel[(ping + k) * 64 + panelB + (columnVector + 16)];
                // Accumulate the extra strip before reading the main row vectors.
                if (extended)
                {
                    sums[16] = fma(leftColumns, vec4(tail[ping + k][rowLane]), sums[16]);
                    upper[16] = fma(rightColumns, vec4(tail[ping + k][rowLane]), upper[16]);
                }
                // Reverse the order for the second pair. Each sum still visits K in order.
                vec4 values[4];
                [[unroll]] for (uint t = 0; t < 4; t++)
                {
                    values[t] = panel[(ping + k) * 64 + panelA + (rowLane + t * 8)];
                }
                [[unroll]] for (uint t = 0; t < 4; t++)
                {
                    accumulatePair(leftColumns.xy, values[t].xy, sums[4 * t + 0].xy, sums[4 * t + 1].xy);
                    accumulatePairReverse(leftColumns.zw, values[t].xy, sums[4 * t + 0].zw, sums[4 * t + 1].zw);
                    accumulatePair(rightColumns.xy, values[t].xy, upper[4 * t + 0].xy, upper[4 * t + 1].xy);
                    accumulatePairReverse(rightColumns.zw, values[t].xy, upper[4 * t + 0].zw, upper[4 * t + 1].zw);
                    accumulatePair(rightColumns.zw, values[t].zw, upper[4 * t + 2].zw, upper[4 * t + 3].zw);
                    accumulatePairReverse(rightColumns.xy, values[t].zw, upper[4 * t + 2].xy, upper[4 * t + 3].xy);
                    accumulatePair(leftColumns.zw, values[t].zw, sums[4 * t + 2].zw, sums[4 * t + 3].zw);
                    accumulatePairReverse(leftColumns.xy, values[t].zw, sums[4 * t + 2].xy, sums[4 * t + 3].xy);
                }
            }
        }
        // Repeat a valid fragment on the final iteration.
        if (panelMode == GEMM_SHORT_PANEL_PREFETCH) { loadInputs(rowGroup, colGroup, coordinate, bStart, min(start + 16, p.k - 16), left, right); }
    }

#ifdef VKDNN_PANEL_BIAS
    vec4 biasVec[4];
    [[unroll]] for (uint v = 0; v < 4; v++)
    {
        biasVec[v] = bias[VKDNN_INDEX(p.strideA / 4 + rowGroup + rowLane + 8 * v)];
    }
#endif
    // Transpose the register blocks into column-major vectors.
    [[unroll]] for (uint j = 0; j < 2; j++)
    {
        [[unroll]] for (uint i = 0; i < 4; i++)
        {
            uint y = 4 * (colGroup + columnVector + 16 * j) + i;
#ifdef VKDNN_PANEL_BIAS
            if (panelMode == GEMM_SHORT_PANEL_TAIL && y >= p.n) { continue; }
#endif
            [[unroll]] for (uint v = 0; v < 4; v++)
            {
                uint x = rowGroup + rowLane + 8 * v;
                uint idx = p.cOffset / 4 + x + y * ldc;
                vec4 sum;
                [[unroll]] for (uint z = 0; z < 4; z++)
                {
                    sum[z] = j == 0 ? sums[4 * v + z][i] : upper[4 * v + z][i];
                }
                precise vec4 val = p.alpha * sum;
#ifdef VKDNN_PANEL_BIAS
                val += biasVec[v];
#else
                if (panelMode == GEMM_SHORT_PANEL_BETA)
                {
                    val += p.beta * c[VKDNN_INDEX(idx)];
                }
#endif
                c[VKDNN_INDEX(idx)] = val;
            }
            if (extended)
            {
                uint x = rowGroup + 32 + rowLane / 4;
                uint idx = p.cOffset / 4 + x + y * ldc;
                precise float val = p.alpha * (j == 0 ? sums[16][i] : upper[16][i]);
#ifdef VKDNN_PANEL_BIAS
                val += bias[VKDNN_INDEX(p.strideA / 4 + x)][rowLane % 4];
#else
                if (panelMode == GEMM_SHORT_PANEL_BETA)
                {
                    val += p.beta * c[VKDNN_INDEX(idx)][rowLane % 4];
                }
#endif
                c[VKDNN_INDEX(idx)][rowLane % 4] = val;
            }
        }
    }
}

void main()
{
    // Full 128-row grids have no strips. On compressed grids each of the
    // first few panels takes eight extra rows, up to 136 rows per panel.
    uint index = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint row = gl_NumWorkGroups.y > gl_NumWorkGroups.x ? gl_WorkGroupID.x : index / gl_NumWorkGroups.y;
    uint colGroup = (gl_NumWorkGroups.y > gl_NumWorkGroups.x ? gl_WorkGroupID.y : index % gl_NumWorkGroups.y) * 32;
#ifdef VKDNN_PANEL_BIAS
    computePanel(row * 32, colGroup, false, 1);
#else
    uint strips = (p.m - gl_NumWorkGroups.x * 128) / 8;
    if (panelMode != GEMM_SHORT_PANEL_PREFETCH && row < strips)
    {
        computePanel(row * 34, colGroup, true, 1);
    }
    else
    {
        if (panelMode == GEMM_SHORT_PANEL_FULL || panelMode == GEMM_SHORT_PANEL_PREFETCH) { computePanel(row * 32 + strips * 2, colGroup, false, 1); }
        else
        {
            computePanel(row * 32 + strips * 2, colGroup, false, 2);
        }
    }
#endif
}
#undef PANEL_INPUT_A
#undef PANEL_INPUT_B
#endif
