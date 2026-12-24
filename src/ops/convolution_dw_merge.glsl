#ifndef VKDNN_CONVOLUTION_DW_MERGE_GLSL
#define VKDNN_CONVOLUTION_DW_MERGE_GLSL
#include "indexing.glsl"
#include "shader_constants.h"
// Both producers write partition-major partials. Only the final weight
// index differs when the producer groups coefficients by spatial tap.
layout(local_size_x = 64) in;
layout(set = 0, binding = 0, std430) readonly buffer Partial { float partial[]; };
layout(set = 0, binding = 2, std430) buffer Output { float y[]; };
layout(push_constant) uniform Params
{
    uint count, c, h, w, k, fc, kh, kw, oh, ow;
    uint ph, pw, sh, sw, dh, dw, groups, mode;
    uint aOffset, bOffset, cOffset;
    float alpha, beta;
    uint op, n, nan;
    float gamma, delta;
}
p;
bool nanBits(float value) { return (floatBitsToUint(value) & 0x7fffffffu) > 0x7f800000u; }
void main()
{
    uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (group > (p.count - 1) / 64) { return; }
    uint index = group * 64 + gl_LocalInvocationID.x;
    if (index >= p.count) { return; }
    float sum = 0;
    for (uint part = 0; part < p.nan; ++part) { sum += partial[VKDNN_INDEX(part * p.count + index)]; }
#ifdef VKDNN_TAP_MAJOR
    uint plane = p.count / 9;
    uint dst = p.cOffset + (index % plane) * 9 + index / plane;
#else
    uint dst = p.cOffset + index;
#endif
    float result = p.alpha * sum;
    if (p.beta != 0) { result += p.beta * y[VKDNN_INDEX(dst)]; }
    y[VKDNN_INDEX(dst)] = nanBits(result) || nanBits(p.alpha) || nanBits(p.beta) ? uintBitsToFloat(0x7fc00000u) : result;
}

#endif
