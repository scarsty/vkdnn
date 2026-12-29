#ifndef BFLOAT16_GLSL
#define BFLOAT16_GLSL

uvec4 narrowBf16(uvec4 bits)
{
    uvec4 rounded = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
    return mix(rounded, uvec4(0x7fffu), greaterThan(bits & 0x7fffffffu, uvec4(0x7f800000u)));
}

vec4 unpackBfloat16(uvec2 words)
{
    return uintBitsToFloat(uvec4(words.x << 16, words.x & 0xffff0000u, words.y << 16, words.y & 0xffff0000u));
}

uvec2 packBfloat16(vec4 values)
{
    uvec4 bits = narrowBf16(floatBitsToUint(values));
    return bits.xz | (bits.yw << 16);
}

#endif
