#include "shader_constants.h"
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint path = NARROW_PATH_FILTER;
layout(binding = 0, std430) readonly buffer Input { float src[]; };
layout(binding = 1, std430) readonly buffer Kernel { float w[]; };
layout(binding = 2, std430) buffer Output { float dst[]; };
layout(binding = 3, std430) buffer Scratch { vec4 weight[]; };
layout(push_constant) uniform Params
{
    uint count, c, h, w, k, fc, kh, kw, oh, ow, ph, pw, sh, sw, dh, dw, groups, mode, aOffset, bOffset, cOffset;
    float alpha, beta;
    uint op, n, nan;
}
p;

// A panel holds 16 transform components for eight channels and 32 tiles or filters.
#ifdef VKDNN_STREAM_FILTER
layout(constant_id = 1) const uint imagesPerGrid = 1;
shared float buf[4096];
#else
shared float buf[8192];
#endif
vec4 F(vec4 v) { return vec4(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w); }
#ifdef WINOGRAD_PAIRS
const uint outputSide = 3;
#ifdef WINOGRAD_SAMPLED
// Pair taps two positions apart, interleaving even and odd origins.
uvec2 pairOrigin(uint pair)
{
    uint columns = (p.kw + 3) / 4 + (p.kw + 2) / 4;
    uvec2 cell = uvec2(pair % columns, pair / columns);
    return (cell / 2) * 4 + cell % 2;
}
#endif
#if defined(WINOGRAD_PHASE) || defined(WINOGRAD_SAMPLED)
const uint spacing = 2;
#else
const uint spacing = 1;
#endif
vec4 G(vec2 v) { return vec4(v.x, (v.x + v.y) * .5, (v.x - v.y) * .5, v.y); }
vec3 H(vec4 v) { return vec3(v.x + v.y + v.z, v.y - v.z, v.y + v.z - v.w); }
uint pairWeight(uint ic, uint oc, uint tap)
{
    uint area = p.kh * p.kw;
    if (p.nan == WINOGRAD_WEIGHTS_DX) { return (ic * p.k + oc) * area + area - 1 - tap; }
    return (oc * p.fc + ic) * area + tap;
}
#else
const uint outputSide = 2;
#ifdef WINOGRAD_TRIPLETS
const uint spacing = 1;
#endif
vec4 G(vec3 v) { return vec4(v.x, (v.x + v.y + v.z) * .5, (v.x - v.y + v.z) * .5, v.z); }
vec2 H(vec4 v) { return vec2(v.x + v.y + v.z, v.y - v.z - v.w); }
#endif
// Recompute exceptional results so a nonfinite tap cannot contaminate neighboring pixels.
float directValue(uint b, uint outCh, uint row, uint column)
{
    precise float t = 0;
#if defined(WINOGRAD_PAIRS) || defined(WINOGRAD_TRIPLETS)
    [[dont_unroll]] for (uint ic = 0; ic < p.fc; ic++)
    {
        [[dont_unroll]] for (uint tap = 0; tap < p.kh * p.kw; tap++)
        {
            uint yy = row + tap / p.kw * p.dh - p.ph, xx = column + tap % p.kw * p.dw - p.pw;
#ifdef WINOGRAD_SAMPLED
            yy += row;
            xx += column;
#else
            if (yy % spacing != 0 || xx % spacing != 0) { continue; }
            yy /= spacing;
            xx /= spacing;
#endif
            if (yy < p.h && xx < p.w)
            {
#ifdef WINOGRAD_TRIPLETS
                uint at = (outCh * p.fc + ic) * p.kh * p.kw + tap;
#else
                uint at = pairWeight(ic, outCh, tap);
#endif
#ifdef WINOGRAD_GROUPED_PAIRS
                at += b % p.groups * p.fc * p.k * p.kh * p.kw;
#endif
                t += src[VKDNN_INDEX(p.aOffset + ((b * p.fc + ic) * p.h + yy) * p.w + xx)] * w[VKDNN_INDEX(p.bOffset + at)];
            }
        }
    }
#else
    [[dont_unroll]] for (uint ic = 0; ic < p.c; ic++)
    {
        [[dont_unroll]] for (uint tap = 0; tap < 9; tap++)
        {
            uint yy = row + tap / 3 * p.dh - p.ph, xx = column + tap % 3 * p.dw - p.pw;
            if (yy < p.h && xx < p.w)
            {
                uint at = p.nan == WINOGRAD_WEIGHTS_DX ? (ic * p.k + outCh) * 9 + 8 - tap : (outCh * p.c + ic) * 9 + tap;
                t += src[VKDNN_INDEX(p.aOffset + ((b * p.c + ic) * p.h + yy) * p.w + xx)] * w[VKDNN_INDEX(p.bOffset + (path == NARROW_PATH_GROUP_FORWARD ? b % p.groups * p.c * p.k * 9 : 0) + at)];
            }
        }
    }
#endif
    return t;
}
// Paths 5/6 fold groups into the batch. Path 8 emits channel slices, merged by path 7.
// Paths 1/2 use 32 filters per workgroup. Paths 3/4 use 16 and flatten the tile grid.
const bool slim = SLIM_TILE;
#ifdef VKDNN_EXTENDED_FILTER
const uint width = 36;
#else
const uint width = slim ? 16 : 32;
#endif

layout(binding = 3) buffer Parts { float partial[]; };
void main()
{
    uint l = gl_LocalInvocationID.x, blocks = (p.k + width - 1) / width;
    if (path == NARROW_PATH_MERGE)
    {
        uint pos = gl_WorkGroupID.x * 256 + l;
        if (pos >= p.count)
        {
            return;
        }
        float sum = 0;
        for (uint j = 0; j < p.sh; j++)
        {
            sum += partial[VKDNN_INDEX(p.sw + j * p.count + pos)];
        }
        if (isnan(sum) || isinf(sum))
        {
#ifdef WINOGRAD_GROUPED_PAIRS
            sum = directValue(pos / (p.k * p.ow * p.oh), pos / (p.ow * p.oh) % p.k, pos / p.ow % p.oh, pos % p.ow);
#else
            sum = directValue(pos / (p.k * p.w * p.h), pos / (p.w * p.h) % p.k, pos / p.w % p.h, pos % p.w);
#endif
        }
        precise float val = p.alpha * sum;
        if (p.beta != 0)
        {
            val += p.beta * dst[VKDNN_INDEX(p.cOffset + pos)];
        }
        dst[VKDNN_INDEX(p.cOffset + pos)] = val;
        return;
    }
    if (path == NARROW_PATH_FILTER || path == NARROW_PATH_FILTER_SLIM || path == NARROW_PATH_GROUP_FILTER)
    {
        uint id = gl_WorkGroupID.x * 256 + l;
        uint inputCh = id / (blocks * width), outCh = id % (blocks * width);
        uint stride = ((p.c + 7) / 8) * 8, group = 0;
#ifdef WINOGRAD_GROUPED_PAIRS
        // Keep eight adjacent channels of a single filter panel together.
        if (path == NARROW_PATH_FILTER)
        {
            inputCh = id / (blocks * width * 8) * 8 + id / width % 8;
            outCh = id / (width * 8) % blocks * width + id % width;
        }
#else
        if (path == NARROW_PATH_GROUP_FILTER)
#endif
        {
            group = inputCh / stride;
            inputCh %= stride;
        }
        if (group >= p.groups || inputCh >= stride)
        {
            return;
        }
#ifdef WINOGRAD_PAIRS
        uint pair = inputCh / p.fc;
#ifdef WINOGRAD_SAMPLED
        uvec2 origin = pairOrigin(pair);
        uint firstY = origin.y, firstX = origin.x;
#else
#ifdef WINOGRAD_GROUPED_PAIRS
        uint across = (p.kw + 1) / 2;
        uint firstY = pair / across * 2;
        uint firstX = pair % across * 2;
#else
        uint across = (p.kw + 2 * spacing - 1 - group % spacing) / (2 * spacing);
        uint firstY = pair / across * 2 * spacing + group / spacing;
        uint firstX = pair % across * 2 * spacing + group % spacing;
#endif
#endif
        mat2x4 tmp;
        [[unroll]] for (uint j = 0; j < 2; j++)
        {
            vec2 v = vec2(0);
            if (outCh < p.k && inputCh < p.c)
            {
                [[unroll]] for (uint i = 0; i < 2; i++)
                {
                    if (firstY + j * spacing < p.kh && firstX + i * spacing < p.kw)
                    {
                        uint at = pairWeight(inputCh % p.fc, outCh, (firstY + j * spacing) * p.kw + firstX + i * spacing);
#ifdef WINOGRAD_GROUPED_PAIRS
                        at += group * p.fc * p.k * p.kh * p.kw;
#endif
                        v[i] = w[VKDNN_INDEX(p.bOffset + at)];
                    }
                }
            }
            tmp[j] = G(v);
        }
        mat4x2 u = transpose(tmp);
#else
        mat3x4 tmp;
        [[unroll]] for (uint j = 0; j < 3; j++)
        {
            vec3 v = vec3(0);
            [[unroll]] for (uint i = 0; i < 3; i++)
            {
#ifdef WINOGRAD_TRIPLETS
                // Four disjoint subfilters contribute to each 2x2 output tile.
                uint block = inputCh / p.fc;
                uint y = block / 2 * 3 + j, x = block % 2 * 3 + i;
                if (outCh < p.k && inputCh < p.c && y < p.kh && x < p.kw)
                {
                    uint address = ((outCh * p.fc + inputCh % p.fc) * p.kh + y) * p.kw + x;
                    v[i] = w[VKDNN_INDEX(p.bOffset + address)];
                }
#else
                uint tap = j * 3 + i;
                if (outCh < p.k && inputCh < p.c)
                {
                    uint address = p.nan == WINOGRAD_WEIGHTS_DX ? (inputCh * p.k + outCh) * 9 + 8 - tap : (outCh * p.c + inputCh) * 9 + tap;
                    v[i] = w[VKDNN_INDEX(p.bOffset + group * p.c * p.k * 9 + address)];
                }
#endif
            }
            tmp[j] = G(v);
        }
        mat4x3 u = transpose(tmp);
#endif
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
#ifdef VKDNN_STREAM_FILTER
            // Place eight adjacent filters in two vectors per component.
            // Each half-wave reads the same component for four tile rows.
            vec4 column = G(u[j]);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint at = ((group * blocks + outCh / width) * 16 + j * 4 + i) * stride + inputCh;
#ifdef VKDNN_EXTENDED_FILTER
                // Keep the first 32 weights aligned and store one extra vector per component after them.
                uint offset = outCh % width;
                uint tail = p.groups * blocks * 16 * stride * 32;
                uint dstIndex = offset < 32 ? at * 32 + offset : tail + at * 4 + offset - 32;
                partial[VKDNN_INDEX(dstIndex)] = column[i];
#else
                partial[VKDNN_INDEX(at * 32 + outCh % 32)] = column[i];
#endif
            }
#else
            weight[VKDNN_INDEX(((group * stride + inputCh) * blocks + outCh / width) * (4 * width) + j * width + outCh % width)] = G(u[j]);
#endif
        }
        return;
    }
#ifdef WINOGRAD_GROUPED_PAIRS
    const bool fullTile = false;
#else
    const bool fullTile = !slim && path != NARROW_PATH_GROUP_FORWARD;
#endif
    uint stepX = slim ? p.dw : 1, stepY = slim ? p.dh : 1;
    uint b = gl_WorkGroupID.y / blocks, oc = gl_WorkGroupID.y % blocks;
    uint slice = 0, step = 8;
    if (path == NARROW_PATH_SLICED)
    {
#ifdef WINOGRAD_GROUPED_PAIRS
        slice = b / p.groups;
        b %= p.groups;
#else
        slice = b / p.n;
        b %= p.n;
#endif
        step = 8 * p.sh;
    }
    uint tile = gl_WorkGroupID.x * 32 + l % 32;
    uint tx = 0, ty = 0;
    if (fullTile)
    {
        tx = gl_WorkGroupID.x % (p.w / 16) * 16;
        ty = gl_WorkGroupID.x / (p.w / 16) * 8;
    }
    uint s = l % 32, dx = tx + s % 8 * 2, dy = ty + s / 8 * 2;
    if (path == NARROW_PATH_GROUP_FORWARD)
    {
#ifdef VKDNN_STREAM_FILTER
        // Consecutive images share a filter group. Keep the last partial wave in bounds.
        if (imagesPerGrid > 1)
        {
            uint perImage = ((p.ow + 1) / 2) * ((p.oh + 1) / 2);
            uint imageIndex = tile / perImage;
            b += min(imageIndex, imagesPerGrid - 1) * p.groups;
            tile = imageIndex < imagesPerGrid ? tile % perImage : perImage;
        }
#endif
        dx = tile % ((p.ow + outputSide - 1) / outputSide) * outputSide;
        dy = tile / ((p.ow + outputSide - 1) / outputSide) * outputSide;
    }
#ifdef WINOGRAD_PHASE
    uint phase = b % 4;
    uint across = (p.ow + 5) / 6;
    uint tilesPerImage = across * ((p.oh + 5) / 6);
    uint imageIndex = tile / tilesPerImage;
    b += min(imageIndex, p.n - 1) * 4;
    tile = imageIndex < p.n ? tile % tilesPerImage : tilesPerImage;
    stepX = stepY = spacing;
    dx = tile % across * 6 + (p.pw - phase % spacing) % spacing;
    dy = tile / across * 6 + (p.ph - phase / spacing) % spacing;
#elif defined(WINOGRAD_SAMPLED) || defined(WINOGRAD_PACKED)
    uint across = (p.ow + outputSide - 1) / outputSide;
    uint tilesPerImage = across * ((p.oh + outputSide - 1) / outputSide);
    uint imageIndex = tile / tilesPerImage;
#ifdef WINOGRAD_GROUPED_PAIRS
    b += min(imageIndex, p.n - 1) * p.groups;
#else
    b = min(imageIndex, p.n - 1);
#endif
    tile = imageIndex < p.n ? tile % tilesPerImage : tilesPerImage;
    dx = tile % across * outputSide;
    dy = tile / across * outputSide;
#endif
    uint part = l / 16, r = l % 4, col = l / 4 % 4;
    if (slim)
    {
#ifndef WINOGRAD_GROUPED_PAIRS
        // Each transform stays within one residue class on both dilated axes.
        uint pitch = (p.w + 2 * p.dw - 1) / (2 * p.dw) * p.dw;
        uint sx = tile % pitch, sy = tile / pitch;
        dx = sx / p.dw * 2 * p.dw + sx % p.dw;
        dy = sy / p.dh * 2 * p.dh + sy % p.dh;
#endif
        r = l % 8;
        col = l / 8 % 2;
    }
#ifdef VKDNN_EXTENDED_FILTER
    vec4 acc[9][2];
    acc[8][0] = acc[8][1] = vec4(0);
#else
    vec4 acc[8][2];
#endif
    [[unroll]] for (uint j = 0; j < 8; j++)
    {
        acc[j][0] = vec4(0);
        acc[j][1] = vec4(0);
    }
#ifdef WINOGRAD_PHASE
    // Odd filters have fewer pairs on the second residue of each axis.
    uint pairCols = (p.kw + 3 - phase % 2) / 4;
    uint pairRows = (p.kh + 3 - phase / 2) / 4;
    uint depth = pairCols * pairRows * p.fc;
#else
    uint depth = p.c;
#endif
    for (uint base = slice * 8; base < depth; base += step)
    {
        uint ic = base + l / 32;
#ifdef WINOGRAD_PAIRS
        uint pair = ic / p.fc;
#ifdef WINOGRAD_SAMPLED
        uvec2 origin = pairOrigin(pair);
        uint sy = dy * 2 + origin.y - p.ph;
        uint sx = dx * 2 + origin.x - p.pw;
        const uint sampleStep = 2;
        uint imageBase = b * p.fc;
#else
        const uint sampleStep = 1;
        uint imageBase = b / (spacing * spacing) * p.fc;
#ifndef WINOGRAD_PHASE
        uint pairCols = (p.kw + 2 * spacing - 1) / (2 * spacing);
#endif
        uint phaseId = b % (spacing * spacing);
        uint sy = uint(int(dy + phaseId / spacing - p.ph) / int(spacing)) + pair / pairCols * 2;
        uint sx = uint(int(dx + phaseId % spacing - p.pw) / int(spacing)) + pair % pairCols * 2;
#endif
        mat4 tmp;
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            vec4 v = vec4(0);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint row = sy + j * sampleStep, xx = sx + i * sampleStep;
                uint safe = ((imageBase + ic % p.fc) * p.h + min(row, p.h - 1)) * p.w + min(xx, p.w - 1);
                float sampleVal = src[VKDNN_INDEX(p.aOffset + safe)];
                v[i] = ic < depth && row < p.h && xx < p.w ? sampleVal : 0;
            }
            tmp[j] = F(v);
        }
#else
        mat4 tmp;
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            uint row = dy + j * stepY - p.ph;
            vec4 v = vec4(0);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint xx = dx + i * stepX - p.pw;
#ifdef WINOGRAD_TRIPLETS
                uint yy = row + ic / p.fc / 2 * 3;
                xx += ic / p.fc % 2 * 3;
                uint safe = ((b * p.fc + ic % p.fc) * p.h + min(yy, p.h - 1)) * p.w + min(xx, p.w - 1);
#else
                uint yy = row;
                uint safe = ((b * p.c + min(ic, p.c - 1)) * p.h + min(row, p.h - 1)) * p.w + min(xx, p.w - 1);
#endif
                float sampleVal = src[VKDNN_INDEX(p.aOffset + safe)];
                v[i] = ic < p.c && yy < p.h && xx < p.w ? sampleVal : 0;
            }
            tmp[j] = F(v);
        }
#endif
        tmp = transpose(tmp);
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            vec4 val = F(tmp[j]);
            if (slim)
            {
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    buf[(j * 4 + i) * 256 + (l ^ (i * 8))] = val[i];
                }
            }
            else
            {
#ifndef VKDNN_STREAM_FILTER
                vec4 fil = weight[VKDNN_INDEX(((ic + (path == NARROW_PATH_GROUP_FORWARD ? b % p.groups * ((p.c + 7) / 8) * 8 : 0)) * blocks + oc) * 128 + j * 32 + s)];
#endif
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    // Swap banks between adjacent components to separate the two halves of a wave.
                    buf[(j * 4 + i) * 256 + (l ^ ((j * 4 + i) % 2 * 4))] = val[i];
#ifndef VKDNN_STREAM_FILTER
                    buf[4096 + (j * 4 + i) * 256 + (l ^ ((j * 4 + i) % 2 * 4))] = fil[i];
#endif
                }
            }
        }
        if (slim)
        {
            [[unroll]] for (uint q = 0; q < 2; q++)
            {
                uint z = l + q * 256;
                uint inputCh = base + z / 64;
#ifdef WINOGRAD_GROUPED_PAIRS
                // Packed images retain the group index even across an image boundary.
                inputCh += b % p.groups * ((p.c + 7) / 8 * 8);
#endif
                vec4 fil = weight[VKDNN_INDEX((inputCh * blocks + oc) * 64 + z % 64)];
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    buf[4096 + (z / 16 % 4 * 4 + i) * 128 + z / 64 * 16 + (z % 16 ^ (i * 2))] = fil[i];
                }
            }
        }
        barrier();
        if (slim)
        {
            [[unroll]] for (uint k = 0; k < 8; k++)
            {
                vec4 a;
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    a[i] = buf[part * 256 + k * 32 + ((r + i * 8) ^ (part % 4 * 8))];
                }
                [[unroll]] for (uint j = 0; j < 8; j++)
                {
                    float coeff = buf[4096 + part * 128 + k * 16 + ((col + j * 2) ^ (part % 4 * 2))];
                    acc[j][0] = fma(a, vec4(coeff), acc[j][0]);
                }
            }
        }
        else
        {
            uint swiz = (part & 1u) * 4u;
            uint aBase = part * 256u + r * 8u;
#ifdef VKDNN_STREAM_FILTER
            // Limit the number of live coefficients and skip unused half panels.
            uint activeChannels = min(8u, p.c - base);
#ifdef WINOGRAD_GROUPED_PAIRS
            if (path == NARROW_PATH_SLICED) { activeChannels = 8u; }
#endif
            [[dont_unroll]] for (uint chunk = 0; chunk < activeChannels; chunk += 4)
            [[unroll]] for (uint t = 0; t < 4; t++)
            {
                uint k = chunk + t;
#else
            uint bBase = 4096u + part * 256u + col * 8u;
            [[unroll]] for (uint k = 0; k < 8; k++)
            {
#endif
                uint a0 = aBase + k * 32u + swiz;
                uint a1 = aBase + k * 32u + (4u - swiz);
                vec4 av0 = vec4(buf[a0], buf[a0 + 1u], buf[a0 + 2u], buf[a0 + 3u]);
                vec4 av1 = vec4(buf[a1], buf[a1 + 1u], buf[a1 + 2u], buf[a1 + 3u]);
#ifdef VKDNN_STREAM_FILTER
                uint stride = ((p.c + 7) / 8) * 8;
                uint at = (((b % p.groups * blocks + oc) * 16 + part) * stride + base + k) * 8 + col * 2;
                vec4 bv0 = weight[VKDNN_INDEX(at)];
                vec4 bv1 = weight[VKDNN_INDEX(at + 1)];
#ifdef VKDNN_EXTENDED_FILTER
                // Each column of lanes takes one more coefficient from the ninth vector.
                uint tail = p.groups * blocks * 16 * stride * 8;
                float extra = weight[VKDNN_INDEX(tail + at / 8)][col];
                acc[8][0] = fma(av0, vec4(extra), acc[8][0]);
                acc[8][1] = fma(av1, vec4(extra), acc[8][1]);
#endif
#else
                uint b0 = bBase + k * 32u + swiz;
                uint b1 = bBase + k * 32u + (4u - swiz);
                vec4 bv0 = vec4(buf[b0], buf[b0 + 1u], buf[b0 + 2u], buf[b0 + 3u]);
                vec4 bv1 = vec4(buf[b1], buf[b1 + 1u], buf[b1 + 2u], buf[b1 + 3u]);
#endif
                acc[0][0] = fma(av0, vec4(bv0.x), acc[0][0]);
                acc[0][1] = fma(av1, vec4(bv0.x), acc[0][1]);
                acc[1][0] = fma(av0, vec4(bv0.y), acc[1][0]);
                acc[1][1] = fma(av1, vec4(bv0.y), acc[1][1]);
                acc[2][0] = fma(av0, vec4(bv0.z), acc[2][0]);
                acc[2][1] = fma(av1, vec4(bv0.z), acc[2][1]);
                acc[3][0] = fma(av0, vec4(bv0.w), acc[3][0]);
                acc[3][1] = fma(av1, vec4(bv0.w), acc[3][1]);
                acc[4][0] = fma(av0, vec4(bv1.x), acc[4][0]);
                acc[4][1] = fma(av1, vec4(bv1.x), acc[4][1]);
                acc[5][0] = fma(av0, vec4(bv1.y), acc[5][0]);
                acc[5][1] = fma(av1, vec4(bv1.y), acc[5][1]);
                acc[6][0] = fma(av0, vec4(bv1.z), acc[6][0]);
                acc[6][1] = fma(av1, vec4(bv1.z), acc[6][1]);
                acc[7][0] = fma(av0, vec4(bv1.w), acc[7][0]);
                acc[7][1] = fma(av1, vec4(bv1.w), acc[7][1]);
            }
        }
        barrier();
    }
#ifdef WINOGRAD_PHASE
    b /= 4;
#endif
    // Exchange eight output channels at a time when only the image panel
    // uses shared memory. The original two-panel layout exchanges sixteen.
#ifdef VKDNN_STREAM_FILTER
    const uint perLane = 2;
#else
    const uint perLane = 4;
#endif
#ifdef VKDNN_EXTENDED_FILTER
    [[unroll]] for (uint pass = 0; pass < 5; pass++)
#else
    [[unroll]] for (uint pass = 0; pass < 8 / perLane; pass++)
#endif
    {
        if (slim && pass == 1)
        {
            break;
        }
        if (slim)
        {
            [[unroll]] for (uint j = 0; j < 8; j++)
            {
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    buf[(part * 16 + col + j * 2) * 32 + ((r + i * 8) ^ ((col + part % 2 * 2) * 8))] = acc[j][0][i];
                }
            }
        }
        else
        {
            [[unroll]] for (uint j = 0; j < perLane; j++)
            {
#ifdef VKDNN_EXTENDED_FILTER
                if (pass == 4 && j != 0) { continue; }
#endif
                [[unroll]] for (uint i = 0; i < 8; i++)
                {
                    buf[(part * (4 * perLane) + col * perLane + j) * 32 + ((r * 8 + i) ^ (col + 4 * (part % 2)))] = acc[pass * perLane + j][i / 4][i % 4];
                }
            }
        }
        barrier();
        [[unroll]] for (uint q = 0; q < perLane / 2; q++)
        {
            uint ch = l / 32 + 8 * q;
            uint outCh = slim ? oc * 16 + ch : oc * width + ch / perLane * 8 + pass * perLane + ch % perLane;
#ifdef VKDNN_EXTENDED_FILTER
            if (pass == 4)
            {
                if ((ch & 1) != 0) { continue; }
                outCh = oc * width + 32 + ch / 2;
            }
#endif
#ifdef WINOGRAD_PAIRS
            mat4x3 v;
#else
            mat4x2 v;
#endif
            [[unroll]] for (uint j = 0; j < 4; j++)
            {
                vec4 z;
                [[unroll]] for (uint i = 0; i < 4; i++) { z[i] = slim ? buf[((j * 4 + i) * 16 + ch) * 32 + (s ^ ((ch % 2 + i % 2 * 2) * 8))] : buf[((j * 4 + i) * (4 * perLane) + ch) * 32 + (s ^ (ch / perLane + 4 * (i % 2)))]; }
                v[j] = H(z);
            }
#ifdef WINOGRAD_PAIRS
            mat3x4 a = transpose(v);
#else
            mat2x4 a = transpose(v);
#endif
            [[unroll]] for (uint j = 0; j < outputSide; j++)
            {
#ifdef WINOGRAD_PAIRS
                vec3 z = H(a[j]);
#else
                vec2 z = H(a[j]);
#endif
                [[unroll]] for (uint i = 0; i < outputSide; i++)
                {
                    uint addr = p.cOffset + ((b * p.k + outCh) * p.oh + dy + j * stepY) * p.ow + dx + i * stepX;
                    if (outCh < p.k && (fullTile || (dx + i * stepX < p.ow && dy + j * stepY < p.oh)))
                    {
                        if (path == NARROW_PATH_SLICED)
                        {
                            partial[VKDNN_INDEX(p.sw + slice * p.count + addr - p.cOffset)] = z[i];
                            continue;
                        }
                        if ((floatBitsToUint(z[i]) & 0x7fffffffu) >= 0x7f800000u)
                        {
                            z[i] = directValue(b, outCh, dy + j * stepY, dx + i * stepX);
                        }
                        precise float val = p.alpha * z[i];
                        if (p.beta != 0)
                        {
                            val += p.beta * dst[VKDNN_INDEX(addr)];
                        }
                        dst[VKDNN_INDEX(addr)] = val;
                    }
                }
            }
        }
        barrier();
    }
}
