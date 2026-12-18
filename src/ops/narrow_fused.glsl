layout(local_size_x = 256) in;
layout(constant_id = 0) const uint path = 1;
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

// Each half holds 16 transform components for eight channels and 32 tiles or filters.
shared float buf[8192];
vec4 F(vec4 v) { return vec4(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w); }
vec4 G(vec3 v) { return vec4(v.x, (v.x + v.y + v.z) * .5, (v.x - v.y + v.z) * .5, v.z); }
vec2 H(vec4 v) { return vec2(v.x + v.y + v.z, v.y - v.z - v.w); }
// Recompute exceptional results so a nonfinite tap cannot contaminate neighboring pixels.
float directValue(uint b, uint outCh, uint row, uint column)
{
    precise float t = 0;
    [[dont_unroll]] for (uint ic = 0; ic < p.c; ic++)
    {
        [[dont_unroll]] for (uint tap = 0; tap < 9; tap++)
        {
            uint yy = row + (tap / 3 - 1) * p.dh, xx = column + (tap % 3 - 1) * p.dw;
            if (yy < p.h && xx < p.w)
            {
                uint at = p.nan == 19 ? (ic * p.k + outCh) * 9 + 8 - tap : (outCh * p.c + ic) * 9 + tap;
                t += src[VKDNN_INDEX(p.aOffset + ((b * p.c + ic) * p.h + yy) * p.w + xx)] * w[VKDNN_INDEX(p.bOffset + (path == 6 ? b % p.groups * p.c * p.k * 9 : 0) + at)];
            }
        }
    }
    return t;
}
// Paths 5/6 fold groups into the batch. Path 8 emits channel slices, merged by path 7.
// Paths 1/2 use 32 filters per workgroup. Paths 3/4 use 16 and flatten the tile grid.
const bool slim = SLIM_TILE;
const uint width = slim ? 16 : 32;

layout(binding = 3) buffer Parts { float partial[]; };
void main()
{
    uint l = gl_LocalInvocationID.x, blocks = (p.k + width - 1) / width;
    if (path == 7)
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
            sum = directValue(pos / (p.k * p.w * p.h), pos / (p.w * p.h) % p.k, pos / p.w % p.h, pos % p.w);
        }
        precise float val = p.alpha * sum;
        if (p.beta != 0)
        {
            val += p.beta * dst[VKDNN_INDEX(p.cOffset + pos)];
        }
        dst[VKDNN_INDEX(p.cOffset + pos)] = val;
        return;
    }
    if (path == 1 || path == 3 || path == 5)
    {
        uint id = gl_WorkGroupID.x * 256 + l;
        uint inputCh = id / (blocks * width), outCh = id % (blocks * width);
        uint stride = ((p.c + 7) / 8) * 8, group = 0;
        if (path == 5)
        {
            group = inputCh / stride;
            inputCh %= stride;
        }
        if (group >= p.groups || inputCh >= stride)
        {
            return;
        }
        mat3x4 tmp;
        [[unroll]] for (uint j = 0; j < 3; j++)
        {
            vec3 v = vec3(0);
            [[unroll]] for (uint i = 0; i < 3; i++)
            {
                uint tap = j * 3 + i;
                if (outCh < p.k && inputCh < p.c)
                {
                    uint address = p.nan == 19 ? (inputCh * p.k + outCh) * 9 + 8 - tap : (outCh * p.c + inputCh) * 9 + tap;
                    v[i] = w[VKDNN_INDEX(p.bOffset + group * p.c * p.k * 9 + address)];
                }
            }
            tmp[j] = G(v);
        }
        mat4x3 u = transpose(tmp);
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            weight[VKDNN_INDEX(((group * stride + inputCh) * blocks + outCh / width) * (4 * width) + j * width + outCh % width)] = G(u[j]);
        }
        return;
    }
    uint stepX = slim ? p.dw : 1, stepY = slim ? p.dh : 1;
    uint b = gl_WorkGroupID.y / blocks, oc = gl_WorkGroupID.y % blocks;
    uint slice = 0, step = 8;
    if (path == 8)
    {
        slice = b / p.n;
        b %= p.n;
        step = 8 * p.sh;
    }
    uint tile = gl_WorkGroupID.x * 32 + l % 32;
    uint tx = 0, ty = 0;
    if (!slim && path != 6)
    {
        tx = gl_WorkGroupID.x % (p.w / 16) * 16;
        ty = gl_WorkGroupID.x / (p.w / 16) * 8;
    }
    uint s = l % 32, dx = tx + s % 8 * 2, dy = ty + s / 8 * 2;
    // Each group of 16 lanes multiplies one transform component.
    if (path == 6)
    {
        dx = tile % ((p.w + 1) / 2) * 2;
        dy = tile / ((p.w + 1) / 2) * 2;
    }
    uint part = l / 16, r = l % 4, col = l / 4 % 4;
    if (slim)
    {
        // Each transform stays within one residue class on both dilated axes.
        uint pitch = (p.w + 2 * p.dw - 1) / (2 * p.dw) * p.dw;
        uint sx = tile % pitch, sy = tile / pitch;
        dx = sx / p.dw * 2 * p.dw + sx % p.dw;
        dy = sy / p.dh * 2 * p.dh + sy % p.dh;
        r = l % 8;
        col = l / 8 % 2;
    }
    vec4 acc[8][2];
    [[unroll]] for (uint j = 0; j < 8; j++)
    {
        acc[j][0] = vec4(0);
        acc[j][1] = vec4(0);
    }
    for (uint base = slice * 8; base < p.c; base += step)
    {
        uint ic = base + l / 32;
        mat4 tmp;
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            uint row = dy + (j - 1) * stepY;
            vec4 v = vec4(0);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint xx = dx + (i - 1) * stepX;
                uint safe = ((b * p.c + min(ic, p.c - 1)) * p.h + min(row, p.h - 1)) * p.w + min(xx, p.w - 1);
                float sampleVal = src[VKDNN_INDEX(p.aOffset + safe)];
                v[i] = ic < p.c && row < p.h && xx < p.w ? sampleVal : 0;
            }
            tmp[j] = F(v);
        }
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
                vec4 fil = weight[VKDNN_INDEX(((ic + (path == 6 ? b % p.groups * ((p.c + 7) / 8) * 8 : 0)) * blocks + oc) * 128 + j * 32 + s)];
                [[unroll]] for (uint i = 0; i < 4; i++)
                {
                    // Swap banks between adjacent components to separate the two halves of a wave.
                    buf[(j * 4 + i) * 256 + (l ^ ((j * 4 + i) % 2 * 4))] = val[i];
                    buf[4096 + (j * 4 + i) * 256 + (l ^ ((j * 4 + i) % 2 * 4))] = fil[i];
                }
            }
        }
        if (slim)
        {
            [[unroll]] for (uint q = 0; q < 2; q++)
            {
                uint z = l + q * 256;
                vec4 fil = weight[VKDNN_INDEX(((base + z / 64) * blocks + oc) * 64 + z % 64)];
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
            uint bBase = 4096u + part * 256u + col * 8u;
            [[unroll]] for (uint k = 0; k < 8; k++)
            {
                uint a0 = aBase + k * 32u + swiz;
                uint a1 = aBase + k * 32u + (4u - swiz);
                vec4 av0 = vec4(buf[a0], buf[a0 + 1u], buf[a0 + 2u], buf[a0 + 3u]);
                vec4 av1 = vec4(buf[a1], buf[a1 + 1u], buf[a1 + 2u], buf[a1 + 3u]);
                uint b0 = bBase + k * 32u + swiz;
                uint b1 = bBase + k * 32u + (4u - swiz);
                vec4 bv0 = vec4(buf[b0], buf[b0 + 1u], buf[b0 + 2u], buf[b0 + 3u]);
                vec4 bv1 = vec4(buf[b1], buf[b1 + 1u], buf[b1 + 2u], buf[b1 + 3u]);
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
    [[unroll]] for (uint pass = 0; pass < 2; pass++)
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
            [[unroll]] for (uint j = 0; j < 4; j++)
            {
                [[unroll]] for (uint i = 0; i < 8; i++)
                {
                    buf[(part * 16 + col * 4 + j) * 32 + ((r * 8 + i) ^ (col + 4 * (part % 2)))] = acc[pass * 4 + j][i / 4][i % 4];
                }
            }
        }
        barrier();
        [[unroll]] for (uint q = 0; q < 2; q++)
        {
            uint ch = l / 32 + 8 * q;
            uint outCh = slim ? oc * 16 + ch : oc * 32 + ch / 4 * 8 + pass * 4 + ch % 4;
            mat4x2 v;
            [[unroll]] for (uint j = 0; j < 4; j++)
            {
                vec4 z;
                [[unroll]] for (uint i = 0; i < 4; i++) { z[i] = slim ? buf[((j * 4 + i) * 16 + ch) * 32 + (s ^ ((ch % 2 + i % 2 * 2) * 8))] : buf[((j * 4 + i) * 16 + ch) * 32 + (s ^ (ch / 4 + 4 * (i % 2)))]; }
                v[j] = H(z);
            }
            mat2x4 a = transpose(v);
            [[unroll]] for (uint j = 0; j < 2; j++)
            {
                vec2 z = H(a[j]);
                [[unroll]] for (uint i = 0; i < 2; i++)
                {
                    uint addr = p.cOffset + ((b * p.k + outCh) * p.h + dy + j * stepY) * p.w + dx + i * stepX;
                    if (outCh < p.k && ((!slim && path != 6) || (dx + i * stepX < p.w && dy + j * stepY < p.h)))
                    {
                        if (path == 8)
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
