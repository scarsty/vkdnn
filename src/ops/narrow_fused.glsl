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
#if defined(WINOGRAD_TRIPLETS) || defined(WINOGRAD_SAMPLED)
layout(constant_id = 1) const uint filterSide = 0;
const uint imagesPerGrid = 1;
#else
layout(constant_id = 1) const uint imagesPerGrid = 1;
#endif
shared float buf[4096];
#else
shared float buf[8192];
#endif
layout(binding = 3) buffer Parts { float partial[]; };
#if defined(WINOGRAD_TRIPLETS) || defined(WINOGRAD_SAMPLED)
// Square filters can specialize the tap and channel addressing.
layout(constant_id = 2) const uint specializedChannels = 0;
#endif
// AMD can specialize the geometry of a transform. Other pipelines use the push constants.
layout(constant_id = 3) const uint fixedInputHeight = 0;
layout(constant_id = 4) const uint fixedInputWidth = 0;
layout(constant_id = 5) const uint fixedOutputHeight = 0;
layout(constant_id = 6) const uint fixedOutputWidth = 0;
layout(constant_id = 7) const uint fixedImageDepth = 0;
layout(constant_id = 8) const uint fixedOutputChannels = 0;
layout(constant_id = 9) const uint fixedGroupCount = 0;
layout(constant_id = 10) const uint fixedKernelHeight = 0;
layout(constant_id = 11) const uint fixedKernelWidth = 0;
layout(constant_id = 12) const uint fixedInputChannels = 0;
layout(constant_id = 13) const uint fixedSliceCount = 0;
uint inputHeight, inputWidth, outputHeight, outputWidth, imageDepth, outputChannels, groupCount, kernelHeight, kernelWidth, inputChannels, sliceCount;

vec4 F(vec4 v) { return vec4(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w); }
#ifdef WINOGRAD_PAIRS
const uint outputSide = 3;
#ifdef WINOGRAD_SAMPLED
// Pair taps two positions apart, interleaving even and odd origins.
uvec2 pairOrigin(uint pair)
{
    uint taps = filterSide != 0 ? filterSide : kernelWidth;
    uint columns = (taps + 3) / 4 + (taps + 2) / 4;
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
    uint area = kernelHeight * kernelWidth;
    if (p.nan == WINOGRAD_WEIGHTS_DX) { return (ic * outputChannels + oc) * area + area - 1 - tap; }
    return (oc * inputChannels + ic) * area + tap;
}
#else
const uint outputSide = 2;
#if defined(WINOGRAD_TRIPLETS) && defined(WINOGRAD_PHASE)
const uint spacing = 2;
#elif defined(WINOGRAD_TRIPLETS)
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
    [[dont_unroll]] for (uint ic = 0; ic < inputChannels; ic++)
    {
        [[dont_unroll]] for (uint tap = 0; tap < kernelHeight * kernelWidth; tap++)
        {
            uint yy = row + tap / kernelWidth * p.dh - p.ph, xx = column + tap % kernelWidth * p.dw - p.pw;
#if defined(WINOGRAD_SAMPLED) || defined(WINOGRAD_INTERLEAVED)
            yy += row;
            xx += column;
#else
            if (yy % spacing != 0 || xx % spacing != 0) { continue; }
            yy /= spacing;
            xx /= spacing;
#endif
            if (yy < inputHeight && xx < inputWidth)
            {
#ifdef WINOGRAD_TRIPLETS
                uint at = p.nan == WINOGRAD_WEIGHTS_DX ? (ic * outputChannels + outCh + 1) * kernelHeight * kernelWidth - 1 - tap : (outCh * inputChannels + ic) * kernelHeight * kernelWidth + tap;
#else
                uint at = pairWeight(ic, outCh, tap);
#endif
#ifdef WINOGRAD_GROUPED_PAIRS
                at += b % groupCount * inputChannels * outputChannels * kernelHeight * kernelWidth;
#endif
                t += src[VKDNN_INDEX(p.aOffset + ((b * inputChannels + ic) * inputHeight + yy) * inputWidth + xx)] * w[VKDNN_INDEX(p.bOffset + at)];
            }
        }
    }
#else
    [[dont_unroll]] for (uint ic = 0; ic < imageDepth; ic++)
    {
        [[dont_unroll]] for (uint tap = 0; tap < 9; tap++)
        {
            uint yy = row + tap / 3 * p.dh - p.ph, xx = column + tap % 3 * p.dw - p.pw;
            if (yy < inputHeight && xx < inputWidth)
            {
                uint at = p.nan == WINOGRAD_WEIGHTS_DX ? (ic * outputChannels + outCh) * 9 + 8 - tap : (outCh * imageDepth + ic) * 9 + tap;
                t += src[VKDNN_INDEX(p.aOffset + ((b * imageDepth + ic) * inputHeight + yy) * inputWidth + xx)] * w[VKDNN_INDEX(p.bOffset + (path == NARROW_PATH_GROUP_FORWARD ? b % groupCount * imageDepth * outputChannels * 9 : 0) + at)];
            }
        }
    }
#endif
    return t;
}
// Grouped paths fold groups into the batch. Slim panels use 16 filters and flatten the tile grid.
const bool slim = SLIM_TILE;
#ifdef VKDNN_EXTENDED_FILTER
const uint width = 36;
#else
const uint width = slim ? 16 : 32;
#endif

#ifdef WINOGRAD_SINGLE_PANEL
layout(binding = 0, std430) readonly buffer InputPairs { vec2 middle[]; };
layout(binding = 2, std430) buffer OutputPairs { vec2 pairedResult[]; };
#endif
void main()
{
    inputHeight = fixedInputHeight != 0 ? fixedInputHeight : p.h;
    inputWidth = fixedInputHeight != 0 ? fixedInputWidth : p.w;
    outputHeight = fixedInputHeight != 0 ? fixedOutputHeight : p.oh;
    outputWidth = fixedInputHeight != 0 ? fixedOutputWidth : p.ow;
    imageDepth = fixedInputHeight != 0 ? fixedImageDepth : p.c;
    outputChannels = fixedInputHeight != 0 ? fixedOutputChannels : p.k;
    groupCount = fixedInputHeight != 0 ? fixedGroupCount : p.groups;
    kernelHeight = fixedInputHeight != 0 ? fixedKernelHeight : p.kh;
    kernelWidth = fixedInputHeight != 0 ? fixedKernelWidth : p.kw;
    inputChannels = fixedInputHeight != 0 ? fixedInputChannels : p.fc;
    sliceCount = fixedInputHeight != 0 ? fixedSliceCount : p.sh;

    uint filterChannels = inputChannels, transformDepth = imageDepth, filterWidth = kernelWidth, filterHeight = kernelHeight;
    uint weightDirection = p.nan, padX = p.pw, padY = p.ph;
#ifdef WINOGRAD_SAMPLED
    if (filterSide != 0)
    {
        filterChannels = specializedChannels;
        filterWidth = filterSide;
        filterHeight = filterSide;
        const uint pairsPerSide = (filterSide + 3) / 4 + (filterSide + 2) / 4;
        transformDepth = pairsPerSide * pairsPerSide * specializedChannels;
    }
#endif
#ifdef WINOGRAD_TRIPLETS
    if (filterSide != 0)
    {
        filterChannels = specializedChannels;
        filterWidth = filterSide;
        filterHeight = filterSide;
        // Unsplit valid gradients use the reversed padding supplied by the host.
        if (path == NARROW_PATH_SLICED)
        {
            padX = filterSide / 2;
            padY = filterSide / 2;
        }
#ifdef WINOGRAD_PHASE
        const uint blocksPerSide = 1;
#else
        const uint blocksPerSide = (filterSide + 2) / 3;
#endif
        transformDepth = blocksPerSide * blocksPerSide * specializedChannels;
    }
#endif
    uint l = gl_LocalInvocationID.x, blocks = (outputChannels + width - 1) / width;
    if (path == NARROW_PATH_MERGE)
    {
        uint pos = gl_WorkGroupID.x * 256 + l;
        if (pos >= p.count)
        {
            return;
        }
        float sum = 0;
        for (uint j = 0; j < sliceCount; j++)
        {
            sum += partial[VKDNN_INDEX(p.sw + j * p.count + pos)];
        }
        if (isnan(sum) || isinf(sum))
        {
#ifdef WINOGRAD_GROUPED_PAIRS
            sum = directValue(pos / (outputChannels * outputWidth * outputHeight), pos / (outputWidth * outputHeight) % outputChannels, pos / outputWidth % outputHeight, pos % outputWidth);
#else
            sum = directValue(pos / (outputChannels * inputWidth * inputHeight), pos / (inputWidth * inputHeight) % outputChannels, pos / inputWidth % inputHeight, pos % inputWidth);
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
        uint stride = ((transformDepth + 7) / 8) * 8, group = 0;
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
        if (group >= groupCount || inputCh >= stride)
        {
            return;
        }
#ifdef WINOGRAD_PAIRS
        uint pair = inputCh / filterChannels;
#ifdef WINOGRAD_SAMPLED
        uvec2 origin = pairOrigin(pair);
        uint firstY = origin.y, firstX = origin.x;
#else
#ifdef WINOGRAD_GROUPED_PAIRS
        uint across = (filterWidth + 1) / 2;
        uint firstY = pair / across * 2;
        uint firstX = pair % across * 2;
#else
#ifdef WINOGRAD_PHASE_COLUMNS
        // The second half of the panel holds odd filter columns for even output positions.
        uint across = (filterWidth + 3) / 4;
        uint firstY = pair / across * 2 * spacing + group;
        uint firstX = pair % across * 2 * spacing + outCh / (width / 2);
#else
        uint across = (filterWidth + 2 * spacing - 1 - group % spacing) / (2 * spacing);
        uint firstY = pair / across * 2 * spacing + group / spacing;
        uint firstX = pair % across * 2 * spacing + group % spacing;
#endif
#endif
#endif
        mat2x4 tmp;
        [[unroll]] for (uint j = 0; j < 2; j++)
        {
            vec2 v = vec2(0);
#ifdef WINOGRAD_PHASE_COLUMNS
            if (outCh % (width / 2) < outputChannels && inputCh < transformDepth)
#else
            if (outCh < outputChannels && inputCh < transformDepth)
#endif
            {
                [[unroll]] for (uint i = 0; i < 2; i++)
                {
                    if (firstY + j * spacing < filterHeight && firstX + i * spacing < filterWidth)
                    {
#ifdef WINOGRAD_PHASE_COLUMNS
                        uint at = pairWeight(inputCh % filterChannels, outCh % (width / 2), (firstY + j * spacing) * filterWidth + firstX + i * spacing);
#else
                        uint at = pairWeight(inputCh % filterChannels, outCh, (firstY + j * spacing) * filterWidth + firstX + i * spacing);
#endif
#ifdef WINOGRAD_GROUPED_PAIRS
                        at += group * filterChannels * outputChannels * filterHeight * filterWidth;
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
                // Partition the rectangle into disjoint 3x3 subfilters for each 2x2 output tile.
                uint block = inputCh / filterChannels;
#ifdef WINOGRAD_INTERLEAVED
#ifdef WINOGRAD_WIDE_PHASES
                // Each 6x6 region contributes four zero-padded 3x3 filters.
                uint across = (filterWidth + 5) / 6 + (filterWidth + 4) / 6;
                uint row = block / across, col = block % across;
                uint y = row / 2 * 6 + row % 2 + j * 2, x = col / 2 * 6 + col % 2 + i * 2;
#else
                uint y = block / 2 + j * 2, x = block % 2 + i * 2;
#endif
#elif defined(WINOGRAD_PHASE)
#ifdef WINOGRAD_PHASE_COLUMNS
                uint across = (filterWidth + 5) / 6;
                uint y = block / across * 6 + group + j * 2, x = block % across * 6 + outCh / (width / 2) + i * 2;
#else
                uint y = group / 2 + j * 2, x = group % 2 + i * 2;
#endif
#else
                uint y = block / ((filterWidth + 2) / 3) * 3 + j, x = block % ((filterWidth + 2) / 3) * 3 + i;
#endif
#ifdef WINOGRAD_PHASE_COLUMNS
                uint filterIndex = outCh % (width / 2);
#else
                uint filterIndex = outCh;
#endif
                if (filterIndex < outputChannels && inputCh < transformDepth && y < filterHeight && x < filterWidth)
                {
                    uint address = ((outCh * filterChannels + inputCh % filterChannels) * filterHeight + y) * filterWidth + x;
                    if (weightDirection == WINOGRAD_WEIGHTS_DX)
                    {
                        address = ((inputCh % filterChannels) * outputChannels + filterIndex) * (filterHeight * filterWidth) + (filterHeight - 1 - y) * filterWidth + (filterWidth - 1 - x);
                    }
#ifdef WINOGRAD_PHASE
                    v[i] = w[VKDNN_INDEX(p.bOffset + address)];
#else
                    v[i] = w[VKDNN_INDEX(p.bOffset + group * filterChannels * outputChannels * filterHeight * filterWidth + address)];
#endif
                }
#else
                uint tap = j * 3 + i;
                if (outCh < outputChannels && inputCh < transformDepth)
                {
                    uint address = weightDirection == WINOGRAD_WEIGHTS_DX ? (inputCh * outputChannels + outCh) * 9 + 8 - tap : (outCh * transformDepth + inputCh) * 9 + tap;
                    v[i] = w[VKDNN_INDEX(p.bOffset + group * transformDepth * outputChannels * 9 + address)];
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
                uint tail = groupCount * blocks * 16 * stride * 32;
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
        slice = b / groupCount;
        b %= groupCount;
#else
        slice = b / p.n;
        b %= p.n;
#endif
        step = 8 * sliceCount;
    }
    uint tile = gl_WorkGroupID.x * 32 + l % 32;
    uint tx = 0, ty = 0;
    if (fullTile)
    {
        tx = gl_WorkGroupID.x % (inputWidth / 16) * 16;
        ty = gl_WorkGroupID.x / (inputWidth / 16) * 8;
    }
    uint s = l % 32, dx = tx + s % 8 * 2, dy = ty + s / 8 * 2;
    if (path == NARROW_PATH_GROUP_FORWARD)
    {
#ifdef VKDNN_STREAM_FILTER
        // Consecutive images share a filter group. Keep the last partial wave in bounds.
        if (imagesPerGrid > 1)
        {
            uint perImage = ((outputWidth + 1) / 2) * ((outputHeight + 1) / 2);
            uint imageIndex = tile / perImage;
            b += min(imageIndex, imagesPerGrid - 1) * groupCount;
            tile = imageIndex < imagesPerGrid ? tile % perImage : perImage;
        }
#endif
        dx = tile % ((outputWidth + outputSide - 1) / outputSide) * outputSide;
        dy = tile / ((outputWidth + outputSide - 1) / outputSide) * outputSide;
    }
#ifdef WINOGRAD_PHASE
#ifdef WINOGRAD_PHASE_COLUMNS
    uint phase = b % 2 * 2;
#else
    uint phase = b % 4;
#endif
#ifdef WINOGRAD_PHASE_COLUMNS
    // With even reversed padding the odd taps start one column before the image.
    uint across = (outputWidth + outputSide * 2 - padX % 2) / (outputSide * 2);
#else
    uint across = (outputWidth + outputSide * 2 - 1) / (outputSide * 2);
#endif
    uint tilesPerImage = across * ((outputHeight + outputSide * 2 - 1) / (outputSide * 2));
    uint imageIndex = tile / tilesPerImage;
#ifdef WINOGRAD_PHASE_COLUMNS
    b += min(imageIndex, p.n - 1) * 2;
#else
    b += min(imageIndex, p.n - 1) * 4;
#endif
    tile = imageIndex < p.n ? tile % tilesPerImage : tilesPerImage;
    stepX = stepY = spacing;
    dx = tile % across * (outputSide * 2) + (padX - phase % spacing) % spacing;
    dy = tile / across * (outputSide * 2) + (padY - phase / spacing) % spacing;
#elif defined(WINOGRAD_SAMPLED) || defined(WINOGRAD_PACKED)
    uint across = (outputWidth + outputSide - 1) / outputSide;
    uint tilesPerImage = across * ((outputHeight + outputSide - 1) / outputSide);
    uint imageIndex = tile / tilesPerImage;
#ifdef WINOGRAD_GROUPED_PAIRS
    b += min(imageIndex, p.n - 1) * groupCount;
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
        uint pitch = (inputWidth + 2 * p.dw - 1) / (2 * p.dw) * p.dw;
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
#if defined(WINOGRAD_PHASE) && defined(WINOGRAD_PAIRS)
    // Odd filters have fewer pairs on the second residue of each axis.
    uint pairCols = (filterWidth + 3 - phase % 2) / 4;
    uint pairRows = (filterHeight + 3 - phase / 2) / 4;
    uint depth = pairCols * pairRows * filterChannels;
#else
    uint depth = transformDepth;
#endif
    for (uint base = slice * 8; base < depth; base += step)
    {
        uint ic = base + l / 32;
#ifdef WINOGRAD_PAIRS
        uint pair = ic / filterChannels;
#ifdef WINOGRAD_SAMPLED
        uvec2 origin = pairOrigin(pair);
        uint sy = dy * 2 + origin.y - padY;
        uint sx = dx * 2 + origin.x - padX;
        const uint sampleStep = 2;
        uint imageBase = b * filterChannels;
#else
        const uint sampleStep = 1;
#ifdef WINOGRAD_PHASE_COLUMNS
        uint imageBase = b / 2 * filterChannels;
#else
        uint imageBase = b / (spacing * spacing) * filterChannels;
#endif
#ifndef WINOGRAD_PHASE
        uint pairCols = (filterWidth + 2 * spacing - 1) / (2 * spacing);
#endif
#ifdef WINOGRAD_PHASE_COLUMNS
        uint phaseId = phase;
#else
        uint phaseId = b % (spacing * spacing);
#endif
        uint sy = uint(int(dy + phaseId / spacing - padY) / int(spacing)) + pair / pairCols * 2;
        uint sx = uint(int(dx + phaseId % spacing - padX) / int(spacing)) + pair % pairCols * 2;
#endif
        mat4 tmp;
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            vec4 v = vec4(0);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint row = sy + j * sampleStep, xx = sx + i * sampleStep;
                uint safe = ((imageBase + ic % filterChannels) * inputHeight + min(row, inputHeight - 1)) * inputWidth + min(xx, inputWidth - 1);
                float sampleVal = src[VKDNN_INDEX(p.aOffset + safe)];
                v[i] = ic < depth && row < inputHeight && xx < inputWidth ? sampleVal : 0;
            }
            tmp[j] = F(v);
        }
#else
        mat4 tmp;
#ifdef WINOGRAD_SINGLE_PANEL
        // The host guarantees even rows, aligned pairs and a complete grid.
        uint imageOffset = p.aOffset + (b * transformDepth + ic) * inputHeight * inputWidth;
        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            uint yy = dy + j - 1;
            uint start = imageOffset + min(yy, inputHeight - 1) * inputWidth + dx;
            float left = src[VKDNN_INDEX(start - min(dx, 1u))];
            float right = src[VKDNN_INDEX(start + min(2u, inputWidth - 1 - dx))];
            vec2 mid = middle[VKDNN_INDEX(start / 2)];
            vec4 v = vec4(dx > 0 ? left : 0, mid, dx + 2 < inputWidth ? right : 0);
            tmp[j] = yy < inputHeight ? F(v) : vec4(0);
        }
#else

        [[unroll]] for (uint j = 0; j < 4; j++)
        {
            uint row = dy + j * stepY - padY;
            vec4 v = vec4(0);
            [[unroll]] for (uint i = 0; i < 4; i++)
            {
                uint xx = dx + i * stepX - padX;
#ifdef WINOGRAD_TRIPLETS
                uint yy = row;
                uint channel = ic;
                if (filterSide != 3)
                {
                    uint block = ic / filterChannels;
#ifdef WINOGRAD_INTERLEAVED
#ifdef WINOGRAD_WIDE_PHASES
                    uint across = (filterWidth + 5) / 6 + (filterWidth + 4) / 6;
                    uint by = block / across, bx = block % across;
                    yy += dy + j + by / 2 * 6 + by % 2;
                    xx += dx + i + bx / 2 * 6 + bx % 2;
#else
                    yy += dy + j + block / 2;
                    xx += dx + i + block % 2;
#endif
#elif defined(WINOGRAD_PHASE)
                    uint across = (filterWidth + 5) / 6;
                    yy = uint(int(yy + phase / 2) / 2) + block / across * 3;
                    xx = uint(int(xx + phase % 2) / 2) + block % across * 3;
#else
                    yy += block / ((filterWidth + 2) / 3) * 3;
                    xx += block % ((filterWidth + 2) / 3) * 3;
#endif
                    channel %= filterChannels;
                }
#ifdef WINOGRAD_PHASE_COLUMNS
                uint image = b / 2;
#elif defined(WINOGRAD_PHASE)
                uint image = b / 4;
#else
                uint image = b;
#endif
                uint safe = ((image * filterChannels + min(channel, filterChannels - 1)) * inputHeight + min(yy, inputHeight - 1)) * inputWidth + min(xx, inputWidth - 1);
#else
                uint yy = row;
                uint safe = ((b * transformDepth + min(ic, transformDepth - 1)) * inputHeight + min(row, inputHeight - 1)) * inputWidth + min(xx, inputWidth - 1);
#endif
                float sampleVal = src[VKDNN_INDEX(p.aOffset + safe)];
                v[i] = ic < transformDepth && yy < inputHeight && xx < inputWidth ? sampleVal : 0;
            }
            tmp[j] = F(v);
        }
#endif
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
                vec4 fil = weight[VKDNN_INDEX(((ic + (path == NARROW_PATH_GROUP_FORWARD ? b % groupCount * ((transformDepth + 7) / 8) * 8 : 0)) * blocks + oc) * 128 + j * 32 + s)];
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
                inputCh += b % groupCount * ((transformDepth + 7) / 8 * 8);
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
            uint activeChannels = min(8u, transformDepth - base);
#ifdef WINOGRAD_GROUPED_PAIRS
            if (path == NARROW_PATH_SLICED) { activeChannels = 8u; }
#endif
#ifdef WINOGRAD_SAMPLED
            const uint chunkSize = filterSide != 0 ? 2 : 4;
#elif defined(WINOGRAD_TRIPLETS)
// Short coefficient batches reduce live registers during sliced reductions.
#ifdef WINOGRAD_PHASE_COLUMNS
            const uint chunkSize = 4;
#elif defined(WINOGRAD_PHASE)
            const uint chunkSize = 2;
#else
#ifdef WINOGRAD_SINGLE_PANEL
            const uint chunkSize = 2;
#else
            const uint chunkSize = path == NARROW_PATH_SLICED ? 2u : 4u;
#endif
#endif
#elif defined(WINOGRAD_PAIRS) && !defined(WINOGRAD_PACKED) && !defined(WINOGRAD_PHASE)
            const uint chunkSize = 2;
#else
            const uint chunkSize = 4;
#endif
            [[dont_unroll]] for (uint chunk = 0; chunk < activeChannels; chunk += chunkSize)
            [[unroll]] for (uint t = 0; t < chunkSize; t++)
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
                uint stride = ((transformDepth + 7) / 8) * 8;
                uint at = (((b % groupCount * blocks + oc) * 16 + part) * stride + base + k) * 8 + col * 2;
                vec4 bv0 = weight[VKDNN_INDEX(at)];
                vec4 bv1 = weight[VKDNN_INDEX(at + 1)];
#ifdef VKDNN_EXTENDED_FILTER
                // Each column of lanes takes one more coefficient from the ninth vector.
                uint tail = groupCount * blocks * 16 * stride * 8;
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
#ifdef WINOGRAD_PHASE_COLUMNS
    b /= 2;
#else
    b /= 4;
#endif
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
#ifdef WINOGRAD_PHASE_COLUMNS
            uint panelChannel = ch / perLane * 8 + pass * perLane + ch % perLane;
            uint outCh = panelChannel % (width / 2);
#else
            uint outCh = slim ? oc * 16 + ch : oc * width + ch / perLane * 8 + pass * perLane + ch % perLane;
#endif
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
#ifdef WINOGRAD_SINGLE_PANEL
                uint addr = p.cOffset + ((b * outputChannels + outCh) * outputHeight + dy + j) * outputWidth + dx;
                if (any(isnan(z)) || any(isinf(z)))
                {
                    z.x = directValue(b, outCh, dy + j, dx);
                    z.y = directValue(b, outCh, dy + j, dx + 1);
                }
                pairedResult[VKDNN_INDEX(addr / 2)] = z;
#else
                [[unroll]] for (uint i = 0; i < outputSide; i++)
                {
                    uint outputColumn = dx + i * stepX;
#ifdef WINOGRAD_PHASE_COLUMNS
                    outputColumn -= panelChannel / (width / 2);
#endif
                    uint addr = p.cOffset + ((b * outputChannels + outCh) * outputHeight + dy + j * stepY) * outputWidth + outputColumn;
                    if (outCh < outputChannels && (fullTile || (outputColumn < outputWidth && dy + j * stepY < outputHeight)))
                    {
                        if (path == NARROW_PATH_SLICED)
                        {
                            partial[VKDNN_INDEX(p.sw + slice * p.count + addr - p.cOffset)] = z[i];
                            continue;
                        }
                        if ((floatBitsToUint(z[i]) & 0x7fffffffu) >= 0x7f800000u)
                        {
                            z[i] = directValue(b, outCh, dy + j * stepY, outputColumn);
                        }
                        precise float val = p.alpha * z[i];
                        if (p.beta != 0)
                        {
                            val += p.beta * dst[VKDNN_INDEX(addr)];
                        }
                        dst[VKDNN_INDEX(addr)] = val;
                    }
                }
#endif
            }
        }
        barrier();
    }
}
