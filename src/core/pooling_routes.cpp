#include "pooling_routes.h"
#include <algorithm>
namespace vkdnn
{

template <size_t N>
static PoolPlan poolPlan(PoolKernel kernel, const uint32_t (&push)[N], uint32_t gx, uint32_t gy, uint32_t spec = 0)
{
    static_assert(N <= 11);
    PoolPlan plan{ kernel, gx, gy, spec, sizeof(push) };
    std::copy_n(push, N, plan.push);
    return plan;
}
PoolPlan planPoolingForward(const OperatorDevice& device, const ComputeParams& params)
{
    uint32_t groups = (params.count + 63u) / 64u, groupsY = 1;
    const auto vendor = device.vendor;
    if (params.op == COMPUTE_REVERSE_POOLING_BACKWARD && params.alpha == 1 && params.beta == 0 && device.preserveFloat32
        && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0
        && params.ow == 2 * params.w && params.oh == 2 * params.h
        && params.ow % 4 == 0 && params.xOffset % 4 == 0 && params.yOffset % 2 == 0)
    {
        constexpr uint32_t lanes = 128;
        const uint32_t pairs = params.count / 2;
        const uint32_t pairGroups = (pairs + lanes - 1) / lanes;
        const auto& limits = device.limits;
        if (pairGroups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= lanes && limits.maxComputeWorkGroupSize[0] >= lanes)
        {
            const uint32_t push[] = { pairs, params.ow / 4, params.xOffset / 4, params.yOffset / 2 };
            return poolPlan(PoolKernel::ReversePair, push, pairGroups, 1);
        }
    }
    if (params.op == COMPUTE_REVERSE_POOLING_BACKWARD)
    {
        const auto gx = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
        return { PoolKernel::Direct, gx, (groups - 1) / gx + 1, params.op };
    }
    // Reuse the four-window reduction for large max-pooling windows, including padded edges.
    if (params.mode == VKDNN_POOLING_MAX && !params.nan && params.alpha == 1 && params.beta == 0 && device.preserveFloat32
        && params.sh >= 8 && params.sw >= 8 && params.sh <= 16 && params.sw <= 16 && params.kh <= params.sh + 2 && params.kw <= params.sw + 2
        && params.kh * params.kw >= 64 && params.h <= 65535 && params.w <= 65535 && params.ph < params.kh && params.pw < params.kw)
    {
        const auto& limits = device.limits;
        const uint32_t area = params.oh * params.ow;
        const uint32_t planes = params.count / area;
        const uint32_t tiles = (area - 1) / 4 + 1;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[] = { params.w, params.h, params.xOffset, 0, params.yOffset, 0, POOL_OVERLAP_MAX_CELL_FORWARD, params.oh, params.ow, params.ph, params.pw };
            return poolPlan(PoolKernel::MaxOverlap, push, tiles, planes, params.sh | (params.sw << 8) | (params.kh << 16) | (params.kw << 24));
        }
    }
    // Small valid windows share workgroups across planes, including rows with an odd output width.
    if (params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == params.kh && params.sw == 2 && params.sh == 2
        && params.pw == 0 && params.ph == 0 && device.preserveFloat32 && params.ow * params.oh <= 128
        && (params.kw == 3 || (params.kw == 2 && params.w % 4 == 2 && params.h % 2 == 0 && params.xOffset % 2 == 0)))
    {
        const auto& limits = device.limits;
        const uint32_t groups = (params.count - 1) / (params.kw == 2 ? 256 : 64) + 1;
        if (groups <= limits.maxComputeWorkGroupCount[0])
        {
            uint32_t push[] = { params.count, params.w, params.xOffset, params.ow, params.yOffset, params.oh, params.h };
            return poolPlan(PoolKernel::Pair, push, groups, 1, params.kw == 2 ? 16 + params.ow : params.kw);
        }
    }
    if (params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3 && params.sw == 2 && params.sh == 2 && params.pw == params.ph && params.pw <= 1 && device.preserveFloat32)
    {
        const auto& limits = device.limits;
        const uint32_t area = params.ow * params.oh;
        const uint32_t planes = params.count / area;
        if (planes <= limits.maxComputeWorkGroupCount[1] && (area - 1) / 256 + 1 <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.xOffset, params.ow, params.yOffset, params.oh, params.pw ? POOL_OVERLAP_MAX_3X3_PADDED_FORWARD : POOL_OVERLAP_MAX_3X3_VALID_FORWARD };
            return poolPlan(PoolKernel::MaxOverlap, push, (area - 1) / 256 + 1, planes);
        }
    }
    if (params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && (params.beta == 0 || params.beta == 1)
        && params.kh == 5 && params.kw == 5 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2
        && params.w <= 24 && params.h <= 24 && params.w == params.ow && params.h == params.oh)
    {
        const auto& limits = device.limits;
        const uint32_t planes = params.count / (params.w * params.h);
        if (planes <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.xOffset, 0, params.yOffset, uint32_t(params.beta == 1), POOL_OVERLAP_MAX_5X5_FORWARD };
            return poolPlan(PoolKernel::MaxOverlap, push, planes, 1);
        }
    }
    if ((vendor == DeviceVendor::Amd || (vendor == DeviceVendor::Nvidia && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.ph == 1 && params.pw == 1)) && device.preserveFloat32
        && !params.nan && params.alpha == 1 && params.beta == 0 && params.mode <= VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING
        && params.kh >= 2 && params.kh <= 5 && params.kw >= 2 && params.kw <= 5
        && params.sh <= 2 && params.sw <= 2 && (params.kh > params.sh || params.kw > params.sw)
        && params.ph < params.kh && params.pw < params.kw && params.h <= 65535 && params.w <= 65535)
    {
        const uint32_t area = params.oh * params.ow;
        const uint32_t planes = params.count / area;
        const bool pairColumns = vendor == DeviceVendor::Nvidia && params.ow % 2 == 0 && params.ow <= 4095;
        const uint32_t blocks = (area - 1) / (pairColumns ? 128 : 64) + 1;
        const auto& limits = device.limits;
        if (blocks <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1])
        {
            uint32_t geometry = params.sh | (params.sw << 4) | (params.kh << 8) | (params.kw << 12) | (params.mode << 16);
            if (pairColumns) { geometry |= params.ow << 20; }
            uint32_t push[] = { params.h, params.w, params.oh, params.ow, params.ph, params.pw, params.xOffset, params.yOffset };
            return poolPlan(PoolKernel::Window, push, blocks, planes, geometry);
        }
    }
    if (params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && device.preserveFloat32 && params.kw == 1 && params.kh == 1 && params.sw == 1 && params.sh == 1 && params.pw == 0 && params.ph == 0 && params.w == params.ow && params.h == params.oh && ((params.count | params.xOffset | params.yOffset) & 3u) == 0)
    {
        // A single sample per output needs no window traversal.
        const uint32_t groups = (params.count - 1) / 512 + 1;
        const uint32_t grid = std::min(groups, device.limits.maxComputeWorkGroupCount[0]);
        uint32_t push[] = { params.count, 0, 0, params.xOffset, 0, params.yOffset, params.nan, 0 };
        return poolPlan(PoolKernel::Single, push, grid, (groups - 1) / grid + 1, CHANNEL_AVERAGE_SINGLE);
    }
    if (params.alpha == 1 && params.beta == 0 && params.nan == NAN_SUPPRESS && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0 && params.w == 2 * params.ow && params.h == 2 * params.oh && params.w % 4 == 0 && params.xOffset % 4 == 0 && params.yOffset % 2 == 0 && (params.count / 2 + 63) / 64 <= device.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 2, params.w, params.xOffset / 4, 0, params.yOffset / 2, 0, uint32_t(params.mode == VKDNN_POOLING_MAX) };
        // Specialize the paired row stride for aligned max pooling.
        uint32_t window = 0;
        if (vendor == DeviceVendor::Nvidia && params.mode == VKDNN_POOLING_MAX) { window = 0x80000000u | (params.w / 4); }
        return poolPlan(PoolKernel::Pair, push, (push[0] + 63) / 64, 1, window);
    }
    if (params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && device.preserveFloat32 && params.h * params.w >= 32)
    {
        const auto& limits = device.limits;
        if (params.count <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128)
        {
            const uint32_t area = params.h * params.w;
            uint32_t push[] = { params.count, area, params.xOffset, 0, params.yOffset, 0, 0 };
            uint32_t variant = ((area | params.xOffset) & 3) == 0 ? POOL_AVG_GLOBAL_FORWARD_VECTOR : POOL_AVG_GLOBAL_FORWARD_TAIL;
            if (variant == POOL_AVG_GLOBAL_FORWARD_VECTOR && area >= 8192
                && (vendor == DeviceVendor::Nvidia || (vendor == DeviceVendor::Amd && params.count <= 64))
                && limits.maxComputeWorkGroupSize[0] >= 512 && limits.maxComputeWorkGroupInvocations >= 512)
            {
                return poolPlan(PoolKernel::PlaneReduce, push, params.count, 1);
            }
            // Four planes per workgroup amortize the reduction barriers on medium windows.
            if (area <= 1024)
            {
                variant = variant == POOL_AVG_GLOBAL_FORWARD_VECTOR ? POOL_AVG_SHORT_FORWARD_VECTOR : POOL_AVG_SHORT_FORWARD_TAIL;
            }
            return poolPlan(PoolKernel::Wide, push, area <= 1024 ? (params.count + 3) / 4 : params.count, 1, variant);
        }
    }
    if (params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.h * params.w >= 64 && params.count <= device.limits.maxComputeWorkGroupCount[0])
    {
        return { PoolKernel::Direct, params.count, 1, COMPUTE_POOLING_BACKWARD_WIDE };
    }
    return { PoolKernel::Direct, groups, groupsY, params.op };
}

PoolPlan planPoolingBackward(const OperatorDevice& device, const ConvolutionParams& params)
{
    uint32_t groups = (params.count + 63u) / 64u, groupsY = 1;
    auto op = params.op;
    if (params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && device.preserveFloat32)
    {
        const auto& limits = device.limits;
        const uint32_t area = params.h * params.w;
        bool wide = ((area | params.aOffset | params.cOffset) & 3) == 0;
        uint32_t count = wide ? params.count / 4 : params.count;
        uint32_t blocks = (count - 1) / 128 + 1;
        if (blocks <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128)
        {
            uint32_t push[] = { count, wide ? area / 4 : area, params.aOffset, params.bOffset, params.cOffset, 0, 0 };
            return poolPlan(PoolKernel::Wide, push, blocks, 1,
                wide ? POOL_AVG_GLOBAL_DX_VECTOR : POOL_AVG_GLOBAL_DX_SCALAR);
        }
    }
    if (params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.oh == 1 && params.ow == 1 && params.kh == params.h && params.kw == params.w && params.ph == 0 && params.pw == 0 && (params.h * params.w) % 512 == 0 && params.count / 512 <= device.limits.maxComputeWorkGroupCount[0])
    {
        op = uint32_t(CONV_OP_BATCH_SPAN);
        groups = params.count / 512;
        groupsY = 1;
    }
    if (params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1
        && (params.beta == 0 || params.beta == 1) && device.preserveFloat32
        && params.kw == 2 && params.kh >= 2 && params.kh <= 8 && params.sw == 2 && params.sh == params.kh && params.ph == 0 && params.pw == 0
        && params.h == params.kh * params.oh && params.w == 2 * params.ow && params.w % 4 == 0
        && params.aOffset % 4 == 0 && params.bOffset % 2 == 0 && params.cOffset % 4 == 0)
    {
        constexpr uint32_t lanes = 128;
        const auto& limits = device.limits;
        // Each invocation distributes two adjacent output gradients across the entire window height.
        const uint32_t pairs = params.count / (4 * params.kh);
        uint32_t groups = (pairs + lanes - 1) / lanes;
        if (groups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= lanes && limits.maxComputeWorkGroupSize[0] >= lanes)
        {
            uint32_t push[] = { pairs, params.w / 4, params.aOffset / 4, params.bOffset / 2, params.cOffset / 4,
                uint32_t(params.beta != 0), params.kh };
            const uint32_t mode = params.kh == 2 ? POOL_AVG_DX_2X2 : POOL_AVG_DX_VERTICAL;
            return poolPlan(PoolKernel::Wide, push, groups, 1, mode);
        }
    }
    // Specialize the window geometry and share maximum indices within each tile.
    if (params.mode <= VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING && !params.nan && params.alpha == 1 && (params.beta == 0 || params.beta == 1) && device.preserveFloat32
        && (params.sh > 2 || params.sw > 2) && params.kh <= params.sh + 2 && params.kw <= params.sw + 2 && params.sh <= 16 && params.sw <= 16
        && params.h <= 65535 && params.w <= 65535 && params.ph < params.kh && params.pw < params.kw)
    {
        const auto& limits = device.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        // Pair neighboring stride cells only when enough independent workgroups remain.
        const bool aligned = params.mode == VKDNN_POOLING_MAX && params.sh >= 12 && params.sw >= 12 && params.kh * params.kw >= 196;
        uint32_t columns = (params.w + 15) / 16, rows = (params.h + 15) / 16;
        uint32_t variant = params.mode == VKDNN_POOLING_MAX ? POOL_OVERLAP_MAX_TILE_BACKWARD : POOL_OVERLAP_AVERAGE_TILE_BACKWARD;
        if (aligned)
        {
            columns = (params.w + params.pw + params.sw - 1) / params.sw;
            rows = (params.h + params.ph + params.sh - 1) / params.sh;
            const uint32_t pairedColumns = (columns + 1) / 2, pairedRows = (rows + 1) / 2;
            variant = POOL_OVERLAP_MAX_CELL_BACKWARD;
            if (uint64_t(pairedColumns) * pairedRows * planes >= 512)
            {
                columns = pairedColumns;
                rows = pairedRows;
                variant = POOL_OVERLAP_MAX_PAIRED_BACKWARD;
            }
        }
        const uint32_t tiles = columns * rows;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, uint32_t(params.beta != 0), variant, params.oh, params.ow, params.ph, params.pw };
            return poolPlan(PoolKernel::MaxOverlap, push, tiles, planes, params.sh | (params.sw << 8) | (params.kh << 16) | (params.kw << 24));
        }
    }
    const bool smallValid = (device.vendor == DeviceVendor::Nvidia)
        && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3
        && params.sw == 2 && params.sh == 2 && !params.ph && !params.pw && params.h <= 16 && params.w <= 16
        && params.count / (params.h * params.w) % 4 == 0;
    if (!smallValid && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3 && params.sw == 2 && params.sh == 2 && ((params.pw == 1 && params.ph == 1 && (params.w + 1) / 2 == params.ow && (params.h + 1) / 2 == params.oh) || (params.pw == 0 && params.ph == 0 && (params.w - 1) / 2 == params.ow && (params.h - 1) / 2 == params.oh)) && device.preserveFloat32)
    {
        const auto& limits = device.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        const uint32_t tiles = ((params.ow + 16 - params.pw) / 16) * ((params.oh + 16 - params.ph) / 16);
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, 0, params.pw == 0 ? POOL_OVERLAP_MAX_3X3_VALID_BACKWARD : POOL_OVERLAP_MAX_3X3_PADDED_BACKWARD };
            return poolPlan(PoolKernel::MaxOverlap, push, tiles, planes);
        }
    }
    if (params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && (params.beta == 0 || params.beta == 1)
        && params.kh == 5 && params.kw == 5 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2
        && params.w <= 24 && params.h <= 24 && params.w == params.ow && params.h == params.oh)
    {
        const auto& limits = device.limits;
        const uint32_t planes = params.count / (params.w * params.h);
        if (planes <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, uint32_t(params.beta == 1), POOL_OVERLAP_MAX_5X5_BACKWARD };
            return poolPlan(PoolKernel::MaxOverlap, push, planes, 1);
        }
    }
    // Reuse each overlapping window's winner or scaled gradient within a tile.
    if (device.preserveFloat32
        && ((device.vendor == DeviceVendor::Amd) || (device.vendor == DeviceVendor::Nvidia))
        && params.mode <= VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING && !params.nan && params.alpha == 1 && params.beta == 0
        && params.kh >= 2 && params.kh <= 5 && params.kw >= 2 && params.kw <= 5
        && params.sh <= 2 && params.sw <= 2 && (params.kh > params.sh || params.kw > params.sw)
        && params.ph < params.kh && params.pw < params.kw && params.h <= 65535 && params.w <= 65535)
    {
        const auto& limits = device.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        const bool compact = smallValid || (params.h <= 8 && params.w <= 8 && planes % 4 == 0);
        const bool dense = (device.vendor == DeviceVendor::Nvidia) && !compact
            && params.mode == VKDNN_POOLING_MAX && params.sh == 1 && params.sw == 1 && params.kh == 3 && params.kw == 3
            && params.ph == 1 && params.pw == 1 && params.h <= 16 && params.w <= 32;
        const bool plane = smallValid || dense || ((device.vendor == DeviceVendor::Nvidia) && !compact && params.mode == VKDNN_POOLING_MAX && params.sh == 2 && params.sw == 2 && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2 && params.h <= 32 && params.w <= 32);
        const uint32_t tiles = plane ? 1 : ((params.h + 15) / 16) * ((params.w + 15) / 16);
        const uint32_t batches = compact ? planes / 4 : planes;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && batches <= limits.maxComputeWorkGroupCount[1]
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeSharedMemorySize >= (dense ? 18 * 34 : 4 * 12 * 12) * 8)
        {
            const uint32_t geometry = params.sh | (params.sw << 4) | (params.kh << 8) | (params.kw << 12) | (params.mode << 16) | (uint32_t(compact) << 18);
            uint32_t push[] = { params.h, params.w, params.oh, params.ow, params.ph, params.pw, params.aOffset, params.bOffset, params.cOffset };
            return poolPlan(plane ? PoolKernel::GradientPlane : PoolKernel::GradientTile, push, tiles, batches, geometry);
        }
    }
    if (params.mode == VKDNN_POOLING_MAX && params.alpha == 1 && params.beta == 0 && !params.nan && device.preserveFloat32
        && (device.vendor == DeviceVendor::Nvidia) && params.kw == 2 && params.kh == 2
        && params.sw == 2 && params.sh == 2 && !params.pw && !params.ph && params.w == 2 * params.ow && params.h == 2 * params.oh
        && ((params.w | params.aOffset | params.cOffset) & 3) == 0 && params.bOffset % 2 == 0 && (params.count / 8 + 63) / 64 <= device.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 8, params.w, params.aOffset / 4, params.bOffset / 2, params.cOffset / 4, 1, 1 };
        return poolPlan(PoolKernel::Pair, push, (push[0] + 63) / 64, 1, 0xc0000000u | (params.w / 4));
    }
    if (params.mode != VKDNN_POOLING_MAX && params.alpha == 1 && params.beta == 0 && params.nan == NAN_SUPPRESS && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0 && params.w == 2 * params.ow && params.h == 2 * params.oh && params.w % 4 == 0 && params.aOffset % 4 == 0 && params.bOffset % 2 == 0 && params.cOffset % 2 == 0 && (params.count / 8 + 63) / 64 <= device.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 8, params.w, params.aOffset / 4, params.bOffset / 2, params.cOffset / 2, 1, 0 };
        return poolPlan(PoolKernel::Pair, push, (push[0] + 63) / 64, 1);
    }
    if ((params.mode == VKDNN_POOLING_MAX || params.nan == NAN_SUPPRESS) && params.kh == 2 && params.kw == 2
        && params.sh == 2 && params.sw == 2 && params.ph == 0 && params.pw == 0)
    {
        uint32_t windows = (params.count / (params.h * params.w)) * ((params.h + 1) / 2) * ((params.w + 1) / 2);
        groups = (windows + 63u) / 64u;
    }
    return { PoolKernel::Direct, groups, groupsY, op };
}

PoolBf16Plan planPoolingBf16(uint32_t limit, const ConvolutionParams& p, bool backward, DeviceVendor vendor)
{
    if (!limit || p.kh > 7 || p.kw > 7 || p.sh > 7 || p.sw > 7 || p.ph >= p.kh || p.pw >= p.kw) { return {}; }
    const bool pairs = p.kh == 2 && p.kw == 2 && p.sh == 2 && p.sw == 2 && !p.ph && !p.pw && p.w % 2 == 0 && p.h % 2 == 0 && ((p.aOffset | p.cOffset) & 1u) == 0;
    const uint32_t reduced = p.count / (p.h * p.w) * p.oh * p.ow;
    const bool averagePair = backward && !pairs && p.mode != POOL_MAXIMUM && !(p.w & 1u) && !(p.cOffset & 1u) && p.sh == p.sw && p.sh <= 2 && p.kh % 2 && p.kw % 2 && p.ph == p.kh / 2 && p.pw == p.kw / 2;
    uint32_t jobs = backward && !pairs ? p.count : reduced;
    if (averagePair) { jobs /= 2; }
    const bool overlap = backward && !pairs && p.mode == POOL_MAXIMUM;
    uint32_t groups = (jobs - 1) / 128 + 1;
    const bool centered = p.kh % 2 && p.kw % 2 && p.ph == p.kh / 2 && p.pw == p.kw / 2;
    const bool unpadded = vendor == DeviceVendor::Nvidia && p.kh == 3 && p.kw == 3 && !p.ph && !p.pw;
    const bool compactPlane = vendor == DeviceVendor::Nvidia && overlap && centered && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.h * p.w <= 512 && p.h == p.oh && p.w == p.ow;
    const bool plane = compactPlane || (overlap && p.sh == 2 && p.sw == 2 && (centered || unpadded) && p.h % 2 == 0 && p.w % 2 == 0 && p.oh * p.ow <= 256 && p.cOffset % 2 == 0);
    if (plane) { groups = p.count / (p.h * p.w); }
    else if (overlap) { groups = (p.count / (p.h * p.w)) * ((p.w + 15) / 16) * ((p.h + 7) / 8); }
    const uint32_t gx = std::min(groups, limit);

    return { jobs, gx, (groups - 1) / gx + 1, pairs, plane, averagePair };
}

}    // namespace vkdnn
