#include "activation_routes.h"
#include "compute_routes.h"
#include "context_internal.h"
#include "pooling_routes.h"
#include "route_measurement.h"
#include "softmax_routes.h"
#include <algorithm>
#include <cstring>
using namespace vkdnn;
vkdnnError_t vkdnn::activationBackwardBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y,
    vkdnnMemory_t dy, vkdnnMemory_t dx, const ActivationBackwardParams& params, bool packed)
{
    return dispatchActivationBackward(context, operatorDevice(context), x, y, dy, dx, params, packed);
}
vkdnnError_t vkdnn::computeBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y, const ComputeParams& params, bool bf16Storage)
{
    vkdnnMemory_t buffers[] = { x, y };

    if (bf16Storage) { return dispatchComputeBf16(context, buffers, params); }
    if (params.op == COMPUTE_ACTIVATION_FORWARD) { return dispatchActivationForward(context, operatorDevice(context), buffers, params); }
    uint32_t groups = (params.count + 63u) / 64u;
    uint32_t groupsY = 1;
    if (params.op == COMPUTE_POOLING_FORWARD || params.op == COMPUTE_REVERSE_POOLING_BACKWARD)
    {
        return dispatchPoolingForward(context, operatorDevice(context), buffers, params);
    }
    if (params.op == COMPUTE_SOFTMAX_FORWARD || params.op == COMPUTE_SOFTMAX_LOG_FORWARD) { return dispatchSoftmaxForward(context, operatorDevice(context), buffers, params); }
    const auto vendorPlan = classifyComputeVendorRoute(operatorDevice(context), params);
    if (params.op == COMPUTE_REVERSE_POOLING_UPSAMPLE) { groups = (params.count / 4 + 63) / 64; }
    if (params.op == COMPUTE_PERMUTE_GENERAL)
    {
        static constexpr uint32_t code32[] =
#include "layout_transpose_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "layout_transpose_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto& limits = context->properties.limits;
        auto p = params;
        // A cyclic rotation of three axes is a matrix transpose after
        // folding the two contiguous axes, in either direction.
        if (vendorPlan.route == ComputeVendorRoute::AmdPermuteChannel)
        {
            p.w = vendorPlan.width;
            p.h = vendorPlan.height;
            p.outputC = std::min(p.w, p.h);
            return dispatchBuffers(context, buffers, 2, code, &p, sizeof(p), vendorPlan.groups, 1, vendorPlan.mode, nullptr, static_cast<uint32_t>(p.outputC));
        }
        if (vendorPlan.route == ComputeVendorRoute::AmdPermuteTile)
        {
            static constexpr uint32_t tile32[] =
#include "layout_matrix_tile_spv.inc"
                ;
            static constexpr uint32_t tile64[] =
#include "layout_matrix_tile_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
            uint32_t push[] = { vendorPlan.width, vendorPlan.height, p.xOffset, p.yOffset };
            return dispatchBuffers(context, buffers, 2, tile, push, sizeof(push), vendorPlan.groups, vendorPlan.groupsY);
        }
        bool wide = p.mode && p.beta == 0 && ((p.w | p.xOffset | p.yOffset) & 3u) == 0;
        p.mode = uint32_t(wide);
        uint32_t tiles = (p.count - 1) / (wide ? 256 : 64) + 1;
        uint32_t gx = std::min(tiles, limits.maxComputeWorkGroupCount[0]);
        uint32_t gy = (tiles - 1) / gx + 1;
        if (gy > limits.maxComputeWorkGroupCount[1] || limits.maxComputeSharedMemorySize < 8192) { return vkdnnErrorNotSupported; }
        return dispatchBuffers(context, buffers, 2, code, &p, sizeof(p), gx, gy);
    }
    if (context->preserveFloat32 && params.alpha == 1 && params.beta == 0 && (params.op == COMPUTE_BLOCK_LAYOUT || params.op == COMPUTE_PERMUTE_4D))
    {
        const auto& limits = context->properties.limits;
        static constexpr uint32_t layoutSpirv32[] =
#include "layout_transpose_spv.inc"
            ;
        static constexpr uint32_t layoutSpirv64[] =
#include "layout_transpose_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary layoutSpirv[] = { layoutSpirv32, layoutSpirv64 };
        auto p = params;
        const uint32_t plane = params.h * params.w;
        if (p.op == COMPUTE_BLOCK_LAYOUT && p.mode == VKDNN_SPACE_TO_DEPTH && p.kw == 2 && p.sh && ((p.ow | p.xOffset | p.yOffset) & 3u) == 0)
        {
            uint32_t tiles = (p.count / 4 - 1) / 64 + 1;
            uint32_t gx = std::min(tiles, limits.maxComputeWorkGroupCount[0]);
            uint32_t gy = (tiles - 1) / gx + 1;
            if (gy <= limits.maxComputeWorkGroupCount[1])
            {
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, LAYOUT_ROUTE_BLOCK);
            }
        }
        if (p.op == COMPUTE_BLOCK_LAYOUT && p.mode == VKDNN_SPACE_TO_DEPTH && p.kw == 8 && p.ow >= 16 && (p.count / 8 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            if (p.ow % 32 == 0 && p.sh != 0)
            {
                p.op = COMPUTE_PERMUTE_WIDE;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), p.count / 512, 2);
            }
            p.op = COMPUTE_PERMUTE_VECTOR;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 8 + 63) / 64, 1);
        }
        // Thin matrix transposes waste most of a square tile. Assign a lane
        // to each spatial position and move all its channels together.
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == p.h && p.kh == 1 && p.sw == plane && p.sh == plane * p.c && std::min(p.w, p.h) >= 2 && std::min(p.w, p.h) <= 8 && std::max(p.w, p.h) >= 64)
        {
            const auto gx = (std::max(p.w, p.h) - 1) / 64 + 1, gy = p.count / plane;
            if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.outputC = std::min(p.w, p.h);
                const uint32_t route = p.w < p.h ? LAYOUT_ROUTE_CHANNEL_PACK : LAYOUT_ROUTE_CHANNEL_PLANAR;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, route, nullptr, static_cast<uint32_t>(p.outputC));
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == p.h && p.kh == 1 && p.sw == plane && p.sh == plane * p.c && limits.maxComputeSharedMemorySize >= 8192)
        {
            uint32_t tilesX = (p.w - 1) / 32 + 1, tilesY = (p.h - 1) / 32 + 1;
            uint64_t tiles = uint64_t(p.count / plane) * tilesX * tilesY;
            if (tiles <= limits.maxComputeWorkGroupCount[0])
            {
                p.op = COMPUTE_PERMUTE_SPATIAL;
                p.ow = tilesX;
                p.oh = tilesY;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), uint32_t(tiles), 1);
            }
        }
        // Map one workgroup to a contiguous row when the row has a scalar tail.
        // Process two strips of a channel pair. Specialize the contiguous span for indexing.
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w >= 32 && p.w <= 256 && p.sh != 0 && p.w % 4 != 0 && (p.h == 2 || p.c == 2) && p.kh == p.w * p.c && p.sw == p.w && p.sh == plane * p.c)
        {
            const uint32_t gx = (p.sh / 2 - 1) / 128 + 1, gy = p.count / p.sh;
            if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.outputC = p.w;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, LAYOUT_ROUTE_PAIR, nullptr, static_cast<uint32_t>(p.outputC));
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w >= 64 && p.w <= 512 && p.w % 4 != 0 && p.count % p.w == 0)
        {
            const uint32_t rows = p.count / p.w;
            const uint32_t gx = std::min(rows, limits.maxComputeWorkGroupCount[0]);
            const uint32_t gy = (rows - 1) / gx + 1;
            if (gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.op = COMPUTE_PERMUTE_TAIL;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy);
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && ((p.w | p.xOffset | p.yOffset) & 3u) == 0 && (p.count / 4 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            p.op = COMPUTE_ELEMENTWISE_VECTOR;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 4 + 63) / 64, 1);
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w % 4 == 0 && (p.count / 4 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            p.op = COMPUTE_PERMUTE_VECTOR_ALIGNED;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 4 + 63) / 64, 1);
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.sh == plane * p.c)
        {
            uint32_t columns = 0;
            if (p.kw == p.h * p.c && p.kh == 1 && p.sw == p.h)
            {
                columns = p.w;
            }
            if (p.kw == p.c && p.kh == p.w * p.c && p.sw == 1)
            {
                columns = plane;
            }
            if (columns > 0 && columns % 32 == 0 && (p.sh / columns) % 32 == 0 && p.count / 1024 <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeSharedMemorySize >= 8192)
            {
                p.op = COMPUTE_PERMUTE_ROWS;
                p.w = columns;
                p.h = p.sh / columns;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), p.count / 1024, 1);
            }
        }
    }
    if (vendorPlan.route == ComputeVendorRoute::NvidiaBlockPair)
    {
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), vendorPlan.groups, vendorPlan.groupsY, POWER_VECTOR_PAIR);
    }
    if (params.op == COMPUTE_BLOCK_LAYOUT && params.mode == VKDNN_SPACE_TO_DEPTH && params.kw == 2 && (params.count / 4 + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto p = params;
        p.op = COMPUTE_POOLING_FORWARD_PAIR;
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), (params.count / 4 + 63) / 64, 1);
    }
    if ((params.op >= COMPUTE_REVERSE_POOLING_FORWARD && params.op <= COMPUTE_POWER) && groups > context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
        groupsY = (groups - 1) / limit + 1;
        groups = limit;
    }
    if (vendorPlan.route == ComputeVendorRoute::NvidiaPowerAligned)
    {
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), vendorPlan.groups, vendorPlan.groupsY, POWER_VECTOR_ALIGNED);
    }
    if (params.op == COMPUTE_ELEMENTWISE)
    {
        // Scaled N,C,1,1 broadcast, including the gradient of a spatial mean.
        const uint32_t plane = params.oh * params.ow;
        if (vendorPlan.route == ComputeVendorRoute::AmdElementwiseBroadcast)
        {
            uint32_t push[] = { params.count, plane / 4, 0, params.xOffset, 0, params.yOffset, 0, 0 };
            std::memcpy(push + 7, &params.alpha, sizeof(float));
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), vendorPlan.groups, vendorPlan.groupsY, CHANNEL_SCALE_BROADCAST);
        }
        const bool contiguous = params.c == params.outputC && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count;
        // Copy and scale contiguous tensors, including partial final vectors.
        if (params.alpha != 0 && params.beta == 0 && contiguous && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
        {
            const uint32_t count = (params.count - 1) / 512 + 1;
            const uint32_t grid = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            uint32_t push[] = { params.count, 0, 0, params.xOffset, 0, params.yOffset, 0, 0 };
            std::memcpy(push + 7, &params.alpha, sizeof(float));
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (count - 1) / grid + 1, ((params.count | params.xOffset | params.yOffset) & 3u) == 0 ? CHANNEL_SCALE_VECTOR : CHANNEL_SCALE);
        }
        if (params.alpha != 0 && (params.beta != 0 || params.alpha == 1) && contiguous && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto p = params;
            p.op = params.beta == 0 ? COMPUTE_PERMUTE_SPATIAL : COMPUTE_ELEMENTWISE_VECTOR;
            return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), params.count / 512, 1);
        }
        if (params.alpha == 1 && params.beta == 1 && params.n == 1 && params.c == params.outputC && params.h == 1 && params.w == 1 && (params.oh * params.ow) % 256 == 0 && params.count / 256 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto run = [&](bool specialized, vkdnnMemory_t out, size_t offset)
            {
                auto p = params;
                p.yOffset = uint32_t(offset);
                if (specialized) { p.op = COMPUTE_SOFTMAX_BACKWARD; }
                vkdnnMemory_t args[] = { x, out };
                return dispatchBuffers(context, args, 2, forwardSpirv, &p, sizeof(p), specialized ? params.count / 256 : groups, 1);
            };
            if (groups > context->properties.limits.maxComputeWorkGroupCount[0]) { return run(true, y, params.yOffset); }
            return measuredRoute(context, { MEASURED_ROUTE_SOFTMAX_BACKWARD, params.count, params.c, params.oh, params.ow, uint32_t(context->asynchronous) }, y, params.yOffset, size_t(params.count) * 4, true, run, 2, 32, true, 1);
        }
    }
    return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), groups, groupsY);
}
