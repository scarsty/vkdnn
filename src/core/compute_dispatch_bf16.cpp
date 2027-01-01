#include "activation_routes.h"
#include "context_internal.h"
#include <algorithm>
#include <cstring>
using namespace vkdnn;

vkdnnError_t vkdnn::dispatchComputeBf16(ContextHandle context, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    if (params.op == COMPUTE_POWER)
    {
        if (!context->storageBuffer16BitAccess) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t bf32[] =
#include "forward_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "forward_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

        const bool packed = context->isNvidiaVendor() && params.count >= 128 * 1024
            && ((params.count | params.xOffset | params.yOffset) & 3u) == 0;
        const uint32_t elements = packed ? 4 : 1;
        const uint32_t groups = (params.count - 1) / (64 * elements) + 1;
        const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, narrow, &params, sizeof(params), gx, (groups - 1) / gx + 1, elements);
    }
    if (params.op == COMPUTE_PERMUTE_GENERAL)
    {
        if (!context->storageBuffer16BitAccess) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t code32[] =
#include "permute_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "permute_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        struct Push
        {
            uint32_t count, src, dst, rank;
            uint32_t extent[6], stride[6];
            float beta;
        } push{ params.count, params.xOffset, params.yOffset, 0, {}, {}, params.beta };
        const uint32_t sizes[] = { params.w, params.h, params.c, params.n, params.ow, params.oh };
        const uint32_t strides[] = { params.kw, params.kh, params.sw, params.sh, params.pw, params.ph };
        for (unsigned i = 0; i < 6; ++i)
        {
            if (sizes[i] == 1) { continue; }
            if (push.rank && strides[i] == push.extent[push.rank - 1] * push.stride[push.rank - 1])
            {
                push.extent[push.rank - 1] *= sizes[i];
                continue;
            }
            push.extent[push.rank] = sizes[i];
            push.stride[push.rank++] = strides[i];
        }
        const auto& limits = context->properties.limits;
        // Match the two inverse 2x2 permutations before collapsing their spatial strides.
        if (context->isNvidiaVendor() && push.beta == 0 && ((push.src | push.dst) & 7u) == 0 && push.count >= 65536)
        {
            const bool forward = sizes[2] == 2 && sizes[3] == 2 && strides[0] == 2 && strides[1] == 4 * sizes[0]
                && strides[2] == 1 && strides[3] == 2 * sizes[0];
            const bool backward = sizes[0] == 2 && sizes[2] == 2 && strides[0] == sizes[1] * sizes[3]
                && strides[1] == 1 && strides[2] == 2 * strides[0] && strides[3] == sizes[1];
            const uint32_t width = forward ? sizes[0] : sizes[1];
            const uint32_t plane = width * (forward ? sizes[1] : sizes[3]);
            if ((forward || backward) && width % 4 == 0 && strides[4] == 4 * plane && strides[5] == strides[4] * sizes[4])
            {
                const uint32_t groups = (push.count / 8 - 1) / 256 + 1;
                const uint32_t gx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
                push.extent[0] = plane;
                return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), gx, (groups - 1) / gx + 1,
                    forward ? LAYOUT_ROUTE_SPACE_TO_DEPTH : LAYOUT_ROUTE_DEPTH_TO_SPACE, nullptr, width);
            }
        }
        if (push.rank == 2 && push.stride[1] == 1)
        {
            const uint32_t rows = push.extent[0], cols = push.extent[1];
            const uint32_t gx = (rows - 1) / 32 + 1, gy = (cols - 1) / 32 + 1;
            if (context->isNvidiaVendor() && rows >= 16 && rows <= 32 && rows % 8 == 0 && cols >= 4096 && !push.beta && push.dst % 8 == 0)
            {
                const uint32_t blocks = (push.count / 8 - 1) / 256 + 1;
                const uint32_t grid = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), grid, (blocks - 1) / grid + 1, LAYOUT_ROUTE_PAIR, nullptr, rows);
            }
            if (std::min(rows, cols) < 16)
            {
                const uint32_t span = std::max(rows, cols);
                const uint32_t blocks = (span - 1) / 256 + 1;
                const uint32_t grid = std::min(blocks, limits.maxComputeWorkGroupCount[0]);
                return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), grid, (blocks - 1) / grid + 1,
                    rows < cols ? LAYOUT_ROUTE_CHANNEL_PACK : LAYOUT_ROUTE_CHANNEL_PLANAR, nullptr, std::min(rows, cols));
            }
            if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
            {
                return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), gx, gy, LAYOUT_ROUTE_BLOCK);
            }
        }
        const uint32_t groups = (params.count - 1) / 256 + 1;
        const uint32_t gx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), gx, (groups - 1) / gx + 1, LAYOUT_ROUTE_NONE);
    }
    return dispatchActivationBf16(context, operatorDevice(context), buffers, params);
}
