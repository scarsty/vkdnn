#pragma once

#include "indexing_internal.h"

namespace vkdnn
{
vkdnnError_t indexingDispatch(ContextHandle, vkdnnMemory_t*, const IndexingParams&, uint32_t clearElements);
}

vkdnnError_t runtimeIndexing(int device, IndexingParams p, const void* const* address, const uint32_t* sizes, bool clear)
{
    vkdnnMemory_t buffers[4]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer pointers[4]{};
            const bool pairForward = p.op == IndexingParams::RoutePairForward;
            for (int i : { 2, 1, 0, 3 })
            {
                if (i == 3 && !pairForward) { break; }
                if (!sizes[i])
                {
                    buffers[i] = buffers[2];
                    continue;
                }
                auto& ptr = pointers[i];
                ptr = locate(state, address[i]);
                const size_t bytes = size_t(sizes[i]) * sizeof(float);
                if (!fits(ptr, bytes) || ptr.offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
                if (ptr.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (ptr.offset / sizeof(float) + sizes[i] > UINT32_MAX) { return vkdnnErrorNotSupported; }
                if (i != 2 && ptr.allocation == pointers[2].allocation && ptr.offset < pointers[2].offset + size_t(sizes[2]) * sizeof(float)
                    && pointers[2].offset < ptr.offset + bytes) { return vkdnnErrorNotSupported; }
                buffers[i] = ptr.allocation->memory;
                const auto offset = uint32_t(ptr.offset / sizeof(float));
                if (i == 3) { p.output[0] = offset; }
                else
                {
                    p.offset[i] = offset;
                }
            }
            exec = resolveStream(state, device, pointers[2].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return indexingDispatch(ctx, buffers, p, clear ? sizes[2] : 0);
        });
}
