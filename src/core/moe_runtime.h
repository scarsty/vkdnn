#pragma once

#include "moe_internal.h"
vkdnnError_t moeDispatch(vkdnn::ContextHandle, vkdnn::vkdnnMemory_t, const MoePush&);
vkdnnError_t moeRun(int device, void* arena, size_t bytes, MoePush p, const uint32_t* stages, const uint32_t* counts, unsigned length)
{
    vkdnnMemory_t mem = nullptr;
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice)
            {
                return vkdnnErrorInvalidDevice;
            }
            auto ptr = locate(state, arena);
            if (!fits(ptr, bytes) || ptr.offset % 4)
            {
                return vkdnnErrorInvalidValue;
            }
            if (ptr.allocation->device != device)
            {
                return vkdnnErrorInvalidDevice;
            }
            if ((ptr.offset + bytes) / 4 > UINT32_MAX)
            {
                return vkdnnErrorNotSupported;
            }
            p.base = uint32_t(ptr.offset / 4);
            mem = ptr.allocation->memory;
            exec = resolveStream(state, device, ptr.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            for (unsigned i = 0; i < length; i++)
            {
                p.stage = stages[i];
                p.count = counts[i];
                auto result = moeDispatch(ctx, mem, p);
                if (result != vkdnnSuccess)
                {
                    return result;
                }
            }
            return vkdnnSuccess;
        });
}
