#pragma once

#include "training_internal.h"

namespace vkdnn
{
vkdnnError_t dispatch(ContextHandle, vkdnnMemory_t*, const Params&);

vkdnnError_t run(int device, Params p, const Argument (&args)[8])
{
    vkdnnMemory_t memory[8]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer ptr[8]{};
            const uint32_t bindings = p.op <= GroupBackward ? 8 : 4;
            for (uint32_t i = 0; i < bindings; ++i)
            {
                if (!args[i].elements)
                {
                    memory[i] = memory[0];
                    continue;
                }
                ptr[i] = locate(state, args[i].address);
                const size_t bytes = size_t(args[i].elements) * sizeof(float);
                if (!fits(ptr[i], bytes) || ptr[i].offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
                if (ptr[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (ptr[i].offset / sizeof(float) + args[i].elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (uint32_t j = 0; j < i; ++j)
                {
                    if (!args[j].elements || ptr[i].allocation != ptr[j].allocation || ptr[i].offset >= ptr[j].offset + size_t(args[j].elements) * sizeof(float)
                        || ptr[j].offset >= ptr[i].offset + bytes) { continue; }
                    if ((p.op == DropoutForward || p.op == DropoutBackward) && i == 1 && j == 0 && ptr[i].offset == ptr[j].offset) { continue; }
                    return vkdnnErrorNotSupported;
                }
                memory[i] = ptr[i].allocation->memory;
                p.offset[i] = uint32_t(ptr[i].offset / sizeof(float));
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return dispatch(ctx, memory, p);
        });
}
}    //namespace vkdnn
