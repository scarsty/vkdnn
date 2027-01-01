#pragma once

#include "training_internal.h"

namespace vkdnn
{
vkdnnError_t dispatch(ContextHandle, vkdnnMemory_t*, const Params&, bool bf16Storage);

vkdnnError_t run(int device, Params p, const Argument (&args)[8], bool bf16Storage, RouteAttempt* attempt)
{
    vkdnnMemory_t memory[8]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer ptr[8]{};
            size_t lengths[8]{};
            const uint32_t bindings = p.op <= GroupBackward ? 8 : 4;
            for (uint32_t i = 0; i < bindings; ++i)
            {
                if (!args[i].elements)
                {
                    memory[i] = memory[0];
                    continue;
                }
                ptr[i] = locate(state, args[i].address);
                const size_t width = bf16Storage && (i < 2 || ((p.op == GroupBackward || p.op == BatchBackward) && i == 2)) ? sizeof(uint16_t) : sizeof(float);
                const size_t bytes = size_t(args[i].elements) * width;
                lengths[i] = bytes;
                if (!fits(ptr[i], bytes) || ptr[i].offset % (p.op <= GroupBackward ? width : sizeof(float))) { return vkdnnErrorInvalidValue; }
                if (ptr[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (ptr[i].offset / width + args[i].elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (uint32_t j = 0; j < i; ++j)
                {
                    if (!args[j].elements || ptr[i].allocation != ptr[j].allocation || ptr[i].offset >= ptr[j].offset + lengths[j]
                        || ptr[j].offset >= ptr[i].offset + bytes) { continue; }
                    if ((p.op == DropoutForward || p.op == DropoutBackward) && i == 1 && j == 0 && ptr[i].offset == ptr[j].offset) { continue; }
                    return vkdnnErrorNotSupported;
                }
                memory[i] = ptr[i].allocation->memory;
                p.offset[i] = uint32_t(ptr[i].offset / width);
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return dispatch(ctx, memory, p, bf16Storage);
        },
        attempt);
}
}    //namespace vkdnn
