#pragma once

#include "roi_align_internal.h"

namespace vkdnn
{
vkdnnError_t roiAlignDispatch(ContextHandle context, vkdnnMemory_t* buffers, const RoiAlignParams& params);
}

vkdnnError_t runtimeRoiAlign(int device, RoiAlignParams params, const void* const* addresses, const uint32_t* counts)
{
    vkdnnMemory_t buffers[3]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer pointers[3]{};
            size_t bytes[3];
            for (int i = 0; i < 3; ++i)
            {
                auto& ptr = pointers[i];
                ptr = locate(state, addresses[i]);
                bytes[i] = size_t(counts[i]) * sizeof(float);
                if (!fits(ptr, bytes[i]) || ptr.offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
                if (ptr.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (ptr.offset / sizeof(float) + counts[i] > UINT32_MAX) { return vkdnnErrorNotSupported; }
                buffers[i] = ptr.allocation->memory;
                params.offset[i] = uint32_t(ptr.offset / sizeof(float));
            }
            const auto& dst = pointers[2];
            for (int i = 0; i < 2; ++i)
            {
                const auto& src = pointers[i];
                if (src.allocation == dst.allocation && src.offset < dst.offset + bytes[2] && dst.offset < src.offset + bytes[i])
                {
                    return vkdnnErrorNotSupported;
                }
            }
            exec = resolveStream(state, device, dst.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return vkdnn::roiAlignDispatch(ctx, buffers, params);
        });
}
