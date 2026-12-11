#include "indexing_internal.h"

namespace vkdnnRuntime
{
vkdnnError_t indexingDispatch(ContextHandle, vkdnnMemory_t*, const IndexingParams&, uint32_t clearElements);
}

vkdnnError_t runtimeIndexing(int device, IndexingParams p, const void* const* address, const uint32_t* sizes, bool clear)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer pointers[3]{};
            vkdnnMemory_t buffers[3]{};
            for (int i = 2; i >= 0; --i)
            {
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
                p.offset[i] = uint32_t(ptr.offset / sizeof(float));
            }
            auto context = pointers[2].allocation->context;
            return indexingDispatch(context, buffers, p, clear ? sizes[2] : 0);
        });
}
