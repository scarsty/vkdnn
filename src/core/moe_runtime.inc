#include "moe_internal.h"
vkdnnError_t moeDispatch(vkdnnRuntime::vkdnnHandle_t, vkdnnRuntime::vkdnnMemory_t, const MoePush&);
vkdnnError_t moeRun(int device, void* arena, size_t bytes, MoePush p, const uint32_t* stages, const uint32_t* counts, unsigned length)
{
    return guarded([&](Runtime& state)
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
            for (unsigned i = 0; i < length; i++)
            {
                p.stage = stages[i];
                p.count = counts[i];
                auto result = moeDispatch(ptr.allocation->context, ptr.allocation->memory, p);
                if (result != vkdnnSuccess)
                {
                    return result;
                }
            }
            return vkdnnSuccess;
        });
}
