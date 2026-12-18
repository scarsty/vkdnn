#pragma once

#include "routing_embedding_internal.h"

namespace vkdnn
{
vkdnnError_t moeGlobalGroupDispatch(ContextHandle, vkdnnMemory_t*, MoeGlobalGroupParams, bool);
vkdnnError_t sinTimeEmbedDispatch(ContextHandle, vkdnnMemory_t*, const SinTimeEmbedParams&);
}    //namespace vkdnn

namespace
{
template <size_t N, typename Dispatch>
vkdnnError_t routingEmbeddingBuffers(int device, const void* const* addresses, const uint32_t* sizes, uint32_t (&offsets)[N], bool inPlace, Dispatch dispatch)
{
    vkdnnMemory_t buffers[N]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer pointers[N]{};
            for (size_t i = 0; i < N; ++i)
            {
                const auto ptr = locate(state, addresses[i]);
                const size_t bytes = size_t(sizes[i]) * sizeof(float);
                if (!fits(ptr, bytes) || ptr.offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
                if (ptr.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (ptr.offset / sizeof(float) + sizes[i] > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (size_t j = 0; j < i; ++j)
                {
                    const auto other = pointers[j];
                    if (inPlace && i == 1 && ptr.offset == other.offset && ptr.allocation == other.allocation) { continue; }
                    if (ptr.allocation == other.allocation && ptr.offset < other.offset + size_t(sizes[j]) * sizeof(float)
                        && other.offset < ptr.offset + bytes)
                    {
                        return vkdnnErrorInvalidValue;
                    }
                }
                pointers[i] = ptr;
                buffers[i] = ptr.allocation->memory;
                offsets[i] = uint32_t(ptr.offset / sizeof(float));
            }
            exec = resolveStream(state, device, pointers[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return dispatch(ctx, buffers);
        });
}
}    //namespace

vkdnnError_t runtimeMoeGlobalGroup(int device, MoeGlobalGroupParams p, const void* const* addresses, const uint32_t* sizes, bool initialize)
{
    const bool inPlace = addresses[0] == addresses[1];
    p.copyOutput = !inPlace;
    return routingEmbeddingBuffers(device, addresses, sizes, p.offset, inPlace,
        [&](auto context, auto* buffers)
        {
            return moeGlobalGroupDispatch(context, buffers, p, initialize);
        });
}

vkdnnError_t runtimeSinTimeEmbed(int device, SinTimeEmbedParams p, const void* const* addresses, const uint32_t* sizes)
{
    return routingEmbeddingBuffers(device, addresses, sizes, p.offset, false,
        [&](auto context, auto* buffers)
        {
            return sinTimeEmbedDispatch(context, buffers, p);
        });
}
