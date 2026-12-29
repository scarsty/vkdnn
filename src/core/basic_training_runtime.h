#pragma once

#include "basic_training_internal.h"

namespace vkdnn
{
vkdnnError_t basicTrainingDispatch(ContextHandle, vkdnnMemory_t*, const BasicTrainingParams&, bool bf16);
}

vkdnnError_t runtimeBasicTraining(int device, size_t count, BasicTrainingParams p, const void* const* addresses,
    uint32_t inputs, uint32_t outputs, uint32_t inPlaceOutputs, bool sharedOutputs, bool bf16)
{
    if (!count || !outputs)
    {
        return guarded([&](Runtime&)
            {
                return device != currentDevice ? vkdnnErrorInvalidDevice : vkdnnSuccess;
            });
    }
    if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
    vkdnnMemory_t buffers[5]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            p.count = uint32_t(count);
            p.flags = outputs;
            size_t sizes[5]{};
            const bool adaDelta = p.op == BasicTrainingOp::adaDelta;
            const bool optimizer = adaDelta || p.op == BasicTrainingOp::rmsProp;
            Pointer pointers[5]{};
            for (uint32_t i = 0; i < 5; ++i)
            {
                const auto bit = 1u << i;
                if (!((inputs | outputs) & bit))
                {
                    buffers[i] = buffers[0];
                    continue;
                }
                const bool stateBuffer = optimizer && (i == 1 || (adaDelta && i == 2));
                const size_t width = bf16 && !stateBuffer ? sizeof(uint16_t) : sizeof(float);
                const size_t bytes = count * width;
                sizes[i] = bytes;
                auto& current = pointers[i];
                current = locate(state, addresses[i]);
                if (!fits(current, bytes) || current.offset % width) { return vkdnnErrorInvalidValue; }
                if (current.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (current.offset / width > uint64_t(UINT32_MAX) + 1 - count) { return vkdnnErrorNotSupported; }
                for (uint32_t j = 0; j < i; ++j)
                {
                    const auto otherBit = 1u << j;
                    if (!(outputs & (bit | otherBit))) { continue; }
                    const auto& previous = pointers[j];
                    if (current.allocation != previous.allocation || current.offset >= previous.offset + sizes[j] || previous.offset >= current.offset + bytes) { continue; }
                    if (current.offset != previous.offset || bytes != sizes[j]) { return vkdnnErrorNotSupported; }
                    if ((outputs & bit) && (outputs & otherBit))
                    {
                        if (!sharedOutputs) { return vkdnnErrorNotSupported; }
                        p.flags |= 32u;
                    }
                    else if (!((bit | otherBit) & inPlaceOutputs)) { return vkdnnErrorNotSupported; }
                }
                buffers[i] = current.allocation->memory;
                p.offset[i] = uint32_t(current.offset / width);
            }
            exec = resolveStream(state, device, pointers[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return basicTrainingDispatch(ctx, buffers, p, bf16);
        });
}
