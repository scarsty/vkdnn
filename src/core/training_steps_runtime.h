#pragma once
#include "training_steps_routes.h"
namespace vkdnn
{
vkdnnError_t runSteps(int device, StepParams p, const StepBuffers& data, bool directBf16, vkdnn::RouteAttempt* attempt)
{
    vkdnnMemory_t mems[10]{};
    size_t offsets[10]{};
    const auto layout = trainingLayout(p.op, directBf16);
    const auto width = [&](unsigned i)
    {
        return layout.bytes[i];
    };
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice)
            {
                return vkdnnErrorInvalidDevice;
            }
            Pointer ptr[10]{};
            for (unsigned i = 0; i < 10; ++i)
            {
                if (!data.count[i])
                {
                    continue;
                }
                auto& a = ptr[i];
                a = locate(state, data.address[i]);
                if (data.count[i] > SIZE_MAX / 4)
                {
                    return vkdnnErrorNotSupported;
                }
                if (!fits(a, size_t(data.count[i]) * width(i)) || a.offset % width(i))
                {
                    return vkdnnErrorInvalidValue;
                }
                if (a.allocation->device != device)
                {
                    return vkdnnErrorInvalidDevice;
                }
                if (a.offset / width(i) > UINT32_MAX - data.count[i])
                {
                    return vkdnnErrorNotSupported;
                }
                for (unsigned j = 0; j < i; ++j)
                {
                    if (!data.count[j])
                    {
                        continue;
                    }
                    auto& b = ptr[j];
                    if (a.allocation == b.allocation && a.offset < b.offset + data.count[j] * width(j) && b.offset < a.offset + data.count[i] * width(i))
                    {
                        return vkdnnErrorInvalidValue;
                    }
                }
                mems[i] = a.allocation->memory;
                offsets[i] = a.offset;
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return dispatchTrainingSequence(ctx, p, data, mems, offsets, layout);
        },
        attempt);
}
}    //namespace vkdnn
