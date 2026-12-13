#pragma once

#include "absmax_internal.h"

vkdnnError_t runtimeAbsMax(int device, int rows, int columns, const float* x, float* y)
{
    if (rows <= 0 || columns <= 0) { return vkdnnErrorInvalidValue; }
    const uint64_t count = uint64_t(rows) * uint64_t(columns);
    if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
    const size_t bytes = size_t(count) * sizeof(float);
    return runtimeProduct(device, x, bytes, nullptr, 0, y, bytes, GemmParams{}, [&](auto context, auto input, auto, auto output, const auto& offsets)
        {
            return absMaxDispatch(context, input, output, { uint32_t(rows), uint32_t(columns), 1, offsets.aOffset, offsets.cOffset, 0 });
        },
        nullptr, 0, true);
}

vkdnnError_t runtimeIsamax(int device, int n, const float* x, int incx, int* result)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            if (!result || locate(state, result).allocation) { return vkdnnErrorInvalidValue; }
            if (n <= 0 || incx <= 0)
            {
                *result = 0;
                return vkdnnSuccess;
            }
            auto input = locate(state, x);
            const uint64_t count = uint64_t(n - 1) * uint64_t(incx) + 1;
            if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
            if (!fits(input, size_t(count) * sizeof(float)) || input.offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
            if (input.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            const auto offset = input.offset / sizeof(float);
            if (offset + count > UINT32_MAX) { return vkdnnErrorNotSupported; }
            return absMaxIndex(input.allocation->context, input.allocation->memory,
                { uint32_t(n), 1, uint32_t(incx), uint32_t(offset), 0, 1 }, result);
        });
}
