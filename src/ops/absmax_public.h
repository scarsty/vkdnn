#pragma once

#include "../core/absmax_internal.h"

vkdnnStatus_t vkdnnAbsMaxForwardEx(vkdnnHandle_t handle, int rows, int columns, const float* x, float* y)
{
    return guarded(handle, [&]
        {
            return mapStatus(runtimeAbsMax(handle->device, rows, columns, x, y));
        });
}
vkdnnStatus_t vkdnnAbsMaxForwardBFloat16(vkdnnHandle_t handle, int rows, int columns, const uint16_t* x, uint16_t* y)
{
    return guarded(handle, [&]
        {
            return mapStatus(runtimeAbsMax(handle->device, rows, columns, x, y, true));
        });
}
