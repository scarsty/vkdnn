#pragma once

#include "../core/absmax_internal.h"

vkdnnStatus_t vkdnnAbsMaxForwardEx(vkdnnHandle_t handle, int rows, int columns, const float* x, float* y)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            return mapStatus(runtimeAbsMax(handle->device, rows, columns, x, y));
        });
}
