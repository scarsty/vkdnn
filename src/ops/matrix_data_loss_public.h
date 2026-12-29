#pragma once

#include "../core/matrix_data_loss_internal.h"

vkdnnStatus_t vkdnnConvertDataEx(vkdnnHandle_t handle, size_t count, const void* source, vkdnnDataType_t sourceType, void* destination, vkdnnDataType_t destinationType)
{
    return guarded(handle, [&]
        {
            return mapStatus(runtimeConvertData(handle->device, count, source, sourceType, destination, destinationType));
        });
}

vkdnnStatus_t vkdnnCrossEntropyForwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target, float* output, float bias, float scale, int binary)
{
    return guarded(handle, [&]
        {
            if (binary != 0 && binary != 1) { return VKDNN_STATUS_BAD_PARAM; }
            CrossEntropyParams p{ 0, 0, 0, 0, uint32_t(binary), bias, scale };
            return mapStatus(runtimeCrossEntropy(handle->device, count, prediction, target, output, p));
        });
}
vkdnnStatus_t vkdnnCrossEntropyForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, uint16_t* output, float bias, float scale, int binary)
{
    return guarded(handle, [&]
        {
            if (binary != 0 && binary != 1) { return VKDNN_STATUS_BAD_PARAM; }
            CrossEntropyParams p{ 0, 0, 0, 0, uint32_t(binary), bias, scale };
            return mapStatus(runtimeCrossEntropy(handle->device, count, prediction, target, output, p, true));
        });
}
