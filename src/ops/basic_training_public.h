#pragma once

#include "../core/basic_training_internal.h"

namespace
{
vkdnnStatus_t runBasicTraining(vkdnnHandle_t handle, size_t count, BasicTrainingOp op, float alpha, float beta, float gamma,
    const void* const (&addresses)[5], uint32_t inputs, uint32_t outputs, uint32_t inPlaceOutputs = 0, bool sharedOutputs = false)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            BasicTrainingParams p{ op, 0, {}, 0, alpha, beta, gamma };
            return mapStatus(runtimeBasicTraining(handle->device, count, p, addresses, inputs, outputs, inPlaceOutputs, sharedOutputs));
        });
}
}    //namespace

vkdnnStatus_t vkdnnSignEx(vkdnnHandle_t handle, size_t count, const float* a, float* output, float magnitude, float threshold)
{
    return runBasicTraining(handle, count, BasicTrainingOp::sign, magnitude, threshold, 0, { a, output }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnElementDivEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output, float biasA, float biasB, float scale)
{
    return runBasicTraining(handle, count, BasicTrainingOp::divide, biasA, biasB, scale, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnAddNumberEx(vkdnnHandle_t handle, size_t count, const float* a, float* output, float number, float scale)
{
    return runBasicTraining(handle, count, BasicTrainingOp::addNumber, number, scale, 0, { a, output }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnMatrixMaxEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output)
{
    return runBasicTraining(handle, count, BasicTrainingOp::maximum, 0, 0, 0, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnMatrixMaxBackwardEx(vkdnnHandle_t handle, size_t count, const float* a, const float* output, const float* dy,
    float* da, float* db, float betaA, float betaB, float alpha)
{
    return runBasicTraining(handle, count, BasicTrainingOp::maximumBackward, alpha, betaA, betaB, { a, output, dy, da, db }, 0b00111, 0b11000, 0, true);
}

vkdnnStatus_t vkdnnZeroLimitEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output, float threshold)
{
    return runBasicTraining(handle, count, BasicTrainingOp::zeroLimit, threshold, 0, 0, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnL1LossBackwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target, float* gradient, float alpha, float beta)
{
    return runBasicTraining(handle, count, BasicTrainingOp::l1Backward, alpha, beta, 0, { prediction, target, gradient }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnKlLvBackwardEx(vkdnnHandle_t handle, size_t count, const float* logVariance, float* gradient, float alpha, float beta)
{
    return runBasicTraining(handle, count, BasicTrainingOp::klBackward, alpha, beta, 0, { logVariance, gradient }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnAdaDeltaUpdateEx(vkdnnHandle_t handle, size_t count, const float* gradient, float* meanGradientSquared, float* meanUpdateSquared,
    float* update, float rho, float epsilon)
{
    return runBasicTraining(handle, count, BasicTrainingOp::adaDelta, rho, epsilon, 0, { gradient, meanGradientSquared, meanUpdateSquared, update }, 0b00001, 0b01110, 0b01000);
}

vkdnnStatus_t vkdnnRmsPropUpdateEx(vkdnnHandle_t handle, size_t count, const float* gradient, float* meanGradientSquared, float* update, float rho, float epsilon)
{
    return runBasicTraining(handle, count, BasicTrainingOp::rmsProp, rho, epsilon, 0, { gradient, meanGradientSquared, update }, 0b00001, 0b00110, 0b00100);
}

vkdnnStatus_t vkdnnReparamForwardEx(vkdnnHandle_t handle, size_t count, const float* mean, const float* logVariance, const float* noise, float* output)
{
    return runBasicTraining(handle, count, BasicTrainingOp::reparamForward, 0, 0, 0, { mean, logVariance, noise, output }, 0b00111, 0b01000, 0b01000);
}

vkdnnStatus_t vkdnnReparamBackwardEx(vkdnnHandle_t handle, size_t count, const float* logVariance, const float* noise, const float* dy,
    float* dMean, float* dLogVariance, float alphaMean, float alphaLogVariance)
{
    uint32_t outputs = 0;
    if (alphaMean != 0) { outputs |= 8u; }
    if (alphaLogVariance != 0) { outputs |= 16u; }
    return runBasicTraining(handle, count, BasicTrainingOp::reparamBackward, alphaMean, alphaLogVariance, 0,
        { logVariance, noise, dy, dMean, dLogVariance }, 0b00111, outputs, 0, true);
}
