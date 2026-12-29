#pragma once

#include "../core/basic_training_internal.h"

namespace
{
template <class Element = float>
vkdnnStatus_t runBasicTraining(vkdnnHandle_t handle, size_t count, BasicTrainingOp op, float alpha, float beta, float gamma,
    const void* const (&addresses)[5], uint32_t inputs, uint32_t outputs, uint32_t inPlaceOutputs = 0, bool sharedOutputs = false)
{
    return guarded(handle, [&]
        {
            BasicTrainingParams p{ op, 0, {}, 0, alpha, beta, gamma };
            return mapStatus(runtimeBasicTraining(handle->device, count, p, addresses, inputs, outputs, inPlaceOutputs, sharedOutputs, sizeof(Element) == sizeof(uint16_t)));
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

vkdnnStatus_t vkdnnSignBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, uint16_t* output, float magnitude, float threshold)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::sign, magnitude, threshold, 0, { a, output }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnElementDivBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output, float biasA, float biasB, float scale)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::divide, biasA, biasB, scale, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnAddNumberBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, uint16_t* output, float number, float scale)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::addNumber, number, scale, 0, { a, output }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnMatrixMaxBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::maximum, 0, 0, 0, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnMatrixMaxBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* output, const uint16_t* dy,
    uint16_t* da, uint16_t* db, float betaA, float betaB, float alpha)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::maximumBackward, alpha, betaA, betaB, { a, output, dy, da, db }, 0b00111, 0b11000, 0, true);
}

vkdnnStatus_t vkdnnZeroLimitBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output, float threshold)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::zeroLimit, threshold, 0, 0, { a, b, output }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnL1LossBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, uint16_t* gradient, float alpha, float beta)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::l1Backward, alpha, beta, 0, { prediction, target, gradient }, 0b00011, 0b00100, 0b00100);
}

vkdnnStatus_t vkdnnKlLvBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* logVariance, uint16_t* gradient, float alpha, float beta)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::klBackward, alpha, beta, 0, { logVariance, gradient }, 0b00001, 0b00010, 0b00010);
}

vkdnnStatus_t vkdnnAdaDeltaUpdateBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* gradient, float* meanGradientSquared, float* meanUpdateSquared,
    uint16_t* update, float rho, float epsilon)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::adaDelta, rho, epsilon, 0, { gradient, meanGradientSquared, meanUpdateSquared, update }, 0b00001, 0b01110, 0b01000);
}

vkdnnStatus_t vkdnnRmsPropUpdateBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* gradient, float* meanGradientSquared, uint16_t* update, float rho, float epsilon)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::rmsProp, rho, epsilon, 0, { gradient, meanGradientSquared, update }, 0b00001, 0b00110, 0b00100);
}

vkdnnStatus_t vkdnnReparamForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* mean, const uint16_t* logVariance, const uint16_t* noise, uint16_t* output)
{
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::reparamForward, 0, 0, 0, { mean, logVariance, noise, output }, 0b00111, 0b01000, 0b01000);
}

vkdnnStatus_t vkdnnReparamBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* logVariance, const uint16_t* noise, const uint16_t* dy,
    uint16_t* dMean, uint16_t* dLogVariance, float alphaMean, float alphaLogVariance)
{
    uint32_t outputs = 0;
    if (alphaMean != 0) { outputs |= 8u; }
    if (alphaLogVariance != 0) { outputs |= 16u; }
    return runBasicTraining<uint16_t>(handle, count, BasicTrainingOp::reparamBackward, alphaMean, alphaLogVariance, 0,
        { logVariance, noise, dy, dMean, dLogVariance }, 0b00111, outputs, 0, true);
}
