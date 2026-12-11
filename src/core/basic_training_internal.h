#pragma once

#include "vkdnn/vkdnn.h"

enum class BasicTrainingOp : uint32_t
{
    sign,
    divide,
    addNumber,
    maximum,
    zeroLimit,
    l1Backward,
    klBackward,
    adaDelta,
    rmsProp,
    reparamForward,
    maximumBackward,
    reparamBackward
};

struct BasicTrainingParams
{
    BasicTrainingOp op;
    uint32_t count, offset[5], flags;
    float alpha, beta, gamma;
};

vkdnnError_t runtimeBasicTraining(int device, size_t count, BasicTrainingParams params, const void* const* addresses,
    uint32_t inputs, uint32_t outputs, uint32_t inPlaceOutputs = 0, bool sharedOutputs = false);
