#pragma once

#include "../ops/shader_constants.h"
#include "vkdnn/vkdnn.h"

enum class BasicTrainingOp : uint32_t
{
    sign = BASIC_TRAINING_SIGN,
    divide = BASIC_TRAINING_DIVIDE,
    addNumber = BASIC_TRAINING_ADD_NUMBER,
    maximum = BASIC_TRAINING_MAXIMUM,
    zeroLimit = BASIC_TRAINING_ZERO_LIMIT,
    l1Backward = BASIC_TRAINING_L1_BACKWARD,
    klBackward = BASIC_TRAINING_KL_BACKWARD,
    adaDelta = BASIC_TRAINING_ADA_DELTA,
    rmsProp = BASIC_TRAINING_RMS_PROP,
    reparamForward = BASIC_TRAINING_REPARAM_FORWARD,
    maximumBackward = BASIC_TRAINING_MAXIMUM_BACKWARD,
    reparamBackward = BASIC_TRAINING_REPARAM_BACKWARD
};

struct BasicTrainingParams
{
    BasicTrainingOp op;
    uint32_t count, offset[5], flags;
    float alpha, beta, gamma;
};

vkdnnError_t runtimeBasicTraining(int device, size_t count, BasicTrainingParams params, const void* const* addresses,
    uint32_t inputs, uint32_t outputs, uint32_t inPlaceOutputs = 0, bool sharedOutputs = false, bool bf16 = false);
