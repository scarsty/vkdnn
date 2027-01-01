#pragma once

#include "../ops/shader_constants.h"
#include "vkdnn/vkdnn.h"

namespace vkdnn
{
enum Operation : uint32_t
{
    BatchTrain = TRAIN_OPERATION_BATCH_TRAIN,
    BatchInference = TRAIN_OPERATION_BATCH_INFERENCE,
    BatchBackward = TRAIN_OPERATION_BATCH_BACKWARD,
    GroupForward = TRAIN_OPERATION_GROUP_FORWARD,
    GroupBackward = TRAIN_OPERATION_GROUP_BACKWARD,
    LrnForward = TRAIN_OPERATION_LRN_FORWARD,
    LrnBackward = TRAIN_OPERATION_LRN_BACKWARD,
    DropoutForward = TRAIN_OPERATION_DROPOUT_FORWARD,
    DropoutBackward = TRAIN_OPERATION_DROPOUT_BACKWARD
};

struct Params
{
    uint32_t op, count, channels, spatial, owners, inner, activation, flags, offset[8];
    float alpha, beta, alphaParam, betaParam, epsilon, factor, lrnAlpha, lrnBeta;
    uint32_t seedLow, seedHigh, counterLow, counterHigh;
};
static_assert(sizeof(Params) == 112);

struct Argument
{
    const void* address = nullptr;
    uint32_t elements = 0;
};

vkdnnError_t run(int device, Params params, const Argument (&args)[8], bool bf16Storage = false, RouteAttempt* attempt = nullptr);
}    //namespace vkdnn
