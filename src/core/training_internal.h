#pragma once

#include "vkdnn/vkdnn.h"

namespace vkdnnTraining
{
enum Operation : uint32_t
{
    BatchTrain,
    BatchInference,
    BatchBackward,
    GroupForward,
    GroupBackward,
    LrnForward,
    LrnBackward,
    DropoutForward,
    DropoutBackward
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

vkdnnError_t run(int device, Params params, const Argument (&args)[8]);
}    //namespace vkdnnTraining
