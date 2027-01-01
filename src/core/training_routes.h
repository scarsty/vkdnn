#pragma once
#include "basic_training_internal.h"
#include "runtime_internal.h"
#include "training_internal.h"

namespace vkdnn
{
struct TrainingRoutes
{
    bool channelStrips = false;
    uint32_t gradientPlanes = 0;
    uint32_t inferenceTiles = 0;
    bool wideInference = false, gridInference = false;
    bool vectorGradient = false, splitGradient = false;
    bool wideDropout = false;
};
struct BatchPlaneStages
{
    uint32_t statistics, apply, partialGroups;
};
TrainingRoutes classifyTrainingRoutes(ContextHandle context, const Params& p);
BatchPlaneStages planBatchPlane(const Params& p, uint32_t partial);

enum class BasicKernel
{
    Scalar,
    Pair,
    Vector,
    L1,
    Kl,
    Reparam,
    RmsProp,
    Bf16
};
struct BasicTrainingPlan
{
    BasicKernel kernel;
    uint32_t bindings, x, y, mode = 0, elements = 0;
};
BasicTrainingPlan planBasicTraining(ContextHandle context, const BasicTrainingParams& p);
BasicTrainingPlan planBasicTrainingBf16(ContextHandle context, const BasicTrainingParams& p);
}    //namespace vkdnn
