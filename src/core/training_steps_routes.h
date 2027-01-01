#pragma once
#include "training_steps_internal.h"
namespace vkdnn
{
struct TrainingLayout
{
    bool attention, expert, moe, directBf16;
    size_t bytes[10];
};
TrainingLayout trainingLayout(TrainingStep op, bool directBf16);
struct ExpertRoutes
{
    bool panel, forwardPanel, smallPanel, small, joint, widePanel, shortRows;
    TrainingStep dx;
    uint64_t dxGroups;
};
ExpertRoutes planExpertRoutes(ContextHandle ctx, const StepParams& p, const size_t* offsets);
struct AttentionRoutes
{
    bool tiled, online, pair, share, shareValues;
    uint32_t tiles;
};
AttentionRoutes planAttentionRoutes(const StepParams& p, const StepBuffers& data, const size_t* offsets);
vkdnnError_t dispatchTrainingSequence(ContextHandle ctx, StepParams p, const StepBuffers& data, vkdnnMemory_t* mems, const size_t* offsets, const TrainingLayout& layout);
struct TrainingStepRoutes
{
    bool jointSupported, narrowProjection;
    uint32_t reductionTiles = 0, reductionMode = TRAIN_ROUTE_GENERIC;
    bool vectorAdam, specialized, subgroupMerge, subgroupExpert, extendedGradient;
    uint32_t attentionParts = 0;
    uint32_t expertTiles = 0, expertMode = 0;
    bool vectorGate;
    uint32_t scoreBytes, partialBytes;
    bool skipTiled, vectorGradient;
    bool parallelPlan, wideSelection, chunkedPlan;
};
struct Bf16StepPlan
{
    uint32_t groups, perGroup, extent;
};
TrainingStepRoutes classifyTrainingStep(ContextHandle context, const StepParams& p, uint32_t groups);
Bf16StepPlan planBf16Step(ContextHandle context, const StepParams& p);
enum class Bf16StepKernel
{
    ShortAttention,
    Expert,
    Moe,
    General
};
struct Bf16StepDispatch
{
    uint32_t x = 0, y = 0, first = 0, second = 0, third = 0, fourth = 0;
};
Bf16StepDispatch planBf16Dispatch(ContextHandle context, const StepParams& p, Bf16StepKernel kernel, uint32_t groups = 0);
}    //namespace vkdnn
