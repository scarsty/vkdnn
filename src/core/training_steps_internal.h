#pragma once
#include "runtime_internal.h"
namespace vkdnn
{
enum class TrainingStep : uint32_t
{
    add = 0,
    maximum = 3,
    average = 5,
    norm = 7,
    clip = 8,
    adamW = 9,
    scores = 10,
    output,
    scoreGrad,
    queryGrad,
    keyGrad,
    valueGrad,
    blocks,
    normalize,
    sharedScores,
    sharedOutput,
    partialValue,
    mergeValue,
    gate = 22,
    gateGrad,
    combine,
    expertGrad,
    weightGrad,
    sharedGrad,
    planCount = 28,
    planPrefix,
    planFill,
    reorder,
    dispatchGrad,
    balance,
    unscale,
    accumulate,
    streamStats = 36,
    streamOutput,
    streamDelta,
    streamDQ,
    streamDKV,
    streamMergeStats,
    streamMergeVector,
    streamOnline,
    streamOnlinePair,
    streamDQPair,
    streamDKVPair,
    streamTiled = 47,
    streamTiledGrad,
    streamNormalize,
    streamProduct,
    streamProductDQ,
    streamProductDKV,
    streamMergeKV,
    streamMergeOnline,
    streamDenseGrad,
    streamDenseDQ,
    streamSplitProduct,
    streamSplitDQ,
    streamMergeProduct,
    swiglu = 61,
    swigluGrad,
    expertLinear,
    expertDX,
    expertDW,
    expertNarrow,
    expertNarrowDX,
    expertNarrowDW,
    expertWideDX,
    expertPanel,
    expertPanelDX,
    expertPanelDW,
    expertPanelShort,
    expertPanelWideDX,
    addBroadcastGrad
};
static constexpr uint32_t intervalMask = 6;
struct StepParams
{
    TrainingStep op;
    uint32_t rows, width, inner, groupSize, queries, causal, offset[4];
    float scale, b1, b2, eps, decay, invFirst, invSecond;
    uint32_t extra[4], mask, heads, seedLow, seedHigh;
    float dropout;
    uint32_t parts, first, batchRows;
};
static_assert(sizeof(StepParams) == 120);
struct StepBuffers
{
    const void* address[10];
    uint32_t count[10];
    uint32_t windowHint = 0;
};
vkdnnError_t runSteps(int device, StepParams p, const StepBuffers& data);
vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups, bool* usedTiles = nullptr);
}    //namespace vkdnn
