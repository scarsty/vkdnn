#pragma once
#include "runtime_internal.h"
namespace vkdnn
{
enum class TrainingStep : uint32_t
{
    add = 0,
    maximum = 1,
    average = 2,
    norm = 3,
    clip = 4,
    adamW = 5,
    scores = 6,
    output = 7,
    scoreGrad = 8,
    queryGrad = 9,
    keyGrad = 10,
    valueGrad = 11,
    blocks = 12,
    normalize = 13,
    sharedScores = 14,
    sharedOutput = 15,
    partialValue = 16,
    mergeValue = 17,
    gate = 18,
    gateGrad = 19,
    combine = 20,
    expertGrad = 21,
    weightGrad = 22,
    sharedGrad = 23,
    planCount = 24,
    planPrefix = 25,
    planFill = 26,
    reorder = 27,
    dispatchGrad = 28,
    balance = 29,
    unscale = 30,
    accumulate = 31,
    streamStats = 32,
    streamOutput = 33,
    streamDelta = 34,
    streamDQ = 35,
    streamDKV = 36,
    streamMergeStats = 37,
    streamMergeVector = 38,
    streamOnline = 39,
    streamOnlinePair = 40,
    streamDQPair = 41,
    streamDKVPair = 42,
    streamTiled = 43,
    streamTiledGrad = 44,
    streamNormalize = 45,
    streamProduct = 46,
    streamProductDQ = 47,
    streamProductDKV = 48,
    streamMergeKV = 49,
    streamMergeOnline = 50,
    streamDenseGrad = 51,
    streamDenseDQ = 52,
    streamSplitProduct = 53,
    streamSplitDQ = 54,
    streamMergeProduct = 55,
    swiglu = 56,
    swigluGrad = 57,
    expertLinear = 58,
    expertDX = 59,
    expertDW = 60,
    expertNarrow = 61,
    expertNarrowDX = 62,
    expertNarrowDW = 63,
    expertWideDX = 64,
    expertPanel = 65,
    expertPanelDX = 66,
    expertPanelDW = 67,
    expertPanelShort = 68,
    expertPanelWideDX = 69,
    addBroadcastGrad = 70,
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
