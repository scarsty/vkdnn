#pragma once
#include "../ops/shader_constants.h"
#include "runtime_internal.h"
namespace vkdnn
{
enum class TrainingStep : uint32_t
{
    add = TRAIN_OP_ADD,
    maximum = TRAIN_OP_MAXIMUM,
    average = TRAIN_OP_AVERAGE,
    norm = TRAIN_OP_NORM,
    clip = TRAIN_OP_CLIP,
    adamW = TRAIN_OP_ADAMW,
    scores = TRAIN_OP_SCORES,
    output = TRAIN_OP_OUTPUT,
    scoreGrad = TRAIN_OP_SCORE_GRAD,
    queryGrad = TRAIN_OP_QUERY_GRAD,
    keyGrad = TRAIN_OP_KEY_GRAD,
    valueGrad = TRAIN_OP_VALUE_GRAD,
    blocks = TRAIN_OP_BLOCKS,
    normalize = TRAIN_OP_NORMALIZE,
    sharedScores = TRAIN_OP_SHARED_SCORES,
    sharedOutput = TRAIN_OP_SHARED_OUTPUT,
    partialValue = TRAIN_OP_PARTIAL_VALUE,
    mergeValue = TRAIN_OP_MERGE_VALUE,
    gate = TRAIN_OP_GATE,
    gateGrad = TRAIN_OP_GATE_GRAD,
    combine = TRAIN_OP_COMBINE,
    expertGrad = TRAIN_OP_EXPERT_GRAD,
    weightGrad = TRAIN_OP_WEIGHT_GRAD,
    sharedGrad = TRAIN_OP_SHARED_GRAD,
    planCount = TRAIN_OP_PLAN_COUNT,
    planPrefix = TRAIN_OP_PLAN_PREFIX,
    planFill = TRAIN_OP_PLAN_FILL,
    reorder = TRAIN_OP_REORDER,
    dispatchGrad = TRAIN_OP_DISPATCH_GRAD,
    balance = TRAIN_OP_BALANCE,
    unscale = TRAIN_OP_UNSCALE,
    accumulate = TRAIN_OP_ACCUMULATE,
    streamStats = TRAIN_OP_STREAM_STATS,
    streamOutput = TRAIN_OP_STREAM_OUTPUT,
    streamDelta = TRAIN_OP_STREAM_DELTA,
    streamDQ = TRAIN_OP_STREAM_DQ,
    streamDKV = TRAIN_OP_STREAM_DKV,
    streamMergeStats = TRAIN_OP_STREAM_MERGE_STATS,
    streamMergeVector = TRAIN_OP_STREAM_MERGE_VECTOR,
    streamOnline = TRAIN_OP_STREAM_ONLINE,
    streamOnlinePair = TRAIN_OP_STREAM_ONLINE_PAIR,
    streamDQPair = TRAIN_OP_STREAM_DQ_PAIR,
    streamDKVPair = TRAIN_OP_STREAM_DKV_PAIR,
    streamTiled = TRAIN_OP_STREAM_TILED,
    streamTiledGrad = TRAIN_OP_STREAM_TILED_GRAD,
    streamNormalize = TRAIN_OP_STREAM_NORMALIZE,
    streamProduct = TRAIN_OP_STREAM_PRODUCT,
    streamProductDQ = TRAIN_OP_STREAM_PRODUCT_DQ,
    streamProductDKV = TRAIN_OP_STREAM_PRODUCT_DKV,
    streamMergeKV = TRAIN_OP_STREAM_MERGE_KV,
    streamMergeOnline = TRAIN_OP_STREAM_MERGE_ONLINE,
    streamDenseGrad = TRAIN_OP_STREAM_DENSE_GRAD,
    streamDenseDQ = TRAIN_OP_STREAM_DENSE_DQ,
    streamSplitProduct = TRAIN_OP_STREAM_SPLIT_PRODUCT,
    streamSplitDQ = TRAIN_OP_STREAM_SPLIT_DQ,
    streamMergeProduct = TRAIN_OP_STREAM_MERGE_PRODUCT,
    swiglu = TRAIN_OP_SWIGLU,
    swigluGrad = TRAIN_OP_SWIGLU_GRAD,
    expertLinear = TRAIN_OP_EXPERT_LINEAR,
    expertDX = TRAIN_OP_EXPERT_DX,
    expertDW = TRAIN_OP_EXPERT_DW,
    expertNarrow = TRAIN_OP_EXPERT_NARROW,
    expertNarrowDX = TRAIN_OP_EXPERT_NARROW_DX,
    expertNarrowDW = TRAIN_OP_EXPERT_NARROW_DW,
    expertWideDX = TRAIN_OP_EXPERT_WIDE_DX,
    expertPanel = TRAIN_OP_EXPERT_PANEL,
    expertPanelDX = TRAIN_OP_EXPERT_PANEL_DX,
    expertPanelDW = TRAIN_OP_EXPERT_PANEL_DW,
    expertPanelShort = TRAIN_OP_EXPERT_PANEL_SHORT,
    expertPanelWideDX = TRAIN_OP_EXPERT_PANEL_WIDE_DX,
    addBroadcastGrad = TRAIN_OP_ADD_BROADCAST_GRAD,
    adam = TRAIN_OP_ADAM,
    addBroadcast = TRAIN_OP_ADD_BROADCAST,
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
vkdnnError_t runSteps(int device, StepParams p, const StepBuffers& data, bool directBf16 = false, vkdnn::RouteAttempt* attempt = nullptr);
vkdnnError_t dispatchShortAttentionBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p);
vkdnnError_t dispatchExpertBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p);
vkdnnError_t dispatchMoeBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups);
vkdnnError_t dispatchBf16Step(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p);
bool supportsNarrowExpertPanels(ContextHandle context);
vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups, bool* usedTiles = nullptr);
}    //namespace vkdnn
