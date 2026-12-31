#pragma once
#include "training_steps_internal.h"
namespace vkdnn
{
static constexpr uint32_t trainingSteps32[] =
#include "training_steps_spv.inc"
    ;
static constexpr uint32_t trainingSteps64[] =
#include "training_steps_index64_spv.inc"
    ;
static constexpr uint32_t streaming32[] =
#include "streaming_attention_spv.inc"
    ;
static constexpr uint32_t streaming64[] =
#include "streaming_attention_index64_spv.inc"
    ;
static constexpr uint32_t tiled32[] =
#include "tiled_attention_spv.inc"
    ;
static constexpr uint32_t tiled64[] =
#include "tiled_attention_index64_spv.inc"
    ;
static constexpr uint32_t selection32[] =
#include "block_selection_spv.inc"
    ;
static constexpr uint32_t selection64[] =
#include "block_selection_index64_spv.inc"
    ;

constexpr uint32_t streamingRoute(TrainingStep op)
{
    switch (op)
    {
    case TrainingStep::streamStats: return STREAM_STATS;
    case TrainingStep::streamOutput: return STREAM_OUTPUT;
    case TrainingStep::streamDelta: return STREAM_DELTA;
    case TrainingStep::streamDQ: return STREAM_DQ;
    case TrainingStep::streamDKV: return STREAM_DKV;
    case TrainingStep::streamMergeStats: return STREAM_MERGE_STATS;
    case TrainingStep::streamMergeVector: return STREAM_MERGE_VECTOR;
    case TrainingStep::streamOnline: return STREAM_ONLINE;
    case TrainingStep::streamOnlinePair: return STREAM_ONLINE_PAIR;
    case TrainingStep::streamDQPair: return STREAM_DQ_PAIR;
    case TrainingStep::streamDKVPair: return STREAM_DKV_PAIR;
    case TrainingStep::streamMergeOnline: return STREAM_MERGE_ONLINE;
    case TrainingStep::streamDenseGrad: return STREAM_DENSE_GRAD;
    case TrainingStep::streamDenseDQ: return STREAM_DENSE_DQ;
    default: return STREAM_STATS;
    }
}

constexpr uint32_t tiledRoute(TrainingStep op)
{
    switch (op)
    {
    case TrainingStep::streamTiled: return TILED_SCORES;
    case TrainingStep::streamTiledGrad: return TILED_SCORE_GRAD;
    case TrainingStep::streamNormalize: return TILED_NORMALIZE;
    case TrainingStep::streamProduct: return TILED_PRODUCT;
    case TrainingStep::streamProductDQ: return TILED_PRODUCT_DQ;
    case TrainingStep::streamProductDKV: return TILED_PRODUCT_DKV;
    case TrainingStep::streamMergeKV: return TILED_MERGE_KV;
    case TrainingStep::streamSplitProduct: return TILED_SPLIT_OUTPUT;
    case TrainingStep::streamSplitDQ: return TILED_SPLIT_DQ;
    case TrainingStep::streamMergeProduct: return TILED_MERGE_PRODUCT;
    default: return TILED_SCORES;
    }
}

vkdnnError_t dispatchShortAttentionBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p)
{
    if (!context->bf16CooperativeSupported || !context->softmaxSubgroupSupported || !context->isNvidiaVendor()) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "attention_short_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "attention_short_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

    const uint32_t gx = std::min(p.rows, context->properties.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 5, narrow, &p, sizeof(p), gx, (p.rows - 1) / gx + 1, p.width, nullptr, p.inner);
}
vkdnnError_t dispatchExpertBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p)
{
    if (!context->bf16WorkgroupDepth || context->properties.limits.maxComputeSharedMemorySize < 64 * 64 * sizeof(float)) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "expert_linear_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "expert_linear_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

    const bool dw = p.op == TrainingStep::expertDW;
    const uint32_t columns = p.op == TrainingStep::expertLinear ? p.width : p.inner;
    const uint32_t groups = dw ? p.groupSize * (p.width / 64) : p.rows / 64 + p.groupSize;
    const auto& limits = context->properties.limits;
    if (groups > limits.maxComputeWorkGroupCount[0] || columns / 64 > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    return dispatchBuffers(context, buffers, 4, narrow, &p, sizeof(p), groups, columns / 64, uint32_t(p.op), nullptr, p.inner, p.width);
}
vkdnnError_t dispatchMoeBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups)
{
    if (!context->bf16CooperativeSupported || !context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "moe_training_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "moe_training_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    if (p.op == TrainingStep::gate || p.op == TrainingStep::gateGrad || p.op == TrainingStep::balance || p.op == TrainingStep::weightGrad)
    {
        groups = (groups - 1) / 4 + 1;
    }
    const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (groups - 1) / gx + 1, static_cast<uint32_t>(p.op), nullptr, p.width);
}

vkdnnError_t dispatchBf16Step(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p)
{
    if (!context->bf16CooperativeSupported || !context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "training_steps_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "training_steps_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    const uint32_t count = p.op == TrainingStep::addBroadcastGrad ? p.groupSize * p.inner : p.rows;
    uint32_t perGroup = 128;
    if (p.op <= TrainingStep::norm && p.inner == 1) { perGroup = 4; }
    if (p.op == TrainingStep::addBroadcastGrad && p.rows * p.width >= 32)
    {
        perGroup = count >= 8192 ? 16 : 4;
    }
    if (p.op == TrainingStep::addBroadcast && ((p.rows | p.offset[0] | p.offset[2]) % 4 == 0)) { perGroup *= 4; }
    if (p.op == TrainingStep::accumulate && ((p.rows | p.offset[0] | p.offset[1]) % 4 == 0)) { perGroup *= 4; }
    if (p.op == TrainingStep::swiglu && p.offset[0] % 8 == 0 && (p.rows | p.offset[1]) % 4 == 0) { perGroup *= 4; }
    const uint32_t groups = (count - 1) / perGroup + 1;
    const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (groups - 1) / gx + 1, static_cast<uint32_t>(p.op), nullptr, perGroup, p.op == TrainingStep::addBroadcast ? p.inner : p.width);
}

bool supportsNarrowExpertPanels(ContextHandle context)
{
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    return vendor == DeviceVendor::Nvidia || vendor == DeviceVendor::Amd;
}

vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups, bool* usedTiles)
{
    static constexpr ShaderBinary code[] = { trainingSteps32, trainingSteps64 };
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const bool nvidia = vendor == DeviceVendor::Nvidia;
    const auto& jointLimits = context->properties.limits;
    const bool jointSupported = nvidia && context->biasChunkSupported && jointLimits.maxPerStageDescriptorStorageBuffers >= 6 && jointLimits.maxDescriptorSetStorageBuffers >= 6 && jointLimits.maxPerStageResources >= 6;
    const bool narrowProjection = jointSupported && p.op == TrainingStep::expertPanelShort && p.inner >= 128 && p.width < 64 && !p.queries && groups <= UINT32_MAX / 4;
    if (narrowProjection || ((p.op == TrainingStep::expertDX || p.op == TrainingStep::expertGrad) && usedTiles))
    {
        const auto& limits = context->properties.limits;
        if (!jointSupported)
        {
            return vkdnnSuccess;
        }
        static constexpr uint32_t joint32[] =
#include "expert_joint_spv.inc"
            ;
        static constexpr uint32_t joint64[] =
#include "expert_joint_index64_spv.inc"
            ;
        static constexpr ShaderBinary joint[] = { joint32, joint64 };
        if (narrowProjection)
        {
            const uint32_t count = groups * 4, gx = std::min(count, limits.maxComputeWorkGroupCount[0]);
            if ((count - 1) / gx >= limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[0] };
            return dispatchBuffers(context, io, 6, joint, &p, sizeof(p), gx, (count - 1) / gx + 1, MOE_NARROW_PROJECTION);
        }
        if (p.op == TrainingStep::expertGrad)
        {
            const uint32_t pairs = (groups - 1) / 2 + 1;
            const uint32_t gx = std::min(pairs, limits.maxComputeWorkGroupCount[0]);
            if ((pairs - 1) / gx >= limits.maxComputeWorkGroupCount[1]) { return vkdnnSuccess; }
            *usedTiles = true;
            return dispatchBuffers(context, buffers, 6, joint, &p, sizeof(p), gx, (pairs - 1) / gx + 1, MOE_COMBINE_GRADIENT);
        }
        uint32_t count = (p.rows / 32 + p.groupSize + p.groupSize * (p.width / 32)) * (p.inner / 32);
        uint32_t x = std::min(count, limits.maxComputeWorkGroupCount[0]);
        if ((count - 1) / x >= limits.maxComputeWorkGroupCount[1] || limits.maxComputeSharedMemorySize < 16384) { return vkdnnSuccess; }
        *usedTiles = true;
        return dispatchBuffers(context, buffers, 6, joint, &p, sizeof(p), x, (count - 1) / x + 1, MOE_EXPERT_JOINT);
    }
    if (p.op == TrainingStep::addBroadcastGrad)
    {
        const auto& limits = context->properties.limits;
        auto launch = [&](vkdnnMemory_t* io, const StepParams& stage, uint32_t size, uint32_t mode)
        {
            uint32_t gx = std::min(size, limits.maxComputeWorkGroupCount[0]);
            uint32_t gy = (size - 1) / gx + 1;
            if (gy > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), gx, gy, mode, nullptr, static_cast<uint32_t>(stage.op));
        };
        uint32_t count = p.groupSize * p.width * p.inner;
        // Copy dy while reducing each batch partition. Merge the partials over width.
        const uint32_t parts = p.rows >= 16 ? 4 : 1;
        const size_t bytes = size_t(count) * parts * sizeof(float);
        auto status = reservePartial(context, bytes);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        auto scratch = context->convolutionPartial;
        auto stage = p;
        stage.offset[3] = 0;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
        stage.queries = parts;
        const bool packed = ((count | p.offset[0] | p.offset[1]) & 3u) == 0;
        uint32_t work = (packed ? count / 4 : count) * parts;
        status = launch(io, stage, (work + 63) / 64, packed ? TRAIN_ROUTE_BROADCAST_PACKED : TRAIN_ROUTE_BROADCAST);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        stage.offset[0] = 0;
        vkdnnMemory_t merge[] = { scratch, buffers[1], buffers[2], buffers[1] };
        return launch(merge, stage, groups, TRAIN_ROUTE_BROADCAST_MERGE);
    }
    if (vendor == DeviceVendor::Amd && p.op == TrainingStep::add && p.width <= 4 && p.inner >= 64)
    {
        const uint32_t tiles = (p.rows - 1) / 64 + 1;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, TRAIN_ROUTE_WIDE_ADD, nullptr, static_cast<uint32_t>(p.op));
    }
    // Neighbouring lanes load adjacent columns instead of striding across the reduction axis.
    const bool reduction = p.op == TrainingStep::add || p.op == TrainingStep::maximum || p.op == TrainingStep::average || p.op == TrainingStep::norm;
    const bool splitNorm = p.op == TrainingStep::norm && p.width <= 64 && p.width >= 32 && p.inner % 16 == 0;
    // A single lane per column needs more independent outputs to fill the AMD device.
    const bool amdColumns = vendor == DeviceVendor::Amd && (splitNorm || p.rows >= 32768);
    if ((nvidia || amdColumns) && reduction && p.inner >= 32 && p.rows >= 4096 && p.width <= 128)
    {
        const uint32_t tiles = splitNorm ? p.rows / 16 : (p.rows - 1) / 64 + 1;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t route = TRAIN_ROUTE_REDUCTION_WIDE;
        if (p.op == TrainingStep::average) { route = TRAIN_ROUTE_REDUCTION_AVERAGE; }
        if (p.op == TrainingStep::norm) { route = TRAIN_ROUTE_REDUCTION_NORM; }
        if (splitNorm) { route = TRAIN_ROUTE_REDUCTION_STATS; }
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, route, nullptr, static_cast<uint32_t>(p.op));
    }
    if (p.op == TrainingStep::adamW && vendor == DeviceVendor::Amd && p.rows >= 262144
        && ((p.rows | p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3u) == 0)
    {
        const uint32_t tiles = (p.rows - 1) / 256 + 1;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, TRAIN_ROUTE_EXPERT, nullptr, static_cast<uint32_t>(p.op));
    }
    const bool amdAttentionBackward = vendor == DeviceVendor::Amd && p.op >= TrainingStep::scoreGrad && p.op <= TrainingStep::valueGrad;
    const bool amdDenseAttention = vendor == DeviceVendor::Amd && (p.op == TrainingStep::scores || p.op == TrainingStep::output || p.op == TrainingStep::sharedScores || p.op == TrainingStep::sharedOutput);
    if (nvidia || amdAttentionBackward || amdDenseAttention)
    {
        auto specialized = [&](uint32_t mode, uint32_t count)
        {
            uint32_t gx = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            if (nvidia && context->biasChunkSupported && mode == TRAIN_ROUTE_SPECIAL_MERGE && p.width <= 512)
            {
                static constexpr ShaderBinary subgroup[] = { selection32, selection64 };
                return dispatchBuffers(context, buffers, 4, subgroup, &p, sizeof(p), gx, (count - 1) / gx + 1, mode, nullptr, static_cast<uint32_t>(p.op));
            }
            const uint32_t depth = mode == TRAIN_ROUTE_ATTENTION_PADDED && p.inner <= 128 ? p.inner : 0;
            return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (count - 1) / gx + 1, mode, nullptr, static_cast<uint32_t>(p.op), 0, false, depth);
        };
        using S = TrainingStep;
        if (p.op == S::norm && p.inner == 1 && p.width <= 256 && context->biasChunkSupported && (p.rows - 1) / context->properties.limits.maxComputeWorkGroupCount[0] < context->properties.limits.maxComputeWorkGroupCount[1])
        {
            static constexpr ShaderBinary subgroup[] = { selection32, selection64 };
            uint32_t gx = std::min(p.rows, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 4, subgroup, &p, sizeof(p), gx, (p.rows - 1) / gx + 1, TRAIN_ROUTE_SELECTION, nullptr, static_cast<uint32_t>(p.op));
        }
        if (p.op <= S::norm && p.inner == 1 && p.width % 128 == 0 && p.width <= 1024 && p.rows >= 128 && p.offset[0] % 4 == 0 && context->biasChunkSupported)
        {
            static constexpr ShaderBinary subgroup[] = { selection32, selection64 };
            uint32_t gx = std::min(p.rows, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 4, subgroup, &p, sizeof(p), gx, (p.rows - 1) / gx + 1, TRAIN_ROUTE_DYNAMIC_REDUCTION, nullptr, static_cast<uint32_t>(p.op), p.width / 128);
        }
        if ((p.op == S::clip || p.op == S::accumulate) && ((p.rows | p.offset[0] | p.offset[3]) & 3u) == 0)
        {
            const uint32_t route = p.op == TrainingStep::clip ? TRAIN_ROUTE_REDUCTION_TAIL : TRAIN_ROUTE_EXPERT_MERGE;
            return specialized(route, (p.rows / 4 + 63) / 64);
        }
        if (nvidia && context->biasChunkSupported && (p.op == S::weightGrad || p.op == S::expertGrad) && p.inner >= 32 && p.inner <= 128)
        {
            static constexpr ShaderBinary subgroup[] = { selection32, selection64 };
            const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 4, subgroup, &p, sizeof(p), gx, (groups - 1) / gx + 1, TRAIN_ROUTE_GENERIC, nullptr, static_cast<uint32_t>(p.op));
        }
        // Complete tiles avoid boundary checks on aligned products.
        if (((p.op >= S::scores && p.op <= S::valueGrad) || p.op == S::sharedScores || p.op == S::sharedOutput)
            && ((p.offset[0] | p.offset[1] | p.offset[3]) & 3u) == 0 && p.width % 32 == 0 && p.inner % 32 == 0 && (p.groupSize * p.queries) % 32 == 0 && p.rows >= 128)
        {
            auto stage = p.op;
            if (stage == S::sharedScores)
            {
                stage = S::scores;
            }
            if (stage == S::sharedOutput)
            {
                stage = S::output;
            }
            uint32_t count = p.rows / 32 * (p.inner / 32);
            if (stage == S::scores || stage == S::scoreGrad)
            {
                count = p.rows / 32 * (p.width / 32);
            }
            if (stage == S::keyGrad || stage == S::valueGrad)
            {
                count = groups / 32 * (p.inner / 32);
                // Split long shared-head reductions when there are too few independent output tiles.
                const uint32_t depth = p.queries * p.groupSize;
                if ((count < 256 || (nvidia && count < 768)) && ((depth >= 512 && depth % 256 == 0) || (amdAttentionBackward && depth >= 256 && depth < 512 && depth % 128 == 0)))
                {
                    uint32_t parts = amdAttentionBackward && depth < 512 ? depth / 32 : 2;
                    while (parts < (nvidia ? 32u : 16u) && count * parts < (nvidia ? 1536u : 512u) && depth % (128 * parts) == 0) { parts *= 2; }
                    const uint32_t elements = groups * p.inner;
                    const size_t bytes = size_t(elements) * parts * sizeof(float);
                    auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
                    if (status == vkdnnSuccess)
                    {
                        auto partial = p;
                        partial.offset[3] = 0;
                        partial.causal = parts;
                        auto scratch = context->convolutionPartial;
                        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
                        status = dispatchBuffers(context, io, 4, code, &partial, sizeof(partial), count * parts, 1, TRAIN_ROUTE_ATTENTION_TRANSPOSED_END, nullptr, static_cast<uint32_t>(partial.op));
                        if (status != vkdnnSuccess) { return status; }
                        partial.offset[0] = 0;
                        partial.offset[3] = p.offset[3];
                        partial.rows = elements;
                        vkdnnMemory_t merge[] = { scratch, buffers[1], buffers[2], buffers[3] };
                        return dispatchBuffers(context, merge, 4, code, &partial, sizeof(partial), elements / 256, 1, TRAIN_ROUTE_MERGE, nullptr, static_cast<uint32_t>(partial.op));
                    }
                    if (status != vkdnnErrorNotSupported) { return status; }
                }
            }
            uint32_t route = TRAIN_ROUTE_ATTENTION_VALUE;
            if (stage == S::scores) { route = TRAIN_ROUTE_ATTENTION_SCORE; }
            if (stage == S::scoreGrad) { route = TRAIN_ROUTE_ATTENTION_SCORE_GRAD; }
            if (stage == S::keyGrad || stage == S::valueGrad) { route = TRAIN_ROUTE_ATTENTION_TRANSPOSED; }
            auto status = specialized(route, count);
            if (status != vkdnnSuccess || stage != S::scoreGrad)
            {
                return status;
            }
            return specialized(TRAIN_ROUTE_SPECIAL_MERGE, p.rows);
        }
        // Padded tiles keep the score, output and gradient products vectorized.
        const bool denseProduct = (p.op >= S::scores && p.op <= S::valueGrad) || p.op == S::sharedScores || p.op == S::sharedOutput;
        if (denseProduct && p.inner >= 32 && p.width >= 32 && p.rows >= 128
            && ((p.offset[0] | p.offset[1] | p.offset[3] | p.inner) & 3u) == 0)
        {
            const bool transposed = p.op == S::keyGrad || p.op == S::valueGrad;
            const bool score = p.op == S::scores || p.op == S::sharedScores || p.op == S::scoreGrad;
            const uint32_t queries = p.queries * p.groupSize;
            const uint32_t rows = transposed ? p.width : queries;
            const uint32_t cols = score ? p.width : p.inner;
            const uint32_t count = (p.rows / queries) * ((rows + 31) / 32) * ((cols + 31) / 32);
            if (transposed && queries >= 128 && count < 768)
            {
                const uint32_t tiles = (queries + 31) / 32;
                // Divide the reduction into whole tiles, allowing uneven final partitions.
                const uint32_t parts = std::min({ 32u, tiles, (1536u + count - 1) / count });
                const uint32_t elements = groups * p.inner;
                const size_t bytes = size_t(elements) * parts * sizeof(float);
                if (parts > 1 && bytes <= (16u << 20))
                {
                    auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
                    if (status == vkdnnSuccess)
                    {
                        auto partial = p;
                        partial.offset[3] = 0;
                        partial.causal = parts;
                        auto scratch = context->convolutionPartial;
                        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
                        status = dispatchBuffers(context, io, 4, code, &partial, sizeof(partial), count * parts, 1, TRAIN_ROUTE_ATTENTION_PADDED, nullptr, static_cast<uint32_t>(partial.op), 0, false, p.inner <= 128 ? p.inner : 0);
                        if (status != vkdnnSuccess) { return status; }
                        partial.offset[0] = 0;
                        partial.offset[3] = p.offset[3];
                        partial.rows = elements;
                        vkdnnMemory_t merge[] = { scratch, buffers[1], buffers[2], buffers[3] };
                        return dispatchBuffers(context, merge, 4, code, &partial, sizeof(partial), (elements + 255) / 256, 1, TRAIN_ROUTE_MERGE, nullptr, static_cast<uint32_t>(partial.op));
                    }
                    if (status != vkdnnErrorNotSupported) { return status; }
                }
            }
            auto status = specialized(TRAIN_ROUTE_ATTENTION_PADDED, count);
            if (status != vkdnnSuccess || p.op != S::scoreGrad) { return status; }
            return specialized(TRAIN_ROUTE_SPECIAL_MERGE, p.rows);
        }
        if (amdAttentionBackward && p.inner >= 16 && p.width >= 16 && p.rows >= 128)
        {
            const bool transposed = p.op == S::keyGrad || p.op == S::valueGrad;
            const uint32_t queries = p.queries * p.groupSize;
            const uint32_t rows = transposed ? p.width : queries;
            const uint32_t cols = p.op == S::scoreGrad ? p.width : p.inner;
            const uint32_t count = (p.rows / queries) * ((rows + 15) / 16) * ((cols + 15) / 16);
            uint32_t route = TRAIN_ROUTE_ATTENTION_EXT_VALUE;
            if (p.op == S::scoreGrad) { route = TRAIN_ROUTE_ATTENTION_EXT_SCORE; }
            if (p.op == S::keyGrad || p.op == S::valueGrad) { route = TRAIN_ROUTE_ATTENTION_EXT_TRANSPOSED; }
            auto status = specialized(route, count);
            if (status != vkdnnSuccess || p.op != S::scoreGrad) { return status; }
            return specialized(TRAIN_ROUTE_SPECIAL_MERGE, p.rows);
        }
    }
    if (p.op >= TrainingStep::swiglu)
    {
        static constexpr uint32_t code32[] =
#include "expert_linear_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "expert_linear_index64_spv.inc"
            ;
        static constexpr ShaderBinary expert[] = { code32, code64 };
        // Long ungated expert runs reuse a complete input and weight tile.
        using S = TrainingStep;
        const bool projection = p.op == S::expertPanel || p.op == S::expertLinear;
        const bool dx = p.op == S::expertPanelWideDX || p.op == S::expertDX;
        const bool dw = p.op == S::expertPanelDW || p.op == S::expertDW;
        const bool wideProjection = vendor == DeviceVendor::Amd && projection && p.width >= 256;
        const uint64_t minimumRows = wideProjection ? 32 : 64;
        if ((nvidia || vendor == DeviceVendor::Amd) && (projection || dx || dw) && !p.queries && p.rows >= (nvidia && (!projection || p.width >= 64) ? 16ull : minimumRows) * p.groupSize && ((p.width | p.inner) & 31u) == 0 && ((p.offset[0] | p.offset[1] | p.offset[3]) & 3u) == 0)
        {
            uint32_t count = (p.rows / 32 + p.groupSize) * ((dx ? p.inner : p.width) / 32);
            uint32_t mode = dx ? MOE_EXPERT_PRODUCT_DX : MOE_EXPERT_PRODUCT;
            if (dw)
            {
                count = p.groupSize * (p.width / 32) * (p.inner / 32);
                mode = MOE_EXPERT_PRODUCT_DW;
            }
            uint32_t x = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 5, expert, &p, sizeof(p), x, (count - 1) / x + 1, mode);
        }
        // Aligned SwiGLU reads four interleaved gate/value pairs per lane.
        StepParams stage = p;
        if (p.op == TrainingStep::swiglu && context->isNvidiaVendor()
            && ((p.rows | p.offset[0] | p.offset[3]) & 3u) == 0)
        {
            stage.width = 4;
            groups = (p.rows / 4 + 63) / 64;
        }
        const auto& limits = context->properties.limits;
        uint32_t gx = std::min(groups, limits.maxComputeWorkGroupCount[0]), gy = (groups - 1) / gx + 1;
        if (gy > limits.maxComputeWorkGroupCount[1])
        {
            return vkdnnErrorNotSupported;
        }
        uint32_t route;
        switch (p.op)
        {
        case TrainingStep::swiglu: route = MOE_EXPERT_GATE; break;
        case TrainingStep::swigluGrad: route = MOE_EXPERT_GATE_GRADIENT; break;
        case TrainingStep::expertLinear: route = MOE_EXPERT_LINEAR; break;
        case TrainingStep::expertDX: route = MOE_EXPERT_LINEAR_DX; break;
        case TrainingStep::expertDW: route = MOE_EXPERT_LINEAR_DW; break;
        case TrainingStep::expertNarrow: route = MOE_EXPERT_NARROW; break;
        case TrainingStep::expertNarrowDX: route = MOE_EXPERT_NARROW_DX; break;
        case TrainingStep::expertNarrowDW: route = MOE_EXPERT_NARROW_DW; break;
        case TrainingStep::expertWideDX: route = MOE_EXPERT_WIDE_DX; break;
        case TrainingStep::expertPanel: route = MOE_EXPERT_PANEL; break;
        case TrainingStep::expertPanelDX: route = MOE_EXPERT_PANEL_DX; break;
        case TrainingStep::expertPanelDW: route = MOE_EXPERT_PANEL_DW; break;
        case TrainingStep::expertPanelShort: route = MOE_EXPERT_PANEL_SHORT; break;
        case TrainingStep::expertPanelWideDX: route = MOE_EXPERT_PANEL_WIDE_DX; break;
        default: return vkdnnErrorInvalidValue;
        }
        return dispatchBuffers(context, buffers, 5, expert, &stage, sizeof(stage), gx, gy, route);
    }
    if (p.op >= TrainingStep::streamStats)
    {
        static constexpr ShaderBinary streaming[] = { streaming32, streaming64 };

        static constexpr ShaderBinary tiled[] = { tiled32, tiled64 };
        auto launch = [&](vkdnnMemory_t* io, const StepParams& stage, uint32_t count)
        {
            const uint32_t x = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            // The shader route is a compact family-local identifier.  TrainingStep
            // is a public operation enum and its values are not specialization IDs.
            const bool useTiles = (stage.op >= TrainingStep::streamTiled && stage.op <= TrainingStep::streamMergeKV) || stage.op >= TrainingStep::streamSplitProduct;
            uint32_t mode = useTiles ? tiledRoute(stage.op) : streamingRoute(stage.op);
            if (stage.mask == intervalMask)
            {
                mode |= ATTENTION_FLAG_RANGED;
            }
            if (useTiles)
            {
                if (stage.mask)
                {
                    mode |= ATTENTION_FLAG_MASKED;
                }
                if (stage.dropout > 0)
                {
                    mode |= ATTENTION_FLAG_DROPOUT;
                }
                if (stage.width % 32 || stage.queries * stage.groupSize % 32)
                {
                    mode |= ATTENTION_FLAG_TAIL;
                }
                if (stage.op == TrainingStep::streamNormalize && stage.width > 1024)
                {
                    mode |= ATTENTION_FLAG_WIDE_NORMALIZE;
                }
                if (stage.inner % 32)
                {
                    mode |= ATTENTION_FLAG_SCALAR_DEPTH;
                }
            }
            // Retain the per-component dot loop for partitioned dQ.
            if ((stage.op == TrainingStep::streamDKV || (stage.op == TrainingStep::streamDQ && stage.parts == 0)) && !stage.mask && stage.dropout == 0 && stage.queries * stage.groupSize <= 64 && stage.inner <= 64 && ((stage.inner | stage.offset[0] | stage.offset[1] | stage.offset[2] | stage.extra[2]) & 3) == 0)
            {
                mode = stage.op == TrainingStep::streamDKV ? STREAM_DENSE_GRAD : STREAM_DENSE_DQ;
            }
            return dispatchBuffers(context, io, 8, useTiles ? tiled : streaming, &stage, sizeof(stage), x, (count - 1) / x + 1, mode, nullptr, useTiles && stage.inner % 32 ? stage.inner : 0);
        };
        // Bound partial storage independently of sequence length. Keep the direct
        // implementation on allocation failure and when causal masking hides most keys.
        using S = TrainingStep;
        // Process whole groups of query heads so the K/V gradients have one writer.
        if (p.op == S::streamTiled || p.op == S::streamTiledGrad)
        {
            // The score workspace is shared by consecutive batches. Split a long
            // group of query heads only at equal tile boundaries, accumulating dK/dV in order.
            const uint32_t scoreBytes = nvidia ? 32u << 20 : 8u << 20, partialBytes = nvidia ? 16u << 20 : 4u << 20;
            const bool grad = p.op == S::streamTiledGrad;
            if (vendor == DeviceVendor::Amd && !grad && p.inner % 32 && p.inner <= 64 && p.queries > 64) { return vkdnnSuccess; }
            if (!nvidia && vendor != DeviceVendor::Amd && (p.width < 64 || (p.inner % 32 && (!grad || p.inner <= 64)))) { return vkdnnSuccess; }
            uint32_t groupRows = p.queries * p.groupSize;
            if (p.inner % 32 == 0 && (p.groupSize == 1 || p.queries % 32 == 0) && p.width % 32 == 0 && groupRows % 32 == 0)
            {
                while (groupRows > scoreBytes / ((grad ? 2 : 1) * sizeof(float)) / p.width && groupRows % 64 == 0)
                {
                    groupRows /= 2;
                }
            }
            const uint32_t paddedKeys = (p.width + 31) / 32 * 32, paddedRows = (groupRows + 31) / 32 * 32;
            const uint32_t groupsPerBatch = std::min(p.rows / groupRows, (scoreBytes / (grad ? 8u : 4u)) / paddedKeys / paddedRows);
            size_t bytes = size_t(groupsPerBatch) * paddedRows * paddedKeys * (grad ? 8 : 4);
            uint32_t parts = 1;
            const uint64_t bytesPerPart = uint64_t(groupsPerBatch) * p.width * p.inner * 8;
            if (grad && (p.inner % 32 == 0 || ((nvidia || vendor == DeviceVendor::Amd) && p.inner % 4 == 0)))
            {
                while (parts < 32 && groupRows % (64 * parts) == 0 && groupRows / parts >= 128 && bytesPerPart * 2 * parts <= partialBytes)
                {
                    parts *= 2;
                }
                if (groupRows % 32 != 0)
                {
                    parts = 1;
                    for (uint32_t i = 2; i <= 16 && bytesPerPart * i <= partialBytes && paddedRows / i >= 64; ++i)
                    {
                        if (paddedRows % (32 * i) == 0)
                        {
                            parts = i;
                        }
                    }
                }
            }
            if ((nvidia || vendor == DeviceVendor::Amd) && grad && p.inner % 4 == 0 && paddedRows >= 128)
            {
                const uint32_t tiles = paddedRows / 32;
                parts = std::min(tiles / 2, 32u);
                while (parts > 1 && bytesPerPart * parts > partialBytes) { --parts; }
            }
            // Reuse the K/V reduction workspace for output or dQ before writing dK and dV.
            uint32_t keyParts = 1;
            const uint64_t vectorBytes = uint64_t(groupsPerBatch) * groupRows * p.inner * sizeof(float);
            if (!p.causal && p.inner % 32 == 0 && p.width % 32 == 0 && groupRows % 32 == 0 && p.width >= 512 && vectorBytes <= 1024 * 1024)
            {
                while (keyParts < 8 && p.width % (64 * keyParts) == 0 && p.width / keyParts >= 256 && vectorBytes * keyParts * 2 <= partialBytes)
                {
                    keyParts *= 2;
                }
            }
            bytes += std::max(parts > 1 ? bytesPerPart * parts : 0, keyParts > 1 ? vectorBytes * keyParts : 0);
            if (!groupsPerBatch || bytes > context->properties.limits.maxStorageBufferRange)
            {
                return vkdnnSuccess;
            }
            auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
            if (status == vkdnnErrorNotSupported)
            {
                return vkdnnSuccess;
            }
            if (status != vkdnnSuccess)
            {
                return status;
            }
            // From here on propagate all dispatch errors, even after a partial batch.
            if (usedTiles)
            {
                *usedTiles = true;
            }
            auto maskBuffer = buffers[3];
            buffers[3] = context->convolutionPartial;
            StepParams stage = p;
            for (uint32_t first = 0; first < p.rows; first += groupsPerBatch * groupRows)
            {
                stage.first = first;
                stage.batchRows = std::min(p.rows - first, groupsPerBatch * groupRows);
                uint32_t qTiles = ((groupRows - 1) / 32 + 1) * (stage.batchRows / groupRows), kTiles = (p.width - 1) / 32 + 1, dTiles = (p.inner - 1) / 32 + 1;
                stage.op = p.op;
                stage.parts = parts;
                // Binding 5 is unused during QK. Bind the mask or row bounds only for that pass.
                auto outputBuffer = buffers[5];
                if (p.mask)
                {
                    buffers[5] = maskBuffer;
                    stage.offset[3] = p.offset[3];
                }
                status = launch(buffers, stage, qTiles * kTiles);
                buffers[5] = outputBuffer;
                stage.parts = 0;
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                if (!grad)
                {
                    stage.op = S::streamNormalize;
                    status = launch(buffers, stage, stage.batchRows);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                }
                stage.op = grad ? S::streamProductDQ : S::streamProduct;
                if (keyParts > 1)
                {
                    stage.op = grad ? S::streamSplitDQ : S::streamSplitProduct;
                    stage.parts = keyParts;
                }
                status = launch(buffers, stage, qTiles * dTiles * keyParts);
                if (status == vkdnnSuccess && keyParts > 1)
                {
                    stage.op = S::streamMergeProduct;
                    // No mask here. Pass the number of score planes before the partial vectors.
                    stage.offset[3] = grad ? 2 : 1;
                    status = launch(buffers, stage, (stage.batchRows * p.inner - 1) / 256 + 1);
                    stage.parts = 0;
                }
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                if (grad)
                {
                    stage.parts = parts > 1 ? parts : 0;
                    stage.op = S::streamProductDKV;
                    // Binding 7 switches from dQ to dK. Binding 5 holds dV after delta.
                    auto dest = buffers[7];
                    buffers[7] = buffers[8];
                    stage.extra[3] = p.first;    // Original dK offset, independent of the batch cursor.
                    status = launch(buffers, stage, parts * kTiles * dTiles * (stage.batchRows / groupRows));
                    if (status == vkdnnSuccess && parts > 1)
                    {
                        stage.op = S::streamMergeKV;
                        status = launch(buffers, stage, ((stage.batchRows / groupRows) * p.width * p.inner - 1) / 256 + 1);
                    }
                    stage.parts = 0;
                    buffers[7] = dest;
                    stage.extra[3] = p.extra[3];
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                }
            }
            return vkdnnSuccess;
        }

        const bool online = p.op == S::streamOnline;
        if ((online || p.op == S::streamStats || p.op == S::streamOutput || p.op == S::streamDQ) && !p.causal && p.rows <= 128 && p.width >= 512 && p.inner <= 128)
        {
            uint32_t parts = std::min(128u, (p.width - 1) / 64 + 1);
            size_t bytes = size_t(p.rows) * parts * (online ? p.inner + 2 : std::max(2u, p.inner)) * sizeof(float);
            if (bytes <= context->properties.limits.maxStorageBufferRange)
            {
                auto status = reservePartial(context, bytes, PartialPolicy::AllowEmpty);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                if (auto scratch = context->convolutionPartial)
                {
                    auto stage = p;
                    stage.parts = parts;
                    stage.extra[3] = 0;
                    vkdnnMemory_t first[] = { buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], buffers[6], scratch };
                    status = launch(first, stage, groups * parts);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    stage.op = p.op == S::streamStats ? S::streamMergeStats : S::streamMergeVector;
                    if (online)
                    {
                        stage.op = S::streamMergeOnline;
                    }
                    stage.extra[1] = 0;
                    stage.extra[3] = p.extra[3];
                    vkdnnMemory_t last[] = { buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], scratch, buffers[6], buffers[7] };
                    return launch(last, stage, groups);
                }
            }
        }
        return launch(buffers, p, groups);
    }
    // Short query sequences leave too few independent rows. Split V along
    // keys, then sum the partial vectors with one workgroup per query.
    if (p.op == TrainingStep::output && p.rows <= 128 && p.width >= 512 && p.inner <= 128)
    {
        const uint32_t parts = (p.width - 1) / 64 + 1;
        const uint64_t bytes = uint64_t(parts) * p.rows * p.inner * sizeof(float);
        if (bytes <= context->properties.limits.maxStorageBufferRange && bytes <= 64u * 1024 * 1024)
        {
            auto status = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            if (auto scratch = context->convolutionPartial)
            {
                StepParams stage = p;
                stage.op = TrainingStep::partialValue;
                stage.offset[3] = 0;
                vkdnnMemory_t first[] = { buffers[0], buffers[1], buffers[2], scratch };
                status = dispatchStep(context, first, stage, parts * p.rows);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                stage = p;
                stage.op = TrainingStep::mergeValue;
                stage.offset[0] = 0;
                vkdnnMemory_t last[] = { scratch, buffers[1], buffers[2], buffers[3] };
                return dispatchStep(context, last, stage, p.rows);
            }
        }
    }
    const bool amdWideSubgroup = vendor == DeviceVendor::Amd && context->layerStripSupported;
    const bool parallelPlan = (context->biasChunkSupported || amdWideSubgroup) && p.rows >= 32 && p.op >= TrainingStep::planCount && p.op <= TrainingStep::planFill;
    if (parallelPlan && p.op == TrainingStep::planCount)
    {
        groups = std::max(p.width, (p.rows - 1) / 32 + 1);
    }
    if (parallelPlan && p.op == TrainingStep::planFill)
    {
        groups = p.width;
    }
    const uint32_t x = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    static constexpr ShaderBinary selection[] = { selection32, selection64 };
    // The 32 invocations fit in one subgroup, including a partially occupied wave64.
    if (vendor == DeviceVendor::Amd && (context->biasChunkSupported || context->layerStripSupported)
        && p.op == TrainingStep::blocks && p.width <= 32 && p.inner <= 4)
    {
        return dispatchBuffers(context, buffers, 4, selection, &p, sizeof(p), x, (groups - 1) / x + 1, TRAIN_ROUTE_SELECTION_WIDE, nullptr, static_cast<uint32_t>(p.op));
    }
    if ((nvidia || amdWideSubgroup) && parallelPlan && p.rows >= 2048 && p.width <= 128)
    {
        // Each chunk needs one slot per expert in the temporary inverse map.
        uint32_t chunks = (p.rows + 255) / 256;
        uint32_t entries = chunks * p.width;
        auto launchPlan = [&](uint32_t mode, uint32_t count)
        {
            uint32_t gx = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 4, selection, &p, sizeof(p), gx, (count - 1) / gx + 1, mode, nullptr, static_cast<uint32_t>(p.op));
        };
        if (p.op == TrainingStep::planCount)
        {
            auto status = launchPlan(TRAIN_ROUTE_PLAN_COUNT, std::max(entries, groups));
            if (status != vkdnnSuccess)
            {
                return status;
            }
            return launchPlan(TRAIN_ROUTE_PLAN_PREFIX, p.width);
        }
        if (p.op == TrainingStep::planFill)
        {
            auto status = launchPlan(TRAIN_ROUTE_PLAN_FILL, entries);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            return launchPlan(TRAIN_ROUTE_PLAN_FINALIZE, (p.rows + 31) / 32);
        }
    }
    // Same compute-stage subgroup arithmetic and width-32 requirement as bias reduction.
    const auto* binary = parallelPlan || (p.op == TrainingStep::blocks && context->biasChunkSupported) ? selection : code;
    return dispatchBuffers(context, buffers, 4, binary, &p, sizeof(p), x, (groups - 1) / x + 1, TRAIN_ROUTE_GENERIC, nullptr, static_cast<uint32_t>(p.op));
}
}    //namespace vkdnn
