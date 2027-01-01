#include "context_internal.h"
#include <cmath>
#include <cstring>

#include "training_steps_routes.h"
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
    const auto plan = planBf16Dispatch(context, p, Bf16StepKernel::ShortAttention);
    if (!plan.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "attention_short_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "attention_short_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
    return dispatchBuffers(context, buffers, 5, narrow, &p, sizeof(p), plan.x, plan.y, plan.first, nullptr, plan.second, plan.third);
}
vkdnnError_t dispatchExpertBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p)
{
    const auto plan = planBf16Dispatch(context, p, Bf16StepKernel::Expert);
    if (!plan.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "expert_linear_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "expert_linear_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
    return dispatchBuffers(context, buffers, 4, narrow, &p, sizeof(p), plan.x, plan.y, plan.first, nullptr, plan.second, plan.third, false, plan.fourth);
}
vkdnnError_t dispatchMoeBf16(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups)
{
    const auto plan = planBf16Dispatch(context, p, Bf16StepKernel::Moe, groups);
    if (!plan.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "moe_training_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "moe_training_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), plan.x, plan.y, plan.first, nullptr, plan.second, plan.third);
}

vkdnnError_t dispatchBf16Step(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p)
{
    const auto plan = planBf16Dispatch(context, p, Bf16StepKernel::General);
    if (!plan.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "training_steps_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "training_steps_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), plan.x, plan.y, plan.first, nullptr, plan.second, plan.third, false, plan.fourth);
}

vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups, bool* usedTiles)
{
    static constexpr ShaderBinary code[] = { trainingSteps32, trainingSteps64 };
    const auto routes = classifyTrainingStep(context, p, groups);
    const bool narrowProjection = routes.narrowProjection;
    if (narrowProjection || ((p.op == TrainingStep::expertDX || p.op == TrainingStep::expertGrad) && usedTiles))
    {
        const auto& limits = context->properties.limits;
        if (!routes.jointSupported)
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
    if (routes.reductionTiles)
    {
        const uint32_t tiles = routes.reductionTiles;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, routes.reductionMode, nullptr, static_cast<uint32_t>(p.op));
    }
    if (routes.vectorAdam)
    {
        const uint32_t tiles = (p.rows - 1) / 256 + 1;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, TRAIN_ROUTE_EXPERT, nullptr, static_cast<uint32_t>(p.op));
    }
    if (routes.specialized)
    {
        auto specialized = [&](uint32_t mode, uint32_t count)
        {
            uint32_t gx = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            if (routes.subgroupMerge && mode == TRAIN_ROUTE_SPECIAL_MERGE)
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
        if (routes.subgroupExpert)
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
                if (routes.attentionParts)
                {
                    const uint32_t parts = routes.attentionParts;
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
        if (routes.extendedGradient)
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
        if (routes.expertTiles)
        {
            const uint32_t count = routes.expertTiles, mode = routes.expertMode;
            uint32_t x = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 5, expert, &p, sizeof(p), x, (count - 1) / x + 1, mode);
        }
        // Aligned SwiGLU reads four interleaved gate/value pairs per lane.
        StepParams stage = p;
        if (routes.vectorGate)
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
            const uint32_t scoreBytes = routes.scoreBytes, partialBytes = routes.partialBytes;
            const bool grad = p.op == S::streamTiledGrad;
            if (routes.skipTiled) { return vkdnnSuccess; }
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
            if ((grad && p.inner % 32 == 0) || routes.vectorGradient)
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
            if (routes.vectorGradient && paddedRows >= 128)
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
    const bool parallelPlan = routes.parallelPlan;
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
    if (routes.wideSelection)
    {
        return dispatchBuffers(context, buffers, 4, selection, &p, sizeof(p), x, (groups - 1) / x + 1, TRAIN_ROUTE_SELECTION_WIDE, nullptr, static_cast<uint32_t>(p.op));
    }
    if (routes.chunkedPlan)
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

vkdnnError_t dispatchTrainingSequence(ContextHandle ctx, StepParams p, const StepBuffers& data, vkdnnMemory_t* mems, const size_t* offsets, const TrainingLayout& layout)
{
    using Step = TrainingStep;
    const bool attention = layout.attention, expert = layout.expert, moe = layout.moe, directBf16 = layout.directBf16;
    const auto width = [&](unsigned i)
    {
        return layout.bytes[i];
    };
    const bool savedGradient = attention && p.op == Step::scoreGrad && p.groupSize > 1 && (p.inner > 64 || p.width > 128);
    if (attention && (p.op == Step::streamDelta || savedGradient))
    {
        const auto& limits = ctx->properties.limits;
        const uint32_t heads = p.rows / p.queries;
        const uint32_t queries = (p.queries + 31) / 32, keys = (p.width + 31) / 32;
        const uint32_t products = (queries + 2 * keys) * ((p.inner + 31) / 32);
        // Large shared KV groups accumulate per-head FP32 partials before a final reduction.
        const bool splitHeads = !savedGradient && p.groupSize > 1 && p.queries > 256;
        const uint32_t merge = splitHeads ? (2 * p.width * p.inner + 127) / 128 : 0;
        const uint64_t bytes = uint64_t(heads) * queries * keys * 32 * 32 * 2 * sizeof(uint16_t)
            + (splitHeads ? uint64_t(heads) * 2 * p.width * p.inner * sizeof(float) : 0);
        if (!ctx->isNvidiaVendor() || !ctx->bf16CompactTile || !ctx->softmaxSubgroupSupported
            || limits.maxPerStageDescriptorStorageBuffers < 7 || limits.maxDescriptorSetStorageBuffers < 7 || limits.maxPerStageResources < 7
            || limits.maxComputeSharedMemorySize < 8192 || heads > limits.maxComputeWorkGroupCount[1]
            || std::max({ queries * keys, products, savedGradient ? queries * 8 : merge }) > limits.maxComputeWorkGroupCount[0]
            || bytes > std::min<uint64_t>(32u << 20, limits.maxStorageBufferRange)) { return vkdnnErrorNotSupported; }
        for (unsigned i = 0; i < 9; ++i)
        {
            if (i != 3 && offsets[i] % 16) { return vkdnnErrorNotSupported; }
            if (i < 4) { p.offset[i] = uint32_t(offsets[i] / width(i)); }
            else if (i < 8) { p.extra[i - 4] = uint32_t(offsets[i] / width(i)); }
        }
        // Standard attention supplies dY and FP32 scratch in place of Y and dY.
        const unsigned upstream = savedGradient ? 4 : 5;
        const unsigned auxiliary = savedGradient ? 5 : 4;
        p.extra[0] = uint32_t(offsets[auxiliary] / width(auxiliary));
        p.extra[1] = uint32_t(offsets[upstream] / width(upstream));
        p.parts = uint32_t(offsets[8] / width(8));
        auto status = reservePartial(ctx, size_t(bytes), PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        static constexpr uint32_t grad32[] =
#include "attention_stream_gradient_bf16_spv.inc"
            ;
        static constexpr uint32_t grad64[] =
#include "attention_stream_gradient_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { grad32, grad64 };
        vkdnnMemory_t scores[] = { mems[0], mems[1], mems[2], mems[3], mems[auxiliary], mems[upstream], ctx->convolutionPartial };
        status = dispatchBuffers(ctx, scores, 7, code, &p, sizeof(p), queries * keys, heads, uint32_t(savedGradient ? Step::scoreGrad : Step::streamTiledGrad), nullptr, p.width, p.inner, false, p.groupSize);
        if (status != vkdnnSuccess) { return status; }
        if (savedGradient)
        {
            status = dispatchBuffers(ctx, scores, 7, code, &p, sizeof(p), queries * 8, heads, uint32_t(Step::normalize), nullptr, p.width, p.inner, false, p.groupSize);
            if (status != vkdnnSuccess) { return status; }
        }
        vkdnnMemory_t gradients[] = { mems[0], mems[1], mems[6], mems[7], mems[8], mems[upstream], ctx->convolutionPartial };
        status = dispatchBuffers(ctx, gradients, 7, code, &p, sizeof(p), products, heads,
            uint32_t(splitHeads ? Step::streamProduct : Step::streamProductDQ), nullptr, p.width, p.inner, false, p.groupSize);
        if (!splitHeads || status != vkdnnSuccess) { return status; }
        return dispatchBuffers(ctx, gradients, 7, code, &p, sizeof(p), merge, heads / p.groupSize, uint32_t(Step::streamProductDKV), nullptr, p.width, p.inner, false, p.groupSize);
    }
    if (attention && p.op == Step::scoreGrad && p.width <= 128)
    {
        const auto& limits = ctx->properties.limits;
        const uint32_t keyRows = data.count[1] / p.inner;
        const uint32_t splits = p.groupSize > 1 ? 8 : 1;
        const uint32_t keyGroups = keyRows / (128 / splits / (p.inner / 4));
        if (!ctx->isNvidiaVendor() || !ctx->storageBuffer16BitAccess || !ctx->softmaxSubgroupSupported
            || limits.maxComputeSharedMemorySize < 12 * 128 * sizeof(float)
            || limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxDescriptorSetStorageBuffers < 6 || limits.maxPerStageResources < 6
            || std::max(p.rows / 4, keyGroups) > limits.maxComputeWorkGroupCount[0] || ((offsets[0] | offsets[2] | offsets[4] | offsets[7] | offsets[8]) & 7)) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t grad32[] =
#include "attention_gradient_bf16_spv.inc"
            ;
        static constexpr uint32_t grad64[] =
#include "attention_gradient_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { grad32, grad64 };
        auto gradient = [&](Step op, uint32_t groups, int a, int b, int c, int output)
        {
            vkdnnMemory_t buffers[] = { mems[a], mems[b], mems[c], mems[3], mems[5], mems[output] };
            const int slots[] = { a, b, c, 3 };
            for (unsigned i = 0; i < 4; ++i) { p.offset[i] = uint32_t(offsets[slots[i]] / width(slots[i])); }
            p.extra[0] = uint32_t(offsets[5] / width(5));
            p.extra[1] = uint32_t(offsets[output] / width(output));
            return dispatchBuffers(ctx, buffers, 6, code, &p, sizeof(p), groups, 1, uint32_t(op), nullptr, p.width, p.inner, false, op == Step::keyGrad ? splits : 1);
        };
        auto status = gradient(Step::queryGrad, p.rows / 4, 4, 2, 1, 6);
        if (status != vkdnnSuccess) { return status; }
        return gradient(Step::keyGrad, keyGroups, 0, 4, 8, 7);
    }
    if (attention)
    {
        for (unsigned i = 0; i < 4; i++) { p.offset[i] = uint32_t(offsets[i] / width(i)); }
        if ((offsets[0] | offsets[1]) % 8) { return vkdnnErrorNotSupported; }
        p.extra[0] = uint32_t(offsets[4] / width(4));
        const bool streaming = p.op == Step::streamStats && (p.width > 128 || (p.inner == 64 && p.rows > 1024));
        const uint32_t queryTiles = streaming ? (p.rows / p.queries) * ((p.queries + 31) / 32) : p.rows;
        if (!streaming && p.width <= 128) { return dispatchShortAttentionBf16(ctx, mems, p); }
        const auto& limits = ctx->properties.limits;
        if (!ctx->isNvidiaVendor() || ctx->bf16WorkgroupDepth < 32 || !ctx->softmaxSubgroupSupported
            || (streaming && !ctx->bf16CompactTile) || limits.maxComputeSharedMemorySize < (streaming ? 32 * ((p.width + 31) / 32 * 32) * 6 : 4112u)
            || queryTiles > limits.maxComputeWorkGroupCount[0]
            || ((offsets[0] | offsets[1] | offsets[2] | offsets[3] | offsets[4]) & 15)) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t matrix32[] =
#include "attention_matrix_bf16_spv.inc"
            ;
        static constexpr uint32_t matrix64[] =
#include "attention_matrix_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary matrix[] = { matrix32, matrix64 };
        if (p.op == Step::scoreGrad)
        {
            for (unsigned i = 5; i < 9; ++i)
            {
                if (offsets[i] % 16) { return vkdnnErrorNotSupported; }
            }
            auto product = [&](Step op, uint32_t x, uint32_t y, unsigned lhs, unsigned rhs, unsigned values, unsigned scores, unsigned out)
            {
                const unsigned slots[] = { lhs, rhs, values, scores };
                vkdnnMemory_t io[] = { mems[lhs], mems[rhs], mems[values], mems[scores], mems[out] };
                for (unsigned i = 0; i < 4; ++i) { p.offset[i] = uint32_t(offsets[slots[i]] / width(slots[i])); }
                p.extra[0] = uint32_t(offsets[out] / width(out));
                return dispatchBuffers(ctx, io, 5, matrix, &p, sizeof(p), x, y, uint32_t(op), nullptr, p.width, p.inner);
            };
            const uint32_t queries = p.rows / 64, keys = data.count[1] / p.inner / 64, depth = p.inner / 64;
            auto status = product(Step::scores, queries, p.width / 64, 4, 2, 1, 5, 6);
            if (status != vkdnnSuccess) { return status; }
            status = product(Step::scoreGrad, p.rows, 1, 0, 1, 3, 5, 6);
            if (status != vkdnnSuccess) { return status; }
            status = product(Step::output, queries, depth, 0, 2, 1, 5, 6);
            if (status != vkdnnSuccess) { return status; }
            status = product(Step::keyGrad, keys, depth, 1, 2, 0, 5, 7);
            if (status != vkdnnSuccess) { return status; }
            return product(Step::valueGrad, keys, depth, 0, 1, 4, 3, 8);
        }
        auto stage = [&](Step op, uint32_t x, uint32_t y)
        {
            return dispatchBuffers(ctx, mems, 5, matrix, &p, sizeof(p), x, y, uint32_t(op), nullptr, p.width, p.inner);
        };
        if (streaming) { return stage(Step::streamStats, queryTiles, 1); }
        auto status = stage(Step::scores, p.rows / 64, p.width / 64);
        if (status != vkdnnSuccess) { return status; }
        status = stage(Step::normalize, p.rows, 1);
        if (status != vkdnnSuccess) { return status; }
        return stage(Step::output, p.rows / 64, p.inner / 64);
    }
    if (expert)
    {
        auto project = [&](Step op, int a, int b, int out)
        {
            StepParams stage = p;
            stage.op = op;
            int slots[] = { a, b, 2, out };
            vkdnnMemory_t buffers[4];
            for (unsigned i = 0; i < 4; i++)
            {
                buffers[i] = mems[slots[i]];
                stage.offset[i] = uint32_t(offsets[slots[i]] / width(slots[i]));
            }
            return dispatchExpertBf16(ctx, buffers, stage);
        };
        for (int i : { 0, 1, 3, 6, 7 })
        {
            if (offsets[i] % 16) { return vkdnnErrorNotSupported; }
        }
        if (p.op == Step::expertLinear) { return project(p.op, 0, 1, 3); }
        auto status = project(Step::expertDX, 3, 1, 6);
        if (status != vkdnnSuccess) { return status; }
        return project(Step::expertDW, 3, 0, 7);
    }
    if (directBf16 && !moe)
    {
        for (unsigned i = 0; i < 4; ++i)
        {
            if (!mems[i]) { mems[i] = mems[0]; }
            p.offset[i] = uint32_t(offsets[i] / width(i));
        }
        return dispatchBf16Step(ctx, mems, p);
    }
    auto send = [&](TrainingStep op, uint32_t groups, unsigned a, unsigned b, unsigned c, unsigned d)
    {
        unsigned slot[] = { a, b, c, d };
        vkdnnMemory_t buffers[4];
        for (unsigned i = 0; i < 4; ++i)
        {
            buffers[i] = mems[slot[i]];
            p.offset[i] = uint32_t(offsets[slot[i]] / width(slot[i]));
        }
        StepParams params = p;
        params.op = op;
        if (moe && op != Step::add) { return dispatchMoeBf16(ctx, buffers, params, groups); }
        return dispatchStep(ctx, buffers, params, groups);
    };
    using S = TrainingStep;
    if (p.op == S::addBroadcastGrad)
    {
        return send(p.op, (data.count[2] + 63) / 64, 0, 1, 2, 0);
    }
    if (p.op >= S::swiglu)
    {
        auto launch = [&](S op, uint32_t rows, uint64_t groups, unsigned a, unsigned b, unsigned c, unsigned out, unsigned saved)
        {
            if (!groups || groups > UINT32_MAX)
            {
                return vkdnnErrorNotSupported;
            }
            unsigned slots[] = { a, b, c, out, saved };
            StepParams stage = p;
            stage.op = op;
            stage.rows = rows;
            vkdnnMemory_t buffers[5];
            for (unsigned i = 0; i < 5; ++i)
            {
                buffers[i] = mems[slots[i]];
                if (i < 4)
                {
                    stage.offset[i] = uint32_t(offsets[slots[i]] / 4);
                }
                else
                {
                    stage.extra[0] = uint32_t(offsets[slots[i]] / 4);
                }
            }
            return dispatchStep(ctx, buffers, stage, uint32_t(groups));
        };
        if (p.op == S::swiglu || p.op == S::swigluGrad)
        {
            return launch(p.op, p.rows, (p.rows + 63) / 64, 0, 1, 0, p.op == S::swiglu ? 1 : 2, 0);
        }
        const unsigned offsetsIdx = data.count[2] ? 2 : 0;
        const uint64_t blocks = p.rows / 16 + p.groupSize;
        const auto routes = planExpertRoutes(ctx, p, offsets);
        const uint64_t panels = p.rows / 4 + p.groupSize;
        if (p.op == S::expertLinear)
        {
            if (routes.forwardPanel)
            {
                const bool smallPanel = routes.smallPanel;
                const unsigned height = smallPanel ? 4 : 8;
                return launch(smallPanel ? S::expertPanelShort : S::expertPanel, p.rows, (p.rows / height + uint64_t(p.groupSize)) * (p.width / 8), 0, 1, offsetsIdx, 3, p.queries ? 4 : 0);
            }
            const bool small = routes.small;
            return launch(small ? S::expertNarrow : S::expertLinear, p.rows, small ? uint64_t(p.rows) * p.width : blocks * ((p.width + 15) / 16), 0, 1, offsetsIdx, 3, p.queries ? 4 : 0);
        }
        // Ungated dX and dW read the same upstream gradient and write disjoint outputs.
        if (routes.joint)
        {
            auto stage = p;
            unsigned slots[] = { 3, 1, offsetsIdx, 6, 7, 0 };
            vkdnnMemory_t io[6];
            for (unsigned i = 0; i < 6; ++i)
            {
                io[i] = mems[slots[i]];
                if (i < 4)
                {
                    stage.offset[i] = uint32_t(offsets[slots[i]] / 4);
                }
                else
                {
                    stage.extra[i - 4] = uint32_t(offsets[slots[i]] / 4);
                }
            }
            bool launched = false;
            auto result = dispatchStep(ctx, io, stage, 0, &launched);
            if (launched || result != vkdnnSuccess)
            {
                return result;
            }
        }
        unsigned delta = 3;
        if (p.queries)
        {
            const uint32_t count = p.rows * p.width;
            auto status = launch(S::swigluGrad, count, (count + 63) / 64, 4, 3, 0, 5, 0);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            delta = 5;
        }
        const uint64_t columns = (p.inner + 15) / 16;
        const uint64_t channels = p.width * (1 + p.queries);
        if (routes.panel)
        {
            const bool widePanel = routes.widePanel;
            const unsigned width = widePanel ? 32 : 16;
            auto result = launch(widePanel ? S::expertPanelWideDX : S::expertPanelDX, p.rows, panels * (p.inner / width), delta, 1, offsetsIdx, 6, 0);
            if (result != vkdnnSuccess)
            {
                return result;
            }
            return launch(S::expertPanelDW, p.rows, channels / 32 * (p.inner / 32) * p.groupSize, 0, delta, offsetsIdx, 7, 0);
        }
        auto status = launch(routes.dx, p.rows, routes.dxGroups, delta, 1, offsetsIdx, 6, 0);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        if (routes.shortRows)
        {
            return launch(S::expertNarrowDW, p.rows, (channels * p.inner * p.groupSize + 63) / 64, 0, delta, offsetsIdx, 7, 0);
        }
        return launch(S::expertDW, p.rows, columns * ((p.width * (1 + p.queries) + 15) / 16) * p.groupSize, 0, delta, offsetsIdx, 7, 0);
    }
    if (p.op == S::planCount)
    {
        uint32_t n = p.rows > p.width ? p.rows : p.width;
        auto status = send(S::planCount, (n - 1) / 64 + 1, 0, 1, 2, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        status = send(S::planPrefix, 1, 0, 1, 2, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return send(S::planFill, (p.width - 1) / 64 + 1, 0, 1, 2, 3);
    }
    if (p.op == S::reorder || p.op == S::dispatchGrad)
    {
        return send(p.op, p.op == S::reorder ? p.rows : p.rows / p.width, 0, 1, 0, 2);
    }
    if (p.op == S::balance)
    {
        auto status = send(p.op, p.rows, 0, 1, 2, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        p.width = p.rows;
        p.rows = 1;
        p.inner = 1;
        return send(S::add, 1, 2, 4, 2, 2);
    }
    if (p.op == S::unscale || p.op == S::accumulate)
    {
        return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 0, 1);
    }
    if (p.op == S::streamStats || p.op == S::streamDelta)
    {
        bool usedTiles = false;
        auto stream = [&](S op, uint32_t groups, unsigned dst)
        {
            unsigned slot[] = { 0, 1, 2, p.mask ? 9u : 0u, 3, (op == S::streamDKV || op == S::streamDKVPair || op == S::streamTiledGrad) ? 8u : 4u, data.count[5] ? 5u : 0u, dst };
            vkdnnMemory_t buffers[9];
            for (unsigned i = 0; i < 8; ++i)
            {
                buffers[i] = mems[slot[i]];
                if (i < 4)
                {
                    p.offset[i] = uint32_t(offsets[slot[i]] / 4);
                }
                else
                {
                    p.extra[i - 4] = uint32_t(offsets[slot[i]] / 4);
                }
            }
            if (op == S::streamTiledGrad)
            {
                buffers[8] = mems[7];
                // Pass dK separately so offset[3] remains the mask offset.
                p.first = uint32_t(offsets[7] / 4);
            }
            p.op = op;
            return dispatchStep(ctx, buffers, p, groups, &usedTiles);
        };

        const auto routes = planAttentionRoutes(p, data, offsets);
        const auto tiles = routes.tiles;
        if (p.op == S::streamStats)
        {
            if (routes.tiled)
            {
                auto status = stream(S::streamTiled, 1, 4);
                if (status != vkdnnSuccess || usedTiles)
                {
                    return status;
                }
            }
            if (routes.online)
            {
                return stream(p.inner <= 64 ? S::streamOnline : S::streamOnlinePair, p.rows, 4);
            }
            auto status = stream(S::streamStats, p.rows, 4);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            return stream(S::streamOutput, p.rows * tiles, 4);
        }
        auto status = stream(S::streamDelta, p.rows, 6);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        if (routes.tiled)
        {
            status = stream(S::streamTiledGrad, 1, 6);
            if (status != vkdnnSuccess || usedTiles)
            {
                return status;
            }
        }
        if (routes.pair)
        {
            status = stream(S::streamDQPair, p.rows, 6);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            return stream(S::streamDKVPair, data.count[1] / p.inner, 7);
        }
        status = stream(S::streamDQ, p.rows * tiles, 6);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        uint32_t keyTiles = data.count[1] / p.inner * tiles;
        // dK and dV reuse one probability tile. Binding 5 now holds dV.
        return stream(S::streamDKV, keyTiles, 7);
    }

    if (p.op == S::gate)
    {
        return send(p.op, p.rows, 0, 1, 0, 2);
    }
    if (p.op == S::gateGrad)
    {
        return send(p.op, p.rows, 0, 1, 2, 3);
    }
    if (p.op == S::combine)
    {
        return send(p.op, p.rows, 0, 1, data.count[3] ? 3 : 0, 2);
    }
    if (p.op == S::expertGrad)
    {
        if (!moe && p.scale == 0 && p.inner >= 32 && p.inner <= 128)
        {
            auto stage = p;
            for (unsigned i = 0; i < 4; ++i) { stage.offset[i] = uint32_t(offsets[i] / sizeof(float)); }
            stage.extra[0] = uint32_t(offsets[4] / sizeof(float));
            vkdnnMemory_t io[] = { mems[0], mems[1], mems[2], mems[3], mems[4], mems[0] };
            bool fused = false;
            auto result = dispatchStep(ctx, io, stage, p.rows * p.width, &fused);
            if (result != vkdnnSuccess) { return result; }
            if (fused)
            {
                if (!data.count[5]) { return vkdnnSuccess; }
                return send(S::sharedGrad, p.rows, 2, 1, 0, 5);
            }
        }
        auto status = send(S::expertGrad, p.rows, 2, 1, 0, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        status = send(S::weightGrad, p.rows * p.width, 0, 1, 2, 4);
        if (status != vkdnnSuccess || !data.count[5])
        {
            return status;
        }
        return send(S::sharedGrad, p.rows, 2, 1, 0, 5);
    }
    if (p.op == S::adamW)
    {
        return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 2, 3);
    }
    if (p.op == S::clip)
    {
        return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 0, 0);
    }
    if (p.op == S::scores)
    {
        // Partition the key axis. Four adjacent query heads can reuse the same K/V loads.
        const auto routes = planAttentionRoutes(p, data, offsets);
        const bool share = routes.share;
        const auto rows = share ? p.rows / 4 : p.rows;
        const auto tiles = routes.tiles;
        auto status = send(share ? S::sharedScores : S::scores, rows * tiles, 0, 1, 2, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        status = send(S::normalize, p.rows, 3, 1, 2, 3);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        const bool shareValues = routes.shareValues;
        return send(shareValues ? S::sharedOutput : S::output, shareValues ? rows : p.rows, 3, 2, 0, 4);
    }
    if (p.op == S::scoreGrad)
    {
        auto status = send(S::scoreGrad, p.rows, 4, 2, 3, 5);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        status = send(S::queryGrad, p.rows, 5, 1, 0, 6);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        const auto keys = data.count[1] / p.inner;
        status = send(S::keyGrad, keys, 5, 0, 1, 7);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return send(S::valueGrad, keys, 3, 4, 1, 8);
    }
    return send(p.op, p.rows, 0, 1, 0, 0);
}
}    //namespace vkdnn
