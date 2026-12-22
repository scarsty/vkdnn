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
vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups, bool* usedTiles)
{
    static constexpr ShaderBinary code[] = { trainingSteps32, trainingSteps64 };
    if (p.op == TrainingStep::add && p.width <= 4 && p.inner >= 64
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd)
    {
        const uint32_t tiles = (p.rows - 1) / 64 + 1;
        const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), gx, (tiles - 1) / gx + 1, 256u);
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
        // Aligned SwiGLU reads four interleaved gate/value pairs per lane.
        StepParams stage = p;
        if (p.op == TrainingStep::swiglu && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia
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
        return dispatchBuffers(context, buffers, 5, expert, &stage, sizeof(stage), gx, gy, uint32_t(p.op));
    }
    if (p.op >= TrainingStep::streamStats)
    {
        static constexpr ShaderBinary streaming[] = { streaming32, streaming64 };

        static constexpr ShaderBinary tiled[] = { tiled32, tiled64 };
        auto launch = [&](vkdnnMemory_t* io, const StepParams& stage, uint32_t count)
        {
            const uint32_t x = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
            // Bits 6-11 specialize tails, scalar depth, wide normalization, masks, dropout and row intervals.
            uint32_t mode = uint32_t(stage.op);
            if (stage.mask == intervalMask)
            {
                mode |= 2048u;
            }
            const bool useTiles = (stage.op >= TrainingStep::streamTiled && stage.op <= TrainingStep::streamMergeKV) || stage.op >= TrainingStep::streamSplitProduct;
            if (useTiles)
            {
                if (stage.mask)
                {
                    mode |= 512u;
                }
                if (stage.dropout > 0)
                {
                    mode |= 1024u;
                }
                if (stage.width % 32 || stage.queries * stage.groupSize % 32)
                {
                    mode |= 64u;
                }
                if (stage.op == TrainingStep::streamNormalize && stage.width > 1024)
                {
                    mode |= 256u;
                }
                if (stage.inner % 32)
                {
                    mode |= 128u;
                }
            }
            // Retain the per-component dot loop for partitioned dQ.
            if ((stage.op == TrainingStep::streamDKV || (stage.op == TrainingStep::streamDQ && stage.parts == 0)) && !stage.mask && stage.dropout == 0 && stage.queries * stage.groupSize <= 64 && stage.inner <= 64 && ((stage.inner | stage.offset[0] | stage.offset[1] | stage.offset[2] | stage.extra[2]) & 3) == 0)
            {
                mode = uint32_t(stage.op == TrainingStep::streamDKV ? TrainingStep::streamDenseGrad : TrainingStep::streamDenseDQ);
            }
            return dispatchBuffers(context, io, 8, useTiles ? tiled : streaming, &stage, sizeof(stage), x, (count - 1) / x + 1, mode);
        };
        // Bound partial storage independently of sequence length. Keep the direct
        // implementation on allocation failure and when causal masking hides most keys.
        using S = TrainingStep;
        // Process whole groups of query heads so the K/V gradients have one writer.
        if (p.op == S::streamTiled || p.op == S::streamTiledGrad)
        {
            // The score workspace is shared by consecutive batches. Split a long
            // group of query heads only at equal tile boundaries, accumulating dK/dV in order.
            constexpr uint32_t scoreBytes = 8u << 20, partialBytes = 4u << 20;
            const bool grad = p.op == S::streamTiledGrad;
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
            if (grad && p.inner % 32 == 0)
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
    const bool parallelPlan = context->biasChunkSupported && p.rows >= 32 && p.op >= TrainingStep::planCount && p.op <= TrainingStep::planFill;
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
    // Same compute-stage subgroup arithmetic and width-32 requirement as bias reduction.
    const auto* binary = parallelPlan || (p.op == TrainingStep::blocks && context->biasChunkSupported) ? selection : code;
    return dispatchBuffers(context, buffers, 4, binary, &p, sizeof(p), x, (groups - 1) / x + 1, uint32_t(p.op) + 1);
}
}    //namespace vkdnn
