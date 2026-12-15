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
static constexpr uint32_t selection32[] =
#include "block_selection_spv.inc"
    ;
static constexpr uint32_t selection64[] =
#include "block_selection_index64_spv.inc"
    ;
vkdnnError_t dispatchStep(ContextHandle context, vkdnnMemory_t* buffers, const StepParams& p, uint32_t groups)
{
    static constexpr ShaderBinary code[] = { trainingSteps32, trainingSteps64 };
    if (p.op >= TrainingStep::streamStats)
    {
        static constexpr ShaderBinary streaming[] = { streaming32, streaming64 };
        const uint32_t x = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 8, streaming, &p, sizeof(p), x, (groups - 1) / x + 1, uint32_t(p.op));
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
    const uint32_t x = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    static constexpr ShaderBinary selection[] = { selection32, selection64 };
    // Same compute-stage subgroup arithmetic and width-32 requirement as bias reduction.
    const auto* binary = p.op == TrainingStep::blocks && context->biasChunkSupported ? selection : code;
    return dispatchBuffers(context, buffers, 4, binary, &p, sizeof(p), x, (groups - 1) / x + 1, uint32_t(p.op) + 1);
}
}    //namespace vkdnn
