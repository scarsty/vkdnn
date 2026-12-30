#pragma once

#include "training_internal.h"

namespace vkdnn
{
static constexpr uint32_t normalizationSpirv32[] =
#include "training_normalization_spv.inc"
    ;
static constexpr uint32_t normalizationSpirv64[] =
#include "training_normalization_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary normalizationSpirv[] = { normalizationSpirv32, normalizationSpirv64 };
static constexpr uint32_t batchTrainPlaneSpirv32[] =
#include "training_batch_train_plane_spv.inc"
    ;
static constexpr uint32_t batchTrainPlaneSpirv64[] =
#include "training_batch_train_plane_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchTrainPlaneSpirv[] = { batchTrainPlaneSpirv32, batchTrainPlaneSpirv64 };
static constexpr uint32_t batchInferenceVec4Spirv32[] =
#include "training_batch_inference_vec4_spv.inc"
    ;
static constexpr uint32_t batchInferenceVec4Spirv64[] =
#include "training_batch_inference_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchInferenceVec4Spirv[] = { batchInferenceVec4Spirv32, batchInferenceVec4Spirv64 };
static constexpr uint32_t batchInferenceVec4WideSpirv32[] =
#include "training_batch_inference_vec4_128_spv.inc"
    ;
static constexpr uint32_t batchInferenceVec4WideSpirv64[] =
#include "training_batch_inference_vec4_128_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchInferenceVec4WideSpirv[] = { batchInferenceVec4WideSpirv32, batchInferenceVec4WideSpirv64 };
static constexpr uint32_t batchInferenceGridSpirv32[] =
#include "training_batch_inference_vec4_batch_spv.inc"
    ;
static constexpr uint32_t batchInferenceGridSpirv64[] =
#include "training_batch_inference_vec4_batch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchInferenceGridSpirv[] = { batchInferenceGridSpirv32, batchInferenceGridSpirv64 };
static constexpr uint32_t batchInferenceGridWideSpirv32[] =
#include "training_batch_inference_vec4_batch_128_spv.inc"
    ;
static constexpr uint32_t batchInferenceGridWideSpirv64[] =
#include "training_batch_inference_vec4_batch_128_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchInferenceGridWideSpirv[] = { batchInferenceGridWideSpirv32, batchInferenceGridWideSpirv64 };
static constexpr uint32_t groupForwardVec4Spirv32[] =
#include "training_group_forward_vec4_spv.inc"
    ;
static constexpr uint32_t groupForwardVec4Spirv64[] =
#include "training_group_forward_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary groupForwardVec4Spirv[] = { groupForwardVec4Spirv32, groupForwardVec4Spirv64 };
static constexpr uint32_t pointwiseSpirv32[] =
#include "training_pointwise_spv.inc"
    ;
static constexpr uint32_t pointwiseSpirv64[] =
#include "training_pointwise_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary pointwiseSpirv[] = { pointwiseSpirv32, pointwiseSpirv64 };
static constexpr uint32_t lrnForwardVec4Spirv32[] =
#include "training_lrn_forward_vec4_spv.inc"
    ;
static constexpr uint32_t lrnForwardVec4Spirv64[] =
#include "training_lrn_forward_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary lrnForwardVec4Spirv[] = { lrnForwardVec4Spirv32, lrnForwardVec4Spirv64 };
static constexpr uint32_t lrnBackwardTileSpirv32[] =
#include "training_lrn_backward_tile_spv.inc"
    ;
static constexpr uint32_t lrnBackwardTileSpirv64[] =
#include "training_lrn_backward_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary lrnBackwardTileSpirv[] = { lrnBackwardTileSpirv32, lrnBackwardTileSpirv64 };
static constexpr uint32_t batchGradApplyPlaneSpirv32[] =
#include "training_batch_grad_apply_plane_spv.inc"
    ;
static constexpr uint32_t batchGradApplyPlaneSpirv64[] =
#include "training_batch_grad_apply_plane_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary batchGradApplyPlaneSpirv[] = { batchGradApplyPlaneSpirv32, batchGradApplyPlaneSpirv64 };
static constexpr uint32_t lrnForwardWindowSpirv32[] =
#include "training_lrn_forward_window_spv.inc"
    ;
static constexpr uint32_t lrnForwardWindowSpirv64[] =
#include "training_lrn_forward_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary lrnForwardWindowSpirv[] = { lrnForwardWindowSpirv32, lrnForwardWindowSpirv64 };
static constexpr uint32_t lrnBackwardTermsSpirv32[] =
#include "training_lrn_backward_terms_spv.inc"
    ;
static constexpr uint32_t lrnBackwardTermsSpirv64[] =
#include "training_lrn_backward_terms_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary lrnBackwardTermsSpirv[] = { lrnBackwardTermsSpirv32, lrnBackwardTermsSpirv64 };
static constexpr uint32_t dropoutForwardSpirv32[] =
#include "training_dropout_forward_spv.inc"
    ;
static constexpr uint32_t dropoutForwardSpirv64[] =
#include "training_dropout_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary dropoutForwardSpirv[] = { dropoutForwardSpirv32, dropoutForwardSpirv64 };
static constexpr uint32_t dropoutForwardBfloat16Spirv32[] =
#include "training_dropout_forward_bf16_spv.inc"
    ;
static constexpr uint32_t dropoutForwardBfloat16Spirv64[] =
#include "training_dropout_forward_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary dropoutForwardBfloat16Spirv[] = { dropoutForwardBfloat16Spirv32, dropoutForwardBfloat16Spirv64 };
static constexpr uint32_t dropoutBackwardSpirv32[] =
#include "training_dropout_backward_spv.inc"
    ;
static constexpr uint32_t dropoutBackwardSpirv64[] =
#include "training_dropout_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary dropoutBackwardSpirv[] = { dropoutBackwardSpirv32, dropoutBackwardSpirv64 };
static constexpr uint32_t dropoutBackwardBfloat16Spirv32[] =
#include "training_dropout_backward_bf16_spv.inc"
    ;
static constexpr uint32_t dropoutBackwardBfloat16Spirv64[] =
#include "training_dropout_backward_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary dropoutBackwardBfloat16Spirv[] = { dropoutBackwardBfloat16Spirv32, dropoutBackwardBfloat16Spirv64 };
static constexpr uint32_t dropoutBackward128Spirv32[] =
#include "training_dropout_backward_128_spv.inc"
    ;
static constexpr uint32_t dropoutBackward128Spirv64[] =
#include "training_dropout_backward_128_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary dropoutBackward128Spirv[] = { dropoutBackward128Spirv32, dropoutBackward128Spirv64 };

using BatchStage = uint32_t;

static constexpr uint32_t batchShard = 1024;

static vkdnnError_t ensureBatchScratch(ContextHandle context, size_t bytes)
{
    auto& scratch = context->batchNormPartial;
    if (!scratch || scratch->size < bytes)
    {
        if (scratch)
        {
            auto status = freeMemory(context, scratch);
            if (status != vkdnnSuccess) { return status; }
            scratch = nullptr;
        }
        auto status = allocateMemory(context, &scratch, bytes);
        if (status != vkdnnSuccess) { return status; }
    }
    return vkdnnSuccess;
}

static vkdnnError_t dispatchBatchTrainPlane(ContextHandle context, vkdnnMemory_t* memory, Params p, uint32_t partial, uint32_t apply)
{
    // Select the affine stage before substituting the register reduction.
    const bool aligned = ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0;
    uint32_t planeStats = TRAIN_STAGE_SMALL_ALIGNED;
    uint32_t mergeApply = TRAIN_STAGE_SMALL_ALIGNED_TAIL;
    if (p.spatial > 12288 && aligned)
    {
        planeStats = TRAIN_STAGE_LARGE_ALIGNED;
        mergeApply = TRAIN_STAGE_LARGE_ALIGNED_TAIL;
    }
    else if (p.spatial > 4096)
    {
        planeStats = TRAIN_STAGE_LARGE;
        mergeApply = TRAIN_STAGE_LARGE_TAIL;
    }
    else if (p.spatial > 256 && !aligned)
    {
        planeStats = p.spatial <= 512 ? TRAIN_STAGE_SHORT_AFFINE : TRAIN_STAGE_SHORT_SCALAR;
        mergeApply = p.spatial <= 512 ? TRAIN_STAGE_SHORT_AFFINE_GRADIENT : TRAIN_STAGE_SHORT_SCALAR_TAIL;
    }
    else if (p.spatial > 256)
    {
        planeStats = TRAIN_STAGE_REGISTER_REDUCE;
        mergeApply = TRAIN_STAGE_MEDIUM_TAIL;
        if (p.spatial > 1024)
        {
            planeStats = p.spatial <= 2048 ? TRAIN_STAGE_MEDIUM_REGISTER : TRAIN_STAGE_LARGE_REGISTER;
            partial = p.count / p.spatial;
        }
    }
    const size_t bytes = (p.count / p.spatial + uint64_t(p.channels)) * 4 * sizeof(float);
    auto status = ensureBatchScratch(context, bytes);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->batchNormPartial;
    const auto maxX = context->properties.limits.maxComputeWorkGroupCount[0];
    auto stage = [&](uint32_t phase, uint32_t count, uint32_t binding)
    {
        vkdnnMemory_t buffers[8];
        std::copy_n(memory, 8, buffers);
        buffers[binding] = scratch;
        p.counterHigh = count;
        return dispatchBuffers(context, buffers, 8, batchTrainPlaneSpirv, &p, sizeof(p), std::min(count, maxX), (count - 1) / maxX + 1, phase);
    };
    status = stage(planeStats, partial, 7);
    if (status != vkdnnSuccess) { return status; }
    return stage(mergeApply, apply, 2);
}

static bool batchGradApplyPlaneGrid(ContextHandle context, const Params& p, uint32_t& groups)
{
    constexpr uint32_t lanes = 128, vectorWidth = 4;
    const auto& limits = context->properties.limits;
    if (!context->preserveFloat32 || context->properties.apiVersion < VK_API_VERSION_1_2
        || limits.maxComputeWorkGroupInvocations < lanes || limits.maxComputeWorkGroupSize[0] < lanes
        || p.spatial < lanes || p.spatial > 2 * lanes || ((p.spatial | p.offset[0] | p.offset[1] | p.offset[2]) & (vectorWidth - 1)) != 0)
    {
        return false;
    }
    if (context->properties.vendorID != 0x10de) { return false; }
    const uint32_t planes = p.count / p.spatial;
    groups = (planes - 1) / 4 + 1;
    return (groups - 1) / limits.maxComputeWorkGroupCount[0] < limits.maxComputeWorkGroupCount[1];
}

static vkdnnError_t dispatchBatchSpatial(ContextHandle context, vkdnnMemory_t* memory, Params p, uint32_t parts, uint32_t groups)
{
    const size_t bytes = size_t(4) * (groups + uint64_t(p.owners)) * sizeof(float);
    auto status = ensureBatchScratch(context, bytes);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->batchNormPartial;
    p.counterLow = parts;
    const auto maxX = context->properties.limits.maxComputeWorkGroupCount[0];
    auto stage = [&](BatchStage phase, uint32_t count, uint32_t binding)
    {
        vkdnnMemory_t buffers[8];
        std::copy_n(memory, 8, buffers);
        buffers[binding] = scratch;
        return dispatchBuffers(context, buffers, 8, normalizationSpirv, &p, sizeof(p),
            std::min(count, maxX), (count - 1) / maxX + 1, phase);
    };
    if (p.op == BatchTrain || !(p.flags & 2u))
    {
        status = stage(TRAIN_NORM_STATS_PARTIAL, groups, 7);
        if (status != vkdnnSuccess) { return status; }
        status = stage(TRAIN_NORM_STATS_MERGE, p.owners, 1);
        if (status != vkdnnSuccess) { return status; }
    }
    if (p.op == BatchTrain) { return stage(TRAIN_NORM_TRAIN_APPLY, groups, 7); }
    status = stage(TRAIN_NORM_GRAD_PARTIAL, groups, 4);
    if (status != vkdnnSuccess) { return status; }
    status = stage(TRAIN_NORM_GRAD_MERGE, p.owners, 1);
    if (status != vkdnnSuccess) { return status; }
    uint32_t apply;
    if (batchGradApplyPlaneGrid(context, p, apply))
    {
        vkdnnMemory_t buffers[8];
        std::copy_n(memory, 8, buffers);
        buffers[4] = scratch;
        p.counterHigh = apply;
        return dispatchBuffers(context, buffers, 8, batchGradApplyPlaneSpirv, &p, sizeof(p),
            std::min(apply, maxX), (apply - 1) / maxX + 1);
    }
    return stage(TRAIN_NORM_GRAD_APPLY, groups, 4);
}

vkdnnError_t dispatch(ContextHandle context, vkdnnMemory_t* memory, const Params& p, bool bf16Storage)
{
    const auto& limits = context->properties.limits;
    const bool normalization = p.op <= GroupBackward;
    const bool dropout = p.op == DropoutForward || p.op == DropoutBackward;
    uint32_t bindings = 4;
    if (normalization) { bindings = 8; }
    if (dropout) { bindings = 3; }
    if (limits.maxPerStageDescriptorStorageBuffers < bindings || limits.maxDescriptorSetStorageBuffers < bindings
        || limits.maxPerStageResources < bindings || limits.maxComputeWorkGroupSize[0] < 64
        || limits.maxComputeWorkGroupInvocations < 64)
    {
        return vkdnnErrorNotSupported;
    }
    if (bf16Storage && (p.op == GroupForward || p.op == GroupBackward))
    {
        if (!context->bf16CooperativeSupported || limits.maxComputeWorkGroupInvocations < 256 || limits.maxComputeWorkGroupSize[0] < 256) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t bf32[] =
#include "group_norm_bf16_spv.inc"
            ;
        static constexpr uint32_t bf64[] =
#include "group_norm_bf16_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };

        const uint32_t gx = std::min(p.owners, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, memory, bindings, narrow, &p, sizeof(p), gx, (p.owners - 1) / gx + 1, p.op, nullptr, p.inner, p.spatial);
    }
    constexpr uint32_t lrnRegisterSpatial = 64 * 4;
    if ((p.op == LrnForward || p.op == LrnBackward) && p.inner == 5 && p.channels > 1 && p.spatial > lrnRegisterSpatial
        && context->preserveFloat32 && std::isnormal(p.alpha) && std::isfinite(p.beta) && std::isnormal(p.lrnAlpha) && p.lrnAlpha > 0)
    {
        const bool forward = p.op == LrnForward;
        const uint32_t offsets = p.spatial | p.offset[0] | p.offset[1] | (forward ? 0 : p.offset[2] | p.offset[3]);
        const uint32_t batch = p.count / p.channels / p.spatial;
        const uint32_t spec = p.beta == 0 ? 1u : 0u;
        if ((offsets & 3u) == 0)
        {
            if (forward)
            {
                const uint32_t x = (p.spatial - 1) / (64 * 4) + 1;
                const uint32_t y = batch * ((p.channels - 1) / 4 + 1);
                if (x <= limits.maxComputeWorkGroupCount[0] && y <= limits.maxComputeWorkGroupCount[1])
                {
                    return dispatchBuffers(context, memory, 2, lrnForwardWindowSpirv, &p, sizeof(p), x, y, spec);
                }
            }
            else if (limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
                && limits.maxComputeSharedMemorySize >= 128 * 4 * sizeof(float))
            {
                const uint32_t x = (p.spatial - 1) / (8 * 4) + 1;
                const uint32_t y = batch * ((p.channels - 1) / 12 + 1);
                if (x <= limits.maxComputeWorkGroupCount[0] && y <= limits.maxComputeWorkGroupCount[1])
                {
                    return dispatchBuffers(context, memory, bindings, lrnBackwardTermsSpirv, &p, sizeof(p), x, y, spec);
                }
            }
        }
    }
    // Positive LRN alpha keeps a finite window's normalization base in Pow's domain.
    if (p.op == LrnForward && context->preserveFloat32 && std::isnormal(p.alpha) && std::isfinite(p.beta)
        && p.lrnAlpha > 0 && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0)
    {
        const uint32_t groups = (p.count - 1) / 256 + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (groups - 1) / x + 1;
        if (y <= limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, memory, 2, lrnForwardVec4Spirv, &p, sizeof(p), x, y);
        }
    }
    if (p.op == LrnBackward && p.inner == 5 && p.channels > 1 && p.spatial >= 32 && p.spatial <= lrnRegisterSpatial
        && std::isnormal(p.alpha) && std::isfinite(p.beta) && p.lrnAlpha > 0
        && ((p.spatial | p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3u) == 0
        && limits.maxComputeSharedMemorySize >= (8 + 2 * 15 + 8 + 15 + 8) * 32 * sizeof(float))
    {
        const uint32_t y = (p.count / p.channels / p.spatial) * ((p.channels - 1) / 4 + 1);
        if (y >= 512 && y <= limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, memory, bindings, lrnBackwardTileSpirv,
                &p, sizeof(p), 1, y, p.beta == 0 ? 1u : 2u);
        }
    }
    if (p.op == LrnBackward && p.alpha != 0 && p.lrnAlpha != 0 && p.channels > 1 && p.spatial >= 32
        && limits.maxComputeSharedMemorySize >= (8 + 2 * 15 + 8 + 15 + 8) * 32 * sizeof(float))
    {
        const uint32_t spaceTiles = (p.spatial - 1) / 32 + 1;
        const uint32_t channelTiles = (p.channels - 1) / 8 + 1;
        const uint32_t groups = (p.count / p.channels / p.spatial) * channelTiles * spaceTiles;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (groups - 1) / x + 1;
        if (y <= limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, memory, bindings, lrnBackwardTileSpirv, &p, sizeof(p), x, y);
        }
    }
    if ((deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
            || (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && p.op == BatchBackward))
        && context->arithmeticSubgroupSupported && (p.op == BatchTrain || (p.op == BatchBackward && (p.flags & 2u) && p.alphaParam == 1 && p.betaParam == 0)) && p.activation == 0 && p.alpha == 1 && p.beta == 0 && p.spatial >= 128 && p.spatial <= 1024 && p.inner >= 1024 && p.inner <= 16384 && ((p.spatial | p.offset[0] | p.offset[1] | (p.op == BatchBackward ? p.offset[2] : 0u)) & 3u) == 0 && p.channels <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 512 && limits.maxComputeWorkGroupInvocations >= 512 && limits.maxComputeSharedMemorySize >= 4104)
    {
        static constexpr uint32_t strips32[] =
#include "batch_channel_strips_spv.inc"
            ;
        static constexpr uint32_t strips64[] =
#include "batch_channel_strips_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary strips[] = { strips32, strips64 };
        const uint32_t config = p.spatial / 4 | (((p.inner + 2047) / 2048) << 16) | (p.op == BatchBackward ? 1u << 20 : 0u);
        return dispatchBuffers(context, memory, 8, strips, &p, sizeof(p), p.channels, 1, config);
    }
    // A complete power-of-two batch can use a fixed register array without per-sample guards.
    if ((p.op == BatchTrain || (p.op == BatchBackward && (p.flags & 2u) && p.alphaParam == 1 && p.betaParam == 0 && p.inner / p.spatial <= 64)) && p.activation == 0 && p.spatial >= 32 && p.spatial <= 128 && p.alpha == 1 && p.beta == 0
        && p.channels <= limits.maxComputeWorkGroupCount[0] && context->batchTrainPlaneSupported && limits.maxComputeSharedMemorySize >= 64)
    {
        auto tiled = p;
        tiled.counterLow = p.inner / p.spatial;
        const uint32_t batches = tiled.counterLow;
        if (batches >= 16 && batches <= 128 && (batches & (batches - 1)) == 0)
        {
            // Split the lanes across two images when a plane fits in half a workgroup.
            const bool paired = p.spatial <= 64;
            uint32_t stage = paired ? TRAIN_STAGE_FORWARD_PAIR : TRAIN_STAGE_FORWARD;
            if (p.op == BatchBackward) { stage = paired ? TRAIN_STAGE_BACKWARD_PAIR : TRAIN_STAGE_BACKWARD; }
            const uint32_t slots = paired ? batches / 2 : batches;
            return dispatchBuffers(context, memory, 8, batchTrainPlaneSpirv, &tiled, sizeof(tiled), p.channels, 1, stage, nullptr, slots);
        }
    }
    // A short plane fits one spatial position per lane. Keep the batch in registers.
    if (p.op == BatchTrain && p.activation == 0 && p.spatial >= 64 && p.spatial <= 128 && p.inner / p.spatial <= 8 && p.alpha == 1 && p.beta == 0 && p.channels <= limits.maxComputeWorkGroupCount[0] && context->batchTrainPlaneSupported && limits.maxComputeSharedMemorySize >= 64)
    {
        auto tiled = p;
        tiled.counterLow = p.inner / p.spatial;
        return dispatchBuffers(context, memory, 8, batchTrainPlaneSpirv, &tiled, sizeof(tiled), p.channels, 1, TRAIN_STAGE_GUARDED_FORWARD);
    }
    // One workgroup owns the full channel, including saved and running statistics.
    if (p.activation == 0 && p.spatial >= 128 && p.spatial <= 1024 && p.inner <= 8192 && p.inner > 1024 && p.alpha == 1 && p.beta == 0 && p.channels <= limits.maxComputeWorkGroupCount[0] && context->batchTrainPlaneSupported && limits.maxComputeSharedMemorySize >= 64)
    {
        if (p.op == BatchBackward && (p.flags & 2u) && p.alphaParam == 1 && p.betaParam == 0)
        {
            return dispatchBuffers(context, memory, 8, batchTrainPlaneSpirv, &p, sizeof(p), p.channels, 1, (p.spatial > 512 && ((p.spatial | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0) ? TRAIN_STAGE_CHANNEL_REDUCE : TRAIN_STAGE_CHANNEL_AFFINE_GRADIENT);
        }
        if (p.op == BatchTrain && p.spatial % 4 && p.spatial <= 256)
        {
            return dispatchBuffers(context, memory, 8, batchTrainPlaneSpirv, &p, sizeof(p), p.channels, 1, TRAIN_STAGE_CHANNEL_AFFINE);
        }
    }
    // Merge up to four batch contributions per subgroup lane when the register path is available.
    const bool alignedPlane = p.spatial <= 4096 && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0;
    const uint32_t planeBatchLimit = p.spatial <= 1024 || alignedPlane ? 128 : 32;
    // Reduce each spatial plane independently, then merge the batch while applying the affine transform.
    if (p.op == BatchTrain && p.activation == 0 && p.spatial > 256 && p.spatial <= 20480 && p.inner / p.spatial <= planeBatchLimit && limits.maxComputeSharedMemorySize >= 64 && (p.spatial <= 4096 || (p.alpha == 1 && p.beta == 0 && (p.offset[0] & 3u) == (p.offset[1] & 3u))) && context->batchTrainPlaneSupported)
    {
        const uint32_t planes = p.count / p.spatial;
        auto tiled = p;
        tiled.counterLow = p.inner / p.spatial;
        const uint32_t partial = (planes - 1) / 4 + 1;
        const uint64_t bytes = (planes + uint64_t(p.channels)) * 4 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && (planes - 1) / limits.maxComputeWorkGroupCount[0] < limits.maxComputeWorkGroupCount[1])
        {
            if (p.spatial > 4096)
            {
                const uint32_t chunks = (p.spatial - 1) / 1024 + 1;
                if ((planes * chunks - 1) / limits.maxComputeWorkGroupCount[0] < limits.maxComputeWorkGroupCount[1])
                {
                    tiled.counterLow = chunks;
                    return dispatchBatchTrainPlane(context, memory, tiled, planes, planes * chunks);
                }
            }
            else
            {
                return dispatchBatchTrainPlane(context, memory, tiled, partial, planes);
            }
        }
    }
    if (p.op == BatchInference && p.activation == 0 && p.spatial >= 128 && p.spatial % 4 && p.alpha == 1 && p.beta == 0 && p.count / p.spatial <= limits.maxComputeWorkGroupCount[1] && (p.spatial - 1) / 256 < limits.maxComputeWorkGroupCount[0])
    {
        return dispatchBuffers(context, memory, 6, batchInferenceVec4Spirv, &p, sizeof(p), (p.spatial - 1) / 256 + 1, p.count / p.spatial, TRAIN_INFERENCE_UNALIGNED);
    }
    if (p.op == BatchTrain && p.activation == 0 && p.inner > batchShard
        && p.spatial >= 32 * 4 && p.spatial <= 2 * 32 * 4 && p.inner / p.spatial <= 128
        && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0 && context->batchTrainPlaneSupported)
    {
        const uint32_t planes = p.count / p.spatial;
        const uint32_t partial = (planes - 1) / 4 + 1;
        auto tiled = p;
        tiled.counterLow = (p.inner / p.spatial - 1) / 4 + 1;
        const uint32_t apply = p.channels * tiled.counterLow;
        const auto maxX = limits.maxComputeWorkGroupCount[0], maxY = limits.maxComputeWorkGroupCount[1];
        const uint64_t bytes = (planes + uint64_t(p.channels)) * 4 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && (partial - 1) / maxX < maxY && (apply - 1) / maxX < maxY)
        {
            return dispatchBatchTrainPlane(context, memory, tiled, partial, apply);
        }
    }
    if ((p.op == BatchTrain || p.op == BatchBackward) && p.activation == 0 && p.inner > batchShard)
    {
        const uint32_t parts = (p.inner - 1) / batchShard + 1;
        const uint32_t shards = parts * p.owners;
        const uint64_t scratchWords = 4 * (shards + uint64_t(p.owners));
        const uint64_t grid = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
        if (scratchWords <= UINT32_MAX && scratchWords * sizeof(float) <= limits.maxStorageBufferRange && shards <= grid)
        {
            return dispatchBatchSpatial(context, memory, p, parts, shards);
        }
    }
    if (p.op == BatchInference && p.activation == 0 && p.spatial >= 128 && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0)
    {
        const bool wide = p.spatial >= 512 && context->properties.vendorID == 0x10de
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128;
        auto vector = p;
        vector.counterLow = (p.spatial - 1) / (wide ? 512 : 256) + 1;
        vector.counterHigh = (p.count / p.spatial) * vector.counterLow;
        // For complete power-of-two tiles, one grid row per batch avoids two integer divisions.
        // Large input/output pairs and destination accumulation showed no consistent gain.
        constexpr uint32_t gridElementLimit = 96u * 1024 * 1024 / (2 * sizeof(float));
        const uint32_t tiles = vector.counterLow;
        const uint32_t batches = p.count / p.spatial / p.channels;
        if (context->properties.vendorID == 0x10de && p.spatial % (wide ? 512 : 256) == 0 && (tiles & (tiles - 1)) == 0
            && tiles <= limits.maxComputeWorkGroupCount[0] / p.channels && batches <= limits.maxComputeWorkGroupCount[1] && p.beta == 0.0f && p.count <= gridElementLimit)
        {
            vector.counterLow = 0;
            for (uint32_t t = tiles; t > 1; t >>= 1) { ++vector.counterLow; }
            const auto* code = wide ? batchInferenceGridWideSpirv : batchInferenceGridSpirv;
            return dispatchBuffers(context, memory, 6, code, &vector, sizeof(vector), tiles * p.channels, batches);
        }
        const uint32_t x = std::min(vector.counterHigh, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (vector.counterHigh - 1) / x + 1;
        if (y <= limits.maxComputeWorkGroupCount[1])
        {
            if (wide)
            {
                return dispatchBuffers(context, memory, 6, batchInferenceVec4WideSpirv,
                    &vector, sizeof(vector), x, y);
            }
            return dispatchBuffers(context, memory, 6, batchInferenceVec4Spirv,
                &vector, sizeof(vector), x, y);
        }
    }
    if (p.op == GroupBackward && (p.spatial >= 512 || (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && p.spatial >= 256 && p.inner >= 8192) || (p.spatial >= 128 && (p.count / p.channels / p.spatial >= 16 || deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia))) && ((p.spatial | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0 && context->preserveFloat32 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeSharedMemorySize >= 2 * 256 * sizeof(float))
    {
        const uint32_t x = std::min(p.owners, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (p.owners - 1) / x + 1;
        if (y <= limits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t code32[] =
#include "training_group_backward_vec4_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "training_group_backward_vec4_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            // With one channel per group, the data pass can also produce per-image parameter gradients.
            const uint32_t samples = p.count / p.spatial;
            const uint32_t batch = samples / p.channels;
            // Split large groups by channel when too few groups can run concurrently.
            if (((deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && p.inner >= 16384) || (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && p.inner >= 8192)) && p.inner / p.spatial <= 256
                && p.count / p.inner < 64 && samples <= limits.maxComputeWorkGroupCount[0] && samples * 2ull * sizeof(float) <= limits.maxStorageBufferRange)
            {
                auto status = ensureBatchScratch(context, size_t(samples) * 2 * sizeof(float));
                if (status != vkdnnSuccess) { return status; }
                auto split = p;
                split.counterLow = GROUP_GRAD_PARTIAL;
                split.owners = samples + p.channels;
                vkdnnMemory_t io[8];
                std::copy_n(memory, 8, io);
                io[2] = context->batchNormPartial;
                const auto grid = std::min(split.owners, limits.maxComputeWorkGroupCount[0]);
                status = dispatchBuffers(context, io, 8, code, &split, sizeof(split), grid, (split.owners - 1) / grid + 1);
                if (status != vkdnnSuccess) { return status; }
                split.counterLow = GROUP_GRAD_APPLY;
                split.owners = samples;
                io[2] = memory[2];
                io[4] = context->batchNormPartial;
                return dispatchBuffers(context, io, 8, code, &split, sizeof(split), samples, 1);
            }
            if (p.inner == p.spatial && batch >= 16 && batch <= 256 && samples <= limits.maxComputeWorkGroupCount[0] && p.spatial >= 512)
            {
                size_t bytes = size_t(samples) * 2 * sizeof(float);
                if (bytes <= limits.maxStorageBufferRange)
                {
                    auto status = ensureBatchScratch(context, bytes);
                    if (status != vkdnnSuccess) { return status; }
                    auto split = p;
                    split.counterLow = GROUP_GRAD_INSTANCE;
                    vkdnnMemory_t io[8];
                    std::copy_n(memory, 8, io);
                    io[4] = io[5] = context->batchNormPartial;
                    status = dispatchBuffers(context, io, 8, code, &split, sizeof(split), samples, 1);
                    if (status != vkdnnSuccess) { return status; }
                    split.counterLow = GROUP_GRAD_PARAMETERS;
                    io[0] = context->batchNormPartial;
                    io[4] = memory[4];
                    io[5] = memory[5];
                    return dispatchBuffers(context, io, 8, code, &split, sizeof(split), p.channels, 1);
                }
            }
            return dispatchBuffers(context, memory, 8, code, &p, sizeof(p), x, y);
        }
    }
    if (p.op == GroupForward && p.inner >= 512 && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && limits.maxComputeSharedMemorySize >= 128 * sizeof(float))
    {
        const uint32_t x = std::min(p.owners, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (p.owners - 1) / x + 1;
        if (y <= limits.maxComputeWorkGroupCount[1])
        {
            // Retain centered values only when the second input pass would exceed cache.
            const bool retain = p.inner > 8192 && p.inner <= 16384 && p.count >= 24u * 1024u * 1024u;
            return dispatchBuffers(context, memory, 6, groupForwardVec4Spirv, &p, sizeof(p), x, y, uint32_t(retain));
        }
    }
    if (dropout)
    {
        if (bf16Storage && p.op == DropoutBackward && ((p.count | p.offset[0] | p.offset[1]) & 7u) == 0)
        {
            const uint32_t groups = (p.count - 1) / 512 + 1;
            const uint32_t gx = std::min(groups, limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, memory, bindings, dropoutBackwardBfloat16Spirv, &p, sizeof(p), gx, (groups - 1) / gx + 1, 0, nullptr, 1);
        }
        const bool wide = !bf16Storage && p.op == DropoutBackward && p.count >= 512 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128;
        const uint32_t groups = (p.count - 1) / (wide ? 512 : 256) + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        const uint32_t y = (groups - 1) / x + 1;
        if (bf16Storage)
        {
            const auto* shader = p.op == DropoutForward ? dropoutForwardBfloat16Spirv : dropoutBackwardBfloat16Spirv;
            return dispatchBuffers(context, memory, bindings, shader, &p, sizeof(p), x, y);
        }
        if (p.op == DropoutForward)
        {
            return dispatchBuffers(context, memory, bindings, dropoutForwardSpirv, &p, sizeof(p), x, y);
        }
        if (wide)
        {
            // A complete aligned vector never needs the scalar tail path.
            const bool aligned = ((p.count | p.offset[0] | p.offset[1]) & 3u) == 0;
            return dispatchBuffers(context, memory, bindings, dropoutBackward128Spirv, &p, sizeof(p), x, y, uint32_t(aligned));
        }
        return dispatchBuffers(context, memory, bindings, dropoutBackwardSpirv, &p, sizeof(p), x, y);
    }
    const bool perElement = !normalization || p.op == BatchInference;
    const uint32_t groups = perElement ? (p.count - 1) / 64 + 1 : p.owners;
    const uint32_t groupsX = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    const uint32_t groupsY = (groups - 1) / groupsX + 1;
    if (normalization)
    {
        return dispatchBuffers(context, memory, bindings, normalizationSpirv, &p, sizeof(p), groupsX, groupsY);
    }
    return dispatchBuffers(context, memory, bindings, pointwiseSpirv, &p, sizeof(p), groupsX, groupsY);
}
}    //namespace vkdnn
