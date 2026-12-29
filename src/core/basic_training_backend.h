#pragma once

#include "basic_training_internal.h"

static constexpr uint32_t basicTrainingSpirv32[] =
#include "basic_training_spv.inc"
    ;
static constexpr uint32_t basicTrainingSpirv64[] =
#include "basic_training_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingSpirv[] = { basicTrainingSpirv32, basicTrainingSpirv64 };
static constexpr uint32_t basicTrainingPairSpirv32[] =
#include "basic_training_pair_spv.inc"
    ;
static constexpr uint32_t basicTrainingPairSpirv64[] =
#include "basic_training_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingPairSpirv[] = { basicTrainingPairSpirv32, basicTrainingPairSpirv64 };
static constexpr uint32_t basicTrainingL1Vec4Spirv32[] =
#include "basic_training_l1_vec4_spv.inc"
    ;
static constexpr uint32_t basicTrainingL1Vec4Spirv64[] =
#include "basic_training_l1_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingL1Vec4Spirv[] = { basicTrainingL1Vec4Spirv32, basicTrainingL1Vec4Spirv64 };
static constexpr uint32_t basicTrainingKlVec4Spirv32[] =
#include "basic_training_kl_vec4_spv.inc"
    ;
static constexpr uint32_t basicTrainingKlVec4Spirv64[] =
#include "basic_training_kl_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingKlVec4Spirv[] = { basicTrainingKlVec4Spirv32, basicTrainingKlVec4Spirv64 };
static constexpr uint32_t basicTrainingReparamVec4Spirv32[] =
#include "basic_training_reparam_vec4_spv.inc"
    ;
static constexpr uint32_t basicTrainingReparamVec4Spirv64[] =
#include "basic_training_reparam_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingReparamVec4Spirv[] = { basicTrainingReparamVec4Spirv32, basicTrainingReparamVec4Spirv64 };
static constexpr uint32_t basicTrainingRmsPropVec4Spirv32[] =
#include "basic_training_rmsprop_vec4_spv.inc"
    ;
static constexpr uint32_t basicTrainingRmsPropVec4Spirv64[] =
#include "basic_training_rmsprop_vec4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary basicTrainingRmsPropVec4Spirv[] = { basicTrainingRmsPropVec4Spirv32, basicTrainingRmsPropVec4Spirv64 };

namespace vkdnn
{
vkdnnError_t basicTrainingDispatch(ContextHandle context, vkdnnMemory_t* memory, const BasicTrainingParams& p, bool bf16)
{
    constexpr uint32_t lanes = 128;
    const auto& limits = context->properties.limits;
    if (bf16)
    {
        if (!context->bf16CooperativeSupported || limits.maxPerStageDescriptorStorageBuffers < 5 || limits.maxDescriptorSetStorageBuffers < 5 || limits.maxPerStageResources < 5) { return vkdnnErrorNotSupported; }
        static constexpr uint32_t code32[] =
#include "basic_training_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "basic_training_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        const bool vector = (p.op == BasicTrainingOp::maximum || p.op == BasicTrainingOp::addNumber)
            && ((p.count | p.offset[0] | p.offset[1] | p.offset[2]) % 4 == 0);
        const uint32_t elements = vector ? 4 : 1;
        const uint32_t groups = (p.count / elements - 1) / lanes + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, memory, 5, code, &p, sizeof(p), x, (groups - 1) / x + 1, static_cast<uint32_t>(p.op), nullptr, elements);
    }
    if (context->preserveFloat32 && (p.count % 4 == 0)
        && limits.maxComputeWorkGroupSize[0] >= lanes && limits.maxComputeWorkGroupInvocations >= lanes)
    {
        const vkdnn::ShaderBinary* code = nullptr;
        uint32_t bindings = 0;
        switch (p.op)
        {
        case BasicTrainingOp::l1Backward:
            code = basicTrainingL1Vec4Spirv;
            bindings = 3;
            break;
        case BasicTrainingOp::klBackward:
            code = basicTrainingKlVec4Spirv;
            bindings = 2;
            break;
        case BasicTrainingOp::reparamForward:
            code = basicTrainingReparamVec4Spirv;
            bindings = 4;
            break;
        case BasicTrainingOp::rmsProp:
            code = basicTrainingRmsPropVec4Spirv;
            bindings = 3;
            break;
        default: break;
        }
        if (code && limits.maxPerStageDescriptorStorageBuffers >= bindings && limits.maxDescriptorSetStorageBuffers >= bindings
            && limits.maxPerStageResources >= bindings)
        {
            struct
            {
                uint32_t count, offset[4];
                float alpha, beta;
            } vector{ p.count / 4, {}, p.alpha, p.beta };
            bool aligned = true;
            for (uint32_t i = 0; i < bindings; ++i)
            {
                aligned = aligned && p.offset[i] % 4 == 0;
                vector.offset[i] = p.offset[i] / 4;
            }
            const uint32_t groups = (vector.count - 1) / lanes + 1;
            const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
            const uint32_t y = (groups - 1) / x + 1;
            if (aligned && y <= limits.maxComputeWorkGroupCount[1])
            {
                return dispatchBuffers(context, memory, bindings, code, &vector, sizeof(vector), x, y);
            }
        }
    }
    if (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && (p.op == BasicTrainingOp::addNumber || p.op == BasicTrainingOp::maximum)
        && ((p.count | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0)
    {
        uint32_t groups = (p.count / 4 - 1) / lanes + 1;
        uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        const uint32_t vectorOp = p.op == BasicTrainingOp::addNumber ? BASIC_TRAINING_VECTOR_ADD_NUMBER : BASIC_TRAINING_VECTOR_MAXIMUM;
        return dispatchBuffers(context, memory, 4, basicTrainingSpirv, &p, sizeof(p), x, (groups - 1) / x + 1, vectorOp);
    }
    const auto groups = (p.count - 1) / lanes + 1;
    const auto x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    const auto y = (groups - 1) / x + 1;
    const bool pair = p.op == BasicTrainingOp::maximumBackward || p.op == BasicTrainingOp::reparamBackward;
    const uint32_t buffers = pair ? 5 : 4;
    if (limits.maxPerStageDescriptorStorageBuffers < buffers || limits.maxDescriptorSetStorageBuffers < buffers
        || limits.maxPerStageResources < buffers) { return vkdnnErrorNotSupported; }
    if (pair) { return dispatchBuffers(context, memory, buffers, basicTrainingPairSpirv, &p, sizeof(p), x, y); }
    return dispatchBuffers(context, memory, buffers, basicTrainingSpirv, &p, sizeof(p), x, y);
}
}    //namespace vkdnn
