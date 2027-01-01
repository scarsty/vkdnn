#include "context_internal.h"
#include <cmath>
#include <cstring>

#include "training_routes.h"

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
    const auto plan = bf16 ? planBasicTrainingBf16(context, p) : planBasicTraining(context, p);
    if (!plan.bindings) { return vkdnnErrorNotSupported; }
    if (plan.kernel == BasicKernel::Bf16)
    {
        static constexpr uint32_t code32[] =
#include "basic_training_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "basic_training_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        return dispatchBuffers(context, memory, plan.bindings, code, &p, sizeof(p), plan.x, plan.y, plan.mode, nullptr, plan.elements);
    }
    const ShaderBinary* code = nullptr;
    switch (plan.kernel)
    {
    case BasicKernel::L1: code = basicTrainingL1Vec4Spirv; break;
    case BasicKernel::Kl: code = basicTrainingKlVec4Spirv; break;
    case BasicKernel::Reparam: code = basicTrainingReparamVec4Spirv; break;
    case BasicKernel::RmsProp: code = basicTrainingRmsPropVec4Spirv; break;
    case BasicKernel::Pair: return dispatchBuffers(context, memory, plan.bindings, basicTrainingPairSpirv, &p, sizeof(p), plan.x, plan.y);
    case BasicKernel::Scalar:
    case BasicKernel::Vector: return dispatchBuffers(context, memory, plan.bindings, basicTrainingSpirv, &p, sizeof(p), plan.x, plan.y, plan.mode);
    default: return vkdnnErrorNotSupported;
    }
    struct
    {
        uint32_t count, offset[4];
        float alpha, beta;
    } vector{ p.count / 4, {}, p.alpha, p.beta };
    for (uint32_t i = 0; i < plan.bindings; ++i) { vector.offset[i] = p.offset[i] / 4; }
    return dispatchBuffers(context, memory, plan.bindings, code, &vector, sizeof(vector), plan.x, plan.y);
}
}    //namespace vkdnn
