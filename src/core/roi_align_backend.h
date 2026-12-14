#pragma once

#include "roi_align_internal.h"

static constexpr uint32_t roiAlignSpirv32[] =
#include "roi_align_spv.inc"
    ;
static constexpr uint32_t roiAlignSpirv64[] =
#include "roi_align_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary roiAlignSpirv[] = { roiAlignSpirv32, roiAlignSpirv64 };
static constexpr uint32_t roiAlignBackwardAtomicSpirv32[] =
#include "roi_align_backward_atomic_spv.inc"
    ;
static constexpr uint32_t roiAlignBackwardAtomicSpirv64[] =
#include "roi_align_backward_atomic_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary roiAlignBackwardAtomicSpirv[] = { roiAlignBackwardAtomicSpirv32, roiAlignBackwardAtomicSpirv64 };

namespace vkdnn
{
vkdnnError_t roiAlignDispatch(ContextHandle context, vkdnnMemory_t* buffers, const RoiAlignParams& params)
{
    const auto groups = (params.count - 1) / 64 + 1;
    const auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    if (params.backward && context->storageFloat32AtomicAdd)
    {
        return dispatchBuffers(context, buffers, 3, roiAlignBackwardAtomicSpirv, &params, sizeof(params),
            std::min(groups, limit), (groups - 1) / limit + 1);
    }
    return dispatchBuffers(context, buffers, 3, roiAlignSpirv, &params, sizeof(params),
        std::min(groups, limit), (groups - 1) / limit + 1);
}
}    //namespace vkdnn
