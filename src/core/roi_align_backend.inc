#include "roi_align_internal.h"

static const uint32_t roiAlignSpirv[] =
#include "roi_align_spv.inc"
    ;
static const uint32_t roiAlignBackwardAtomicSpirv[] =
#include "roi_align_backward_atomic_spv.inc"
    ;

namespace vkdnnRuntime
{
vkdnnError_t roiAlignDispatch(ContextHandle context, vkdnnMemory_t* buffers, const RoiAlignParams& params)
{
    const auto groups = (params.count - 1) / 64 + 1;
    const auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    if (params.backward && context->storageFloat32AtomicAdd)
    {
        return dispatchBuffers(context, buffers, 3, roiAlignBackwardAtomicSpirv, sizeof(roiAlignBackwardAtomicSpirv), &params, sizeof(params),
            std::min(groups, limit), (groups - 1) / limit + 1);
    }
    return dispatchBuffers(context, buffers, 3, roiAlignSpirv, sizeof(roiAlignSpirv), &params, sizeof(params),
        std::min(groups, limit), (groups - 1) / limit + 1);
}
}    //namespace vkdnnRuntime
