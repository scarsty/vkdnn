#include "context_internal.h"
#include "operator_grid_routes.h"
#include <cmath>
#include <cstring>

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
    const auto plan = planRoiAlign(context, params.count, params.backward);
    if (!plan.grid.x) { return vkdnnErrorNotSupported; }
    return dispatchBuffers(context, buffers, 3, plan.atomic ? roiAlignBackwardAtomicSpirv : roiAlignSpirv, &params, sizeof(params), plan.grid.x, plan.grid.y);
}
}    //namespace vkdnn
