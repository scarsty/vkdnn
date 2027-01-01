#include "context_internal.h"
#include "operator_grid_routes.h"

#include "absmax_internal.h"

static constexpr uint32_t absMaxSpirv32[] =
#include "absmax_spv.inc"
    ;
static constexpr uint32_t absMaxSpirv64[] =
#include "absmax_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary absMaxSpirv[] = { absMaxSpirv32, absMaxSpirv64 };

namespace vkdnn
{
vkdnnError_t absMaxDispatch(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y, const AbsMaxParams& params, bool bf16)
{
    vkdnnMemory_t buffers[] = { x, y };
    const auto grid = planOperatorGrid(context, params.columns, bf16);
    if (!grid.x) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t bf32[] =
#include "absmax_bf16_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "absmax_bf16_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary narrow[] = { bf32, bf64 };
    return dispatchBuffers(context, buffers, 2, bf16 ? narrow : absMaxSpirv, &params, sizeof(params), grid.x, grid.y);
}

}    //namespace vkdnn
