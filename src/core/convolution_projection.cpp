#include "convolution_execution.h"
#include "convolution_panel_routes.h"
using namespace vkdnn;
vkdnnError_t foldStridePatches(ContextHandle context, vkdnnMemory_t scratch, vkdnnMemory_t y, const ConvolutionParams& stage, uint32_t dilation)
{
    const uint32_t top = stage.ph % stage.sh, left = stage.pw % stage.sw;
    const uint32_t geometry = stage.kh | (stage.kw << 8) | (top << 16) | (left << 17) | ((2u - stage.sh) << 18) | ((2u - stage.sw) << 19) | ((dilation - 1) << 20);
    const uint64_t sites = dilation > 1 ? uint64_t(stage.n) * stage.h * stage.w : uint64_t(stage.n) * ((stage.h + top + stage.sh - 1) / stage.sh) * ((stage.w + left + stage.sw - 1) / stage.sw);
    vkdnnMemory_t io[] = { scratch, y };
    return dispatchBuffers(context, io, 2, convolutionDxPatchFoldSpirv, &stage, sizeof(stage), uint32_t((sites + 63) / 64), stage.c, geometry);
}

// Project dY onto filter taps before summing the overlapping patches.
// Channel tails are masked inside each group, leaving one dense matrix for the fold.
vkdnnError_t projectInputPatches(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    const auto plan = planProjection(context, p);
    if (!plan) { return vkdnnErrorNotSupported; }
    const auto batch = plan->batch;
    if (auto status = reservePartial(context, plan->bytes, PartialPolicy::TryNext); status != vkdnnSuccess) { return status; }
    vkdnnMemory_t pack[] = { x, w, context->convolutionPartial };
    for (uint32_t start = 0; start < p.n; start += batch)
    {
        auto stage = p;
        stage.n = std::min(batch, p.n - start);
        stage.bOffset += start * p.k * p.oh * p.ow;
        stage.cOffset += start * p.c * p.h * p.w;

        const auto& grid = stage.n == batch ? plan->full : plan->tail;
        stage.groups = grid.pitch;
        const auto status = dispatchBuffers(context, pack, 3, convolutionDxStride2PackedSpirv, &stage, sizeof(stage), grid.x, grid.y, grid.variant, nullptr, p.groups);
        if (status != vkdnnSuccess) { return status; }
        if (auto folded = foldStridePatches(context, context->convolutionPartial, y, stage, p.dh); folded != vkdnnSuccess) { return folded; }
    }
    return vkdnnSuccess;
}
