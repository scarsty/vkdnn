#pragma once
#include "convolution_dispatch.h"
#include "route_measurement.h"
#include <optional>

namespace vkdnn
{
struct ConvolutionCandidates
{
    std::array<ConvolutionPlan, 16> plans{};
    int count = 0;
    constexpr void add(uint32_t algorithm, uint32_t partitionCount = 0) { plans.at(count++) = { algorithm, partitionCount }; }
    constexpr const ConvolutionPlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const ConvolutionPlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            if (plans[i].algorithm == plan.algorithm && plans[i].partitionCount == plan.partitionCount) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey& key, const std::vector<std::array<double, 3>>& samples, const std::vector<bool>& eligible, int selected) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& plan = plans[i];
            std::fprintf(stderr, "VKCONV,op=%u,dims=%u:%u:%u:%u,algorithm=%u,partitions=%u,eligible=%d,median_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], key[4], plan.algorithm, plan.partitionCount, int(eligible[i]), samples[i][1], int(i == selected));
        }
    }
#endif
};

template <class Dispatch>
static vkdnnError_t measuredConvolution(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, const ConvolutionCandidates& candidates, Dispatch dispatch, int repetitions, bool allowTuning = true, int batchIndex = -1, bool allowSmallerBatch = true, bool timeGpu = false)
{
    return measureCandidates(context, candidates, context->convolutionRoutes, key, output, offset, bytes, readsOutput, [&](int slot, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[slot], out, targetOffset);
        },
        repetitions, allowTuning, batchIndex, allowSmallerBatch, timeGpu);
}

static constexpr uint32_t filterPartitions(uint32_t algorithm)
{
    switch (algorithm)
    {
    case CONV_ALGO_DW_SPLIT8: return 8;
    case CONV_ALGO_DW_SPLIT32: return 32;
    case CONV_ALGO_DW_SPLIT64: return 64;
    default: return 1;
    }
}

}    // namespace vkdnn
vkdnnError_t convolutionCandidateCore(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, const vkdnn::ConvolutionPlan& plan, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags, int implementation, bool scalarOutput, bool allowTuning);
vkdnnError_t convolutionCandidate(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t route, int implementation = -1,
    bool scalarOutput = false, bool allowTuning = true);
vkdnnError_t convolutionCandidate(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y,
    const ConvolutionParams& params, const vkdnn::ConvolutionPlan& plan, int implementation = -1,
    bool scalarOutput = false, bool allowTuning = true);

bool pointPanelGeometry(const ConvolutionParams& p);
bool pointPanelGrid(vkdnn::ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY);
bool pointBatchGrid(vkdnn::ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY);
struct PointDwSubgroupGrid
{
    uint32_t parts, groupsX, groupsY, mergeX, mergeY;
    uint64_t bytes;
};
std::optional<PointDwSubgroupGrid> pointDwSubgroupGrid(vkdnn::ContextHandle context, const ConvolutionParams& p);
vkdnnError_t convolutionPointBatchFilter(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t dy, vkdnn::vkdnnMemory_t dst, const ConvolutionParams& p);
vkdnnError_t convolutionDwStrideDirectWide(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y,
    const ConvolutionParams& p, bool& selected);
vkdnnError_t packStrideWeights(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, const ConvolutionParams& params, uint32_t offset, vkdnn::vkdnnMemory_t& panel);
vkdnnError_t stridePair(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params);
vkdnnError_t convolutionSpatialPanel(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params);
vkdnnError_t foldStridePatches(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t scratch, vkdnn::vkdnnMemory_t y, const ConvolutionParams& stage, uint32_t dilation = 1);
vkdnnError_t projectInputPatches(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& p);
vkdnnError_t convolutionLinePanel(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params);
bool splitSpatialTile(const ConvolutionParams& p);
namespace vkdnn
{
ConvolutionParams winogradImageParams(const ConvolutionParams& params, vkdnn::vkdnnMemory_t* buffers, uint32_t dilationH, uint32_t dilationW);
}
vkdnnError_t wideFilter(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, bool query);
uint32_t patchParts(uint64_t blocks, uint32_t depth);
vkdnnError_t convolutionScalarPanel(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, bool general = false, bool batchPanel = false);
extern const vkdnn::ShaderBinary depthwisePlaneSpirv[];
extern const vkdnn::ShaderBinary convolutionTileSpirv[];
extern const vkdnn::ShaderBinary convolutionDwSpirv[];
extern const vkdnn::ShaderBinary convolutionDwShuffleSpirv[];
extern const vkdnn::ShaderBinary convolutionFirstDwSpirv[];
extern const vkdnn::ShaderBinary convolutionDwPadPairedSpirv[];
extern const vkdnn::ShaderBinary convolutionFirstFwdSpirv[];
extern const vkdnn::ShaderBinary padLocalRegisterSpirv[];
extern const vkdnn::ShaderBinary padLocalRegisterVec2Spirv[];
extern const vkdnn::ShaderBinary padLocalSpirv[];
extern const vkdnn::ShaderBinary convolutionDirectTiledSpirv[];
extern const vkdnn::ShaderBinary convolutionDwRowReduceSpirv[];
extern const vkdnn::ShaderBinary convolutionDwRowAlignedSpirv[];
extern const vkdnn::ShaderBinary convolutionDxSplitChannelsSpirv[];
extern const vkdnn::ShaderBinary convolutionWinogradSpirv[];
extern const vkdnn::ShaderBinary convolutionFwdLocalSpirv[];
extern const vkdnn::ShaderBinary convolutionDxLocalSpirv[];
extern const vkdnn::ShaderBinary convolutionDxF43WeightsSpirv[];
extern const vkdnn::ShaderBinary convolutionDxF43Spirv[];
extern const vkdnn::ShaderBinary convolutionPrecompSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideDirectWideSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideSlimSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideRgbPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStridePackedMergeSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideChannelVectorSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideVectorPartialSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideTapMergeSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStrideTransposeMergeSpirv[];
extern const vkdnn::ShaderBinary convolutionStrideForwardPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionStrideForwardBlockSpirv[];
extern const vkdnn::ShaderBinary convolutionStrideForwardPackedSpirv[];
extern const vkdnn::ShaderBinary convolutionDxCropRgbSpirv[];
extern const vkdnn::ShaderBinary convolutionCropRgbSpirv[];
extern const vkdnn::ShaderBinary convolutionStrideForwardRgbSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStrideOrderedPhaseSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStrideCompactPhaseSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStridePackedPhaseSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStride2GroupedSpirv[];
extern const vkdnn::ShaderBinary convolutionDxPatchFoldSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStride2PackedSpirv[];
extern const vkdnn::ShaderBinary convolutionDwPlaneTileSpirv[];
extern const vkdnn::ShaderBinary convolutionDwGroupPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionPatchSmallSpirv[];
extern const vkdnn::ShaderBinary convolutionDwPatchSmallSpirv[];
extern const vkdnn::ShaderBinary convolutionSpatialPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStrideRgbSpirv[];
extern const vkdnn::ShaderBinary convolutionDwProductSpirv[];
extern const vkdnn::ShaderBinary convolutionDwFoldSpirv[];
extern const vkdnn::ShaderBinary convolutionDwComponentBlockSpirv[];
extern const vkdnn::ShaderBinary convolutionDxRgbWindowSpirv[];
extern const vkdnn::ShaderBinary convolutionDwRgbWindowSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStrideWeightPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionImplicitBackwardSpirv[];
extern const vkdnn::ShaderBinary convolutionDwWinogradFusedSpirv[];
extern const vkdnn::ShaderBinary convolutionDwWinogradFusedPairedSpirv[];
extern const vkdnn::ShaderBinary convolutionPointPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionPointBatchSpirv[];
extern const vkdnn::ShaderBinary convolutionPointWideSpirv[];
extern const vkdnn::ShaderBinary convolutionPointBatchFilterSpirv[];
extern const vkdnn::ShaderBinary convolutionDwFusedSpirv[];
extern const vkdnn::ShaderBinary convolutionDwPairedSpirv[];
extern const vkdnn::ShaderBinary convolutionFftSpirv[];

struct PointBatchParams
{
    uint32_t area, channels, outputs, batches, transposeWeights, srcOffset, weightOffset, dstOffset;
    float alpha, beta;
};
