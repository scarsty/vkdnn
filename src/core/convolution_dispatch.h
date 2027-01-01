#pragma once
#include "context_internal.h"
#include "convolution_candidates.h"
#include <optional>
extern thread_local bool forcePhaseForward;
extern thread_local uint64_t phaseDispatches;
uint32_t pointDirection(uint32_t operation, uint32_t forward, uint32_t inputGradient);
bool flatSpatialTile(const ConvolutionParams& p);
vkdnnError_t wideImage(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, bool query, bool packImages = false);
bool amdValidWinograd(const ConvolutionParams& p);
vkdnnError_t tileTransform(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, ConvolutionParams p);
uint32_t phasePairChannels(const ConvolutionParams& p);
uint32_t wideRowThreads(const ConvolutionParams& p, const VkPhysicalDeviceLimits& limits);
vkdnnError_t convolutionPaddedPanel(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& p, bool fold = false);
vkdnnError_t convolutionPatchPanel(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, bool wideTile = false, bool fold = false);
vkdnnError_t convolutionPointMatrix(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params);
vkdnnError_t narrowConvolution(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, bool query);
vkdnnError_t denseConvolutionProduct(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& p);
extern const vkdnn::ShaderBinary gemmNnRegisterTileSpirv[];
extern const vkdnn::ShaderBinary gemmNtRegisterTileSpirv[];
extern const vkdnn::ShaderBinary convolutionStride2ProtoSpirv[];
extern const vkdnn::ShaderBinary convolutionStride2DenseSpirv[];
extern const vkdnn::ShaderBinary convolutionStride2DenseShortSpirv[];
extern const vkdnn::ShaderBinary convolutionStride2WinogradSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStride2PhaseWideSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStride2PhaseLongSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStride2DepthwiseSpirv[];
extern const vkdnn::ShaderBinary convolutionDwDepthwise3Spirv[];
extern const vkdnn::ShaderBinary convolutionDwHorizontalStripSpirv[];
extern const vkdnn::ShaderBinary convolutionDwSlidingRowsSpirv[];
extern const vkdnn::ShaderBinary convolutionDwWaveRowsSpirv[];
extern const vkdnn::ShaderBinary convolutionDwWaveRowsWideSpirv[];
extern const vkdnn::ShaderBinary convolutionDwStripeSpirv[];
extern const vkdnn::ShaderBinary convolutionStrideBandSpirv[];
extern const vkdnn::ShaderBinary convolutionForwardGroup4Spirv[];
extern const vkdnn::ShaderBinary convolutionDxWideWindowSpirv[];
extern const vkdnn::ShaderBinary convolutionForwardWindowSpirv[];
extern const vkdnn::ShaderBinary convolutionDxNarrowPairSpirv[];
extern const vkdnn::ShaderBinary convolutionDxPhaseQuadSpirv[];
extern const vkdnn::ShaderBinary convolutionDxPhasePairSpirv[];
extern const vkdnn::ShaderBinary convolutionShallowPairSpirv[];
extern const vkdnn::ShaderBinary convolutionBatchPairSpirv[];
extern const vkdnn::ShaderBinary convolutionHorizontalVectorSpirv[];
extern const vkdnn::ShaderBinary convolutionNarrowWinogradSpirv[];
extern const vkdnn::ShaderBinary convolutionSlidingRowsSpirv[];
extern const vkdnn::ShaderBinary convolutionGroupPatchSpirv[];
extern const vkdnn::ShaderBinary convolutionGroupPairSpirv[];
extern const vkdnn::ShaderBinary convolutionShallowPatchSpirv[];
extern const vkdnn::ShaderBinary convolutionHorizontalRowSpirv[];
extern const vkdnn::ShaderBinary convolutionDxStride2PhaseSpirv[];
extern const vkdnn::ShaderBinary convolutionPatchPanelSpirv[];
extern const vkdnn::ShaderBinary convolutionPointDwSubgroupSpirv[];
extern const vkdnn::ShaderBinary convolutionPointDxTransposeSpirv[];
extern const vkdnn::ShaderBinary convolutionScalarSpirv[];
vkdnnError_t tryAmdSpecialConvolutionRoutes(
    vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y,
    const ConvolutionParams& params, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags);
vkdnnError_t tryNvidiaSpecialConvolutionRoutes(
    vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y,
    const ConvolutionParams& params, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags);
vkdnnError_t tryCommonDepthwiseRoutes(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags);
std::optional<vkdnnError_t> tryAmdSpatialRoutes(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags, bool narrowPlane);
std::optional<vkdnnError_t> tryAmdStrideRoutes(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t x, vkdnn::vkdnnMemory_t w, vkdnn::vkdnnMemory_t y, const ConvolutionParams& params, const vkdnn::ConvolutionRoutes& routes, const vkdnn::ConvolutionRouteFlags& routeFlags);
