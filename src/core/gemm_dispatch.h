#pragma once
#include "context_internal.h"
#include "gemm_routes_common.h"
#include <optional>

vkdnnError_t shortLinearGrid(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t* buffers, ConvolutionParams p, bool bias);
vkdnnError_t tryVendorPanelGemmRoutes(
    vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t a, vkdnn::vkdnnMemory_t b, vkdnn::vkdnnMemory_t c,
    const GemmParams& params, const vkdnn::GemmRoutePolicy& policy);
vkdnnError_t tryNvidiaSpecialGemmRoutes(
    vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t a, vkdnn::vkdnnMemory_t b, vkdnn::vkdnnMemory_t c,
    const GemmParams& params, const vkdnn::GemmRoutePolicy& policy);
std::optional<vkdnnError_t> tryNvidiaPackedGemm(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t a, vkdnn::vkdnnMemory_t b, vkdnn::vkdnnMemory_t c, const GemmParams& params);
extern const vkdnn::ShaderBinary gemmSpirv[];
extern const vkdnn::ShaderBinary gemmTnRegisterTileSpirv[];
extern const vkdnn::ShaderBinary gemmTnSquarePanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnDirectSpirv[];
extern const vkdnn::ShaderBinary gemmNnReuseSpirv[];
extern const vkdnn::ShaderBinary gemmNnPackedSpirv[];
extern const vkdnn::ShaderBinary gemmNnTailSpirv[];
extern const vkdnn::ShaderBinary gemmNnK16Spirv[];
extern const vkdnn::ShaderBinary gemmNnPlainSpirv[];
extern const vkdnn::ShaderBinary gemmNnVectorPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnSquarePanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnRowPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnShortRowPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnShortRowAddressSpirv[];
extern const vkdnn::ShaderBinary gemmNnColumnPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNnTallColumnPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNtShallowPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNtWidePanelSpirv[];
extern const vkdnn::ShaderBinary gemmNtSquarePanelSpirv[];
extern const vkdnn::ShaderBinary gemmNtColumnPanelSpirv[];
extern const vkdnn::ShaderBinary gemmNtCompactPanelSpirv[];
extern const vkdnn::ShaderBinary gemmTnSpirv[];
extern const vkdnn::ShaderBinary gemmBatchSpirv[];
extern const vkdnn::ShaderBinary gemmBatchTailSpirv[];
extern const vkdnn::ShaderBinary gemmSplitTallSpirv[];
extern const vkdnn::ShaderBinary gemmSplitTallTnSpirv[];
extern const vkdnn::ShaderBinary gemmSplitTallVectorSpirv[];
extern const vkdnn::ShaderBinary gemmSplitTallTailSpirv[];
extern const vkdnn::ShaderBinary gemmSplitWideSpirv[];
extern const vkdnn::ShaderBinary gemmSplitCompactSpirv[];
extern const vkdnn::ShaderBinary gemmSplitPanelSpirv[];
extern const vkdnn::ShaderBinary gemmVectorCompactSpirv[];
extern const vkdnn::ShaderBinary gemmVectorPanelSpirv[];
extern const vkdnn::ShaderBinary gemmSplitRectSpirv[];
extern const vkdnn::ShaderBinary gemmSplitSmallSpirv[];
extern const vkdnn::ShaderBinary gemmSplitNnSpirv[];
extern const vkdnn::ShaderBinary gemmSplitSpirv[];
extern const vkdnn::ShaderBinary linearVector[];
extern const vkdnn::ShaderBinary linearPanelCode[];
extern const vkdnn::ShaderBinary ntDoubleBuffer[];
vkdnnError_t splitTn(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t a, vkdnn::vkdnnMemory_t b, vkdnn::vkdnnMemory_t c, const GemmParams& params, uint32_t tiles, uint32_t parts, bool& dispatched, bool wide = false);
std::optional<vkdnnError_t> tryAmdTnPanels(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t a, vkdnn::vkdnnMemory_t b, vkdnn::vkdnnMemory_t c, const GemmParams& params);
std::optional<vkdnnError_t> tryAmdNtSquare(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t* io, const GemmParams& params);
std::optional<vkdnnError_t> tryAmdNtColumnPanels(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t* io, const GemmParams& params, uint32_t columns);
std::optional<vkdnnError_t> tryAmdBatchStrip(vkdnn::ContextHandle context, vkdnn::vkdnnMemory_t* buffers, const GemmParams& params);
namespace vkdnn
{
std::optional<vkdnnError_t> tryNvidiaDefaultPanels(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint32_t groupsM, uint32_t groupsN, bool preferColumn);
std::optional<vkdnnError_t> tryNvidiaTnStrips(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params);
std::optional<vkdnnError_t> tryNvidiaThinReduction(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint32_t thinAxis, uint64_t outputCount);
uint32_t batchPanelRoute(const GemmParams&, bool, bool);
vkdnnError_t splitNarrowGemm(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&);
extern const ShaderBinary scalarPanel[];
vkdnnError_t gemmDefault(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&);
uint32_t gemmBatchTailRoute(uint32_t, uint32_t);
}    //namespace vkdnn
