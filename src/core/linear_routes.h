#pragma once
#include "context_internal.h"
namespace vkdnn
{
struct ShortLinearPlan
{
    uint32_t panelParts = 0, parts = 0, tiles = 0, variant = 0, fixedDepth = 0;
};
enum class LinearPanelKind
{
    Rows96,
    Sequence,
    DoubleBuffer,
    Address,
    Vector
};
struct LinearPanelPlan
{
    LinearPanelKind kind = LinearPanelKind::Vector;
    uint32_t columns = 0, addressMode = 0, tile = 0, variantMask = 0;
    bool split = false, preferAlternative = false;
    GemmAlgorithm alternative = GemmAlgorithm::LinearPrefetch;
};
struct LinearRoutes
{
    bool biasVector = false, shortGrid = false, rows96 = false, panel = false;
    bool shortBatch = false, narrowRows = false, narrowSplit = false;
    bool featureTail = false, wideTail = false, shortTail = false;
    uint32_t fallback = LINEAR_ROUTE_PADDED;
};
ShortLinearPlan planShortLinear(ContextHandle context, const ConvolutionParams& p, bool bias);
LinearPanelPlan planLinearPanel(ContextHandle context, const ConvolutionParams& p, bool rows96, bool addresses);
LinearRoutes classifyLinearRoutes(ContextHandle context, const SpatialParams& p);
}    //namespace vkdnn
