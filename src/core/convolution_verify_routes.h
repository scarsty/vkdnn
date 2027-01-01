#pragma once
#include "convolution_routes.h"
namespace vkdnn
{
struct ConvolutionVerificationPolicy
{
    uint32_t transformAlgorithm, directAlgorithm;
    bool winogradBackward, skipTransform, keepThinForward, recheckTransform, groupedFilter;
    bool directRoute, gather, nvidiaPanel;
    bool recheckDirect(uint32_t winner) const;
};
ConvolutionVerificationPolicy planConvolutionVerification(const ConvolutionRoutes& tuning, bool fastFind);
}    //namespace vkdnn
