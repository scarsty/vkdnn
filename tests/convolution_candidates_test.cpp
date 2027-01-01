#include "convolution_candidates.h"
#include "convolution_verify_routes.h"
#include <cstdio>

int main()
{
    using namespace vkdnn;
    for (auto vendor : { DeviceVendor::Nvidia, DeviceVendor::Amd, DeviceVendor::Unknown })
    {
        for (bool fast : { false, true })
        {
            for (auto op : { ConvolutionOperation::Forward, ConvolutionOperation::BackwardData, ConvolutionOperation::BackwardFilter })
            {
                for (uint32_t width : { 47u, 48u, 49u })
                {
                    ConvolutionParams p{};
                    p.op = uint32_t(op);
                    p.mode = VKDNN_CROSS_CORRELATION;
                    p.n = p.k = p.oh = 32;
                    p.c = p.fc = 16;
                    p.h = 64;
                    p.w = width;
                    p.ow = (width + 1) / 2;
                    p.kh = p.kw = 11;
                    p.sh = p.sw = 2;
                    p.ph = p.pw = 5;
                    p.dh = p.dw = p.groups = 1;
                    p.alpha = 1;
                    p.count = op == ConvolutionOperation::BackwardFilter ? p.k * p.fc * p.kh * p.kw : op == ConvolutionOperation::BackwardData ? p.n * p.c * p.h * p.w :
                                                                                                                                                 p.n * p.k * p.oh * p.ow;
                    VkPhysicalDeviceLimits limits{};
                    const auto plan = planConvolutionVerification({ p, limits, true, vendor }, fast);
                    const auto expected = vendor == DeviceVendor::Amd && op != ConvolutionOperation::Forward ? CONV_ALGO_GATHER : CONV_ALGO_DIRECT;
                    if (plan.directAlgorithm != expected)
                    {
                        std::fprintf(stderr, "Find mapping mismatch vendor=%u op=%u fast=%d width=%u\n", unsigned(vendor), p.op, fast, width);
                        return 1;
                    }
                }
            }
            for (uint32_t channels : { 32u, 33u })
            {
                for (uint32_t outputs : { 32u, 33u })
                {
                    for (uint32_t width : { 31u, 32u, 33u })
                    {
                        ConvolutionParams p{};
                        p.op = uint32_t(ConvolutionOperation::BackwardFilter);
                        p.groups = 2;
                        p.mode = VKDNN_CROSS_CORRELATION;
                        p.n = 64;
                        p.fc = channels;
                        p.c = channels * p.groups;
                        p.k = outputs * p.groups;
                        p.count = p.fc * p.k;
                        p.alpha = 1;
                        p.h = p.oh = p.kh = p.kw = p.sh = p.sw = p.dh = p.dw = 1;
                        p.w = p.ow = width;
                        const auto candidates = makeConvolutionCandidates(p, { vendor, false, false, false, false }, false, fast);
                        std::vector<uint32_t> expected{ CONV_ALGO_DIRECT, CONV_ALGO_DW_SPLIT8, CONV_ALGO_DW_SPLIT32, CONV_ALGO_DW_SPLIT64 };
                        if (vendor == DeviceVendor::Nvidia)
                        {
                            if (channels == 32 && outputs == 32 && width == 32)
                            {
                                expected.push_back(CONV_ALGO_POINT_DW_SUBGROUP);
                            }
                            expected.push_back(CONV_ALGO_POINT_BATCH_FILTER);
                        }
                        if (candidates != expected)
                        {
                            std::fprintf(stderr, "Grouped point dW order mismatch vendor=%u fast=%d channels=%u outputs=%u width=%u\n", unsigned(vendor), fast, channels, outputs, width);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}
