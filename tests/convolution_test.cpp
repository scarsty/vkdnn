#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define REQUIRE(x) \
    do \
    { \
        if (!(x)) \
        { \
            std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); \
            std::exit(1); \
        } \
    } while (0)
#define OK(x) REQUIRE((x) == VKDNN_STATUS_SUCCESS)
#define RT(x) REQUIRE((x) == vkdnnSuccess)
int main()
{
    int devices = 0;
    auto status = vkGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && !devices)) { return 77; }
    RT(status);
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    vkdnnHandle_t handle;
    vkdnnTensorDescriptor_t xd, yd;
    vkdnnFilterDescriptor_t fd;
    vkdnnConvolutionDescriptor_t cd;
    OK(vkdnnCreate(&handle));
    OK(vkdnnCreateTensorDescriptor(&xd));
    OK(vkdnnCreateTensorDescriptor(&yd));
    OK(vkdnnCreateFilterDescriptor(&fd));
    OK(vkdnnCreateConvolutionDescriptor(&cd));
    int on = -1, oc = -1, oh = -1, ow = -1;
    REQUIRE(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(on == -1 && oc == -1 && oh == -1 && ow == -1);
    // Compare clipped tiles and channel padding against integer-valued CPU sums.
    // Each direction reads the same original tensors. Nonzero beta also checks
    // input sites skipped by the pointwise downsampling lattice.
    auto checkTiles = [&](int c, int k, int h, int w, int r, int s, int stride, int padH, int padW, int groups = 1, int dilation = 1, int strideW = 0, int dilationW = 0, float beta = -0.25f, float alpha = 0.5f)
    {
        const int n = 2;
        if (!dilationW) { dilationW = dilation; }
        if (!strideW)
        {
            strideW = stride;
        }
        REQUIRE(c % groups == 0 && k % groups == 0);
        const int width = c / groups;
        const int oh = (h + 2 * padH - (r - 1) * dilation - 1) / stride + 1, ow = (w + 2 * padW - (s - 1) * dilationW - 1) / strideW + 1;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, k, oh, ow));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, width, r, s));
        OK(vkdnnSetConvolution2dDescriptor(cd, padH, padW, stride, strideW, dilation, dilationW, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        OK(vkdnnSetConvolutionGroupCount(cd, groups));
        std::vector<float> input(n * c * h * w), filter(k * width * r * s), grad(n * k * oh * ow);
        auto upload = [](std::vector<float>& values)
        {
            for (size_t i = 0; i < values.size(); ++i) { values[i] = float(int((i * 7 + i / 13) % 11) - 5); }
            void* device = nullptr;
            RT(vkMalloc(&device, values.size() * sizeof(float)));
            RT(vkMemcpy(device, values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice));
            return device;
        };
        void* x = upload(input);
        void* weights = upload(filter);
        void* dy = upload(grad);
        std::vector<float> dx(input.size()), dw(filter.size()), out(grad.size());
        for (int b = 0; b < n; ++b)
        {
            for (int ch = 0; ch < k; ++ch)
            {
                for (int y = 0; y < oh; ++y)
                {
                    for (int z = 0; z < ow; ++z)
                    {
                        int dest = ((b * k + ch) * oh + y) * ow + z;
                        for (int i = 0; i < r; ++i)
                        {
                            for (int j = 0; j < s; ++j)
                            {
                                int row = y * stride + i * dilation - padH, col = z * strideW + j * dilationW - padW;
                                if (row < 0 || row >= h || col < 0 || col >= w) { continue; }
                                for (int d = 0; d < width; ++d)
                                {
                                    int a = ((b * c + ch / (k / groups) * width + d) * h + row) * w + col;
                                    int f = ((ch * width + d) * r + i) * s + j;
                                    out[dest] += input[a] * filter[f];
                                    dx[a] += filter[f] * grad[dest];
                                    dw[f] += input[a] * grad[dest];
                                }
                            }
                        }
                    }
                }
            }
        }
        auto compare = [&](void* result, const std::vector<float>& expected, bool transformed = false)
        {
            std::vector<float> host(expected.size());
            RT(vkMemcpy(host.data(), result, host.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
            for (size_t i = 0; i < host.size(); ++i)
            {
                const float target = alpha * expected[i] + beta * 2;
                if (transformed)
                {
                    if (!(std::abs(host[i] - target) <= 0.001f + 0.001f * std::abs(target))) { std::fprintf(stderr, "Winograd c=%d k=%d input=%dx%d size=%zu index=%zu got=%.9g expected=%.9g\n", c, k, h, w, host.size(), i, host[i], target); }
                    REQUIRE(std::abs(host[i] - target) <= 0.001f + 0.001f * std::abs(target));
                }
                else
                {
                    if (host[i] != target) { std::fprintf(stderr, "c=%d k=%d input=%dx%d kernel=%dx%d size=%zu index=%zu got=%g expected=%g\n", c, k, h, w, r, s, host.size(), i, host[i], target); }
                    REQUIRE(host[i] == target);
                }
            }
            RT(vkFree(result));
        };
        auto destination = [](size_t size)
        {
            std::vector<float> ones(size, 2);
            void* ptr = nullptr;
            RT(vkMalloc(&ptr, size * sizeof(float)));
            RT(vkMemcpy(ptr, ones.data(), size * sizeof(float), vkdnnMemcpyHostToDevice));
            return ptr;
        };
        void* result = destination(out.size());
        OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, result));
        compare(result, out);
        if (prop.vendorId == 0x1002 && groups == 1 && c >= 64 && k >= 64 && (c % 4 || k % 4)
            && r == 1 && s == 1 && stride == 1 && strideW == 1 && padH == 0 && padW == 0)
        {
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, result));
            compare(result, out);
        }
        if (prop.vendorId == 0x1002 && groups == 1 && c >= 16 && k % 32 && r == 3 && s == 3
            && stride == 2 && strideW == 2 && padH == 1 && padW == 1 && dilation == 1 && dilationW == 1)
        {
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, result));
            compare(result, out);
        }
        // With an odd channel count the last real weight can also be prefetched
        // for a masked lane. The left tap must not contaminate the padded pixel.
        if (groups == 1 && c >= 32 && c % 2 && k >= 40 && r == 3 && s == 3 && stride == 2 && strideW == 2
            && padH == 1 && padW == 1 && dilation == 1 && dilationW == 1 && oh * ow >= 256 && ow > 1)
        {
            const size_t tap = (c - 1) * 9 + 3;
            const float invalid = NAN;
            auto* dst = static_cast<float*>(weights) + tap;
            RT(vkMemcpy(dst, &invalid, sizeof(float), vkdnnMemcpyHostToDevice));
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, result));
            float pair[2];
            RT(vkMemcpy(pair, result, sizeof(pair), vkdnnMemcpyDeviceToHost));
            REQUIRE(pair[0] == alpha * out[0] + beta * 2 && std::isnan(pair[1]));
            RT(vkFree(result));
            RT(vkMemcpy(dst, filter.data() + tap, sizeof(float), vkdnnMemcpyHostToDevice));
        }
        if (c <= 3 && groups == 1 && r == 5 && s == 5 && stride == 2 && strideW == 2 && padH == 2 && padW == 2 && dilation == 1 && dilationW == 1 && h % 16 == 0 && w % 32 == 0)
        {
            size_t bytes = 1;
            OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, &bytes));
            REQUIRE(bytes == 0);
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, nullptr, 0, &beta, yd, result));
            compare(result, out, true);
            // A NaN in the neighboring window must not contaminate the first pixel of the tile.
            if (c == 1)
            {
                float invalid = NAN;
                RT(vkMemcpy(static_cast<float*>(x) + 4, &invalid, sizeof(float), vkdnnMemcpyHostToDevice));
                result = destination(out.size());
                OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, nullptr, 0, &beta, yd, result));
                float pair[2];
                RT(vkMemcpy(pair, result, sizeof(pair), vkdnnMemcpyDeviceToHost));
                REQUIRE(pair[0] == alpha * out[0] + beta * 2 && std::isnan(pair[1]));
                RT(vkFree(result));
                RT(vkMemcpy(static_cast<float*>(x) + 4, input.data() + 4, sizeof(float), vkdnnMemcpyHostToDevice));
            }
        }
        result = destination(dx.size());
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights, yd, dy, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, result));
        compare(result, dx);
        if (prop.vendorId == 0x1002 && groups == 1 && c >= 96 && k >= 64 && r == 3 && s == 3
            && std::min(h, w) == 3 && std::max(h, w) >= 96 && stride == 1 && strideW == 1
            && dilation == 1 && dilationW == 1 && padH == 1 && padW == 1)
        {
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, yd, result));
            compare(result, out, true);
        }
        // Check group-local weights, nonzero beta and both channel tails.
        if ((groups > 1 || (c >= 32 && k >= 32 && h % 8 == 0 && w % 16 == 0)) && groups <= 16 && width >= 16 && k / groups >= 16 && r == 3 && s == 3 && stride == 1 && strideW == 1 && dilation == 1 && dilationW == 1 && padH == 1 && padW == 1 && h >= 16 && w >= 16)
        {
            result = destination(out.size());
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, yd, result));
            compare(result, out, true);
            result = destination(dx.size());
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights, yd, dy, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, result));
            compare(result, dx, true);
        }
        if (groups == 1 && r == 3 && s == 3 && stride == 1 && padH == 1 && padW == 1 && k >= 64 && ((c >= 4 && c <= 16 && h >= 16 && w >= 16 && strideW == 1 && dilation == 1 && dilationW == 1) || (c >= 32 && std::min(h, w) >= 8 && h * w >= 256) || (c >= 16 && std::min(h, w) >= 3 && h * w >= 96 && dilation == 1 && dilationW == 1 && strideW == 1)))
        {
            result = destination(dx.size());
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights, yd, dy, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, result));
            compare(result, dx, true);
        }
        result = destination(dw.size());
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x, yd, dy, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, result));
        compare(result, dw);
        if ((groups > 1 || (std::min(h, w) >= 4 && std::min(h, w) < 16)) && width >= 32 && k / groups >= 32 && r == 3 && s == 3 && stride == 1 && padH == 1 && padW == 1 && (n * h * w >= 4096 || (groups == 1 && dilation == 1 && dilationW == 1 && strideW == 1 && n * h * w >= 256)))
        {
            result = destination(dw.size());
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x, yd, dy, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, fd, result));
            compare(result, dw, true);
        }
        // The deterministic filter algorithm uses a separate tap-major reduction.
        if (groups == 1 && r == s && stride == 2 && (r == 1 || r == 3) && c % 32 == 0 && k % 64 == 0)
        {
            result = destination(dw.size());
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x, yd, dy, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1, nullptr, 0, &beta, fd, result));
            compare(result, dw);
        }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(dy));
    };
    // Complete spatial tiles with partial input and output channel tiles.
    REQUIRE(vkdnnSetConvolutionForwardTuning(handle, 2) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnSetConvolutionForwardTuning(handle, 0));
    // Channel tails with complete vectors, partial tiles and a scalar fallback.
    checkTiles(73, 91, 19, 24, 1, 1, 1, 0, 0);
    checkTiles(149, 105, 18, 22, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0.f);
    checkTiles(73, 91, 19, 23, 1, 1, 1, 0, 0);
    checkTiles(73, 101, 24, 32, 3, 3, 1, 1, 1);
    checkTiles(98, 102, 24, 32, 3, 3, 1, 1, 1, 2);
    checkTiles(24, 40, 16, 32, 3, 3, 1, 1, 1);
    // Dense stride-two patch folds: aligned GEMM, channel tails, clipped
    // borders, direct projection with a short final K block and RGB input.
    checkTiles(64, 64, 11, 15, 5, 5, 2, 0, 0);
    // AMD dX mapping neighbors for the large stride-two 30440 geometry.
    checkTiles(16, 32, 64, 47, 11, 11, 2, 5, 5);
    checkTiles(16, 32, 64, 48, 11, 11, 2, 5, 5);
    checkTiles(16, 32, 64, 49, 11, 11, 2, 5, 5);
    checkTiles(64, 64, 11, 13, 3, 3, 2, 0, 0, 1, 1, 0, 0, 0.f);
    checkTiles(17, 35, 23, 25, 5, 5, 2, 2, 2);
    // Rectangular folds shift the lattice independently on odd-padded axes.
    checkTiles(14, 37, 25, 26, 1, 3, 2, 0, 1);
    checkTiles(8, 16, 16, 18, 7, 3, 2, 3, 1);
    checkTiles(19, 35, 23, 24, 4, 5, 2, 1, 2);
    checkTiles(8, 16, 13, 14, 2, 3, 2, 0, 0);
    checkTiles(32, 68, 27, 25, 3, 3, 2, 0, 0);
    checkTiles(3, 43, 21, 29, 5, 5, 2, 2, 2);
    checkTiles(15, 40, 19, 23, 5, 5, 2, 1, 1);
    // Mixed strides exercise both fold orientations, partial channel tiles and groups.
    checkTiles(13, 17, 19, 15, 10, 2, 2, 4, 0, 1, 1, 1, 0, 0.f, 1.f);
    checkTiles(18, 22, 16, 17, 3, 7, 1, 1, 3, 2, 1, 2, 0, 0.f, 1.f);
    // Large stride-two dX covers partial tiles, uneven channel panels and asymmetric padding.
    checkTiles(17, 9, 21, 25, 7, 5, 2, 0, 1, 1, 1, 0, 0, 0.f, 1.f);
    checkTiles(7, 21, 18, 19, 6, 6, 2, 2, 2, 1, 1, 0, 0, 0.f, 1.f);
    checkTiles(34, 38, 12, 13, 5, 3, 1, 0, 0, 2, 1, 0, 0, 0.f, 1.f);
    checkTiles(17, 9, 19, 23, 11, 11, 2, 5, 5, 1, 1, 0, 0, 0.f, 1.f);
    checkTiles(14, 18, 17, 21, 8, 10, 2, 0, 4, 2, 1, 0, 0, 0.f, 1.f);
    checkTiles(8, 7, 12, 15, 12, 12, 2, 6, 3, 1, 1, 0, 0, 0.f, 1.f);
    checkTiles(67, 73, 11, 15, 5, 5, 2, 0, 0);
    checkTiles(96, 80, 12, 9, 5, 5, 2, 2, 2, 1, 1, 0, 0, 0.f);
    checkTiles(64, 80, 12, 16, 3, 3, 2, 0, 0);
    checkTiles(24, 34, 15, 19, 5, 5, 2, 2, 2, 2);
    checkTiles(15, 24, 11, 17, 3, 3, 2, 0, 0, 3);
    checkTiles(3, 19, 32, 64, 5, 5, 2, 2, 2, 1, 1, 0, 0, 0.f);
    OK(vkdnnSetConvolutionForwardTuning(handle, 1));
    checkTiles(1, 67, 1, 809, 1, 10, 1, 0, 0, 1, 1, 5);
    checkTiles(3, 35, 1, 1051, 1, 7, 1, 0, 3, 1, 1, 8);
    checkTiles(8, 17, 31, 29, 4, 5, 3, 0, 1, 1, 1, 5);
    checkTiles(16, 36, 31, 37, 3, 3, 2, 1, 1, 4, 1, 3);
    checkTiles(16, 39, 27, 35, 5, 5, 4, 2, 2, 1, 1, 1);
    checkTiles(14, 26, 27, 35, 3, 5, 3, 1, 0, 2, 1, 2);
    checkTiles(4, 17, 17, 16, 3, 16, 3, 1, 0, 1, 1, 1);
    // Short filter reductions and the adjacent packed route.
    checkTiles(7, 16, 51, 73, 4, 3, 6, 0, 1, 1, 1, 7);
    checkTiles(19, 17, 49, 47, 3, 3, 5, 1, 0, 1, 1, 4);
    checkTiles(67, 37, 16, 32, 3, 3, 2, 1, 1);
    checkTiles(96, 51, 32, 24, 3, 3, 2, 1, 1);
    // Asymmetric strides, dilated borders and tails in the reduction and output.
    checkTiles(23, 59, 16, 19, 3, 5, 1, 1, 2, 1, 1, 2);
    checkTiles(37, 41, 19, 23, 5, 3, 2, 2, 1, 1, 1, 1);
    // Vertical filtering across row boundaries and partial reduction/output tiles.
    checkTiles(21, 73, 43, 39, 7, 1, 1, 3, 0);
    checkTiles(16, 48, 32, 36, 7, 1, 1, 3, 0, 1, 1, 0, 0, 0.f);
    checkTiles(33, 51, 17, 29, 7, 1, 1, 3, 0);
    checkTiles(11, 13, 11, 15, 1, 7, 1, 0, 3);
    // Odd spatial tails in the flat transform and incomplete group tiles.
    checkTiles(7, 73, 25, 33, 3, 3, 1, 1, 1);
    checkTiles(16, 71, 19, 35, 3, 3, 1, 1, 1);
    // A thin image with multiple channel slices, and partial tiles across three groups.
    checkTiles(23, 69, 21, 27, 3, 3, 1, 3, 4, 1, 3, 1, 4);
    checkTiles(29, 71, 3, 57, 3, 3, 1, 1, 1);
    checkTiles(64, 256, 9, 17, 1, 1, 1, 0, 0);
    checkTiles(81, 73, 83, 79, 1, 1, 2, 0, 0, 1, 1, 2, 1, 0.f);
    // Extended Winograd input gradients exercise the extra channels and multiple groups.
    checkTiles(33, 65, 32, 64, 3, 3, 1, 1, 1);
    checkTiles(70, 68, 43, 49, 3, 3, 1, 1, 1, 2, 1, 0, 0, 0.f);
    checkTiles(71, 65, 45, 47, 3, 3, 1, 1, 1);
    checkTiles(96, 71, 3, 127, 3, 3, 1, 1, 1);
    checkTiles(99, 81, 129, 3, 3, 3, 1, 1, 1);
    checkTiles(35, 137, 3, 53, 3, 3, 1, 1, 1);
    checkTiles(111, 105, 17, 21, 3, 3, 1, 1, 1, 3);
    checkTiles(38, 46, 23, 37, 3, 3, 1, 1, 1, 2);
    checkTiles(35, 51, 24, 32, 3, 3, 1, 1, 1);
    checkTiles(41, 47, 13, 17, 3, 3, 1, 4, 4, 1, 4);
    checkTiles(17, 53, 17, 13, 3, 5, 2, 3, 4, 1, 3, 1, 2);
    // Exercise local channel padding, independent batch pitches, and
    // both the aligned and scalar partial filter reductions.
    // Group-local tails and aggregate channel counts beyond the dense panel limits.
    checkTiles(12, 76, 22, 20, 1, 1, 1, 0, 0);
    checkTiles(7, 81, 41, 43, 3, 3, 2, 1, 1);
    checkTiles(45, 9, 32, 40, 3, 3, 2, 1, 1);
    checkTiles(1, 13, 32, 32, 5, 5, 2, 2, 2);
    checkTiles(2, 19, 16, 64, 5, 5, 2, 2, 2);
    checkTiles(3, 25, 32, 64, 5, 5, 2, 2, 2);
    // RGB patches with an incomplete final group of eight filters and nonzero beta.
    checkTiles(3, 27, 24, 64, 5, 5, 1, 2, 2);
    checkTiles(3, 19, 32, 128, 3, 3, 2, 1, 1);
    checkTiles(64, 64, 11, 20, 3, 3, 1, 1, 1, 8);
    checkTiles(64, 71, 7, 63, 3, 3, 1, 1, 1);
    checkTiles(35, 37, 5, 413, 3, 3, 1, 1, 1);
    checkTiles(32, 35, 257, 8, 3, 3, 1, 1, 1);
    checkTiles(17, 29, 9, 17, 3, 3, 1, 1, 1);
    checkTiles(7, 37, 19, 27, 1, 1, 1, 0, 0);
    checkTiles(39, 5, 11, 23, 1, 1, 1, 0, 0);
    checkTiles(12, 36, 31, 29, 3, 3, 1, 1, 1, 6);
    checkTiles(138, 156, 8, 15, 3, 3, 1, 1, 1, 2);
    checkTiles(32, 32, 13, 15, 3, 3, 1, 1, 1, 4);
    checkTiles(1040, 1008, 8, 9, 3, 3, 1, 1, 1, 16);
    checkTiles(496, 1040, 9, 8, 3, 3, 1, 1, 1, 16);
    checkTiles(48, 516, 8, 11, 3, 3, 1, 1, 1, 12);
    checkTiles(160, 64, 9, 13, 3, 3, 1, 1, 1, 2);
    checkTiles(8, 12, 15, 21, 3, 3, 2, 1, 1, 2);
    checkTiles(39, 77, 11, 27, 3, 3, 1, 1, 1);
    checkTiles(66, 70, 43, 49, 3, 3, 1, 1, 1, 2);
    checkTiles(32, 40, 14, 17, 3, 3, 1, 1, 1, 2);
    checkTiles(19, 27, 7, 13, 1, 1, 1, 0, 0);
    checkTiles(16, 20, 95, 91, 1, 1, 1, 0, 0);
    checkTiles(24, 16, 17, 19, 3, 3, 1, 1, 1, 2);
    checkTiles(19, 23, 15, 17, 1, 1, 1, 0, 0);
    checkTiles(39, 15, 23, 25, 3, 3, 2, 1, 1, 3);
    checkTiles(18, 18, 21, 26, 3, 3, 2, 1, 1, 18);
    checkTiles(11, 11, 24, 17, 3, 3, 2, 1, 1, 11);
    checkTiles(13, 13, 17, 19, 3, 3, 2, 1, 1, 13);
    checkTiles(96, 126, 15, 17, 3, 3, 1, 1, 1, 3);
    checkTiles(132, 134, 14, 17, 3, 3, 1, 1, 1, 2);
    checkTiles(16, 8, 129, 129, 3, 3, 1, 1, 1, 2);
    checkTiles(41, 67, 9, 19, 3, 3, 1, 1, 1);
    checkTiles(51, 105, 19, 23, 3, 3, 1, 1, 1, 3);
    checkTiles(130, 66, 21, 17, 3, 3, 1, 1, 1, 2, 1, 0, 0, 1.f);
    checkTiles(27, 128, 17, 36, 3, 3, 1, 1, 1);
    checkTiles(48, 80, 7, 15, 3, 3, 1, 1, 1);
    checkTiles(31, 96, 5, 47, 3, 3, 1, 1, 1);
    checkTiles(64, 81, 57, 3, 3, 3, 1, 1, 1);
    checkTiles(36, 54, 13, 17, 3, 3, 1, 1, 1, 3);
    checkTiles(66, 78, 18, 21, 3, 3, 2, 1, 1, 2);
    checkTiles(32, 96, 18, 20, 1, 1, 1, 0, 0);
    checkTiles(41, 53, 17, 19, 1, 1, 1, 0, 0);
    checkTiles(27, 39, 23, 26, 3, 3, 2, 1, 1);
    checkTiles(67, 81, 37, 39, 1, 1, 2, 0, 0);
    // Direct accumulation into the sampled lattice with odd spatial and channel tails.
    checkTiles(137, 71, 89, 91, 1, 1, 2, 0, 0, 1, 1, 0, 0, 1.f);
    // Even spatial dimensions allow direct sampled GEMM. The larger case
    // also exercises multiple input-gradient and filter-gradient tiles.
    checkTiles(64, 64, 18, 20, 1, 1, 2, 0, 0);
    checkTiles(64, 64, 35, 37, 1, 1, 2, 0, 0, 1, 1, 0, 0, 1.f);
    checkTiles(64, 64, 36, 38, 1, 1, 2, 0, 0, 1, 1, 0, 0, 1.f);
    checkTiles(64, 64, 90, 92, 1, 1, 2, 0, 0);
    checkTiles(96, 64, 32, 34, 3, 3, 2, 1, 1);
    // Compact grouped Winograd filter products with tails on both axes.
    checkTiles(134, 138, 46, 45, 3, 3, 1, 1, 1, 2);
    checkTiles(78, 94, 46, 45, 3, 3, 1, 1, 1, 2);
    checkTiles(94, 78, 46, 45, 3, 3, 1, 1, 1, 2);
    checkTiles(102, 64, 46, 45, 3, 3, 1, 1, 1, 2);
    checkTiles(64, 102, 46, 45, 3, 3, 1, 1, 1, 2);
    // Rectangular input gradients: narrow plane, split reduction and four phases.
    // Partial per-group channel panels and mixed odd/even edge quads.
    checkTiles(86, 24, 17, 20, 3, 3, 2, 1, 1, 2);
    checkTiles(33, 15, 22, 19, 3, 3, 2, 1, 1, 3);
    checkTiles(69, 131, 13, 14, 3, 3, 2, 1, 1);
    checkTiles(7, 7, 35, 36, 3, 3, 2, 1, 1, 7);
    // Packed stride-two filters with a half input pair and a partial output vector.
    checkTiles(97, 129, 49, 131, 3, 3, 2, 1, 1);
    checkTiles(129, 67, 33, 37, 3, 3, 2, 1, 1);
    // An aligned rectangular product and a partial output tile in grouped dW.
    checkTiles(128, 64, 32, 64, 3, 3, 1, 1, 1, 2);
    checkTiles(128, 70, 32, 64, 3, 3, 1, 1, 1, 2, 1, 0, 0, 0.f);
    // Dense panels with partial spatial, input and output channel tiles.
    // AMD dX projection: a vector spans two images, plus channel tails.
    checkTiles(45, 101, 65, 67, 3, 3, 2, 1, 1);
    checkTiles(73, 117, 64, 66, 3, 3, 2, 1, 1);
    // Clipped dX merge on just one axis, including an image boundary inside a tile.
    checkTiles(33, 97, 63, 66, 3, 3, 2, 1, 1);
    checkTiles(35, 99, 64, 65, 3, 3, 2, 1, 1, 1, 1, 0, 0, 0.f);
    checkTiles(133, 67, 35, 37, 3, 3, 2, 1, 1);
    checkTiles(99, 59, 33, 32, 3, 3, 2, 1, 1);
    checkTiles(97, 51, 63, 65, 3, 3, 2, 1, 1);
    checkTiles(131, 43, 31, 35, 3, 3, 2, 1, 1);
    checkTiles(73, 97, 34, 33, 3, 3, 2, 1, 1);
    // A single partial output panel, a full panel plus a tail, and a
    // narrow reduction with more than one full output panel.
    checkTiles(65, 31, 16, 16, 3, 3, 2, 1, 1);
    checkTiles(129, 35, 16, 18, 3, 3, 2, 1, 1);
    checkTiles(19, 127, 32, 34, 3, 3, 2, 1, 1);
    // Medium grids on either side of the split-tap dX threshold.
    // Exercise a partial final channel panel and mixed spatial parity.
    checkTiles(97, 35, 31, 62, 3, 3, 2, 1, 1);
    checkTiles(97, 35, 31, 64, 3, 3, 2, 1, 1);
    checkTiles(103, 61, 47, 49, 3, 3, 2, 1, 1, 1, 1, 0, 0, 0.f);
    // Rectangular odd tails for the fused image and filter transforms,
    // and a grouped stride-two input with a partial channel panel.
    checkTiles(35, 67, 19, 23, 3, 3, 1, 1, 1);
    // Streamed dX filters with both half-panel and full-panel tails,
    // plus the neighboring narrow-output case with staged filters.
    checkTiles(82, 138, 25, 31, 3, 3, 1, 1, 1, 2);
    checkTiles(126, 72, 32, 49, 3, 3, 1, 1, 1, 2, 1, 0, 0, 0.f);
    checkTiles(40, 65, 31, 27, 3, 3, 1, 1, 1);
    checkTiles(66, 70, 47, 49, 3, 3, 1, 1, 1, 2);
    checkTiles(166, 74, 31, 45, 3, 3, 2, 1, 1, 2);
    // One, two or three channels in the last tile of each group.
    checkTiles(85, 51, 23, 23, 3, 3, 2, 1, 1, 17);
    checkTiles(102, 85, 24, 24, 3, 3, 2, 1, 1, 17);
    checkTiles(119, 85, 25, 25, 3, 3, 2, 1, 1, 17);
    checkTiles(160, 192, 26, 26, 3, 3, 2, 1, 1, 32, 1, 0, 0, 0.f);
    // AMD stride-two focus geometries 21236, 21384 and 21841.
    checkTiles(29, 46, 49, 49, 3, 3, 2, 1, 1);
    checkTiles(52, 71, 46, 46, 3, 3, 2, 1, 1);
    checkTiles(22, 6, 34, 34, 3, 3, 2, 1, 1);
    checkTiles(3, 39, 27, 35, 3, 5, 2, 1, 2, 1, 1, 1);
    checkTiles(35, 41, 25, 28, 5, 3, 2, 2, 1, 1, 1, 1);
    checkTiles(27, 37, 47, 45, 3, 5, 2, 1, 2);
    checkTiles(71, 97, 17, 20, 1, 1, 2, 0, 0);
    // Paired stride-two dX stores, with and without a final unpaired row.
    checkTiles(71, 97, 17, 20, 1, 1, 2, 0, 0, 1, 1, 0, 0, 0.f);
    checkTiles(63, 81, 22, 26, 1, 1, 2, 0, 0, 1, 1, 0, 0, 0.f);
    checkTiles(128, 128, 9, 11, 1, 1, 2, 0, 0);
    checkTiles(64, 128, 9, 10, 3, 3, 2, 1, 1);
    checkTiles(96, 128, 9, 11, 3, 3, 2, 1, 1);
    checkTiles(128, 128, 3, 5, 3, 3, 2, 1, 1);
    checkTiles(67, 101, 10, 11, 3, 3, 2, 1, 1);
    checkTiles(257, 35, 1, 13, 1, 3, 1, 0, 1);
    checkTiles(192, 256, 12, 12, 2, 2, 2, 0, 0);
    // Partial spatial and channel tiles for all three matrix products.
    {
        constexpr int rows = 10, cols = 14, c = 116, k = 132;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(2 * c * rows * cols, 1), filter(k * c, 1), output(2 * k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        const float forward = 1 + a * c, back = 1 + a * k * forward;
        for (float v : output)
        {
            REQUIRE(v == forward);
        }
        for (float v : input)
        {
            REQUIRE(v == back);
        }
        for (float v : filter)
        {
            REQUIRE(std::abs(v - (1 + a * 2 * rows * cols * forward * back)) < 0.01f);
        }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Pointwise convolution with partial spatial tiles and a per-image weight gradient.
    {
        constexpr int rows = 10, cols = 14, c = 256, k = 320;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(2 * c * rows * cols, 1), filter(k * c, 1), output(2 * k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        const float forward = 1 + a * c, back = 1 + a * k * forward;
        for (float v : output)
        {
            REQUIRE(v == forward);
        }
        for (float v : input)
        {
            REQUIRE(v == back);
        }
        for (float v : filter)
        {
            REQUIRE(std::abs(v - (1 + a * 2 * rows * cols * forward * back)) < 0.01f);
        }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Stride-two convolution, including a partial row block.
    {
        constexpr int rows = 132, cols = 96, c = 3, k = 16;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows / 2, cols / 2));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * c * 9, 1), output(k * rows * cols / 4, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * c * 4);
        REQUIRE(output.back() == 1 + a * c * 9);
        REQUIRE(input.front() == 1 + a * k * output.front());
        double expected = 1;
        for (int i = 0; i < rows / 2; i++)
        {
            for (int j = 0; j < cols / 2; j++)
            {
                expected += a * input[2 * i * cols + 2 * j] * output[i * (cols / 2) + j];
            }
        }
        REQUIRE(std::abs(filter[4] - expected) < 0.001);
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // RGB stride-two convolution with partial tiles.
    {
        constexpr int rows = 34, cols = 38, c = 3, k = 64;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows / 2, cols / 2));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 7, 7));
        OK(vkdnnSetConvolution2dDescriptor(cd, 3, 3, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * c * 49, 1), output(k * rows * cols / 4, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * c * 16);
        REQUIRE(output.back() == 1 + a * c * 25);
        REQUIRE(input.front() == 1 + a * k * (output[0] + output[1] + output[cols / 2] + output[cols / 2 + 1]));
        double expected = 1;
        for (int i = 0; i < rows / 2; i++)
        {
            for (int j = 0; j < cols / 2; j++) { expected += a * input[2 * i * cols + 2 * j] * output[i * (cols / 2) + j]; }
        }
        REQUIRE(std::abs(filter[24] - expected) < 0.01);
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Pointwise convolution with an unaligned channel stride.
    {
        constexpr int rows = 17, cols = 19, c = 132, k = 100;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * c, 1), output(k * rows * cols, 1);
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.back() == 1 + a * c);
        REQUIRE(input.back() == 1 + a * k * output.back());
        double expected = 1 + double(rows * cols) * a * input.back() * output.back();
        REQUIRE(std::abs(filter.back() - expected) < 0.001);
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Grouped convolution with eight channels per group.
    {
        constexpr int rows = 17, cols = 19, c = 24, k = c;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, 8, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * 72, 1), output(k * rows * cols, 1);
        OK(vkdnnSetConvolutionGroupCount(cd, 3));
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * 32);
        REQUIRE(output[cols + 1] == 1 + a * 72);
        double expected = 1;
        for (int i = 0; i < rows * cols; i++) { expected += a * input[i] * output[i]; }
        REQUIRE(std::abs(filter[4] - expected) < 0.001);
        REQUIRE(input.front() == 1 + a * 8 * (output[0] + output[1] + output[cols] + output[cols + 1]));
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
    }
    // Depthwise convolution with a dilated kernel and partial edge tiles.
    {
        constexpr int rows = 17, cols = 19, c = 13, k = c;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, 1, 5, 5));
        OK(vkdnnSetConvolution2dDescriptor(cd, 4, 4, 1, 1, 2, 2, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * 25, 1), output(k * rows * cols, 1);
        OK(vkdnnSetConvolutionGroupCount(cd, c));
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * 9);
        REQUIRE(output[cols * 4 + 4] == 1 + a * 25);
        double expected = 1;
        for (int i = 0; i < rows * cols; i++) { expected += a * input[i] * output[i]; }
        REQUIRE(std::abs(filter[12] - expected) < 0.001);
        REQUIRE(input.front() == 1 + a * (output[0] + output[2] + output[4] + output[2 * cols] + output[2 * cols + 2] + output[2 * cols + 4] + output[4 * cols] + output[4 * cols + 2] + output[4 * cols + 4]));
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
    }
    // Horizontal filter, padded output channels and multiple input rows.
    {
        constexpr int rows = 3, cols = 19, c = 320, k = 41;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * c * 3, 1), output(k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * c * 2);
        REQUIRE(output[1] == 1 + a * c * 3);
        REQUIRE(input.front() == 1 + a * k * (output[0] + output[1]));
        double value = 1;
        for (int i = 0; i < rows * cols; ++i)
        {
            value += double(a) * input[i] * output[i];
        }
        REQUIRE(std::abs(filter[1] - value) < value * 1e-5);
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Overlapping windows, corner gradients and split filter reduction.
    for (int side : { 3, 5 })
    {
        constexpr int rows = 13, cols = 17, c = 128, k = 128;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows, cols));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, side, side));
        OK(vkdnnSetConvolution2dDescriptor(cd, side / 2, side / 2, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * rows * cols, 1), filter(k * c * side * side, 1), output(k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        REQUIRE(output.front() == 1 + a * c * (side / 2 + 1) * (side / 2 + 1));
        REQUIRE(output[2 * cols + 2] == 1 + a * c * side * side);
        float corner = 1;
        for (int i = 0; i <= side / 2; ++i)
        {
            for (int j = 0; j <= side / 2; ++j)
            {
                corner += a * k * output[i * cols + j];
            }
        }
        REQUIRE(input.front() == corner);
        double value = 1;
        for (int i = 0; i < rows * cols; ++i)
        {
            value += double(a) * input[i] * output[i];
        }
        REQUIRE(std::abs(filter[side * side / 2] - value) < value * 1e-5);
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Wide stride-two dW: both channel tails, split reduction and three final sites.
    for (bool vectorTile : { false, true })
    {
        constexpr int side = 3, rows = 35, cols = 33, n = 3;
        const int c = vectorTile ? 384 : 260, k = vectorTile ? 323 : 145;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, rows * 2, cols * 2));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, side, side));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(n * c * 4 * rows * cols, 1), filter(k * c * side * side, 1), output(n * k * rows * cols, 1);
        for (int batch = 0; batch < n; ++batch)
        {
            for (int channel = 0; channel < k; ++channel) { output[((batch * k + channel) + 1) * rows * cols - 1] += float(batch + channel % 5); }
        }
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        if (vectorTile)
        {
            // Check the full reduction, masked output channels and the last spatial tile.
            OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
            std::vector<float> values(output.size());
            RT(vkMemcpy(values.data(), y, values.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
            for (size_t i = 0; i < values.size(); ++i)
            {
                int taps = (i % cols == 0 ? 2 : 3) * (i / cols % rows == 0 ? 2 : 3);
                REQUIRE(values[i] == output[i] + a * c * taps);
            }
            RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        }
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, vectorTile ? VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1 : VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int channel = 0; channel < k; ++channel)
        {
            for (int feature = 0; feature < c * 9; ++feature)
            {
                int pixels = (rows - (feature % 9 / 3 == 0)) * (cols - (feature % 3 == 0));
                int total = n * (pixels + channel % 5) + n * (n - 1) / 2;
                REQUIRE(filter[channel * c * 9 + feature] == b + a * total);
            }
        }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // A partial spatial tile in the stride-two patch reduction.
    {
        constexpr int side = 2, rows = 17, cols = 19, c = 80, k = 128;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows * side, cols * side));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, side, side));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, side, side, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * side * side * rows * cols, 1), filter(k * c * side * side, 1), output(k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = 0.015625f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        float forward = 1 + a * c * side * side, back = 1 + a * k * forward;
        for (float value : output) { REQUIRE(value == forward); }
        for (float value : input) { REQUIRE(value == back); }
        for (float value : filter) { REQUIRE(std::abs(value - (1 + a * rows * cols * forward * back)) < 512); }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Exercise both large patch GEMM and the small patch split reduction.
    for (int side : { 4, 8 })
    {
        const int rows = side == 4 ? 17 : 11, cols = side == 4 ? 16 : 13, c = side == 4 ? 3 : 4, k = side == 4 ? 96 : 256;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, rows * side, cols * side));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, side, side));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, side, side, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(c * side * side * rows * cols, 1), filter(k * c * side * side, 1), output(k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float a = .5f, b = 1;
        OK(vkdnnConvolutionForward(handle, &a, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, y));
        OK(vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &b, xd, x));
        OK(vkdnnConvolutionBackwardFilter(handle, &a, xd, x, yd, y, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &b, fd, weights));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(filter.data(), weights, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        float forward = 1 + a * c * side * side, back = 1 + a * k * forward;
        for (float value : output) { REQUIRE(value == forward); }
        for (float value : input) { REQUIRE(value == back); }
        for (float value : filter) { REQUIRE(std::abs(value - (1 + a * rows * cols * forward * back)) < 512); }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // Cropped stride-two RGB: incomplete spatial tiles and padding with a NaN tap.
    {
        constexpr int h = 36, w = 42, k = 64, rows = h / 2 + 2, cols = w / 2 + 2;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 3, h, w));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, rows, cols));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, 3, 4, 4));
        OK(vkdnnSetConvolution2dDescriptor(cd, 3, 3, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(3 * h * w, 1), filter(k * 48, 1), output(k * rows * cols, 1);
        void *x, *weights, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&weights, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float alpha = .5f, beta = 1;
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights, yd, y, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, x));
        RT(vkMemcpy(input.data(), x, input.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (float value : input) { REQUIRE(value == 1 + 2 * k); }
        filter[0] = NAN;
        RT(vkMemcpy(weights, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, y));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int row = 0; row < rows; ++row)
        {
            for (int col = 0; col < cols; ++col)
            {
                int top = row * 2 - 3, left = col * 2 - 3;
                int valid = (std::min(h, top + 4) - std::max(0, top)) * (std::min(w, left + 4) - std::max(0, left));
                float result = output[row * cols + col];
                REQUIRE(top >= 0 && left >= 0 ? std::isnan(result) : result == 1 + alpha * valid * 3 * (1 + 2 * k));
            }
        }
        RT(vkFree(x));
        RT(vkFree(weights));
        RT(vkFree(y));
    }
    // RGB filter panels: a nonfinite gradient may only affect taps that
    // actually reach the input. Cover the spatial tail and split reduction.
    for (int n : { 1, 2 })
    {
        constexpr int h = 34, w = 38, c = 3, k = 32, side = 7;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, k, h / 2, w / 2));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, side, side));
        OK(vkdnnSetConvolution2dDescriptor(cd, 3, 3, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(n * c * h * w, 1), gradient(n * k * h * w / 4, 1), filter(k * c * side * side, 2);
        gradient[0] = NAN;
        void *x, *dy, *dw;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&dy, gradient.size() * sizeof(float)));
        RT(vkMalloc(&dw, filter.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dy, gradient.data(), gradient.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dw, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float alpha = .5f, beta = 1;
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x, yd, dy, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, dw));
        RT(vkMemcpy(filter.data(), dw, filter.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int tap = 0; tap < side * side; ++tap)
        {
            const int fy = tap / side, fx = tap % side;
            int count = 0;
            for (int row = 0; row < h / 2; ++row)
            {
                for (int col = 0; col < w / 2; ++col)
                {
                    int iy = 2 * row + fy - 3, ix = 2 * col + fx - 3;
                    if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                    {
                        ++count;
                    }
                }
            }
            for (int pair = 0; pair < c * k; ++pair)
            {
                const bool bad = pair < c && fy >= 3 && fx >= 3;
                float actual = filter[pair * side * side + tap];
                REQUIRE(bad ? std::isnan(actual) : actual == alpha * n * count + 2);
            }
        }
        RT(vkFree(x));
        RT(vkFree(dy));
        RT(vkFree(dw));
    }

    {
        constexpr int n = 8, c = 32, k = 64, size = 32, out = 16;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, size, size));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, k, out, out));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> input(n * c * size * size, 1), filter(k * c * 9, 1), output(n * k * out * out);
        input[0] = NAN;
        filter[c * 9] = NAN;
        void *x, *f, *y;
        RT(vkMalloc(&x, input.size() * sizeof(float)));
        RT(vkMalloc(&f, filter.size() * sizeof(float)));
        RT(vkMalloc(&y, output.size() * sizeof(float)));
        RT(vkMemcpy(x, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(f, filter.data(), filter.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float alpha = 1;
        for (float beta : { 0.f, 1.f })
        {
            std::fill(output.begin(), output.end(), beta == 0 ? NAN : 2.f);
            RT(vkMemcpy(y, output.data(), output.size() * sizeof(float), vkdnnMemcpyHostToDevice));
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x, fd, f, cd, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, y));
            RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
            for (int batch = 0; batch < n; ++batch)
            {
                for (int channel = 0; channel < k; ++channel)
                {
                    for (int row = 0; row < out; ++row)
                    {
                        for (int col = 0; col < out; ++col)
                        {
                            float actual = output[((batch * k + channel) * out + row) * out + col];
                            bool bad = (batch == 0 && row == 0 && col == 0) || (channel == 1 && row > 0 && col > 0);
                            float expected = float(c * (row == 0 ? 2 : 3) * (col == 0 ? 2 : 3)) + 2 * beta;
                            REQUIRE(bad ? std::isnan(actual) : actual == expected);
                        }
                    }
                }
            }
        }
        RT(vkFree(y));
        RT(vkFree(f));
        RT(vkFree(x));
    }
    // A NaN at the upper-left tap reaches only odd coordinates with a
    // valid lower-right gradient. The other group's partial panel is finite.
    {
        constexpr int c = 18, k = 2, h = 4, w = 6;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, h, w));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, k, h / 2, w / 2));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c / 2, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        OK(vkdnnSetConvolutionGroupCount(cd, 2));
        std::vector<float> weights(k * (c / 2) * 9, 1), gradient(k * h * w / 4, 1), result(c * h * w, 2);
        weights[0] = NAN;
        void *filter, *dy, *dx;
        RT(vkMalloc(&filter, weights.size() * sizeof(float)));
        RT(vkMalloc(&dy, gradient.size() * sizeof(float)));
        RT(vkMalloc(&dx, result.size() * sizeof(float)));
        RT(vkMemcpy(filter, weights.data(), weights.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dy, gradient.data(), gradient.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dx, result.data(), result.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        const float one = 1;
        OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter, yd, dy, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &one, xd, dx));
        RT(vkMemcpy(result.data(), dx, result.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < c * h * w; ++i)
        {
            const int y = i / w % h, x = i % w;
            const bool below = y % 2 && y + 1 < h, right = x % 2 && x + 1 < w;
            const bool bad = i < h * w && below && right;
            REQUIRE(bad ? std::isnan(result[i]) : result[i] == 2 + (1 + below) * (1 + right));
        }
        RT(vkFree(filter));
        RT(vkFree(dy));
        RT(vkFree(dx));
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
    }
    // N,C,H,W,K,KH,KW,PH,PW,SH,SW,DH,DW,G (includes a depthwise multiplier).
    const int cases[][14] = {
        { 2, 3, 16, 48, 35, 5, 5, 2, 2, 2, 2, 1, 1, 1 },
        { 3, 5, 9, 13, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1 },
        { 2, 3, 5, 7, 4, 2, 3, 1, 2, 1, 2, 1, 1, 1 },
        { 2, 4, 7, 8, 6, 3, 2, 2, 1, 2, 1, 2, 2, 2 },
        { 2, 3, 5, 7, 6, 2, 3, 1, 2, 1, 2, 2, 1, 3 },
        { 1, 2, 3, 4, 2, 1, 1, 0, 0, 1, 1, 1, 1, 2 },
        { 1, 1, 2, 3, 1, 2, 2, 3, 2, 2, 2, 1, 1, 1 }
    };
    for (const auto& dims : cases)
    {
        int n = dims[0], c = dims[1], h = dims[2], w = dims[3], k = dims[4], kh = dims[5], kw = dims[6];
        int ph = dims[7], pw = dims[8], sh = dims[9], sw = dims[10], dh = dims[11], dw = dims[12], g = dims[13];
        int xs = n * c * h * w, fs = k * (c / g) * kh * kw;
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c / g, kh, kw));
        OK(vkdnnSetConvolutionGroupCount(cd, g));
        for (int mode = 0; mode < 2; ++mode)
        {
            OK(vkdnnSetConvolution2dDescriptor(cd, ph, pw, sh, sw, dh, dw, vkdnnConvolutionMode_t(mode), VKDNN_DATA_FLOAT));
            OK(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow));
            REQUIRE(on == n && oc == k && oh == (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1 && ow == (w + 2 * pw - dw * (kw - 1) - 1) / sw + 1);
            int ys = n * k * oh * ow;
            OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, k, oh, ow));
            size_t workspace = 123;
            OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, &workspace));
            REQUIRE(workspace == 0);
            workspace = 123;
            if (g == 1 && mode == VKDNN_CROSS_CORRELATION && dh == 1 && dw == 1)
            {
                OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, &workspace));
                REQUIRE(workspace == 0);
            }
            else
            {
                REQUIRE(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, &workspace) == VKDNN_STATUS_NOT_SUPPORTED);
                REQUIRE(workspace == 123);
            }
            std::vector<float> x(xs), f(fs), initial(ys), actual(ys), expected(ys);
            for (int i = 0; i < xs; ++i) { x[i] = float(i % 19 - 9) * 0.11f; }
            for (int i = 0; i < fs; ++i) { f[i] = float(i % 13 - 6) * 0.13f; }
            void *dx, *df, *dy;
            RT(vkMalloc(&dx, xs * 4 + 4));
            RT(vkMalloc(&df, fs * 4 + 4));
            RT(vkMalloc(&dy, ys * 4 + 4));
            void* xp = static_cast<char*>(dx) + 4;
            void* fp = static_cast<char*>(df) + 4;
            void* yp = static_cast<char*>(dy) + 4;
            RT(vkMemcpy(xp, x.data(), xs * 4, vkdnnMemcpyHostToDevice));
            RT(vkMemcpy(fp, f.data(), fs * 4, vkdnnMemcpyHostToDevice));
            float alpha = 1.25f, beta = 0;
            auto forward = [&](const void* a, const void* input, const void* weights, void* out)
            {
                return vkdnnConvolutionForward(handle, a, xd, input, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, out);
            };
            for (float b : { 0.f, -0.5f })
            {
                beta = b;
                initial.assign(ys, NAN);
                if (b != 0) { initial.assign(ys, 2.f); }
                RT(vkMemcpy(yp, initial.data(), ys * 4, vkdnnMemcpyHostToDevice));
                OK(forward(&alpha, xp, fp, yp));
                for (int bn = 0; bn < n; ++bn)
                {
                    for (int out = 0; out < k; ++out)
                    {
                        for (int oy = 0; oy < oh; ++oy)
                        {
                            for (int ox = 0; ox < ow; ++ox)
                            {
                                double sum = 0;
                                for (int ic = 0; ic < c / g; ++ic)
                                {
                                    for (int a = 0; a < kh; ++a)
                                    {
                                        for (int bcol = 0; bcol < kw; ++bcol)
                                        {
                                            int iy = oy * sh - ph + a * dh, ix = ox * sw - pw + bcol * dw;
                                            if (iy < 0 || ix < 0 || iy >= h || ix >= w) { continue; }
                                            int fy = a, fx = bcol;
                                            if (!mode)
                                            {
                                                fy = kh - 1 - a;
                                                fx = kw - 1 - bcol;
                                            }
                                            int in = out / (k / g) * (c / g) + ic;
                                            sum += double(x[((bn * c + in) * h + iy) * w + ix]) * f[((out * (c / g) + ic) * kh + fy) * kw + fx];
                                        }
                                    }
                                }
                                expected[((bn * k + out) * oh + oy) * ow + ox] = float(alpha * sum + b * 2);
                            }
                        }
                    }
                }
                RT(vkMemcpy(actual.data(), yp, ys * 4, vkdnnMemcpyDeviceToHost));
                for (int i = 0; i < ys; ++i) { REQUIRE(std::abs(actual[i] - expected[i]) < 5e-5f * std::max(1.f, std::abs(expected[i]))); }
            }
            alpha = 0;
            beta = 0;
            OK(forward(&alpha, nullptr, nullptr, yp));
            RT(vkMemcpy(actual.data(), yp, ys * 4, vkdnnMemcpyDeviceToHost));
            for (float v : actual) { REQUIRE(v == 0); }
            beta = -0.5f;
            initial.assign(ys, 2.f);
            RT(vkMemcpy(yp, initial.data(), ys * 4, vkdnnMemcpyHostToDevice));
            OK(forward(&alpha, nullptr, nullptr, yp));
            RT(vkMemcpy(actual.data(), yp, ys * 4, vkdnnMemcpyDeviceToHost));
            for (float v : actual) { REQUIRE(v == -1); }
            alpha = 1;
            beta = 0;
            initial.assign(ys, NAN);
            RT(vkMemcpy(yp, initial.data(), ys * 4, vkdnnMemcpyHostToDevice));
            beta = 1;
            OK(forward(&alpha, xp, fp, yp));
            RT(vkMemcpy(actual.data(), yp, ys * 4, vkdnnMemcpyDeviceToHost));
            for (float value : actual) { REQUIRE(std::isnan(value)); }
            beta = 0;
            REQUIRE(forward(nullptr, xp, fp, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(xp, xp, fp, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(&alpha, x.data(), fp, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(&alpha, static_cast<char*>(xp) + 1, fp, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(&alpha, static_cast<char*>(xp) + 4, fp, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(&alpha, xp, static_cast<char*>(fp) + 4, yp) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(forward(&alpha, xp, fp, static_cast<char*>(yp) + 4) == VKDNN_STATUS_BAD_PARAM);
            void* alias;
            RT(vkMalloc(&alias, size_t(std::max({ xs, fs, ys })) * 4));
            REQUIRE(forward(&alpha, alias, fp, alias) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(forward(&alpha, xp, alias, alias) == VKDNN_STATUS_NOT_SUPPORTED);
            RT(vkFree(alias));
            if (devices > 1)
            {
                RT(vkSetDevice(1));
                REQUIRE(forward(&alpha, xp, fp, yp) == VKDNN_STATUS_BAD_PARAM);
                void* foreign;
                RT(vkMalloc(&foreign, xs * 4));
                RT(vkSetDevice(0));
                REQUIRE(forward(&alpha, foreign, fp, yp) == VKDNN_STATUS_BAD_PARAM);
                RT(vkSetDevice(1));
                RT(vkFree(foreign));
                RT(vkSetDevice(0));
            }
            RT(vkDeviceSynchronize());
            RT(vkFree(dx));
            RT(vkFree(df));
            RT(vkFree(dy));
            REQUIRE(forward(&alpha, xp, fp, yp) == VKDNN_STATUS_BAD_PARAM);
        }
    }
    if (devices < 2) { std::puts("SKIP: multi-device ownership (one GPU)"); }
    REQUIRE(vkdnnSetConvolutionGroupCount(cd, 0) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetConvolution2dDescriptor(cd, -1, 0, 1, 1, 1, 1, VKDNN_CONVOLUTION, VKDNN_DATA_FLOAT) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 0, 1, 1, 1, VKDNN_CONVOLUTION, VKDNN_DATA_FLOAT) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 0, 1, VKDNN_CONVOLUTION, VKDNN_DATA_FLOAT) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, vkdnnConvolutionMode_t(99), VKDNN_DATA_FLOAT) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CONVOLUTION, VKDNN_DATA_HALF) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 0, 1, 1, 1) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_HALF, VKDNN_TENSOR_NCHW, 1, 1, 1, 1) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NHWC, 1, 1, 1, 1) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, INT_MAX, INT_MAX, INT_MAX, INT_MAX) == VKDNN_STATUS_NOT_SUPPORTED);
    OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 2, 3, 4));
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 3, 1, 2, 2));
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    for (int groups : { 1, 2, 3 })
    {
        OK(vkdnnSetConvolutionGroupCount(cd, groups));
        REQUIRE(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow) == VKDNN_STATUS_BAD_PARAM);
    }
    OK(vkdnnSetConvolutionGroupCount(cd, 1));
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 1, 2, 9, 9));
    REQUIRE(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 1, 2, 2, 2));
    OK(vkdnnSetConvolution2dDescriptor(cd, INT_MAX, INT_MAX, 1, 1, INT_MAX, INT_MAX, VKDNN_CONVOLUTION, VKDNN_DATA_FLOAT));
    REQUIRE(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow) == VKDNN_STATUS_NOT_SUPPORTED);
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CONVOLUTION, VKDNN_DATA_FLOAT));
    OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    size_t bytes = 123;
    REQUIRE(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, &bytes) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(bytes == 123);
    OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 1, 1, 1, 1));
    void* data;
    RT(vkMalloc(&data, 12));
    void* weights = static_cast<char*>(data) + 4;
    void* output = static_cast<char*>(data) + 8;
    float value = NAN, weight = 1, a = 1, b = 0, result;
    RT(vkMemcpy(data, &value, 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(weights, &weight, 4, vkdnnMemcpyHostToDevice));
    OK(vkdnnConvolutionForward(handle, &a, xd, data, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, data, 12, &b, yd, output));
    RT(vkMemcpy(&result, output, 4, vkdnnMemcpyDeviceToHost));
    REQUIRE(std::isnan(result));
    value = 1;
    weight = NAN;
    RT(vkMemcpy(data, &value, 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(weights, &weight, 4, vkdnnMemcpyHostToDevice));
    OK(vkdnnConvolutionForward(handle, &a, xd, data, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &b, yd, output));
    RT(vkMemcpy(&result, output, 4, vkdnnMemcpyDeviceToHost));
    REQUIRE(std::isnan(result));
    RT(vkFree(data));
    float one = 1, zero = 0;
    REQUIRE(vkdnnConvolutionForward(handle, &one, xd, nullptr, fd, nullptr, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &zero, yd, nullptr) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnDestroyConvolutionDescriptor(cd));
    OK(vkdnnDestroyFilterDescriptor(fd));
    REQUIRE(vkdnnDestroyConvolutionDescriptor(cd) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnDestroyFilterDescriptor(fd) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnDestroyTensorDescriptor(xd));
    OK(vkdnnDestroyTensorDescriptor(yd));
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: direct convolution CPU references, groups/depthwise, flip, alpha/beta, bounds");
}
