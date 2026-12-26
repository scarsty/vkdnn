#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
struct Buffer
{
    void* base = nullptr;
    void* p = nullptr;
    int size;
    explicit Buffer(int n, size_t offset = 1) : size(n)
    {
        RT(vkMalloc(&base, (size_t(n) + offset) * sizeof(float)));
        p = static_cast<char*>(base) + offset * sizeof(float);
    }
    ~Buffer() { RT(vkFree(base)); }
    void put(const std::vector<float>& v) { RT(vkMemcpy(p, v.data(), size_t(size) * 4, vkdnnMemcpyHostToDevice)); }
    std::vector<float> get()
    {
        std::vector<float> v(size);
        RT(vkMemcpy(v.data(), p, size_t(size) * 4, vkdnnMemcpyDeviceToHost));
        return v;
    }
};
void check(const std::vector<float>& actual, const std::vector<double>& ref, float alpha, float beta)
{
    REQUIRE(actual.size() == ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
    {
        double expected = alpha * ref[i] + beta * 2;
        REQUIRE(std::abs(actual[i] - expected) < 1e-4 * std::max(1.0, std::abs(expected)));
    }
}
void set(vkdnnTensorDescriptor_t d, int n, int c, int h, int w) { OK(vkdnnSetTensor4dDescriptor(d, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w)); }
template <class Objective>
void differences(std::vector<float>& values, const std::vector<double>& gradient, Objective objective)
{
    for (size_t i = 0; i < values.size(); ++i)
    {
        float old = values[i];
        values[i] = old + 0.001f;
        double hi = objective();
        float upper = values[i];
        values[i] = old - 0.001f;
        double lo = objective();
        float lower = values[i];
        values[i] = old;
        REQUIRE(std::abs((hi - lo) / (upper - lower) - gradient[i]) < 2e-5 * std::max(1.0, std::abs(gradient[i])));
    }
}
int pointDwSubgroupTest(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr auto algo = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP;
    constexpr float alpha = 1.25f, zero = 0, one = 1;
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    for (const auto& shape : { std::vector<int>{ 50, 50, 50, 16, 16 }, std::vector<int>{ 3, 9, 5, 12, 8 } })
    {
        const int n = shape[0], c = shape[1], k = shape[2], h = shape[3], w = shape[4], area = h * w;
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer x(n * c * area), dy(n * k * area), dw(c * k);
        std::vector<float> input(x.size), grad(dy.size);
        for (int i = 0; i < x.size; ++i) { input[i] = float(i % 31 - 15) / 64; }
        for (int i = 0; i < dy.size; ++i) { grad[i] = float(i % 37 - 18) / 64; }
        x.put(input);
        dy.put(grad);
        auto execute = [&](const float& a, const void* xPtr, const void* dyPtr, const float& b)
        {
            return vkdnnConvolutionBackwardFilter(handle, &a, xd, xPtr, yd, dyPtr, cd, algo, nullptr, 0, &b, fd, dw.p);
        };
        std::vector<double> reference(c * k);
        for (int oc = 0; oc < k; ++oc)
        {
            for (int ic = 0; ic < c; ++ic)
            {
                for (int batch = 0; batch < n; ++batch)
                {
                    for (int pos = 0; pos < area; ++pos)
                    {
                        reference[oc * c + ic] += double(input[(batch * c + ic) * area + pos]) * grad[(batch * k + oc) * area + pos];
                    }
                }
            }
        }
        dw.put(std::vector<float>(dw.size, NAN));
        OK(execute(alpha, x.p, dy.p, zero));
        check(dw.get(), reference, alpha, zero);
        dw.put(std::vector<float>(dw.size, 2));
        OK(execute(alpha, x.p, dy.p, one));
        check(dw.get(), reference, alpha, one);
        dw.put(std::vector<float>(dw.size, 2));
        OK(execute(zero, nullptr, nullptr, one));
        check(dw.get(), reference, zero, one);

        input.back() = NAN;
        grad.back() = NAN;
        x.put(input);
        dy.put(grad);
        dw.put(std::vector<float>(dw.size, NAN));
        OK(execute(alpha, x.p, dy.p, zero));
        const auto exceptional = dw.get();
        for (int oc = 0; oc < k; ++oc)
        {
            for (int ic = 0; ic < c; ++ic)
            {
                const int i = oc * c + ic;
                if (ic == c - 1 || oc == k - 1) { REQUIRE(std::isnan(exceptional[i])); }
                else
                {
                    REQUIRE(std::abs(exceptional[i] - alpha * reference[i]) < 1e-4);
                }
            }
        }
        set(xd, n, c, h, w + 1);
        set(yd, n, k, h, w + 1);
        REQUIRE(execute(alpha, x.p, dy.p, zero) == VKDNN_STATUS_NOT_SUPPORTED);
        std::printf("POINT_DW_SUBGROUP PASS n=%d c=%d k=%d h=%d w=%d\n", n, c, k, h, w);
    }
    return 0;
}
int pointPanelTest(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr float alpha = 1.25f, zero = 0.f;
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    for (const auto& shape : { std::vector<int>{ 50, 50, 50, 16, 16 }, std::vector<int>{ 8, 50, 50, 16, 16 }, std::vector<int>{ 3, 49, 53, 5, 19 } })
    {
        const int n = shape[0], c = shape[1], k = shape[2], h = shape[3], w = shape[4], area = h * w;
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer x(n * c * area, 1), dy(n * k * area, 3), f(k * c, 5), y(dy.size, 7), dx(x.size, 9);
        std::vector<float> input(x.size), grad(dy.size), filters(f.size);
        for (int i = 0; i < x.size; ++i) { input[i] = float(i % 31 - 15) / 64; }
        for (int i = 0; i < dy.size; ++i) { grad[i] = float(i % 37 - 18) / 64; }
        for (int i = 0; i < f.size; ++i) { filters[i] = float(i % 43 - 21) / 64; }
        x.put(input);
        dy.put(grad);
        f.put(filters);
        std::vector<double> fwdReference(y.size), dxReference(dx.size);
        for (int batch = 0; batch < n; ++batch)
        {
            for (int oc = 0; oc < k; ++oc)
            {
                for (int ic = 0; ic < c; ++ic)
                {
                    const double weight = filters[oc * c + ic];
                    for (int pos = 0; pos < area; ++pos)
                    {
                        const int in = (batch * c + ic) * area + pos, out = (batch * k + oc) * area + pos;
                        fwdReference[out] += weight * input[in];
                        dxReference[in] += weight * grad[out];
                    }
                }
            }
        }
        auto forward = [&](const float& a, const void* in, const void* weights, const float& b)
        {
            return vkdnnConvolutionForward(handle, &a, xd, in, fd, weights, cd, VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL, nullptr, 0, &b, yd, y.p);
        };
        auto backward = [&](const float& a, const void* grad, const void* weights, const float& b)
        {
            return vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, grad, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL, nullptr, 0, &b, xd, dx.p);
        };
        size_t workspace = 1;
        OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL, &workspace));
        REQUIRE(workspace == 0);
        workspace = 1;
        OK(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL, &workspace));
        REQUIRE(workspace == 0);
        OK(vkdnnSetConvolutionFindFast(handle, 1));
        vkdnnConvolutionFwdAlgoPerf_t perf{};
        int returned = 0;
        OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, x.p, fd, f.p, cd, yd, y.p, 1, &returned, &perf, nullptr, 0));
        REQUIRE(returned == 1 && perf.status == VKDNN_STATUS_SUCCESS);
        OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, perf.algo, nullptr, 0, &zero, yd, y.p));
        check(y.get(), fwdReference, alpha, 0.f);
        if (c == k)
        {
            REQUIRE(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL, nullptr, 0, &zero, yd, x.p) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL, nullptr, 0, &zero, xd, dy.p) == VKDNN_STATUS_NOT_SUPPORTED);
        }
        for (float beta : { 0.f, 1.f })
        {
            float initial = NAN;
            if (beta != 0) { initial = 2.f; }
            y.put(std::vector<float>(y.size, initial));
            dx.put(std::vector<float>(dx.size, initial));
            OK(forward(alpha, x.p, f.p, beta));
            OK(backward(alpha, dy.p, f.p, beta));
            check(y.get(), fwdReference, alpha, beta);
            check(dx.get(), dxReference, alpha, beta);
        }
        x.put(std::vector<float>(x.size, 0));
        dy.put(std::vector<float>(dy.size, 0));
        filters.back() = NAN;
        f.put(filters);
        OK(forward(alpha, x.p, f.p, 0.f));
        OK(backward(alpha, dy.p, f.p, 0.f));
        const auto a = y.get(), b = dx.get();
        for (int i = 0; i < y.size; ++i) { REQUIRE(i / area % k == k - 1 ? std::isnan(a[i]) : a[i] == 0.f); }
        for (int i = 0; i < dx.size; ++i) { REQUIRE(i / area % c == c - 1 ? std::isnan(b[i]) : b[i] == 0.f); }
        OK(forward(0.f, nullptr, nullptr, 0.f));
        OK(backward(0.f, nullptr, nullptr, 0.f));
        check(y.get(), fwdReference, 0.f, 0.f);
        check(dx.get(), dxReference, 0.f, 0.f);
        std::printf("POINT_PANEL PASS n=%d c=%d k=%d h=%d w=%d\n", n, c, k, h, w);
    }
    return 0;
}
template <int c, int k, int w>
void checkPointBatch(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr auto fwd = VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH;
    constexpr auto dxAlgo = VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH;
    constexpr auto dwAlgo = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH;
    constexpr int n = 8, h = 32, area = h * w;
    constexpr float alpha = 1.25f, zero = -0.f, beta = 0.5f;
    set(xd, n, c, h, w);
    set(yd, n, k, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 1, 1));
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    size_t workspace = 1;
    const auto status = vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, fwd, &workspace);
    if (status == VKDNN_STATUS_NOT_SUPPORTED) { return; }
    OK(status);
    REQUIRE(workspace == 0);
    OK(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd, dxAlgo, &workspace));
    OK(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, dwAlgo, &workspace));
    Buffer x(n * c * area, 1), dy(n * k * area, 3), f(c * k, 5), y(dy.size, 7), dx(x.size, 9), dw(f.size, 11);
    std::vector<float> input(x.size), grad(dy.size), weights(f.size);
    const auto xValue = [](int ic)
    {
        return ic == c - 1 ? -2.f : 1.f;
    };
    const auto dyValue = [](int oc)
    {
        return oc == k - 1 ? 3.f : 0.5f;
    };
    for (int i = 0; i < x.size; ++i) { input[i] = xValue(i / area % c); }
    for (int i = 0; i < dy.size; ++i) { grad[i] = dyValue(i / area % k); }
    for (int i = 0; i < f.size; ++i) { weights[i] = float(i % 5 - 2); }
    x.put(input);
    dy.put(grad);
    f.put(weights);
    y.put(std::vector<float>(y.size, NAN));
    dx.put(std::vector<float>(dx.size, NAN));
    dw.put(std::vector<float>(dw.size, 2.f));
    OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, fwd, nullptr, 0, &zero, yd, y.p));
    OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, dy.p, cd, dxAlgo, nullptr, 0, &zero, xd, dx.p));
    OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, dwAlgo, nullptr, 0, &beta, fd, dw.p));
    std::vector<float> yExpected(k), dxExpected(c);
    const auto wGradient = dw.get();
    for (int oc = 0; oc < k; ++oc)
    {
        for (int ic = 0; ic < c; ++ic)
        {
            const int i = oc * c + ic;
            yExpected[oc] += weights[i] * xValue(ic);
            dxExpected[ic] += weights[i] * dyValue(oc);
            REQUIRE(wGradient[i] == alpha * (n * area) * xValue(ic) * dyValue(oc) + 2.f * beta);
        }
    }
    const auto yActual = y.get(), dxActual = dx.get();
    for (int i = 0; i < y.size; ++i) { REQUIRE(yActual[i] == alpha * yExpected[i / area % k]); }
    for (int i = 0; i < dx.size; ++i) { REQUIRE(dxActual[i] == alpha * dxExpected[i / area % c]); }
    set(xd, n, c, h + 1, w + 1);
    set(yd, n, k, h + 1, w + 1);
    REQUIRE(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, fwd, &workspace) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, dwAlgo, &workspace) == VKDNN_STATUS_NOT_SUPPORTED);
}
template <int channels, int outputs, int width, vkdnnConvolutionBwdFilterAlgo_t algo = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH>
void checkGroupedPointFilter(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int groups = 3, n = 8, h = 13, area = h * width, c = channels * groups, k = outputs * groups;
    set(xd, n, c, h, width);
    set(yd, n, k, h, width);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, channels, 1, 1));
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    OK(vkdnnSetConvolutionGroupCount(cd, groups));
    size_t bytes = 1;
    auto status = vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, algo, &bytes);
    if (status != VKDNN_STATUS_NOT_SUPPORTED)
    {
        OK(status);
        REQUIRE(bytes == 0);
        Buffer x(n * c * area, 1), dy(n * k * area, 3), dw(channels * k, 5);
        std::vector<float> input(x.size), grad(dy.size);
        for (int i = 0; i < x.size; ++i) { input[i] = float(i % 17 - 8) / 16; }
        for (int i = 0; i < dy.size; ++i) { grad[i] = float(i % 13 - 6) / 16; }
        x.put(input);
        dy.put(grad);
        std::vector<double> ref(dw.size);
        for (int oc = 0; oc < k; ++oc)
        {
            for (int ic = 0; ic < channels; ++ic)
            {
                const int channel = oc / outputs * channels + ic;
                for (int b = 0; b < n; ++b)
                {
                    for (int j = 0; j < area; ++j)
                    {
                        ref[oc * channels + ic] += input[(b * c + channel) * area + j] * grad[(b * k + oc) * area + j];
                    }
                }
            }
        }
        constexpr float alpha = 1.25f;
        for (float beta : { 0.f, 0.5f })
        {
            dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, algo, nullptr, 0, &beta, fd, dw.p));
            check(dw.get(), ref, alpha, beta);
        }
    }
    OK(vkdnnSetConvolutionGroupCount(cd, 1));
}
int registerTileTest(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr auto algo = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
    constexpr float alpha = 1.25f;
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    for (const auto& shape : { std::vector<int>{ 8, 3, 50, 128, 128, 6 }, std::vector<int>{ 8, 3, 50, 128, 128, 5 }, std::vector<int>{ 8, 3, 50, 127, 129, 6 }, std::vector<int>{ 3, 4, 7, 33, 35, 5 } })
    {
        const int n = shape[0], c = shape[1], k = shape[2], h = shape[3], w = shape[4], area = h * w, offset = shape[5];
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer x(n * c * area, 1), f(k * c * 9, 3), y(n * k * area, offset);
        std::vector<float> input(x.size), filters(f.size);
        for (int i = 0; i < x.size; ++i) { input[i] = float(i % 31 - 15) / 64; }
        for (int i = 0; i < f.size; ++i) { filters[i] = float(i % 43 - 21) / 64; }
        std::vector<double> reference(y.size);
        auto fillReference = [&]()
        {
            std::fill(reference.begin(), reference.end(), 0.);
            for (int b = 0; b < n; ++b)
            {
                for (int oc = 0; oc < k; ++oc)
                {
                    for (int ic = 0; ic < c; ++ic)
                    {
                        for (int row = 0; row < h; ++row)
                        {
                            for (int col = 0; col < w; ++col)
                            {
                                for (int dy = 0; dy < 3; ++dy)
                                {
                                    for (int dx = 0; dx < 3; ++dx)
                                    {
                                        const int yy = row + dy - 1, xx = col + dx - 1;
                                        if (yy < 0 || yy >= h || xx < 0 || xx >= w) { continue; }
                                        reference[(b * k + oc) * area + row * w + col] += double(input[(b * c + ic) * area + yy * w + xx]) * filters[(oc * c + ic) * 9 + dy * 3 + dx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        size_t workspace = 1;
        OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, algo, &workspace));
        REQUIRE(workspace == 0);
        auto compare = [&](bool exceptional)
        {
            fillReference();
            x.put(input);
            f.put(filters);
            for (float beta : { 0.f, 1.f })
            {
                y.put(std::vector<float>(y.size, beta == 0 ? NAN : 2.f));
                OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, algo, nullptr, 0, &beta, yd, y.p));
                const auto actual = y.get();
                if (!exceptional) { check(actual, reference, alpha, beta); }
                else
                {
                    for (int i = 0; i < y.size; ++i)
                    {
                        const double expected = alpha * reference[i] + beta * 2;
                        if (std::isnan(expected)) { REQUIRE(std::isnan(actual[i])); }
                        else if (std::isinf(expected)) { REQUIRE(actual[i] == expected); }
                        else
                        {
                            REQUIRE(std::abs(actual[i] - expected) < 1e-4 * std::max(1., std::abs(expected)));
                        }
                    }
                }
            }
        };
        std::fprintf(stderr, "REGISTER_TILE FINITE n=%d c=%d k=%d h=%d w=%d output_offset=%d\n", n, c, k, h, w, offset);
        constexpr float zero = 0.f;
        if (w % 2 == 0)
        {
            fillReference();
            x.put(input);
            f.put(filters);
            OK(vkdnnSetConvolutionFindFast(handle, 1));
            vkdnnConvolutionFwdAlgoPerf_t perf{};
            int returned = 0;
            OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, x.p, fd, f.p, cd, yd, y.p, 1, &returned, &perf, nullptr, 0));
            REQUIRE(returned == 1);
            y.put(std::vector<float>(y.size, NAN));
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, perf.algo, nullptr, 0, &zero, yd, y.p));
            check(y.get(), reference, alpha, zero);
        }
        compare(false);
        const auto finiteInput = input;
        const auto finiteFilters = filters;
        input.back() = NAN;
        filters.back() = NAN;
        compare(true);
        input = finiteInput;
        filters = finiteFilters;
        input[area - 1] = std::numeric_limits<float>::infinity();
        filters.back() = -std::numeric_limits<float>::infinity();
        compare(true);

        // Rows 0 and 1 map to patch rows 1 and 2 in the top tile, so their transform sum overflows.
        std::fill(input.begin(), input.end(), 0.f);
        std::fill(filters.begin(), filters.end(), 0.f);
        const float huge = std::ldexp(1.f, 127);
        input[1] = huge;
        input[w + 1] = huge;
        for (int oc = 0; oc < k; ++oc) { filters[oc * c * 9 + 4] = 0.25f; }
        compare(false);
        std::printf("REGISTER_TILE PASS n=%d c=%d k=%d h=%d w=%d\n", n, c, k, h, w);
    }
    return 0;
}
template <int width, int planes = 3>
void checkRgbWindow(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int n = 2, h = 16, w = 32, k = 35, area = h * w;
    set(xd, n, planes, h, w);
    set(yd, n, k, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, planes, width, width));
    OK(vkdnnSetConvolution2dDescriptor(cd, width / 2, width / 2, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer f(k * planes * width * width, 3), grad(n * k * area, 5), dx(n * planes * area, 7);
    std::vector<float> weights(f.size), dy(grad.size);
    for (int i = 0; i < f.size; i++)
    {
        weights[i] = float(i % 7 - 3) / 4;
    }
    for (int i = 0; i < grad.size; i++)
    {
        dy[i] = float(i % 11 - 5) / 8;
    }
    grad.put(dy);
    constexpr float alpha = 1.25f;
    for (float beta : { 0.f, 0.5f })
    {
        f.put(weights);
        dx.put(std::vector<float>(dx.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, grad.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, dx.p));
        auto result = dx.get();
        for (int i = 0; i < dx.size; i++)
        {
            int b = i / (planes * area), c = i / area % planes;
            double sum = 0;
            for (int channel = 0; channel < k; channel++)
            {
                for (int y = 0; y < width; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        int row = i / w % h + width / 2 - y, col = i % w + width / 2 - x;
                        if (row >= 0 && row < h && col >= 0 && col < w)
                        {
                            sum += weights[(channel * planes + c) * width * width + y * width + x] * dy[(b * k + channel) * area + row * w + col];
                        }
                    }
                }
            }
            REQUIRE(result[i] == alpha * sum + 2 * beta);
        }
    }
    Buffer input(n * planes * area, 9);
    std::vector<float> image(input.size);
    for (int i = 0; i < input.size; i++) { image[i] = float(i % 9 - 4) / 4; }
    input.put(image);
    for (float beta : { 0.f, 0.5f })
    {
        f.put(std::vector<float>(f.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, grad.p, cd, width == 3 ? VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32 : VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8, nullptr, 0, &beta, fd, f.p));
        auto filter = f.get();
        for (int i = 0; i < f.size; i++)
        {
            int channel = i / (planes * width * width), c = i / (width * width) % planes, fy = i / width % width, fx = i % width;
            double sum = 0;
            for (int j = 0; j < n * area; j++)
            {
                int row = j / w % h + fy - width / 2, col = j % w + fx - width / 2, b = j / area;
                if (row >= 0 && row < h && col >= 0 && col < w)
                {
                    sum += image[(b * planes + c) * area + row * w + col] * dy[(b * k + channel) * area + j % area];
                }
            }
            REQUIRE(filter[i] == alpha * sum + 2 * beta);
        }
    }

    // A nonfinite weight affects only pixels where its tap is inside the gradient plane.
    weights[0] = NAN;
    f.put(weights);
    const float zero = 0;
    OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, grad.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &zero, xd, dx.p));
    auto result = dx.get();
    for (int i = 0; i < dx.size; i++)
    {
        bool affected = i / area % planes == 0 && i / w % h + width / 2 < h && i % w + width / 2 < w;
        REQUIRE(std::isnan(result[i]) == affected);
    }
}

void checkAlignedRgbFilter(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int n = 8, h = 64, w = 128, k = 35, area = h * w;
    set(xd, n, 3, h, w);
    set(yd, n, k, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, 3, 5, 5));
    OK(vkdnnSetConvolution2dDescriptor(cd, 2, 2, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer x(n * 3 * area, 4), dy(n * k * area, 8), dw(k * 3 * 25, 3);
    x.put(std::vector<float>(x.size, 1.f));
    std::vector<float> grad(dy.size, 1.f);
    // Opposite corners exercise both halos and the last partial group of channels.
    grad[0] = NAN;
    grad.back() = NAN;
    dy.put(grad);
    const float alpha = 1.25f;
    for (float beta : { 0.f, -0.5f })
    {
        dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8, nullptr, 0, &beta, fd, dw.p));
        auto result = dw.get();
        for (int i = 0; i < dw.size; i++)
        {
            int channel = i / 75, row = i / 5 % 5 - 2, col = i % 5 - 2;
            bool bad = (channel == 0 && row >= 0 && col >= 0) || (channel == k - 1 && row <= 0 && col <= 0);
            if (bad) { REQUIRE(std::isnan(result[i])); }
            else
            {
                REQUIRE(result[i] == alpha * n * (h - std::abs(row)) * (w - std::abs(col)) + 2 * beta);
            }
        }
    }
}
template <int kh, int kw, int sw, int groups = 1, int dilation = 1>
void checkValidRectGradient(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int n = 17, c = 19 * groups, k = 35 * groups, h = 18, w = 21;
    constexpr int lastY = (kh - 1) * dilation, lastX = (kw - 1) * dilation;
    constexpr int oh = (h - lastY - 1) / 2 + 1, ow = (w - lastX - 1) / sw + 1;
    set(xd, n, c, h, w);
    set(yd, n, k, oh, ow);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c / groups, kh, kw));
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 2, sw, dilation, dilation, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    OK(vkdnnSetConvolutionGroupCount(cd, groups));
    Buffer weights(k * (c / groups) * kh * kw, 3), dy(n * k * oh * ow, 5), dx(n * c * h * w, 7);
    std::vector<float> filter(weights.size, 0.f), grad(dy.size);
    std::vector<double> ref(dx.size);
    // A single last tap leaves unsampled stride phases and trailing input rows at zero.
    filter.back() = 1.f;
    for (int b = 0; b < n; ++b)
    {
        for (int y = 0; y < oh; ++y)
        {
            for (int x = 0; x < ow; ++x)
            {
                float value = float((b + y + x) % 11 + 1);
                grad[((b * k + k - 1) * oh + y) * ow + x] = value;
                ref[((b * c + c - 1) * h + 2 * y + lastY) * w + sw * x + lastX] = value;
            }
        }
    }
    weights.put(filter);
    dy.put(grad);
    constexpr float alpha = 1.25f;
    for (float beta : { 0.f, -0.5f })
    {
        dx.put(std::vector<float>(dx.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, dx.p));
        check(dx.get(), ref, alpha, beta);
    }
    // The same last tap maps the sampled input sites back to the final output channel.
    dx.put(std::vector<float>(ref.begin(), ref.end()));
    const std::vector<double> forward(grad.begin(), grad.end());
    for (float beta : { 0.f, -0.5f })
    {
        dy.put(std::vector<float>(dy.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionForward(handle, &alpha, xd, dx.p, fd, weights.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, dy.p));
        check(dy.get(), forward, alpha, beta);
    }
    OK(vkdnnSetConvolutionGroupCount(cd, 1));
}
void checkLocalDxWeights(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int n = 8, h = 8, c = 128, k = 144, area = h * h;
    set(xd, n, c, h, h);
    set(yd, n, k, h, h);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer weights(k * c * 9, 3), dy(n * k * area, 5), dx(n * c * area, 7);
    std::vector<float> filter(weights.size, 0.f);
    // A single top-left tap in the last panel must not affect the bottom or right edge.
    filter[((k - 1) * c + c - 3) * 9] = NAN;
    weights.put(filter);
    dy.put(std::vector<float>(dy.size, 1.f));
    const float alpha = 1.25f;
    for (float beta : { 0.f, -0.5f })
    {
        dx.put(std::vector<float>(dx.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, dx.p));
        auto result = dx.get();
        for (int i = 0; i < dx.size; i++)
        {
            bool bad = i / area % c == c - 3 && i % h < h - 1 && i / h % h < h - 1;
            if (bad) { REQUIRE(std::isnan(result[i])); }
            else
            {
                REQUIRE(result[i] == 2 * beta);
            }
        }
    }
}
void checkComponentPanels(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int c = 16, k = 24, h = 8, w = 12, area = h * w;
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    // Three and six blocks use single-block partitions. Twelve blocks use groups of four.
    for (int n : { 4, 8, 16 })
    {
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        Buffer x(n * c * area, 3), dy(n * k * area, 5), dw(k * c * 9, 7);
        std::vector<float> input(x.size), grad(dy.size);
        for (int i = 0; i < x.size; i++)
        {
            input[i] = float(i % 17 - 8) / 8;
        }
        for (int i = 0; i < dy.size; i++)
        {
            grad[i] = float(i % 13 - 6) / 8;
        }
        x.put(input);
        const float alpha = 1.25f;
        for (float beta : { 0.f, -0.5f })
        {
            if (beta != 0)
            {
                grad.back() = NAN;
            }
            dy.put(grad);
            dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, fd, dw.p));
            auto result = dw.get();
            for (int i = 0; i < dw.size; i++)
            {
                int oc = i / 9 / c, ic = i / 9 % c, fy = i / 3 % 3 - 1, fx = i % 3 - 1;
                double sum = 0;
                for (int j = 0; j < n * area; j++)
                {
                    int row = j / w % h + fy, col = j % w + fx, b = j / area;
                    if (row >= 0 && row < h && col >= 0 && col < w)
                    {
                        sum += input[(b * c + ic) * area + row * w + col] * grad[(b * k + oc) * area + j % area];
                    }
                }
                if (std::isnan(sum)) { REQUIRE(std::isnan(result[i])); }
                else
                {
                    REQUIRE(result[i] == alpha * sum + 2 * beta);
                }
            }
        }
    }
}
void checkProductPanels(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int c = 128, k = 128, h = 8, w = 8, area = h * w;
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    // Check single and multiple partitions, with NaN confined to one gradient channel.
    for (int n : { 8, 16, 32 })
    {
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        Buffer x(n * c * area, 3), dy(n * k * area, 5), dw(k * c * 9, 7);
        std::vector<float> input(x.size), grad(dy.size);
        for (int i = 0; i < x.size; i++)
        {
            input[i] = float(i % 17 - 8) / 8;
        }
        for (int i = 0; i < dy.size; i++)
        {
            grad[i] = float(i % 13 - 6) / 8;
        }
        x.put(input);
        const float alpha = 1.25f;
        for (float beta : { 0.f, -0.5f })
        {
            if (beta != 0)
            {
                grad.back() = NAN;
            }
            dy.put(grad);
            dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, fd, dw.p));
            auto result = dw.get();
            // Sample the other filters and check every tap of the channel containing the NaN.
            for (int i = 0; i < dw.size; i++)

            {
                if (i < (k - 1) * c * 9 && i % 127 != 0)
                {
                    continue;
                }
                int oc = i / 9 / c, ic = i / 9 % c, fy = i / 3 % 3 - 1, fx = i % 3 - 1;
                double sum = 0;
                for (int j = 0; j < n * area; j++)
                {
                    int row = j / w % h + fy, col = j % w + fx, b = j / area;
                    if (row >= 0 && row < h && col >= 0 && col < w)
                    {
                        sum += input[(b * c + ic) * area + row * w + col] * grad[(b * k + oc) * area + j % area];
                    }
                }
                if (std::isnan(sum)) { REQUIRE(std::isnan(result[i])); }
                else
                {
                    REQUIRE(result[i] == alpha * sum + 2 * beta);
                }
            }
        }
    }
}
void checkResidueTiles(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    // Dilation residues at the top left corner must not leak into adjacent tiles.
    constexpr int c = 65, h = 23, w = 25, area = h * w;
    set(xd, 1, c, h, w);
    set(yd, 1, c, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, c, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 2, 2, 1, 1, 2, 2, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer x(c * area, 3), f(c * c * 9, 5), y(c * area, 7);
    std::vector<float> input(x.size), weights(f.size);
    for (int i = 0; i < x.size; ++i) { input[i] = float(i % 17 - 8) / 8; }
    for (int j = 0; j < c; ++j) { weights[(j * c + j) * 9 + 4] = 1; }
    input.front() = NAN;
    x.put(input);
    f.put(weights);
    const float alpha = 1.25f, beta = -0.5f;
    for (bool back : { false, true })
    {
        y.put(std::vector<float>(y.size, 2));
        if (back) { OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, x.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, y.p)); }
        else
        {
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, y.p));
        }
        auto result = y.get();
        for (int i = 0; i < y.size; ++i)
        {
            int row = i % area / w, col = i % w;
            if ((row == 0 || row == 2) && (col == 0 || col == 2)) { REQUIRE(std::isnan(result[i])); }
            else
            {
                REQUIRE(std::abs(result[i] - (alpha * input[i] + 2 * beta)) < 0.0002f);
            }
        }
    }
}
void checkNarrowTiles(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    // Check an unaligned channel count and a partial edge tile.
    constexpr int c = 19, h = 23, w = 36, area = h * w;
    set(xd, 1, c, h, w);
    set(yd, 1, c, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, c, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer x(c * area, 4), f(c * c * 9, 5), y(c * area, 8);
    std::vector<float> input(x.size), weights(f.size);
    for (int i = 0; i < x.size; ++i) { input[i] = float(i % 17 - 8) / 8; }
    for (int j = 0; j < c; ++j) { weights[(j * c + j) * 9 + 4] = 1; }
    input.front() = NAN;
    x.put(input);
    f.put(weights);
    const float alpha = 1.25f, beta = -0.5f;
    for (bool back : { false, true })
    {
        y.put(std::vector<float>(y.size, 2));
        if (back) { OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, f.p, yd, x.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, y.p)); }
        else
        {
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, yd, y.p));
        }
        auto result = y.get();
        for (int i = 0; i < y.size; ++i)
        {
            int row = i % area / w, col = i % w;
            if ((row == 0 || row == 1) && (col == 0 || col == 1)) { REQUIRE(std::isnan(result[i])); }
            else
            {
                REQUIRE(std::abs(result[i] - (alpha * input[i] + 2 * beta)) < 0.0002f);
            }
        }
    }
}
void checkBatchFilter(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    // Uneven spatial tiles and channel tails on both sides of a group boundary.
    constexpr int n = 11, groups = 2, inputs = 13, outputs = 19, c = inputs * groups, k = outputs * groups;
    constexpr int h = 15, w = 11, kh = 3, kw = 2, oh = 7, ow = 9;
    set(xd, n, c, h, w);
    set(yd, n, k, oh, ow);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, inputs, kh, kw));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 0, 2, 1, 2, 2, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    OK(vkdnnSetConvolutionGroupCount(cd, groups));
    Buffer x(n * c * h * w, 1), dy(n * k * oh * ow, 3), dw(k * inputs * kh * kw, 5);
    std::vector<float> input(x.size), grad(dy.size);
    for (int i = 0; i < x.size; ++i) { input[i] = float(i % 17 - 8) / 16; }
    for (int i = 0; i < dy.size; ++i) { grad[i] = float(i % 23 - 11) / 16; }
    x.put(input);
    dy.put(grad);
    std::vector<double> ref(dw.size);
    for (int t = 0; t < dw.size; ++t)
    {
        const int oc = t / (inputs * kh * kw);
        const int ic = oc / outputs * inputs + t / (kh * kw) % inputs;
        for (int b = 0; b < n; ++b)
        {
            for (int j = 0; j < oh * ow; ++j)
            {
                const int row = j / ow * 2 + t / kw % kh * 2 - 1, col = j % ow + t % kw * 2;
                if (row < 0 || row >= h) { continue; }
                ref[t] += input[((b * c + ic) * h + row) * w + col] * grad[(b * k + oc) * oh * ow + j];
            }
        }
    }
    constexpr float alpha = 1.25f;
    for (float beta : { 0.f, -0.5f })
    {
        dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, dw.p));
        check(dw.get(), ref, alpha, beta);
    }
    OK(vkdnnSetConvolutionGroupCount(cd, 1));
}
void checkStridePairs(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    // Ignore invalid taps along the top and left edges for both the image and filter.
    constexpr int c = 20, k = 36, h = 32, w = 32, n = 4;
    set(xd, n, c, h * 2, w * 2);
    set(yd, n, k, h, w);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 4, 4));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer x(n * c * h * w * 4, 4), f(k * c * 16, 8), y(n * k * h * w, 12);
    std::vector<float> input(x.size, 1), weights(f.size, 0), gradient(y.size, 1);
    x.put(input);
    weights.front() = NAN;
    f.put(weights);
    const float alpha = 1, beta = -0.5f;
    y.put(std::vector<float>(y.size, 2));
    OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, f.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, y.p));
    auto result = y.get();
    for (int i = 0; i < y.size; i++)
    {
        if (i / (h * w) % k == 0 && i / w % h > 0 && i % w > 0) { REQUIRE(std::isnan(result[i])); }
        else
        {
            REQUIRE(result[i] == -1);
        }
    }
    gradient.front() = NAN;
    y.put(gradient);
    f.put(std::vector<float>(f.size, 2));
    OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, y.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, f.p));
    auto dw = f.get();
    for (int i = 0; i < f.size; ++i)
    {
        int row = i / 4 % 4, col = i % 4;
        if (i < c * 16 && row > 0 && col > 0) { REQUIRE(std::isnan(dw[i])); }
        else
        {
            REQUIRE(dw[i] == n * (h - int(row == 0 || row == 3)) * (w - int(col == 0 || col == 3)) - 1);
        }
    }
}
void checkWideFilterPanels(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int c = 65, k = 71, h = 23, w = 25, area = h * w;
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    // Check single and multiple partitions, with NaN confined to one gradient channel.
    for (int n : { 8, 24 })
    {
        set(xd, n, c, h, w);
        set(yd, n, k, h, w);
        Buffer x(n * c * area, 3), dy(n * k * area, 5), dw(k * c * 9, 7);
        std::vector<float> input(x.size), grad(dy.size);
        for (int i = 0; i < x.size; i++)
        {
            input[i] = float(i % 17 - 8) / 8;
        }
        for (int i = 0; i < dy.size; i++)
        {
            grad[i] = float(i % 13 - 6) / 8;
        }
        x.put(input);
        const float alpha = 1.25f;
        for (float beta : { 0.f, -0.5f })
        {
            if (beta != 0)
            {
                grad.back() = NAN;
            }
            dy.put(grad);
            dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, fd, dw.p));
            auto result = dw.get();
            // Sample the other filters and check every tap of the channel containing the NaN.
            for (int i = 0; i < dw.size; i++)

            {
                if (i < (k - 1) * c * 9 && i % 127 != 0)
                {
                    continue;
                }
                int oc = i / 9 / c, ic = i / 9 % c, fy = i / 3 % 3 - 1, fx = i % 3 - 1;
                double sum = 0;
                for (int j = 0; j < n * area; j++)
                {
                    int row = j / w % h + fy, col = j % w + fx, b = j / area;
                    if (row >= 0 && row < h && col >= 0 && col < w)
                    {
                        sum += input[(b * c + ic) * area + row * w + col] * grad[(b * k + oc) * area + j % area];
                    }
                }
                if (std::isnan(sum)) { REQUIRE(std::isnan(result[i])); }
                else
                {
                    REQUIRE(std::abs(result[i] - (alpha * sum + 2 * beta)) <= 0.0002 + 0.003 * std::abs(alpha * sum + 2 * beta));
                }
            }
        }
    }
}
void checkStrideDwCancellation(vkdnnHandle_t handle, vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, vkdnnFilterDescriptor_t fd, vkdnnConvolutionDescriptor_t cd)
{
    constexpr int n = 8, h = 64, c = 64, k = 128, oh = h / 2;
    set(xd, n, c, h, h);
    set(yd, n, k, oh, oh);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, c, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    Buffer x(n * c * h * h, 3), dy(n * k * oh * oh, 5), dw(k * c * 9, 7);
    std::vector<float> input(x.size), grad(dy.size);
    input[h * h + h + 1] = 1073741824.f;
    input[h * h + h + 3] = 1.f;
    grad[oh * oh + oh + 1] = 1.f;
    x.put(input);
    dy.put(grad);
    const float alpha = 1.25f;
    for (float beta : { 0.f, -.5f })
    {
        dw.put(std::vector<float>(dw.size, beta == 0 ? NAN : 2.f));
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, x.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1, nullptr, 0, &beta, fd, dw.p));
        REQUIRE(dw.get()[(c + 1) * 9 + 2] == alpha + beta * 2);
    }
}
int main(int argc, char** argv)
{
    int devices = 0;
    auto status = vkGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && !devices)) { return 77; }
    RT(status);
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    vkdnnHandle_t handle;
    OK(vkdnnCreate(&handle));
    vkdnnTensorDescriptor_t xd, yd, bd, wrong;
    vkdnnFilterDescriptor_t fd;
    vkdnnConvolutionDescriptor_t cd;
    vkdnnPoolingDescriptor_t pd;
    OK(vkdnnCreateTensorDescriptor(&xd));
    OK(vkdnnCreateTensorDescriptor(&yd));
    OK(vkdnnCreateTensorDescriptor(&bd));
    OK(vkdnnCreateTensorDescriptor(&wrong));
    OK(vkdnnCreateFilterDescriptor(&fd));
    OK(vkdnnCreateConvolutionDescriptor(&cd));
    const bool pointDw = argc == 2 && std::strcmp(argv[1], "--point-dw-subgroup") == 0;
    const bool pointPanel = argc == 2 && std::strcmp(argv[1], "--point-panel") == 0;
    const bool registerTile = argc == 2 && std::strcmp(argv[1], "--register-tile") == 0;
    if (pointDw || pointPanel || registerTile)
    {
        int result = 0;
        if (registerTile) { result = registerTileTest(handle, xd, yd, fd, cd); }
        else if (pointPanel) { result = pointPanelTest(handle, xd, yd, fd, cd); }
        else
        {
            result = pointDwSubgroupTest(handle, xd, yd, fd, cd);
        }
        OK(vkdnnDestroyConvolutionDescriptor(cd));
        OK(vkdnnDestroyFilterDescriptor(fd));
        OK(vkdnnDestroyTensorDescriptor(wrong));
        OK(vkdnnDestroyTensorDescriptor(bd));
        OK(vkdnnDestroyTensorDescriptor(yd));
        OK(vkdnnDestroyTensorDescriptor(xd));
        OK(vkdnnDestroy(handle));
        return result;
    }
    checkPointBatch<33, 35, 64>(handle, xd, yd, fd, cd);
    checkPointBatch<129, 51, 128>(handle, xd, yd, fd, cd);
    checkGroupedPointFilter<19, 37, 11>(handle, xd, yd, fd, cd);
    checkGroupedPointFilter<65, 67, 11>(handle, xd, yd, fd, cd);
    checkGroupedPointFilter<9, 11, 159>(handle, xd, yd, fd, cd);
    checkGroupedPointFilter<7, 11, 32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP>(handle, xd, yd, fd, cd);
    checkRgbWindow<3, 1>(handle, xd, yd, fd, cd);
    checkRgbWindow<3>(handle, xd, yd, fd, cd);
    checkRgbWindow<5>(handle, xd, yd, fd, cd);
    checkAlignedRgbFilter(handle, xd, yd, fd, cd);
    checkValidRectGradient<3, 3, 2, 2>(handle, xd, yd, fd, cd);
    checkValidRectGradient<5, 3, 1>(handle, xd, yd, fd, cd);
    checkValidRectGradient<7, 1, 2>(handle, xd, yd, fd, cd);
    checkValidRectGradient<6, 5, 1, 2>(handle, xd, yd, fd, cd);
    checkValidRectGradient<5, 5, 2, 3, 2>(handle, xd, yd, fd, cd);
    checkLocalDxWeights(handle, xd, yd, fd, cd);
    checkProductPanels(handle, xd, yd, fd, cd);
    checkResidueTiles(handle, xd, yd, fd, cd);
    checkNarrowTiles(handle, xd, yd, fd, cd);
    checkBatchFilter(handle, xd, yd, fd, cd);
    checkStridePairs(handle, xd, yd, fd, cd);
    checkWideFilterPanels(handle, xd, yd, fd, cd);
    checkComponentPanels(handle, xd, yd, fd, cd);
    checkStrideDwCancellation(handle, xd, yd, fd, cd);
    OK(vkdnnCreatePoolingDescriptor(&pd));
    set(wrong, 1, 1, 1, 1);
    {
        constexpr int channels = 16, filters = 144, height = 8, width = 16;
        set(xd, 1, channels, height, width);
        set(yd, 1, filters, height / 2, width / 2);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, filters, channels, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> weights(filters * channels * 9, 1), gradient(filters * height * width / 4, 1);
        weights[((filters - 1) * channels) * 9] = NAN;
        gradient.back() = NAN;
        Buffer filter(weights.size()), dy(gradient.size()), dx(channels * height * width);
        filter.put(weights);
        dy.put(gradient);
        const float one = 1, zero = 0;
        OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter.p, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_1, nullptr, 0, &zero, xd, dx.p));
        auto values = dx.get();
        for (int c = 0; c < channels; ++c)
        {
            for (int y = 0; y < height; ++y)
            {
                for (int x = 0; x < width; ++x)
                {
                    float expected = 0;
                    for (int ky = 0; ky < 3; ++ky)
                    {
                        for (int kx = 0; kx < 3; ++kx)
                        {
                            int row = y + 1 - ky, col = x + 1 - kx;
                            if (row < 0 || col < 0 || row >= height || col >= width || row % 2 || col % 2) { continue; }
                            if ((!c && !ky && !kx) || (row == height - 2 && col == width - 2)) { expected = NAN; }
                            else
                            {
                                expected += filters;
                            }
                        }
                    }
                    float value = values[(c * height + y) * width + x];
                    REQUIRE(std::isnan(expected) ? std::isnan(value) : value == expected);
                }
            }
        }
    }
    {
        set(xd, 2, 3, 5, 7);
        set(yd, 2, 5, 5, 7);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 5, 3, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(210), weights(135), output(350), dx(210), dw(135);
        std::vector<float> source(210), filter(135), gradient(350), initialDx(210, -3), initialDw(135, 7);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 19) - 9) * 0.03f; }
        for (size_t index = 0; index < filter.size(); ++index) { filter[index] = float(int(index % 13) - 6) * 0.02f; }
        for (size_t index = 0; index < gradient.size(); ++index) { gradient[index] = float(int(index % 23) - 11) * 0.04f; }
        auto checkResults = [](const auto* results, int count, int minimum)
        {
            REQUIRE(count >= minimum);
            for (int index = 0; index < count; ++index)
            {
                REQUIRE(results[index].status == VKDNN_STATUS_SUCCESS);
                REQUIRE(std::isfinite(results[index].time) && results[index].time > 0);
                REQUIRE(results[index].memory == 0);
                if (index) { REQUIRE(results[index - 1].time <= results[index].time); }
                for (int previous = 0; previous < index; ++previous) { REQUIRE(results[index].algo != results[previous].algo); }
            }
        };
        for (int pass = 0; pass < 2; ++pass)
        {
            source[0] += 0.1f;
            input.put(source);
            weights.put(filter);
            output.put(gradient);
            dx.put(initialDx);
            dw.put(initialDw);
            vkdnnConvolutionFwdAlgoPerf_t forwardResults[16]{};
            vkdnnConvolutionBwdDataAlgoPerf_t dataResults[16]{};
            vkdnnConvolutionBwdFilterAlgoPerf_t filterResults[16]{};
            int forwardCount = -1, dataCount = -1, filterCount = -1;
            RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
            OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, input.p, fd, weights.p, cd, yd, output.p, 16, &forwardCount, forwardResults, nullptr, 0));
            OK(vkdnnFindConvolutionBackwardDataAlgorithmEx(handle, fd, weights.p, yd, output.p, cd, xd, dx.p, 16, &dataCount, dataResults, nullptr, 0));
            OK(vkdnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, input.p, yd, output.p, cd, fd, dw.p, 16, &filterCount, filterResults, nullptr, 0));
            RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
            checkResults(forwardResults, forwardCount, 8);
            checkResults(dataResults, dataCount, 9);
            checkResults(filterResults, filterCount, 15);
            for (int index = 0; index < dataCount; ++index)
            {
                bool atomic = dataResults[index].algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_0;
                REQUIRE(dataResults[index].determinism == (atomic ? VKDNN_NON_DETERMINISTIC : VKDNN_DETERMINISTIC));
            }
            for (int index = 0; index < filterCount; ++index)
            {
                bool atomic = filterResults[index].algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0 || filterResults[index].algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3;
                REQUIRE(filterResults[index].determinism == (atomic ? VKDNN_NON_DETERMINISTIC : VKDNN_DETERMINISTIC));
            }
            REQUIRE(input.get() == source && weights.get() == filter && output.get() == gradient);
            REQUIRE(dx.get() == initialDx && dw.get() == initialDw);
            for (int index = 0; index < forwardCount; ++index) { std::printf("FIND_FORWARD,pass=%d,algo=%d,ms=%.6f\n", pass, int(forwardResults[index].algo), forwardResults[index].time); }
            float one = 1, zero = 0;
            for (int index = 0; index < forwardCount; ++index) { OK(vkdnnConvolutionForward(handle, &one, xd, input.p, fd, weights.p, cd, forwardResults[index].algo, nullptr, 0, &zero, yd, output.p)); }
            output.put(gradient);
            OK(vkdnnConvolutionBackwardData(handle, &one, fd, weights.p, yd, output.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &zero, xd, dx.p));
            auto expectedDx = dx.get();
            OK(vkdnnConvolutionBackwardFilter(handle, &one, xd, input.p, yd, output.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &zero, fd, dw.p));
            auto expectedDw = dw.get();
            for (int index = 0; index < dataCount; ++index)
            {
                OK(vkdnnConvolutionBackwardData(handle, &one, fd, weights.p, yd, output.p, cd, dataResults[index].algo, nullptr, 0, &zero, xd, dx.p));
                auto actual = dx.get();
                for (size_t element = 0; element < actual.size(); ++element) { REQUIRE(std::abs(actual[element] - expectedDx[element]) < 0.00001f); }
            }
            for (int index = 0; index < filterCount; ++index)
            {
                OK(vkdnnConvolutionBackwardFilter(handle, &one, xd, input.p, yd, output.p, cd, filterResults[index].algo, nullptr, 0, &zero, fd, dw.p));
                auto actual = dw.get();
                for (size_t element = 0; element < actual.size(); ++element) { REQUIRE(std::abs(actual[element] - expectedDw[element]) < 0.00001f); }
            }
            int truncated = -1;
            OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, input.p, fd, weights.p, cd, yd, output.p, 1, &truncated, forwardResults, nullptr, 0));
            REQUIRE(truncated == 1);
            truncated = 123;
            REQUIRE(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, nullptr, fd, weights.p, cd, yd, output.p, 1, &truncated, forwardResults, nullptr, 0) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(truncated == 123);
            REQUIRE(vkdnnFindConvolutionBackwardDataAlgorithmEx(handle, fd, nullptr, yd, output.p, cd, xd, dx.p, 1, &truncated, dataResults, nullptr, 0) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(truncated == 123);
            REQUIRE(vkdnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, nullptr, yd, output.p, cd, fd, dw.p, 1, &truncated, filterResults, nullptr, 0) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(truncated == 123);
            if (pass == 1)
            {
                filter[0] = NAN;
                weights.put(filter);
                OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, input.p, fd, weights.p, cd, yd, output.p, 16, &forwardCount, forwardResults, nullptr, 0));
                OK(vkdnnFindConvolutionBackwardDataAlgorithmEx(handle, fd, weights.p, yd, output.p, cd, xd, dx.p, 16, &dataCount, dataResults, nullptr, 0));
                checkResults(forwardResults, forwardCount, 5);
                checkResults(dataResults, dataCount, 5);
            }
        }
        std::puts("PASS: three Find functions execute real candidates, fresh calls, sorted timings, truncation, offsets, preserved buffers and asynchronous mode");
    }
    for (int shape = 0; shape < 6; ++shape)
    {
        int batch = 2, channels = 3, filters = 5, height = 11, width = 13, taps = 3, stride = 1, padding = 1;
        if (shape == 1) { padding = 0; }
        if (shape >= 2)
        {
            batch = 50;
            channels = 50;
            filters = 50;
            height = width = 32 >> (shape - 2);
            if (shape == 5)
            {
                channels = 3;
                height = width = 128;
                taps = 5;
                stride = padding = 2;
            }
        }
        int outputHeight = (height + 2 * padding - taps) / stride + 1;
        int outputWidth = (width + 2 * padding - taps) / stride + 1;
        set(xd, batch, channels, height, width);
        set(yd, batch, filters, outputHeight, outputWidth);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, filters, channels, taps, taps));
        OK(vkdnnSetConvolution2dDescriptor(cd, padding, padding, stride, stride, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(batch * channels * height * width), filter(filters * channels * taps * taps), output(batch * filters * outputHeight * outputWidth);
        std::vector<float> source(input.size), weights(filter.size), initial(output.size, 2);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 97) - 48) * 0.01f; }
        for (size_t index = 0; index < weights.size(); ++index) { weights[index] = float(int(index % 29) - 14) * 0.01f; }
        input.put(source);
        filter.put(weights);
        float alpha = 1.25f, beta = -0.5f;
        output.put(initial);
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        auto reference = output.get();
        if (shape < 2)
        {
            for (auto algorithm : { VKDNN_CONVOLUTION_FWD_ALGO_FFT, VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING })
            {
                output.put(initial);
                OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd, algorithm, nullptr, 0, &beta, yd, output.p));
                auto actual = output.get();
                for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - reference[index]) < 0.0001f); }
            }
            output.put(reference);
            Buffer baselineDx(input.size), trialDx(input.size), baselineDw(filter.size), trialDw(filter.size);
            baselineDx.put(std::vector<float>(input.size, 2));
            baselineDw.put(std::vector<float>(filter.size, 2));
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, filter.p, yd, output.p, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, baselineDx.p));
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, output.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, baselineDw.p));
            auto expectedDx = baselineDx.get(), expectedDw = baselineDw.get();
            for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT, VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING })
            {
                trialDx.put(std::vector<float>(input.size, 2));
                OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, filter.p, yd, output.p, cd, algorithm, nullptr, 0, &beta, xd, trialDx.p));
                auto actual = trialDx.get();
                for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expectedDx[index]) < 0.0001f); }
            }
            for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD })
            {
                trialDw.put(std::vector<float>(filter.size, 2));
                OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, output.p, cd, algorithm, nullptr, 0, &beta, fd, trialDw.p));
                auto actual = trialDw.get();
                for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expectedDw[index]) < 0.0005f); }
            }
        }
        if (shape >= 2)
        {
            vkdnnConvolutionFwdAlgoPerf_t forwardResults[16]{};
            vkdnnConvolutionBwdDataAlgoPerf_t dataResults[16]{};
            vkdnnConvolutionBwdFilterAlgoPerf_t filterResults[16]{};
            int count = 0;
            OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, xd, input.p, fd, filter.p, cd, yd, output.p, 16, &count, forwardResults, nullptr, 0));
            REQUIRE(count >= 3);
            for (int index = 0; index < count; ++index)
            {
                REQUIRE(std::isfinite(forwardResults[index].time) && forwardResults[index].time > 0);
                std::printf("FIND_SHAPE,op=fwd,h=%d,algo=%d,ms=%.6f\n", height, int(forwardResults[index].algo), forwardResults[index].time);
            }
            OK(vkdnnFindConvolutionBackwardDataAlgorithmEx(handle, fd, filter.p, yd, output.p, cd, xd, input.p, 16, &count, dataResults, nullptr, 0));
            REQUIRE(count >= 1);
            for (int index = 0; index < count; ++index)
            {
                REQUIRE(std::isfinite(dataResults[index].time) && dataResults[index].time > 0);
                std::printf("FIND_SHAPE,op=dx,h=%d,algo=%d,ms=%.6f\n", height, int(dataResults[index].algo), dataResults[index].time);
            }
            OK(vkdnnFindConvolutionBackwardFilterAlgorithmEx(handle, xd, input.p, yd, output.p, cd, fd, filter.p, 16, &count, filterResults, nullptr, 0));
            REQUIRE(count >= 2);
            for (int index = 0; index < count; ++index)
            {
                REQUIRE(std::isfinite(filterResults[index].time) && filterResults[index].time > 0);
                std::printf("FIND_SHAPE,op=dw,h=%d,algo=%d,ms=%.6f\n", height, int(filterResults[index].algo), filterResults[index].time);
            }
            REQUIRE(input.get() == source && filter.get() == weights && output.get() == reference);
        }
        for (auto algorithm : { VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, VKDNN_CONVOLUTION_FWD_ALGO_GEMM, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED })
        {
            if (taps != 3 && algorithm == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED) { continue; }
            size_t workspace = SIZE_MAX;
            OK(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, algorithm, &workspace));
            REQUIRE(workspace == 0);
            output.put(initial);
            OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd, algorithm, nullptr, 0, &beta, yd, output.p));
            auto actual = output.get();
            float maxError = 0;
            for (size_t index = 0; index < actual.size(); ++index)
            {
                float error = std::abs(actual[index] - reference[index]);
                REQUIRE(std::isfinite(actual[index]) && error < 0.0002f);
                maxError = std::max(maxError, error);
            }
            if (shape >= 2)
            {
                float one = 1, zero = 0;
                RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
                for (int warmup = 0; warmup < 5; ++warmup) { OK(vkdnnConvolutionForward(handle, &one, xd, input.p, fd, filter.p, cd, algorithm, nullptr, 0, &zero, yd, output.p)); }
                RT(vkDeviceSynchronize());
                for (int repeat = 0; repeat < 3; ++repeat)
                {
                    auto start = std::chrono::steady_clock::now();
                    for (int iteration = 0; iteration < 20; ++iteration) { OK(vkdnnConvolutionForward(handle, &one, xd, input.p, fd, filter.p, cd, algorithm, nullptr, 0, &zero, yd, output.p)); }
                    RT(vkDeviceSynchronize());
                    double microseconds = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20;
                    std::printf("FORWARD_COMPARE,h=%d,c=%d,k=%d,algo=%d,repeat=%d,us=%.3f,max_error=%.8f\n", height, channels, filters, int(algorithm), repeat, microseconds, maxError);
                }
                RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
            }
        }
        if (shape == 5)
        {
            std::vector<float> gradient(output.size, 0.f);
            gradient[0] = .5f;
            gradient[(49 * 50 + 49) * 64 * 64 + 63 * 64 + 63] = -.25f;
            output.put(gradient);
            Buffer firstDw(filter.size);
            float one = 1, zero = 0;
            OK(vkdnnConvolutionBackwardFilter(handle, &one, xd, input.p, yd, output.p, cd,
                VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64, nullptr, 0, &zero, fd, firstDw.p));
            auto actual = firstDw.get();
            for (int k = 0; k < 50; ++k)
            {
                for (int c = 0; c < 3; ++c)
                {
                    for (int r = 0; r < 5; ++r)
                    {
                        for (int s = 0; s < 5; ++s)
                        {
                            double expected = 0;
                            if (k == 0 && r >= 2 && s >= 2) { expected = double(source[(c * 128 + r - 2) * 128 + s - 2]) * .5; }
                            if (k == 49 && r < 4 && s < 4) { expected = double(source[((49 * 3 + c) * 128 + 124 + r) * 128 + 124 + s]) * -.25; }
                            REQUIRE(std::abs(double(actual[(k * 3 + c) * 25 + r * 5 + s]) - expected) <= .0002 + .003 * std::abs(expected));
                        }
                    }
                }
            }
            std::puts("PASS: first 5x5 tiled filter gradient sparse double, both padding edges, C3/K50 tail");
        }
        if (shape >= 2 && shape <= 4)
        {
            float one = 1, zero = 0;
            output.put(initial);
            OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter.p, yd, output.p, cd,
                VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3, nullptr, 0, &zero, xd, input.p));
            auto expected = input.get();
            for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED })
            {
                OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter.p, yd, output.p, cd, algorithm, nullptr, 0, &zero, xd, input.p));
                auto actual = input.get();
                float maxError = 0;
                for (size_t index = 0; index < actual.size(); ++index)
                {
                    float error = std::abs(actual[index] - expected[index]);
                    REQUIRE(std::isfinite(actual[index]) && error < 0.0002f);
                    maxError = std::max(maxError, error);
                }
                RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
                for (int warmup = 0; warmup < 5; ++warmup) { OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter.p, yd, output.p, cd, algorithm, nullptr, 0, &zero, xd, input.p)); }
                RT(vkDeviceSynchronize());
                for (int repeat = 0; repeat < 3; ++repeat)
                {
                    auto start = std::chrono::steady_clock::now();
                    for (int iteration = 0; iteration < 20; ++iteration) { OK(vkdnnConvolutionBackwardData(handle, &one, fd, filter.p, yd, output.p, cd, algorithm, nullptr, 0, &zero, xd, input.p)); }
                    RT(vkDeviceSynchronize());
                    double microseconds = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20;
                    std::printf("DX_COMPARE,h=%d,c=%d,k=%d,algo=%d,repeat=%d,us=%.3f,max_error=%.8f\n", height, channels, filters, int(algorithm), repeat, microseconds, maxError);
                }
                RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
            }
        }
        if (shape < 2)
        {
            float one = 1, zero = 0;
            for (float exceptional : { NAN, INFINITY })
            {
                weights[0] = exceptional;
                filter.put(weights);
                OK(vkdnnConvolutionForward(handle, &one, xd, input.p, fd, filter.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &zero, yd, output.p));
                auto direct = output.get();
                for (auto algorithm : { VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED })
                {
                    OK(vkdnnConvolutionForward(handle, &one, xd, input.p, fd, filter.p, cd, algorithm, nullptr, 0, &zero, yd, output.p));
                    auto transformed = output.get();
                    for (size_t index = 0; index < direct.size(); ++index)
                    {
                        if (std::isnan(direct[index])) { REQUIRE(std::isnan(transformed[index])); }
                        else if (std::isinf(direct[index])) { REQUIRE(direct[index] == transformed[index]); }
                        else
                        {
                            REQUIRE(std::isfinite(transformed[index]) && std::abs(direct[index] - transformed[index]) < 0.0002f);
                        }
                    }
                }
            }
            for (auto algorithm : { VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED })
            {
                output.put(initial);
                OK(vkdnnConvolutionForward(handle, &zero, xd, nullptr, fd, nullptr, cd, algorithm, nullptr, 0, &beta, yd, output.p));
                for (float value : output.get()) { REQUIRE(value == -1); }
            }
        }
        if (taps == 5)
        {
            size_t workspace = 123;
            REQUIRE(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED, &workspace) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(workspace == 123);
            const float zero = 0;
            output.put(initial);
            OK(vkdnnConvolutionForward(handle, &zero, xd, nullptr, fd, nullptr, cd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, nullptr, 0, &beta, yd, output.p));
            for (float value : output.get()) { REQUIRE(value == -1); }
        }
    }
    {
        set(xd, 2, 3, 9, 11);
        set(yd, 2, 5, 5, 6);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 5, 3, 5, 5));
        OK(vkdnnSetConvolution2dDescriptor(cd, 2, 2, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        {
            size_t workspace = 123;
            REQUIRE(vkdnnGetConvolutionForwardWorkspaceSize(handle, xd, fd, cd, yd, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD, &workspace) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(workspace == 123);
        }
        std::vector<float> source(594), weights(375), initial(300, 2);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 17) - 8) * 0.03f; }
        for (size_t index = 0; index < weights.size(); ++index) { weights[index] = float(int(index % 13) - 6) * 0.07f; }
        Buffer input(594), filter(375), output(300);
        input.put(source);
        filter.put(weights);
        output.put(initial);
        float alpha = 1.25f, beta = -0.5f;
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        auto actual = output.get();
        output.put(initial);
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, output.p));
        auto implicit = output.get();
        for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - implicit[index]) < 0.00001); }
        for (size_t index = 0; index < actual.size(); ++index)
        {
            int column = int(index % 6), row = int(index / 6 % 5);
            int channel = int(index / 30 % 5), batch = int(index / 150);
            double expected = 0;
            for (int inputChannel = 0; inputChannel < 3; ++inputChannel)
            {
                for (int tap = 0; tap < 25; ++tap)
                {
                    int inputRow = row * 2 + tap / 5 - 2, inputColumn = column * 2 + tap % 5 - 2;
                    if (inputRow < 0 || inputColumn < 0 || inputRow >= 9 || inputColumn >= 11) { continue; }
                    expected += double(source[((batch * 3 + inputChannel) * 9 + inputRow) * 11 + inputColumn])
                        * weights[(channel * 3 + inputChannel) * 25 + tap];
                }
            }
            REQUIRE(std::abs(actual[index] - (alpha * expected + beta * 2)) < 0.00001);
        }
        weights[0] = NAN;
        filter.put(weights);
        alpha = 1;
        beta = 0;
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        actual = output.get();
        REQUIRE(std::isfinite(actual[0]));
        REQUIRE(std::isnan(actual[7]));
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, output.p));
        implicit = output.get();
        REQUIRE(std::isfinite(implicit[0]));
        REQUIRE(std::isnan(implicit[7]));
        alpha = 0;
        beta = -0.5f;
        output.put(initial);
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        for (float value : output.get()) { REQUIRE(value == -1); }
        output.put(initial);
        OK(vkdnnConvolutionForward(handle, &alpha, xd, nullptr, fd, nullptr, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, output.p));
        for (float value : output.get()) { REQUIRE(value == -1); }
    }
    {
        set(xd, 2, 3, 9, 11);
        set(yd, 2, 5, 5, 6);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 5, 3, 5, 5));
        OK(vkdnnSetConvolution2dDescriptor(cd, 2, 2, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(594), gradient(300), baseline(375), specialized(375);
        std::vector<float> source(594), dy(300), initial(375, 2);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 13) - 6) * 0.03f; }
        for (size_t index = 0; index < dy.size(); ++index) { dy[index] = float(int(index % 17) - 8) * 0.07f; }
        input.put(source);
        gradient.put(dy);
        baseline.put(initial);
        specialized.put(initial);
        float alpha = 1.25f, beta = -0.5f;
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, baseline.p));
        auto expected = baseline.get();
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f); }
        }
        source[0] = NAN;
        input.put(source);
        beta = 0;
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, baseline.p));
        expected = baseline.get();
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 })
        {
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index)
            {
                if (std::isnan(expected[index])) { REQUIRE(std::isnan(actual[index])); }
                else
                {
                    REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f);
                }
            }
        }
        alpha = 0;
        beta = -0.5f;
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            for (float value : specialized.get()) { REQUIRE(value == -1); }
        }
        set(yd, 2, 5, 9, 11);
        OK(vkdnnSetConvolution2dDescriptor(cd, 2, 2, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 })
        {
            size_t bytes = 123;
            REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, algorithm, &bytes)
                == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(bytes == 123);
        }
    }
    {
        set(xd, 2, 3, 16, 17);
        set(yd, 2, 4, 16, 17);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 4, 3, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        std::vector<float> source(2 * 3 * 16 * 17), weights(108), initial(2 * 4 * 16 * 17, 2);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 17) - 8) * 0.03f; }
        for (size_t index = 0; index < weights.size(); ++index) { weights[index] = float(int(index % 13) - 6) * 0.07f; }
        Buffer input(int(source.size())), filter(int(weights.size())), output(int(initial.size()));
        input.put(source);
        filter.put(weights);
        output.put(initial);
        float alpha = 1.25f, beta = -0.5f;
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        auto actual = output.get();
        for (size_t index = 0; index < actual.size(); ++index)
        {
            int column = int(index % 17), row = int(index / 17 % 16);
            int channel = int(index / (16 * 17) % 4), batch = int(index / (16 * 17 * 4));
            double expected = 0;
            for (int inputChannel = 0; inputChannel < 3; ++inputChannel)
            {
                for (int tap = 0; tap < 9; ++tap)
                {
                    int inputRow = row + tap / 3 - 1, inputColumn = column + tap % 3 - 1;
                    if (inputRow < 0 || inputColumn < 0 || inputRow >= 16 || inputColumn >= 17) { continue; }
                    expected += double(source[((batch * 3 + inputChannel) * 16 + inputRow) * 17 + inputColumn])
                        * weights[(channel * 3 + inputChannel) * 9 + tap];
                }
            }
            REQUIRE(std::abs(actual[index] - (alpha * expected + beta * 2)) < 0.00001);
        }
        source[0] = NAN;
        input.put(source);
        output.put(initial);
        alpha = 0;
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        for (float value : output.get()) { REQUIRE(value == -1); }
        alpha = 1;
        beta = 0;
        OK(vkdnnConvolutionForward(handle, &alpha, xd, input.p, fd, filter.p, cd,
            VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &beta, yd, output.p));
        actual = output.get();
        for (int channel = 0; channel < 4; ++channel) { REQUIRE(std::isnan(actual[channel * 16 * 17])); }
    }
    const int cases[][14] = {
        { 2, 4, 4, 5, 6, 2, 3, 1, 2, 2, 1, 1, 2, 2 },
        { 2, 2, 3, 4, 4, 2, 2, 1, 1, 1, 2, 2, 1, 2 },
        { 1, 2, 2, 3, 3, 1, 1, 0, 0, 1, 1, 1, 1, 1 },
        { 1, 1, 2, 3, 1, 2, 2, 3, 2, 2, 2, 1, 1, 1 }
    };
    for (const auto& d : cases)
    {
        for (int mode = 0; mode < 2; ++mode)
        {
            int n = d[0], c = d[1], h = d[2], w = d[3], k = d[4], kh = d[5], kw = d[6], ph = d[7], pw = d[8], sh = d[9], sw = d[10], dh = d[11], dw = d[12], g = d[13];
            int fc = c / g, xs = n * c * h * w, fs = k * fc * kh * kw, on, oc, oh, ow;
            set(xd, n, c, h, w);
            set(bd, 1, k, 1, 1);
            OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, k, fc, kh, kw));
            OK(vkdnnSetConvolutionGroupCount(cd, g));
            OK(vkdnnSetConvolution2dDescriptor(cd, ph, pw, sh, sw, dh, dw, vkdnnConvolutionMode_t(mode), VKDNN_DATA_FLOAT));
            OK(vkdnnGetConvolution2dForwardOutputDim(cd, xd, fd, &on, &oc, &oh, &ow));
            set(yd, n, k, oh, ow);
            int ys = n * k * oh * ow;
            std::vector<float> x(xs), f(fs), dy(ys), bias(k, 0.f);
            for (int i = 0; i < xs; ++i)
            {
                x[i] = float(i % 17 - 8) * 0.11f;
            }
            for (int i = 0; i < fs; ++i)
            {
                f[i] = float(i % 13 - 6) * 0.09f;
            }
            for (int i = 0; i < ys; ++i)
            {
                dy[i] = float(i % 11 - 5) * 0.13f;
            }
            std::vector<double> gx(xs), gf(fs), gb(k);
            auto objective = [&](bool gradients)
            {
                double loss = 0;
                for (int bn = 0; bn < n; ++bn)
                {
                    for (int out = 0; out < k; ++out)
                    {
                        for (int oy = 0; oy < oh; ++oy)
                        {
                            for (int ox = 0; ox < ow; ++ox)
                            {
                                int yi = ((bn * k + out) * oh + oy) * ow + ox;
                                double value = bias[out];
                                if (gradients)
                                {
                                    gb[out] += dy[yi];
                                }
                                for (int ic = 0; ic < fc; ++ic)
                                {
                                    for (int a = 0; a < kh; ++a)
                                    {
                                        for (int b = 0; b < kw; ++b)
                                        {
                                            int iy = oy * sh - ph + a * dh, ix = ox * sw - pw + b * dw;
                                            if (iy < 0 || ix < 0 || iy >= h || ix >= w)
                                            {
                                                continue;
                                            }
                                            int fy = a, fx = b;
                                            if (mode == 0)
                                            {
                                                fy = kh - 1 - a;
                                                fx = kw - 1 - b;
                                            }
                                            int xi = ((bn * c + out / (k / g) * fc + ic) * h + iy) * w + ix, fi = ((out * fc + ic) * kh + fy) * kw + fx;
                                            value += double(x[xi]) * f[fi];
                                            if (gradients)
                                            {
                                                gx[xi] += double(dy[yi]) * f[fi];
                                                gf[fi] += double(dy[yi]) * x[xi];
                                            }
                                        }
                                    }
                                }
                                loss += value * dy[yi];
                            }
                        }
                    }
                }
                return loss;
            };
            objective(true);
            differences(x, gx, [&]
                {
                    return objective(false);
                });
            differences(f, gf, [&]
                {
                    return objective(false);
                });
            differences(bias, gb, [&]
                {
                    return objective(false);
                });
            Buffer bx(xs), bf(fs), by(ys), dx(xs), df(fs), db(k);
            bx.put(x);
            bf.put(f);
            by.put(dy);
            float alpha = 1.25f, beta = 0;
            Buffer forwardOutput(ys), biasBuffer(k);
            float one = 1, zero = 0;
            auto gpuObjective = [&]
            {
                bx.put(x);
                bf.put(f);
                biasBuffer.put(bias);
                OK(vkdnnConvolutionForward(handle, &one, xd, bx.p, fd, bf.p, cd, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &zero, yd, forwardOutput.p));
                OK(vkdnnAddTensor(handle, &one, bd, biasBuffer.p, &one, yd, forwardOutput.p));
                auto result = forwardOutput.get();
                double loss = 0;
                for (int j = 0; j < ys; ++j) { loss += double(result[j]) * dy[j]; }
                return loss;
            };
            auto gpuDifference = [&](std::vector<float>& v, const std::vector<double>& grad)
            {
                for (size_t index : { size_t(0), v.size() / 2, v.size() - 1 })
                {
                    float old = v[index];
                    v[index] = old + 0.01f;
                    double hi = gpuObjective();
                    float upper = v[index];
                    v[index] = old - 0.01f;
                    double lo = gpuObjective();
                    float lower = v[index];
                    v[index] = old;
                    REQUIRE(std::abs((hi - lo) / (upper - lower) - grad[index]) < 0.002 * std::max(1.0, std::abs(grad[index])));
                }
            };
            gpuDifference(x, gx);
            gpuDifference(f, gf);
            gpuDifference(bias, gb);
            bx.put(x);
            bf.put(f);
            auto data = [&](const void* a, const void* weights, const void* gradient, void* output)
            {
                return vkdnnConvolutionBackwardData(handle, a, fd, weights, yd, gradient, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, output);
            };
            auto filter = [&](const void* a, const void* input, const void* gradient, void* output)
            {
                return vkdnnConvolutionBackwardFilter(handle, a, xd, input, yd, gradient, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &beta, fd, output);
            };
            auto biasCall = [&](const void* a, const void* gradient, void* output)
            {
                return vkdnnConvolutionBackwardBias(handle, a, yd, gradient, &beta, bd, output);
            };
            size_t bytes = 99;
            OK(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, &bytes));
            REQUIRE(bytes == 0);
            bytes = 99;
            OK(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, &bytes));
            REQUIRE(bytes == 0);
            for (float b : { 0.f, -0.5f })
            {
                beta = b;
                float initial = NAN;
                if (b != 0)
                {
                    initial = 2;
                }
                dx.put(std::vector<float>(xs, initial));
                df.put(std::vector<float>(fs, initial));
                db.put(std::vector<float>(k, initial));
                OK(data(&alpha, bf.p, by.p, dx.p));
                OK(filter(&alpha, bx.p, by.p, df.p));
                OK(biasCall(&alpha, by.p, db.p));
                check(dx.get(), gx, alpha, b);
                check(df.get(), gf, alpha, b);
                check(db.get(), gb, alpha, b);
                if (g == 1)
                {
                    for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, VKDNN_CONVOLUTION_BWD_DATA_ALGO_1 })
                    {
                        dx.put(std::vector<float>(xs, initial));
                        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, bf.p, yd, by.p, cd, algorithm, nullptr, 0, &beta, xd, dx.p));
                        check(dx.get(), gx, alpha, b);
                    }
                    for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3 })
                    {
                        df.put(std::vector<float>(fs, initial));
                        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, bx.p, yd, by.p, cd, algorithm, nullptr, 0, &beta, fd, df.p));
                        check(df.get(), gf, alpha, b);
                    }
                }
            }
            beta = 0;
            alpha = 0;
            OK(data(&alpha, nullptr, nullptr, dx.p));
            OK(filter(&alpha, nullptr, nullptr, df.p));
            OK(biasCall(&alpha, nullptr, db.p));
            check(dx.get(), gx, 0, 0);
            check(df.get(), gf, 0, 0);
            check(db.get(), gb, 0, 0);
            for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, VKDNN_CONVOLUTION_BWD_DATA_ALGO_1 })
            {
                auto result = vkdnnConvolutionBackwardData(handle, &alpha, fd, nullptr, yd, nullptr, cd, algorithm, nullptr, 0, &beta, xd, dx.p);
                if (g == 1)
                {
                    OK(result);
                    check(dx.get(), gx, 0, 0);
                }
                else
                {
                    REQUIRE(result == VKDNN_STATUS_NOT_SUPPORTED);
                }
            }
            for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3 })
            {
                auto result = vkdnnConvolutionBackwardFilter(handle, &alpha, xd, nullptr, yd, nullptr, cd, algorithm, nullptr, 0, &beta, fd, df.p);
                if (g == 1)
                {
                    OK(result);
                    check(df.get(), gf, 0, 0);
                }
                else
                {
                    REQUIRE(result == VKDNN_STATUS_NOT_SUPPORTED);
                }
            }
            alpha = 1;
            REQUIRE(data(nullptr, bf.p, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(data(bf.p, bf.p, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(data(&alpha, f.data(), by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(data(&alpha, static_cast<char*>(bf.p) + 1, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(data(&alpha, static_cast<char*>(bf.p) + 4, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(filter(&alpha, static_cast<char*>(bx.p) + 4, by.p, df.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(biasCall(&alpha, static_cast<char*>(by.p) + 4, db.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(data(&alpha, bf.p, by.p, static_cast<char*>(dx.p) + 4) == VKDNN_STATUS_BAD_PARAM);
            Buffer alias(std::max({ xs, fs, ys, k }));
            REQUIRE(data(&alpha, alias.p, by.p, alias.p) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(filter(&alpha, bx.p, alias.p, alias.p) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(biasCall(&alpha, alias.p, alias.p) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(vkdnnConvolutionBackwardBias(handle, &alpha, yd, by.p, &beta, wrong, db.p) == VKDNN_STATUS_BAD_PARAM || k == 1);
            REQUIRE(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd, static_cast<vkdnnConvolutionBwdDataAlgo_t>(99), &bytes) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr) == VKDNN_STATUS_BAD_PARAM);
            if (devices > 1)
            {
                RT(vkSetDevice(1));
                REQUIRE(data(&alpha, bf.p, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
                RT(vkSetDevice(0));
            }
            by.put(std::vector<float>(ys, NAN));
            OK(biasCall(&alpha, by.p, db.p));
            for (float v : db.get())
            {
                REQUIRE(std::isnan(v));
            }
            OK(data(&alpha, bf.p, by.p, dx.p));
            auto nanDx = dx.get();
            for (int i = 0; i < xs; ++i)
            {
                if (gx[i] != 0)
                {
                    REQUIRE(std::isnan(nanDx[i]));
                }
            }
            OK(filter(&alpha, bx.p, by.p, df.p));
            auto nanDf = df.get();
            for (int i = 0; i < fs; ++i)
            {
                if (gf[i] != 0)
                {
                    REQUIRE(std::isnan(nanDf[i]));
                }
            }
            by.put(dy);
            beta = 1;
            dx.put(std::vector<float>(xs, NAN));
            df.put(std::vector<float>(fs, NAN));
            db.put(std::vector<float>(k, NAN));
            OK(data(&alpha, bf.p, by.p, dx.p));
            OK(filter(&alpha, bx.p, by.p, df.p));
            OK(biasCall(&alpha, by.p, db.p));
            for (float v : dx.get())
            {
                REQUIRE(std::isnan(v));
            }
            for (float v : df.get())
            {
                REQUIRE(std::isnan(v));
            }
            for (float v : db.get())
            {
                REQUIRE(std::isnan(v));
            }
        }
    }
    {
        set(xd, 2, 3, 5, 7);
        set(yd, 2, 4, 5, 7);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 4, 3, 3, 3));
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer weights(108), gradient(280), baseline(210), specialized(210);
        std::vector<float> hostWeights(108), hostGradient(280), initial(210, 2);
        for (size_t index = 0; index < hostWeights.size(); ++index) { hostWeights[index] = float(int(index % 13) - 6) * 0.03f; }
        for (size_t index = 0; index < hostGradient.size(); ++index) { hostGradient[index] = float(int(index % 17) - 8) * 0.07f; }
        weights.put(hostWeights);
        gradient.put(hostGradient);
        baseline.put(initial);
        specialized.put(initial);
        float alpha = 1.25f, beta = -0.5f;
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &beta, xd, baseline.p));
        auto expected = baseline.get();
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3, VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, xd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f); }
        }
        hostWeights[0] = NAN;
        weights.put(hostWeights);
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &beta, xd, baseline.p));
        auto exceptionalReference = baseline.get();
        specialized.put(expected);
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, specialized.p));
        auto exceptionalActual = specialized.get();
        for (size_t index = 0; index < exceptionalActual.size(); ++index)
        {
            if (std::isnan(exceptionalReference[index])) { REQUIRE(std::isnan(exceptionalActual[index])); }
            else
            {
                REQUIRE(std::isfinite(exceptionalActual[index]) && std::abs(exceptionalActual[index] - exceptionalReference[index]) < 0.00001f);
            }
        }
        alpha = 0;
        specialized.put(initial);
        OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD, nullptr, 0, &beta, xd, specialized.p));
        for (float value : specialized.get()) { REQUIRE(value == -1); }
        set(yd, 2, 4, 3, 4);
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3, VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD, VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED })
        {
            size_t workspaceBytes = 123;
            REQUIRE(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd,
                        algorithm, &workspaceBytes)
                == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(workspaceBytes == 123);
        }
    }
    {
        set(xd, 2, 3, 5, 7);
        set(yd, 2, 5, 5, 7);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 5, 3, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(210), gradient(350), baseline(135), specialized(135);
        std::vector<float> source(210), dy(350), initial(135, 2);
        for (size_t index = 0; index < source.size(); ++index) { source[index] = float(int(index % 13) - 6) * 0.03f; }
        for (size_t index = 0; index < dy.size(); ++index) { dy[index] = float(int(index % 17) - 8) * 0.07f; }
        input.put(source);
        gradient.put(dy);
        float alpha = 1.25f, beta = -0.5f;
        baseline.put(initial);
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, baseline.p));
        auto expected = baseline.get();
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64 })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f); }
        }
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index) { REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f); }
        }
        source[0] = NAN;
        input.put(source);
        beta = 0;
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, baseline.p));
        expected = baseline.get();
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD })
        {
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            auto actual = specialized.get();
            for (size_t index = 0; index < actual.size(); ++index)
            {
                if (std::isnan(expected[index])) { REQUIRE(std::isnan(actual[index])); }
                else
                {
                    REQUIRE(std::abs(actual[index] - expected[index]) < 0.00001f);
                }
            }
        }
        alpha = 0;
        beta = -0.5f;
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD })
        {
            specialized.put(initial);
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, nullptr, yd, nullptr, cd,
                algorithm, nullptr, 0, &beta, fd, specialized.p));
            for (float value : specialized.get()) { REQUIRE(value == -1); }
        }
        set(yd, 2, 5, 3, 4);
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        for (auto algorithm : { VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD })
        {
            size_t bytes = 123;
            REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, algorithm, &bytes) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(bytes == 123);
        }
        size_t workspaceBytes = 123;
        REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd,
                    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3, &workspaceBytes)
            == VKDNN_STATUS_NOT_SUPPORTED);
        REQUIRE(workspaceBytes == 123);
    }
    {
        set(xd, 50, 50, 32, 32);
        set(yd, 50, 50, 32, 32);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 50, 50, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(2560000), gradient(2560000), output(22500);
        std::vector<float> source(2560000, 0), dy(2560000, 0), previous(22500, 0);
        for (int channel = 0; channel < 50; ++channel)
        {
            source[channel * 1024 + 16 * 32 + 16] = float(channel - 23) * .003f;
            dy[channel * 1024 + 16 * 32 + 16] = float(channel - 27) * .007f;
        }
        input.put(source);
        gradient.put(dy);
        output.put(previous);
        float alpha = 1, beta = 0;
        for (int step = 0; step < 97; ++step)
        {
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, fd, output.p));
            auto actual = output.get();
            for (size_t i = 0; i < actual.size(); ++i)
            {
                double contribution = 0;
                if (i % 9 == 4) { contribution = double(source[(i / 9 % 50) * 1024 + 528]) * dy[(i / 450) * 1024 + 528]; }
                // Each API call consumes the stored FP32 destination, not an unrounded history.
                double expected = contribution + double(beta) * previous[i];
                REQUIRE(std::abs(double(actual[i]) - expected) <= .0002 + .003 * std::abs(expected));
            }
            previous = actual;
            beta = 1;
        }
    }
    for (int h : { 32, 16 })
    {
        set(xd, 50, 50, h, h);
        set(yd, 50, 50, h, h);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 50, 50, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer weights(22500), gradient(size_t(2500) * h * h), output(size_t(2500) * h * h);
        std::vector<float> filter(22500), dy(size_t(2500) * h * h), old(size_t(2500) * h * h, .25f);
        for (size_t i = 0; i < filter.size(); ++i) { filter[i] = float(int(i % 43) - 21) * .013f; }
        for (size_t i = 0; i < dy.size(); ++i) { dy[i] = float(int(i % 97) - 48) * .017f; }
        weights.put(filter);
        gradient.put(dy);
        std::vector<double> reference(dy.size());
        for (int n = 0; n < 50; ++n)
        {
            for (int c = 0; c < 50; ++c)
            {
                for (int r = 0; r < h; ++r)
                {
                    for (int col = 0; col < h; ++col)
                    {
                        double sum = 0;
                        for (int k = 0; k < 50; ++k)
                        {
                            for (int tap = 0; tap < 9; ++tap)
                            {
                                int rr = r + 1 - tap / 3, cc = col + 1 - tap % 3;
                                if (rr >= 0 && rr < h && cc >= 0 && cc < h)
                                {
                                    sum += double(dy[((n * 50 + k) * h + rr) * h + cc]) * filter[(k * 50 + c) * 9 + tap];
                                }
                            }
                        }
                        reference[((n * 50 + c) * h + r) * h + col] = sum;
                    }
                }
            }
        }
        for (float beta : { 0.0f, .5f, 1.0f })
        {
            float alpha = .7f;
            output.put(old);
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, weights.p, yd, gradient.p, cd,
                VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, xd, output.p));
            auto actual = output.get();
            for (size_t i = 0; i < actual.size(); ++i)
            {
                double expected = double(alpha) * reference[i] + double(beta) * old[i];
                REQUIRE(std::abs(double(actual[i]) - expected) <= .0002 + .003 * std::abs(expected));
            }
        }
    }
    {
        constexpr int width = 16, channels = 64, filters = 128, outputWidth = width / 2;
        constexpr float alpha = 1.25f, large = 0x1p25f;
        set(xd, 1, channels, width, width);
        set(yd, 1, filters, outputWidth, outputWidth);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, filters, channels, 3, 3));
        OK(vkdnnSetConvolution2dDescriptor(cd, 1, 1, 2, 2, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer x(channels * width * width, 3), w(filters * channels * 9, 7), y(filters * outputWidth * outputWidth, 5);
        std::vector<float> input(x.size), weights(w.size), gradient(y.size);
        constexpr int inputCenter = 4 * width + 4, outputCenter = 2 * outputWidth + 2;
        input[inputCenter - 1] = 1;
        input[inputCenter + 1] = large;
        weights[3] = 1;
        x.put(input);
        w.put(weights);
        for (float beta : { -0.0f, 1.0f })
        {
            y.put(std::vector<float>(y.size, beta == 0 ? NAN : 2.0f));
            OK(vkdnnConvolutionForward(handle, &alpha, xd, x.p, fd, w.p, cd,
                VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta, yd, y.p));
            REQUIRE(y.get()[outputCenter] == alpha + 2 * beta);
        }
        weights[3] = 0;
        weights[4] = weights[(32 * channels) * 9 + 4] = weights[(48 * channels) * 9 + 4] = 1;
        gradient[outputCenter] = large;
        gradient[32 * outputWidth * outputWidth + outputCenter] = -large;
        gradient[48 * outputWidth * outputWidth + outputCenter] = 1;
        w.put(weights);
        y.put(gradient);
        for (float beta : { -0.0f, 1.0f })
        {
            x.put(std::vector<float>(x.size, beta == 0 ? NAN : 2.0f));
            OK(vkdnnConvolutionBackwardData(handle, &alpha, fd, w.p, yd, y.p, cd,
                VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER, nullptr, 0, &beta, xd, x.p));
            REQUIRE(x.get()[inputCenter] == alpha + 2 * beta);
        }
    }
    // Tiny convolution isolates NaN products, alpha=0 scaling and failed-call output preservation.
    set(xd, 1, 1, 1, 2);
    set(yd, 1, 1, 1, 2);
    set(bd, 1, 1, 1, 1);
    OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 1, 1, 1, 1));
    OK(vkdnnSetConvolutionGroupCount(cd, 1));
    OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    {
        Buffer x(2), f(1), dy(2), dx(2), df(1), db(1);
        x.put({ 0, 1 });
        f.put({ INFINITY });
        dy.put({ 0, 1 });
        float a = 1, b = 0;
        auto data = [&](const void* weights, const void* gradient, void* output)
        {
            return vkdnnConvolutionBackwardData(handle, &a, fd, weights, yd, gradient, cd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &b, xd, output);
        };
        auto filter = [&](const void* input)
        {
            return vkdnnConvolutionBackwardFilter(handle, &a, xd, input, yd, dy.p, cd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &b, fd, df.p);
        };
        OK(data(f.p, dy.p, dx.p));
        auto actual = dx.get();
        REQUIRE(std::isnan(actual[0]) && std::isinf(actual[1]));
        dy.put({ NAN, 1 });
        OK(filter(x.p));
        REQUIRE(std::isnan(df.get()[0]));
        OK(vkdnnConvolutionBackwardBias(handle, &a, yd, dy.p, &b, bd, db.p));
        REQUIRE(std::isnan(db.get()[0]));
        a = 0;
        b = -0.5f;
        dx.put({ 2, 2 });
        df.put({ 2 });
        db.put({ 2 });
        OK(data(nullptr, nullptr, dx.p));
        OK(filter(nullptr));
        OK(vkdnnConvolutionBackwardBias(handle, &a, yd, nullptr, &b, bd, db.p));
        check(dx.get(), { 0, 0 }, 0, b);
        check(df.get(), { 0 }, 0, b);
        check(db.get(), { 0 }, 0, b);
        a = 1;
        b = 0;
        dx.put({ 17, 17 });
        df.put({ 17 });
        db.put({ 17 });
        REQUIRE(data(f.p, nullptr, dx.p) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(filter(nullptr) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnConvolutionBackwardBias(handle, &a, yd, nullptr, &b, bd, db.p) == VKDNN_STATUS_BAD_PARAM);
        check(dx.get(), { 17, 17 }, 1, 0);
        check(df.get(), { 17 }, 1, 0);
        check(db.get(), { 17 }, 1, 0);
        size_t bytes = 123;
        REQUIRE(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, wrong, cd, xd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, &bytes) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(bytes == 123);
        OK(vkdnnSetConvolutionGroupCount(cd, 2));
        REQUIRE(vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, xd, yd, cd, fd, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, &bytes) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(bytes == 123);
        OK(vkdnnSetConvolutionGroupCount(cd, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, INT_MAX / 2, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        REQUIRE(vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, fd, yd, cd, xd, VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, &bytes) == VKDNN_STATUS_NOT_SUPPORTED);
        REQUIRE(bytes == 123);
        OK(vkdnnSetTensor4dDescriptor(wrong, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 128, 2048, 65, 65));
        REQUIRE(vkdnnSetTensor4dDescriptor(wrong, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, INT_MAX, INT_MAX, INT_MAX, INT_MAX) == VKDNN_STATUS_NOT_SUPPORTED);
    }
    {
        set(xd, 100, 1, 20, 20);
        set(yd, 100, 1, 20, 20);
        set(bd, 1, 1, 1, 1);
        OK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 1, 1, 1, 1));
        OK(vkdnnSetConvolution2dDescriptor(cd, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
        Buffer input(40000), gradient(40000), result(1), biasResult(1);
        std::vector<float> source(40000), dy(40000);
        double reference = 0, biasReference = 0;
        for (size_t index = 0; index < source.size(); ++index)
        {
            source[index] = float(int(index % 17) - 8) * 0.11f;
            dy[index] = float(int(index % 13) - 6) * 0.07f;
            reference += double(source[index]) * dy[index];
            biasReference += dy[index];
        }
        input.put(source);
        gradient.put(dy);
        float alpha = 1.25f, beta = 0.5f;
        for (int iteration = 0; iteration < 3; ++iteration)
        {
            result.put({ 2 });
            OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
                VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, result.p));
            check(result.get(), { reference }, alpha, beta);
            biasResult.put({ 2 });
            OK(vkdnnConvolutionBackwardBias(handle, &alpha, yd, gradient.p, &beta, bd, biasResult.p));
            check(biasResult.get(), { biasReference }, alpha, beta);
        }
        source[8193] = NAN;
        input.put(source);
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, input.p, yd, gradient.p, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, result.p));
        REQUIRE(std::isnan(result.get()[0]));
        alpha = 0;
        result.put({ 2 });
        OK(vkdnnConvolutionBackwardFilter(handle, &alpha, xd, nullptr, yd, nullptr, cd,
            VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &beta, fd, result.p));
        check(result.get(), { 0 }, alpha, beta);
        std::puts("PASS: split dW CPU reference, offsets, repeated calls, alpha/beta and NaN");
    }
    for (int batch : { 8, 9 })
    {
        constexpr int channels = 3, height = 128, width = 256;
        set(yd, batch, channels, height, width);
        set(bd, 1, channels, 1, 1);
        std::vector<float> values(batch * channels * height * width);
        std::vector<double> reference(channels);
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = float(int(i % 29) - 11) / 32;
            reference[i / (height * width) % channels] += values[i];
        }
        Buffer gradient(values.size()), result(channels);
        gradient.put(values);
        const float alpha = 0.75f;
        for (float beta : { 0.0f, 0.5f })
        {
            result.put({ 2, 2, 2 });
            OK(vkdnnConvolutionBackwardBias(handle, &alpha, yd, gradient.p, &beta, bd, result.p));
            check(result.get(), reference, alpha, beta);
        }
    }
    for (int channels : { 511, 513, 8193 })
    {
        constexpr int batch = 129, height = 1, width = 1;
        set(yd, batch, channels, height, width);
        set(bd, 1, channels, 1, 1);
        std::vector<float> values(batch * channels * height * width);
        std::vector<double> reference(channels);
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = float(int(i % 29) - 11) / 32;
            reference[i / (height * width) % channels] += values[i];
        }
        Buffer gradient(values.size()), result(channels);
        gradient.put(values);
        const float alpha = 1.f;
        for (float beta : { 0.0f, 0.5f })
        {
            result.put(std::vector<float>(channels, 2));
            OK(vkdnnConvolutionBackwardBias(handle, &alpha, yd, gradient.p, &beta, bd, result.p));
            check(result.get(), reference, alpha, beta);
        }
    }
    std::puts("PASS: convolution dx/dw/db CPU reference, CPU/GPU finite differences, groups/depthwise/flip/stride/dilation/padding, scalars, overflow and ranges");
    for (int mode = 0; mode < 3; ++mode)
    {
        for (int config = 0; config < 5; ++config)
        {
            int n = 2, c = 2, h = 4, w = 5, kh = 2, kw = 3, ph = 1, pw = 1, sh = 1, sw = 2;
            if (config == 1)
            {
                kh = 3;
                kw = 2;
                ph = 1;
                pw = 0;
                sh = 2;
                sw = 1;
            }
            if (config == 2)
            {
                kh = 1;
                kw = 1;
                ph = 0;
                pw = 0;
                sh = 2;
                sw = 3;
            }
            if (config >= 3)
            {
                h = config == 3 ? 4 : 5;
                w = h;
                kh = kw = sh = sw = 2;
                ph = pw = 0;
            }
            int oh = (h + 2 * ph - kh) / sh + 1, ow = (w + 2 * pw - kw) / sw + 1, xs = n * c * h * w, ys = n * c * oh * ow;
            set(xd, n, c, h, w);
            set(yd, n, c, oh, ow);
            OK(vkdnnSetPooling2dDescriptor(pd, vkdnnPoolingMode_t(mode), VKDNN_NOT_PROPAGATE_NAN, kh, kw, ph, pw, sh, sw));
            std::vector<float> x(xs), dy(ys);
            for (int i = 0; i < xs; ++i)
            {
                x[i] = float(i) * 0.13f - 3;
            }
            for (int i = 0; i < ys; ++i)
            {
                dy[i] = float(i % 7 - 3) * 0.17f;
            }
            std::vector<double> gx(xs);
            auto objective = [&](bool gradients)
            {
                double loss = 0;
                for (int nc = 0; nc < n * c; ++nc)
                {
                    for (int oy = 0; oy < oh; ++oy)
                    {
                        for (int ox = 0; ox < ow; ++ox)
                        {
                            int yi = (nc * oh + oy) * ow + ox, winner = -1, valid = 0;
                            double value = 0, best = -INFINITY;
                            for (int a = 0; a < kh; ++a)
                            {
                                for (int b = 0; b < kw; ++b)
                                {
                                    int iy = oy * sh - ph + a, ix = ox * sw - pw + b;
                                    if (iy < 0 || ix < 0 || iy >= h || ix >= w)
                                    {
                                        continue;
                                    }
                                    int j = (nc * h + iy) * w + ix;
                                    ++valid;
                                    value += x[j];
                                    if (x[j] > best)
                                    {
                                        best = x[j];
                                        winner = j;
                                    }
                                }
                            }
                            int divisor = valid;
                            if (mode == 1)
                            {
                                divisor = kh * kw;
                            }
                            if (mode == 0)
                            {
                                value = best;
                                if (gradients && winner >= 0)
                                {
                                    gx[winner] += dy[yi];
                                }
                            }
                            else
                            {
                                value /= divisor;
                                if (gradients)
                                {
                                    for (int a = 0; a < kh; ++a)
                                    {
                                        for (int b = 0; b < kw; ++b)
                                        {
                                            int iy = oy * sh - ph + a, ix = ox * sw - pw + b;
                                            if (iy >= 0 && ix >= 0 && iy < h && ix < w)
                                            {
                                                gx[(nc * h + iy) * w + ix] += double(dy[yi]) / divisor;
                                            }
                                        }
                                    }
                                }
                            }
                            loss += value * dy[yi];
                        }
                    }
                }
                return loss;
            };
            objective(true);
            differences(x, gx, [&]
                {
                    return objective(false);
                });
            Buffer bx(xs), by(ys), bdy(ys), dx(xs);
            bx.put(x);
            bdy.put(dy);
            float one = 1, zero = 0, alpha = 1.25f, beta = 0;
            for (size_t index : { size_t(0), x.size() / 2, x.size() - 1 })
            {
                auto loss = [&]
                {
                    bx.put(x);
                    OK(vkdnnPoolingForward(handle, pd, &one, xd, bx.p, &zero, yd, by.p));
                    auto result = by.get();
                    double value = 0;
                    for (int j = 0; j < ys; ++j) { value += double(result[j]) * dy[j]; }
                    return value;
                };
                float old = x[index];
                x[index] = old + 0.01f;
                double hi = loss();
                float upper = x[index];
                x[index] = old - 0.01f;
                double lo = loss();
                float lower = x[index];
                x[index] = old;
                REQUIRE(std::abs((hi - lo) / (upper - lower) - gx[index]) < 0.002 * std::max(1.0, std::abs(gx[index])));
            }
            bx.put(x);
            OK(vkdnnPoolingForward(handle, pd, &one, xd, bx.p, &zero, yd, by.p));
            auto backward = [&](const void* a, const void* input, const void* gradient, const void* output, void* dst)
            {
                return vkdnnPoolingBackward(handle, pd, a, yd, output, yd, gradient, xd, input, &beta, xd, dst);
            };
            for (float b : { 0.f, -0.5f })
            {
                beta = b;
                float initial = NAN;
                if (b != 0)
                {
                    initial = 2;
                }
                dx.put(std::vector<float>(xs, initial));
                OK(backward(&alpha, bx.p, bdy.p, by.p, dx.p));
                check(dx.get(), gx, alpha, b);
            }
            alpha = 0;
            beta = 0;
            OK(backward(&alpha, nullptr, nullptr, nullptr, dx.p));
            check(dx.get(), gx, 0, 0);
            alpha = 1;
            OK(backward(&alpha, bx.p, bdy.p, by.p, dx.p));
            check(dx.get(), gx, alpha, beta);
            REQUIRE(backward(&alpha, bx.p, bdy.p, nullptr, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(backward(&alpha, static_cast<char*>(bx.p) + 4, bdy.p, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(backward(&alpha, bx.p, static_cast<char*>(bdy.p) + 1, by.p, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(backward(&alpha, bx.p, bdy.p, static_cast<char*>(by.p) + 4, dx.p) == VKDNN_STATUS_BAD_PARAM);
            REQUIRE(backward(&alpha, bx.p, bdy.p, by.p, bx.p) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(vkdnnPoolingBackward(handle, pd, &alpha, yd, by.p, wrong, bdy.p, xd, bx.p, &beta, xd, dx.p) == VKDNN_STATUS_BAD_PARAM);
            beta = 1;
            dx.put(std::vector<float>(xs, NAN));
            OK(backward(&alpha, bx.p, bdy.p, by.p, dx.p));
            for (float v : dx.get())
            {
                REQUIRE(std::isnan(v));
            }
        }
    }
    // Stride-two tiles with a partial edge and the odd-width fallback.
    for (int width : { 32, 34, 63, 66 })
    {
        constexpr int height = 38;
        const int ow = (width + 1) / 2, oh = height / 2, size = width * height;
        set(xd, 1, 1, height, width);
        set(yd, 1, 1, oh, ow);
        OK(vkdnnSetPooling2dDescriptor(pd, vkdnnPoolingMode_t(0), vkdnnNanPropagation_t(0), 3, 3, 1, 1, 2, 2));
        Buffer x(size), y(ow * oh), dy(ow * oh), dx(size);
        std::vector<float> input(size), grad(ow * oh);
        std::vector<double> expected(size);
        for (int i = 0; i < size; ++i)
        {
            input[i] = i % 5 == 0 ? NAN : float(i % 3);
        }
        for (int i = 0; i < ow * oh; ++i)
        {
            grad[i] = float(i % 11 - 4);
            int winner = -1;
            for (int row = i / ow * 2 - 1; row <= i / ow * 2 + 1; row++)
            {
                for (int col = i % ow * 2 - 1; col <= i % ow * 2 + 1; col++)
                {
                    if (row < 0 || col < 0 || row >= height || col >= width)
                    {
                        continue;
                    }
                    int idx = row * width + col;
                    if (!std::isnan(input[idx]) && (winner < 0 || input[idx] > input[winner]))
                    {
                        winner = idx;
                    }
                }
            }
            REQUIRE(winner >= 0);
            expected[winner] += grad[i];
        }
        x.put(input);
        dy.put(grad);
        dx.put(std::vector<float>(size, NAN));
        float one = 1, zero = 0;
        OK(vkdnnPoolingForward(handle, pd, &one, xd, x.p, &zero, yd, y.p));
        OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &zero, xd, dx.p));
        check(dx.get(), expected, 1, 0);
    }
    // Cover single and paired stride tiles, asymmetric overlap, gaps and padded edges.
    for (const auto& window : std::vector<std::array<int, 8>>{
             { 15, 27, 1, 1, 3, 3, 1 }, { 16, 32, 1, 1, 3, 3, 1 }, { 17, 33, 1, 1, 3, 3, 1 }, { 18, 28, 2, 2, 2, 2, 0 }, { 31, 35, 2, 2, 3, 5, 1 }, { 31, 29, 2, 2, 3, 5, 1, 2 }, { 32, 32, 2, 2, 3, 5, 1, 2 }, { 33, 28, 2, 2, 3, 5, 1, 2 }, { 19, 37, 2, 1, 2, 3, 1 }, { 38, 51, 1, 3, 3, 5, 1 }, { 38, 51, 5, 5, 7, 7, 1 }, { 38, 51, 12, 12, 14, 14, 1 }, { 38, 51, 13, 13, 15, 15, 1 },
             { 38, 51, 15, 15, 17, 17, 1 }, { 38, 51, 16, 16, 18, 18, 1 }, { 713, 741, 12, 13, 14, 15, 1 },
             { 761, 753, 16, 15, 14, 17, 1 }, { 761, 753, 15, 16, 17, 14, 1 }, { 761, 753, 16, 16, 14, 14, 1 }, { 14, 14, 2, 2, 2, 2, 0 }, { 13, 13, 2, 2, 3, 3, 0 }, { 16, 16, 2, 2, 3, 3, 0 }, { 32, 35, 2, 2, 3, 3, 0 }, { 35, 34, 2, 2, 3, 3, 0 }, { 6, 80, 3, 2, 3, 2, 0 }, { 16, 28, 8, 2, 8, 2, 0 } })
    {
        const auto [height, width, sh, stride, kh, kw, pad, horizontalPad] = window;
        const int pw = horizontalPad ? horizontalPad : pad;
        const int ow = (width + 2 * pw - kw) / stride + 1, oh = (height + 2 * pad - kh) / sh + 1, size = width * height;
        set(xd, 1, 1, height, width);
        set(yd, 1, 1, oh, ow);
        OK(vkdnnSetPooling2dDescriptor(pd, vkdnnPoolingMode_t(0), vkdnnNanPropagation_t(0), kh, kw, pad, pw, sh, stride));
        Buffer x(size), y(ow * oh), dy(ow * oh), dx(size);
        std::vector<float> input(size), grad(ow * oh);
        std::vector<double> expected(size), average(size);
        std::vector<float> maxima(ow * oh);
        for (int i = 0; i < size; ++i)
        {
            input[i] = i % 5 == 0 ? NAN : (i < width * 2 ? -INFINITY : float(i % 3));
        }
        for (int i = 0; i < ow * oh; ++i)
        {
            grad[i] = float(i % 11 - 4);
            int winner = -1;
            for (int row = i / ow * sh - pad; row < i / ow * sh + kh - pad; row++)
            {
                for (int col = i % ow * stride - pw; col < i % ow * stride + kw - pw; col++)
                {
                    if (row < 0 || col < 0 || row >= height || col >= width)
                    {
                        continue;
                    }
                    int idx = row * width + col;
                    if (!std::isnan(input[idx])) { average[idx] += double(grad[i]) / (kh * kw); }
                    if (!std::isnan(input[idx]) && (winner < 0 || input[idx] > input[winner]))
                    {
                        winner = idx;
                    }
                }
            }
            REQUIRE(winner >= 0);
            maxima[i] = input[winner];
            expected[winner] += grad[i];
        }
        x.put(input);
        dy.put(grad);
        dx.put(std::vector<float>(size, NAN));
        float one = 1, zero = 0;
        OK(vkdnnPoolingForward(handle, pd, &one, xd, x.p, &zero, yd, y.p));
        REQUIRE(y.get() == maxima);
        OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &zero, xd, dx.p));
        check(dx.get(), expected, 1, 0);
        OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &one, xd, dx.p));
        for (auto& value : expected) { value *= 2; }
        check(dx.get(), expected, 1, 0);
        OK(vkdnnSetPooling2dDescriptor(pd, VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, VKDNN_NOT_PROPAGATE_NAN, kh, kw, pad, pw, sh, stride));
        dx.put(std::vector<float>(size, NAN));
        OK(vkdnnPoolingForward(handle, pd, &one, xd, x.p, &zero, yd, y.p));
        OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &zero, xd, dx.p));
        check(dx.get(), average, 1, 0);
        if (pad == 0 && kw == 2 && kh > 2)
        {
            dx.put(std::vector<float>(size, 2));
            OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &one, xd, dx.p));
            check(dx.get(), average, 1, 1);
        }
    }
    // Overlapping max windows, including the shared-memory boundary and fallback.
    for (int width : { 17, 24, 25 })
    {
        constexpr int height = 23;
        int size = width * height;
        set(xd, 1, 1, height, width);
        set(yd, 1, 1, height, width);
        OK(vkdnnSetPooling2dDescriptor(pd, vkdnnPoolingMode_t(0), vkdnnNanPropagation_t(0), 5, 5, 2, 2, 1, 1));
        Buffer x(size), y(size), dy(size), dx(size);
        std::vector<float> input(size), grad(size);
        std::vector<double> expected(size), back(size, 2);
        for (int i = 0; i < size; ++i)
        {
            input[i] = i % 7 == 0 ? NAN : float(i % 5);
            grad[i] = float(i % 11 - 5);
        }
        for (int i = 0; i < size; ++i)
        {
            int winner = -1;
            for (int row = i / width - 2; row <= i / width + 2; ++row)
            {
                for (int col = i % width - 2; col <= i % width + 2; ++col)
                {
                    if (row < 0 || row >= height || col < 0 || col >= width) { continue; }
                    int j = row * width + col;
                    if (!std::isnan(input[j]) && (winner < 0 || input[j] > input[winner])) { winner = j; }
                }
            }
            REQUIRE(winner >= 0);
            expected[i] = input[winner] + 2;
            back[winner] += grad[i];
        }
        x.put(input);
        dy.put(grad);
        y.put(std::vector<float>(size, 2));
        dx.put(std::vector<float>(size, 2));
        float one = 1;
        OK(vkdnnPoolingForward(handle, pd, &one, xd, x.p, &one, yd, y.p));
        check(y.get(), expected, 1, 0);
        OK(vkdnnPoolingBackward(handle, pd, &one, yd, y.p, yd, dy.p, xd, x.p, &one, xd, dx.p));
        check(dx.get(), back, 1, 0);
    }
    // Non-differentiable ties and NaNs are contractual, not finite-difference cases.
    set(xd, 1, 1, 1, 3);
    set(yd, 1, 1, 1, 2);
    for (int mode = 0; mode < 3; ++mode)
    {
        for (int nan = 0; nan < 2; ++nan)
        {
            OK(vkdnnSetPooling2dDescriptor(pd, vkdnnPoolingMode_t(mode), vkdnnNanPropagation_t(nan), 1, 2, 0, 0, 1, 1));
            Buffer x(3), y(2), dy(2), dx(3);
            float alpha = 1, beta = 0;
            dy.put({ 2, 4 });
            y.put({ 1, 1 });
            x.put({ 1, 1, 1 });
            auto run = [&]
            {
                OK(vkdnnPoolingBackward(handle, pd, &alpha, yd, y.p, yd, dy.p, xd, x.p, &beta, xd, dx.p));
            };
            run();
            if (mode == 0)
            {
                check(dx.get(), { 2, 4, 0 }, 1, 0);
            }
            else
            {
                check(dx.get(), { 1, 3, 2 }, 1, 0);
            }
            x.put({ 1, NAN, 2 });
            run();
            auto actual = dx.get();
            if (nan)
            {
                for (float v : actual)
                {
                    REQUIRE(std::isnan(v));
                }
            }
            else if (mode == 0)
            {
                check(actual, { 2, 0, 4 }, 1, 0);
            }
            else
            {
                check(actual, { 1, 0, 2 }, 1, 0);
            }
            x.put({ NAN, NAN, NAN });
            run();
            if (!nan)
            {
                check(dx.get(), { 0, 0, 0 }, 1, 0);
            }
            x.put({ -INFINITY, -INFINITY, -INFINITY });
            run();
            if (mode == 0)
            {
                check(dx.get(), { 2, 4, 0 }, 1, 0);
            }
            alpha = NAN;
            run();
            for (float v : dx.get())
            {
                REQUIRE(std::isnan(v));
            }
        }
    }
    set(xd, 1, 1, 2, 2);
    set(yd, 1, 1, 1, 1);
    for (int nan = 0; nan < 2; ++nan)
    {
        OK(vkdnnSetPooling2dDescriptor(pd, VKDNN_POOLING_MAX, vkdnnNanPropagation_t(nan), 2, 2, 0, 0, 2, 2));
        Buffer x(4), y(1), dy(1), dx(4);
        y.put({ 3 });
        dy.put({ 3 });
        float alpha = 1, beta = 0;
        auto run = [&]()
        {
            OK(vkdnnPoolingBackward(handle, pd, &alpha, yd, y.p, yd, dy.p, xd, x.p, &beta, xd, dx.p));
        };
        for (float value : { 2.0f, -INFINITY })
        {
            x.put({ value, value, value, value });
            dx.put({ NAN, NAN, NAN, NAN });
            run();
            check(dx.get(), { 3, 0, 0, 0 }, 1, 0);
        }
        x.put({ NAN, 2, 1, 0 });
        run();
        if (nan)
        {
            for (float value : dx.get()) { REQUIRE(std::isnan(value)); }
        }
        else
        {
            check(dx.get(), { 0, 3, 0, 0 }, 1, 0);
        }
        x.put({ NAN, NAN, NAN, NAN });
        run();
        if (nan)
        {
            for (float value : dx.get()) { REQUIRE(std::isnan(value)); }
        }
        else
        {
            check(dx.get(), { 0, 0, 0, 0 }, 1, 0);
        }
        alpha = 0;
        beta = 0.5f;
        dx.put({ 2, 4, 6, 8 });
        run();
        check(dx.get(), { 1, 2, 3, 4 }, 1, 0);
    }
    for (int width : { 12, 10 })
    {
        constexpr int planes = 6, height = 14;
        const int inputCount = planes * height * width, outputCount = inputCount / 4;
        set(xd, 2, 3, height, width);
        set(yd, 2, 3, height / 2, width / 2);
        OK(vkdnnSetPooling2dDescriptor(pd, VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING, VKDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
        Buffer x(inputCount + 4, 4), y(outputCount), dy(outputCount + 2, 2), dx(inputCount + 8, 8);
        auto* xp = static_cast<float*>(x.p) + 4;
        auto* dyp = static_cast<float*>(dy.p) + 2;
        auto* dxp = static_cast<float*>(dx.p) + 8;
        std::vector<float> input(inputCount + 4, -INFINITY), upstream(outputCount + 2);
        for (int i = 0; i < inputCount; ++i)
        {
            if (i % 7 == 0) { input[i + 4] = NAN; }
        }
        for (int i = 0; i < outputCount; ++i)
        {
            upstream[i + 2] = float(i % 23 - 11) / 4;
            if (i % 29 == 0) { upstream[i + 2] = INFINITY; }
        }
        x.put(input);
        dy.put(upstream);
        y.put(std::vector<float>(outputCount, 0));
        float alpha = 1;
        for (float beta : { 0.f, 1.f })
        {
            std::vector<float> initial(inputCount + 8, NAN);
            for (int i = 0; i < inputCount && beta != 0; ++i) { initial[i + 8] = float(i % 17 - 8); }
            dx.put(initial);
            OK(vkdnnPoolingBackward(handle, pd, &alpha, yd, y.p, yd, dyp, xd, xp, &beta, xd, dxp));
            auto result = dx.get();
            for (int i = 0; i < 8; ++i) { REQUIRE(std::isnan(result[i])); }
            for (int i = 0; i < inputCount; ++i)
            {
                const int row = i / width, col = i % width;
                float expected = std::isnan(input[i + 4]) ? 0 : upstream[row / 2 * (width / 2) + col / 2 + 2] * 0.25f;
                if (beta != 0) { expected += initial[i + 8]; }
                REQUIRE(result[i + 8] == expected);
            }
            REQUIRE(vkdnnPoolingBackward(handle, pd, &alpha, yd, y.p, yd, dyp, xd, xp, &beta, xd, xp) == VKDNN_STATUS_NOT_SUPPORTED);
        }
    }
    set(xd, 1, 1, 1, 1);
    set(yd, 1, 1, 1, 1);
    OK(vkdnnSetPooling2dDescriptor(pd, VKDNN_POOLING_MAX, VKDNN_NOT_PROPAGATE_NAN, 1, 1, 0, 0, INT_MAX, INT_MAX));
    {
        Buffer x(1), y(1), dy(1), dx(1);
        x.put({ 2 });
        y.put({ 2 });
        dy.put({ 3 });
        float a = 1, b = 0;
        OK(vkdnnPoolingBackward(handle, pd, &a, yd, y.p, yd, dy.p, xd, x.p, &b, xd, dx.p));
        check(dx.get(), { 3 }, 1, 0);
    }
    RT(vkDeviceSynchronize());
    OK(vkdnnDestroyPoolingDescriptor(pd));
    OK(vkdnnDestroyConvolutionDescriptor(cd));
    OK(vkdnnDestroyFilterDescriptor(fd));
    OK(vkdnnDestroyTensorDescriptor(xd));
    OK(vkdnnDestroyTensorDescriptor(yd));
    OK(vkdnnDestroyTensorDescriptor(bd));
    OK(vkdnnDestroyTensorDescriptor(wrong));
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: pooling CPU reference, finite differences, overlap/batch/padding/stride/ties/NaN/ranges; synchronization complete");
    if (devices < 2)
    {
        std::puts("SKIP: multi-device ownership (one GPU)");
    }
}
