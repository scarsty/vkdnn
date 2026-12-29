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
    void* data = nullptr;
    int size;
    bool narrow;
    Buffer(int count, bool bf16, float value) : size(count), narrow(bf16)
    {
        RT(vkMalloc(&data, bytes()));
        if (narrow)
        {
            std::vector<uint16_t> values(size, encode(value));
            RT(vkMemcpy(data, values.data(), bytes(), vkdnnMemcpyHostToDevice));
        }
        else
        {
            std::vector<float> values(size, value);
            RT(vkMemcpy(data, values.data(), bytes(), vkdnnMemcpyHostToDevice));
        }
    }
    uint16_t* bf() const { return static_cast<uint16_t*>(data); }
    float* fp() const { return static_cast<float*>(data); }
    ~Buffer() { RT(vkFree(data)); }
    size_t bytes() const { return size * (narrow ? sizeof(uint16_t) : sizeof(float)); }
    static uint16_t encode(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
    void check(float expected) const
    {
        RT(vkDeviceSynchronize());
        if (narrow)
        {
            std::vector<uint16_t> values(size);
            RT(vkMemcpy(values.data(), data, bytes(), vkdnnMemcpyDeviceToHost));
            for (auto v : values)
            {
                if (v != encode(expected)) { std::fprintf(stderr, "size %d expected %g got bits 0x%04x\n", size, expected, unsigned(v)); }
                REQUIRE(v == encode(expected));
            }
        }
        else
        {
            std::vector<float> values(size);
            RT(vkMemcpy(values.data(), data, bytes(), vkdnnMemcpyDeviceToHost));
            for (auto v : values) { REQUIRE(std::abs(v - expected) < 1e-5f); }
        }
    }
};

static void convolution(vkdnnHandle_t handle, bool narrow, int kernel)
{
    const auto type = narrow ? VKDNN_DATA_BFLOAT16 : VKDNN_DATA_FLOAT;
    vkdnnTensorDescriptor_t x, y, bias;
    vkdnnFilterDescriptor_t f;
    vkdnnConvolutionDescriptor_t conv;
    OK(vkdnnCreateTensorDescriptor(&x));
    OK(vkdnnCreateTensorDescriptor(&y));
    OK(vkdnnCreateTensorDescriptor(&bias));
    OK(vkdnnCreateFilterDescriptor(&f));
    OK(vkdnnCreateConvolutionDescriptor(&conv));
    constexpr int n = 2, c = 16, k = 32, width = 8;
    const int extent = width - kernel + 1;
    OK(vkdnnSetTensor4dDescriptor(x, VKDNN_TENSOR_NCHW, type, n, c, width, width));
    OK(vkdnnSetTensor4dDescriptor(y, VKDNN_TENSOR_NCHW, type, n, k, extent, extent));
    OK(vkdnnSetTensor4dDescriptor(bias, VKDNN_TENSOR_NCHW, type, 1, k, 1, 1));
    OK(vkdnnSetFilter4dDescriptor(f, type, VKDNN_TENSOR_NCHW, k, c, kernel, kernel));
    OK(vkdnnSetConvolution2dDescriptor(conv, 0, 0, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    const float one = 1, half = 0.5f, zero = 0;
    Buffer input(n * c * width * width, narrow, 1.0f), weight(k * c * kernel * kernel, narrow, 0.5f);
    Buffer output(n * k * extent * extent, narrow, 2), dy(output.size, narrow, 0.25f), dx(input.size, narrow, 2), dw(weight.size, narrow, 2), db(k, narrow, 0);
    if (narrow && kernel == 1)
    {
        vkdnnConvolutionFwdAlgoPerf_t forward{};
        vkdnnConvolutionBwdDataAlgoPerf_t backward{};
        int returned = 0;
        Buffer temporary(output.size, narrow, 0);
        OK(vkdnnFindConvolutionForwardAlgorithmEx(handle, x, input.data, f, weight.data, conv, y, temporary.data, 1, &returned, &forward, nullptr, 0));
        REQUIRE(returned == 1 && forward.algo == VKDNN_CONVOLUTION_FWD_ALGO_DIRECT);
        temporary.check(c * 0.5f);
        OK(vkdnnFindConvolutionBackwardDataAlgorithmEx(handle, f, weight.data, y, dy.data, conv, x, temporary.data, 1, &returned, &backward, nullptr, 0));
        REQUIRE(returned == 1 && backward.algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_0);
    }
    OK(vkdnnConvolutionForward(handle, &one, x, input.data, f, weight.data, conv, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT, nullptr, 0, &half, y, output.data));
    output.check(c * kernel * kernel * 0.5f + 1);
    OK(vkdnnConvolutionBackwardFilter(handle, &one, x, input.data, y, dy.data, conv, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0, nullptr, 0, &half, f, dw.data));
    dw.check(n * extent * extent * 0.25f + 1);
    OK(vkdnnConvolutionBackwardData(handle, &one, f, weight.data, y, dy.data, conv, VKDNN_CONVOLUTION_BWD_DATA_ALGO_0, nullptr, 0, &half, x, dx.data));
    if (kernel == 1) { dx.check(k * 0.125f + 1); }
    else
    {
        std::vector<float> values(dx.size);
        Buffer wide(dx.size, false, 0);
        OK(vkdnnConvertDataEx(handle, dx.size, dx.data, type, wide.data, VKDNN_DATA_FLOAT));
        RT(vkMemcpy(values.data(), wide.data, wide.bytes(), vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < dx.size; ++i)
        {
            auto taps = [&](int pos)
            {
                return std::min({ pos + 1, width - pos, kernel });
            };
            REQUIRE(values[i] == 1 + k * 0.125f * taps(i % width) * taps(i / width % width));
        }
    }
    OK(vkdnnConvolutionBackwardBias(handle, &one, y, dy.data, &zero, bias, db.data));
    db.check(n * extent * extent * 0.25f);
    OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_CHANNEL, &one, y, dy.data, &zero, y, output.data));
    output.check(1.f / k);
    Buffer gradient(output.size, narrow, 1);
    OK(vkdnnSoftmaxBackward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_CHANNEL, &one, y, output.data, y, dy.data, &zero, y, gradient.data));
    gradient.check(0);
    OK(vkdnnDestroyConvolutionDescriptor(conv));
    OK(vkdnnDestroyFilterDescriptor(f));
    OK(vkdnnDestroyTensorDescriptor(bias));
    OK(vkdnnDestroyTensorDescriptor(y));
    OK(vkdnnDestroyTensorDescriptor(x));
}

static void training(vkdnnHandle_t h)
{
    const float one = 1, zero = 0;
    Buffer x(16, true, 1), y(16, true, 0), dy(16, true, 1), dx(16, true, 0);
    Buffer scale(4, false, 1), bias(4, false, 0), ds(4, false, 0), db(4, false, 0), stats(8, false, 0), inv(4, false, 0);
    OK(vkdnnLayerNormForwardStatsBFloat16(h, 4, 4, x.bf(), scale.fp(), bias.fp(), 1e-5f, y.bf(), stats.fp()));
    y.check(0);
    OK(vkdnnLayerNormBackwardStatsBFloat16(h, 4, 4, x.bf(), scale.fp(), stats.fp(), dy.bf(), dx.bf(), ds.fp(), db.fp()));
    dx.check(0);
    db.check(4);
    OK(vkdnnRmsNormForwardBFloat16(h, 4, 4, x.bf(), scale.fp(), 1e-5f, y.bf(), inv.fp()));
    y.check(1);
    OK(vkdnnRmsNormBackwardBFloat16(h, 4, 4, x.bf(), scale.fp(), inv.fp(), dy.bf(), dx.bf(), ds.fp()));
    ds.check(4 / std::sqrt(1.00001f));

    vkdnnTensorDescriptor_t t, bn;
    OK(vkdnnCreateTensorDescriptor(&t));
    OK(vkdnnCreateTensorDescriptor(&bn));
    OK(vkdnnSetTensor4dDescriptor(t, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, 4, 4, 1, 1));
    OK(vkdnnDeriveBNTensorDescriptor(bn, t, VKDNN_BATCHNORM_SPATIAL));
    OK(vkdnnBatchNormalizationForwardTraining(h, VKDNN_BATCHNORM_SPATIAL, &one, &zero, t, x.data, t, y.data, bn, scale.data, bias.data, 0, nullptr, nullptr, 1e-4, stats.data, inv.data));
    y.check(0);
    OK(vkdnnBatchNormalizationBackward(h, VKDNN_BATCHNORM_SPATIAL, &one, &zero, &one, &zero, t, x.data, t, dy.data, t, dx.data, bn, scale.data, ds.data, db.data, 1e-4, stats.data, inv.data));
    dx.check(0);
    ds.check(0);
    db.check(4);
    vkdnnDropoutDescriptor_t drop;
    OK(vkdnnCreateDropoutDescriptor(&drop));
    OK(vkdnnSetDropoutDescriptor(drop, h, 0, nullptr, 0, 123));
    OK(vkdnnDropoutForward(h, drop, t, x.data, t, y.data, stats.data, stats.bytes()));
    y.check(1);
    OK(vkdnnDropoutBackward(h, drop, t, dy.data, t, dx.data, stats.data, stats.bytes()));
    dx.check(1);
    OK(vkdnnDropoutForward(h, drop, t, y.data, t, y.data, stats.data, stats.bytes()));
    y.check(1);
    REQUIRE(vkdnnDropoutForward(h, drop, t, x.data, t, y.data, x.data, x.bytes()) == VKDNN_STATUS_NOT_SUPPORTED);
    OK(vkdnnDestroyDropoutDescriptor(drop));
    vkdnnActivationDescriptor_t act;
    OK(vkdnnCreateActivationDescriptor(&act));
    OK(vkdnnSetActivationDescriptor(act, VKDNN_ACTIVATION_RELU, VKDNN_NOT_PROPAGATE_NAN, 0));
    OK(vkdnnActivationForward(h, act, &one, t, x.data, &one, t, y.data));
    y.check(2);
    OK(vkdnnActivationBackward(h, act, &one, t, y.data, t, dy.data, t, x.data, &one, t, dx.data));
    dx.check(2);
    OK(vkdnnDestroyActivationDescriptor(act));
    OK(vkdnnSetTensor(h, t, y.data, &one));
    OK(vkdnnAddTensor(h, &one, t, x.data, &one, t, y.data));
    y.check(2);
    vkdnnOpTensorDescriptor_t op;
    OK(vkdnnCreateOpTensorDescriptor(&op));
    OK(vkdnnSetOpTensorDescriptor(op, VKDNN_OP_TENSOR_MUL, VKDNN_DATA_FLOAT, VKDNN_NOT_PROPAGATE_NAN));
    OK(vkdnnOpTensor(h, op, &one, t, x.data, &one, t, y.data, &one, t, dx.data));
    dx.check(4);
    OK(vkdnnDestroyOpTensorDescriptor(op));
    vkdnnLRNDescriptor_t lrn;
    OK(vkdnnCreateLRNDescriptor(&lrn));
    OK(vkdnnSetLRNDescriptor(lrn, 1, 1, 1, 1));
    OK(vkdnnLRNCrossChannelForward(h, lrn, VKDNN_LRN_CROSS_CHANNEL_DIM1, &one, t, x.data, &zero, t, y.data));
    y.check(.5f);
    OK(vkdnnLRNCrossChannelBackward(h, lrn, VKDNN_LRN_CROSS_CHANNEL_DIM1, &one, t, y.data, t, dy.data, t, x.data, &zero, t, dx.data));
    dx.check(0);
    OK(vkdnnDestroyLRNDescriptor(lrn));
    OK(vkdnnSetTensor4dDescriptor(t, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, 1, 4, 2, 2));
    OK(vkdnnSetTensor4dDescriptor(bn, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, 1, 4, 1, 1));
    vkdnnPoolingDescriptor_t pool;
    OK(vkdnnCreatePoolingDescriptor(&pool));
    OK(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING, VKDNN_NOT_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2));
    Buffer pooled(4, true, 0);
    OK(vkdnnPoolingForward(h, pool, &one, t, x.data, &zero, bn, pooled.data));
    pooled.check(1);
    OK(vkdnnPoolingBackward(h, pool, &one, bn, pooled.data, bn, dy.data, t, x.data, &zero, t, dx.data));
    dx.check(0.25f);
    OK(vkdnnDestroyPoolingDescriptor(pool));
    OK(vkdnnDestroyTensorDescriptor(t));
    OK(vkdnnDestroyTensorDescriptor(bn));

    Buffer k(16, true, 1), v(16, true, 2), dk(16, true, 0), dv(16, true, 0), probs(16, false, 0), scratch(16, false, 0);
    vkdnnSdpaShape shape{ 1, 1, 1, 4, 4, 4, 0, 0.5f };
    OK(vkdnnSdpaForwardBFloat16(h, shape, x.bf(), k.bf(), v.bf(), probs.fp(), y.bf()));
    y.check(2);
    probs.check(0.25f);
    OK(vkdnnSdpaBackwardBFloat16(h, shape, x.bf(), k.bf(), v.bf(), probs.fp(), dy.bf(), scratch.fp(), dx.bf(), dk.bf(), dv.bf()));
    dv.check(1);
    dx.check(0);
    vkdnnSdpaOptions options{};
    options.shape = shape;
    OK(vkdnnSdpaStreamingForwardBFloat16(h, &options, x.bf(), k.bf(), v.bf(), nullptr, probs.fp(), y.bf()));
    y.check(2);
    OK(vkdnnSdpaStreamingBackwardBFloat16(h, &options, x.bf(), k.bf(), v.bf(), nullptr, probs.fp(), y.bf(), dy.bf(), dx.bf(), dk.bf(), dv.bf()));
    dv.check(1);
    const int32_t bounds[] = { 0, 4, 0, 4, 0, 4, 0, 4 };
    RT(vkMemcpy(stats.data, bounds, sizeof(bounds), vkdnnMemcpyHostToDevice));
    auto* ranges = static_cast<int32_t*>(stats.data);
    OK(vkdnnSdpaRangeForwardBFloat16(h, &options, x.bf(), k.bf(), v.bf(), ranges, 4, probs.fp(), y.bf()));
    y.check(2);
    OK(vkdnnSdpaRangeBackwardBFloat16(h, &options, x.bf(), k.bf(), v.bf(), ranges, probs.fp(), y.bf(), dy.bf(), dx.bf(), dk.bf(), dv.bf()));
    dv.check(1);
    OK(vkdnnExpertLinearForwardBFloat16(h, 4, 1, 4, 4, 0, nullptr, x.bf(), k.bf(), nullptr, y.bf()));
    y.check(4);
    OK(vkdnnExpertLinearBackwardBFloat16(h, 4, 1, 4, 4, 0, nullptr, x.bf(), k.bf(), nullptr, dy.bf(), nullptr, dx.bf(), scratch.fp()));
    dx.check(4);
    scratch.check(4);
    Buffer ids(4, false, 0), grad(4, false, 0), table(4, true, 2);
    vkdnnTensorView indices{ 1, 1, 1, 4, ids.data, nullptr }, weights{ 1, 1, 1, 4, table.data, grad.data }, out{ 1, 1, 4, 4, y.data, dy.data };
    OK(vkdnnEmbeddingForwardBFloat16(h, indices, weights, out));
    y.check(2);
    OK(vkdnnEmbeddingBackwardBFloat16(h, indices, weights, out, 0));
    grad.check(4);
    Buffer param(16, false, 1), m(16, false, 0), variance(16, false, 0);
    OK(vkdnnAdamWUpdateBFloat16(h, 16, dy.bf(), param.fp(), m.fp(), variance.fp(), 0.1f, 0.5f, 0.5f, 1e-8f, 0, 1));
    param.check(0.9f);
    m.check(0.5f);
    variance.check(0.5f);
    Buffer a(16, true, 1.001f), b(16, true, 2.002f), c(16, false, 0);
    OK(vkdnnLinearForwardBFloat16(h, 4, 4, 4, a.bf(), b.bf(), scale.fp(), c.fp()));
    c.check(9);
}

static void softmaxGradient(vkdnnHandle_t handle)
{
    vkdnnTensorDescriptor_t desc;
    OK(vkdnnCreateTensorDescriptor(&desc));
    const float one = 1, zero = 0;
    constexpr int rows = 10;
    for (int width : { 1, 3, 31, 32, 33, 49, 63, 64, 65 })
    {
        OK(vkdnnSetTensor4dDescriptor(desc, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, rows, width, 1, 1));
        const int count = rows * width;
        Buffer y(count + 2, true, 0), dy(count + 2, true, 0), dx(count + 2, true, -1);
        std::vector<uint16_t> values(count), gradients(count), result(count + 2);
        for (int row = 0; row < rows; ++row)
        {
            values[row * width] = Buffer::encode(width == 1 ? 1.f : 0.5f);
            values[(row + 1) * width - 1] = values[row * width];
            gradients[row * width] = Buffer::encode(float(row + 1));
        }
        RT(vkMemcpy(y.bf() + 2, values.data(), count * sizeof(uint16_t), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dy.bf() + 2, gradients.data(), count * sizeof(uint16_t), vkdnnMemcpyHostToDevice));
        OK(vkdnnSoftmaxBackward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_INSTANCE,
            &one, desc, y.bf() + 2, desc, dy.bf() + 2, &zero, desc, dx.bf() + 2));
        RT(vkDeviceSynchronize());
        RT(vkMemcpy(result.data(), dx.data, dx.bytes(), vkdnnMemcpyDeviceToHost));
        REQUIRE(result[0] == Buffer::encode(-1) && result[1] == Buffer::encode(-1));
        for (int i = 0; i < count; ++i)
        {
            float expected = 0;
            if (width > 1 && i % width == 0) { expected = (i / width + 1) * 0.25f; }
            if (width > 1 && i % width == width - 1) { expected = -(i / width + 1) * 0.25f; }
            if (expected == 0) { REQUIRE((result[i + 2] & 0x7fff) == 0); }
            else
            {
                REQUIRE(result[i + 2] == Buffer::encode(expected));
            }
        }
    }
    OK(vkdnnDestroyTensorDescriptor(desc));
}

int main()
{
    int devices = 0;
    if (vkGetDeviceCount(&devices) == vkdnnErrorNoDevice || !devices) { return 77; }
    vkdnnHandle_t handle;
    OK(vkdnnCreate(&handle));
    for (bool narrow : { true, false })
    {
        convolution(handle, narrow, 1);
        convolution(handle, narrow, 3);
    }
    softmaxGradient(handle);
    training(handle);
    vkdnnStream_t stream;
    RT(vkStreamCreate(&stream));
    OK(vkdnnSetStream(handle, stream));
    convolution(handle, true, 1);
    OK(vkdnnSetStream(handle, nullptr));
    RT(vkStreamDestroy(stream));
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: BF16 convolution, normalization, activation, pooling, attention, experts, embedding, AdamW and linear projection");
}
