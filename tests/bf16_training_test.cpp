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

static void longBiasGradient(vkdnnHandle_t handle)
{
    constexpr int rows = 32769, channels = 19;
    vkdnnTensorDescriptor_t input, output;
    OK(vkdnnCreateTensorDescriptor(&input));
    OK(vkdnnCreateTensorDescriptor(&output));
    OK(vkdnnSetTensor4dDescriptor(input, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, rows, channels, 1, 1));
    OK(vkdnnSetTensor4dDescriptor(output, VKDNN_TENSOR_NCHW, VKDNN_DATA_BFLOAT16, 1, channels, 1, 1));
    Buffer dy(rows * channels, true, 0), db(channels, true, 0);
    std::vector<uint16_t> values(rows * channels);
    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < channels; ++c) { values[r * channels + c] = Buffer::encode(r % 2 == 0 ? float(c + 1) : -float(c + 1)); }
    }
    RT(vkMemcpy(dy.data, values.data(), dy.bytes(), vkdnnMemcpyHostToDevice));
    const float one = 1, zero = 0;
    OK(vkdnnConvolutionBackwardBias(handle, &one, input, dy.data, &zero, output, db.data));
    RT(vkDeviceSynchronize());
    RT(vkMemcpy(values.data(), db.data, db.bytes(), vkdnnMemcpyDeviceToHost));
    for (int c = 0; c < channels; ++c) { REQUIRE(values[c] == Buffer::encode(float(c + 1))); }
    OK(vkdnnDestroyTensorDescriptor(output));
    OK(vkdnnDestroyTensorDescriptor(input));
}

static void convolution(vkdnnHandle_t handle, bool narrow, int kernel, int c = 16, int k = 32, int width = 8, int stride = 1, int dilation = 1)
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
    constexpr int n = 2;
    const int extent = (width - 1 - dilation * (kernel - 1)) / stride + 1;
    OK(vkdnnSetTensor4dDescriptor(x, VKDNN_TENSOR_NCHW, type, n, c, width, width));
    OK(vkdnnSetTensor4dDescriptor(y, VKDNN_TENSOR_NCHW, type, n, k, extent, extent));
    OK(vkdnnSetTensor4dDescriptor(bias, VKDNN_TENSOR_NCHW, type, 1, k, 1, 1));
    OK(vkdnnSetFilter4dDescriptor(f, type, VKDNN_TENSOR_NCHW, k, c, kernel, kernel));
    OK(vkdnnSetConvolution2dDescriptor(conv, 0, 0, stride, stride, dilation, dilation, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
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
    if (narrow)
    {
        Buffer gathered(dw.size, true, 2);
        OK(vkdnnConvolutionBackwardFilter(handle, &half, x, input.data, y, dy.data, conv, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER, nullptr, 0, &half, f, gathered.data));
        gathered.check(n * extent * extent * 0.125f + 1);
    }
    auto stored = [narrow](float value)
    {
        if (!narrow) { return value; }
        uint32_t bits = uint32_t(Buffer::encode(value)) << 16;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    };
    const auto dataAlgorithm = narrow && (k >= 256 || width >= 24) ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER : VKDNN_CONVOLUTION_BWD_DATA_ALGO_0;
    OK(vkdnnConvolutionBackwardData(handle, &one, f, weight.data, y, dy.data, conv, dataAlgorithm, nullptr, 0, &half, x, dx.data));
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
                int hits = 0;
                for (int tap = 0; tap < kernel; ++tap)
                {
                    const int origin = pos - tap * dilation;
                    if (origin >= 0 && origin % stride == 0 && origin / stride < extent) { ++hits; }
                }
                return hits;
            };
            REQUIRE(values[i] == stored(1 + k * 0.125f * taps(i % width) * taps(i / width % width)));
        }
    }
    OK(vkdnnConvolutionBackwardBias(handle, &one, y, dy.data, &zero, bias, db.data));
    db.check(n * extent * extent * 0.25f);
    OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_CHANNEL, &one, y, dy.data, &zero, y, output.data));
    output.check(1.f / k);
    Buffer gradient(output.size, narrow, 1);
    OK(vkdnnSoftmaxBackward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_CHANNEL, &one, y, output.data, y, dy.data, &zero, y, gradient.data));
    // Backward consumes the stored probability, including its BF16 rounding.
    const float probability = stored(1.f / k);
    gradient.check(probability * (0.25f - k * probability * 0.25f));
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
    // A partial row tile and a nonzero feature bias exercise the fused BF16 epilogue.
    constexpr uint32_t rows = 4097, cols = 256, depth = 128;
    Buffer features(rows * depth, true, 0.5f), projection(depth * cols, true, 0.25f);
    Buffer offset(cols + 4, false, 0.75f), projected(rows * cols, false, 0);
    OK(vkdnnLinearForwardBFloat16(h, rows, depth, cols, features.bf(), projection.bf(), offset.fp() + 4, projected.fp()));
    projected.check(16.75f);
    // Both axes end in partial tiles. The bias allocation ends at the last feature.
    constexpr uint32_t tailRows = 257, tailCols = 136, tailDepth = 96;
    Buffer tailInput(tailRows * tailDepth, true, 0.5f), tailWeight(tailDepth * tailCols, true, 0.25f);
    Buffer tailOffset(tailCols + 4, false, 0.75f), tailOutput(tailRows * tailCols, false, 0);
    OK(vkdnnLinearForwardBFloat16(h, tailRows, tailDepth, tailCols, tailInput.bf(), tailWeight.bf(), tailOffset.fp() + 4, tailOutput.fp()));
    tailOutput.check(12.75f);
    constexpr uint32_t splitRows = 129, splitCols = 256, splitDepth = 3072;
    Buffer splitInput(splitRows * splitDepth, true, 0.5f), splitWeight(splitDepth * splitCols, true, 0.25f);
    Buffer splitBias(splitCols + 4, false, 0.75f), splitOutput(splitRows * splitCols, false, 0);
    OK(vkdnnLinearForwardBFloat16(h, splitRows, splitDepth, splitCols, splitInput.bf(), splitWeight.bf(), splitBias.fp() + 4, splitOutput.fp()));
    splitOutput.check(384.75f);
}

static void softmaxGradient(vkdnnHandle_t handle)
{
    vkdnnTensorDescriptor_t desc;
    OK(vkdnnCreateTensorDescriptor(&desc));
    const float one = 1, zero = 0;
    constexpr int rows = 10;
    for (int width : { 1, 3, 31, 32, 33, 49, 63, 64, 65, 127, 128, 257, 511, 512 })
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

static void basicTrainingBf16(vkdnnHandle_t h)
{
    constexpr int n = 129;
    Buffer x(n, true, 2), y(n, true, 1), grad(n, true, 0), state(n, false, 4);
    OK(vkdnnAddNumberBFloat16(h, n, x.bf(), x.bf(), 1, 0.5f));
    x.check(2);
    OK(vkdnnMatrixMaxBackwardBFloat16(h, n, x.bf(), x.bf(), y.bf(), grad.bf(), grad.bf(), 0, 0.5f, 1));
    grad.check(0.5f);
    OK(vkdnnRmsPropUpdateBFloat16(h, n, x.bf(), state.fp(), x.bf(), 0.75f, 0));
    x.check(1);
    state.check(4);
    Buffer slope(1, false, 0.25f), neg(n, true, -2), dSlope(1, false, 0);
    vkdnnTensorView input{ 1, 1, 1, n, neg.data, grad.data }, weight{ 1, 1, 1, 1, slope.data, dSlope.data }, output{ 1, 1, 1, n, x.data, y.data };
    OK(vkdnnPReluForwardBFloat16(h, input, weight, output));
    x.check(-0.5f);
    OK(vkdnnPReluBackwardDataBFloat16(h, input, weight, output, 0));
    grad.check(0.25f);
    OK(vkdnnPReluBackwardSlopeBFloat16(h, input, weight, output, 0));
    dSlope.check(-2 * n);
    OK(vkdnnSignBFloat16(h, n, y.bf(), x.bf(), 1, 0));
    Buffer joined(2 * n, true, 0), joinedGrad(2 * n, true, 1);
    vkdnnTensorView pieces[] = { { 1, 1, 1, n, x.data, grad.data }, { 1, 1, 1, n, y.data, neg.data } };
    vkdnnTensorView both{ 1, 2, 1, n, joined.data, joinedGrad.data };
    OK(vkdnnConcatChannelsForwardBFloat16(h, 2, pieces, both));
    joined.check(1);
    OK(vkdnnConcatChannelsBackwardBFloat16(h, 2, pieces, both, 1));
    grad.check(1.25f);
    neg.check(-1);
    const int dimensions[] = { 3, 43 }, axes[] = { 1, 0 };
    OK(vkdnnPermuteNdBFloat16(h, 2, dimensions, axes, x.bf(), grad.bf(), 1));
    grad.check(2.25f);
    Buffer total(1, true, 0), bias(3, true, 0), dx(n, true, 0);
    OK(vkdnnReduceAxisBFloat16(h, VKDNN_REDUCE_TENSOR_ADD, 1, n, 1, x.bf(), total.bf()));
    total.check(n);
    OK(vkdnnAddBroadcastBackwardBFloat16(h, 43, 1, 1, 3, x.bf(), dx.bf(), bias.bf()));
    dx.check(1);
    bias.check(43);
    OK(vkdnnClipGradNormBFloat16(h, n, dx.bf(), state.fp(), 2));
    dx.check(0.5f);
    OK(vkdnnAccumulateGradBFloat16(h, n, x.bf(), dx.bf(), 1, 0.5f));
    dx.check(1.25f);
    Buffer pairs(n * 2, true, 0);
    OK(vkdnnSwiGLUForwardBFloat16(h, n, pairs.bf(), dx.bf()));
    dx.check(0);
    Buffer flag(1, false, 0);
    OK(vkdnnUnscaleCheckBFloat16(h, n, x.bf(), 0.5f, static_cast<int32_t*>(flag.data)));
    x.check(0.5f);
    int32_t found = -1;
    RT(vkMemcpy(&found, flag.data, sizeof(found), vkdnnMemcpyDeviceToHost));
    REQUIRE(found == 0);
    REQUIRE(vkdnnSignBFloat16(h, n - 1, x.bf(), x.bf() + 1, 1, 0) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnRmsPropUpdateBFloat16(h, n, x.bf(), y.fp(), grad.bf(), 0.75f, 0) != VKDNN_STATUS_SUCCESS);
}

static void moeReductionsBf16(vkdnnHandle_t h)
{
    constexpr int tokens = 5, experts = 64, width = 67, slots = tokens * experts;
    Buffer logits(slots, true, 0), ids(slots, false, 0), weights(slots, true, -1), grad(slots, true, 1), dx(slots, true, 2);
    std::vector<int32_t> indices(slots);
    for (int i = 0; i < slots; ++i) { indices[i] = i % experts; }
    RT(vkMemcpy(ids.data, indices.data(), ids.bytes(), vkdnnMemcpyHostToDevice));
    const auto* map = static_cast<const int32_t*>(ids.data);
    OK(vkdnnMoeGateForwardBFloat16(h, tokens, experts, experts, logits.bf(), map, weights.bf()));
    weights.check(1.0f / experts);
    OK(vkdnnMoeGateBackwardBFloat16(h, tokens, experts, experts, weights.bf(), map, grad.bf(), dx.bf(), 0.5f));
    dx.check(1);
    Buffer x(slots * width, true, 1), dy(tokens * width, true, 1), expertGrad(slots * width, true, 0), dw(slots, true, -1);
    OK(vkdnnMoeCombineBackwardBFloat16(h, tokens, experts, width, x.bf(), weights.bf(), dy.bf(), expertGrad.bf(), dw.bf(), nullptr, 0));
    expertGrad.check(1.0f / experts);
    dw.check(width);
    Buffer offsets(experts + 1, false, 0), scratch(tokens, false, 0), loss(1, false, 0);
    for (int i = 0; i <= experts; ++i) { indices[i] = i * tokens; }
    RT(vkMemcpy(offsets.data, indices.data(), offsets.bytes(), vkdnnMemcpyHostToDevice));
    OK(vkdnnMoeBalanceLossBFloat16(h, tokens, experts, experts, logits.bf(), static_cast<const int32_t*>(offsets.data), 1, scratch.fp(), loss.fp(), dx.bf(), 0));
    loss.check(1);
    dx.check(0);
}

static void reductionRowsBf16(vkdnnHandle_t handle)
{
    constexpr int outer = 131, width = 67;
    for (int inner : { 1, 3 })
    {
        const int rows = outer * inner;
        Buffer input(rows * width, true, 0), output(rows + 2, true, -1);
        std::vector<uint16_t> values(input.size);
        std::vector<uint16_t> expected(output.size, Buffer::encode(-1));
        for (int row = 0; row < rows; ++row)
        {
            int sum = 0;
            for (int j = 0; j < width; ++j)
            {
                const int value = (row + j) % 11 - 5;
                values[(row / inner * width + j) * inner + row % inner] = Buffer::encode(float(value));
                sum += value;
            }
            expected[row + 1] = Buffer::encode(float(sum));
        }
        RT(vkMemcpy(input.data, values.data(), input.bytes(), vkdnnMemcpyHostToDevice));
        OK(vkdnnReduceAxisBFloat16(handle, VKDNN_REDUCE_TENSOR_ADD, outer, width, inner, input.bf(), output.bf() + 1));
        RT(vkDeviceSynchronize());
        std::vector<uint16_t> actual(output.size);
        RT(vkMemcpy(actual.data(), output.data, output.bytes(), vkdnnMemcpyDeviceToHost));
        REQUIRE(actual == expected);
    }
}

static void networkBf16(vkdnnHandle_t h)
{
    Buffer x(8, true, 1), dx(8, true, 2), y(32, true, 0), dy(32, true, 1);
    vkdnnTensorView input{ 1, 1, 2, 4, x.data, dx.data }, out{ 1, 1, 4, 8, y.data, dy.data };
    OK(vkdnnNearestUpsampleForwardBFloat16(h, input, out));
    y.check(1);
    OK(vkdnnNearestUpsampleBackwardBFloat16(h, input, out, 0.5f));
    dx.check(5);
    OK(vkdnnTileForwardBFloat16(h, input, out));
    y.check(1);
    OK(vkdnnTileBackwardBFloat16(h, input, out, 1));
    dx.check(9);
    OK(vkdnnBilinearBackwardBFloat16(h, input, out, 0));
    dx.check(4);
    OK(vkdnnCausalMaskBFloat16(h, input, -2, 0));
    x.check(0);
    Buffer ids(1, false, -1), table(8, true, 1);
    OK(vkdnnEmbeddingForwardBFloat16(h, { 1, 1, 1, 1, ids.data, nullptr }, { 1, 1, 1, 8, table.data, nullptr }, { 1, 1, 1, 8, dx.data, nullptr }));
    dx.check(0);
    Buffer map(1, false, 0);
    auto index = static_cast<int32_t*>(map.data);
    OK(vkdnnSelectBlocksBFloat16(h, 1, 1, 1, table.bf(), index));
    OK(vkdnnMoeReorderBFloat16(h, 1, 1, 8, 1, index, table.bf(), dx.bf(), 0));
    dx.check(1);
    Buffer state(2, false, 0), loss(1, false, 0);
    OK(vkdnnL1LossMeanForwardBFloat16(h, 8, x.bf(), dx.bf(), loss.fp()));
    loss.check(1);
    OK(vkdnnIndexedCrossEntropyForwardBFloat16(h, { 1, 8, 1, 1, x.data, dx.data }, index, -100, state.fp()));
    OK(vkdnnIndexedCrossEntropyBackwardBFloat16(h, { 1, 8, 1, 1, x.data, dx.data }, index, -100, state.fp(), 1, 0));
    std::array<uint16_t, 8> values{};
    RT(vkMemcpy(values.data(), dx.data, dx.bytes(), vkdnnMemcpyDeviceToHost));
    REQUIRE(values.front() == Buffer::encode(-0.875f) && values.back() == Buffer::encode(0.125f));
    OK(vkdnnElementPowBFloat16(h, input, { 1, 1, 2, 4, dx.data, nullptr }, 3, -2));
    dx.check(-8);
    OK(vkdnnAbsMaxForwardBFloat16(h, 1, 8, dx.bf(), x.bf()));
    x.check(1);
    Buffer scale(1, false, 1), bias(1, false, 0), mean(1, false, 0), inv(1, false, 0), dw(1, false, 0), db(1, false, 0);
    vkdnnTensorView norm{ 1, 1, 2, 4, table.data, dy.data };
    OK(vkdnnGroupNormForwardBFloat16(h, input, norm, 1, 1e-5f, scale.fp(), bias.fp(), mean.fp(), inv.fp()));
    table.check(0);
    OK(vkdnnGroupNormBackwardBFloat16(h, input, norm, 1, scale.fp(), mean.fp(), inv.fp(), dw.fp(), db.fp()));
    dx.check(0);
    dw.check(0);
    db.check(8);
    Buffer workspace(11, false, 0), token(1, false, 0), dk(8, true, 0), dv(8, true, 2), dbias(1, false, 0);
    vkdnnTensorView q{ 1, 1, 1, 8, x.data, dx.data }, key{ 1, 1, 1, 8, x.data, dk.data }, value{ 1, 1, 1, 8, x.data, dv.data }, idx{ 1, 1, 1, 1, token.data, nullptr }, b{ 1, 1, 1, 1, bias.data, dbias.data }, result{ 1, 1, 1, 8, table.data, dy.data };
    OK(vkdnnLocalAttentionForwardBFloat16(h, q, key, value, idx, b, result, 1, workspace.data, workspace.bytes()));
    table.check(1);
    REQUIRE(vkdnnLocalAttentionBackwardBFloat16(h, q, key, value, idx, b, result, 1, 0, 0, 0, 0, workspace.data, workspace.bytes() - 1) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnLocalAttentionBackwardBFloat16(h, q, key, value, idx, b, result, 1, 0, 0, 0.5f, 0, workspace.data, workspace.bytes()));
    dx.check(0);
    dk.check(0);
    dv.check(2);
    dbias.check(0);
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
        if (narrow)
        {
            convolution(handle, true, 2, 256, 256, 9);
            convolution(handle, true, 1, 128, 128, 32);
            convolution(handle, true, 5, 128, 256, 32);
            convolution(handle, true, 5, 32, 32, 96);
            convolution(handle, true, 3, 32, 64, 67, 2, 2);
            convolution(handle, true, 5, 45, 24, 68, 2);
            convolution(handle, true, 7, 128, 256, 79, 2);
            convolution(handle, true, 7, 64, 64, 81);
            // Partial 16-pixel tile with multiple channel blocks.
            convolution(handle, true, 4, 32, 32, 30);
            convolution(handle, true, 5, 48, 96, 28);
            convolution(handle, true, 3, 11, 1, 10);
        }
    }
    longBiasGradient(handle);
    networkBf16(handle);
    basicTrainingBf16(handle);
    softmaxGradient(handle);
    training(handle);
    vkdnnStream_t stream;
    RT(vkStreamCreate(&stream));
    OK(vkdnnSetStream(handle, stream));
    moeReductionsBf16(handle);
    reductionRowsBf16(handle);
    convolution(handle, true, 1);
    OK(vkdnnSetStream(handle, nullptr));
    RT(vkStreamDestroy(stream));
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: BF16 convolution, normalization, activation, pooling, attention, experts, embedding, AdamW and linear projection");
}
