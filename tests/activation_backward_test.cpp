#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define REQUIRE(c) \
    do \
    { \
        if (!(c)) \
        { \
            std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #c); \
            std::exit(1); \
        } \
    } while (0)
#define OK(c) REQUIRE((c) == VKDNN_STATUS_SUCCESS)
#define RT(c) REQUIRE((c) == vkdnnSuccess)
static double activate(int mode, double x)
{
    if (mode == VKDNN_ACTIVATION_RELU) { return std::max(x, 0.0); }
    if (mode == VKDNN_ACTIVATION_SIGMOID) { return 1.0 / (1.0 + std::exp(-x)); }
    if (mode == VKDNN_ACTIVATION_GELU_ERF) { return 0.5 * x * std::erfc(-x / std::sqrt(2.0)); }
    if (mode == VKDNN_ACTIVATION_GELU_TANH) { return 0.5 * x * (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x))); }
    return std::tanh(x);
}
static void compare(float actual, double expected, double tolerance = 4e-5)
{
    if (std::isnan(expected)) { REQUIRE(std::isnan(actual)); }
    else if (std::isinf(expected)) { REQUIRE(actual == expected); }
    else
    {
        if (!(std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected))))
        {
            std::fprintf(stderr, "actual %.9g expected %.12g\n", actual, expected);
            REQUIRE(false);
        }
    }
}
static void testExtendedActivations(vkdnnHandle_t handle)
{
    struct Example
    {
        vkdnnActivationMode_t mode;
        double coef;
        float x, y, derivative;
    };
    constexpr float seluScale = 1.0507009873554805f;
    constexpr float seluAlpha = 1.6732632423543772f;
    const Example examples[] = {
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, -2, 0, 0 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, -0.0f, 0, 0 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, 0.75f, 0.75f, 1 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, 1.5f, 1.5f, 0 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, INFINITY, 1.5f, 0 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 1.5, NAN, 0, 0 },
        { VKDNN_ACTIVATION_CLIPPED_RELU, 0, 4, 0, 0 },
        { VKDNN_ACTIVATION_ELU, 2.5, -1, 2.5f * std::expm1(-1.f), 2.5f * std::exp(-1.f) },
        { VKDNN_ACTIVATION_ELU, 1e8, -1e-8f, 1e8f * std::expm1(-1e-8f), 1e8f * std::exp(-1e-8f) },
        { VKDNN_ACTIVATION_ELU, 2.5, 0, 0, 2.5f },
        { VKDNN_ACTIVATION_ELU, 2.5, 3, 3, 1 },
        { VKDNN_ACTIVATION_ELU, 2.5, -INFINITY, -2.5f, 0 },
        { VKDNN_ACTIVATION_ELU, 0, -3, 0, 0 },
        { VKDNN_ACTIVATION_ELU, -2.5, -1, -2.5f * std::expm1(-1.f), -2.5f * std::exp(-1.f) },
        { VKDNN_ACTIVATION_LEAKY_RELU, -0.25, -2, 0.5f, -0.25f },
        { VKDNN_ACTIVATION_LEAKY_RELU, -0.25, -0.0f, -0.0f, 1 },
        { VKDNN_ACTIVATION_LEAKY_RELU, -0.25, NAN, NAN, -0.25f },
        { VKDNN_ACTIVATION_LEAKY_RELU, 0, -2, 0, 0 },
        { VKDNN_ACTIVATION_SELU, 0, 0, 0, seluScale * seluAlpha },
        { VKDNN_ACTIVATION_SELU, 0, 1, seluScale, seluScale },
        { VKDNN_ACTIVATION_SELU, 0, -1, seluScale * seluAlpha * std::expm1(-1.f), seluScale * seluAlpha * std::exp(-1.f) },
        { VKDNN_ACTIVATION_SIN, 0, 2, std::sin(2.f), std::cos(2.f) },
        { VKDNN_ACTIVATION_COS, 0, -2, std::cos(-2.f), -std::sin(-2.f) },
        { VKDNN_ACTIVATION_SIN_PLUS, 0, -2, -1 + 0.5f * std::sin(-2.f), 0.5f + 0.5f * std::cos(-2.f) },
        { VKDNN_ACTIVATION_SIN_STEP, 0, 0.001f, std::round(std::sin(201.06192982974676f * 0.001f) * 256) / 256, std::cos(0.001f) },
        { VKDNN_ACTIVATION_SIN_STEP, 0, -0.02f, std::round(std::sin(201.06192982974676f * -0.02f) * 256) / 256, std::cos(-0.02f) },
        { VKDNN_ACTIVATION_SIN_STEP, 0, INFINITY, NAN, NAN },
        { VKDNN_ACTIVATION_ZIGZAG, 0, -2, 0, -100 },
        { VKDNN_ACTIVATION_ZIGZAG, 0, 1, -1, -100 },
        { VKDNN_ACTIVATION_ZIGZAG, 0, -1, -1, -100 },
        { VKDNN_ACTIVATION_ZIGZAG, 0, 0.99f, 0.99f, 1 },
        { VKDNN_ACTIVATION_ZIGZAG, 0, NAN, NAN, 1 },
    };
    constexpr int elements = 259;
    constexpr size_t dataBytes = elements * sizeof(float);
    std::vector<float> source(elements), old(elements), actual(elements);
    std::vector<float> gradient(elements, -0.5f);
    void* data[4]{};
    for (auto& buffer : data) { RT(vkMalloc(&buffer, dataBytes)); }
    RT(vkMemcpy(data[2], gradient.data(), dataBytes, vkdnnMemcpyHostToDevice));
    vkdnnTensorDescriptor_t tensor = nullptr;
    vkdnnActivationDescriptor_t descriptor = nullptr;
    OK(vkdnnCreateTensorDescriptor(&tensor));
    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 7, 1, 1, 37));
    OK(vkdnnCreateActivationDescriptor(&descriptor));
    const float alpha = -1.25f, beta = 0.5f, overwrite = 0;
    // Check both signs at quantization boundaries. First round the angle
    // and the sine to FP32, then round half steps away from zero.
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    if (prop.vendorId == 0x1002)
    {
        OK(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_SIN_STEP, VKDNN_NOT_PROPAGATE_NAN, 0));
        for (int i = 0; i < elements; ++i)
        {
            source[i] = (float(i - elements / 2) + 0.5f) / 32.f + 0.0032958984375f;
        }
        source[0] = 0.7689208984375f;
        source[1] = -source[0];
        RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        const float one = 1;
        OK(vkdnnActivationForward(handle, descriptor, &one, tensor, data[0], &overwrite, tensor, data[1]));
        RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < elements; ++i)
        {
            float angle = 201.06192982974676f * source[i];
            float wave = float(std::sin(double(angle)));
            REQUIRE(actual[i] == std::round(wave * 256) / 256);
        }
    }
    // Aligned writes with a partial final workgroup.
    const Example vectorCases[] = {
        { VKDNN_ACTIVATION_LEAKY_RELU, 0.125, -2, -0.25f, 0 },
        { VKDNN_ACTIVATION_SELU, 0, -1e-5f, seluScale * seluAlpha * std::expm1(-1e-5f), 0 },
        { VKDNN_ACTIVATION_SIN, 0, -0.25f, std::sin(-0.25f), 0 },
        { VKDNN_ACTIVATION_COS, 0, INFINITY, NAN, 0 },
        { VKDNN_ACTIVATION_SIN_PLUS, 0, 1, 0.5f + 0.5f * std::sin(1.f), 0 },
        { VKDNN_ACTIVATION_ZIGZAG, 0, -1, -1, 0 },
        { VKDNN_ACTIVATION_ABS, 0, -2, 2, 0 },
        { VKDNN_ACTIVATION_SOFTPLUS, 0, -INFINITY, 0, 0 },
        { VKDNN_ACTIVATION_SOFTPLUS, 0, 0, std::log(2.f), 0 }
    };
    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 252));
    for (const auto& example : vectorCases)
    {
        const float one = 1;
        OK(vkdnnSetActivationDescriptor(descriptor, example.mode, VKDNN_NOT_PROPAGATE_NAN, example.coef));
        std::fill(source.begin(), source.end(), example.x);
        source[1] = NAN;
        source[252] = 123;
        RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(data[1], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        OK(vkdnnActivationForward(handle, descriptor, &one, tensor, data[0], &overwrite, tensor, data[1]));
        RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < 252; ++i) { compare(actual[i], i == 1 ? NAN : example.y); }
        REQUIRE(actual[252] == 123);
    }
    // Distinct offsets and a partial group exercise the vector address units.
    for (auto mode : { VKDNN_ACTIVATION_ABS, VKDNN_ACTIVATION_HARDSWISH, VKDNN_ACTIVATION_SIGMOID,
             VKDNN_ACTIVATION_HARDSIGMOID, VKDNN_ACTIVATION_TANH })
    {
        const float one = 1;
        OK(vkdnnSetActivationDescriptor(descriptor, mode, VKDNN_NOT_PROPAGATE_NAN, 0));
        OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 244));
        for (int i = 0; i < elements; ++i) { source[i] = float(i - 127); }
        source[4] = -0.f;
        source[5] = -INFINITY;
        source[6] = INFINITY;
        source[247] = NAN;
        RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(data[1], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        OK(vkdnnActivationForward(handle, descriptor, &one, tensor, static_cast<float*>(data[0]) + 4,
            &overwrite, tensor, static_cast<float*>(data[1]) + 8));
        RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
        if (mode == VKDNN_ACTIVATION_ABS) { REQUIRE(!std::signbit(actual[8])); }
        for (int i = 0; i < elements; ++i)
        {
            if (i < 8 || i >= 252) { compare(actual[i], source[i]); continue; }
            const double v = source[i - 4];
            double expected = std::abs(v);
            if (mode == VKDNN_ACTIVATION_SIGMOID) { expected = 1 / (1 + std::exp(-v)); }
            if (mode == VKDNN_ACTIVATION_HARDSWISH) { expected = v <= -3 ? 0 : v >= 3 ? v : v * (v + 3) / 6; }
            if (mode == VKDNN_ACTIVATION_HARDSIGMOID) { expected = v <= -3 ? 0 : v >= 3 ? 1 : (v + 3) / 6; }
            if (mode == VKDNN_ACTIVATION_TANH) { expected = std::tanh(v); }
            compare(actual[i], expected);
        }
    }
    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 7, 1, 1, 37));
    for (const auto& example : examples)
    {
        OK(vkdnnSetActivationDescriptor(descriptor, example.mode, VKDNN_NOT_PROPAGATE_NAN, example.coef));
        for (int i = 0; i < elements; ++i)
        {
            source[i] = i % 2 == 0 ? example.x : 0.5f;
            old[i] = float(i % 7) * 0.125f;
        }
        RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(data[1], old.data(), dataBytes, vkdnnMemcpyHostToDevice));
        RT(vkMemset(data[3], 0xff, dataBytes));
        OK(vkdnnActivationForward(handle, descriptor, &alpha, tensor, data[0], &beta, tensor, data[1]));
        RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < elements; i += 2) { compare(actual[i], alpha * example.y + beta * old[i]); }
        OK(vkdnnActivationBackward(handle, descriptor, &alpha, tensor, data[1], tensor, data[2], tensor, data[0], &overwrite, tensor, data[3]));
        RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < elements; i += 2) { compare(actual[i], alpha * gradient[i] * example.derivative); }
    }
    REQUIRE(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_CLIPPED_RELU, VKDNN_NOT_PROPAGATE_NAN, -1) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_ELU, VKDNN_NOT_PROPAGATE_NAN, INFINITY) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_LEAKY_RELU, VKDNN_NOT_PROPAGATE_NAN, 1e40) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_SIN, VKDNN_NOT_PROPAGATE_NAN, 2) == VKDNN_STATUS_NOT_SUPPORTED);
    OK(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_CLIPPED_RELU, VKDNN_PROPAGATE_NAN, 1.5));
    OK(vkdnnActivationForward(handle, descriptor, &alpha, tensor, data[0], &overwrite, tensor, data[1]));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    REQUIRE(std::isnan(actual[0]));
    OK(vkdnnActivationBackward(handle, descriptor, &alpha, tensor, data[1], tensor, data[2], tensor, data[0], &overwrite, tensor, data[3]));
    RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
    REQUIRE(std::isnan(actual[0]));
    OK(vkdnnSetActivationDescriptor(descriptor, VKDNN_ACTIVATION_LEAKY_RELU, VKDNN_NOT_PROPAGATE_NAN, 0.02));
    OK(vkdnnActivationForward(handle, descriptor, &overwrite, tensor, nullptr, &overwrite, tensor, data[1]));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    for (float value : actual) { compare(value, 0); }
    OK(vkdnnActivationBackward(handle, descriptor, &overwrite, tensor, nullptr, tensor, nullptr, tensor, nullptr, &overwrite, tensor, data[3]));
    RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
    for (float value : actual) { compare(value, 0); }

    source[0] = -2;
    source[1] = 9;
    RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
    vkdnnTensorView input{ 7, 1, 1, 37, data[0], data[3] }, output{ 7, 1, 1, 37, data[1], data[2] };
    OK(vkdnnActivationForwardEx(handle, input, output, VKDNN_HELPER_CLIPPED_RELU, 1, 0));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    compare(actual[1], 6);
    OK(vkdnnActivationForwardExWithCoef(handle, input, output, VKDNN_HELPER_LEAKY_RELU, 0.125, 1, 0));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    compare(actual[0], -0.25);
    OK(vkdnnActivationBackwardExWithCoef(handle, input, output, VKDNN_HELPER_LEAKY_RELU, 0.125, 2, 0));
    OK(vkdnnActivationBackwardExWithCoef(handle, input, output, VKDNN_HELPER_LEAKY_RELU, 0.125, 2, 2));
    RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
    compare(actual[0], -0.375);
    compare(actual[1], -3);

    const float edges[] = { -80, -20, -0.f, 0, 100, -INFINITY, INFINITY, NAN };
    const float absValues[] = { 80, 20, 0, 0, 100, INFINITY, INFINITY, NAN };
    const float absDerivatives[] = { -1, -1, 0, 0, 1, -1, 1, NAN };
    constexpr int edgeCount = sizeof(edges) / sizeof(*edges);
    std::copy_n(edges, edgeCount, source.begin());
    RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
    OK(vkdnnActivationForwardEx(handle, input, output, VKDNN_HELPER_ABS, 1, 0));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    for (int i = 0; i < edgeCount; ++i) { compare(actual[i], absValues[i]); }
    REQUIRE(!std::signbit(actual[2]));
    OK(vkdnnActivationBackwardEx(handle, input, output, VKDNN_HELPER_ABS, 2, 0));
    RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
    for (int i = 0; i < edgeCount; ++i) { compare(actual[i], -absDerivatives[i]); }

    OK(vkdnnActivationForwardEx(handle, input, output, VKDNN_HELPER_SOFTPLUS, 2, 0));
    RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
    for (int i = 0; i < 2; ++i) { compare(actual[i] / std::exp(edges[i]), 2); }
    const double softplusValues[] = { std::log(2.0), std::log(2.0), 100, 0, INFINITY, NAN };
    for (int i = 2; i < edgeCount; ++i) { compare(actual[i], 2 * softplusValues[i - 2]); }
    OK(vkdnnActivationBackwardEx(handle, input, output, VKDNN_HELPER_SOFTPLUS, 2, 0));
    RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
    for (int i = 0; i < 2; ++i) { compare(actual[i] / std::exp(edges[i]), -1); }
    const float sigmoidValues[] = { 0.5f, 0.5f, 1, 0, 1, NAN };
    for (int i = 2; i < edgeCount; ++i) { compare(actual[i], -sigmoidValues[i - 2]); }
    // Aligned vectors and scalar tails use the same endpoint derivatives.
    const float points[] = { -INFINITY, -6, -3, -2, -1, 0, 1, 2, 3, 6, INFINITY, NAN };
    std::copy_n(points, 12, source.begin());
    RT(vkMemcpy(data[0], source.data(), dataBytes, vkdnnMemcpyHostToDevice));
    for (int length : { 12, 13 })
    {
        input.n = output.n = 1;
        input.w = output.w = length;
        for (auto kind : { VKDNN_HELPER_SILU, VKDNN_HELPER_HARDSWISH, VKDNN_HELPER_HARDSIGMOID })
        {
            OK(vkdnnActivationForwardEx(handle, input, output, kind, 1, 0));
            RT(vkMemcpy(actual.data(), data[1], dataBytes, vkdnnMemcpyDeviceToHost));
            double deriv[12];
            for (int i = 0; i < 12; ++i)
            {
                double v = points[i], value = v;
                deriv[i] = v;
                if (kind == VKDNN_HELPER_HARDSIGMOID && !std::isnan(v))
                {
                    value = std::clamp(v + 3.0, 0.0, 6.0) / 6;
                    deriv[i] = std::abs(v) < 3 ? 1.0 / 6 : 0;
                }
                else if (std::isinf(v))
                {
                    if (v < 0) { value = 0; }
                    deriv[i] = double(v > 0);
                }
                else if (kind == VKDNN_HELPER_SILU)
                {
                    double sigmoid = 1 / (1 + std::exp(-v));
                    value = v * sigmoid;
                    deriv[i] = sigmoid * (1 + v * (1 - sigmoid));
                }
                else if (!std::isnan(v))
                {
                    value = v * std::clamp(v + 3.0, 0.0, 6.0) / 6;
                    deriv[i] = v / 3 + 0.5;
                    if (v <= -3) { deriv[i] = 0; }
                    if (v >= 3) { deriv[i] = 1; }
                }
                compare(actual[i], value);
            }
            OK(vkdnnActivationBackwardEx(handle, input, output, kind, 1, 0));
            OK(vkdnnActivationBackwardEx(handle, input, output, kind, 2, 1));
            RT(vkMemcpy(actual.data(), data[3], dataBytes, vkdnnMemcpyDeviceToHost));
            for (int i = 0; i < 12; ++i) { compare(actual[i], -1.5 * deriv[i]); }
        }
    }
    OK(vkdnnDestroyActivationDescriptor(descriptor));
    OK(vkdnnDestroyTensorDescriptor(tensor));
    for (auto buffer : data) { RT(vkFree(buffer)); }
    std::puts("Extended activations, CUDA surrogate gradients and coefficients passed");
}
static void testExtendedForwardRoutes(vkdnnHandle_t handle)
{
    constexpr int alignedCount = 1540, capacity = alignedCount + 8;
    constexpr float guard = -17.25f;
    constexpr size_t bytes = capacity * sizeof(float);
    const float samples[] = { -INFINITY, -3, std::nextafter(-0.125f, -1.0f), -0.125f, std::nextafter(-0.125f, 0.0f),
        -1e-8f, -0.0f, 0.0f, 0x1p-149f, 1e-20f, 0.75f, 1.5f, 9, INFINITY, NAN };
    std::vector<float> x(capacity), y(capacity), actual(capacity);
    void* input = nullptr;
    void* output = nullptr;
    RT(vkMalloc(&input, bytes));
    RT(vkMalloc(&output, bytes));
    vkdnnTensorDescriptor_t tensor = nullptr;
    vkdnnActivationDescriptor_t activation = nullptr;
    OK(vkdnnCreateTensorDescriptor(&tensor));
    OK(vkdnnCreateActivationDescriptor(&activation));
    struct Route
    {
        int count, inputOffset, outputOffset;
        float alpha, beta;
    };
    const Route routes[] = { { alignedCount, 4, 8, 1, 0 }, { alignedCount, 4, 0, 1, -0.0f },
        { alignedCount - 1, 4, 4, 1, 0 }, { alignedCount, 1, 4, 1, 0 }, { alignedCount, 4, 1, 1, 0 },
        { alignedCount, 4, 4, -1.25f, 0 }, { alignedCount, 4, 4, 1, 0.5f }, { alignedCount, 4, 4, 0, 0.5f } };
    for (auto mode : { VKDNN_ACTIVATION_CLIPPED_RELU, VKDNN_ACTIVATION_ELU })
    {
        const bool elu = mode == VKDNN_ACTIVATION_ELU;
        for (float coef : { 1.5f, 0.0f, elu ? -2.5f : 0.25f, elu ? 1e8f : 6.f })
        {
            for (auto nan : { VKDNN_NOT_PROPAGATE_NAN, VKDNN_PROPAGATE_NAN })
            {
                OK(vkdnnSetActivationDescriptor(activation, mode, nan, coef));
                for (const auto& route : routes)
                {
                    std::fill(x.begin(), x.end(), guard);
                    std::fill(y.begin(), y.end(), guard);
                    for (int i = 0; i < route.count; ++i)
                    {
                        x[route.inputOffset + i] = samples[i % (sizeof(samples) / sizeof(*samples))];
                        y[route.outputOffset + i] = NAN;
                        if (route.beta != 0 && i % 7 != 0) { y[route.outputOffset + i] = float(i % 11) * 0.125f; }
                    }
                    auto* inputRange = static_cast<float*>(input) + route.inputOffset;
                    auto* outputRange = static_cast<float*>(output) + route.outputOffset;
                    RT(vkMemcpy(input, x.data(), bytes, vkdnnMemcpyHostToDevice));
                    RT(vkMemcpy(output, y.data(), bytes, vkdnnMemcpyHostToDevice));
                    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, route.count));
                    OK(vkdnnActivationForward(handle, activation, &route.alpha, tensor, route.alpha == 0 ? nullptr : inputRange, &route.beta, tensor, outputRange));
                    RT(vkMemcpy(actual.data(), output, bytes, vkdnnMemcpyDeviceToHost));
                    for (int i = 0; i < capacity; ++i)
                    {
                        const int index = i - route.outputOffset;
                        if (index < 0 || index >= route.count)
                        {
                            REQUIRE(actual[i] == guard);
                            continue;
                        }
                        const float source = x[route.inputOffset + index];
                        double expected = 0;
                        if (route.alpha != 0)
                        {
                            double value = source;
                            if (std::isnan(source))
                            {
                                if (!elu && nan == VKDNN_NOT_PROPAGATE_NAN) { value = 0; }
                            }
                            else if (!elu) { value = std::clamp(source, 0.0f, coef); }
                            else if (source <= 0) { value = coef * std::expm1(double(source)); }
                            expected = route.alpha * value;
                        }
                        if (route.beta != 0) { expected += route.beta * y[i]; }
                        compare(actual[i], expected);
                        if (route.alpha == 1 && route.beta == 0 && source == 0 && elu)
                        {
                            REQUIRE(std::signbit(actual[i]) == std::signbit(expected));
                        }
                        if (route.alpha == 1 && route.beta == 0 && (route.count | route.inputOffset | route.outputOffset) % 4 == 0
                            && source == 0x1p-149f && (elu || coef > 0))
                        {
                            REQUIRE(std::memcmp(&actual[i], &source, sizeof(float)) == 0);
                        }
                    }
                }
            }
        }
        const float one = 1, zero = 0;
        OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, alignedCount));
        REQUIRE(vkdnnActivationForward(handle, activation, &one, tensor, input, &zero, tensor, input) == VKDNN_STATUS_NOT_SUPPORTED);
    }
    OK(vkdnnDestroyActivationDescriptor(activation));
    OK(vkdnnDestroyTensorDescriptor(tensor));
    RT(vkFree(input));
    RT(vkFree(output));
}

static void testPairedBackwardTail(vkdnnHandle_t handle)
{
    constexpr int count = 1028, offset = 4, capacity = count + 2 * offset;
    constexpr size_t bytes = capacity * sizeof(float);
    constexpr float guard = -23.0f, alpha = -1.25f, beta = 0.5f;
    float samples[] = { -1, -0.0f, 0x1p-149f, 0.5f, 1.5f, INFINITY, NAN };
    std::vector<float> input(capacity, guard), gradient(capacity, -0.5f), prior(capacity, guard), output(capacity);
    for (int i = 0; i < count; ++i)
    {
        input[offset + i] = samples[i % (sizeof(samples) / sizeof(*samples))];
        prior[offset + i] = (i % 7) * 0.125f;
    }
    void* device[4]{};
    for (auto& ptr : device) { RT(vkMalloc(&ptr, bytes)); }
    auto at = [&](int index)
    {
        return static_cast<float*>(device[index]) + offset;
    };
    RT(vkMemcpy(device[0], input.data(), bytes, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(device[1], gradient.data(), bytes, vkdnnMemcpyHostToDevice));
    vkdnnTensorDescriptor_t tensor = nullptr;
    vkdnnActivationDescriptor_t activation = nullptr;
    OK(vkdnnCreateTensorDescriptor(&tensor));
    OK(vkdnnCreateActivationDescriptor(&activation));
    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, count));
    for (auto mode : { VKDNN_ACTIVATION_ELU, VKDNN_ACTIVATION_CLIPPED_RELU })
    {
        constexpr float coefficient = 1.5f;
        OK(vkdnnSetActivationDescriptor(activation, mode, VKDNN_PROPAGATE_NAN, coefficient));
        RT(vkMemcpy(device[3], prior.data(), bytes, vkdnnMemcpyHostToDevice));
        OK(vkdnnActivationBackward(handle, activation, &alpha, tensor, at(2), tensor, at(1), tensor, at(0), &beta, tensor, at(3)));
        RT(vkMemcpy(output.data(), device[3], bytes, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < capacity; ++i)
        {
            if (i < offset || i >= count + offset)
            {
                REQUIRE(output[i] == guard);
                continue;
            }
            const float value = input[i];
            float derivative = value;
            if (!std::isnan(value))
            {
                if (mode == VKDNN_ACTIVATION_ELU) { derivative = value > 0 ? 1.0f : coefficient * std::exp(value); }
                else
                {
                    derivative = value > 0 && value < coefficient ? 1.0f : 0.0f;
                }
            }
            compare(output[i], alpha * (gradient[i] * derivative) + beta * prior[i]);
        }
    }
    OK(vkdnnDestroyActivationDescriptor(activation));
    OK(vkdnnDestroyTensorDescriptor(tensor));
    for (auto ptr : device) { RT(vkFree(ptr)); }
}

int main()
{
    int devices = 0;
    auto status = vkGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && devices == 0))
    {
        std::puts("SKIP: no Vulkan device");
        return 77;
    }
    RT(status);
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    vkdnnHandle_t handle = nullptr;
    vkdnnActivationDescriptor_t activation = nullptr, unsetActivation = nullptr;
    vkdnnTensorDescriptor_t tensor = nullptr, unset = nullptr, different = nullptr;
    OK(vkdnnCreate(&handle));
    testExtendedActivations(handle);
    testExtendedForwardRoutes(handle);
    testPairedBackwardTail(handle);
    {
        void* data = nullptr;
        void* gradient = nullptr;
        RT(vkMalloc(&data, 2 * sizeof(float)));
        RT(vkMalloc(&gradient, 2 * sizeof(float)));
        float values[2] = { -2, 3 };
        float gradients[2] = { 4, 5 };
        RT(vkMemcpy(data, values, sizeof(values), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(gradient, gradients, sizeof(gradients), vkdnnMemcpyHostToDevice));
        vkdnnTensorView view{ 1, 1, 1, 2, data, gradient };
        OK(vkdnnActivationForwardEx(handle, view, view, VKDNN_HELPER_RELU, 2, 1));
        RT(vkMemcpy(values, data, sizeof(values), vkdnnMemcpyDeviceToHost));
        compare(values[0], -2);
        compare(values[1], 9);
        OK(vkdnnActivationBackwardEx(handle, view, view, VKDNN_HELPER_RELU, 2, 1));
        RT(vkMemcpy(gradients, gradient, sizeof(gradients), vkdnnMemcpyDeviceToHost));
        compare(gradients[0], 4);
        compare(gradients[1], 15);
        REQUIRE(vkdnnActivationForwardEx(handle, {}, view, VKDNN_HELPER_RELU, 1, 0) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnActivationForwardEx(handle, view, view, static_cast<vkdnnActivationKind>(99), 1, 0) == VKDNN_STATUS_NOT_SUPPORTED);
        RT(vkFree(gradient));
        RT(vkFree(data));
        std::puts("Execution helpers aliasing, accumulation and invalid parameters passed");
    }
    {
        void* allocation[4]{};
        for (auto& pointer : allocation) { RT(vkMalloc(&pointer, 2 * sizeof(float))); }
        for (int direction = 0; direction < 3; ++direction)
        {
            for (bool alias : { false, true })
            {
                float inputValues[2] = { 2, 3 }, weightValues[2] = { 4, 0 }, gradientValues[2] = { 5, 7 }, initial[2] = { 11, 13 };
                RT(vkMemcpy(allocation[0], inputValues, sizeof(inputValues), vkdnnMemcpyHostToDevice));
                RT(vkMemcpy(allocation[1], weightValues, sizeof(weightValues), vkdnnMemcpyHostToDevice));
                RT(vkMemcpy(allocation[2], gradientValues, sizeof(gradientValues), vkdnnMemcpyHostToDevice));
                RT(vkMemcpy(allocation[3], initial, sizeof(initial), vkdnnMemcpyHostToDevice));
                void* destination = alias ? allocation[0] : allocation[3];
                vkdnnTensorView input{ 1, 1, 1, 2, allocation[0], destination };
                vkdnnTensorView weights{ 1, 1, 1, 1, allocation[1], destination };
                vkdnnTensorView output{ 1, 1, 1, 2, destination, allocation[2] };
                if (direction == 0) { OK(vkdnnConvolutionForwardEx(handle, input, weights, output, 1, 1, 0, 0, 2, 0.5f, VKDNN_CONVOLUTION_FWD_ALGO_DIRECT)); }
                else if (direction == 1) { OK(vkdnnConvolutionBackwardDataEx(handle, input, weights, output, 1, 1, 0, 0, 2, 0.5f, VKDNN_CONVOLUTION_BWD_DATA_ALGO_0)); }
                else
                {
                    OK(vkdnnConvolutionBackwardFilterEx(handle, input, weights, output, 1, 1, 0, 0, 2, 0.5f, VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0));
                }
                float actual[2]{};
                RT(vkMemcpy(actual, destination, sizeof(actual), vkdnnMemcpyDeviceToHost));
                double priorFirst = alias ? 2 : 11;
                double priorSecond = alias ? 3 : 13;
                if (direction == 0)
                {
                    compare(actual[0], 16 + 0.5 * priorFirst);
                    compare(actual[1], 24 + 0.5 * priorSecond);
                }
                else if (direction == 1)
                {
                    compare(actual[0], 40 + 0.5 * priorFirst);
                    compare(actual[1], 56 + 0.5 * priorSecond);
                }
                else
                {
                    compare(actual[0], 62 + 0.5 * priorFirst);
                }
                if (!alias)
                {
                    int count = 0;
                    if (direction == 0)
                    {
                        vkdnnConvolutionFwdAlgoPerf_t result{};
                        OK(vkdnnFindConvolutionForwardAlgorithmViewEx(handle, input, weights, output, 1, 1, 0, 0, 1, &count, &result));
                        if (count != 1 || result.status != VKDNN_STATUS_SUCCESS) { std::abort(); }
                        OK(vkdnnConvolutionForwardEx(handle, input, weights, output, 1, 1, 0, 0, 1, 0, result.algo));
                    }
                    else if (direction == 1)
                    {
                        vkdnnConvolutionBwdDataAlgoPerf_t result{};
                        OK(vkdnnFindConvolutionBackwardDataAlgorithmViewEx(handle, input, weights, output, 1, 1, 0, 0, 1, &count, &result));
                        if (count != 1 || result.status != VKDNN_STATUS_SUCCESS) { std::abort(); }
                        OK(vkdnnConvolutionBackwardDataEx(handle, input, weights, output, 1, 1, 0, 0, 1, 0, result.algo));
                    }
                    else
                    {
                        vkdnnConvolutionBwdFilterAlgoPerf_t result{};
                        OK(vkdnnFindConvolutionBackwardFilterAlgorithmViewEx(handle, input, weights, output, 1, 1, 0, 0, 1, &count, &result));
                        if (count != 1 || result.status != VKDNN_STATUS_SUCCESS) { std::abort(); }
                        OK(vkdnnConvolutionBackwardFilterEx(handle, input, weights, output, 1, 1, 0, 0, 1, 0, result.algo));
                    }
                    RT(vkMemcpy(actual, destination, sizeof(actual), vkdnnMemcpyDeviceToHost));
                    if (direction == 0)
                    {
                        compare(actual[0], 8);
                        compare(actual[1], 12);
                    }
                    else if (direction == 1)
                    {
                        compare(actual[0], 20);
                        compare(actual[1], 28);
                    }
                    else
                    {
                        compare(actual[0], 31);
                    }
                }
            }
        }
        for (auto pointer : allocation) { RT(vkFree(pointer)); }
        std::puts("Convolution helpers direct/alias outputs and beta accumulation passed");
    }
    {
        void* buffers[4]{};
        for (auto& pointer : buffers) { RT(vkMalloc(&pointer, 4 * sizeof(float))); }
        for (bool alias : { false, true })
        {
            float values[4] = { 1, 3, 2, 4 }, gradients[4] = { 5, 0, 0, 0 }, prior[4] = { 2, 2, 2, 2 };
            RT(vkMemcpy(buffers[0], values, sizeof(values), vkdnnMemcpyHostToDevice));
            RT(vkMemcpy(buffers[1], prior, sizeof(prior), vkdnnMemcpyHostToDevice));
            RT(vkMemcpy(buffers[2], gradients, sizeof(gradients), vkdnnMemcpyHostToDevice));
            RT(vkMemcpy(buffers[3], prior, sizeof(prior), vkdnnMemcpyHostToDevice));
            void* destination = alias ? buffers[0] : buffers[1];
            vkdnnTensorView input{ 1, 1, 2, 2, buffers[0], buffers[3] };
            vkdnnTensorView output{ 1, 1, 1, 1, destination, buffers[2] };
            OK(vkdnnPoolingForwardEx(handle, input, output, VKDNN_POOLING_MAX, 2, 2, 2, 2, 0, 0, 2, 0.5f));
            float actual[4]{};
            RT(vkMemcpy(actual, destination, sizeof(float), vkdnnMemcpyDeviceToHost));
            compare(actual[0], alias ? 8.5 : 9.0);
            RT(vkMemcpy(buffers[0], values, sizeof(values), vkdnnMemcpyHostToDevice));
            input.gradient = alias ? buffers[0] : buffers[3];
            output.data = buffers[1];
            OK(vkdnnPoolingBackwardEx(handle, input, output, VKDNN_POOLING_MAX, 2, 2, 2, 2, 0, 0, 2, 0.5f));
            RT(vkMemcpy(actual, input.gradient, sizeof(actual), vkdnnMemcpyDeviceToHost));
            for (int index = 0; index < 4; ++index)
            {
                double expected = alias ? values[index] * 0.5 : 1;
                if (index == 3) { expected += 10; }
                compare(actual[index], expected);
            }
        }
        for (auto pointer : buffers) { RT(vkFree(pointer)); }
        std::puts("Pooling helpers direct/alias outputs and beta accumulation passed");
    }
    OK(vkdnnCreateActivationDescriptor(&activation));
    OK(vkdnnCreateActivationDescriptor(&unsetActivation));
    OK(vkdnnCreateTensorDescriptor(&tensor));
    OK(vkdnnCreateTensorDescriptor(&unset));
    OK(vkdnnCreateTensorDescriptor(&different));
    OK(vkdnnSetTensor4dDescriptor(different, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    constexpr int capacity = 65541;
    void* allocation[4]{};
    void* pointer[4]{};
    for (int i = 0; i < 4; ++i)
    {
        RT(vkMalloc(&allocation[i], capacity * sizeof(float)));
        pointer[i] = static_cast<char*>(allocation[i]) + 4;
    }
    float alpha = 1, beta = 0;
    auto backward = [&]
    {
        return vkdnnActivationBackward(handle, activation, &alpha, tensor, pointer[1], tensor, pointer[2],
            tensor, pointer[0], &beta, tensor, pointer[3]);
    };
    std::mt19937 random(8321);
    std::uniform_real_distribution<float> distribution(-4, 4);
    for (int size : { 1, 63, 64, 65, 256, 65539 })
    {
        int batch = 1, width = size;
        if (size == 256)
        {
            batch = 4;
            width = 64;
        }
        OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, batch, 1, 1, width));
        std::vector<float> x(size), y(size), dy(size), prior(size), actual(size);
        for (int mode : { VKDNN_ACTIVATION_RELU, VKDNN_ACTIVATION_SIGMOID, VKDNN_ACTIVATION_TANH, VKDNN_ACTIVATION_GELU_TANH, VKDNN_ACTIVATION_GELU_ERF })
        {
            for (int nan = 0; nan < 2; ++nan)
            {
                OK(vkdnnSetActivationDescriptor(activation, vkdnnActivationMode_t(mode), vkdnnNanPropagation_t(nan), 0));
                for (int i = 0; i < size; ++i)
                {
                    x[i] = distribution(random);
                    dy[i] = distribution(random);
                    prior[i] = distribution(random);
                }
                const float edge[] = { 0, -0.f, 1e-7f, -1e-7f, 1000, -1000, INFINITY, -INFINITY, NAN };
                for (int i = 0; i < std::min(size, 9); ++i) { x[i] = edge[i]; }
                for (int i = 0; i < size; ++i) { y[i] = float(activate(mode, x[i])); }
                if (size > 32)
                {
                    dy[20] = NAN;
                    dy[21] = INFINITY;
                    dy[22] = -INFINITY;
                }
                RT(vkMemcpy(pointer[0], x.data(), size * 4, vkdnnMemcpyHostToDevice));
                RT(vkMemcpy(pointer[1], y.data(), size * 4, vkdnnMemcpyHostToDevice));
                RT(vkMemcpy(pointer[2], dy.data(), size * 4, vkdnnMemcpyHostToDevice));
                for (float a : { 1.f, -1.3f, 0.f })
                {
                    for (float b : { 0.f, 0.7f })
                    {
                        alpha = a;
                        beta = b;
                        if (b == 0) { std::fill(prior.begin(), prior.end(), NAN); }
                        else
                        {
                            for (auto& v : prior) { v = distribution(random); }
                        }
                        RT(vkMemcpy(pointer[3], prior.data(), size * 4, vkdnnMemcpyHostToDevice));
                        OK(backward());
                        RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
                        for (int i = 0; i < size; ++i)
                        {
                            double derivative;
                            if (mode == VKDNN_ACTIVATION_RELU)
                            {
                                derivative = x[i] > 0 ? 1 : 0;
                                if (std::isnan(x[i]) && nan) { derivative = NAN; }
                            }
                            else if (mode == VKDNN_ACTIVATION_SIGMOID) { derivative = double(y[i]) * (1 - double(y[i])); }
                            else if (mode == VKDNN_ACTIVATION_GELU_ERF)
                            {
                                const double value = x[i];
                                derivative = 0.5 * std::erfc(-value / std::sqrt(2.0)) + value * std::exp(-0.5 * value * value) / std::sqrt(2.0 * std::acos(-1.0));
                            }
                            else if (mode == VKDNN_ACTIVATION_GELU_TANH)
                            {
                                double value = x[i];
                                double t = std::tanh(0.7978845608 * (value + 0.044715 * value * value * value));
                                derivative = 0.5 * (1 + t) + 0.5 * value * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * value * value);
                            }
                            else
                            {
                                derivative = 1 - double(y[i]) * y[i];
                            }
                            double expected = 0;
                            if (a != 0) { expected = a * (double(dy[i]) * derivative); }
                            if (b != 0) { expected += b * double(prior[i]); }
                            compare(actual[i], expected);
                        }
                    }
                }
            }
        }
    }
    // Differentiate the actual GPU forward objective, not just a duplicate derivative formula.
    constexpr int size = 8;
    OK(vkdnnSetTensor4dDescriptor(tensor, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, 2, 1, 2));
    std::vector<float> x(size), dy(size), actual(size), plus(size), minus(size);
    for (int i = 0; i < size; ++i)
    {
        x[i] = float(i) * 0.4f - 1.3f;
        dy[i] = distribution(random);
    }
    alpha = 1;
    beta = 0;
    for (int mode : { VKDNN_ACTIVATION_RELU, VKDNN_ACTIVATION_SIGMOID, VKDNN_ACTIVATION_TANH, VKDNN_ACTIVATION_GELU_TANH, VKDNN_ACTIVATION_GELU_ERF })
    {
        OK(vkdnnSetActivationDescriptor(activation, vkdnnActivationMode_t(mode), VKDNN_PROPAGATE_NAN, 0));
        RT(vkMemcpy(pointer[0], x.data(), size * 4, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(pointer[2], dy.data(), size * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnActivationForward(handle, activation, &alpha, tensor, pointer[0], &beta, tensor, pointer[1]));
        OK(backward());
        RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < size; ++i)
        {
            constexpr float step = 0.002f;
            float original = x[i];
            x[i] = original + step;
            RT(vkMemcpy(pointer[0], x.data(), size * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnActivationForward(handle, activation, &alpha, tensor, pointer[0], &beta, tensor, pointer[1]));
            RT(vkMemcpy(plus.data(), pointer[1], size * 4, vkdnnMemcpyDeviceToHost));
            x[i] = original - step;
            RT(vkMemcpy(pointer[0], x.data(), size * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnActivationForward(handle, activation, &alpha, tensor, pointer[0], &beta, tensor, pointer[1]));
            RT(vkMemcpy(minus.data(), pointer[1], size * 4, vkdnnMemcpyDeviceToHost));
            double difference = 0;
            for (int j = 0; j < size; ++j) { difference += double(dy[j]) * (plus[j] - minus[j]); }
            compare(actual[i], difference / (2 * step), 8e-4);
            x[i] = original;
        }
    }
    // y, not x, determines sigmoid/tanh derivatives; the caller supplies unscaled y.
    std::fill(x.begin(), x.end(), NAN);
    std::fill(dy.begin(), dy.end(), 2.f);
    std::vector<float> y(size, 0.25f);
    RT(vkMemcpy(pointer[0], x.data(), size * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(pointer[1], y.data(), size * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(pointer[2], dy.data(), size * 4, vkdnnMemcpyHostToDevice));
    for (int mode : { VKDNN_ACTIVATION_SIGMOID, VKDNN_ACTIVATION_TANH })
    {
        OK(vkdnnSetActivationDescriptor(activation, vkdnnActivationMode_t(mode), VKDNN_NOT_PROPAGATE_NAN, 0));
        OK(backward());
        RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
        for (float v : actual) { compare(v, mode == VKDNN_ACTIVATION_SIGMOID ? 0.375 : 1.875); }
    }
    auto call = [&](vkdnnHandle_t h, vkdnnActivationDescriptor_t a, vkdnnTensorDescriptor_t t,
                    const void* yp, const void* dyp, const void* xp, const void* ap, const void* bp, void* output)
    {
        return vkdnnActivationBackward(h, a, ap, t, yp, tensor, dyp, tensor, xp, bp, tensor, output);
    };
    auto bad = [&](vkdnnStatus_t result)
    {
        REQUIRE(result == VKDNN_STATUS_BAD_PARAM);
    };
    REQUIRE(call(nullptr, activation, tensor, pointer[1], pointer[2], pointer[0], &alpha, &beta, pointer[3]) == VKDNN_STATUS_NOT_INITIALIZED);
    for (auto t : { unset, different, vkdnnTensorDescriptor_t(nullptr) })
    {
        bad(call(handle, activation, t, pointer[1], pointer[2], pointer[0], &alpha, &beta, pointer[3]));
    }
    bad(call(handle, unsetActivation, tensor, pointer[1], pointer[2], pointer[0], &alpha, &beta, pointer[3]));
    bad(call(handle, nullptr, tensor, pointer[1], pointer[2], pointer[0], &alpha, &beta, pointer[3]));
    bad(call(handle, activation, tensor, pointer[1], pointer[2], pointer[0], nullptr, &beta, pointer[3]));
    bad(call(handle, activation, tensor, pointer[1], pointer[2], pointer[0], &alpha, nullptr, pointer[3]));
    bad(call(handle, activation, tensor, pointer[1], pointer[2], pointer[0], pointer[0], &beta, pointer[3]));
    bad(call(handle, activation, tensor, pointer[1], pointer[2], pointer[0], &alpha, pointer[1], pointer[3]));
    for (int input = 0; input < 4; ++input)
    {
        RT(vkMemcpy(pointer[3], dy.data(), size * 4, vkdnnMemcpyHostToDevice));
        void* saved = pointer[input];
        for (void* invalid : { static_cast<void*>(nullptr), static_cast<void*>(x.data()),
                 static_cast<void*>(static_cast<char*>(allocation[input]) + 1),
                 static_cast<void*>(static_cast<char*>(allocation[input]) + capacity * 4 - 4) })
        {
            pointer[input] = invalid;
            bad(backward());
        }
        pointer[input] = saved;
        RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
        for (float v : actual) { compare(v, 2); }
    }
    for (int input = 0; input < 3; ++input)
    {
        void* saved = pointer[input];
        pointer[input] = pointer[3];
        REQUIRE(backward() == VKDNN_STATUS_NOT_SUPPORTED);
        pointer[input] = static_cast<char*>(pointer[3]) + 4;
        REQUIRE(backward() == VKDNN_STATUS_NOT_SUPPORTED);
        pointer[input] = saved;
    }
    // Inputs may alias each other; same-allocation disjoint output ranges are supported.
    OK(call(handle, activation, tensor, pointer[1], pointer[1], pointer[1], &alpha, &beta, pointer[3]));
    OK(call(handle, activation, tensor, pointer[0], pointer[0], pointer[0], &alpha, &beta,
        static_cast<char*>(pointer[0]) + size * 4));
    REQUIRE(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_IDENTITY, VKDNN_PROPAGATE_NAN, 0) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetTensor4dDescriptor(unset, VKDNN_TENSOR_NHWC, VKDNN_DATA_FLOAT, 1, 1, 1, 1) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetTensor4dDescriptor(unset, VKDNN_TENSOR_NCHW, VKDNN_DATA_HALF, 1, 1, 1, 1) == VKDNN_STATUS_NOT_SUPPORTED);
    alpha = 0;
    beta = 0;
    RT(vkMemset(pointer[3], 0xff, size * 4));
    OK(call(handle, activation, tensor, nullptr, nullptr, nullptr, &alpha, &beta, pointer[3]));
    RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
    for (float v : actual) { compare(v, 0); }
    beta = 2;
    RT(vkMemcpy(pointer[3], dy.data(), size * 4, vkdnnMemcpyHostToDevice));
    OK(call(handle, activation, tensor, pointer[3], pointer[3], pointer[3], &alpha, &beta, pointer[3]));
    RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
    for (float v : actual) { compare(v, 4); }
    for (float a : { NAN, INFINITY, 1.f })
    {
        for (float b : { NAN, INFINITY, 0.f, 1.f })
        {
            alpha = a;
            beta = b;
            RT(vkMemset(pointer[3], 0xff, size * 4));
            OK(backward());
            RT(vkMemcpy(actual.data(), pointer[3], size * 4, vkdnnMemcpyDeviceToHost));
            double expected = double(a) * 1.875;
            if (b != 0) { expected = NAN; }
            for (float v : actual) { compare(v, expected); }
        }
    }
    alpha = 1;
    beta = 0;
    if (devices > 1)
    {
        RT(vkSetDevice(1));
        bad(backward());
        void* foreign = nullptr;
        RT(vkMalloc(&foreign, size * 4));
        RT(vkSetDevice(0));
        bad(call(handle, activation, tensor, foreign, pointer[2], pointer[0], &alpha, &beta, pointer[3]));
        RT(vkFree(foreign));
        RT(vkSetDevice(1));
        RT(vkDeviceReset());
        RT(vkSetDevice(0));
    }
    else
    {
        std::puts("SKIP: cross-device ownership (one GPU)");
    }
    RT(vkFree(allocation[0]));
    allocation[0] = nullptr;
    bad(backward());
    RT(vkDeviceReset());
    bad(backward());
    for (int i = 0; i < 4; ++i)
    {
        RT(vkMalloc(&allocation[i], capacity * 4));
        pointer[i] = allocation[i];
        RT(vkMemset(pointer[i], 0, size * 4));
    }
    OK(backward());
    for (void* p : allocation) { RT(vkFree(p)); }
    OK(vkdnnDestroyActivationDescriptor(unsetActivation));
    OK(vkdnnDestroyActivationDescriptor(activation));
    bad(backward());
    OK(vkdnnDestroyTensorDescriptor(tensor));
    OK(vkdnnDestroyTensorDescriptor(unset));
    OK(vkdnnDestroyTensorDescriptor(different));
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("Activation backward CPU reference and GPU finite differences passed");
}
