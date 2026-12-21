#include "vkdnn/vkdnn.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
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
#define RT(x) REQUIRE((x) == vkdnnSuccess)
#define DNN(x) REQUIRE((x) == VKDNN_STATUS_SUCCESS)

struct Buffer
{
    void* base = nullptr;
    float* data;
    Buffer(size_t count, size_t offset)
    {
        RT(vkMalloc(&base, (count + offset) * sizeof(float)));
        data = static_cast<float*>(base) + offset;
    }
    ~Buffer() { RT(vkFree(base)); }
    void put(const std::vector<float>& values) { RT(vkMemcpy(data, values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice)); }
    std::vector<float> get(size_t count) const
    {
        std::vector<float> values(count);
        RT(vkMemcpy(values.data(), data, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        return values;
    }
};

void verify(vkdnnExecutionMode mode, int n, int c, int h, int w, size_t offset)
{
    RT(vkSetExecutionMode(mode));
    vkdnnHandle_t handle;
    vkdnnTensorDescriptor_t dyDesc, dbDesc;
    DNN(vkdnnCreate(&handle));
    DNN(vkdnnCreateTensorDescriptor(&dyDesc));
    DNN(vkdnnCreateTensorDescriptor(&dbDesc));
    DNN(vkdnnSetTensor4dDescriptor(dyDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    DNN(vkdnnSetTensor4dDescriptor(dbDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, 1, 1));
    size_t area = size_t(h) * w;
    std::vector<float> values(size_t(n) * c * area);
    std::vector<float> reference(c);
    for (size_t index = 0; index < values.size(); ++index)
    {
        const auto channel = index / area % c;
        values[index] = float(int((index * 13 + channel) % 31) - 15) / 64.0f + float(channel + 1) / 1024.0f;
        reference[channel] += values[index];
    }
    Buffer gradient(values.size(), offset), first(c, 1), second(c, 3);
    gradient.put(values);
    constexpr float alpha = 0.75f, zero = 0.0f, one = 1.0f;
    auto run = [&](const float* input, const float& scale, const float& beta, const Buffer& output)
    {
        DNN(vkdnnConvolutionBackwardBias(handle, &scale, dyDesc, input, &beta, dbDesc, output.data));
    };
    first.put(std::vector<float>(c, NAN));
    second.put(std::vector<float>(c, 2.0f));
    int iterations = 1;
    if (mode == vkdnnExecutionAsynchronous) { iterations = 37; }
    for (int i = 0; i < iterations; ++i)
    {
        run(gradient.data, alpha, zero, first);
        run(gradient.data, alpha, one, second);
    }
    auto result0 = first.get(c), result1 = second.get(c);
    for (int channel = 0; channel < c; ++channel)
    {
        REQUIRE(result0[channel] == alpha * reference[channel]);
        const double expected = 2.0 + double(iterations) * alpha * reference[channel];
        REQUIRE(std::abs(result1[channel] - expected) <= 3e-6 * std::abs(expected));
    }
    run(nullptr, zero, one, first);
    REQUIRE(first.get(c) == result0);
    values.back() = NAN;
    gradient.put(values);
    run(gradient.data, alpha, zero, first);
    result0 = first.get(c);
    REQUIRE(std::isnan(result0.back()));
    for (int channel = 0; channel + 1 < c; ++channel) { REQUIRE(result0[channel] == alpha * reference[channel]); }
    values.back() = INFINITY;
    gradient.put(values);
    run(gradient.data, alpha, zero, first);
    REQUIRE(first.get(c).back() == INFINITY);
    run(gradient.data, alpha, zero, first);
    DNN(vkdnnDestroyTensorDescriptor(dbDesc));
    DNN(vkdnnDestroyTensorDescriptor(dyDesc));
    DNN(vkdnnDestroy(handle));
}

void verifyRandom()
{
    std::mt19937 rng(51943);
    vkdnnHandle_t handle;
    vkdnnTensorDescriptor_t dyDesc, dbDesc;
    DNN(vkdnnCreate(&handle));
    DNN(vkdnnCreateTensorDescriptor(&dyDesc));
    DNN(vkdnnCreateTensorDescriptor(&dbDesc));
    for (int trial = 0; trial < 8; ++trial)
    {
        const int c = 1 + trial % 4;
        const int h = 32 + int(rng() % 40), w = 64 + int(rng() % 70);
        const int area = h * w, n = (262144 + area - 1) / area + 2 + int(rng() % 21);
        DNN(vkdnnSetTensor4dDescriptor(dyDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
        DNN(vkdnnSetTensor4dDescriptor(dbDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, 1, 1));
        RT(vkSetExecutionMode(trial % 2 ? vkdnnExecutionAsynchronous : vkdnnExecutionSynchronous));
        std::vector<float> values(size_t(n) * c * area), old(c);
        std::vector<double> ref(c);
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = std::generate_canonical<float, 24>(rng) * 2.0f - 1.0f;
            ref[i / area % c] += values[i];
        }
        for (float& value : old) { value = std::generate_canonical<float, 24>(rng) * -3.0f; }
        Buffer gradient(values.size(), trial % 4), result(c, (trial + 1) % 4);
        gradient.put(values);
        const float alpha = trial % 2 ? -0.625f : 1.25f;
        auto run = [&](float beta)
        {
            DNN(vkdnnConvolutionBackwardBias(handle, &alpha, dyDesc, gradient.data, &beta, dbDesc, result.data));
            return result.get(c);
        };
        for (float beta : { -0.0f, 1.0f, -0.375f })
        {
            if (beta == 0.0f) { result.put(std::vector<float>(c, NAN)); }
            else
            {
                result.put(old);
            }
            auto output = run(beta);
            for (int channel = 0; channel < c; ++channel)
            {
                const double expected = alpha * ref[channel] + beta * old[channel];
                REQUIRE(std::abs(output[channel] - expected) <= 0.0003 + 3e-6 * std::abs(expected));
            }
        }
        auto first = size_t(rng() % values.size());
        auto second = first / area * area + (first % area + 5) % area;
        int changed = int(first / area % c);
        values[first] = INFINITY;
        values[second] = -INFINITY;
        gradient.put(values);
        REQUIRE(std::isnan(run(0)[changed]));
        values[first] = NAN;
        values[second] = 1.0f;
        gradient.put(values);
        auto output = run(0);
        for (int channel = 0; channel < c; ++channel)
        {
            if (channel == changed) { REQUIRE(std::isnan(output[channel])); }
            else
            {
                const double expected = alpha * ref[channel];
                REQUIRE(std::abs(output[channel] - expected) <= 0.0003 + 3e-6 * std::abs(expected));
            }
        }
    }
    // Cover short column reductions with offsets, both row bounds and a channel tail.
    for (int n : { 16, 31, 64, 79, 127, 128, 129, 65536, 65537, 100352, 131075 })
    {
        const int c = n < 256 ? (n == 127 ? 1031 : 1040) : (n % 2 ? 67 : 96);
        DNN(vkdnnSetTensor4dDescriptor(dyDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, 1, 1));
        DNN(vkdnnSetTensor4dDescriptor(dbDesc, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, c, 1, 1));
        std::vector<float> values(size_t(n) * c);
        std::vector<double> reference(c);
        for (size_t i = 0; i < values.size(); ++i)
        {
            values[i] = std::generate_canonical<float, 24>(rng) * 2.0f - 1.0f;
            reference[i % c] += values[i];
        }
        Buffer gradient(values.size(), 3), result(c, 1);
        gradient.put(values);
        result.put(std::vector<float>(c, NAN));
        constexpr float one = 1, zero = 0;
        DNN(vkdnnConvolutionBackwardBias(handle, &one, dyDesc, gradient.data, &zero, dbDesc, result.data));
        auto output = result.get(c);
        for (int j = 0; j < c; ++j) { REQUIRE(std::abs(output[j] - reference[j]) <= 0.0002 + 3e-6 * std::abs(reference[j])); }
    }
    DNN(vkdnnDestroyTensorDescriptor(dbDesc));
    DNN(vkdnnDestroyTensorDescriptor(dyDesc));
    DNN(vkdnnDestroy(handle));
    RT(vkDeviceReset());
}

int main()
{
    int devices = 0;
    auto status = vkGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && !devices)) { return 77; }
    RT(status);
    verify(vkdnnExecutionAsynchronous, 83, 3, 41, 79, 1);
    RT(vkDeviceReset());
    verify(vkdnnExecutionSynchronous, 72, 2, 64, 64, 0);
    RT(vkDeviceReset());
    verifyRandom();
    std::puts("PASS: chunked convolution bias, randomized NCHW offsets and tails, beta0/1/general, nonfinite values, queued reuse and reset");
}
