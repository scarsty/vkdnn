#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

namespace
{
void check(bool condition, const char* message)
{
    if (condition) { return; }
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

void ok(vkdnnStatus_t status)
{
    if (status == VKDNN_STATUS_SUCCESS) { return; }
    std::fprintf(stderr, "vkdnn status: %d\n", int(status));
    std::exit(1);
}

class Buffer
{
    float* device_ = nullptr;
    size_t size_;

public:
    explicit Buffer(size_t size, float initial = -321.0f) : size_(size)
    {
        void* ptr = nullptr;
        check(vkdnnMalloc(&ptr, (size + 2) * sizeof(float)) == vkdnnSuccess, "allocate");
        device_ = static_cast<float*>(ptr);
        std::vector<float> values(size + 2, initial);
        values.front() = values.back() = -321.0f;
        check(vkdnnMemcpy(device_, values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "initialize");
    }
    Buffer(std::initializer_list<float> values) : Buffer(values.size()) { put(std::vector<float>(values)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { vkdnnFree(device_); }
    float* data() const { return device_ + 1; }
    void put(const std::vector<float>& values)
    {
        check(values.size() == size_, "upload length");
        check(vkdnnMemcpy(data(), values.data(), size_ * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    std::vector<float> get() const
    {
        std::vector<float> values(size_ + 2);
        check(vkdnnMemcpy(values.data(), device_, values.size() * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        check(values.front() == -321.0f && values.back() == -321.0f, "guard elements");
        return { values.begin() + 1, values.end() - 1 };
    }
    void expect(const std::vector<float>& values) const { check(get() == values, "values mismatch"); }
};

void attention(vkdnnHandle_t handle)
{
    Buffer scores(24), dy(24), dx(24, std::numeric_limits<float>::quiet_NaN());
    const vkdnnTensorView shape{ 2, 1, 3, 4, scores.data(), nullptr };
    std::vector<float> logits(24), upstream(24);
    for (int i = 0; i < 24; ++i)
    {
        logits[i] = float(i % 4);
        upstream[i] = float((i % 4) + 1);
    }
    scores.put(logits);
    dy.put(upstream);
    constexpr float sentinel = -1e9f;
    ok(vkdnnCausalMaskEx(handle, shape, 1, sentinel));
    auto expected = logits;
    for (int i = 0; i < 24; ++i)
    {
        if (i % 4 > (i / 4) % 3 + 1) { expected[i] = sentinel; }
    }
    scores.expect(expected);
    const vkdnnTensorView rows{ 6, 4, 1, 1, scores.data(), dy.data() };
    const vkdnnTensorView grad{ 6, 4, 1, 1, dx.data(), dx.data() };
    ok(vkdnnActivationForwardEx(handle, rows, rows, VKDNN_HELPER_SOFTMAX_CHANNEL, 1, 0));
    ok(vkdnnActivationBackwardEx(handle, grad, rows, VKDNN_HELPER_SOFTMAX_CHANNEL, 0.5f, 0));
    ok(vkdnnCausalMaskEx(handle, { 2, 1, 3, 4, dx.data(), nullptr }, 1, 0));
    const auto gradients = dx.get();
    for (int row = 0; row < 6; ++row)
    {
        const int limit = std::min(row % 3 + 2, 4);
        float denominator = 0, dot = 0;
        for (int k = 0; k < limit; ++k)
        {
            denominator += std::exp(float(k));
            dot += std::exp(float(k)) * (k + 1);
        }
        for (int k = 0; k < 4; ++k)
        {
            const float derivative = k < limit ? 0.5f * std::exp(float(k)) / denominator * (k + 1 - dot / denominator) : 0.0f;
            check(std::abs(gradients[row * 4 + k] - derivative) < 2e-6f, "masked softmax backward");
        }
    }
    // A fully masked softmax row is uniform with CUDA's finite sentinel. Its original scores have no derivative.
    ok(vkdnnCausalMaskEx(handle, shape, (std::numeric_limits<int>::min)(), sentinel));
    scores.expect(std::vector<float>(24, sentinel));
    ok(vkdnnActivationForwardEx(handle, rows, rows, VKDNN_HELPER_SOFTMAX_CHANNEL, 1, 0));
    ok(vkdnnActivationBackwardEx(handle, grad, rows, VKDNN_HELPER_SOFTMAX_CHANNEL, 0.5f, 0));
    check(std::abs(dx.get()[0]) > 0.01f, "finite sentinel does not zero the softmax derivative by itself");
    ok(vkdnnCausalMaskEx(handle, { 2, 1, 3, 4, dx.data(), nullptr }, (std::numeric_limits<int>::min)(), 0));
    dx.expect(std::vector<float>(24));

    constexpr int width = 131;
    Buffer wide(2 * width, 1.0f);
    const vkdnnTensorView wideView{ 1, 1, 2, width, wide.data(), nullptr };
    ok(vkdnnCausalMaskEx(handle, wideView, (std::numeric_limits<int>::max)(), sentinel));
    wide.expect(std::vector<float>(2 * width, 1.0f));
    ok(vkdnnCausalMaskEx(handle, wideView, 4, sentinel));
    std::vector<float> wideExpected(2 * width, sentinel);
    std::fill_n(wideExpected.begin(), 5, 1.0f);
    std::fill_n(wideExpected.begin() + width, 6, 1.0f);
    wide.expect(wideExpected);
}

void embedding(vkdnnHandle_t handle)
{
    Buffer ids{ 2, 0, 2.9f, 2, std::numeric_limits<float>::quiet_NaN(), 5 };
    Buffer weights{ 3, 4, 7, 8, 11, 12, 15, 16 };
    Buffer y(12), dw(8, std::numeric_limits<float>::quiet_NaN());
    Buffer dy{ 1, 2, 3, 4, 5, 6, 7, 8, 99, 99, 99, 99 };
    vkdnnTensorView index{ 2, 1, 1, 3, ids.data(), nullptr };
    vkdnnTensorView table{ 4, 1, 1, 2, weights.data(), dw.data() };
    const vkdnnTensorView result{ 2, 1, 3, 2, y.data(), dy.data() };
    ok(vkdnnEmbeddingForwardEx(handle, index, table, result));
    y.expect({ 11, 12, 3, 4, 11, 12, 11, 12, 0, 0, 0, 0 });
    ok(vkdnnEmbeddingBackwardEx(handle, index, table, result, 0));
    dw.expect({ 3, 4, 0, 0, 13, 16, 0, 0 });
    ok(vkdnnEmbeddingBackwardEx(handle, index, table, result, 1));
    dw.expect({ 6, 8, 0, 0, 26, 32, 0, 0 });
    table.gradient = dy.data() + 1;
    check(vkdnnEmbeddingBackwardEx(handle, index, table, result, 0) == VKDNN_STATUS_NOT_SUPPORTED, "reject overlapping gradient before clear");
    dy.expect({ 1, 2, 3, 4, 5, 6, 7, 8, 99, 99, 99, 99 });
}

void embeddingForwardRow(vkdnnHandle_t handle)
{
    constexpr int width = 129, vocab = 3, tokens = 7;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Buffer ids{ 2.75f, -0.5f, nan, -1, 3, std::numeric_limits<float>::infinity(), 2 };
    Buffer table(width * vocab), output(width * tokens);
    std::vector<float> weights(width * vocab), expected(width * tokens);
    for (size_t i = 0; i < weights.size(); ++i)
    {
        const uint32_t bits = i % 5 == 0 ? 0x80000000u : 0x7fc00000u + uint32_t(i);
        std::memcpy(&weights[i], &bits, sizeof(bits));
    }
    table.put(weights);
    const int rows[]{ 2, 0, -1, -1, -1, -1, 2 };
    for (int i = 0; i < tokens; ++i)
    {
        if (rows[i] >= 0) { std::memcpy(expected.data() + i * width, weights.data() + rows[i] * width, width * sizeof(float)); }
    }
    ok(vkdnnEmbeddingForwardEx(handle, { 1, 1, 1, tokens, ids.data(), nullptr }, { vocab, 1, 1, width, table.data(), nullptr }, { 1, 1, tokens, width, output.data(), nullptr }));
    const auto actual = output.get();
    check(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)) == 0, "embedding row bits");
}

void embeddingBackwardWidth(vkdnnHandle_t handle, int width)
{
    constexpr int vocab = 5, tokens = 37;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Buffer ids(tokens), dy(width * tokens), dw(width * vocab, nan);
    std::vector<float> hostIds(tokens), hostDy(width * tokens), sums(width * vocab);
    for (int token = 0; token < tokens; ++token)
    {
        float id = 4.75f;
        if (token % 7 == 0) { id = -0.75f; }
        else if (token % 7 == 1) { id = nan; }
        else if (token % 7 == 2) { id = 5.0f; }
        hostIds[token] = id;
        for (int d = 0; d < width; ++d)
        {
            const float delta = float((token - 4 * d) % 31) * 0.125f;
            hostDy[token * width + d] = delta;
            if (id > -1.0f && id < vocab) { sums[int(id) * width + d] += delta; }
        }
    }
    ids.put(hostIds);
    dy.put(hostDy);
    const vkdnnTensorView index{ 1, 1, 1, tokens, ids.data(), nullptr };
    const vkdnnTensorView table{ vocab, 1, 1, width, nullptr, dw.data() };
    const vkdnnTensorView output{ 1, 1, tokens, width, nullptr, dy.data() };
    ok(vkdnnEmbeddingBackwardEx(handle, index, table, output, 0));
    dw.expect(sums);
    std::vector<float> initial(width * vocab);
    for (int i = 0; i < width * vocab; ++i) { initial[i] = float(i % 11 - 3); }
    dw.put(initial);
    for (int i = 0; i < width * vocab; ++i) { sums[i] += initial[i]; }
    ok(vkdnnEmbeddingBackwardEx(handle, index, table, output, 1));
    dw.expect(sums);

    // Repeated reset/add in one queue batch must not race. The unselected rows stay zero.
    std::vector<float> doubled(sums.size());
    for (size_t i = 0; i < sums.size(); ++i) { doubled[i] = 2 * (sums[i] - initial[i]); }
    for (auto mode : { vkdnnExecutionAsynchronous, vkdnnExecutionSynchronous })
    {
        check(vkdnnSetExecutionMode(mode) == vkdnnSuccess, "execution mode");
        for (int step = 0; step < 3; ++step)
        {
            ok(vkdnnEmbeddingBackwardEx(handle, index, table, output, 0));
            ok(vkdnnEmbeddingBackwardEx(handle, index, table, output, 1));
        }
        dw.expect(doubled);
    }
    check(vkdnnSetExecutionMode(vkdnnExecutionAsynchronous) == vkdnnSuccess, "restore execution mode");
}

void tile(vkdnnHandle_t handle)
{
    Buffer x{ 4, 5, 6, 7 }, y(96), dx{ 10, 20, 30, 40 }, dy(96);
    const vkdnnTensorView input{ 2, 1, 1, 2, x.data(), dx.data() };
    const vkdnnTensorView tiled{ 4, 3, 2, 4, y.data(), dy.data() };
    ok(vkdnnTileForwardEx(handle, input, tiled));
    std::vector<float> expected(96), upstream(96), gradient(4);
    for (int i = 0; i < 96; ++i)
    {
        int source = ((i / 24) % 2) * 2 + i % 2;
        expected[i] = float(4 + source);
        upstream[i] = float(i + 1);
        gradient[source] += upstream[i];
    }
    y.expect(expected);
    dy.put(upstream);
    ok(vkdnnTileBackwardEx(handle, input, tiled, 1));
    dx.expect({ 10 + gradient[0], 20 + gradient[1], 30 + gradient[2], 40 + gradient[3] });
    ok(vkdnnTileBackwardEx(handle, input, tiled, 0));
    dx.expect(gradient);
    auto badShape = tiled;
    badShape.w = 3;
    check(vkdnnTileForwardEx(handle, input, badShape) == VKDNN_STATUS_BAD_PARAM, "reject noninteger repeats");
}

void route(vkdnnHandle_t handle)
{
    Buffer ids{ 1, 0, 1 }, a{ 1, 2, 3, 4, 5, 6 }, b{ 7, 8, 9, 10, 11, 12 }, y(6);
    Buffer dy{ 10, 20, 30, 40, 50, 60 }, dx(6, std::numeric_limits<float>::quiet_NaN());
    const vkdnnTensorView first{ 3, 1, 1, 2, a.data(), dx.data() };
    const vkdnnTensorView second{ 3, 1, 1, 2, b.data(), dx.data() };
    const vkdnnTensorView output{ 3, 1, 1, 2, y.data(), dy.data() };
    ok(vkdnnRouteSelectEx(handle, first, ids.data(), output, 0, 0, 0));
    y.expect({ -321, -321, 3, 4, -321, -321 });
    ok(vkdnnRouteSelectEx(handle, second, ids.data(), output, 1, 0, 0));
    y.expect({ 7, 8, 3, 4, 11, 12 });
    ok(vkdnnRouteSelectEx(handle, first, ids.data(), output, 0, 1, 0));
    dx.expect({ 0, 0, 30, 40, 0, 0 });
    ok(vkdnnRouteSelectEx(handle, second, ids.data(), output, 1, 1, 1));
    dx.expect({ 10, 20, 30, 40, 50, 60 });
    ok(vkdnnRouteSelectEx(handle, first, ids.data(), output, 0, 1, 0.5f));
    dx.expect({ 5, 10, 45, 60, 25, 30 });
}

void nearest(vkdnnHandle_t handle)
{
    Buffer x{ 1, 2, 3, 4, 5, 6, 7, 8 }, y(48), dx(8, std::numeric_limits<float>::quiet_NaN()), dy(48);
    const vkdnnTensorView input{ 1, 2, 2, 2, x.data(), dx.data() };
    const vkdnnTensorView output{ 1, 2, 4, 6, y.data(), dy.data() };
    ok(vkdnnNearestUpsampleForwardEx(handle, input, output));
    std::vector<float> expected(48), upstream(48), gradient(8);
    for (int i = 0; i < 48; ++i)
    {
        const int source = 4 * (i / 24) + 2 * ((i / 6) % 4 / 2) + i % 6 / 3;
        expected[i] = float(source + 1);
        upstream[i] = float(i + 1);
        gradient[source] += upstream[i];
    }
    y.expect(expected);
    dy.put(upstream);
    ok(vkdnnNearestUpsampleBackwardEx(handle, input, output, 0));
    dx.expect(gradient);
    ok(vkdnnNearestUpsampleBackwardEx(handle, input, output, 0.25f));
    for (float& value : gradient) { value *= 1.25f; }
    dx.expect(gradient);

    for (int width : { 1, 19, 20, 33 })
    {
        int size = 2 * 3 * width;
        Buffer grad(size * 4), out(size, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> host(size * 4), ref(size);
        for (int i = 0; i < size * 4; ++i)
        {
            host[i] = float(i % 23 - 10);
            ref[i / (4 * width) * width + i % (2 * width) / 2] += host[i];
        }
        grad.put(host);
        vkdnnTensorView a{ 1, 2, 3, width, nullptr, out.data() }, b{ 1, 2, 6, 2 * width, nullptr, grad.data() };
        ok(vkdnnNearestUpsampleBackwardEx(handle, a, b, 0));
        out.expect(ref);
        ok(vkdnnNearestUpsampleBackwardEx(handle, a, b, 1));
        for (auto& val : ref)
        {
            val *= 2;
        }
        out.expect(ref);
    }
    constexpr int wide = 131;
    Buffer wideX(2 * wide), wideY(12 * wide);
    std::vector<float> src(2 * wide), ref(12 * wide);
    for (int i = 0; i < 2 * wide; ++i) { src[i] = float(i); }
    wideX.put(src);
    ok(vkdnnNearestUpsampleForwardEx(handle, { 1, 1, 2, wide, wideX.data(), nullptr }, { 1, 1, 4, 3 * wide, wideY.data(), nullptr }));
    for (int row = 0; row < 4; ++row)
    {
        for (int col = 0; col < 3 * wide; ++col) { ref[row * 3 * wide + col] = src[row / 2 * wide + col / 3]; }
    }
    wideY.expect(ref);
}

void nearestForwardPair(vkdnnHandle_t handle)
{
    const uint32_t patterns[]{ 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00011u, 1u };
    for (const int w : { 1, 19, 20, 30, 31, 32, 33 })
    {
        constexpr int n = 2, c = 2, h = 3, inputPrefix = 2;
        int sh = w == 1 ? 1 : 3;
        if (w == 19 || w == 20)
        {
            sh = 2;
        }
        const int sw = w == 30 ? 1 : 2;
        const int oh = h * sh, ow = w * sw;
        Buffer x(inputPrefix + n * c * h * w);
        std::vector<float> src(inputPrefix + n * c * h * w, -111.0f);
        for (int i = inputPrefix; i < int(src.size()); ++i)
        {
            const uint32_t bits = i % 7 < 5 ? patterns[i % 7] : 0x3f000000u + uint32_t(i);
            std::memcpy(&src[i], &bits, sizeof(bits));
        }
        x.put(src);
        for (const int outputPrefix : { 1, 2 })
        {
            Buffer y(outputPrefix + n * c * oh * ow + 1, -222.0f);
            ok(vkdnnNearestUpsampleForwardEx(handle, { n, c, h, w, x.data() + inputPrefix, nullptr }, { n, c, oh, ow, y.data() + outputPrefix, nullptr }));
            const auto actual = y.get();
            for (int i = 0; i < n * c * oh * ow; ++i)
            {
                const int source = ((i / (ow * oh)) * h + i / ow % oh / sh) * w + i % ow / sw;
                check(std::memcmp(&actual[outputPrefix + i], &src[inputPrefix + source], sizeof(float)) == 0, "nearest forward bits");
            }
            for (int i = 0; i < outputPrefix; ++i) { check(actual[i] == -222.0f, "nearest forward prefix"); }
            check(actual.back() == -222.0f, "nearest forward suffix");
        }
    }
}
}    //namespace

int main()
{
    int count = 0;
    if (vkdnnGetDeviceCount(&count) != vkdnnSuccess || !count) { return 77; }
    vkdnnHandle_t handle = nullptr;
    ok(vkdnnCreate(&handle));
    attention(handle);
    embedding(handle);
    embeddingForwardRow(handle);
    for (int width : { 63, 64, 257, 1024, 1025 }) { embeddingBackwardWidth(handle, width); }
    tile(handle);
    route(handle);
    nearest(handle);
    nearestForwardPair(handle);
    ok(vkdnnDestroy(handle));
}
