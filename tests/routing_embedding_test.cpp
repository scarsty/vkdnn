#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct Buffer
{
    explicit Buffer(size_t size) : size(size)
    {
        void* ptr = nullptr;
        check(vkdnnMalloc(&ptr, (size + 2) * sizeof(float)) == vkdnnSuccess, "allocate");
        raw = static_cast<float*>(ptr);
        const std::vector<float> initial(size + 2, -321.0f);
        check(vkdnnMemcpy(raw, initial.data(), initial.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "initialize guards");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { vkdnnFree(raw); }
    float* data() const { return raw + 1; }
    void put(const std::vector<float>& values) const
    {
        check(values.size() <= size, "upload length");
        check(vkdnnMemcpy(data(), values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    std::vector<float> get() const
    {
        std::vector<float> values(size + 2);
        check(vkdnnMemcpy(values.data(), raw, values.size() * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        check(values.front() == -321.0f && values.back() == -321.0f, "guard elements");
        return { values.begin() + 1, values.end() - 1 };
    }
    size_t size;
    float* raw;
};

void near(const std::vector<float>& actual, const std::vector<float>& expected, const char* label, float tolerance = 3e-6f)
{
    check(actual.size() >= expected.size(), "comparison length");
    for (size_t i = 0; i < expected.size(); ++i)
    {
        if ((std::isnan(expected[i]) && std::isnan(actual[i])) || std::abs(actual[i] - expected[i]) <= tolerance) { continue; }
        std::fprintf(stderr, "%s [%zu]: %g != %g\n", label, i, actual[i], expected[i]);
        std::exit(1);
    }
}

void normalize(float* row, int dim)
{
    float norm = 0;
    for (int i = 0; i < dim; ++i) { norm += row[i] * row[i]; }
    const float scale = 1.0f / std::sqrt(std::fmax(norm, 1e-12f));
    for (int i = 0; i < dim; ++i) { row[i] *= scale; }
}

struct RoutingReference
{
    int w, h, c, g, grid, dim;
    float ema;
    std::vector<float> features, centers, ids, counts;

    void forward(const std::vector<float>& input, int n, bool initialize, bool update)
    {
        features.resize(n * dim);
        for (int crop = 0; crop < n; ++crop)
        {
            int j = crop * dim;
            for (int level = 1; level <= grid; level *= 2)
            {
                for (int by = 0; by < level; ++by)
                {
                    int y0 = by * h / level, y1 = (by + 1) * h / level;
                    for (int bx = 0; bx < level; ++bx)
                    {
                        int x0 = bx * w / level, x1 = (bx + 1) * w / level;
                        for (int ch = 0; ch < c; ++ch)
                        {
                            float sum = 0;
                            for (int y = y0; y < y1; ++y)
                            {
                                for (int x = x0; x < x1; ++x) { sum += input[((crop * c + ch) * h + y) * w + x]; }
                            }
                            features[j++] = sum / float((y1 - y0) * (x1 - x0));
                        }
                    }
                }
            }
            normalize(features.data() + crop * dim, dim);
        }
        if (initialize)
        {
            centers.resize(g * dim);
            for (int group = 0; group < g; ++group) { std::copy_n(features.data() + (group % n) * dim, dim, centers.data() + group * dim); }
        }
        auto score = [&](int crop, int group)
        {
            float dot = 0;
            for (int j = 0; j < dim; ++j) { dot = std::fma(features[crop * dim + j], centers[group * dim + j], dot); }
            return dot;
        };
        ids.resize(n);
        counts.assign(g, 0);
        std::vector<float> sums(g * dim, 0.0f);
        for (int crop = 0; crop < n; ++crop)
        {
            int group = 0;
            float best = -FLT_MAX;
            for (int i = 0; i < g; ++i)
            {
                const float similarity = score(crop, i);
                if (similarity > best)
                {
                    best = similarity;
                    group = i;
                }
            }
            ids[crop] = float(group);
            ++counts[group];
            for (int j = 0; j < dim; ++j) { sums[group * dim + j] += features[crop * dim + j]; }
        }
        if (!update) { return; }
        auto next = centers;
        for (int group = 0; group < g; ++group)
        {
            float* center = next.data() + group * dim;
            if (counts[group] == 0)
            {
                int chosen = 0;
                float lowest = FLT_MAX;
                for (int crop = 0; crop < n; ++crop)
                {
                    float highest = -FLT_MAX;
                    for (int i = 0; i < g; ++i)
                    {
                        if (i != group) { highest = std::fmax(highest, score(crop, i)); }
                    }
                    if (highest < lowest)
                    {
                        lowest = highest;
                        chosen = crop;
                    }
                }
                std::copy_n(features.data() + chosen * dim, dim, center);
            }
            else
            {
                for (int j = 0; j < dim; ++j) { center[j] = std::fma(1 - ema, center[j], ema * sums[group * dim + j] / counts[group]); }
                normalize(center, dim);
            }
        }
        centers = std::move(next);
    }
};

void routing(vkdnnHandle_t handle, int grid)
{
    constexpr int w = 7, h = 5, c = 4, n = 5, groups = 7, cropSize = w * h * c;
    int blocks = 1;
    if (grid >= 2) { blocks += 4; }
    if (grid >= 4) { blocks += 16; }
    const int dim = c * blocks;
    RoutingReference ref{ w, h, c, groups, grid, dim, 0.35f };
    Buffer x(n * cropSize), y(n * cropSize), ids(n), features(n * dim), centers(groups * dim), counts(groups), next(groups * dim);
    auto step = [&](int batch, int pass, bool init, bool update, bool inPlace)
    {
        std::vector<float> input(batch * cropSize);
        for (int i = 0; i < int(input.size()); ++i)
        {
            const int crop = i / cropSize, ch = i / (w * h) % c;
            input[i] = std::sin(float((crop + 1) * (ch + 1) * (pass + 1))) * 3 + float((i * 13 + pass * 11) % 17 - 8) * 0.15f;
        }
        x.put(input);
        ref.forward(input, batch, init, update);
        auto* dst = inPlace ? x.data() : y.data();
        ok(vkdnnMoeGlobalGroupForwardEx(handle, { batch, c, h, w, x.data(), nullptr }, { batch, c, h, w, dst, nullptr },
            ids.data(), features.data(), centers.data(), counts.data(), next.data(), groups, grid, ref.ema, init, update));
        const auto actual = inPlace ? x.get() : y.get();
        check(std::memcmp(actual.data(), input.data(), input.size() * sizeof(float)) == 0, "identity output");
        near(features.get(), ref.features, "features");
        near(centers.get(), ref.centers, "centroids");
        near(ids.get(), ref.ids, "route IDs", 0);
        near(counts.get(), ref.counts, "batch counts", 0);
    };
    step(n, 0, true, false, false);
    step(n, 1, false, true, false);
    step(n - 2, 1, false, false, true);
    const auto saved = centers.get();
    centers.put(std::vector<float>(groups * dim, -99));
    centers.put(saved);
    ref.centers = saved;
    step(n, 2, false, true, false);
    const vkdnnTensorView shape{ n, c, h, w, x.data(), nullptr };
    check(vkdnnMoeGlobalGroupForwardEx(handle, shape, shape, ids.data(), features.data(), centers.data(), counts.data(), centers.data(), groups,
              grid, 0.35f, false, true)
            == VKDNN_STATUS_BAD_PARAM,
        "reject centroid/scratch overlap");
}

void smallPyramid(vkdnnHandle_t handle)
{
    Buffer x(3), y(3), ids(3), features(63), centers(42), counts(2), next(42);
    x.put({ 3, -4, 6 });
    ok(vkdnnMoeGlobalGroupForwardEx(handle, { 3, 1, 1, 1, x.data(), nullptr }, { 3, 1, 1, 1, y.data(), nullptr },
        ids.data(), features.data(), centers.data(), counts.data(), next.data(), 2, 4, 0.5f, true, true));
    near(ids.get(), { 0, 0, 0 }, "empty pooling windows fall back to group zero", 0);
    near(counts.get(), { 3, 0 }, "empty pooling windows counts", 0);
    const auto featureValues = features.get();
    check(std::isnan(featureValues[1]), "empty pooling cell is NaN");
    check(featureValues[0] == 3e6f, "CUDA norm clamp with NaN cell");
}

void embedding(vkdnnHandle_t handle)
{
    const std::vector<float> times{ 0, -83.25f, 1000.0f, 4.125f };
    Buffer t(times.size());
    t.put(times);
    for (int width : { 1, 3, 5, 8, 319, 320 })
    {
        Buffer output(width * times.size());
        for (float base : { 0.8f, 10000.0f })
        {
            const vkdnnTensorView in{ int(times.size()), 1, 1, 1, t.data(), nullptr };
            const vkdnnTensorView out{ int(times.size()), 1, 1, width, output.data(), nullptr };
            ok(vkdnnSinTimeEmbedForwardEx(handle, in, out, base));
            std::vector<float> expected(width * times.size());
            for (size_t crop = 0; crop < times.size(); ++crop)
            {
                for (int j = 0; j < width / 2; ++j)
                {
                    const float angle = times[crop] * std::pow(base, -2.0f * j / width);
                    expected[crop * width + j] = std::cos(angle);
                    expected[crop * width + j + width / 2] = std::sin(angle);
                }
            }
            const auto actual = output.get();
            for (size_t i = 0; i < actual.size(); ++i)
            {
                if (std::abs(actual[i] - expected[i]) > 1.35e-4f)
                {
                    std::fprintf(stderr, "time embedding width=%d base=%g time=%g\n", width, base, times[i / width]);
                    break;
                }
            }
            near(actual, expected, "time embedding", 1.35e-4f);
            if (width == 320 && base == 0.8f)
            {
                check(std::abs(actual[768] - expected[768]) < 2e-6f, "frequency and trig phase at t=1000, d=320, i=128");
            }
            check(vkdnnSinTimeEmbedForwardEx(handle, in, out, 0) == VKDNN_STATUS_BAD_PARAM, "reject invalid frequency base");
        }
    }
}
}    //namespace

int main()
{
    int count = 0;
    if (vkdnnGetDeviceCount(&count) != vkdnnSuccess || count == 0) { return 77; }
    check(vkdnnSetDevice(0) == vkdnnSuccess, "set device");
    vkdnnHandle_t handle = nullptr;
    ok(vkdnnCreate(&handle));
    routing(handle, 1);
    routing(handle, 2);
    routing(handle, 4);
    smallPyramid(handle);
    embedding(handle);
    ok(vkdnnDestroy(handle));
    std::puts("MoE global grouping and sinusoidal embedding passed");
    return 0;
}
