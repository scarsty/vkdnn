#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define REQUIRE(condition) \
    do \
    { \
        if (!(condition)) \
        { \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
            std::exit(1); \
        } \
    } while (0)
#define OK(call) REQUIRE((call) == VKDNN_STATUS_SUCCESS)
#define RT(call) REQUIRE((call) == vkdnnSuccess)
static void compare(const std::vector<float>& a, const std::vector<float>& b)
{
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (std::isnan(b[i]))
        {
            if (!std::isnan(a[i]))
            {
                std::fprintf(stderr, "NaN mismatch index %zu actual %g\n", i, a[i]);
            }
            REQUIRE(std::isnan(a[i]));
        }
        else if (std::isinf(b[i]))
        {
            REQUIRE(a[i] == b[i]);
        }
        else if (!(std::abs(a[i] - b[i]) < 3e-5f * std::max(1.f, std::abs(b[i]))))
        {
            std::fprintf(stderr, "index %zu actual %g expected %g\n", i, a[i], b[i]);
            REQUIRE(false);
        }
    }
}
static void tensorAndSoftmax(vkdnnHandle_t handle)
{
    // Row-major linear projection with unaligned subranges and a scalar reduction tail.
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 32 * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, w = x + 6, b = w + 6, y = b + 2;
        std::vector<float> v = { 1, 2, 3, 4, 5, 6 }, bias = { 1, -2 }, out(4);
        RT(vkMemcpy(x, v.data(), 24, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(w, v.data(), 24, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(b, bias.data(), 8, vkdnnMemcpyHostToDevice));
        OK(vkdnnLinearForwardEx(handle, 2, 3, 2, x, w, b, y));
        RT(vkMemcpy(out.data(), y, 16, vkdnnMemcpyDeviceToHost));
        compare(out, { 23, 26, 50, 62 });
        REQUIRE(vkdnnLinearForwardEx(handle, 0, 3, 2, x, w, b, y) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnLinearForwardEx(handle, 2, 3, 2, x, w, b, w) == VKDNN_STATUS_NOT_SUPPORTED);
        RT(vkFree(raw));
    }

    // Cover split depth and a long sequence with a partial final column panel.
    for (int cols : { 96, 132, 160, 256, 320, 512, 576, 384, 896, 2048, 2304, 996, 1000, 1004 })
    {
        int rows = cols % 32 == 0 && cols % 64 != 0 ? 8197 : 11;
        int depth = cols == 132 ? 512 : 576;
        if (cols == 96 || cols == 160) { depth = 128; }
        // Split the reduction or shift the last panel, with a partial sequence tile.
        if (cols == 512 || cols == 576)
        {
            rows = 2179;
            depth = 512;
        }
        // More than two reduction partitions and an incomplete last tile.
        if (cols == 384)
        {
            rows = 113;
            depth = 9216;
        }
        if (cols == 320)
        {
            depth = 1028;
        }
        // Partial final strip and half-full final tile in a deep projection.
        if (cols == 896)
        {
            rows = 128 * 98 + 64;
            depth = 2560;
        }
        // Long sequence with a half-full final prefetch panel.
        if (cols == 2048)
        {
            rows = 128 * 75 + 64;
            depth = 512;
        }
        // The shifted double-buffer tile overlaps all but four rows of its predecessor.
        if (cols == 2304)
        {
            rows = 128 * 96 + 4;
            depth = 768;
        }
        // Mask the last output tile on both sides of the compact batch cutoff.
        if (cols == 996 || cols == 1000 || cols == 1004)
        {
            rows = 32 + (cols - 1000);
            depth = 1536;
        }
        const int inputs = rows * depth, weights = depth * cols, outputs = rows * cols;
        std::vector<float> data(inputs + weights + cols + outputs + 4, -777);
        std::vector<float> expected(outputs);
        for (int i = 0; i < inputs + weights + cols; ++i) { data[i] = float((i * 7) % 13 - 6); }
        for (int i = 0; i < outputs; ++i)
        {
            // The generated input repeats after thirteen rows.
            if (i >= 13 * cols)
            {
                expected[i] = expected[i - 13 * cols];
                continue;
            }
            expected[i] = data[inputs + weights + i % cols];
            for (int j = 0; j < depth; ++j) { expected[i] += data[(i / cols) * depth + j] * data[inputs + j * cols + i % cols]; }
        }
        void* raw = nullptr;
        RT(vkMalloc(&raw, data.size() * sizeof(float)));
        auto x = static_cast<float*>(raw), w = x + inputs, b = w + weights, y = b + cols;
        RT(vkMemcpy(raw, data.data(), data.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        OK(vkdnnLinearForwardEx(handle, rows, depth, cols, x, w, b, y));
        std::vector<float> result(outputs + 4);
        RT(vkMemcpy(result.data(), y, result.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        expected.resize(outputs + 4, -777);
        compare(result, expected);
        RT(vkFree(raw));
    }

    // Thin planes include a partial last workgroup and unaligned offsets.
    for (int channels : { 2, 3, 5, 6, 8, 9 })
    {
        constexpr int span = 131;
        int count = 6 * channels * span;
        std::vector<float> input(count), expected(count), actual(count);
        for (int i = 0; i < count; i++)
        {
            input[i] = float(i - count / 2);
            expected[i / (channels * span) * (channels * span) + i % channels * span + (i / channels) % span] = input[i];
        }
        void* raw = nullptr;
        RT(vkMalloc(&raw, (2 * count + 1) * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, y = x + count;
        RT(vkMemcpy(x, input.data(), count * sizeof(float), vkdnnMemcpyHostToDevice));
        vkdnnTensorView u{ 2, 3, span, channels, x, x }, v{ 2, 3, channels, span, y, y };
        OK(vkdnnPermute4dEx(handle, u, v, 1, 0, 2, 3, 0));
        RT(vkMemcpy(actual.data(), y, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnPermute4dEx(handle, v, u, 1, 0, 2, 3, 0));
        RT(vkMemcpy(actual.data(), x, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        RT(vkFree(raw));
    }

    // Both rotations fold to a matrix transpose. Check partial tiles,
    // disjoint unaligned views and the inverse against the original data.
    for (int cols : { 3, 6, 15, 67 })
    {
        const int height = cols < 16 ? 1701 : 77;
        const int rows = height * 53, count = rows * cols;
        int shape[] = { height, 53, cols }, rotated[] = { cols, height, 53 };
        int axes[] = { 2, 0, 1 }, inverse[] = { 1, 2, 0 };
        std::vector<float> input(count), expected(count), actual(count);
        for (int i = 0; i < count; ++i)
        {
            input[i] = float(i);
            expected[i % cols * rows + i / cols] = input[i];
        }
        void* raw = nullptr;
        RT(vkMalloc(&raw, (2 * count + 1) * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, y = x + count;
        RT(vkMemcpy(x, input.data(), count * sizeof(float), vkdnnMemcpyHostToDevice));
        OK(vkdnnPermuteNdEx(handle, 3, shape, axes, x, y, 0));
        RT(vkMemcpy(actual.data(), y, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnPermuteNdEx(handle, 3, rotated, inverse, y, x, 0));
        RT(vkMemcpy(actual.data(), x, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        RT(vkFree(raw));
    }

    // Paired channels and partial row blocks with unaligned views.
    for (int width : { 33, 49, 63, 169 })
    {
        const int count = 3 * 2 * 13 * width;
        std::vector<float> input(count), expected(count), actual(count);
        for (int i = 0; i < count; ++i)
        {
            input[i] = float(i - count / 2);
            const int row = i / width;
            expected[((row / 26 * 26) + row % 13 * 2 + row / 13 % 2) * width + i % width] = input[i];
        }
        void* raw = nullptr;
        RT(vkMalloc(&raw, (2 * count + 1) * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, y = x + count;
        RT(vkMemcpy(x, input.data(), count * sizeof(float), vkdnnMemcpyHostToDevice));
        vkdnnTensorView u{ 3, 2, 13, width, x, x }, v{ 3, 13, 2, width, y, y };
        OK(vkdnnPermute4dEx(handle, u, v, 0, 2, 1, 3, 0));
        RT(vkMemcpy(actual.data(), y, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnPermute4dEx(handle, v, u, 0, 2, 1, 3, 0));
        RT(vkMemcpy(actual.data(), x, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        RT(vkFree(raw));
    }

    // Disjoint subranges, ignored labels and accumulation into existing gradients.
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 32 * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, dx = x + 6, state = dx + 6;
        auto labels = reinterpret_cast<int32_t*>(state + 2);
        vkdnnTensorView v{ 1, 3, 1, 2, x, dx };
        std::vector<float> zeros(6, 0), ones(6, 1), out(2), grad(6);
        RT(vkMemcpy(x, zeros.data(), 24, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dx, ones.data(), 24, vkdnnMemcpyHostToDevice));
        OK(vkdnnL1LossMeanForwardEx(handle, 6, x, dx, state));
        RT(vkMemcpy(out.data(), state, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(out[0] == 1);
        REQUIRE(vkdnnL1LossMeanForwardEx(handle, 0, x, dx, state) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnL1LossMeanForwardEx(handle, 6, x, dx, x) == VKDNN_STATUS_NOT_SUPPORTED);
        for (int32_t label : { 1, -100, 3 })
        {
            int32_t targets[] = { label, -100 };
            RT(vkMemcpy(labels, targets, 8, vkdnnMemcpyHostToDevice));
            OK(vkdnnIndexedCrossEntropyForwardEx(handle, v, labels, -100, state));
            RT(vkMemcpy(out.data(), state, 8, vkdnnMemcpyDeviceToHost));
            if (label == 1) { compare(out, { std::log(3.f), 1 }); }
            else
            {
                REQUIRE(std::isnan(out[0]));
                REQUIRE(out[1] == (label == -100 ? 0 : 1));
            }
            RT(vkMemcpy(dx, ones.data(), 24, vkdnnMemcpyHostToDevice));
            OK(vkdnnIndexedCrossEntropyBackwardEx(handle, v, labels, -100, state, 3, 0.5f));
            RT(vkMemcpy(grad.data(), dx, 24, vkdnnMemcpyDeviceToHost));
            if (label == 1) { compare(grad, { 1.5f, 0.5f, -1.5f, 0.5f, 1.5f, 0.5f }); }
            else if (label == -100) { compare(grad, std::vector<float>(6, 0.5f)); }
            else
            {
                REQUIRE(std::isnan(grad[0]) && grad[1] == 0.5f);
            }
        }
        RT(vkFree(raw));
    }

    // Left and right reflections overlap in the gradient for wide padding.
    for (int w : { 3, 32, 33, 513 })
    {
        constexpr int h = 3;
        int width = w + 4, height = h + 4, small = h * w, large = width * height;
        void* raw = nullptr;
        RT(vkMalloc(&raw, (1 + small + large) * sizeof(float)));
        auto x = static_cast<float*>(raw) + 1, y = x + small;
        vkdnnTensorView input{ 1, 1, h, w, x, x }, output{ 1, 1, height, width, y, y };
        std::vector<float> initial(small), padded(large), back(small), actual(large);
        for (int i = 0; i < small; ++i)
        {
            initial[i] = float(i % 17);
            back[i] = initial[i] * 0.5f;
        }
        auto reflect = [](int i, int n)
        {
            if (i < 0)
            {
                return -i;
            }
            if (i >= n)
            {
                return 2 * n - 2 - i;
            }
            return i;
        };
        for (int i = 0; i < large; ++i)
        {
            int j = reflect(i / width - 2, h) * w + reflect(i % width - 2, w);
            padded[i] = initial[j];
            back[j] += initial[j];
        }
        RT(vkMemcpy(x, initial.data(), small * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnReflectPadForwardEx(handle, input, output));
        RT(vkMemcpy(actual.data(), y, large * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, padded);
        OK(vkdnnReflectPadBackwardEx(handle, input, output, 0.5f));
        actual.resize(small);
        RT(vkMemcpy(actual.data(), x, small * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, back);
        output.data = x;
        REQUIRE(vkdnnReflectPadForwardEx(handle, input, output) == VKDNN_STATUS_NOT_SUPPORTED);
        ++output.w;
        REQUIRE(vkdnnReflectPadForwardEx(handle, input, output) == VKDNN_STATUS_BAD_PARAM);
        RT(vkFree(raw));
    }

    // Uneven channel spans, nonzero offsets and workgroups spanning batches.
    for (int count : { 2, 3, 4, 5, 7, 31, 32 })
    {
        constexpr int n = 7, w = 17;
        int channels = count * (count + 1) / 2;
        int length = n * w * channels;
        void* raw = nullptr;
        RT(vkMalloc(&raw, (2 * length + 3) * sizeof(float)));
        auto start = static_cast<float*>(raw) + 1;
        auto joined = start + length + 1;
        vkdnnTensorView v[32]{};
        vkdnnTensorView out{ n, channels, 1, w, joined, joined };
        std::vector<float> data(length), expected(length), actual(length);
        int base = 0;
        for (int part = 0; part < count; ++part)
        {
            int span = (part + 1) * w;
            v[part] = { n, part + 1, 1, w, start + base * n, start + base * n };
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < span; ++j)
                {
                    int index = base * n + i * span + j;
                    data[index] = float(index - 200);
                    expected[i * w * channels + base + j] = data[index];
                }
            }
            base += span;
        }
        RT(vkMemcpy(start, data.data(), length * sizeof(float), vkdnnMemcpyHostToDevice));
        OK(vkdnnConcatChannelsForwardEx(handle, count, v, out));
        RT(vkMemcpy(actual.data(), joined, length * sizeof(float), vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnConcatChannelsBackwardEx(handle, count, v, out, .5f));
        RT(vkMemcpy(actual.data(), start, length * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (float& value : data) { value *= 1.5f; }
        compare(actual, data);
        REQUIRE(vkdnnConcatChannelsForwardEx(handle, 1, v, out) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnConcatChannelsBackwardEx(handle, count, nullptr, out, 0) == VKDNN_STATUS_BAD_PARAM);
        out.data = start;
        REQUIRE(vkdnnConcatChannelsForwardEx(handle, count, v, out) == VKDNN_STATUS_NOT_SUPPORTED);
        ++out.c;
        REQUIRE(vkdnnConcatChannelsForwardEx(handle, count, v, out) == VKDNN_STATUS_BAD_PARAM);
        RT(vkFree(raw));
    }

    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 128 * 4));
        auto x = static_cast<float*>(raw), y = x + 24, m = y + 32, meta = m + 12, dx = meta + 16;
        auto put = [](float* d, const std::vector<float>& v)
        {
            RT(vkMemcpy(d, v.data(), v.size() * 4, vkdnnMemcpyHostToDevice));
        };
        auto check = [](float* d, const std::vector<float>& v)
        {
            std::vector<float> got(v.size());
            RT(vkMemcpy(got.data(), d, v.size() * 4, vkdnnMemcpyDeviceToHost));
            compare(got, v);
        };
        vkdnnTensorView xy{ 2, 1, 3, 2, x, dx }, edges{ 2, 1, 3, 3, y, nullptr };
        put(x, { 0, 0, 1, 0, -1, 0, 0, 0, 0, 1, 3, 0 });
        put(meta, { 1, 2 });
        put(m, { 1, 1, 1, 1, 1, 0 });
        OK(vkdnnSpatialNeighborsEx(handle, xy, meta, m, 2, edges));
        check(y, { 0, 2, 1, 1, 0, 2, 2, 0, 1, 3, 4, -1, 4, 3, -1, -1, -1, -1 });
        vkdnnTensorView masked = xy;
        masked.data = y;
        put(m, { 1, 0, 1, 1, 0, 0 });
        OK(vkdnnZeroInvalidEx(handle, xy, m, masked, 0));
        check(y, { 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0 });
        vkdnnTensorView image{ 2, 1, 1, 3, x, dx }, out = image;
        out.data = y;
        out.gradient = y;
        put(x, { 1, 2, 3, 4, 5, 6 });
        put(meta, { 0, 0, 3, 1, 7, 1, 0, 2, 1, 7 });
        put(m, { 1, 1, 1, 1, 1, 1 });
        OK(vkdnnOverlapFusionForwardEx(handle, image, meta, m, out));
        check(y, { 1, 2.5f, 4.5f, 2.5f, 4.5f, 0 });
        put(y, { 1, 2, 3, 4, 5, 6 });
        OK(vkdnnOverlapFusionBackwardEx(handle, image, meta, m, out, 0));
        check(dx, { 1, 4.5f, 2, 1.5f, 6, 0 });
        RT(vkFree(raw));
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 16 * 4));
        auto z = static_cast<float*>(raw), labels = z + 3, weights = labels + 3, dx = weights + 3, result = dx + 3;
        float nan = std::numeric_limits<float>::quiet_NaN();
        float data[] = { 0, 0, nan, 0, 1, nan, 1, 3, 0, 2, 2, 2 };
        RT(vkMemcpy(z, data, sizeof(data), vkdnnMemcpyHostToDevice));
        vkdnnTensorView logits{ 1, 1, 1, 3, z, dx };
        for (auto loss : { VKDNN_MASKED_BCE_WITH_LOGITS, VKDNN_MASKED_DICE })
        {
            OK(vkdnnMaskedLossForwardEx(handle, logits, labels, weights, loss, 1, result));
            float v;
            RT(vkMemcpy(&v, result, 4, vkdnnMemcpyDeviceToHost));
            compare({ v }, { loss == VKDNN_MASKED_DICE ? 1.f / 3 : float(std::log(2.0)) });
            RT(vkMemcpy(dx, data + 9, 12, vkdnnMemcpyHostToDevice));
            OK(vkdnnMaskedLossBackwardEx(handle, logits, labels, weights, loss, 1, 2, 0.5f));
            std::vector<float> grad(3);
            RT(vkMemcpy(grad.data(), dx, 12, vkdnnMemcpyDeviceToHost));
            if (loss == VKDNN_MASKED_DICE) { compare(grad, { 1 + 1.f / 18, 1 - 1.f / 3, 1 }); }
            else
            {
                compare(grad, { 1.25f, 0.25f, 1 });
            }
        }
        RT(vkMemset(weights, 0, 12));
        OK(vkdnnMaskedLossForwardEx(handle, logits, labels, weights, VKDNN_MASKED_DICE, 1, result));
        float zero;
        RT(vkMemcpy(&zero, result, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(zero == 0);
        RT(vkFree(raw));
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 64 * 4));
        auto x = static_cast<float*>(raw), idx = x + 4, y = idx + 4, dx = y + 24;
        vkdnnTensorView xy{ 2, 1, 1, 2, x, dx }, edges{ 2, 1, 1, 2, idx, nullptr }, features{ 2, 1, 2, 6, y, y };
        float coords[] = { 0, 0, 1, 0 }, ids[] = { 1, -1, 0, 1 };
        RT(vkMemcpy(x, coords, 16, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(idx, ids, 16, vkdnnMemcpyHostToDevice));
        OK(vkdnnRelativeFourierForwardEx(handle, xy, edges, features, 1, 2));
        std::vector<float> actual(24);
        RT(vkMemcpy(actual.data(), y, 96, vkdnnMemcpyDeviceToHost));
        compare(actual, { 0.5f, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, -0.5f, 0, -1, 0, 0, 1, 0, 0, 0, 1, 0, 1 });
        std::fill(actual.begin(), actual.end(), 0.f);
        actual[3] = 1;
        actual[13] = 2;
        RT(vkMemcpy(y, actual.data(), 96, vkdnnMemcpyHostToDevice));
        OK(vkdnnRelativeFourierBackwardEx(handle, xy, edges, features, 1, 2, 0));
        actual.resize(4);
        RT(vkMemcpy(actual.data(), dx, 16, vkdnnMemcpyDeviceToHost));
        compare(actual, { 1.5707963f, 1, -1.5707963f, -1 });
        RT(vkFree(raw));
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 24 * 4));
        auto x = static_cast<float*>(raw), y = x + 2;
        vkdnnTensorView image{ 1, 1, 1, 2, x, x }, expanded{ 1, 1, 2, 4, y, y };
        float input[] = { 0, 4 };
        RT(vkMemcpy(x, input, 8, vkdnnMemcpyHostToDevice));
        OK(vkdnnBilinearForwardEx(handle, image, expanded));
        std::vector<float> actual(8);
        RT(vkMemcpy(actual.data(), y, 32, vkdnnMemcpyDeviceToHost));
        compare(actual, { 0, 1, 3, 4, 0, 1, 3, 4 });
        OK(vkdnnBilinearBackwardEx(handle, image, expanded, 0.5f));
        actual.resize(2);
        RT(vkMemcpy(actual.data(), x, 8, vkdnnMemcpyDeviceToHost));
        compare(actual, { 3, 15 });
        OK(vkdnnBilinearForwardEx(handle, expanded, image));
        RT(vkMemcpy(actual.data(), x, 8, vkdnnMemcpyDeviceToHost));
        compare(actual, { 0.5f, 3.5f });
        OK(vkdnnBilinearBackwardEx(handle, expanded, image, 0));
        actual.resize(8);
        RT(vkMemcpy(actual.data(), y, 32, vkdnnMemcpyDeviceToHost));
        compare(actual, { 0.125f, 0.125f, 0.875f, 0.875f, 0.125f, 0.125f, 0.875f, 0.875f });
        const float data[] = { -2, 0, 2, -4, 1, -1, 0.25f, -0.5f, 1, 2, 3, 4, 5, 6 };
        RT(vkMemcpy(x, data, sizeof(data), vkdnnMemcpyHostToDevice));
        vkdnnTensorView inputView{ 1, 2, 1, 3, x, x + 14 };
        vkdnnTensorView slopes{ 1, 2, 1, 1, x + 6, x + 20 };
        vkdnnTensorView outputView{ 1, 2, 1, 3, x + 14, x + 8 };
        OK(vkdnnPReluForwardEx(handle, inputView, slopes, outputView));
        actual.resize(6);
        RT(vkMemcpy(actual.data(), x + 14, 24, vkdnnMemcpyDeviceToHost));
        compare(actual, { -0.5f, 0, 2, 2, 1, 0.5f });
        OK(vkdnnPReluBackwardDataEx(handle, inputView, slopes, outputView, 1));
        RT(vkMemcpy(actual.data(), x + 14, 24, vkdnnMemcpyDeviceToHost));
        compare(actual, { -0.25f, 0.5f, 5, 0, 6, -2.5f });
        OK(vkdnnPReluBackwardSlopeEx(handle, inputView, slopes, outputView, 0));
        actual.resize(2);
        RT(vkMemcpy(actual.data(), x + 20, 8, vkdnnMemcpyDeviceToHost));
        compare(actual, { -2, -22 });
        slopes.c = 1;
        OK(vkdnnPReluBackwardSlopeEx(handle, inputView, slopes, outputView, 0.5f));
        RT(vkMemcpy(actual.data(), x + 20, 4, vkdnnMemcpyDeviceToHost));
        compare(actual, { -25, -22 });
        const float warpData[] = { 1, 3, 5, 7, 0.5f, 1, -1, -0.5f, 0.5f, -1, 1, -0.5f, 1, 1, 1, 1 };
        RT(vkMemcpy(x, warpData, sizeof(warpData), vkdnnMemcpyHostToDevice));
        vkdnnTensorView pixels{ 1, 1, 2, 2, x, x + 16 }, flow{ 1, 2, 2, 2, x + 4, x + 16 }, warped{ 1, 1, 2, 2, x + 16, x + 12 };
        auto readResult = [&](int n)
        {
            actual.resize(n);
            RT(vkMemcpy(actual.data(), x + 16, n * sizeof(float), vkdnnMemcpyDeviceToHost));
        };
        OK(vkdnnWarpForwardEx(handle, pixels, flow, warped));
        readResult(4);
        compare(actual, { 4, 3, 5, 4 });
        OK(vkdnnWarpBackwardDataEx(handle, pixels, flow, warped, 0.5f));
        readResult(4);
        compare(actual, { 2.5f, 3, 4, 2.5f });
        OK(vkdnnWarpBackwardFlowEx(handle, pixels, flow, warped, 0));
        readResult(8);
        compare(actual, { 2, 0, 0, 2, 4, 0, 0, 4 });
        flow.gradient = x + 4;
        REQUIRE(vkdnnWarpBackwardEx(handle, pixels, flow, warped, 0, 0) != VKDNN_STATUS_SUCCESS);
        void* flowResult = nullptr;
        RT(vkMalloc(&flowResult, 8 * sizeof(float)));
        flow.gradient = flowResult;
        OK(vkdnnWarpBackwardEx(handle, pixels, flow, warped, 0, 0));
        readResult(4);
        compare(actual, { 0.5f, 1.5f, 1.5f, 0.5f });
        OK(vkdnnWarpBackwardEx(handle, pixels, flow, warped, 0.5f, 1));
        readResult(4);
        compare(actual, { 0.75f, 2.25f, 2.25f, 0.75f });
        actual.resize(8);
        RT(vkMemcpy(actual.data(), flowResult, 32, vkdnnMemcpyDeviceToHost));
        compare(actual, { 4, 0, 0, 4, 8, 0, 0, 8 });
        // Two equiprobable symbols. The paths for one label are 01, 10 and 11.
        const float logP[] = { -std::log(2.f), -std::log(2.f), -std::log(2.f), -std::log(2.f) };
        const int metadata[] = { 1, 1, 2 };
        RT(vkMemcpy(x, logP, sizeof(logP), vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(x + 4, metadata, sizeof(metadata), vkdnnMemcpyHostToDevice));
        const auto* labels = reinterpret_cast<int*>(x + 4);
        OK(vkdnnCTCLossEx(handle, 2, 1, 2, x, labels, 1, labels + 1, labels + 2, 0, 0, x + 16, x + 17));
        readResult(5);
        compare(actual, { std::log(4.f / 3), 1.f / 6, -1.f / 6, 1.f / 6, -1.f / 6 });
        const int empty = 0;
        RT(vkMemcpy(x + 5, &empty, sizeof(empty), vkdnnMemcpyHostToDevice));
        OK(vkdnnCTCLossEx(handle, 2, 1, 2, x, nullptr, 0, labels + 1, labels + 2, 0, 1, x + 16, nullptr));
        readResult(1);
        compare(actual, { std::log(4.f) });
        REQUIRE(vkdnnCTCLossEx(handle, 2, 1, 2, x, nullptr, 0, labels + 1, labels + 2, 2, 0, x + 16, nullptr) == VKDNN_STATUS_BAD_PARAM);
        RT(vkMemcpy(x, warpData, sizeof(warpData), vkdnnMemcpyHostToDevice));
        const float grid[] = { 0, 0, -1.5f, -1, 4, 1 };
        RT(vkMemcpy(x + 4, grid, sizeof(grid), vkdnnMemcpyHostToDevice));
        vkdnnTensorView sampled{ 1, 1, 1, 3, x + 16, x + 12 };
        auto* dg = static_cast<float*>(flowResult);
        REQUIRE(vkdnnSpatialTfSamplerForwardEx(handle, pixels, x + 4, sampled, 2) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnSpatialTfSamplerBackwardEx(handle, pixels, x + 4, sampled, x + 4, 1, 0, 0) != VKDNN_STATUS_SUCCESS);
        OK(vkdnnSpatialTfSamplerForwardEx(handle, pixels, x + 4, sampled, 0));
        readResult(3);
        compare(actual, { 4, 0, 0 });
        OK(vkdnnSpatialTfSamplerForwardEx(handle, pixels, x + 4, sampled, 1));
        readResult(3);
        compare(actual, { 4, 0.75f, 0 });
        OK(vkdnnSpatialTfSamplerBackwardEx(handle, pixels, x + 4, sampled, dg, 1, 0, 0));
        readResult(4);
        compare(actual, { 1, 0.25f, 0.25f, 0.25f });
        OK(vkdnnSpatialTfSamplerBackwardEx(handle, pixels, x + 4, sampled, dg, 1, 0.5f, 1));
        readResult(4);
        compare(actual, { 1.5f, 0.375f, 0.375f, 0.375f });
        actual.resize(6);
        RT(vkMemcpy(actual.data(), dg, sizeof(grid), vkdnnMemcpyDeviceToHost));
        compare(actual, { 2, 4, 1, 3, 0, 0 });
        RT(vkFree(flowResult));
        OK(vkdnnWindowMaskEx(handle, { 1, 1, 1, 2, x, nullptr }, warped, -100));
        readResult(4);
        compare(actual, { 0, -100, -100, 0 });
        RT(vkFree(raw));
        for (int width : { 1, 3, 9, 17 })
        {
            int count = width * 3;
            RT(vkMalloc(&raw, (1 + 65 * count) * 4));
            x = static_cast<float*>(raw) + 1;
            y = x + count;
            image = { 1, 1, 3, width, x, x };
            expanded = { 1, 1, 24, width * 8, y, y };
            std::vector<float> ones(count, 1);
            RT(vkMemcpy(x, ones.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnBilinearForwardEx(handle, image, expanded));
            actual.resize(count * 64);
            RT(vkMemcpy(actual.data(), y, count * 64 * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, std::vector<float>(count * 64, 1));
            OK(vkdnnBilinearBackwardEx(handle, image, expanded, 0.5f));
            actual.resize(count);
            RT(vkMemcpy(actual.data(), x, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, std::vector<float>(count, 64.5f));
            RT(vkFree(raw));
        }
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 64 * 4));
        auto x = static_cast<float*>(raw), cls = x + 8, y = cls + 2, dx = y + 12, ds = dx + 8, first = ds + 2;
        vkdnnTensorView tokens{ 2, 1, 2, 2, x, dx }, sequence{ 2, 1, 3, 2, y, y }, head{ 2, 1, 1, 2, first, first };
        auto put = [](float* d, const std::vector<float>& v)
        {
            RT(vkMemcpy(d, v.data(), v.size() * 4, vkdnnMemcpyHostToDevice));
        };
        auto check = [](float* d, const std::vector<float>& v)
        {
            std::vector<float> actual(v.size());
            RT(vkMemcpy(actual.data(), d, v.size() * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, v);
        };
        put(x, { 1, 2, 3, 4, 5, 6, 7, 8 });
        put(cls, { 9, 10 });
        OK(vkdnnPrependTokenForwardEx(handle, tokens, cls, sequence));
        check(y, { 9, 10, 1, 2, 3, 4, 9, 10, 5, 6, 7, 8 });
        OK(vkdnnFirstTokenForwardEx(handle, tokens, head));
        check(first, { 1, 2, 5, 6 });
        put(dx, std::vector<float>(8, 2));
        OK(vkdnnFirstTokenBackwardEx(handle, tokens, head, -0.5f));
        check(dx, { 0, 1, -1, -1, 4, 5, -1, -1 });
        put(y, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 });
        put(ds, { 2, -2 });
        OK(vkdnnPrependTokenBackwardEx(handle, tokens, ds, sequence, 1, -0.5f));
        check(ds, { 7, 11 });
        check(dx, { 3, 5, 4, 5, 13, 15, 10, 11 });
        tokens.gradient = nullptr;
        OK(vkdnnPrependTokenBackwardEx(handle, tokens, ds, sequence, 0, 0));
        check(ds, { 8, 10 });
        RT(vkFree(raw));
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 48 * 4));
        auto x = static_cast<float*>(raw), s = x + 6, b = s + 3, y = b + 3, z = y + 6, inv = z + 6, g = inv + 2, dx = g + 6, ds = dx + 6, db = ds + 3;
        std::vector<float> data = { 3, 3, 3, 1, 2, 3 }, scale = { 1, -1, 2 }, bias = { 1, 2, -1 }, dy = { 1, 2, 3, 4, 1, -1 };
        auto put = [](float* dst, const std::vector<float>& v)
        {
            RT(vkMemcpy(dst, v.data(), v.size() * 4, vkdnnMemcpyHostToDevice));
        };
        auto check = [](float* src, const std::vector<float>& v)
        {
            std::vector<float> got(v.size());
            RT(vkMemcpy(got.data(), src, got.size() * 4, vkdnnMemcpyDeviceToHost));
            compare(got, v);
        };
        put(x, data);
        put(s, scale);
        put(b, bias);
        put(g, dy);
        float root = std::sqrt(3.f);
        OK(vkdnnLayerNormForwardStatsEx(handle, 2, 3, x, s, b, 1.f / 3, y, z));
        check(z, { root, 1, 3, 2 });
        check(y, { 1, 2, -1, 0, 2, 1 });
        OK(vkdnnLayerNormBackwardStatsEx(handle, 2, 3, x, s, z, g, dx, ds, db));
        check(ds, { -4, 0, -1 });
        check(db, { 5, 3, 2 });
        check(dx, { root * (-2.f / 3), root * (-11.f / 3), root * (13.f / 3), 5.f / 3, -4.f / 3, -1.f / 3 });
        RT(vkFree(raw));
        // Aligned and fallback widths, with disjoint subranges of a single allocation.
        for (int width : { 96, 255, 256, 320, 384, 385, 768, 1024, 1025, 1536, 2048 })
        {
            int rows = width >= 384 && width <= 385 ? 4097 : 129;
            // Include a final partial block of the eight-way column loop.
            if (width == 96) { rows = 32773; }
            if (width == 768 || width == 1536) { rows = 2051; }
            int size = width * rows;
            RT(vkMalloc(&raw, (1 + 5 * size + 4 * width + rows) * sizeof(float)));
            x = static_cast<float*>(raw) + 1;
            s = x + size;
            b = s + width;
            y = b + width;
            z = y + size;
            inv = z + size;
            g = inv + rows;
            dx = g + size;
            ds = dx + size;
            db = ds + width;
            put(x, std::vector<float>(size, 3));
            put(s, std::vector<float>(width, 3));
            put(b, std::vector<float>(width, 4));
            put(g, std::vector<float>(size, 1));
            OK(vkdnnLayerNormForwardStatsEx(handle, rows, width, x, s, b, 0.25f, y, z));
            check(z, std::vector<float>(rows, 2));
            check(z + rows, std::vector<float>(rows, 3));
            OK(vkdnnLayerNormBackwardStatsEx(handle, rows, width, x, s, z, g, dx, ds, db));
            check(y, std::vector<float>(size, 4));
            check(dx, std::vector<float>(size, 0));
            check(ds, std::vector<float>(width, 0));
            check(db, std::vector<float>(width, rows));
            REQUIRE(vkdnnLayerNormForwardStatsEx(handle, rows, width, x, s, b, 0.25f, y, y) == VKDNN_STATUS_NOT_SUPPORTED);
            REQUIRE(vkdnnLayerNormBackwardStatsEx(handle, rows, width, x, s, db + width - 1, g, dx, ds, db) == VKDNN_STATUS_BAD_PARAM);
            RT(vkFree(raw));
        }
        // Both full and partial waves, odd row counts and a non-vector-aligned offset.
        for (int columns : { 352, 736, 1504 })
        {
            constexpr int count = 1031;
            const int cells = count * columns;
            RT(vkMalloc(&raw, (1 + 3 * cells + 3 * columns + 2 * count) * sizeof(float)));
            x = static_cast<float*>(raw) + 1;
            g = x + cells;
            dx = g + cells;
            s = dx + cells;
            ds = s + columns;
            db = ds + columns;
            z = db + columns;
            std::vector<float> values(cells), saved(2 * count, 0);
            std::fill_n(saved.begin(), count, 1.f);
            for (int i = 0; i < cells; ++i) { values[i] = (i % 2) ? 1.f : -1.f; }
            put(x, values);
            put(g, values);
            put(s, std::vector<float>(columns, 1));
            put(z, saved);
            OK(vkdnnLayerNormBackwardStatsEx(handle, count, columns, x, s, z, g, dx, ds, db));
            check(dx, std::vector<float>(cells, 0));
            check(ds, std::vector<float>(columns, count));
            for (int i = 0; i < columns; ++i) { values[i] *= count; }
            values.resize(columns);
            check(db, values);
            RT(vkFree(raw));
        }
        // Nonuniform rows expose intermittent errors between subgroups that constant inputs hide.
        constexpr int rows = 25216, width = 768, size = rows * width;
        RT(vkMalloc(&raw, (2 * size + 2 * width + 2 * rows) * sizeof(float)));
        x = static_cast<float*>(raw);
        y = x + size;
        s = y + size;
        b = s + width;
        z = b + width;
        std::vector<float> expected(size), stats(2 * rows);
        unsigned seed = 17;
        for (auto& value : expected)
        {
            seed = seed * 1664525u + 1013904223u;
            value = (int(seed >> 24) - 128) / 64.f;
        }
        put(x, expected);
        put(s, std::vector<float>(width, 1));
        put(b, std::vector<float>(width, 0));
        for (int row = 0; row < rows; ++row)
        {
            float* values = expected.data() + row * width;
            double sum = 0, squares = 0;
            for (int i = 0; i < width; ++i)
            {
                sum += values[i];
                squares += double(values[i]) * values[i];
            }
            double mean = sum / width;
            double inverse = 1 / std::sqrt(squares / width - mean * mean + 1e-5f);
            stats[row] = float(inverse);
            stats[row + rows] = float(mean);
            for (int i = 0; i < width; ++i) { values[i] = float((values[i] - mean) * inverse); }
        }
        for (int pass = 0; pass < 3; ++pass)
        {
            OK(vkdnnLayerNormForwardStatsEx(handle, rows, width, x, s, b, 1e-5f, y, z));
            check(z, stats);
            check(y, expected);
        }
        RT(vkFree(raw));
    }
    {
        void* raw = nullptr;
        RT(vkMalloc(&raw, 256 * 4));
        auto x = static_cast<float*>(raw), y = x + 60, dx = y + 24, dy = dx + 60, table = dy + 24, sines = table + 24;
        vkdnnTensorView image{ 2, 2, 3, 5, x, dx }, pooled{ 2, 2, 2, 3, y, dy };
        std::vector<float> input(60), grad(24), initial(60, 2), target(24), targetDx(60);
        for (int i = 0; i < 60; ++i)
        {
            input[i] = 1;
            if (i >= 30 && (i % 15 / 5) % 2 && i % 5 % 2) { input[i] = 7; }
        }
        for (int i = 0; i < 24; ++i) { grad[i] = float(i % 7 - 3); }
        auto upload = [](float* dst, const std::vector<float>& v)
        {
            RT(vkMemcpy(dst, v.data(), v.size() * 4, vkdnnMemcpyHostToDevice));
        };
        auto verify = [](float* src, const std::vector<float>& v)
        {
            std::vector<float> got(v.size());
            RT(vkMemcpy(got.data(), src, got.size() * 4, vkdnnMemcpyDeviceToHost));
            compare(got, v);
        };
        upload(x, input);
        upload(dy, grad);
        for (int adaptive = 0; adaptive < 2; ++adaptive)
        {
            upload(dx, initial);
            std::fill(target.begin(), target.end(), 0.f);
            std::fill(targetDx.begin(), targetDx.end(), -1.f);
            for (int i = 0; i < 24; ++i)
            {
                int plane = i / 6, ox = i % 3, oy = i / 3 % 2;
                for (int j = -1; j <= 1; ++j)
                {
                    for (int k = -1; k <= 1; ++k)
                    {
                        float weight = float((2 - std::abs(j)) * (2 - std::abs(k))) / 16;
                        if (adaptive)
                        {
                            int parity = plane / 2;
                            if (j != parity || k != parity) { continue; }
                            weight = 1;
                        }
                        int ix = 2 * ox + k, iy = 2 * oy + j;
                        if (ix < 0 || iy < 0 || ix >= 5 || iy >= 3) { continue; }
                        int idx = plane * 15 + iy * 5 + ix;
                        target[i] += weight * input[idx];
                        targetDx[idx] += weight * grad[i];
                    }
                }
            }
            if (adaptive)
            {
                OK(vkdnnApsForwardEx(handle, image, pooled, table));
                verify(table, { 0, 3 });
                OK(vkdnnApsBackwardEx(handle, image, pooled, table, -0.5f));
            }
            else
            {
                OK(vkdnnBlurPoolForwardEx(handle, image, pooled));
                OK(vkdnnBlurPoolBackwardEx(handle, image, pooled, -0.5f));
            }
            verify(y, target);
            verify(dx, targetDx);
        }
        vkdnnTensorView tokens{ 2, 1, 2, 4, x, nullptr }, rotated{ 2, 1, 2, 4, y, nullptr };
        std::vector<float> values(16), cs = { 0, 0, 1, 0, 0, -1 }, sn = { 0, 0, 0, 1, -1, 0 };
        for (int i = 0; i < 16; ++i) { values[i] = float(i - 4); }
        upload(x, values);
        upload(table, cs);
        upload(sines, sn);
        for (int inter = 0; inter <= 1; ++inter)
        {
            std::vector<float> result(16);
            for (int row = 0; row < 4; ++row)
            {
                for (int j = 0; j < 2; ++j)
                {
                    int l = row * 4 + (inter ? 2 * j : j), r = l + (inter ? 1 : 2), k = (1 + row % 2) * 2 + j;
                    result[l] = values[l] * cs[k] - values[r] * sn[k];
                    result[r] = values[r] * cs[k] + values[l] * sn[k];
                }
            }
            OK(vkdnnRopeEx(handle, tokens, rotated, table, sines, 1, inter, 0));
            verify(y, result);
            OK(vkdnnRopeEx(handle, rotated, tokens, table, sines, 1, inter, 1));
            verify(x, values);
        }
        RT(vkFree(raw));
    }
    for (int width : { 15, 17, 32, 64 })
    {
        const int count = 2 * 3 * 8 * width * 8;
        void *a = nullptr, *b = nullptr;
        RT(vkMalloc(&a, (count + 1) * 4));
        RT(vkMalloc(&b, (count + 1) * 4));
        auto x = static_cast<float*>(a) + 1;
        auto y = static_cast<float*>(b) + 1;
        std::vector<float> input(count), actual(count), expected(count);
        for (int i = 0; i < count; ++i)
        {
            input[i] = float(i);
        }
        input[7] = std::numeric_limits<float>::quiet_NaN();
        RT(vkMemcpy(x, input.data(), count * 4, vkdnnMemcpyHostToDevice));
        vkdnnTensorView image{ 2, 3, 8, width * 8, x, x }, packed{ 2, 192, 1, width, y, y };
        OK(vkdnnBlockLayoutForwardEx(handle, image, packed, 8, VKDNN_SPACE_TO_DEPTH));
        for (int i = 0; i < count; ++i)
        {
            expected[(i / (8 * width) * 8 + i % 8) * width + i / 8 % width] = input[i];
        }
        RT(vkMemcpy(actual.data(), y, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        RT(vkMemset(x, 0, count * 4));
        OK(vkdnnBlockLayoutBackwardEx(handle, image, packed, 8, VKDNN_SPACE_TO_DEPTH, 0));
        RT(vkMemcpy(actual.data(), x, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        vkdnnTensorView u{ 2, 32, 6, width, x, x }, v{ 2, 6, width, 32, y, y };
        OK(vkdnnPermute4dEx(handle, u, v, 2, 0, 1, 3, 0));
        for (int i = 0; i < count; ++i)
        {
            expected[i / (192 * width) * (192 * width) + i % (6 * width) * 32 + i / (6 * width) % 32] = input[i];
        }
        RT(vkMemcpy(actual.data(), y, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnPermute4dEx(handle, v, u, 1, 2, 0, 3, 0));
        RT(vkMemcpy(actual.data(), x, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        v = { 2, 6, 32, width, y, y };
        OK(vkdnnPermute4dEx(handle, u, v, 0, 2, 1, 3, 0));
        OK(vkdnnPermute4dEx(handle, v, u, 0, 2, 1, 3, 0));
        RT(vkMemcpy(actual.data(), x, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        RT(vkFree(a));
        RT(vkFree(b));
    }
    {
        constexpr int count = 48;
        void *a = nullptr, *b = nullptr;
        RT(vkMalloc(&a, count * 4));
        RT(vkMalloc(&b, count * 4));
        std::vector<float> input(count), expected(count), actual(count);
        for (int i = 0; i < count; ++i) { input[i] = float(i + 1); }
        vkdnnTensorView image{ 2, 2, 2, 6, a, a };
        for (float power : { 3.f, -2.f, 0.5f, 0.f })
        {
            std::vector<float> bases(count);
            for (int i = 0; i < count; ++i) { bases[i] = float(i % 9 - 5); }
            bases[0] = std::numeric_limits<float>::quiet_NaN();
            for (int i = 0; i < count; ++i) { expected[i] = std::pow(bases[i] + 1, power); }
            RT(vkMemcpy(a, bases.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnElementPowEx(handle, image, image, power, 1));
            RT(vkMemcpy(actual.data(), a, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
        }
        for (auto kind : { VKDNN_SPACE_TO_DEPTH, VKDNN_PATCH_TOKENS })
        {
            vkdnnTensorView packed{ 2, 8, 1, 3, b, b };
            if (kind == VKDNN_PATCH_TOKENS) { packed = { 2, 1, 3, 8, b, b }; }
            RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnBlockLayoutForwardEx(handle, image, packed, 2, kind));
            for (int n = 0; n < 2; ++n)
            {
                for (int f = 0; f < 8; ++f)
                {
                    for (int t = 0; t < 3; ++t)
                    {
                        int dest = n * 24 + (kind == VKDNN_PATCH_TOKENS ? t * 8 + f : f * 3 + t);
                        expected[dest] = input[n * 24 + (f / 4) * 12 + (f % 4 / 2) * 6 + t * 2 + f % 2];
                    }
                }
            }
            RT(vkMemcpy(actual.data(), b, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
            OK(vkdnnBlockLayoutBackwardEx(handle, image, packed, 2, kind, -0.25f));
            RT(vkMemcpy(actual.data(), a, count * 4, vkdnnMemcpyDeviceToHost));
            for (int i = 0; i < count; ++i) { expected[i] = input[i] * 0.75f; }
            compare(actual, expected);
        }
        vkdnnTensorView permuted{ 2, 2, 6, 2, b, nullptr };
        RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnPermute4dEx(handle, image, permuted, 2, 0, 3, 1, 0));
        for (int i = 0; i < count; ++i)
        {
            int w = i % 2, h = i / 2 % 6, c = i / 12 % 2, n = i / 24;
            expected[i] = input[h + 6 * n + 12 * w + 24 * c];
        }
        RT(vkMemcpy(actual.data(), b, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        OK(vkdnnPermute4dEx(handle, permuted, image, 1, 3, 0, 2, 0));
        RT(vkMemcpy(actual.data(), a, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, input);
        REQUIRE(vkdnnPermute4dEx(handle, image, permuted, 2, 0, 2, 1, 0) == VKDNN_STATUS_BAD_PARAM);
        const int shape5[] = { 2, 3, 2, 1, 4 }, order5[] = { 2, 0, 3, 1, 4 }, out5[] = { 2, 2, 1, 3, 4 }, inverse5[] = { 1, 3, 0, 2, 4 };
        auto* src5 = static_cast<float*>(a);
        auto* dst5 = static_cast<float*>(b);
        OK(vkdnnPermuteNdEx(handle, 5, shape5, order5, src5, dst5, 0));
        RT(vkMemcpy(actual.data(), b, count * 4, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < count; i++) { expected[i] = input[i / 12 % 2 * 24 + i / 4 % 3 * 8 + i / 24 * 4 + i % 4]; }
        compare(actual, expected);
        OK(vkdnnPermuteNdEx(handle, 5, out5, inverse5, dst5, src5, -0.25f));
        RT(vkMemcpy(actual.data(), a, count * 4, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < count; i++) { expected[i] = input[i] * 0.75f; }
        compare(actual, expected);
        REQUIRE(vkdnnPermuteNdEx(handle, 5, shape5, shape5, src5, dst5, 0) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnPermuteNdEx(handle, 7, shape5, order5, src5, dst5, 0) == VKDNN_STATUS_BAD_PARAM);
        RT(vkFree(b));
        RT(vkFree(a));
    }
    {
        constexpr int rows = 3, width = 5, count = rows * width;
        void* memory = nullptr;
        RT(vkMalloc(&memory, 8 * count * sizeof(float)));
        auto base = static_cast<float*>(memory);
        auto scale = base + count, y = scale + count, inverse = y + count, dy = inverse + count, dx = dy + count, ds = dx + count;
        std::vector<float> x(count), s(width), g(count), expectedY(count), expectedDx(count), expectedDs(width), expectedInv(rows);
        for (int j = 0; j < width; ++j) { s[j] = float(j - 2) / 3; }
        for (int i = 0; i < count; ++i)
        {
            if (i >= width) { x[i] = float(i % 7 - 3) / 4; }
            g[i] = float(i % 4 - 2) / 5;
        }
        for (int r = 0; r < rows; ++r)
        {
            double sum = 0, dot = 0;
            for (int j = 0; j < width; ++j)
            {
                double v = x[r * width + j];
                sum += v * v;
            }
            double inv = 1 / std::sqrt(sum / width + 0.0625);
            expectedInv[r] = float(inv);
            for (int j = 0; j < width; ++j)
            {
                int i = r * width + j;
                double norm = x[i] * inv;
                expectedY[i] = float(norm * s[j]);
                expectedDs[j] += float(norm * g[i]);
                dot += norm * g[i] * s[j];
            }
            for (int j = 0; j < width; ++j)
            {
                int i = r * width + j;
                expectedDx[i] = float(inv * (g[i] * s[j] - x[i] * inv * dot / width));
            }
        }
        RT(vkMemcpy(base, x.data(), count * 4, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(scale, s.data(), width * 4, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(dy, g.data(), count * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnRmsNormForwardEx(handle, rows, width, base, scale, 0.0625f, y, inverse));
        OK(vkdnnRmsNormBackwardEx(handle, rows, width, base, scale, inverse, dy, dx, ds));
        REQUIRE(vkdnnRmsNormBackwardEx(handle, rows, width, base, scale, inverse, dy, dx, dx + 1) == VKDNN_STATUS_NOT_SUPPORTED);
        auto verify = [&](float* data, const std::vector<float>& expected)
        {
            std::vector<float> actual(expected.size());
            RT(vkMemcpy(actual.data(), data, actual.size() * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
        };
        verify(y, expectedY);
        verify(inverse, expectedInv);
        verify(dx, expectedDx);
        verify(ds, expectedDs);
        RT(vkFree(memory));
    }
    vkdnnTensorDescriptor_t t = nullptr, b = nullptr;
    vkdnnOpTensorDescriptor_t op = nullptr;
    OK(vkdnnCreateTensorDescriptor(&t));
    OK(vkdnnCreateTensorDescriptor(&b));
    OK(vkdnnCreateOpTensorDescriptor(&op));
    OK(vkdnnSetTensor4dDescriptor(t, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 2, 3, 2, 2));
    OK(vkdnnSetTensor4dDescriptor(b, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 3, 1, 1));
    constexpr int count = 24;
    void *a = nullptr, *bp = nullptr, *c = nullptr, *grad = nullptr;
    RT(vkMalloc(&a, count * 4));
    RT(vkMalloc(&bp, count * 4));
    RT(vkMalloc(&c, count * 4));
    RT(vkMalloc(&grad, count * 4));
    std::vector<float> input(count), dy(count), actual(count), expected(count);
    for (int i = 0; i < count; ++i)
    {
        input[i] = float(i % 9 - 4) / 3;
        dy[i] = float(i % 7 - 3) / 5;
    }
    float fill = -1.25f;
    OK(vkdnnSetTensor(handle, t, c, &fill));
    RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
    compare(actual, std::vector<float>(count, fill));
    fill = std::numeric_limits<float>::quiet_NaN();
    OK(vkdnnSetTensor(handle, t, c, &fill));
    RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
    compare(actual, std::vector<float>(count, fill));
    float alpha = 0.75f, second = -0.5f, beta = 0.25f, zero = 0, one = 1;
    // Two batches, three query positions, four key positions (including a masked key).
    vkdnnTensorView logits{ 6, 4, 1, 1, a, c }, probabilities{ 6, 4, 1, 1, a, grad };
    auto scores = input;
    for (int row = 0; row < 6; ++row)
    {
        scores[4 * row + 3] = -std::numeric_limits<float>::infinity();
        double sum = 0;
        for (int key = 0; key < 4; ++key) { sum += std::exp(double(scores[4 * row + key])); }
        for (int key = 0; key < 4; ++key) { expected[4 * row + key] = float(std::exp(double(scores[4 * row + key])) / sum); }
    }
    RT(vkMemcpy(a, scores.data(), count * 4, vkdnnMemcpyHostToDevice));
    OK(vkdnnActivationForwardEx(handle, logits, probabilities, VKDNN_HELPER_SOFTMAX_CHANNEL, one, zero));
    RT(vkMemcpy(actual.data(), a, count * 4, vkdnnMemcpyDeviceToHost));
    compare(actual, expected);
    RT(vkMemcpy(grad, dy.data(), count * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(c, input.data(), count * 4, vkdnnMemcpyHostToDevice));
    OK(vkdnnActivationBackwardEx(handle, logits, probabilities, VKDNN_HELPER_SOFTMAX_CHANNEL, alpha, beta));
    for (int row = 0; row < 6; ++row)
    {
        double dot = 0;
        for (int key = 0; key < 4; ++key)
        {
            int i = 4 * row + key;
            dot += double(expected[i]) * dy[i];
        }
        for (int key = 0; key < 4; ++key)
        {
            int i = 4 * row + key;
            expected[i] = float(alpha * expected[i] * (dy[i] - dot) + beta * input[i]);
        }
    }
    RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
    compare(actual, expected);
    const float bias[] = { 1, 2, -3 };
    RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(bp, bias, sizeof(bias), vkdnnMemcpyHostToDevice));
    for (int mode = 0; mode < 2; ++mode)
    {
        OK(vkdnnSetOpTensorDescriptor(op, vkdnnOpTensorOp_t(mode), VKDNN_DATA_FLOAT, VKDNN_PROPAGATE_NAN));
        vkdnnOpTensorOp_t got;
        vkdnnDataType_t type;
        vkdnnNanPropagation_t nan;
        OK(vkdnnGetOpTensorDescriptor(op, &got, &type, &nan));
        REQUIRE(got == mode && type == VKDNN_DATA_FLOAT && nan == VKDNN_PROPAGATE_NAN);
        // Unit coefficients exercise the channel broadcast and dense vector kernels.
        OK(vkdnnOpTensor(handle, op, &one, t, a, &one, b, bp, &zero, t, c));
        for (int i = 0; i < count; ++i)
        {
            const float rhs = bias[(i / 4) % 3];
            expected[i] = got == VKDNN_OP_TENSOR_ADD ? input[i] + rhs : input[i] * rhs;
        }
        RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        RT(vkMemcpy(grad, dy.data(), count * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnOpTensor(handle, op, &one, t, a, &one, t, grad, &zero, t, c));
        for (int i = 0; i < count; ++i)
        {
            expected[i] = got == VKDNN_OP_TENSOR_ADD ? input[i] + dy[i] : input[i] * dy[i];
        }
        RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        fill = 2;
        OK(vkdnnSetTensor(handle, t, c, &fill));
        OK(vkdnnOpTensor(handle, op, &alpha, t, a, &second, b, bp, &beta, t, c));
        for (int i = 0; i < count; ++i)
        {
            float av = alpha * input[i], bv = second * bias[(i / 4) % 3];
            expected[i] = av + bv;
            if (mode) { expected[i] = av * bv; }
            expected[i] += beta * fill;
        }
        RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, expected);
        REQUIRE(vkdnnOpTensor(handle, op, &alpha, t, a, &second, b, bp, &zero, t, a) == VKDNN_STATUS_NOT_SUPPORTED);
        REQUIRE(vkdnnOpTensor(handle, op, &alpha, t, a, &second, b, bp, &zero, t, static_cast<char*>(c) + 4) == VKDNN_STATUS_BAD_PARAM);
        OK(vkdnnOpTensor(handle, op, &zero, t, nullptr, &zero, b, nullptr, &zero, t, c));
        RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
        compare(actual, std::vector<float>(count, 0));
    }
    for (int nan = 0; nan < 2; ++nan)
    {
        auto values = input;
        values[3] = std::numeric_limits<float>::quiet_NaN();
        RT(vkMemcpy(a, values.data(), count * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnSetOpTensorDescriptor(op, VKDNN_OP_TENSOR_ADD, VKDNN_DATA_FLOAT, vkdnnNanPropagation_t(nan)));
        OK(vkdnnOpTensor(handle, op, &one, t, a, &zero, b, nullptr, &zero, t, c));
        RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
        if (!nan) { values[3] = 0; }
        compare(actual, values);
    }
    RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(grad, dy.data(), count * 4, vkdnnMemcpyHostToDevice));
    for (int mode = 0; mode < 2; ++mode)
    {
        for (int algo = 0; algo < 3; ++algo)
        {
            auto algorithm = vkdnnSoftmaxAlgorithm_t(algo);
            auto smode = vkdnnSoftmaxMode_t(mode);
            OK(vkdnnSoftmaxForward(handle, algorithm, smode, &one, t, a, &zero, t, bp));
            std::vector<float> y(count);
            RT(vkMemcpy(y.data(), bp, count * 4, vkdnnMemcpyDeviceToHost));
            fill = 2;
            OK(vkdnnSetTensor(handle, t, c, &fill));
            OK(vkdnnSoftmaxBackward(handle, algorithm, smode, &alpha, t, bp, t, grad, &beta, t, c));
            for (int i = 0; i < count; ++i)
            {
                int length = 12, stride = 1, base = (i / 12) * 12;
                if (mode)
                {
                    length = 3;
                    stride = 4;
                    base = (i / 12) * 12 + i % 4;
                }
                float sum = 0;
                for (int j = 0; j < length; ++j)
                {
                    int k = base + j * stride;
                    if (algo == 2) { sum += dy[k]; }
                    else
                    {
                        sum += y[k] * dy[k];
                    }
                }
                float value = y[i] * (dy[i] - sum);
                if (algo == 2) { value = dy[i] - std::exp(y[i]) * sum; }
                expected[i] = alpha * value + beta * fill;
            }
            RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
            // Differentiate the actual GPU forward objective, not a second backward implementation.
            constexpr float epsilon = 0.01f;
            for (int sign : { -1, 1 })
            {
                input[5] += sign * epsilon;
                RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
                OK(vkdnnSoftmaxForward(handle, algorithm, smode, &one, t, a, &zero, t, c));
                RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
                double objective = 0;
                for (int i = 0; i < count; ++i) { objective += actual[i] * dy[i]; }
                if (sign < 0) { fill = float(objective); }
                else
                {
                    float numerical = float((objective - fill) / (2 * epsilon));
                    float reference = (expected[5] - beta * 2) / alpha;
                    REQUIRE(std::abs(numerical - reference) < 0.002f);
                }
                input[5] -= sign * epsilon;
            }
            RT(vkMemcpy(a, input.data(), count * 4, vkdnnMemcpyHostToDevice));
            fill = std::numeric_limits<float>::quiet_NaN();
            OK(vkdnnSetTensor(handle, t, c, &fill));
            OK(vkdnnSoftmaxBackward(handle, algorithm, smode, &alpha, t, bp, t, grad, &zero, t, c));
            RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
            for (float& value : expected) { value -= beta * 2; }
            compare(actual, expected);
            OK(vkdnnSoftmaxBackward(handle, algorithm, smode, &zero, t, nullptr, t, nullptr, &zero, t, c));
            RT(vkMemcpy(actual.data(), c, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, std::vector<float>(count, 0));
            REQUIRE(vkdnnSoftmaxBackward(handle, algorithm, smode, &one, t, bp, t, grad, &zero, t, bp) == VKDNN_STATUS_NOT_SUPPORTED);
        }
    }
    REQUIRE(vkdnnSetTensor(handle, t, c, c) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnDestroyOpTensorDescriptor(op));
    REQUIRE(vkdnnDestroyOpTensorDescriptor(op) == VKDNN_STATUS_BAD_PARAM);
    RT(vkFree(a));
    RT(vkFree(bp));
    RT(vkFree(c));
    RT(vkFree(grad));
    OK(vkdnnDestroyTensorDescriptor(t));
    OK(vkdnnDestroyTensorDescriptor(b));
    std::puts("PASS: SetTensor, OpTensor ADD/MUL broadcast/scalars/NaN/ranges, FAST/ACCURATE/LOG softmax backward CPU/GPU finite differences");
}
static void parallelForward(vkdnnHandle_t handle)
{
    vkdnnTensorDescriptor_t t = nullptr;
    vkdnnActivationDescriptor_t activation = nullptr;
    OK(vkdnnCreateTensorDescriptor(&t));
    OK(vkdnnCreateActivationDescriptor(&activation));
    // Include masked lanes, the third strip and the first scalar fallback.
    constexpr int widths[] = { 8191, 8192, 13001, 20480, 20481, 31, 47, 129, 255, 257, 49, 64, 17, 33, 63, 65, 383, 385 };
    for (int scenario = 0; scenario < 5 + int(sizeof(widths) / sizeof(widths[0])); ++scenario)
    {
        int mode = scenario < 5 ? scenario : 0;
        int n = scenario >= 10 ? 517 : 2, c = scenario < 5 ? 4099 : widths[scenario - 5], h = 1, w = 1;
        if (c == 49) { n = 65537; }
        if (c == 63) { n = 516; }
        if (mode == 1)
        {
            n = 9;
            c = 131;
            h = 3;
            w = 23;
        }
        if (mode >= 3)
        {
            c = mode == 3 ? 32 : 33;
            h = 17;
            w = 19;
        }
        if (mode == 2)
        {
            n = 1;
            c = 3;
            h = 257;
            w = 257;
        }
        OK(vkdnnSetTensor4dDescriptor(t, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
        size_t count = size_t(n) * c * h * w;
        std::vector<float> input(count), expected(count), actual(count), old(count, 0.5f);
        for (size_t i = 0; i < count; ++i) { input[i] = float(int(i % 97) - 48) / 7; }
        void *x = nullptr, *y = nullptr;
        // Offset by one float, with a guard on both sides of the non-vector tail.
        RT(vkMalloc(&x, (count + 2) * 4));
        RT(vkMalloc(&y, (count + 2) * 4));
        RT(vkMemset(y, 0, (count + 2) * 4));
        auto xp = static_cast<float*>(x) + 1;
        auto yp = static_cast<float*>(y) + 1;
        RT(vkMemcpy(xp, input.data(), count * 4, vkdnnMemcpyHostToDevice));
        float alpha = 0.75f, beta = 0.25f;
        // Exercise paired rows with an unpaired tail and nonzero accumulation.
        if (scenario >= 3 && c != 63)
        {
            alpha = 1;
            beta = 0;
        }
        auto smode = VKDNN_SOFTMAX_MODE_INSTANCE;
        if (mode != 0) { smode = VKDNN_SOFTMAX_MODE_CHANNEL; }
        for (int algo = 0; algo < 3; ++algo)
        {
            RT(vkMemcpy(yp, old.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnSoftmaxForward(handle, vkdnnSoftmaxAlgorithm_t(algo), smode, &alpha, t, xp, &beta, t, yp));
            int spatial = h * w, length = c * spatial, stride = 1, groups = n;
            if (mode != 0)
            {
                length = c;
                stride = spatial;
                groups = n * spatial;
            }
            for (int group = 0; group < groups; ++group)
            {
                int base = group * length;
                if (mode != 0) { base = (group / spatial) * c * spatial + group % spatial; }
                double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
                for (int j = 0; j < length; ++j) { maximum = std::max(maximum, double(input[base + j * stride])); }
                for (int j = 0; j < length; ++j) { sum += std::exp(input[base + j * stride] - maximum); }
                for (int j = 0; j < length; ++j)
                {
                    int k = base + j * stride;
                    double value = std::exp(input[k] - maximum) / sum;
                    if (algo == 2) { value = input[k] - maximum - std::log(sum); }
                    expected[k] = float(alpha * value + beta * old[k]);
                }
            }
            RT(vkMemcpy(actual.data(), yp, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
            RT(vkMemcpy(yp, input.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnSoftmaxForward(handle, vkdnnSoftmaxAlgorithm_t(algo), smode, &alpha, t, yp, &beta, t, yp));
            RT(vkMemcpy(actual.data(), yp, count * 4, vkdnnMemcpyDeviceToHost));
            for (size_t k = 0; k < count; ++k) { expected[k] += beta * (input[k] - old[k]); }
            compare(actual, expected);
        }
        void *gradientAllocation = nullptr, *outputAllocation = nullptr;
        RT(vkMalloc(&gradientAllocation, (count + 2) * 4));
        RT(vkMalloc(&outputAllocation, (count + 2) * 4));
        auto gp = static_cast<float*>(gradientAllocation) + 1;
        auto op = static_cast<float*>(outputAllocation) + 1;
        RT(vkMemset(outputAllocation, 0, (count + 2) * 4));
        std::vector<float> gradient(count), probabilities(count);
        for (size_t i = 0; i < count; ++i) { gradient[i] = float(int(i % 29) - 14) / 19; }
        RT(vkMemcpy(gp, gradient.data(), count * 4, vkdnnMemcpyHostToDevice));
        for (int algo = 0; algo < 3; ++algo)
        {
            float one = 1, zero = 0;
            OK(vkdnnSoftmaxForward(handle, vkdnnSoftmaxAlgorithm_t(algo), smode, &one, t, xp, &zero, t, yp));
            RT(vkMemcpy(probabilities.data(), yp, count * 4, vkdnnMemcpyDeviceToHost));
            for (float b : { 0.f, 0.25f })
            {
                std::vector<float> prior(count, 0.5f);
                if (b == 0) { std::fill(prior.begin(), prior.end(), std::numeric_limits<float>::quiet_NaN()); }
                RT(vkMemcpy(op, prior.data(), count * 4, vkdnnMemcpyHostToDevice));
                OK(vkdnnSoftmaxBackward(handle, vkdnnSoftmaxAlgorithm_t(algo), smode, &alpha, t, yp, t, gp, &b, t, op));
                int spatial = h * w, length = c * spatial, stride = 1, groups = n;
                if (mode != 0)
                {
                    length = c;
                    stride = spatial;
                    groups *= spatial;
                }
                for (int group = 0; group < groups; ++group)
                {
                    int base = group * length;
                    if (mode != 0) { base = group / spatial * c * spatial + group % spatial; }
                    double sum = 0;
                    for (int j = 0; j < length; ++j)
                    {
                        int i = base + j * stride;
                        if (algo == 2) { sum += gradient[i]; }
                        else
                        {
                            sum += double(probabilities[i]) * gradient[i];
                        }
                    }
                    for (int j = 0; j < length; ++j)
                    {
                        int i = base + j * stride;
                        double value = double(probabilities[i]) * (gradient[i] - sum);
                        if (algo == 2) { value = gradient[i] - std::exp(double(probabilities[i])) * sum; }
                        expected[i] = float(alpha * value + b * 0.5);
                    }
                }
                RT(vkMemcpy(actual.data(), op, count * 4, vkdnnMemcpyDeviceToHost));
                compare(actual, expected);
            }
        }
        float backwardGuard = 1;
        RT(vkMemcpy(&backwardGuard, outputAllocation, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(backwardGuard == 0);
        RT(vkMemcpy(&backwardGuard, static_cast<float*>(outputAllocation) + count + 1, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(backwardGuard == 0);
        RT(vkFree(gradientAllocation));
        RT(vkFree(outputAllocation));
        for (int kind = 0; kind < 3; ++kind)
        {
            OK(vkdnnSetActivationDescriptor(activation, vkdnnActivationMode_t(kind), VKDNN_PROPAGATE_NAN, 0));
            RT(vkMemcpy(yp, old.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnActivationForward(handle, activation, &alpha, t, xp, &beta, t, yp));
            for (size_t i = 0; i < count; ++i)
            {
                float value = 1 / (1 + std::exp(-input[i]));
                if (kind == 1) { value = std::max(input[i], 0.f); }
                if (kind == 2) { value = std::tanh(input[i]); }
                expected[i] = alpha * value + beta * old[i];
            }
            RT(vkMemcpy(actual.data(), yp, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, expected);
        }
        if (mode == 0)
        {
            // A nonfinite maximum or NaN poisons exactly its reduction group.
            input[17 % c] = std::numeric_limits<float>::quiet_NaN();
            for (int row = 1; row < n; ++row) { input[row * c + 65 % c] = std::numeric_limits<float>::infinity(); }
            RT(vkMemcpy(xp, input.data(), count * 4, vkdnnMemcpyHostToDevice));
            OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_ACCURATE, smode, &alpha, t, xp, &beta, t, yp));
            RT(vkMemcpy(actual.data(), yp, count * 4, vkdnnMemcpyDeviceToHost));
            compare(actual, std::vector<float>(count, std::numeric_limits<float>::quiet_NaN()));
        }
        float guard = 1;
        RT(vkMemcpy(&guard, y, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(guard == 0);
        RT(vkMemcpy(&guard, static_cast<float*>(y) + count + 1, 4, vkdnnMemcpyDeviceToHost));
        REQUIRE(guard == 0);
        RT(vkFree(x));
        RT(vkFree(y));
    }
    OK(vkdnnDestroyActivationDescriptor(activation));
    OK(vkdnnDestroyTensorDescriptor(t));
    std::puts("PASS: parallel large/tail/channel/2D-dispatch softmax and offset vec4 activation");
}
static void localWinograd(vkdnnHandle_t handle, int h)
{
    vkdnnTensorDescriptor_t t{};
    vkdnnFilterDescriptor_t f{};
    vkdnnConvolutionDescriptor_t conv{};
    OK(vkdnnCreateTensorDescriptor(&t));
    OK(vkdnnCreateFilterDescriptor(&f));
    OK(vkdnnCreateConvolutionDescriptor(&conv));
    OK(vkdnnSetTensor4dDescriptor(t, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 50, 50, h, h));
    OK(vkdnnSetFilter4dDescriptor(f, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, 50, 50, 3, 3));
    OK(vkdnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    const size_t count = size_t(50 * 50) * h * h;
    std::vector<float> input(count), weights(50 * 50 * 9), actual(count), previous(count, .25f);
    for (size_t i = 0; i < count; ++i) { input[i] = float(int(i % 29) - 14) / 16; }
    for (size_t i = 0; i < weights.size(); ++i) { weights[i] = float(int(i % 13) - 6) / 16; }
    void *x{}, *w{}, *y{};
    RT(vkMalloc(&x, count * 4));
    RT(vkMalloc(&w, weights.size() * 4));
    RT(vkMalloc(&y, count * 4));
    RT(vkMemcpy(x, input.data(), count * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(w, weights.data(), weights.size() * 4, vkdnnMemcpyHostToDevice));
    std::vector<double> reference(count);
    for (size_t i = 0; i < count; ++i)
    {
        int col = int(i % h), row = int(i / h % h);
        size_t channel = i / (h * h) % 50, batch = i / (50 * h * h);
        double sum = 0;
        for (size_t c = 0; c < 50; ++c)
        {
            for (int tap = 0; tap < 9; ++tap)
            {
                int r = row + tap / 3 - 1, s = col + tap % 3 - 1;
                if (r >= 0 && s >= 0 && r < h && s < h) { sum += double(input[((batch * 50 + c) * h + r) * h + s]) * weights[(channel * 50 + c) * 9 + tap]; }
            }
        }
        reference[i] = sum;
    }
    for (float beta : { 0.f, -.4f })
    {
        float alpha = .7f;
        RT(vkMemcpy(y, previous.data(), count * 4, vkdnnMemcpyHostToDevice));
        OK(vkdnnConvolutionForward(handle, &alpha, t, x, f, w, conv, VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED, nullptr, 0, &beta, t, y));
        RT(vkMemcpy(actual.data(), y, count * 4, vkdnnMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i)
        {
            double expected = double(alpha) * reference[i] + double(beta) * previous[i];
            REQUIRE(std::abs(double(actual[i]) - expected) <= .0002 + .003 * std::abs(expected));
        }
    }
    RT(vkFree(x));
    RT(vkFree(w));
    RT(vkFree(y));
    OK(vkdnnDestroyTensorDescriptor(t));
    OK(vkdnnDestroyFilterDescriptor(f));
    OK(vkdnnDestroyConvolutionDescriptor(conv));
}
int main()
{
    int count = 0;
    auto status = vkGetDeviceCount(&count);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && count == 0))
    {
        std::puts("SKIP: no Vulkan device");
        return 77;
    }
    RT(status);
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    vkdnnHandle_t handle = nullptr;
    vkdnnTensorDescriptor_t xd = nullptr, yd = nullptr;
    vkdnnActivationDescriptor_t activation = nullptr;
    vkdnnPoolingDescriptor_t pool = nullptr;
    OK(vkdnnCreate(&handle));
    localWinograd(handle, 32);
    localWinograd(handle, 16);
    tensorAndSoftmax(handle);
    parallelForward(handle);
    OK(vkdnnCreateTensorDescriptor(&xd));
    OK(vkdnnCreateTensorDescriptor(&yd));
    OK(vkdnnCreateActivationDescriptor(&activation));
    OK(vkdnnCreatePoolingDescriptor(&pool));
    const int n = 2, c = 3, h = 3, w = 5, size = n * c * h * w;
    OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    std::vector<float> x(size), initial(size), actual(size), expected(size);
    for (int i = 0; i < size; ++i)
    {
        x[i] = float(i % 17 - 8) * 0.7f;
        initial[i] = float(i % 7 - 3);
    }
    void* dx = nullptr;
    void* dy = nullptr;
    RT(vkMalloc(&dx, size * 4 + 4));
    RT(vkMalloc(&dy, size * 4 + 4));
    // Exercise float-aligned offsets without requiring storage-buffer alignment.
    void* xp = static_cast<char*>(dx) + 4;
    void* yp = static_cast<char*>(dy) + 4;
    auto upload = [&]
    {
        RT(vkMemcpy(xp, x.data(), size * 4, vkdnnMemcpyHostToDevice));
        RT(vkMemcpy(yp, initial.data(), size * 4, vkdnnMemcpyHostToDevice));
    };
    auto download = [&](size_t length)
    {
        actual.resize(length);
        RT(vkMemcpy(actual.data(), yp, length * 4, vkdnnMemcpyDeviceToHost));
    };
    float alpha = 1.5f, beta = -0.5f;
    for (int nan = 0; nan < 2; ++nan)
    {
        x[7] = std::numeric_limits<float>::quiet_NaN();
        OK(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_RELU, vkdnnNanPropagation_t(nan), 0));
        upload();
        OK(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp));
        for (int i = 0; i < size; ++i)
        {
            float v = std::max(x[i], 0.f);
            if (std::isnan(v) && !nan)
            {
                v = 0;
            }
            expected[i] = alpha * v + beta * initial[i];
        }
        download(size);
        compare(actual, expected);
    }
    x[7] = 2;
    beta = 0;
    initial.assign(size, std::numeric_limits<float>::quiet_NaN());
    upload();
    OK(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp));
    for (int i = 0; i < size; ++i)
    {
        expected[i] = alpha * std::max(x[i], 0.f);
    }
    download(size);
    compare(actual, expected);
    beta = 1;
    upload();
    OK(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp));
    download(size);
    for (float value : actual)
    {
        REQUIRE(std::isnan(value));
    }
    beta = 0;
    for (int nan = 0; nan < 2; ++nan)
    {
        OK(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_SIGMOID, vkdnnNanPropagation_t(nan), 0));
        const float values[] = { -1000.f, -100.f, -2.f, 0.f, 2.f, 100.f, 1000.f, INFINITY, -INFINITY, NAN };
        for (int i = 0; i < size; ++i) { x[i] = values[i % 10]; }
        for (float b : { 0.f, -0.5f })
        {
            beta = b;
            initial.assign(size, NAN);
            if (b != 0) { initial.assign(size, 2.f); }
            upload();
            OK(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp));
            for (int i = 0; i < size; ++i)
            {
                double e = std::exp(-std::abs(double(x[i])));
                double s = e / (1 + e);
                if (x[i] >= 0) { s = 1 / (1 + e); }
                expected[i] = float(alpha * s + b * 2);
            }
            download(size);
            compare(actual, expected);
        }
    }
    for (int nan = 0; nan < 2; ++nan)
    {
        OK(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_TANH, vkdnnNanPropagation_t(nan), 0));
        REQUIRE(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_TANH, VKDNN_PROPAGATE_NAN, 1) == VKDNN_STATUS_NOT_SUPPORTED);
        const float values[] = { -INFINITY, -3.4e38f, -100.f, -2.f, -0.000001f, -0.f, 0.f, 0.000001f, 0.001f, 2.f, 100.f, 3.4e38f, INFINITY, NAN };
        for (int i = 0; i < size; ++i) { x[i] = values[i % 14]; }
        for (float b : { 0.f, -0.5f, 1.f })
        {
            beta = b;
            initial.assign(size, NAN);
            if (b != 0) { initial.assign(size, 2.f); }
            upload();
            OK(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp));
            for (int i = 0; i < size; ++i) { expected[i] = float(alpha * std::tanh(double(x[i])) + b * 2); }
            download(size);
            compare(actual, expected);
        }
    }
    // All 16 per-axis broadcast combinations, including bias and same-shape residual.
    vkdnnTensorDescriptor_t ad = nullptr;
    OK(vkdnnCreateTensorDescriptor(&ad));
    for (int mask = 0; mask < 16; ++mask)
    {
        int an = (mask & 8) ? n : 1, ac = (mask & 4) ? c : 1;
        int ah = (mask & 2) ? h : 1, aw = (mask & 1) ? w : 1;
        OK(vkdnnSetTensor4dDescriptor(ad, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, an, ac, ah, aw));
        for (int i = 0; i < size; ++i) { x[i] = float(i % 13 - 6); }
        for (float a : { 0.f, 1.f, -1.5f })
        {
            for (float b : { 0.f, 1.f, -0.25f })
            {
                initial.assign(size, NAN);
                if (b != 0) { initial.assign(size, 2.f); }
                upload();
                OK(vkdnnAddTensor(handle, &a, ad, xp, &b, yd, yp));
                for (int i = 0; i < size; ++i)
                {
                    int xx = i % w, yy = (i / w) % h, cc = (i / (w * h)) % c, nn = i / (w * h * c);
                    int j = (((nn % an) * ac + cc % ac) * ah + yy % ah) * aw + xx % aw;
                    expected[i] = a * x[j] + b * 2;
                }
                download(size);
                compare(actual, expected);
            }
        }
    }
    OK(vkdnnSetTensor4dDescriptor(ad, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    alpha = 1;
    beta = 0;
    for (int i = 0; i < size; ++i) { x[i] = float(i); }
    x[0] = NAN;
    x[1] = INFINITY;
    x[2] = -INFINITY;
    initial.assign(size, NAN);
    upload();
    OK(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, yp));
    download(size);
    compare(actual, x);
    for (float a : { NAN, INFINITY, -INFINITY })
    {
        alpha = a;
        initial.assign(size, 2.f);
        upload();
        OK(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, yp));
        for (int i = 0; i < size; ++i) { expected[i] = alpha * x[i]; }
        download(size);
        compare(actual, expected);
    }
    alpha = 1;
    beta = NAN;
    OK(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, yp));
    download(size);
    compare(actual, std::vector<float>(size, NAN));
    beta = 0;
    initial.assign(size, 7.f);
    upload();
    auto rejected = [&](vkdnnStatus_t s, vkdnnStatus_t wanted)
    {
        REQUIRE(s == wanted);
        download(size);
        compare(actual, initial);
    };
    rejected(vkdnnAddTensor(nullptr, &alpha, ad, xp, &beta, yd, yp), VKDNN_STATUS_NOT_INITIALIZED);
    rejected(vkdnnAddTensor(handle, nullptr, ad, xp, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, nullptr, xp, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, xp, nullptr, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, xp, ad, xp, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, nullptr, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, x.data(), &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, static_cast<char*>(xp) + 1, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, static_cast<char*>(xp) + 4, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    rejected(vkdnnAddTensor(handle, &alpha, ad, yp, &beta, yd, yp), VKDNN_STATUS_NOT_SUPPORTED);
    rejected(vkdnnAddTensor(handle, &alpha, ad, dy, &beta, yd, yp), VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, static_cast<char*>(yp) + 4) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, static_cast<char*>(yp) + 1) == VKDNN_STATUS_BAD_PARAM);
    for (int axis = 0; axis < 4; ++axis)
    {
        int dims[] = { n, c, h, w };
        dims[axis] += 1;
        OK(vkdnnSetTensor4dDescriptor(ad, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, dims[0], dims[1], dims[2], dims[3]));
        rejected(vkdnnAddTensor(handle, &alpha, ad, xp, &beta, yd, yp), VKDNN_STATUS_BAD_PARAM);
    }
    OK(vkdnnSetTensor4dDescriptor(ad, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    alpha = 0;
    beta = 2;
    OK(vkdnnAddTensor(handle, &alpha, ad, nullptr, &beta, yd, yp));
    download(size);
    compare(actual, std::vector<float>(size, 14.f));
    beta = 0;
    OK(vkdnnAddTensor(handle, &alpha, ad, yp, &beta, yd, yp));
    download(size);
    compare(actual, std::vector<float>(size, 0.f));
    void* shared = nullptr;
    RT(vkMalloc(&shared, size * 8));
    void* sharedOutput = static_cast<char*>(shared) + size * 4;
    RT(vkMemcpy(shared, x.data(), size * 4, vkdnnMemcpyHostToDevice));
    alpha = 1;
    OK(vkdnnAddTensor(handle, &alpha, ad, shared, &beta, yd, sharedOutput));
    RT(vkMemcpy(actual.data(), sharedOutput, size * 4, vkdnnMemcpyDeviceToHost));
    compare(actual, x);
    RT(vkFree(shared));
    alpha = 0;
    if (count > 1)
    {
        RT(vkSetDevice(1));
        REQUIRE(vkdnnAddTensor(handle, &alpha, ad, nullptr, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
        RT(vkSetDevice(0));
        void* foreign = nullptr;
        RT(vkSetDevice(1));
        RT(vkMalloc(&foreign, size * 4));
        RT(vkSetDevice(0));
        alpha = 1;
        REQUIRE(vkdnnAddTensor(handle, &alpha, ad, foreign, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
        REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, foreign, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
        RT(vkFree(foreign));
    }
    else
    {
        std::puts("SKIP: cross-device bias/tanh (single GPU)");
    }
    OK(vkdnnDestroyTensorDescriptor(ad));
    alpha = 0;
    beta = 0;
    OK(vkdnnActivationForward(handle, activation, &alpha, xd, nullptr, &beta, yd, yp));
    download(size);
    compare(actual, std::vector<float>(size, 0));
    REQUIRE(vkdnnActivationForward(handle, activation, xp, xd, xp, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    alpha = 1.5f;
    OK(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_RELU, VKDNN_PROPAGATE_NAN, 0));
    REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, xp) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, static_cast<char*>(xp) + 1, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, static_cast<char*>(xp) + 4, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnActivationForward(handle, activation, nullptr, xd, xp, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnActivationForward(nullptr, activation, &alpha, xd, xp, &beta, yd, yp) == VKDNN_STATUS_NOT_INITIALIZED);
    REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, x.data(), &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NHWC, VKDNN_DATA_FLOAT, n, c, h, w) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_HALF, n, c, h, w) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 0, c, h, w) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, INT32_MAX, INT32_MAX, h, w) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_IDENTITY, VKDNN_PROPAGATE_NAN, 0) == VKDNN_STATUS_NOT_SUPPORTED);
    REQUIRE(vkdnnSetActivationDescriptor(activation, VKDNN_ACTIVATION_RELU, vkdnnNanPropagation_t(7), 0) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_MAX, VKDNN_PROPAGATE_NAN, 2, 2, 2, 0, 1, 1) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_MAX_DETERMINISTIC, VKDNN_PROPAGATE_NAN, 2, 2, 0, 0, 1, 1) == VKDNN_STATUS_NOT_SUPPORTED);
    for (int mode = 0; mode < 3; ++mode)
    {
        for (int nan = 0; nan < 2; ++nan)
        {
            for (int withNan = 0; withNan < 2; ++withNan)
            {
                x[7] = 2;
                if (withNan)
                {
                    x[7] = std::numeric_limits<float>::quiet_NaN();
                }
                OK(vkdnnSetPooling2dDescriptor(pool, vkdnnPoolingMode_t(mode), vkdnnNanPropagation_t(nan), 2, 3, 1, 1, 2, 2));
                int on = -1, oc = -1, oh = -1, ow = -1;
                OK(vkdnnGetPooling2dForwardOutputDim(pool, xd, &on, &oc, &oh, &ow));
                REQUIRE(on == n && oc == c && oh == 2 && ow == 3);
                OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, on, oc, oh, ow));
                initial.assign(size, 2.f);
                beta = 0.25f;
                upload();
                OK(vkdnnPoolingForward(handle, pool, &alpha, xd, xp, &beta, yd, yp));
                expected.resize(on * oc * oh * ow);
                for (int nc = 0; nc < n * c; ++nc)
                {
                    for (int yy = 0; yy < oh; ++yy)
                    {
                        for (int xx = 0; xx < ow; ++xx)
                        {
                            float v = 0;
                            if (mode == 0)
                            {
                                v = -std::numeric_limits<float>::infinity();
                            }
                            int valid = 0;
                            bool bad = false;
                            for (int a = 0; a < 2; ++a)
                            {
                                for (int b = 0; b < 3; ++b)
                                {
                                    int iy = yy * 2 - 1 + a, ix = xx * 2 - 1 + b;
                                    if (iy < 0 || ix < 0 || iy >= h || ix >= w)
                                    {
                                        continue;
                                    }
                                    ++valid;
                                    float t = x[nc * h * w + iy * w + ix];
                                    if (std::isnan(t))
                                    {
                                        bad = bad || nan;
                                        continue;
                                    }
                                    if (mode == 0)
                                    {
                                        v = std::max(v, t);
                                    }
                                    else
                                    {
                                        v += t;
                                    }
                                }
                            }
                            if (mode == 1)
                            {
                                v /= 6;
                            }
                            if (mode == 2)
                            {
                                v /= valid;
                            }
                            if (bad)
                            {
                                v = std::numeric_limits<float>::quiet_NaN();
                            }
                            expected[nc * oh * ow + yy * ow + xx] = alpha * v + beta * 2;
                        }
                    }
                }
                download(expected.size());
                compare(actual, expected);
            }
        }
    }
    // Stable reduction over the entire instance or channels at each spatial point.
    OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    expected.resize(size);
    for (int i = 0; i < size; ++i)
    {
        x[i] = 1000.f + float(i % 13 - 6);
    }
    for (int mode = 0; mode < 2; ++mode)
    {
        for (int log = 0; log < 2; ++log)
        {
            for (int nonzeroBeta = 0; nonzeroBeta < 2; ++nonzeroBeta)
            {
                beta = nonzeroBeta ? -0.5f : 0.f;
                initial.assign(size, 2.f);
                if (!nonzeroBeta)
                {
                    initial.assign(size, std::numeric_limits<float>::quiet_NaN());
                }
                upload();
                auto algo = VKDNN_SOFTMAX_ACCURATE;
                if (log)
                {
                    algo = VKDNN_SOFTMAX_LOG;
                }
                OK(vkdnnSoftmaxForward(handle, algo, vkdnnSoftmaxMode_t(mode), &alpha, xd, xp, &beta, yd, yp));
                int groups = n, length = c * h * w, stride = 1;
                if (mode)
                {
                    groups = n * h * w;
                    length = c;
                    stride = h * w;
                }
                for (int g = 0; g < groups; ++g)
                {
                    int base = g * length;
                    if (mode)
                    {
                        base = g / (h * w) * c * h * w + g % (h * w);
                    }
                    double m = -INFINITY;
                    for (int j = 0; j < length; ++j)
                    {
                        m = std::max(m, double(x[base + j * stride]));
                    }
                    double sum = 0;
                    for (int j = 0; j < length; ++j)
                    {
                        sum += std::exp(double(x[base + j * stride]) - m);
                    }
                    for (int j = 0; j < length; ++j)
                    {
                        double z = x[base + j * stride] - m;
                        double v = std::exp(z) / sum;
                        if (log)
                        {
                            v = z - std::log(sum);
                        }
                        expected[base + j * stride] = float(alpha * v + beta * 2);
                    }
                }
                download(size);
                compare(actual, expected);
            }
        }
    }
    OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_FAST, VKDNN_SOFTMAX_MODE_INSTANCE, &alpha, xd, xp, &beta, yd, yp));
    for (float exceptional : { std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity() })
    {
        x.assign(size, exceptional);
        beta = 0;
        upload();
        OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_LOG, VKDNN_SOFTMAX_MODE_INSTANCE, &alpha, xd, xp, &beta, yd, yp));
        download(size);
        for (float value : actual)
        {
            REQUIRE(std::isnan(value));
        }
    }
    for (int i = 0; i < size; ++i)
    {
        x[i] = float(i % 13);
    }
    x[0] = std::numeric_limits<float>::quiet_NaN();
    beta = 0;
    upload();
    OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_ACCURATE, VKDNN_SOFTMAX_MODE_INSTANCE, &alpha, xd, xp, &beta, yd, yp));
    download(size);
    for (int i = 0; i < c * h * w; ++i)
    {
        REQUIRE(std::isnan(actual[i]));
    }
    OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    x[0] = -1000;
    upload();
    OK(vkdnnSoftmaxForward(handle, VKDNN_SOFTMAX_LOG, VKDNN_SOFTMAX_MODE_CHANNEL, &alpha, xd, xp, &beta, yd, yp));
    download(1);
    REQUIRE(actual[0] == 0);
    OK(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_MAX, VKDNN_NOT_PROPAGATE_NAN, 1, 1, 0, 0, 1, 1));
    x[0] = -7;
    upload();
    OK(vkdnnPoolingForward(handle, pool, &alpha, xd, xp, &beta, yd, yp));
    download(1);
    REQUIRE(actual[0] == alpha * -7);
    // Aligned global averages with a partial final vector iteration.
    {
        constexpr int area = 8196;
        std::vector<float> host(2 * area, 2.f);
        host[1] = std::numeric_limits<float>::quiet_NaN();
        host.back() = -6.f;
        float result[3] = {};
        void *in = nullptr, *out = nullptr;
        RT(vkMalloc(&in, host.size() * sizeof(float)));
        RT(vkMalloc(&out, sizeof(result)));
        RT(vkMemcpy(in, host.data(), host.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        RT(vkMemset(out, 0, sizeof(result)));
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 2, 4, area / 4));
        OK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 2, 1, 1));
        OK(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, VKDNN_NOT_PROPAGATE_NAN, 4, area / 4, 0, 0, 1, 1));
        const float scale = 1, clear = 0;
        OK(vkdnnPoolingForward(handle, pool, &scale, xd, in, &clear, yd, out));
        RT(vkMemcpy(result, out, sizeof(result), vkdnnMemcpyDeviceToHost));
        REQUIRE(std::abs(result[0] - (2.f * area - 2) / area) < 1e-6f);
        REQUIRE(std::abs(result[1] - (2.f * area - 8) / area) < 1e-6f);
        REQUIRE(result[2] == 0);
        RT(vkFree(out));
        RT(vkFree(in));
    }
    // Aligned single-sample averages must not take the channel reduction path.
    {
        constexpr int elements = 516;
        std::vector<float> host(elements + 1, -11), result(elements + 1);
        for (int i = 0; i < elements; ++i) { host[i] = float(i % 31 - 15); }
        host[3] = std::numeric_limits<float>::quiet_NaN();
        void* in = nullptr;
        void* out = nullptr;
        size_t bytes = host.size() * sizeof(float);
        RT(vkMalloc(&in, bytes));
        RT(vkMalloc(&out, bytes));
        RT(vkMemcpy(in, host.data(), bytes, vkdnnMemcpyHostToDevice));
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 3, 4, 43));
        const float scale = 1, clear = 0;
        for (auto mode : { VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING, VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING })
        {
            RT(vkMemset(out, 0, bytes));
            OK(vkdnnSetPooling2dDescriptor(pool, mode, VKDNN_NOT_PROPAGATE_NAN, 1, 1, 0, 0, 1, 1));
            OK(vkdnnPoolingForward(handle, pool, &scale, xd, in, &clear, xd, out));
            RT(vkMemcpy(result.data(), out, bytes, vkdnnMemcpyDeviceToHost));
            for (int i = 0; i < elements; ++i) { REQUIRE(result[i] == (i == 3 ? 0 : host[i])); }
            REQUIRE(result.back() == 0);
        }
        RT(vkFree(out));
        RT(vkFree(in));
        OK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, 1, 1, 1, 1));
    }
    OK(vkdnnSetPooling2dDescriptor(pool, VKDNN_POOLING_MAX, VKDNN_PROPAGATE_NAN, 2, 2, 0, 0, 1, 1));
    int on = 11, oc = 12, oh = 13, ow = 14;
    REQUIRE(vkdnnGetPooling2dForwardOutputDim(pool, xd, &on, &oc, &oh, &ow) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(on == 11 && oc == 12 && oh == 13 && ow == 14);
    REQUIRE(vkdnnPoolingForward(handle, pool, &alpha, xd, xp, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    RT(vkFree(dx));
    RT(vkFree(dy));
    REQUIRE(vkdnnActivationForward(handle, activation, &alpha, xd, xp, &beta, yd, yp) == VKDNN_STATUS_BAD_PARAM);
    OK(vkdnnDestroyPoolingDescriptor(pool));
    OK(vkdnnDestroyActivationDescriptor(activation));
    OK(vkdnnDestroyTensorDescriptor(xd));
    OK(vkdnnDestroyTensorDescriptor(yd));
    OK(vkdnnDestroy(handle));
    REQUIRE(vkdnnDestroy(handle) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnDestroyTensorDescriptor(xd) == VKDNN_STATUS_BAD_PARAM);
    RT(vkDeviceReset());
    OK(vkdnnCreate(&handle));
    parallelForward(handle);
    OK(vkdnnDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: real Vulkan bias/broadcast/residual, ReLU/sigmoid/tanh/pooling/softmax, CPU references, alpha/beta, NaN, invalid inputs");
}
