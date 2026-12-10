#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "vkdnn/vkdnn.h"

static void require(bool pass, const char* detail)
{
    if (!pass)
    {
        std::fprintf(stderr, "FAIL: %s\n", detail);
        std::exit(1);
    }
}

static float fromBits(uint32_t bits) { return std::bit_cast<float>(bits); }
static uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }
static bool isNan(float value) { return (bits(value) & 0x7fffffffu) > 0x7f800000u; }

struct Shape
{
    int n, c, h, w, highH, highW, padH = 0, padW = 0;
};

static float reference(const Shape& s, const float* input, size_t index, float old, float alpha, float beta)
{
    const int x = int(index % s.w), y = int(index / s.w % s.h);
    const size_t base = index / s.w / s.h * s.highH * s.highW;
    float sum = 0;
    if (alpha != 0)
    {
        int valid = 0;
        for (int dy = 0; dy < 2; ++dy)
        {
            for (int dx = 0; dx < 2; ++dx)
            {
                const int hiY = 2 * y + dy - s.padH, hiX = 2 * x + dx - s.padW;
                if (hiY < 0 || hiY >= s.highH || hiX < 0 || hiX >= s.highW) { continue; }
                const float value = input[base + size_t(hiY) * s.highW + hiX];
                if (!isNan(value)) { sum += value; }
                ++valid;
            }
        }
        sum /= float(valid);
    }
    float result = sum * alpha;
    if (beta != 0) { result += beta * old; }
    return result * 0.25f;
}

static void rt(vkdnnError_t rc) { require(rc == vkdnnSuccess, "vkdnn runtime call"); }
static void dnn(vkdnnStatus_t rc) { require(rc == VKDNN_STATUS_SUCCESS, "vkdnn operator call"); }

struct Buffer
{
    void* base = nullptr;
    size_t offset;
    size_t count;

    Buffer(size_t count, size_t offset) : offset(offset), count(count) { rt(vkdnnMalloc(&base, count * sizeof(float))); }
    ~Buffer() { rt(vkdnnFree(base)); }
    float* data() const { return static_cast<float*>(base) + offset; }
    void put(const std::vector<float>& values) const { rt(vkdnnMemcpy(base, values.data(), count * sizeof(float), vkdnnMemcpyHostToDevice)); }
    std::vector<float> get() const
    {
        std::vector<float> values(count);
        rt(vkdnnMemcpy(values.data(), base, count * sizeof(float), vkdnnMemcpyDeviceToHost));
        return values;
    }
};

static void run(vkdnnHandle_t handle, const Shape& s, size_t xOffset, size_t yOffset, float alpha, float beta)
{
    const size_t hiCount = size_t(s.n) * s.c * s.highH * s.highW, loCount = size_t(s.n) * s.c * s.h * s.w;
    Buffer x(hiCount + xOffset + 4, xOffset), y(loCount + yOffset + 4, yOffset);
    constexpr float guard = -16384.0f;
    const float nan = fromBits(0xffc12345), inf = std::numeric_limits<float>::infinity();
    std::vector<float> input(x.count, guard), output(y.count, guard);
    for (size_t i = 0; i < hiCount; ++i)
    {
        input[xOffset + i] = float(int((i * 29 + i / s.highW * 17) % 131) - 65) / 16.0f;
        if (i % 101 == 6 || i % 123 == 7) { input[xOffset + i] = nan; }
    }
    if (hiCount >= size_t(s.highW + 8) && s.highW >= 8)
    {
        const size_t nextRow = xOffset + s.highW;
        input[xOffset] = 0x1.0p24f;
        input[xOffset + 1] = 1.0f;
        input[nextRow] = -0x1.0p24f;
        input[nextRow + 1] = 1.0f;
        input[xOffset + 2] = -0.0f;
        input[xOffset + 3] = nan;
        input[nextRow + 2] = -0.0f;
        input[nextRow + 3] = -0.0f;
        input[xOffset + 4] = inf;
        input[nextRow + 5] = -inf;
        input[xOffset + 6] = inf;
        input[nextRow + 7] = nan;
    }
    for (size_t i = 0; i < loCount; ++i)
    {
        output[yOffset + i] = nan;
        if (beta != 0 && i % 23 != 7) { output[yOffset + i] = float(int(i % 31) - 15) / 8.0f; }
    }
    x.put(input);
    y.put(output);
    vkdnnTensorView low{ s.n, s.c, s.h, s.w, nullptr, y.data() };
    vkdnnTensorView high{ s.n, s.c, s.highH, s.highW, nullptr, nullptr };
    if (alpha != 0) { high.gradient = x.data(); }
    dnn(vkdnnReversePoolingBackwardEx(handle, low, high, 2, 2, 2, 2, s.padH, s.padW, alpha, beta));
    rt(vkdnnDeviceSynchronize());
    const auto actual = y.get();
    for (size_t i = 0; i < output.size(); ++i)
    {
        float expected = output[i];
        if (i >= yOffset && i < yOffset + loCount) { expected = reference(s, input.data() + xOffset, i - yOffset, expected, alpha, beta); }
        if ((isNan(expected) && !isNan(actual[i])) || (!isNan(expected) && bits(actual[i]) != bits(expected)))
        {
            std::fprintf(stderr, "%dx%d -> %dx%d n=%d c=%d offset=%zu,%zu a=%g b=%g i=%zu got=%08x expected=%08x\n",
                s.highH, s.highW, s.h, s.w, s.n, s.c, xOffset, yOffset, alpha, beta, i, bits(actual[i]), bits(expected));
            require(false, "numerics or out-of-range write");
        }
    }
    const auto unchanged = x.get();
    for (size_t i = 0; i < input.size(); ++i) { require(bits(unchanged[i]) == bits(input[i]), "source or guard modified"); }
    std::printf("PASS reverse-pool %dx%d n=%d c=%d offsets=%zu,%zu alpha=%g beta=%g\n", s.h, s.w, s.n, s.c, xOffset, yOffset, alpha, beta);
}

int main()
{
    int devices = 0;
    const auto status = vkdnnGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && devices == 0)) { return 77; }
    rt(status);
    rt(vkdnnSetDevice(0));
    rt(vkdnnSetExecutionMode(vkdnnExecutionSynchronous));
    vkdnnHandle_t handle = nullptr;
    dnn(vkdnnCreate(&handle));
    run(handle, { 50, 50, 32, 32, 64, 64 }, 0, 0, 1, 0);
    run(handle, { 8, 50, 16, 16, 32, 32 }, 4, 2, 1, 0);
    run(handle, { 32, 50, 64, 64, 128, 128 }, 0, 0, 1, 0);
    const Shape rectangle{ 2, 3, 5, 18, 10, 36 };
    run(handle, rectangle, 4, 2, 1, -0.0f);
    run(handle, rectangle, 4, 2, 1, 1);
    run(handle, rectangle, 4, 2, -0.75f, 0.625f);
    run(handle, rectangle, 4, 2, -0.0f, 1);
    run(handle, rectangle, 0, 0, 0, 0);
    run(handle, rectangle, 1, 2, 1, 0);
    run(handle, rectangle, 4, 1, 1, 0);
    run(handle, { 2, 2, 5, 7, 10, 14 }, 4, 2, 1, 0);
    run(handle, { 2, 2, 5, 8, 11, 17 }, 4, 2, 1, 0);
    run(handle, { 2, 2, 5, 8, 9, 14, 1, 1 }, 4, 2, 1, 0);
    dnn(vkdnnDestroy(handle));
    std::puts("PASS GPU reverse-pool backward contract");
}
