#include "vkdnn/vkdnn.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char* expression, int line)
{
    if (ok) { return; }
    std::fprintf(stderr, "RMS backward line %d: %s\n", line, expression);
    std::exit(1);
}
#define CHECK(x) check(bool(x), #x, __LINE__)

static void run(vkdnnHandle_t handle, int width)
{
    constexpr int rows = 7;
    constexpr float guard = -131.75f;
    const size_t n = size_t(rows) * width;
    const size_t lengths[] = { n, size_t(width), size_t(rows), n, n, size_t(width) };
    size_t offsets[6]{};
    size_t end = 0;
    for (size_t i = 0; i < 6; ++i)
    {
        offsets[i] = end + i + 1;
        end = offsets[i] + lengths[i];
    }
    std::vector<float> input(end + 2, guard), actual(input.size());
    std::vector<double> dx(n), dscale(width);
    for (size_t i = 0; i < n; ++i)
    {
        input[offsets[0] + i] = (int(i * 13 % 31) - 15) / 17.f;
        input[offsets[3] + i] = (int(i * 29 % 37) - 18) / 21.f;
    }
    for (int j = 0; j < width; ++j) { input[offsets[1] + j] = 0.5f + (j % 7) / 8.f; }
    for (int r = 0; r < rows; ++r)
    {
        const double inv = input[offsets[2] + r] = 0.5f + r / 8.f;
        double dot = 0;
        for (int j = 0; j < width; ++j)
        {
            const size_t i = size_t(r) * width + j;
            const double norm = input[offsets[0] + i] * inv;
            const double dy = input[offsets[3] + i];
            dscale[j] += norm * dy;
            dot += norm * dy * input[offsets[1] + j];
        }
        for (int j = 0; j < width; ++j)
        {
            const size_t i = size_t(r) * width + j;
            dx[i] = inv * (double(input[offsets[3] + i]) * input[offsets[1] + j] - input[offsets[0] + i] * inv * (dot / width));
        }
    }
    void* memory = nullptr;
    CHECK(vkdnnMalloc(&memory, input.size() * sizeof(float)) == vkdnnSuccess);
    CHECK(vkdnnMemcpy(memory, input.data(), input.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    float* ptr[6]{};
    for (size_t i = 0; i < 6; ++i) { ptr[i] = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(memory) + offsets[i] * sizeof(float)); }
    CHECK(vkdnnRmsNormBackwardEx(handle, rows, width, ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5]) == VKDNN_STATUS_SUCCESS);
    CHECK(vkdnnRmsNormBackwardEx(handle, rows, width, ptr[0], ptr[1], ptr[2], ptr[3], ptr[0] + 1, ptr[5]) == VKDNN_STATUS_NOT_SUPPORTED);
    CHECK(vkdnnRmsNormBackwardEx(handle, rows, width, ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[4] + 1) == VKDNN_STATUS_NOT_SUPPORTED);
    CHECK(vkdnnMemcpy(actual.data(), memory, actual.size() * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
    for (size_t i = 0; i < input.size(); ++i)
    {
        if (i >= offsets[4] && i - offsets[4] < n) { CHECK(std::abs(actual[i] - dx[i - offsets[4]]) < 2e-6); }
        else if (i >= offsets[5] && i - offsets[5] < size_t(width)) { CHECK(std::abs(actual[i] - dscale[i - offsets[5]]) < 2e-6); }
        else
        {
            CHECK(actual[i] == input[i]);
        }
    }
    CHECK(vkdnnFree(memory) == vkdnnSuccess);
}

int main()
{
    int count = 0;
    CHECK(vkdnnGetDeviceCount(&count) == vkdnnSuccess);
    if (!count) { return 77; }
    CHECK(vkdnnSetDevice(0) == vkdnnSuccess);
    vkdnnHandle_t handle = nullptr;
    CHECK(vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS);
    for (auto mode : { vkdnnExecutionAsynchronous, vkdnnExecutionSynchronous })
    {
        CHECK(vkdnnSetExecutionMode(mode) == vkdnnSuccess);
        for (int width : { 31, 32, 53, 64, 65 }) { run(handle, width); }
    }
    CHECK(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS);
    CHECK(vkdnnDeviceReset() == vkdnnSuccess);
    std::puts("PASS RMS backward fusion and fallback");
}
