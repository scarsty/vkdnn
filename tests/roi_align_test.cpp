#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
void check(bool ok, const char* label)
{
    if (!ok) { throw std::runtime_error(label); }
}

struct Buffer
{
    float* p = nullptr;
    explicit Buffer(size_t n) { check(vkdnnMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)) == vkdnnSuccess, "allocate"); }
    ~Buffer() { vkdnnFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void run(vkdnnHandle_t handle, int w, int h, int c, int b, int k, float scale, const std::vector<float>& rects)
{
    const int r = int(rects.size()) / (4 * b), nf = w * h * c * b, ny = k * k * c * r * b;
    const int f0 = 3, b0 = f0 + nf + 2, y0 = b0 + int(rects.size()) + 9, dx0 = y0 + ny + 2, dy0 = dx0 + nf + 3;
    const float guard = -741.0f;
    std::vector<float> storage(dy0 + ny + 7, guard);
    for (int i = 0; i < nf; ++i)
    {
        storage[f0 + i] = float((23 * i + 17) % 47 - 13) / 8;
        storage[dx0 + i] = float(i % 13 - 7) / 16;
    }
    for (int i = 0; i < ny; ++i) { storage[dy0 + i] = float((11 * i + 13) % 23 - 11) / 32; }
    std::copy(rects.begin(), rects.end(), storage.begin() + b0);
    auto reference = storage;
    const auto sample = [&](float a, float z, int bin)
    {
        const float start = a * scale;
        const float extent = std::fma(z, scale, -start);
        return std::fma(float(bin) + 0.5f, extent / float(k), start) - 0.5f;
    };
    int i = 0;
    for (int batch = 0; batch < b; ++batch)
    {
        for (int roi = 0; roi < r; ++roi)
        {
            const auto* box = rects.data() + (batch * r + roi) * 4;
            for (int ch = 0; ch < c; ++ch)
            {
                for (int oy = 0; oy < k; ++oy)
                {
                    for (int ox = 0; ox < k; ++ox, ++i)
                    {
                        float x = sample(box[0], box[2], ox), y = sample(box[1], box[3], oy);
                        reference[y0 + i] = 0;
                        if (x < -1 || x > float(w) || y < -1 || y > float(h)) { continue; }
                        x = std::fmax(x, 0.0f);
                        y = std::fmax(y, 0.0f);
                        const int xl = std::min(int(x), w - 1), yl = std::min(int(y), h - 1);
                        const float fx = x - float(xl), fy = y - float(yl);
                        for (int iy = 0; iy < 2; ++iy)
                        {
                            for (int ix = 0; ix < 2; ++ix)
                            {
                                const float weight = (ix ? fx : 1 - fx) * (iy ? fy : 1 - fy);
                                const int index = ((batch * c + ch) * h + std::min(yl + iy, h - 1)) * w + std::min(xl + ix, w - 1);
                                reference[y0 + i] += weight * storage[f0 + index];
                                reference[dx0 + index] += weight * storage[dy0 + i] * 2;
                            }
                        }
                    }
                }
            }
        }
    }
    Buffer data(storage.size());
    auto ptr = [&](int j)
    {
        return reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(data.p) + size_t(j) * sizeof(float));
    };
    const size_t bytes = storage.size() * sizeof(float);
    check(vkdnnMemcpy(data.p, storage.data(), bytes, vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    vkdnnTensorView features{ b, c, h, w, ptr(f0), nullptr }, boxes{ b, 1, r, 4, ptr(b0), nullptr }, output{ b * r, c, k, k, ptr(y0), nullptr };
    auto invalidBoxes = boxes;
    invalidBoxes.w = 3;
    check(vkdnnRoiAlignForwardEx(handle, features, invalidBoxes, output, scale) == VKDNN_STATUS_BAD_PARAM, "box layout");
    auto invalidOutput = output;
    ++invalidOutput.n;
    check(vkdnnRoiAlignForwardEx(handle, features, boxes, invalidOutput, scale) == VKDNN_STATUS_BAD_PARAM, "batch layout");
    invalidOutput = output;
    invalidOutput.data = ptr(f0);
    check(vkdnnRoiAlignForwardEx(handle, features, boxes, invalidOutput, scale) == VKDNN_STATUS_NOT_SUPPORTED, "overlapping output");
    check(vkdnnRoiAlignForwardEx(handle, features, boxes, output, scale) == VKDNN_STATUS_SUCCESS, "forward");
    features.data = nullptr;
    features.gradient = ptr(dx0);
    output.data = nullptr;
    output.gradient = ptr(dy0);
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        check(vkdnnRoiAlignBackwardEx(handle, features, boxes, output, scale) == VKDNN_STATUS_SUCCESS, "backward");
    }
    check(vkdnnMemcpy(storage.data(), data.p, bytes, vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "readback");
    for (size_t j = 0; j < storage.size(); ++j)
    {
        const float want = reference[j], actual = storage[j];
        if (!(std::abs(actual - want) <= 2e-5f * (1 + std::abs(want))) && !(std::isnan(want) && std::isnan(actual)))
        {
            std::fprintf(stderr, "mismatch at %zu: %g vs %g\n", j, actual, want);
            throw std::runtime_error("values or guards");
        }
    }
}
}    //namespace

int main()
{
    int devices = 0;
    if (vkdnnGetDeviceCount(&devices) != vkdnnSuccess || !devices) { return 77; }
    vkdnnHandle_t handle = nullptr;
    try
    {
        check(vkdnnSetDevice(0) == vkdnnSuccess && vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS, "device");
        run(handle, 5, 3, 3, 2, 3, 0.5f,
            { 1, 2, 7, 5, 1, 2, 7, 5, -5, 0, 1, 8, 11, 7, 11, 7, 11.25f, 7, 11.25f, 7,
                7, 4, 1, 0, -1, -1, -1, -1, -1.25f, -1, -1.25f, -1, 10, 6, 11, 7, 0.75f, -4, 7, 1 });
        const float nan = std::numeric_limits<float>::quiet_NaN();
        run(handle, 1, 1, 2, 1, 1, 1, { nan, 0, nan, 1, 1.5f, 1.5f, 1.5f, 1.5f, 1.75f, 0, 1.75f, 1, -0.5f, 0, -0.5f, 1 });
        run(handle, 1, 1, 2, 2, 2, 1, std::vector<float>(4 * 96 * 2, 1));
        check(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS, "destroy");
        std::puts("PASS ROI Align forward and accumulated backward");
        return 0;
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "ROI Align: %s\n", e.what());
        return 1;
    }
}
