#include "vkdnn/vkdnn.h"
#include <array>
#include <cstdio>
#include <cstdlib>

namespace
{
void require(bool ok, const char* label)
{
    if (!ok)
    {
        std::fprintf(stderr, "large buffer test failed at %s\n", label);
        std::exit(1);
    }
}
void upload(float* ptr, float x)
{
    require(vkdnnMemcpy(ptr, &x, sizeof(x), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
}
void expect(const float* ptr, float expected)
{
    float x = 0;
    require(vkdnnMemcpy(&x, ptr, sizeof(x), vkdnnMemcpyDeviceToHost) == vkdnnSuccess && x == expected, "readback");
}
}    //namespace

int main()
{
    static_assert(sizeof(size_t) >= 8);
    vkdnnHandle_t dnn = nullptr;
    vkblasHandle_t blas = nullptr;
    require(vkdnnSetDevice(0) == vkdnnSuccess && vkdnnCreate(&dnn) == VKDNN_STATUS_SUCCESS && vkblasCreate(&blas) == VKBLAS_STATUS_SUCCESS, "device");
    constexpr size_t step = size_t(1) << 30;
    void *large = nullptr, *small = nullptr;
    require(vkdnnMalloc(&large, (2 * step + 1024) * sizeof(float)) == vkdnnSuccess, "large allocation");
    require(vkdnnMalloc(&small, 1024 * sizeof(float)) == vkdnnSuccess, "small allocation");
    auto* x = static_cast<float*>(large);
    auto* y = static_cast<float*>(small);
    upload(x, 1);
    upload(x + step, 2);
    upload(x + 2 * step, -7);
    int winner = 0;
    require(vkblasIsamax(blas, 3, x, int(step), &winner) == VKBLAS_STATUS_SUCCESS && winner == 3, "stride across 4 and 8 GiB");
    // Alternate the same kernel on small and large bindings, including a non-aligned view.
    for (auto* v : std::array<float*, 3>{ y, x + 2 * step - 1, y })
    {
        upload(v, 1);
        upload(v + 1, -9);
        upload(v + 2, 3);
        upload(v + 3, 42);
        require(vkdnnAbsMaxForwardEx(dnn, 3, 1, v, v) == VKDNN_STATUS_SUCCESS, "in-place absmax");
        expect(v, 0);
        expect(v + 1, 1);
        expect(v + 2, 0);
        expect(v + 3, 42);
    }
    auto* high = x + 2 * step + 5;
    upload(high, 1);
    upload(high + 1, 1);
    // IDs alone need wide addressing here. Check both generic and row kernels.
    for (int width : { 3, 64 })
    {
        vkdnnTensorView ids{ 1, 1, 1, 2, high, nullptr };
        vkdnnTensorView weights{ 2, 1, 1, width, y, high + 16 };
        vkdnnTensorView output{ 1, 1, 2, width, y + 256, y + 256 };
        for (int i = 0; i < width; ++i)
        {
            upload(y + i, 0);
            upload(y + width + i, 3);
        }
        require(vkdnnEmbeddingForwardEx(dnn, ids, weights, output) == VKDNN_STATUS_SUCCESS, "embedding high ID");
        expect(y + 256, 3);
        expect(y + 255 + 2 * width, 3);
        upload(high + 16 + 2 * width, 42);
        require(vkdnnEmbeddingBackwardEx(dnn, ids, weights, output, 0) == VKDNN_STATUS_SUCCESS, "embedding high gradient");
        expect(high + 16, 0);
        expect(high + 16 + width, 6);
        expect(high + 15 + 2 * width, 6);
        expect(high + 16 + 2 * width, 42);
    }
    require(vkdnnFree(large) == vkdnnSuccess && vkdnnFree(small) == vkdnnSuccess, "free");
    require(vkblasDestroy(blas) == VKBLAS_STATUS_SUCCESS && vkdnnDestroy(dnn) == VKDNN_STATUS_SUCCESS, "destroy");
    return 0;
}
