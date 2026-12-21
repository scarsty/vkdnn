#include "vkdnn/vkdnn.h"
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <vector>

static bool tnReset()
{
    for (int cycle = 0; cycle < 2; ++cycle)
    {
        vkblasHandle_t blas = nullptr;
        float *a = nullptr, *b = nullptr, *c = nullptr;
        std::vector<float> host(1024 * 1024, 0.125f);
        float alpha = 1, beta = 0;
        if (vkblasCreate(&blas) || vkMalloc(reinterpret_cast<void**>(&a), host.size() * 4)
            || vkMalloc(reinterpret_cast<void**>(&b), 1024 * 50 * 4)
            || vkMalloc(reinterpret_cast<void**>(&c), 1024 * 50 * 4)) { return false; }
        if (vkMemcpy(a, host.data(), host.size() * 4, vkdnnMemcpyHostToDevice)
            || vkMemcpy(b, host.data(), 1024 * 50 * 4, vkdnnMemcpyHostToDevice)) { return false; }
        // Changing shapes and beta make stale partials or missing reuse barriers observable.
        for (int i = 0; i < 97; ++i)
        {
            int m = i % 2 == 0 ? 1024 : 800;
            auto transa = i % 2 == 0 ? VKBLAS_OP_N : VKBLAS_OP_T;
            float accumulated = i == 0 ? 0.f : 1.f;
            if (vkblasSgemm(blas, transa, VKBLAS_OP_N, m, 50, 1024, &alpha, a, 1024, b, 1024, &accumulated, c, 1024)) { return false; }
        }
        if (vkMemcpy(host.data(), c, 1024 * 50 * 4, vkdnnMemcpyDeviceToHost)) { return false; }
        for (int i = 0; i < 1024 * 50; ++i)
        {
            float expected = i % 1024 < 800 ? 97.f * 16 : 49.f * 16;
            if (host[i] != expected) { return false; }
        }
        // Free an input while both stages are pending; free is a completion boundary.
        if (vkblasSgemm(blas, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, 1024, &alpha, a, 1024, b, 1024, &beta, c, 1024)
            || vkFree(b) || vkMemcpy(host.data(), c, 1024 * 50 * 4, vkdnnMemcpyDeviceToHost)) { return false; }
        for (int col = 0; col < 50; ++col)
        {
            for (int row = 0; row < 1024; ++row)
            {
                if (host[row + col * 1024] != 16) { return false; }
            }
        }
        if (vkMalloc(reinterpret_cast<void**>(&b), 1024 * 50 * 4)
            || vkMemcpy(b, host.data(), 1024 * 50 * 4, vkdnnMemcpyHostToDevice)) { return false; }
        // Reset must also drain a pending dispatch before destroying its pipeline.
        auto finalTranspose = cycle == 0 ? VKBLAS_OP_N : VKBLAS_OP_T;
        if (vkblasSgemm(blas, finalTranspose, VKBLAS_OP_N, 1024, 50, 1024, &alpha, a, 1024, b, 1024, &beta, c, 1024)
            || vkblasDestroy(blas) || vkDeviceReset()) { return false; }
    }
    std::puts("PASS TN large pipeline cache, pending reset and recreation");
    return true;
}

int main()
{
    double us = -1;
    if (vkDiagnosticWindowEnd(&us) != vkdnnErrorInvalidValue || us != -1) { return 1; }
    if (vkDiagnosticWindowBegin() || vkDiagnosticWindowBegin() != vkdnnErrorInvalidValue) { return 2; }
    if (vkDiagnosticWindowEnd(nullptr) != vkdnnErrorInvalidValue || vkDiagnosticWindowEnd(&us) != vkdnnErrorInvalidValue) { return 3; }
    vkblasHandle_t blas = nullptr;
    if (vkblasCreate(&blas)) { return 4; }
    float *x = nullptr, *y = nullptr, *z = nullptr;
    float value = 2, alpha = 1, beta = 0;
    if (vkMalloc(reinterpret_cast<void**>(&x), 4) || vkMalloc(reinterpret_cast<void**>(&y), 4) || vkMalloc(reinterpret_cast<void**>(&z), 4)) { return 5; }
    if (vkMemcpy(x, &value, 4, vkdnnMemcpyHostToDevice) || vkMemcpy(y, &value, 4, vkdnnMemcpyHostToDevice)) { return 6; }
    for (int count : { 1, 31, 32, 33, 65, 257 })
    {
        if (vkDiagnosticWindowBegin()) { return 7; }
        for (int i = 0; i < count; ++i)
        {
            if (vkblasSgemm(blas, VKBLAS_OP_N, VKBLAS_OP_N, 1, 1, 1, &alpha, x, 1, y, 1, &beta, z, 1)) { return 8; }
        }
        float *source = nullptr, *target = nullptr;
        float host[400];
        for (int i = 0; i < 400; ++i) { host[i] = float(i) / 17; }
        if (vkMalloc(reinterpret_cast<void**>(&source), sizeof(host)) || vkMalloc(reinterpret_cast<void**>(&target), sizeof(host))) { return 13; }
        if (vkMemcpy(source, host, sizeof(host), vkdnnMemcpyHostToDevice) || vkMemset(target, 0, sizeof(host))) { return 14; }
        if (vkMemcpy2DAsync(target, 32, source, 32, 36, 50, vkdnnMemcpyDeviceToDevice, nullptr) != vkdnnErrorInvalidValue) { return 15; }
        if (vkMemcpy2DAsync(source + 1, 32, source, 32, 8, 49, vkdnnMemcpyDeviceToDevice, nullptr) != vkdnnErrorInvalidValue) { return 16; }
        if (vkMemcpy2DAsync(target, 32, source, 32, 8, 50, vkdnnMemcpyDeviceToDevice, reinterpret_cast<vkdnnStream_t>(1)) != vkdnnErrorInvalidValue) { return 17; }
        for (int i = 0; i < 65; ++i)
        {
            if (vkMemcpy2DAsync(target, 32, source, 32, 8, 50, vkdnnMemcpyDeviceToDevice, nullptr)
                || vkMemcpy2DAsync(target + 2, 32, source + 2, 32, 24, 50, vkdnnMemcpyDeviceToDevice, nullptr)) { return 18; }
        }
        if (vkFree(source)) { return 19; }
        float actual[400];
        if (vkMemcpy(actual, target, sizeof(actual), vkdnnMemcpyDeviceToHost)) { return 20; }
        for (int i = 0; i < 400; ++i)
        {
            if (actual[i] != host[i]) { return 21; }
        }
        if (vkFree(target)) { return 22; }
        if (vkDiagnosticWindowEnd(&us) || !std::isfinite(us) || us <= 0) { return 9; }
        if (vkMemcpy(&value, z, 4, vkdnnMemcpyDeviceToHost) || value != 4) { return 10; }
        std::printf("PASS window count=%d gpu_us=%f\n", count, us);
    }
    if (vkblasDestroy(blas) || vkFree(x) || vkFree(y) || vkFree(z) || vkDeviceReset()) { return 11; }
    if (vkDiagnosticWindowBegin() || vkDiagnosticWindowEnd(&us) != vkdnnErrorInvalidValue || vkDeviceReset()) { return 12; }
    if (!tnReset()) { return 23; }
    return 0;
}
