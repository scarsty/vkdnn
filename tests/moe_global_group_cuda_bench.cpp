#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <vector>

#define C_EXPORT extern "C"
#include "cuda_functions.h"
#undef C_EXPORT

namespace
{
void check(int status)
{
    if (status) { throw std::runtime_error("backend error " + std::to_string(status)); }
}

struct Shape
{
    int w, h, c, n, groups, grid;
};

struct Timing
{
    double gpu, wall;
};

template <typename Run, typename Begin, typename End, typename Sync>
Timing measure(Run run, Begin begin, End end, Sync sync)
{
    constexpr int calls = 30;
    for (int i = 0; i < calls; ++i) { run(); }
    sync();
    std::array<double, 7> gpu{}, wall{};
    for (size_t i = 0; i < gpu.size(); ++i)
    {
        const auto start = std::chrono::steady_clock::now();
        begin();
        for (int call = 0; call < calls; ++call) { run(); }
        gpu[i] = end() / calls;
        wall[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
    }
    std::sort(gpu.begin(), gpu.end());
    std::sort(wall.begin(), wall.end());
    return { gpu[gpu.size() / 2], wall[wall.size() / 2] };
}

void benchmark(Shape shape, vkdnnHandle_t handle, cudaStream_t stream)
{
    int blocks = 1;
    if (shape.grid >= 2) { blocks += 4; }
    if (shape.grid >= 4) { blocks += 16; }
    const int crop = shape.w * shape.h * shape.c, dim = shape.c * blocks;
    const std::array<int, 7> lengths{ shape.n * crop, shape.n * crop, shape.n, shape.n * dim, shape.groups * dim, shape.groups, shape.groups * dim };
    std::array<float*, 7> vk{}, cu{};
    for (size_t i = 0; i < lengths.size(); ++i)
    {
        check(vkdnnMalloc(reinterpret_cast<void**>(&vk[i]), lengths[i] * sizeof(float)));
        check(cudaMalloc(reinterpret_cast<void**>(&cu[i]), lengths[i] * sizeof(float)));
    }
    // Each group has multiple crops with the same dominant channel; no empty-cluster race
    // in this timed workload. Correctness for empty groups is covered separately.
    std::vector<float> input(lengths[0]);
    for (int i = 0; i < lengths[0]; ++i)
    {
        const int spatial = shape.w * shape.h;
        const int c = i / spatial % shape.c, group = (i / crop) % shape.groups;
        input[i] = float((i * 17) % 13 - 6) * 0.001f + (c == group ? 1.0f : 0.0f);
        if (i / crop >= shape.groups && c == (group + 1) % shape.groups) { input[i] += 0.15f; }
    }
    check(vkdnnMemcpy(vk[0], input.data(), lengths[0] * sizeof(float), vkdnnMemcpyHostToDevice));
    check(cudaMemcpy(cu[0], input.data(), lengths[0] * sizeof(float), cudaMemcpyHostToDevice));
    auto vulkan = [&](bool init, bool update)
    {
        const vkdnnTensorView x{ shape.n, shape.c, shape.h, shape.w, vk[0], nullptr };
        const vkdnnTensorView y{ shape.n, shape.c, shape.h, shape.w, vk[1], nullptr };
        check(vkdnnMoeGlobalGroupForwardEx(handle, x, y, vk[2], vk[3], vk[4], vk[5], vk[6], shape.groups, shape.grid, 0.05f, init, update));
    };
    auto cuda = [&](bool init, bool update)
    {
        check(cuda_moe_global_group(cu[0], cu[1], cu[2], cu[3], cu[4], cu[6], cu[5], shape.w, shape.h, shape.c, shape.n,
            shape.groups, shape.grid, 0.05f, init, update));
    };
    vulkan(true, true);
    cuda(true, true);
    check(cudaStreamSynchronize(stream));
    for (size_t idx : { 1u, 2u, 5u })
    {
        std::vector<float> a(lengths[idx]), b(lengths[idx]);
        check(vkdnnMemcpy(a.data(), vk[idx], lengths[idx] * sizeof(float), vkdnnMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), cu[idx], lengths[idx] * sizeof(float), cudaMemcpyDeviceToHost));
        if (a != b) { throw std::runtime_error("Vulkan and CCCC CUDA output, route IDs, or counts differ"); }
    }
    cudaEvent_t first{}, last{};
    check(cudaEventCreate(&first));
    check(cudaEventCreate(&last));
    for (bool update : { false, true })
    {
        const auto v = measure([&]
            {
                vulkan(false, update);
            },
            []
            {
                check(vkdnnDiagnosticWindowBegin());
            },
            []
            {
                double us = 0;
                check(vkdnnDiagnosticWindowEnd(&us));
                return us;
            },
            []
            {
                check(vkdnnDeviceSynchronize());
            });
        const auto c = measure([&]
            {
                cuda(false, update);
            },
            [&]
            {
                check(cudaEventRecord(first, stream));
            },
            [&]
            {
                check(cudaEventRecord(last, stream));
                check(cudaEventSynchronize(last));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, first, last));
                return ms * 1000.0;
            },
            [&]
            {
                check(cudaStreamSynchronize(stream));
            });
        std::printf("%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", shape.w, shape.h, shape.c, shape.n, shape.groups,
            shape.grid, update, v.gpu, c.gpu, v.gpu / c.gpu, v.wall, c.wall);
    }
    check(cudaEventDestroy(last));
    check(cudaEventDestroy(first));
    for (size_t i = 0; i < lengths.size(); ++i)
    {
        check(vkdnnFree(vk[i]));
        check(cudaFree(cu[i]));
    }
}
}    //namespace

int main(int argc, char** argv)
{
    if (argc != 3 || std::strcmp(argv[1], "--help") == 0)
    {
        std::puts("Usage: vkdnn_moe_global_group_cuda_bench VK_DEVICE CUDA_DEVICE (matching Windows adapter LUID required)");
        return argc == 2 ? 0 : 1;
    }
    try
    {
        const int vkDevice = std::stoi(argv[1]), cudaDevice = std::stoi(argv[2]);
        std::array<char, 8> vulkanLuid{}, cudaLuid{};
        unsigned nodeMask = 0;
        cudaDeviceProp properties{};
        check(vkdnnGetDeviceLuid(vulkanLuid.data(), vkDevice));
        check(cudaGetDeviceProperties(&properties, cudaDevice));
        std::copy_n(properties.luid, cudaLuid.size(), cudaLuid.begin());
        nodeMask = properties.luidDeviceNodeMask;
        if (vulkanLuid != cudaLuid || nodeMask == 0) { throw std::runtime_error("Vulkan and CUDA devices must be the same Windows adapter"); }
        check(vkdnnSetDevice(vkDevice));
        check(cudaSetDevice(cudaDevice));
        vkdnnHandle_t handle = nullptr;
        check(vkdnnCreate(&handle));
        cudaStream_t stream{};
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_set_current_stream(stream);
        std::puts("w,h,c,n,groups,grid,update,vulkan_gpu_us,cuda_gpu_us,vulkan_over_cuda,vulkan_wall_us,cuda_wall_us");
        for (int grid : { 1, 2, 4 }) { benchmark({ 16, 16, 50, 50, 4, grid }, handle, stream); }
        cuda_set_current_stream(nullptr);
        check(cudaStreamDestroy(stream));
        check(vkdnnDestroy(handle));
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
