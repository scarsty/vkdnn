// Opt-in benchmark: build with nvcc, the VKDNN_WINDOW_TIMING vkdnn import library, and cublas.lib.
#define VKDNN_WINDOW_TIMING
#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace
{
void require(bool condition, const char* operation)
{
    if (condition) { return; }
    std::fprintf(stderr, "Failed: %s\n", operation);
    std::exit(1);
}
void cudaCheck(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }

struct Winner
{
    unsigned magnitude, row;
};

__host__ __device__ Winner better(Winner a, Winner b)
{
    if (b.magnitude > a.magnitude || (b.magnitude == a.magnitude && b.row < a.row)) { return b; }
    return a;
}

__device__ Winner warpReduce(Winner winner)
{
    for (int step = 16; step > 0; step /= 2)
    {
        const Winner other{ __shfl_down_sync(0xffffffffu, winner.magnitude, step), __shfl_down_sync(0xffffffffu, winner.row, step) };
        winner = better(winner, other);
    }
    return winner;
}

__global__ void absmax(const float* x, float* y, unsigned rows)
{
    const size_t offset = size_t(blockIdx.x) * rows;
    Winner winner{ 0, 0 };
    for (unsigned row = threadIdx.x; row < rows; row += blockDim.x)
    {
        const auto magnitude = __float_as_uint(x[offset + row]) & 0x7fffffffu;
        if (magnitude <= 0x7f800000u) { winner = better(winner, { magnitude, row }); }
    }
    winner = warpReduce(winner);
    __shared__ Winner warpWinners[2];
    if (threadIdx.x % 32 == 0) { warpWinners[threadIdx.x / 32] = winner; }
    __syncthreads();
    winner = better(warpWinners[0], warpWinners[1]);
    for (unsigned row = threadIdx.x; row < rows; row += blockDim.x)
    {
        y[offset + row] = row == winner.row ? 1.0f : 0.0f;
    }
}

void verify(const std::vector<float>& output, const std::vector<int>& indices, int rows)
{
    for (size_t col = 0; col < indices.size(); ++col)
    {
        for (int row = 0; row < rows; ++row)
        {
            require(output[col * rows + row] == float(row == indices[col]), "one-hot result");
        }
    }
}

std::vector<double> runCuda(const std::vector<float>& input, const std::vector<int>& indices, int rows, int columns, int iterations, bool checkCublas)
{
    float *x = nullptr, *y = nullptr;
    auto bytes = input.size() * sizeof(float);
    cudaCheck(cudaMalloc(&x, bytes));
    cudaCheck(cudaMalloc(&y, bytes));
    cudaCheck(cudaMemcpy(x, input.data(), bytes, cudaMemcpyHostToDevice));
    if (checkCublas)
    {
        cublasHandle_t handle = nullptr;
        require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cuBLAS handle");
        for (int c = 0; c < columns; ++c)
        {
            int index = 0;
            require(cublasIsamax(handle, rows, x + size_t(c) * rows, 1, &index) == CUBLAS_STATUS_SUCCESS, "cuBLAS iamax");
            require(index == indices[c] + 1, "cuBLAS one-based index for tie/NaN test");
        }
        require(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS, "destroy cuBLAS handle");
    }
    for (int i = 0; i < 40; ++i) { absmax<<<columns, 64>>>(x, y, rows); }
    cudaCheck(cudaGetLastError());
    std::vector<float> output(input.size());
    cudaCheck(cudaMemcpy(output.data(), y, bytes, cudaMemcpyDeviceToHost));
    verify(output, indices, rows);
    cudaEvent_t start, end;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&end));
    std::vector<double> samples(21);
    for (auto& sample : samples)
    {
        cudaCheck(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i) { absmax<<<columns, 64>>>(x, y, rows); }
        cudaCheck(cudaEventRecord(end));
        cudaCheck(cudaEventSynchronize(end));
        float milliseconds = 0;
        cudaCheck(cudaEventElapsedTime(&milliseconds, start, end));
        sample = milliseconds * 1000.0 / iterations;
    }
    cudaCheck(cudaEventDestroy(end));
    cudaCheck(cudaEventDestroy(start));
    cudaCheck(cudaFree(y));
    cudaCheck(cudaFree(x));
    return samples;
}

std::vector<double> runVulkan(const std::vector<float>& input, const std::vector<int>& indices, int rows, int columns, int iterations)
{
    require(vkdnnSetDevice(0) == vkdnnSuccess, "Vulkan device");
    vkdnnHandle_t handle = nullptr;
    require(vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS, "Vulkan handle");
    void *x = nullptr, *y = nullptr;
    auto bytes = input.size() * sizeof(float);
    require(vkdnnMalloc(&x, bytes) == vkdnnSuccess && vkdnnMalloc(&y, bytes) == vkdnnSuccess, "Vulkan buffers");
    require(vkdnnMemcpy(x, input.data(), bytes, vkdnnMemcpyHostToDevice) == vkdnnSuccess, "Vulkan upload");
    const auto dispatch = [&]
    {
        require(vkdnnAbsMaxForwardEx(handle, rows, columns, static_cast<const float*>(x), static_cast<float*>(y)) == VKDNN_STATUS_SUCCESS, "Vulkan AbsMax");
    };
    for (int i = 0; i < 40; ++i) { dispatch(); }
    std::vector<float> output(input.size());
    require(vkdnnMemcpy(output.data(), y, bytes, vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "Vulkan download");
    verify(output, indices, rows);
    std::vector<double> samples(21);
    for (auto& sample : samples)
    {
        require(vkdnnDiagnosticWindowBegin() == vkdnnSuccess, "Vulkan window begin");
        for (int i = 0; i < iterations; ++i) { dispatch(); }
        double microseconds = 0;
        require(vkdnnDiagnosticWindowEnd(&microseconds) == vkdnnSuccess, "Vulkan window end");
        sample = microseconds / iterations;
    }
    require(vkdnnFree(y) == vkdnnSuccess && vkdnnFree(x) == vkdnnSuccess, "free Vulkan buffers");
    require(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS && vkdnnDeviceReset() == vkdnnSuccess, "destroy Vulkan device");
    return samples;
}
}    //namespace

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "Usage: absmax_benchmark cuda|cublas-check|vulkan rows columns iterations\n");
        return 2;
    }
    const bool vulkan = std::strcmp(argv[1], "vulkan") == 0;
    const bool cublas = std::strcmp(argv[1], "cublas-check") == 0;
    const int rows = std::atoi(argv[2]), columns = std::atoi(argv[3]), iterations = std::atoi(argv[4]);
    require(vulkan || cublas || std::strcmp(argv[1], "cuda") == 0, "unknown backend");
    require(rows > 0 && columns > 0 && iterations > 0, "positive rows, columns and iterations");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> input(size_t(rows) * columns);
    std::vector<int> indices(columns);
    for (int c = 0; c < columns; ++c)
    {
        auto* x = input.data() + size_t(c) * rows;
        for (int r = 0; r < rows; ++r) { x[r] = float((size_t(r) * 89 + size_t(c) * 113) % 1357) - 700.0f; }
        const int first = rows / 3;
        if (c % 5 == 0) { std::fill(x, x + rows, nan); }
        if (c % 5 == 1) { x[first] = -inf; }
        if (c % 5 == 2) { x[rows - 1] = 1000.0f; }
        if (c % 5 == 3)
        {
            x[0] = nan;
            x[first] = -2000.0f;
            x[rows - 1] = 2000.0f;
        }
        Winner best{ 0, 0 };
        for (int r = 0; r < rows; ++r)
        {
            unsigned bits;
            std::memcpy(&bits, x + r, sizeof(bits));
            const unsigned magnitude = bits & 0x7fffffffu;
            if (magnitude <= 0x7f800000u) { best = better(best, { magnitude, unsigned(r) }); }
        }
        indices[c] = int(best.row);
    }
    auto samples = vulkan ? runVulkan(input, indices, rows, columns, iterations) : runCuda(input, indices, rows, columns, iterations, cublas);
    std::sort(samples.begin(), samples.end());
    std::printf("%s rows=%d columns=%d median_us=%.3f iterations=%d\n", argv[1], rows, columns, samples[samples.size() / 2], iterations);
}
