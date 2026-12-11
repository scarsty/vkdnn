#include "vkdnn/vkdnn.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" int cuda_roi_align(const void*, int, int, int, int, const void*, int, void*, int, float);
extern "C" int cuda_roi_align_bwd(const void*, int, int, int, int, const void*, int, void*, int, float);

namespace
{
void check(int status, const char* label)
{
    if (status != 0) { throw std::runtime_error(label); }
}

int positive(std::string_view arg)
{
    int result = 0;
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || result <= 0 || result > 10000)
    {
        throw std::runtime_error("expected a positive integer up to 10000");
    }
    return result;
}

struct DeviceBuffer
{
    void* p = nullptr;
    bool vulkan;
    DeviceBuffer(size_t count, bool vk) : vulkan(vk)
    {
        const size_t bytes = count * sizeof(float);
        check(vulkan ? int(vkdnnMalloc(&p, bytes)) : int(cudaMalloc(&p, bytes)), "allocate");
    }
    ~DeviceBuffer()
    {
        if (vulkan) { vkdnnFree(p); }
        else
        {
            cudaFree(p);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void upload(const std::vector<float>& data) const
    {
        const size_t bytes = data.size() * sizeof(float);
        check(vulkan ? int(vkdnnMemcpy(p, data.data(), bytes, vkdnnMemcpyHostToDevice)) : int(cudaMemcpy(p, data.data(), bytes, cudaMemcpyHostToDevice)), "upload");
    }
};
}    //namespace

int main(int argc, char** argv)
{
    if (argc < 3 || argc > 7 || (std::string_view(argv[1]) != "vulkan" && std::string_view(argv[1]) != "cuda")
        || (std::string_view(argv[2]) != "forward" && std::string_view(argv[2]) != "backward"))
    {
        std::puts("Usage: vkdnn_roi_align_bench vulkan|cuda forward|backward [batch=50] [boxes=8] [calls=128] [samples=9]");
        return 1;
    }
    try
    {
        const bool vk = std::string_view(argv[1]) == "vulkan", backward = std::string_view(argv[2]) == "backward";
        const int b = argc > 3 ? positive(argv[3]) : 50, r = argc > 4 ? positive(argv[4]) : 8;
        const int calls = argc > 5 ? positive(argv[5]) : 128, samples = argc > 6 ? positive(argv[6]) : 9;
        const int w = 32, h = 32, c = 50, k = 7;
        const float scale = 0.5f;
        if (int64_t(b) * r * c * k * k > 30'000'000 || int64_t(b) * c * h * w > 30'000'000) { throw std::runtime_error("benchmark allocation budget exceeded"); }
        vkdnnHandle_t handle = nullptr;
        cudaEvent_t start{}, stop{};
        if (vk)
        {
            vkdnnDeviceProp properties{};
            check(vkdnnGetDeviceProperties(&properties, 0), "Vulkan device properties");
            std::printf("device=%s\n", properties.name);
            check(vkdnnSetDevice(0), "Vulkan device");
            check(vkdnnSetExecutionMode(vkdnnExecutionAsynchronous), "Vulkan execution mode");
            check(vkdnnCreate(&handle), "Vulkan handle");
        }
        else
        {
            cudaDeviceProp properties{};
            check(cudaGetDeviceProperties(&properties, 0), "CUDA device properties");
            std::printf("device=%s\n", properties.name);
            check(cudaSetDevice(0), "CUDA device");
            check(cudaEventCreate(&start), "CUDA start event");
            check(cudaEventCreate(&stop), "CUDA stop event");
        }
        const int nf = b * c * h * w, ny = b * r * c * k * k;
        const int srcCount = backward ? ny : nf, dstCount = backward ? nf : ny;
        DeviceBuffer src(srcCount, vk), boxes(4 * b * r, vk), dst(dstCount, vk);
        std::vector<float> values(srcCount), rects(4 * b * r), zero(dstCount, 0);
        for (int i = 0; i < srcCount; ++i) { values[i] = float(i % 29 - 14) / 16; }
        for (int i = 0; i < b * r; ++i)
        {
            float x = float((11 * i) % 32) - 4.25f, y = float((7 * i) % 32) - 4.75f;
            rects[4 * i + 0] = x;
            rects[4 * i + 1] = y;
            rects[4 * i + 2] = x + float(16 + i % 37);
            rects[4 * i + 3] = y + float(16 + i % 41);
        }
        src.upload(values);
        boxes.upload(rects);
        dst.upload(zero);
        auto launch = [&]
        {
            if (vk)
            {
                const vkdnnTensorView f{ b, c, h, w, backward ? nullptr : src.p, backward ? dst.p : nullptr };
                const vkdnnTensorView rois{ b, 1, r, 4, boxes.p, nullptr };
                const vkdnnTensorView y{ b * r, c, k, k, backward ? nullptr : dst.p, backward ? src.p : nullptr };
                check(backward ? vkdnnRoiAlignBackwardEx(handle, f, rois, y, scale) : vkdnnRoiAlignForwardEx(handle, f, rois, y, scale), "Vulkan ROI Align");
            }
            else
            {
                auto function = backward ? cuda_roi_align_bwd : cuda_roi_align;
                check(function(src.p, w, h, c, b, boxes.p, r, dst.p, k, scale), "CCCC CUDA ROI Align");
            }
        };
        for (int i = 0; i < 30; ++i) { launch(); }
        check(vk ? int(vkdnnDeviceSynchronize()) : int(cudaDeviceSynchronize()), "warmup synchronization");
        std::vector<double> times;
        for (int sample = 0; sample < samples; ++sample)
        {
            if (backward) { dst.upload(zero); }
            check(vk ? int(vkdnnDiagnosticWindowBegin()) : int(cudaEventRecord(start, nullptr)), "begin timing");
            for (int i = 0; i < calls; ++i) { launch(); }
            double us = 0;
            if (vk) { check(vkdnnDiagnosticWindowEnd(&us), "Vulkan end timing"); }
            else
            {
                float ms = 0;
                check(cudaEventRecord(stop, nullptr), "CUDA end timing");
                check(cudaEventSynchronize(stop), "CUDA timing synchronization");
                check(cudaEventElapsedTime(&ms, start, stop), "CUDA elapsed time");
                us = double(ms) * 1000;
            }
            times.push_back(us / calls);
            std::printf("sample=%d gpu_us_per_call=%.6f\n", sample, times.back());
        }
        std::sort(times.begin(), times.end());
        const double median = (times[(times.size() - 1) / 2] + times[times.size() / 2]) * 0.5;
        std::printf("backend=%s direction=%s B=%d C=%d H=%d W=%d R=%d K=%d scale=%g calls=%d samples=%d median_gpu_us=%.6f\n",
            argv[1], argv[2], b, c, h, w, r, k, scale, calls, samples, median);
        if (vk) { check(vkdnnDestroy(handle), "destroy Vulkan handle"); }
        else
        {
            check(cudaEventDestroy(start), "destroy CUDA start event");
            check(cudaEventDestroy(stop), "destroy CUDA stop event");
        }
        return 0;
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "ROI Align benchmark: %s\n", e.what());
        return 1;
    }
}
