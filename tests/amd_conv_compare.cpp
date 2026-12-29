#define NOMINMAX
#define VKDNN_WINDOW_TIMING
#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>

#include <cstring>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <limits>
#include <miopen/miopen.h>

namespace
{
void check(int rc, const char* fn)
{
    if (rc)
    {
        throw std::runtime_error(std::string(fn) + " status " + std::to_string(rc));
    }
}
#define VK(f) check(f, #f)

struct Task
{
    int round, id, n, h, c, k, r, stride, pad, groups;
    std::string stage;
    int width, kw, sw, pw, dilation, beta, seed;
};

bool measure(const Task& task, vkdnnHandle_t vh, miopenHandle_t handle, hipStream_t stream, bool abba, void*& workspace, size_t& capacity)
{
    using Clock = std::chrono::steady_clock;
    const auto taskStart = Clock::now();
    const auto& [round, id, N, H, C, K, R, st, pad, g, stage, W, S, sw, pw, dil, accumulate, seed] = task;
    const bool dxStage = stage == "dx", dwStage = stage == "dw";
    const int out = (H + 2 * pad - (R - 1) * dil - 1) / st + 1;
    const int ow = (W + 2 * pw - (S - 1) * dil - 1) / sw + 1;
    int xs = N * C * H * W, ws = K * (C / g) * R * S, ys = N * K * out * ow;
    if (dxStage || dwStage)
    {
        std::swap(xs, ys);
    }
    if (dwStage)
    {
        std::swap(ws, ys);
    }
    constexpr int repeats = 16;
    std::vector<float> x(xs), w(ws), y(ys), ref(ys);
    std::mt19937 gen(seed);
    for (auto* vec : { &x, &w })
    {
        for (float& a : *vec)
        {
            a = (int(gen() % 257) - 128) * 0.0009765625f;
        }
    }
    float one = 1, zero = 0, beta = float(accumulate);
    std::vector<float> initial;
    if (accumulate)
    {
        initial.resize(ys);
        for (float& value : initial)
        {
            value = (int(gen() % 257) - 128) * 0.0009765625f;
        }
    }
    void *a, *b, *d;
    VK(vkMalloc(&a, 4ull * xs));
    VK(vkMalloc(&b, 4ull * ws));
    VK(vkMalloc(&d, 4ull * ys));
    VK(vkMemcpy(a, x.data(), 4ull * xs, vkdnnMemcpyHostToDevice));
    VK(vkMemcpy(b, w.data(), 4ull * ws, vkdnnMemcpyHostToDevice));
    vkdnnTensorDescriptor_t xd, yd;
    vkdnnFilterDescriptor_t fd;
    vkdnnConvolutionDescriptor_t cd;
    VK(vkdnnCreateTensorDescriptor(&xd));
    VK(vkdnnCreateTensorDescriptor(&yd));
    VK(vkdnnCreateFilterDescriptor(&fd));
    VK(vkdnnCreateConvolutionDescriptor(&cd));
    VK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, N, C, H, W));
    VK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, N, K, out, ow));
    VK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, K, C / g, R, S));
    VK(vkdnnSetConvolution2dDescriptor(cd, pad, pw, st, sw, dil, dil, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    VK(vkdnnSetConvolutionGroupCount(cd, g));
    int count = 0;

    vkdnnConvolutionFwdAlgoPerf_t forward{};
    vkdnnConvolutionBwdDataAlgoPerf_t data{};
    vkdnnConvolutionBwdFilterAlgoPerf_t filter{};
    int vkAlgo;
    const auto vkStart = Clock::now();
    if (dwStage)
    {
        VK(vkdnnFindConvolutionBackwardFilterAlgorithmEx(vh, xd, b, yd, a, cd, fd, d, 1, &count, &filter, nullptr, 0));
        if (!count || filter.status)
        {
            throw std::runtime_error("no Vulkan algorithm");
        }
        vkAlgo = int(filter.algo);
    }
    else if (dxStage)
    {
        VK(vkdnnFindConvolutionBackwardDataAlgorithmEx(vh, fd, b, yd, a, cd, xd, d, 1, &count, &data, nullptr, 0));
        if (!count || data.status)
        {
            throw std::runtime_error("no Vulkan algorithm");
        }
        vkAlgo = int(data.algo);
    }
    else
    {
        VK(vkdnnFindConvolutionForwardAlgorithmEx(vh, xd, a, fd, b, cd, yd, d, 1, &count, &forward, nullptr, 0));
        if (!count || forward.status)
        {
            throw std::runtime_error("no Vulkan algorithm");
        }
        vkAlgo = int(forward.algo);
    }
    const auto vkEnd = Clock::now();
    printf("VK_ALGO %d\n", vkAlgo);
    auto vf = [&]
    {
        if (dwStage)
        {
            VK(vkdnnConvolutionBackwardFilter(vh, &one, xd, b, yd, a, cd, filter.algo, nullptr, 0, &beta, fd, d));
        }
        else if (dxStage)
        {
            VK(vkdnnConvolutionBackwardData(vh, &one, fd, b, yd, a, cd, data.algo, nullptr, 0, &beta, xd, d));
        }
        else
        {
            VK(vkdnnConvolutionForward(vh, &one, xd, a, fd, b, cd, forward.algo, nullptr, 0, &beta, yd, d));
        }
    };
    auto vt = [&]
    {
        VK(vkDiagnosticWindowBegin());
        for (int j = 0; j < repeats; j++)
        {
            vf();
        }
        double us = 0;
        const auto status = vkDiagnosticWindowEnd(&us);
        if (status == vkdnnErrorUnknown)
        {
            // Discard the entire failed timing window. Only allow the existing
            // bounded timestamp retry after a successful device synchronization.
            printf("WINDOW_ERROR %d\n", int(status));
            VK(vkDeviceSynchronize());
            return std::numeric_limits<double>::quiet_NaN();
        }
        VK(status);
        return us / double(repeats);
    };
    if (accumulate)
    {
        VK(vkMemcpy(d, initial.data(), 4ull * ys, vkdnnMemcpyHostToDevice));
    }
    else
    {
        VK(vkMemset(d, 0xff, 4ull * ys));
    }
    vf();
    VK(vkDeviceSynchronize());
    VK(vkMemcpy(y.data(), d, 4ull * ys, vkdnnMemcpyDeviceToHost));

    miopenTensorDescriptor_t dx = nullptr, dy = nullptr, dw = nullptr;
    miopenConvolutionDescriptor_t desc = nullptr;
    void *A, *B, *D, *scratch = nullptr;
    hipEvent_t start, end;
    VK(hipMalloc(&A, 4ull * xs));
    VK(hipMalloc(&B, 4ull * ws));
    VK(hipMalloc(&D, 4ull * ys));
    VK(hipMemcpy(A, x.data(), 4ull * xs, hipMemcpyHostToDevice));
    VK(hipMemcpy(B, w.data(), 4ull * ws, hipMemcpyHostToDevice));

    size_t bytes = 0;
    VK(miopenCreateTensorDescriptor(&dx));
    VK(miopenCreateTensorDescriptor(&dy));
    VK(miopenCreateTensorDescriptor(&dw));
    VK(miopenSet4dTensorDescriptor(dx, miopenFloat, N, C, H, W));
    VK(miopenSet4dTensorDescriptor(dy, miopenFloat, N, K, out, ow));
    VK(miopenSet4dTensorDescriptor(dw, miopenFloat, K, C / g, R, S));
    VK(miopenCreateConvolutionDescriptor(&desc));
    VK(miopenInitConvolutionDescriptor(desc, miopenConvolution, pad, pw, st, sw, dil, dil));
    if (g > 1)
    {
        VK(miopenSetConvolutionGroupCount(desc, g));
    }

    if (dwStage)
    {
        VK(miopenConvolutionBackwardWeightsGetWorkSpaceSize(handle, dy, dx, desc, dw, &bytes));
    }
    else if (dxStage)
    {
        VK(miopenConvolutionBackwardDataGetWorkSpaceSize(handle, dy, dw, desc, dx, &bytes));
    }
    else
    {
        VK(miopenConvolutionForwardGetWorkSpaceSize(handle, dw, dx, desc, dy, &bytes));
    }
    printf("workspace %zu\n", bytes);
    if (abba && bytes && bytes <= 512ull * 1024 * 1024)
    {
        if (bytes > capacity)
        {
            if (workspace) { VK(hipFree(workspace)); }
            VK(hipMalloc(&workspace, bytes));
            capacity = bytes;
        }
        scratch = workspace;
    }
    else if (bytes)
    {
        VK(hipMalloc(&scratch, bytes));
    }
    const auto miStart = Clock::now();

    miopenConvAlgoPerf_t perf[8]{};
    count = 0;
    if (dwStage)
    {
        VK(miopenFindConvolutionBackwardWeightsAlgorithm(handle, dy, A, dx, B, desc, dw, D, 8, &count, perf, scratch, bytes, false));
    }
    else if (dxStage)
    {
        VK(miopenFindConvolutionBackwardDataAlgorithm(handle, dy, A, dw, B, desc, dx, D, 8, &count, perf, scratch, bytes, false));
    }
    else
    {
        VK(miopenFindConvolutionForwardAlgorithm(handle, dx, A, dw, B, desc, dy, D, 8, &count, perf, scratch, bytes, false));
    }
    const auto miEnd = Clock::now();
    if (!count)
    {
        throw std::runtime_error("no MIOpen algorithm");
    }

    const int miAlgo = dwStage ? int(perf[0].bwd_weights_algo) : dxStage ? int(perf[0].bwd_data_algo) :
                                                                           int(perf[0].fwd_algo);
    printf("MI_ALGO %d\n", miAlgo);
    // MIOpen 2D convolution accepts beta=0 only. Include the independent
    // accumulation on the same HIP stream inside each measured call.
    void* product = D;
    if (accumulate)
    {
        VK(hipMalloc(&product, 4ull * ys));
        VK(hipMemcpy(D, initial.data(), 4ull * ys, hipMemcpyHostToDevice));
    }
    auto destination = dy;
    if (dwStage)
    {
        destination = dw;
    }
    else if (dxStage)
    {
        destination = dx;
    }
    auto af = [&]
    {
        if (dwStage)
        {
            VK(miopenConvolutionBackwardWeights(handle, &one, dy, A, dx, B, desc, perf[0].bwd_weights_algo, &zero, dw, product, scratch, bytes));
        }
        else if (dxStage)
        {
            VK(miopenConvolutionBackwardData(handle, &one, dy, A, dw, B, desc, perf[0].bwd_data_algo, &zero, dx, product, scratch, bytes));
        }
        else
        {
            VK(miopenConvolutionForward(handle, &one, dx, A, dw, B, desc, perf[0].fwd_algo, &zero, dy, product, scratch, bytes));
        }
        if (accumulate)
        {
            VK(miopenOpTensor(handle, miopenTensorOpAdd, &one, destination, product, &one, destination, D, &zero, destination, D));
        }
    };
    if (!accumulate)
    {
        VK(hipMemset(D, 0xff, 4ull * ys));
    }
    af();
    // Test inputs are integer multiples of 2^-10. These products and their
    // sums fit in the 53-bit significand for the entire convolution suite.
    const int cg = C / g, kg = K / g;
    auto reference = [&](int i)
    {
        double sum = accumulate ? initial[i] : 0.0;
        if (dwStage)
        {
            int s = i % S, r = i / S % R, c = i / (S * R) % cg, k = i / (S * R * cg);
            c += k / kg * cg;
            for (int n = 0; n < N; ++n)
            {
                for (int u = 0; u < out; ++u)
                {
                    int h = u * st + r * dil - pad;
                    if (h < 0 || h >= H) { continue; }
                    for (int v = 0; v < ow; ++v)
                    {
                        int j = v * sw + s * dil - pw;
                        if (j < 0 || j >= W) { continue; }
                        sum += double(x[((n * K + k) * out + u) * ow + v]) * w[((n * C + c) * H + h) * W + j];
                    }
                }
            }
        }
        else if (dxStage)
        {
            int j = i % W, h = i / W % H, c = i / (W * H) % C, n = i / (W * H * C);
            for (int k = c / cg * kg; k < (c / cg + 1) * kg; ++k)
            {
                for (int r = 0; r < R; ++r)
                {
                    for (int s = 0; s < S; ++s)
                    {
                        int u = h + pad - r * dil, v = j + pw - s * dil;
                        if (u < 0 || v < 0 || u % st || v % sw || u / st >= out || v / sw >= ow) { continue; }
                        sum += double(x[((n * K + k) * out + u / st) * ow + v / sw]) * w[((k * cg + c % cg) * R + r) * S + s];
                    }
                }
            }
        }
        else
        {
            int v = i % ow, u = i / ow % out, k = i / (ow * out) % K, n = i / (ow * out * K);
            for (int c = 0; c < cg; ++c)
            {
                for (int r = 0; r < R; ++r)
                {
                    for (int s = 0; s < S; ++s)
                    {
                        int h = u * st - pad + r * dil, j = v * sw - pw + s * dil;
                        if (h < 0 || j < 0 || h >= H || j >= W) { continue; }
                        sum += double(x[((n * C + k / kg * cg + c) * H + h) * W + j]) * w[((k * cg + c) * R + r) * S + s];
                    }
                }
            }
        }
        return float(sum);
    };
    auto verify = [&]()
    {
        VK(hipDeviceSynchronize());
        VK(hipMemcpy(ref.data(), D, 4ull * ys, hipMemcpyDeviceToHost));
        size_t bad = 0;
        float err = 0;
        size_t differences = 0, miBad = 0;
        float vendorDifference = 0, miError = 0;
        for (int i = 0; i < ys; i++)
        {
            if (std::isfinite(y[i]) && y[i] == ref[i]) { continue; }
            ++differences;
            if (!std::isfinite(y[i]) || !std::isfinite(ref[i]))
            {
                ++bad;
                err = std::numeric_limits<float>::infinity();
                continue;
            }
            vendorDifference = std::max(vendorDifference, std::abs(y[i] - ref[i]));
            const float expected = reference(i);
            if (ref[i] != expected)
            {
                ++miBad;
                miError = std::max(miError, std::abs(ref[i] - expected));
            }
            if (y[i] != expected)
            {
                ++bad;
                err = std::max(err, std::abs(y[i] - expected));
            }
        }
        if (differences)
        {
            printf("REFERENCE differences=%zu max_difference=%.9g mi_bad=%zu mi_error=%.9g vk_bad=%zu vk_error=%.9g\n",
                differences, vendorDifference, miBad, miError, bad, err);
        }
        printf("CHECK %zu %d %.9g\n", bad, ys, err);
        return bad == 0;
    };
    const bool before = verify();
    VK(hipEventCreate(&start));
    VK(hipEventCreate(&end));
    auto at = [&]
    {
        float ms;
        VK(hipEventRecord(start, stream));
        // On Windows HIP can defer the start marker past part of a multi-kernel
        // MIOpen call. Complete it before submitting the timed window.
        VK(hipEventSynchronize(start));
        for (int j = 0; j < repeats; j++)
        {
            af();
        }
        VK(hipEventRecord(end, stream));
        VK(hipEventSynchronize(end));
        VK(hipEventElapsedTime(&ms, start, end));
        return ms * 1000. / repeats;
    };
    unsigned retries = 0;
    auto validSample = [&](int backend)
    {
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            double us = backend ? at() : vt();
            if (std::isfinite(us) && us > 0)
            {
                return us;
            }
            ++retries;
        }
        throw std::runtime_error("repeated invalid GPU timestamps");
    };
    const auto warmStart = Clock::now();
    if (abba)
    {
        vf();
        af();
        VK(vkDeviceSynchronize());
        VK(hipStreamSynchronize(stream));
    }
    else
    {
        do
        {
            validSample(0);
            validSample(1);
        } while (std::chrono::duration<double>(Clock::now() - warmStart).count() < 0.6);
    }
    const auto timingStart = Clock::now();
    if (abba)
    {
        // As in suite/bench.py, finish all five windows of one leg before switching.
        double legs[4][5];
        for (int leg = 0; leg < 4; ++leg)
        {
            for (double& sample : legs[leg]) { sample = validSample(leg == 1 || leg == 2); }
        }
        for (int i = 0; i < 5; ++i)
        {
            printf("ABBA %d %.17g %.17g %.17g %.17g\n", i, legs[0][i], legs[1][i], legs[2][i], legs[3][i]);
        }
    }
    else
    {
        // Fifteen adjacent pairs of each order, balanced within each round.
        for (int group = 0; group < 15; ++group)
        {
            const int first = (round + group + 1) % 2;
            double values[4];
            int i = 0;
            for (int h : { first, 1 - first, 1 - first, first })
            {
                values[i++] = validSample(h);
            }
            printf("WINDOW %d %.17g %.17g %.17g %.17g\n", first, values[0], values[1], values[2], values[3]);
        }
    }
    const auto timingEnd = Clock::now();
    printf("RETRIES %u\n", retries);
    // Window retries can differ between backends. Recheck a single
    // accumulation from identical input rather than a long running sum.
    if (accumulate)
    {
        VK(vkMemcpy(d, initial.data(), 4ull * ys, vkdnnMemcpyHostToDevice));
        VK(hipMemcpy(D, initial.data(), 4ull * ys, hipMemcpyHostToDevice));
        vf();
        af();
        VK(vkDeviceSynchronize());
    }
    VK(vkMemcpy(y.data(), d, 4ull * ys, vkdnnMemcpyDeviceToHost));
    const bool after = verify();
    if (accumulate) { VK(hipFree(product)); }
    VK(hipEventDestroy(start));
    VK(hipEventDestroy(end));
    VK(hipFree(A));
    VK(hipFree(B));
    VK(hipFree(D));
    if (scratch && scratch != workspace)
    {
        VK(hipFree(scratch));
    }
    VK(miopenDestroyTensorDescriptor(dx));
    VK(miopenDestroyTensorDescriptor(dy));
    VK(miopenDestroyTensorDescriptor(dw));
    VK(miopenDestroyConvolutionDescriptor(desc));
    VK(vkdnnDestroyTensorDescriptor(xd));
    VK(vkdnnDestroyTensorDescriptor(yd));
    VK(vkdnnDestroyFilterDescriptor(fd));
    VK(vkdnnDestroyConvolutionDescriptor(cd));
    VK(vkFree(a));
    VK(vkFree(b));
    VK(vkFree(d));

    auto ms = [](auto span)
    {
        return std::chrono::duration<double, std::milli>(span).count();
    };
    printf("WALL_MS %.6f %.6f %.6f %.6f %.6f\n", ms(vkEnd - vkStart), ms(miEnd - miStart), ms(timingStart - warmStart), ms(timingEnd - timingStart), ms(Clock::now() - taskStart));
    return before && after;
}
}    //namespace
int main(int argc, char** argv)
try
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    size_t count = 0;
    if (!(std::cin >> count) || count < 2)
    {
        throw std::runtime_error("expected a batch");
    }
    vkdnnDeviceProp prop{};
    VK(vkGetDeviceProperties(&prop, 0));
    if (prop.vendorId != 0x1002)
    {
        throw std::runtime_error("expected AMD Vulkan device");
    }
    VK(vkSetDevice(0));
    VK(vkSetExecutionMode(vkdnnExecutionAsynchronous));
    vkdnnHandle_t vh{};
    const bool abba = argc == 2 && std::strcmp(argv[1], "--abba") == 0;
    if (argc != 1 && !abba) { throw std::runtime_error("expected --abba or no arguments"); }
    VK(vkdnnCreate(&vh));
    if (abba) { VK(vkdnnSetConvolutionFindFast(vh, 1)); }
    void* workspace = nullptr;
    size_t capacity = 0;
    VK(hipSetDevice(0));
    char name[256]{}, luid[8]{}, hipLuid[8]{};
    unsigned mask = 0;
    VK(hipDeviceGetName(name, sizeof(name), 0));
    const bool haveLuid = vkGetDeviceLuid(luid, 0) == vkdnnSuccess && hipDeviceGetLuid(hipLuid, &mask, 0) == hipSuccess;
    if (haveLuid ? std::memcmp(luid, hipLuid, 8) != 0 : std::strcmp(prop.name, name) != 0)
    {
        throw std::runtime_error("adapter mismatch");
    }
    printf("DEVICE %s / %s match=%s\n", prop.name, name, haveLuid ? "LUID" : "name");
    size_t major = 0, minor = 0, patch = 0;
    int version = 0;
    VK(miopenGetVersion(&major, &minor, &patch));
    VK(hipRuntimeGetVersion(&version));
    printf("MIOpen %zu.%zu.%zu HIP %d\n", major, minor, patch, version);
    if (major != 3 || minor != 6 || patch != 1 || version != 71626385)
    {
        throw std::runtime_error("unexpected ROCm stack");
    }
    miopenHandle_t handle{};
    hipStream_t stream{};
    VK(miopenCreate(&handle));
    VK(miopenGetStream(handle, &stream));
    printf("START %lu %zu\n", GetCurrentProcessId(), count);
    for (size_t i = 0; i < count; ++i)
    {
        Task t{};
        if (!(std::cin >> t.round >> t.id >> t.stage >> t.n >> t.h >> t.c >> t.k >> t.r >> t.stride >> t.pad >> t.groups))
        {
            throw std::runtime_error("incomplete task");
        }
        std::string tail;
        std::getline(std::cin, tail);
        std::istringstream extra(tail);
        const bool extended = !tail.empty();
        if (extended)
        {
            if (!(extra >> t.width >> t.kw >> t.sw >> t.pw >> t.dilation >> t.beta >> t.seed))
            {
                throw std::runtime_error("incomplete geometry");
            }
        }
        else
        {
            t.width = t.h;
            t.kw = t.r;
            t.sw = t.stride;
            t.pw = t.pad;
            t.dilation = 1;
            t.seed = t.id;
        }
        printf("TASK %zu %d %d %s", i + 1, t.round, t.id, t.stage.c_str());
        if (extended) { printf(" %d %d", t.beta, t.seed); }
        printf("\n");
        bool ok = measure(t, vh, handle, stream, abba, workspace, capacity);
        printf("RESULT %zu %d\n", i + 1, int(ok));
    }
    if (workspace) { VK(hipFree(workspace)); }
    VK(miopenDestroy(handle));
    VK(vkdnnDestroy(vh));
    VK(vkDeviceReset());
    printf("COMPLETE %lu %zu\n", GetCurrentProcessId(), count);
    return 0;
} catch (const std::exception& e)
{
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
