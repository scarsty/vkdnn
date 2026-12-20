#define NOMINMAX
#define VKDNN_WINDOW_TIMING
#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>
using P = void*;
void check(int rc, const char* fn)
{
    if (rc)
    {
        throw std::runtime_error(std::string(fn) + " status " + std::to_string(rc));
    }
}
#define VK(f) check(f, #f)
HMODULE load(const char* name)
{
    auto h = LoadLibraryA(name);
    if (!h)
    {
        throw std::runtime_error(std::string(name) + " load " + std::to_string(GetLastError()));
    }
    return h;
}
template <class... T>
void api(HMODULE lib, const char* name, T... x)
{
    auto f = GetProcAddress(lib, name);
    if (!f)
    {
        throw std::runtime_error(std::string("missing ") + name);
    }
    check(reinterpret_cast<int (*)(T...)>(f)(x...), name);
}
#include <fstream>
#include <sstream>
vkdnnHandle_t vh;
HMODULE hip, lib;
P handle = nullptr, stream = nullptr;

extern "C" __declspec(dllimport) uint64_t vkDiagnosticForcePhaseForward(int);
template <class Run>
double hostTime(Run run)
{
    auto t = std::chrono::steady_clock::now();
    run();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 16.;
}
double median(std::vector<double> times)
{
    std::sort(times.begin(), times.end());
    return (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2;
}
#ifdef PHASE_NCNN
#include <command.h>
#include <cstring>
#include <gpu.h>
#include <layer.h>
#include <memory>
#endif
struct Task
{
    std::string id, stage, n, h, c, k, r, stride, pad, groups;
};
int runForward(const Task& task)
try
{
    const int id = std::stoi(task.id), N = std::stoi(task.n), H = std::stoi(task.h), C = std::stoi(task.c), K = std::stoi(task.k);
    const int R = std::stoi(task.r), st = std::stoi(task.stride), pad = std::stoi(task.pad), g = std::stoi(task.groups);
    if (task.stage != "fwd" || g != 1 || R != 3 || st != 2 || pad != 1 || N <= 0 || H <= 0 || C <= 0 || K <= 0)
    {
        throw std::runtime_error("unsupported geometry");
    }
    const int out = H / 2 + H % 2;
    if (H > INT_MAX / N / C / H || K > INT_MAX / C / 9 || out > INT_MAX / N / K / out)
    {
        throw std::runtime_error("tensor too large");
    }
    int xs = N * C * H * H, ws = K * (C / g) * R * R, ys = N * K * out * out;
    printf("ID %d input %d output %d\n", id, xs, ys);
    std::vector<float> x(xs), w(ws), y(ys), ref(ys);
    std::mt19937 gen(id);
    for (auto* vec : { &x, &w })
    {
        for (float& a : *vec)
        {
            a = (int(gen() % 257) - 128) * 0.0009765625f;
        }
    }
    float one = 1, zero = 0;
    P a, b, d;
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
    VK(vkdnnSetTensor4dDescriptor(xd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, N, C, H, H));
    VK(vkdnnSetTensor4dDescriptor(yd, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, N, K, out, out));
    VK(vkdnnSetFilter4dDescriptor(fd, VKDNN_DATA_FLOAT, VKDNN_TENSOR_NCHW, K, C / g, R, R));
    VK(vkdnnSetConvolution2dDescriptor(cd, pad, pad, st, st, 1, 1, VKDNN_CROSS_CORRELATION, VKDNN_DATA_FLOAT));
    VK(vkdnnSetConvolutionGroupCount(cd, g));
    int count = 0;
    vkdnnConvolutionFwdAlgoPerf_t vp{};
    VK(vkdnnFindConvolutionForwardAlgorithmEx(vh, xd, a, fd, b, cd, yd, d, 1, &count, &vp, nullptr, 0));
    if (!count || vp.status)
    {
        throw std::runtime_error("no Vulkan algorithm");
    }
    printf("vk algo %d\n", int(vp.algo));
    auto vf = [&]
    {
        VK(vkdnnConvolutionForward(vh, &one, xd, a, fd, b, cd, vp.algo, nullptr, 0, &zero, yd, d));
    };
    auto vt = [&]
    {
        VK(vkDiagnosticWindowBegin());
        for (int j = 0; j < 16; j++)
        {
            vf();
        }
        double us = 0;
        VK(vkDiagnosticWindowEnd(&us));
        return us / 16.;
    };
    vf();
    VK(vkDeviceSynchronize());
    VK(vkMemcpy(y.data(), d, 4ull * ys, vkdnnMemcpyDeviceToHost));
    printf("vk warm %.4f us\n", vt());
    P dx = nullptr, dy = nullptr, desc = nullptr, A, B, D, start, end;
    api(hip, "hipMalloc", &A, 4ull * xs);
    api(hip, "hipMalloc", &B, 4ull * ws);
    api(hip, "hipMalloc", &D, 4ull * ys);
    api(hip, "hipMemcpy", A, x.data(), 4ull * xs, 1);
    api(hip, "hipMemcpy", B, w.data(), 4ull * ws, 1);

    P dw = nullptr, scratch = nullptr;
    size_t bytes = 0;
    api(lib, "miopenCreateTensorDescriptor", &dx);
    api(lib, "miopenCreateTensorDescriptor", &dy);
    api(lib, "miopenCreateTensorDescriptor", &dw);
    api(lib, "miopenSet4dTensorDescriptor", dx, 1, N, C, H, H);
    api(lib, "miopenSet4dTensorDescriptor", dy, 1, N, K, out, out);
    api(lib, "miopenSet4dTensorDescriptor", dw, 1, K, C / g, R, R);
    api(lib, "miopenCreateConvolutionDescriptor", &desc);
    api(lib, "miopenInitConvolutionDescriptor", desc, 0, pad, pad, st, st, 1, 1);
    if (g > 1)
    {
        api(lib, "miopenSetConvolutionGroupCount", desc, g);
    }
    api(lib, "miopenConvolutionForwardGetWorkSpaceSize", handle, dw, dx, desc, dy, &bytes);
    printf("workspace %zu\n", bytes);
    if (bytes)
    {
        api(hip, "hipMalloc", &scratch, bytes);
    }
    struct Perf
    {
        int algo;
        float time;
        size_t mem;
    } perf[8]{};
    count = 0;
    api(lib, "miopenFindConvolutionForwardAlgorithm", handle, dx, A, dw, B, desc, dy, D, 8, &count, perf, scratch, bytes, false);
    if (!count)
    {
        throw std::runtime_error("no MIOpen algorithm");
    }
    printf("miopen algo %d of %d\n", perf[0].algo, count);
    auto af = [&]
    {
        api(lib, "miopenConvolutionForward", handle, &one, dx, A, dw, B, desc, perf[0].algo, &zero, dy, D, scratch, bytes);
    };
    af();
    api(hip, "hipDeviceSynchronize");
    api(hip, "hipMemcpy", ref.data(), D, 4ull * ys, 2);
    size_t bad = 0;
    float err = 0;
    for (int i = 0; i < ys; i++)
    {
        float e = std::abs(y[i] - ref[i]);
        if (!std::isfinite(e) || e != 0)
        {
            bad++;
        }
        err = std::max(err, e);
    }
    printf("check %zu/%d maxerr %g\n", bad, ys, err);
    api(hip, "hipEventCreate", &start);
    api(hip, "hipEventCreate", &end);
    auto at = [&]
    {
        float ms;
        api(hip, "hipEventRecord", start, stream);
        for (int j = 0; j < 16; j++)
        {
            af();
        }
        api(hip, "hipEventRecord", end, stream);
        api(hip, "hipEventSynchronize", end);
        api(hip, "hipEventElapsedTime", &ms, start, end);
        return ms * 1000. / 16;
    };

    if (bad || err != 0)
    {
        throw std::runtime_error("default mismatch");
    }
    auto phase = [&](auto run, uint64_t expected)
    {
        vkDiagnosticForcePhaseForward(1);
        double us = run();
        if (vkDiagnosticForcePhaseForward(0) != expected)
        {
            throw std::runtime_error("wrong phase dispatch count");
        }
        return us;
    };
    VK(vkMemset(d, 0xff, 4ull * ys));
    phase([&]
        {
            vf();
            VK(vkDeviceSynchronize());
            return 0.;
        },
        1);
    VK(vkMemcpy(y.data(), d, 4ull * ys, vkdnnMemcpyDeviceToHost));
    for (int i = 0; i < ys; ++i)
    {
        if (!std::isfinite(y[i]) || y[i] != ref[i])
        {
            throw std::runtime_error("phase mismatch " + std::to_string(i) + " got " + std::to_string(y[i]) + " expected " + std::to_string(ref[i]));
        }
    }
    printf("phase dispatch confirmed check %d maxerr 0\n", ys);
    auto vhTime = [&]
    {
        return hostTime([&]
            {
                for (int j = 0; j < 16; j++)
                {
                    vf();
                }
                VK(vkDeviceSynchronize());
            });
    };
    auto mhTime = [&]
    {
        return hostTime([&]
            {
                for (int j = 0; j < 16; j++)
                {
                    af();
                }
                api(hip, "hipStreamSynchronize", stream);
            });
    };
#ifdef PHASE_NCNN
    const auto* dev = ncnn::get_gpu_device();
    if (!dev || dev->info.vendor_id() != 0x1002)
    {
        throw std::runtime_error("ncnn device");
    }
    printf("ncnn Vulkan %s batch as %d images per command buffer\n", dev->info.device_name(), N);
    ncnn::VkBlobAllocator blobs(dev);
    ncnn::VkStagingAllocator staging(dev);
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    opt.use_packing_layout = false;
    opt.blob_vkallocator = opt.workspace_vkallocator = &blobs;
    opt.staging_vkallocator = &staging;
    std::unique_ptr<ncnn::Layer> conv(ncnn::create_layer_vulkan("Convolution"));
    if (!conv)
    {
        throw std::runtime_error("no Vulkan convolution");
    }
    conv->vkdev = dev;
    ncnn::ParamDict pd;
    pd.set(0, K);
    pd.set(1, R);
    pd.set(3, st);
    pd.set(4, pad);
    pd.set(6, ws);
    VK(conv->load_param(pd));
    if (!conv->support_vulkan)
    {
        throw std::runtime_error("unsupported Vulkan convolution");
    }
    ncnn::Mat weights(ws, w.data());
    VK(conv->load_model(ncnn::ModelBinFromMatArray(&weights)));
    VK(conv->create_pipeline(opt));
    ncnn::VkTransfer transfer(dev);
    VK(conv->upload_model(transfer, opt));
    VK(transfer.submit_and_wait());
    std::vector<ncnn::VkMat> ins(N), outs(N);
    ncnn::VkCompute upload(dev);
    std::vector<ncnn::Mat> cpu(N);
    for (int n = 0; n < N; n++)
    {
        cpu[n].create(H, H, C);
        for (int c = 0; c < C; c++)
        {
            std::memcpy(cpu[n].channel(c).data, x.data() + (n * C + c) * H * H, H * H * 4);
        }
        upload.record_upload(cpu[n], ins[n], opt);
    }
    VK(upload.submit_and_wait());
    auto forward = [&](ncnn::VkCompute& cmd)
    {
        for (int n = 0; n < N; n++)
        {
            VK(conv->forward(ins[n], outs[n], cmd, opt));
        }
    };
    ncnn::VkCompute first(dev);
    forward(first);
    std::vector<ncnn::Mat> result(N);
    for (int n = 0; n < N; n++)
    {
        first.record_download(outs[n], result[n], opt);
    }
    VK(first.submit_and_wait());
    float ne = 0;
    for (int n = 0; n < N; n++)
    {
        if (result[n].w != out || result[n].h != out || result[n].c != K || result[n].elemsize != 4)
        {
            throw std::runtime_error("ncnn shape");
        }
        for (int k = 0; k < K; k++)
        {
            for (int j = 0; j < out * out; j++)
            {
                float e = std::abs(result[n].channel(k)[j] - ref[(n * K + k) * out * out + j]);
                if (!std::isfinite(e))
                {
                    throw std::runtime_error("ncnn nonfinite");
                }
                ne = std::max(ne, e);
            }
        }
    }
    printf("ncnn check maxerr %g\n", ne);
    if (ne != 0)
    {
        throw std::runtime_error("ncnn mismatch");
    }
    auto nt = [&]
    {
        return hostTime([&]
            {
                ncnn::VkCompute cmd(dev);
                for (int j = 0; j < 16; j++)
                {
                    forward(cmd);
                }
                VK(cmd.submit_and_wait());
            });
    };
#endif
    std::vector<double> times[7];
    auto measure = [&](int which)
    {
        switch (which)
        {
        case 0: return vt();
        case 1: return phase(vt, 16);
        case 2: return at();
        case 3: return vhTime();
        case 4: return phase(vhTime, 16);
        case 5: return mhTime();
#ifdef PHASE_NCNN
        case 6: return nt();
#endif
        default: throw std::runtime_error("bad index");
        }
    };
#ifdef PHASE_NCNN
    constexpr int variants = 7;
#else
    constexpr int variants = 6;
#endif
    auto begin = std::chrono::steady_clock::now();
    do
    {
        for (int i = 0; i < variants; i++)
        {
            measure(i);
        }
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() < 0.6);
    for (int rep = 0; rep < 30; rep++)
    {
        for (int i = 0; i < variants; i++)
        {
            int v = rep % 2 ? variants - i - 1 : i;
            double us = measure(v);
            times[v].push_back(us);
            printf("sample %d %d %d %.5f\n", id, rep, v, us);
        }
    }
    printf("gpu_ratio %d phase_over_miopen %.5f phase_over_default %.5f\n", id, median(times[1]) / median(times[2]), median(times[1]) / median(times[0]));
    printf("summary %d gpu_default_phase_miopen host_default_phase_miopen", id);
#ifdef PHASE_NCNN
    printf("_ncnn");
    VK(conv->destroy_pipeline(opt));
#endif
    for (int i = 0; i < variants; i++)
    {
        printf(" %.4f", median(times[i]));
    }
    puts("");
    api(hip, "hipEventDestroy", start);
    api(hip, "hipEventDestroy", end);
    api(hip, "hipFree", A);
    api(hip, "hipFree", B);
    api(hip, "hipFree", D);
    if (scratch)
    {
        api(hip, "hipFree", scratch);
    }
    api(lib, "miopenDestroyTensorDescriptor", dx);
    api(lib, "miopenDestroyTensorDescriptor", dy);
    api(lib, "miopenDestroyTensorDescriptor", dw);
    api(lib, "miopenDestroyConvolutionDescriptor", desc);
    VK(vkdnnDestroyTensorDescriptor(xd));
    VK(vkdnnDestroyTensorDescriptor(yd));
    VK(vkdnnDestroyFilterDescriptor(fd));
    VK(vkdnnDestroyConvolutionDescriptor(cd));
    VK(vkFree(a));
    VK(vkFree(b));
    VK(vkFree(d));
    return (bad || err != 0) ? 2 : 0;
} catch (std::exception& e)
{
    printf("FAIL %s\n", e.what());
    return 1;
}

int main(int argc, char** argv)
try
{
    if (argc != 2)
    {
        return 4;
    }
    std::ifstream file(argv[1]);
    std::string line;
    std::getline(file, line);
    std::vector<Task> tasks;
    while (std::getline(file, line))
    {
        std::stringstream ss(line);
        std::vector<std::string> f;
        std::string v;
        while (std::getline(ss, v, ','))
        {
            if (v.size() >= 2 && v.front() == '"' && v.back() == '"')
            {
                v = v.substr(1, v.size() - 2);
            }
            f.push_back(v);
        }
        if (f.size() < 11)
        {
            throw std::runtime_error("invalid csv row");
        }
        if (f[1] == "fwd")
        {
            tasks.push_back({ f[0], f[1], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10] });
        }
    }

    if (tasks.size() < 2 || std::all_of(tasks.begin(), tasks.end(), [&](const Task& t)
            {
                const auto& first = tasks.front();
                return t.n == first.n && t.h == first.h && t.c == first.c && t.k == first.k;
            }))
    {
        return 4;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    vkdnnDeviceProp prop{};
    VK(vkGetDeviceProperties(&prop, 0));
    printf("Device %s\n", prop.name);
    if (prop.vendorId != 0x1002)
    {
        return 3;
    }
#ifdef PHASE_NCNN
    VK(ncnn::create_gpu_instance());
    if (!ncnn::get_gpu_device() || std::string(ncnn::get_gpu_device()->info.device_name()) != prop.name)
    {
        throw std::runtime_error("ncnn GPU mismatch");
    }
#endif
    VK(vkSetDevice(0));
    VK(vkSetExecutionMode(vkdnnExecutionAsynchronous));
    VK(vkdnnCreate(&vh));
    hip = load("amdhip64_7.dll");
    lib = load("MIOpen.dll");
    char module[MAX_PATH]{};
    for (auto dll : { hip, lib })
    {
        if (!GetModuleFileNameA(dll, module, MAX_PATH))
        {
            throw std::runtime_error("DLL path");
        }
        puts(module);
    }
    api(hip, "hipSetDevice", 0);

    size_t major = 0, minor = 0, patch = 0;
    api(lib, "miopenGetVersion", &major, &minor, &patch);
    int hipVersion = 0;
    api(hip, "hipRuntimeGetVersion", &hipVersion);
    printf("MIOpen %zu.%zu.%zu HIP %d\n", major, minor, patch, hipVersion);
    if (major != 3 || minor != 6 || patch != 1 || hipVersion != 71626385)
    {
        throw std::runtime_error("wrong ROCm/MIOpen version");
    }
    api(lib, "miopenCreate", &handle);
    api(lib, "miopenGetStream", handle, &stream);
    std::printf("BATCH_START tasks=%zu\n", tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i)
    {
        const auto& t = tasks[i];
        printf("shape %s %s N=%s H=%s C=%s K=%s\n", t.stage.c_str(), t.id.c_str(), t.n.c_str(), t.h.c_str(), t.c.c_str(), t.k.c_str());
        const int rc = runForward(t);
        std::printf("BATCH_RESULT index=%zu stage=%s id=%s exit=%d\n", i + 1, t.stage.c_str(), t.id.c_str(), rc);
        if (rc != 0)
        {
            return rc;
        }
    }
#ifdef PHASE_NCNN
    ncnn::destroy_gpu_instance();
    puts("ncnn released");
#endif
    api(lib, "miopenDestroy", handle);
    VK(vkdnnDestroy(vh));
    VK(vkDeviceReset());
    std::printf("BATCH_COMPLETE tasks=%zu\n", tasks.size());
    return 0;
} catch (std::exception& e)
{
    printf("FAIL %s\n", e.what());
    return 1;
}
