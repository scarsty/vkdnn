#include "vkdnn/vkdnn.h"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;
using Luid = std::array<unsigned char, 8>;
constexpr float alpha = 1, beta = 0;
constexpr double budget = 1.10;

struct Shape
{
    const char* name;
    int m, n, k, batch;
    bool transA, transB;
    int calls;

    int lda() const { return transA ? k : m; }
    int ldb() const { return transB ? n : k; }
    int ldc() const { return m; }
    long long strideA() const { return static_cast<long long>(m) * k; }
    long long strideB() const { return static_cast<long long>(k) * n; }
    long long strideC() const { return static_cast<long long>(m) * n; }
};

constexpr Shape shapes[] = {
    { "sq256", 256, 256, 256, 1, false, false, 128 },
    { "sq512", 512, 512, 512, 1, false, false, 128 },
    { "sq1024", 1024, 1024, 1024, 1, false, false, 64 },
    { "sq2048", 2048, 2048, 2048, 1, false, false, 16 },
    { "sq4096", 4096, 4096, 4096, 1, false, false, 4 },
    { "nn4096x1024x2048", 4096, 1024, 2048, 1, false, false, 16 },
    { "tn2048x4096x1024", 2048, 4096, 1024, 1, true, false, 16 },
    { "nt2048x1024x4096", 2048, 1024, 4096, 1, false, true, 16 },
    { "nt50x256x256-b50", 50, 256, 256, 50, false, true, 64 },
    { "tn256x256x50-b50", 256, 256, 50, 50, true, false, 64 },
};

struct Options
{
    bool vulkan = true, cuda = true, graph = true, check = true, help = false, fp32 = false;
    int vkDevice = 0, cudaDevice = 0, warmup = 8, samples = 7, calls = 0;
    std::vector<std::string_view> cases;
};

void usage()
{
    std::puts(
        "Usage: bf16_gemm_bench [--backend both|vkdnn|cuda] [--cuda-timing graph|stream]\n"
        "       [--precision bf16|fp32] [--vk-device INDEX] [--cuda-device INDEX] [--case NAME ...]\n"
        "       [--warmup N] [--samples N] [--calls N] [--no-check]\n"
        "Defaults: both, graph, BF16, device 0 on each backend, warmup 8, samples 7, all cases.\n"
        "FP32 uses cuBLAS pedantic math, without TF32 or reduced-precision reduction.\n"
        "gpu_us and wall_us are medians in microseconds per API call (the whole batch for a batched case).\n"
        "vkdnn: first dispatch entry to queue tail; queue gaps may be included.\n"
        "CUDA graph: event nodes bracket a replay, excluding capture/upload and per-call CPU submission.\n"
        "CUDA stream: events bracket live calls and may include CPU submission gaps.\n"
        "wall_us includes submission/replay and completion; it is not the GPU speed ratio.\n"
        "Each window reuses its A/B/C buffers; allocation, transfers and checking are excluded.\n"
        "Cases (default calls per sample):");
    for (const auto& shape : shapes) { std::printf("  %s (%d)\n", shape.name, shape.calls); }
}

int readInt(std::string_view flag, std::string_view value, int minimum, int maximum)
{
    int n = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), n);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || n < minimum || n > maximum)
    {
        throw std::runtime_error("Invalid value for " + std::string(flag) + ": " + std::string(value));
    }
    return n;
}

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        std::string_view flag = argv[i];
        if (flag == "--help") { options.help = true; }
        else if (flag == "--no-check") { options.check = false; }
        else
        {
            if (i + 1 >= argc) { throw std::runtime_error("Missing value for " + std::string(flag)); }
            std::string_view value = argv[++i];
            if (flag == "--backend")
            {
                options.vulkan = value == "both" || value == "vkdnn";
                options.cuda = value == "both" || value == "cuda";
                if (!options.vulkan && !options.cuda) { throw std::runtime_error("Expected --backend both|vkdnn|cuda"); }
            }
            else if (flag == "--cuda-timing")
            {
                if (value != "graph" && value != "stream") { throw std::runtime_error("Expected --cuda-timing graph|stream"); }
                options.graph = value == "graph";
            }
            else if (flag == "--precision")
            {
                if (value != "fp32" && value != "bf16") { throw std::runtime_error("Expected --precision bf16|fp32"); }
                options.fp32 = value == "fp32";
            }
            else if (flag == "--vk-device") { options.vkDevice = readInt(flag, value, 0, 999); }
            else if (flag == "--cuda-device") { options.cudaDevice = readInt(flag, value, 0, 999); }
            else if (flag == "--warmup") { options.warmup = readInt(flag, value, 0, 10000); }
            else if (flag == "--samples") { options.samples = readInt(flag, value, 1, 1000); }
            else if (flag == "--calls") { options.calls = readInt(flag, value, 1, 10000); }
            else if (flag == "--case")
            {
                const auto known = std::any_of(std::begin(shapes), std::end(shapes), [&](const Shape& shape)
                    {
                        return value == shape.name;
                    });
                if (!known) { throw std::runtime_error("Unknown case: " + std::string(value)); }
                options.cases.push_back(value);
            }
            else
            {
                throw std::runtime_error("Unknown option: " + std::string(flag));
            }
        }
    }
    return options;
}

void verifyStatus(int code, const char* api, const char* detail = nullptr)
{
    if (code == 0) { return; }
    std::string message = std::string(api) + " failed (" + std::to_string(code) + ')';
    if (detail) { message += ": " + std::string(detail); }
    throw std::runtime_error(message);
}

void check(vkdnnError_t code, const char* api)
{
    if (code != vkdnnSuccess) { verifyStatus(code, api, vkdnnGetErrorString(code)); }
}
void check(vkblasStatus_t code, const char* api) { verifyStatus(code, api); }
void check(cudaError_t code, const char* api)
{
    if (code != cudaSuccess) { verifyStatus(code, api, cudaGetErrorString(code)); }
}
void check(cublasStatus_t code, const char* api)
{
    if (code != CUBLAS_STATUS_SUCCESS) { verifyStatus(code, api, cublasGetStatusString(code)); }
}
#define BENCH_CHECK(expr) check((expr), #expr)

template <typename T, auto Destroy>
class Resource
{
public:
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    ~Resource() { reset(); }
    T* out() { return &value_; }
    T get() const { return value_; }
    void reset()
    {
        if (value_) { Destroy(value_); }
        value_ = {};
    }

private:
    T value_{};
};

void printLuid(const Luid& luid)
{
    if (luid == Luid{}) { std::printf("unavailable"); }
    else
    {
        for (unsigned char byte : luid) { std::printf("%02x", static_cast<unsigned>(byte)); }
    }
}

struct Sample
{
    double gpuUs;
    double wallUs;
};

double wallUs(Clock::time_point start) { return std::chrono::duration<double, std::micro>(Clock::now() - start).count(); }

class Vulkan
{
public:
    using Buffer = Resource<void*, vkdnnFree>;
    static constexpr const char* name = "vkdnn";
    static constexpr const char* timing = "window";
    Luid luid{};

    explicit Vulkan(int device)
    {
        vkdnnDeviceProp properties{};
        BENCH_CHECK(vkdnnGetDeviceProperties(&properties, device));
        BENCH_CHECK(vkdnnSetDevice(device));
        BENCH_CHECK(vkdnnSetExecutionMode(vkdnnExecutionAsynchronous));
        BENCH_CHECK(vkblasCreate(handle_.out()));
        if (vkdnnGetDeviceLuid(luid.data(), device) != vkdnnSuccess) { luid = {}; }
        std::printf("device backend=%s ordinal=%d name=\"%s\" vendor=0x%x id=0x%x driver=0x%x luid=", name, device,
            properties.name, properties.vendorId, properties.deviceId, properties.driverVersion);
        printLuid(luid);
        std::puts("");
    }

    ~Vulkan()
    {
        handle_.reset();
        vkdnnDeviceReset();
    }

    void allocate(Buffer& buffer, size_t bytes) const { BENCH_CHECK(vkdnnMalloc(buffer.out(), bytes)); }
    void upload(void* dst, const void* src, size_t bytes) const { BENCH_CHECK(vkdnnMemcpy(dst, src, bytes, vkdnnMemcpyHostToDevice)); }
    void download(void* dst, const void* src, size_t bytes) const { BENCH_CHECK(vkdnnMemcpy(dst, src, bytes, vkdnnMemcpyDeviceToHost)); }
    void clear(void* dst, size_t bytes) const { BENCH_CHECK(vkdnnMemset(dst, 0, bytes)); }
    void sync() const { BENCH_CHECK(vkdnnDeviceSynchronize()); }

    void gemm(const Shape& s, const void* a, const void* b, void* c, bool fp32) const
    {
        const auto opA = s.transA ? VKBLAS_OP_T : VKBLAS_OP_N;
        const auto opB = s.transB ? VKBLAS_OP_T : VKBLAS_OP_N;
        if (fp32)
        {
            if (s.batch == 1)
            {
                BENCH_CHECK(vkblasSgemm(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, static_cast<const float*>(a), s.lda(),
                    static_cast<const float*>(b), s.ldb(), &beta, static_cast<float*>(c), s.ldc()));
            }
            else
            {
                BENCH_CHECK(vkblasSgemmStridedBatched(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, static_cast<const float*>(a), s.lda(), s.strideA(),
                    static_cast<const float*>(b), s.ldb(), s.strideB(), &beta, static_cast<float*>(c), s.ldc(), s.strideC(), s.batch));
            }
            return;
        }
        if (s.batch == 1)
        {
            BENCH_CHECK(vkblasGemmEx(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, a, VKDNN_DATA_BFLOAT16, s.lda(),
                b, VKDNN_DATA_BFLOAT16, s.ldb(), &beta, c, VKDNN_DATA_FLOAT, s.ldc(), VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
        }
        else
        {
            BENCH_CHECK(vkblasGemmStridedBatchedEx(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, a, VKDNN_DATA_BFLOAT16, s.lda(), s.strideA(),
                b, VKDNN_DATA_BFLOAT16, s.ldb(), s.strideB(), &beta, c, VKDNN_DATA_FLOAT, s.ldc(), s.strideC(), s.batch,
                VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
        }
    }

    template <typename Work>
    std::vector<Sample> measure(const Options& options, const Work& work) const
    {
        std::vector<Sample> result;
        result.reserve(options.samples);
        for (int i = -1; i < options.samples; ++i)
        {
            double us = 0;
            const auto start = Clock::now();
            BENCH_CHECK(vkdnnDiagnosticWindowBegin());
            work();
            BENCH_CHECK(vkdnnDiagnosticWindowEnd(&us));
            if (i >= 0) { result.push_back({ us, wallUs(start) }); }
        }
        return result;
    }

private:
    Resource<vkblasHandle_t, vkblasDestroy> handle_;
};

class Cuda
{
public:
    using Buffer = Resource<void*, cudaFree>;
    static constexpr const char* name = "cuda";
    static constexpr size_t workspaceBytes = 32 * 1024 * 1024;
    Luid luid{};

    explicit Cuda(int device)
    {
        cudaDeviceProp properties{};
        int runtime = 0, driver = 0, blas = 0;
        BENCH_CHECK(cudaGetDeviceProperties(&properties, device));
        BENCH_CHECK(cudaSetDevice(device));
        BENCH_CHECK(cudaRuntimeGetVersion(&runtime));
        BENCH_CHECK(cudaDriverGetVersion(&driver));
        BENCH_CHECK(cudaStreamCreateWithFlags(stream_.out(), cudaStreamNonBlocking));
        BENCH_CHECK(cublasCreate(handle_.out()));
        BENCH_CHECK(cublasSetStream(handle_.get(), stream_.get()));
        // Keep cuBLAS temporary allocations out of stream capture, with the same workspace in both timing modes.
        allocate(workspace_, workspaceBytes);
        BENCH_CHECK(cublasSetWorkspace(handle_.get(), workspace_.get(), workspaceBytes));
        BENCH_CHECK(cublasSetPointerMode(handle_.get(), CUBLAS_POINTER_MODE_HOST));
        BENCH_CHECK(cublasSetMathMode(handle_.get(), static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
        BENCH_CHECK(cublasGetVersion(handle_.get(), &blas));
        BENCH_CHECK(cudaEventCreate(begin_.out()));
        BENCH_CHECK(cudaEventCreate(end_.out()));
#ifdef _WIN32
        std::memcpy(luid.data(), properties.luid, luid.size());
#endif
        std::printf("device backend=%s ordinal=%d name=\"%s\" cc=%d.%d runtime=%d driver=%d cublas=%d workspace_bytes=%zu luid=", name, device,
            properties.name, properties.major, properties.minor, runtime, driver, blas, workspaceBytes);
        printLuid(luid);
        std::puts("");
    }

    static const char* timing(const Options& options) { return options.graph ? "graph_events" : "stream_events"; }
    void allocate(Buffer& buffer, size_t bytes) const { BENCH_CHECK(cudaMalloc(buffer.out(), bytes)); }
    void upload(void* dst, const void* src, size_t bytes) const
    {
        BENCH_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_.get()));
        sync();
    }
    void download(void* dst, const void* src, size_t bytes) const
    {
        BENCH_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_.get()));
        sync();
    }
    void clear(void* dst, size_t bytes) const { BENCH_CHECK(cudaMemsetAsync(dst, 0, bytes, stream_.get())); }
    void sync() const { BENCH_CHECK(cudaStreamSynchronize(stream_.get())); }

    void gemm(const Shape& s, const void* a, const void* b, void* c, bool fp32) const
    {
        const auto opA = s.transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        const auto opB = s.transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        const auto input = fp32 ? CUDA_R_32F : CUDA_R_16BF;
        const auto compute = fp32 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_32F;
        if (s.batch == 1)
        {
            BENCH_CHECK(cublasGemmEx(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, a, input, s.lda(),
                b, input, s.ldb(), &beta, c, CUDA_R_32F, s.ldc(), compute, CUBLAS_GEMM_DEFAULT));
        }
        else
        {
            BENCH_CHECK(cublasGemmStridedBatchedEx(handle_.get(), opA, opB, s.m, s.n, s.k, &alpha, a, input, s.lda(), s.strideA(),
                b, input, s.ldb(), s.strideB(), &beta, c, CUDA_R_32F, s.ldc(), s.strideC(), s.batch, compute, CUBLAS_GEMM_DEFAULT));
        }
    }

    template <typename Work>
    std::vector<Sample> measure(const Options& options, const Work& work) const
    {
        Resource<cudaGraph_t, cudaGraphDestroy> graph;
        Resource<cudaGraphExec_t, cudaGraphExecDestroy> graphExec;
        if (options.graph)
        {
            BENCH_CHECK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
            try
            {
                // External event nodes write timestamps during each replay, not during capture.
                BENCH_CHECK(cudaEventRecordWithFlags(begin_.get(), stream_.get(), cudaEventRecordExternal));
                work();
                BENCH_CHECK(cudaEventRecordWithFlags(end_.get(), stream_.get(), cudaEventRecordExternal));
            } catch (...)
            {
                cudaStreamEndCapture(stream_.get(), graph.out());
                throw;
            }
            BENCH_CHECK(cudaStreamEndCapture(stream_.get(), graph.out()));
            BENCH_CHECK(cudaGraphInstantiate(graphExec.out(), graph.get(), 0));
            BENCH_CHECK(cudaGraphUpload(graphExec.get(), stream_.get()));
            sync();
        }

        std::vector<Sample> result;
        result.reserve(options.samples);
        for (int i = -1; i < options.samples; ++i)
        {
            const auto start = Clock::now();
            if (graphExec.get()) { BENCH_CHECK(cudaGraphLaunch(graphExec.get(), stream_.get())); }
            else
            {
                BENCH_CHECK(cudaEventRecord(begin_.get(), stream_.get()));
                work();
                BENCH_CHECK(cudaEventRecord(end_.get(), stream_.get()));
            }
            sync();
            const double elapsed = wallUs(start);
            float ms = 0;
            BENCH_CHECK(cudaEventElapsedTime(&ms, begin_.get(), end_.get()));
            if (i >= 0) { result.push_back({ ms * 1000.0, elapsed }); }
        }
        return result;
    }

private:
    Resource<cudaStream_t, cudaStreamDestroy> stream_;
    Buffer workspace_;
    Resource<cublasHandle_t, cublasDestroy> handle_;
    Resource<cudaEvent_t, cudaEventDestroy> begin_, end_;
};

uint32_t next(uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

template <typename T>
std::vector<T> makeInput(size_t size, uint32_t seed)
{
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    std::vector<T> result(size);
    for (auto& value : result)
    {
        const float f = (static_cast<int>(next(seed) >> 8) - 0x800000) * (1.0f / 0x800000);
        if constexpr (std::is_same_v<T, float>) { value = f; }
        else
        {
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            value = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);    // Round to nearest, ties to even.
        }
    }
    return result;
}

float decode(float value) { return value; }

float decode(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <typename T>
void checkResult(const char* backend, const Shape& s, const std::vector<T>& a, const std::vector<T>& b, const std::vector<float>& c)
{
    constexpr int count = 24;
    double maxAbs = 0;
    uint32_t seed = 0x9e3779b9u;
    for (int i = 0; i < count; ++i)
    {
        int row = static_cast<int>(next(seed) % s.m);
        int col = static_cast<int>(next(seed) % s.n);
        int batch = static_cast<int>(next(seed) % s.batch);
        if (i == 0) { row = col = batch = 0; }
        if (i == 1)
        {
            row = s.m - 1;
            col = s.n - 1;
            batch = s.batch - 1;
        }
        const auto* matA = a.data() + batch * s.strideA();
        const auto* matB = b.data() + batch * s.strideB();
        double expected = 0;
        for (int p = 0; p < s.k; ++p)
        {
            const auto ai = s.transA ? p + row * s.lda() : row + p * s.lda();
            const auto bi = s.transB ? col + p * s.ldb() : p + col * s.ldb();
            expected += static_cast<double>(decode(matA[ai])) * decode(matB[bi]);
        }
        const double actual = c[batch * s.strideC() + row + col * s.ldc()];
        const double error = std::abs(expected - actual);
        const double limit = std::is_same_v<T, float> ? 4e-5 * (1 + std::abs(expected)) : 0.002 + 0.0002 * std::abs(expected);
        if (!std::isfinite(actual) || error > limit)
        {
            std::fprintf(stderr, "check failed: case=%s backend=%s batch=%d row=%d col=%d actual=%.9g expected=%.9g\n",
                s.name, backend, batch, row, col, actual, expected);
            throw std::runtime_error("Sampled GEMM result does not match the CPU double reference");
        }
        maxAbs = std::max(maxAbs, error);
    }
    std::printf("check case=%s backend=%s points=%d max_abs_error=%.9g\n", s.name, backend, count, maxAbs);
}

double median(std::vector<double>& values)
{
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2;
}

template <typename Backend, typename T>
double run(const Backend& backend, const char* timing, const Options& options, const Shape& s,
    const std::vector<T>& a, const std::vector<T>& b)
{
    typename Backend::Buffer da, db, dc;
    const auto cSize = static_cast<size_t>(s.strideC()) * s.batch;
    backend.allocate(da, a.size() * sizeof(a[0]));
    backend.allocate(db, b.size() * sizeof(b[0]));
    backend.allocate(dc, cSize * sizeof(float));
    backend.upload(da.get(), a.data(), a.size() * sizeof(a[0]));
    backend.upload(db.get(), b.data(), b.size() * sizeof(b[0]));
    backend.clear(dc.get(), cSize * sizeof(float));

    auto call = [&]()
    {
        backend.gemm(s, da.get(), db.get(), dc.get(), std::is_same_v<T, float>);
    };
    for (int i = 0; i < options.warmup; ++i) { call(); }
    backend.sync();
    const int calls = options.calls ? options.calls : s.calls;
    const auto samples = backend.measure(options, [&]()
        {
            for (int i = 0; i < calls; ++i) { call(); }
        });

    std::vector<double> gpu, wall;
    for (const auto& sample : samples)
    {
        if (!std::isfinite(sample.gpuUs) || sample.gpuUs <= 0)
        {
            throw std::runtime_error(std::string(Backend::name) + " produced an invalid GPU duration; try increasing --calls");
        }
        gpu.push_back(sample.gpuUs / calls);
        wall.push_back(sample.wallUs / calls);
    }
    const double gpuMedian = median(gpu);
    const double wallMedian = median(wall);
    const double tflops = 2.0 * s.m * s.n * s.k * s.batch / (gpuMedian * 1e6);
    if (options.check)
    {
        std::vector<float> c(cSize);
        backend.download(c.data(), dc.get(), cSize * sizeof(float));
        checkResult(Backend::name, s, a, b, c);
    }
    std::printf(
        "result case=%s backend=%s timing=%s m=%d n=%d k=%d batch=%d op=%c%c calls=%d samples=%d "
        "gpu_us=%.6f gpu_min_us=%.6f gpu_max_us=%.6f wall_us=%.6f tflops=%.4f\n",
        s.name, Backend::name, timing, s.m, s.n, s.k, s.batch, s.transA ? 'T' : 'N', s.transB ? 'T' : 'N', calls, options.samples,
        gpuMedian, gpu.front(), gpu.back(), wallMedian, tflops);
    return gpuMedian;
}
}    // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto options = parse(argc, argv);
        if (options.help)
        {
            usage();
            return 0;
        }
        std::optional<Vulkan> vk;
        std::optional<Cuda> cuda;
        if (options.vulkan) { vk.emplace(options.vkDevice); }
        if (options.cuda) { cuda.emplace(options.cudaDevice); }
        if (vk && cuda)
        {
            if (vk->luid == Luid{} || cuda->luid == Luid{}) { std::fputs("Warning: adapter LUID unavailable; verify device identity.\n", stderr); }
            else if (vk->luid != cuda->luid) { throw std::runtime_error("Device LUIDs differ; select the same adapter with --vk-device and --cuda-device"); }
        }
        std::printf("config layout=column_major inputs=%s output=fp32 accum=fp32 cuda_math=%s alpha=%g beta=%g warmup=%d discarded_samples=1 check=%d\n",
            options.fp32 ? "fp32" : "bf16_rne", options.fp32 ? "32f_pedantic" : "32f_no_reduced_reduction", alpha, beta, options.warmup, options.check);
        for (const auto& s : shapes)
        {
            if (!options.cases.empty() && std::find(options.cases.begin(), options.cases.end(), s.name) == options.cases.end()) { continue; }
            double vkUs = 0, cudaUs = 0;
            auto runPrecision = [&](auto element)
            {
                using T = decltype(element);
                const auto a = makeInput<T>(static_cast<size_t>(s.strideA()) * s.batch, 0x12345678u);
                const auto b = makeInput<T>(static_cast<size_t>(s.strideB()) * s.batch, 0x87654321u);
                if (vk) { vkUs = run(*vk, Vulkan::timing, options, s, a, b); }
                if (cuda) { cudaUs = run(*cuda, Cuda::timing(options), options, s, a, b); }
            };
            if (options.fp32) { runPrecision(float{}); }
            else
            {
                runPrecision(uint16_t{});
            }
            if (vk && cuda)
            {
                const double ratio = vkUs / cudaUs;
                std::printf("comparison case=%s vkdnn_us=%.6f cuda_us=%.6f cuda_timing=%s ratio_vk_over_cuda=%.5f single_pair_budget_1.10x=%s\n",
                    s.name, vkUs, cudaUs, Cuda::timing(options), ratio, ratio <= budget ? "PASS" : "FAIL");
            }
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "bf16_gemm_bench: %s\n", e.what());
        return 1;
    }
}
