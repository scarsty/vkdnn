#include "vkdnn/vkdnn.h"

#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef VKDNN_BENCH_CCCC
extern "C" void cuda_set_current_stream(void* stream);
extern "C" int cuda_leaky_relu(int type, void* x, void* y, unsigned int size, float slope, float alpha, float beta);
extern "C" int cuda_leaky_relu_bwd(int type, void* x, void* dx, void* y, void* dy, unsigned int size, float slope, float alpha, float beta);
extern "C" int cuda_layer_norm(int type, void* x, void* y, void* scale, void* bias,
    void* mean, void* inv, unsigned outer, unsigned inner, float epsilon);
extern "C" int cuda_layer_norm_bwd(int type, void* x, void* dy, void* dx, void* scale,
    void* mean, void* inv, void* dscale, void* dbias, unsigned outer, unsigned inner);
extern "C" int cuda_group_norm_affine(int type, const void* normalized, void* y, const void* scale,
    const void* bias, int outer, int inner, int groups, int channels, int spatial);
extern "C" int cuda_group_norm_affine_bwd(int type, const void* normalized, const void* dy, void* dx,
    const void* scale, void* dscale, void* dbias, int outer, int inner, int groups, int channels, int spatial);
extern "C" int cuda_convert(const void*, int, void*, int, unsigned, float);
extern "C" int cuda_cross_entropy(int, void*, void*, void*, unsigned, float, float);
extern "C" int cuda_cross_entropy2(int, void*, void*, void*, unsigned, float, float);
extern "C" int cuda_l1_bwd(int, const void*, const void*, void*, unsigned, float, float);
extern "C" int cuda_kl_lv_bwd(int, const void*, void*, unsigned, float, float);
extern "C" int cuda_ada_delta_update(int, void*, void*, void*, void*, unsigned, float, float);
extern "C" int cuda_rms_prop_update(int, void*, void*, void*, unsigned, float, float);
extern "C" int cuda_reparam(int, const void*, const void*, const void*, void*, unsigned);
extern "C" int cuda_reparam_bwd(int, const void*, const void*, const void*, void*, void*, unsigned, float, float);
#endif

namespace
{
using Clock = std::chrono::steady_clock;
using Luid = std::array<unsigned char, 8>;
constexpr float one = 1, zero = 0, probability = 0.25f;
constexpr double epsilon = 1e-5, runningFactor = 0.1;
constexpr unsigned lrnWidth = 5;
constexpr double lrnAlpha = 1e-4, lrnBeta = 0.75, lrnK = 2;
constexpr double eluCoef = 1.6732632423543772, clippedReluCoef = 6, leakyReluCoef = 0.02;
constexpr unsigned long long seed = 0x76543210fedcba98ULL;

struct Shape
{
    std::string_view name;
    int n, c, h, w, calls;
    size_t elements() const { return size_t(n) * c * h * w; }
};
constexpr Shape shapes[] = {
    { "b8-c50-h16", 8, 50, 16, 16, 128 },
    { "b50-c50-h16", 50, 50, 16, 16, 64 },
    { "b50-c50-h32", 50, 50, 32, 32, 32 },
    { "b50-c50-h64", 50, 50, 64, 64, 16 },
};

enum class Op
{
    BatchTraining,
    BatchInference,
    BatchBackward,
    GroupForward,
    GroupBackward,
    LrnForward,
    LrnBackward,
    DropoutForward,
    DropoutBackward,
    DropoutPair,
    EluForward,
    EluBackward,
    ClippedReluForward,
    ClippedReluBackward,
    LeakyReluForward,
    LeakyReluBackward,
    L1Backward,
    KlBackward,
    AdaDelta,
    RmsProp,
    ReparamForward,
    ReparamBackward,
    CrossEntropy,
    BinaryCrossEntropy,
    ConvertToBf16,
    ConvertFromHalf,
    ConvertFromBf16,
    ConvertHalfToBf16,
    ConvertBf16ToHalf
};
struct Case
{
    std::string_view name;
    Op op;
    bool custom = false;
};
constexpr Case cases[] = {
    { "bn-training", Op::BatchTraining },
    { "bn-inference", Op::BatchInference },
    { "bn-backward", Op::BatchBackward },
    { "lrn-forward", Op::LrnForward },
    { "lrn-backward", Op::LrnBackward },
    { "dropout-forward", Op::DropoutForward },
    { "dropout-backward", Op::DropoutBackward },
    { "dropout-pair", Op::DropoutPair },
    { "elu-forward", Op::EluForward },
    { "elu-backward", Op::EluBackward },
    { "clipped-relu-forward", Op::ClippedReluForward },
    { "clipped-relu-backward", Op::ClippedReluBackward },
#ifdef VKDNN_BENCH_CCCC
    { "l1-backward", Op::L1Backward, true },
    { "kl-lv-backward", Op::KlBackward, true },
    { "adadelta", Op::AdaDelta, true },
    { "rmsprop", Op::RmsProp, true },
    { "reparam-forward", Op::ReparamForward, true },
    { "reparam-backward", Op::ReparamBackward, true },
    { "cross-entropy", Op::CrossEntropy, true },
    { "binary-cross-entropy", Op::BinaryCrossEntropy, true },
    { "fp32-to-bf16", Op::ConvertToBf16, true },
    { "fp16-to-fp32", Op::ConvertFromHalf, true },
    { "bf16-to-fp32", Op::ConvertFromBf16, true },
    { "fp16-to-bf16", Op::ConvertHalfToBf16, true },
    { "bf16-to-fp16", Op::ConvertBf16ToHalf, true },
    { "group-norm-forward", Op::GroupForward, true },
    { "group-norm-backward", Op::GroupBackward, true },
    { "leaky-relu-forward", Op::LeakyReluForward, true },
    { "leaky-relu-backward", Op::LeakyReluBackward, true },
#endif
};

bool isDropout(Op op) { return op == Op::DropoutForward || op == Op::DropoutBackward || op == Op::DropoutPair; }
bool isBatch(Op op) { return op == Op::BatchTraining || op == Op::BatchInference || op == Op::BatchBackward; }
bool isGroup(Op op) { return op == Op::GroupForward || op == Op::GroupBackward; }
bool isFlat(Op op) { return op >= Op::L1Backward; }
bool isConversion(Op op) { return op >= Op::ConvertToBf16; }

struct ConvertType
{
    vkdnnDataType_t vk;
    int cuda;
};
constexpr ConvertType fp32{ VKDNN_DATA_FLOAT, 0 }, fp16{ VKDNN_DATA_HALF, 2 }, bf16{ VKDNN_DATA_BFLOAT16, 3 };

std::array<ConvertType, 2> conversionTypes(Op op)
{
    switch (op)
    {
    case Op::ConvertToBf16: return { fp32, bf16 };
    case Op::ConvertFromHalf: return { fp16, fp32 };
    case Op::ConvertFromBf16: return { bf16, fp32 };
    case Op::ConvertHalfToBf16: return { fp16, bf16 };
    case Op::ConvertBf16ToHalf: return { bf16, fp16 };
    default: throw std::logic_error("Not a conversion case");
    }
}
bool isLrn(Op op) { return op == Op::LrnForward || op == Op::LrnBackward; }
bool isElu(Op op) { return op == Op::EluForward || op == Op::EluBackward; }
bool isLeaky(Op op) { return op == Op::LeakyReluForward || op == Op::LeakyReluBackward; }

struct Options
{
    bool vulkan = true, backendSet = false, graph = true, help = false;
    int vkDevice = 0, cudaDevice = 0, warmup = 30, samples = 9, calls = 0;
    float beta = zero;
    std::vector<std::string_view> cases, shapes;
};

void usage()
{
    std::puts(
        "Usage: vkdnn_training_primitives_bench --backend vkdnn|cuda [--vk-device N] [--cuda-device N]\n"
        "       [--case NAME ...] [--shape NAME ...] [--beta 0|1] [--warmup N] [--samples N] [--calls N]\n"
        "       [--cuda-timing graph|stream]\n"
        "Run separate processes in order vkdnn/cuda/cuda/vkdnn, with matching options.\n"
        "Both RTX ordinals default to 0; adapter LUIDs must match even for single-backend runs.\n"
        "Set NVIDIA_TF32_OVERRIDE=0 for CUDA. Defaults: beta 0, 30 warmup calls, 9 samples, all cases and shapes.\n"
        "TSV stdout: one row per window and one median row per case/shape. Compare only median gpu_us, not wall_us.\n"
        "Pair by case, shape, LUID, layout, alpha, beta, calls, warmup and samples. dropout-pair is per fwd+bwd pair.\n"
        "Vulkan window GPU time includes possible queue gaps. CUDA graph events exclude capture/upload and per-call CPU submission.\n"
        "Wall includes replay/submission and completion. CUDA stream mode is diagnostic, may include host gaps, and is never automatic.\n"
        "All buffers / RNG initialization, transfers, prerequisite forwards and graph setup are outside measured windows.\n"
        "Dropout measures generating/storing or reading each backend's own reserve mask; seed and probability match but sequences differ.\n"
        "Separate backward cases reuse one valid forward's reserve or statistics; dropout-pair writes and consumes reserve per iteration.\n"
        "Cases:");
    for (const auto& c : cases) { std::printf("  %s\n", c.name.data()); }
    std::puts("Shapes (calls per sample):");
    for (const auto& s : shapes) { std::printf("  %s (%d)\n", s.name.data(), s.calls); }
}

int readInt(std::string_view flag, std::string_view value, int min, int max)
{
    int result = 0;
    const auto r = std::from_chars(value.data(), value.data() + value.size(), result);
    if (r.ec != std::errc{} || r.ptr != value.data() + value.size() || result < min || result > max)
    {
        throw std::runtime_error("Invalid value for " + std::string(flag) + ": " + std::string(value));
    }
    return result;
}

template <typename T, size_t N>
void select(std::vector<std::string_view>& selected, std::string_view value, const T (&choices)[N])
{
    if (!std::any_of(std::begin(choices), std::end(choices), [&](const T& choice)
            {
                return choice.name == value;
            }))
    {
        throw std::runtime_error("Unknown selection: " + std::string(value));
    }
    selected.push_back(value);
}

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        std::string_view arg = argv[i];
        if (arg == "--help")
        {
            o.help = true;
            continue;
        }
        if (++i == argc) { throw std::runtime_error("Missing value for " + std::string(arg)); }
        std::string_view value = argv[i];
        if (arg == "--backend")
        {
            if (value != "vkdnn" && value != "cuda") { throw std::runtime_error("Expected --backend vkdnn|cuda"); }
            o.vulkan = value == "vkdnn";
            o.backendSet = true;
        }
        else if (arg == "--cuda-timing")
        {
            if (value != "graph" && value != "stream") { throw std::runtime_error("Expected --cuda-timing graph|stream"); }
            o.graph = value == "graph";
        }
        else if (arg == "--vk-device") { o.vkDevice = readInt(arg, value, 0, 999); }
        else if (arg == "--cuda-device") { o.cudaDevice = readInt(arg, value, 0, 999); }
        else if (arg == "--case") { select(o.cases, value, cases); }
        else if (arg == "--shape") { select(o.shapes, value, shapes); }
        else if (arg == "--beta") { o.beta = static_cast<float>(readInt(arg, value, 0, 1)); }
        else if (arg == "--warmup") { o.warmup = readInt(arg, value, 1, 10000); }
        else if (arg == "--samples") { o.samples = readInt(arg, value, 1, 1000); }
        else if (arg == "--calls") { o.calls = readInt(arg, value, 1, 10000); }
        else
        {
            throw std::runtime_error("Unknown option: " + std::string(arg));
        }
    }
    return o;
}

void checkStatus(int status, const char* api, const char* detail = nullptr)
{
    if (status == 0) { return; }
    std::string message = std::string(api) + " failed (" + std::to_string(status) + ')';
    if (detail) { message += ": " + std::string(detail); }
    throw std::runtime_error(message);
}
void check(vkdnnError_t status, const char* api)
{
    if (status != vkdnnSuccess) { checkStatus(status, api, vkdnnGetErrorString(status)); }
}
void check(vkdnnStatus_t status, const char* api) { checkStatus(status, api); }
void check(cudaError_t status, const char* api)
{
    if (status != cudaSuccess) { checkStatus(status, api, cudaGetErrorString(status)); }
}
void check(cudnnStatus_t status, const char* api)
{
    if (status != CUDNN_STATUS_SUCCESS) { checkStatus(status, api, cudnnGetErrorString(status)); }
}
#define BENCH_OK(expr) check((expr), #expr)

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

std::string matchRtx(const Options& o)
{
    vkdnnDeviceProp vk{};
    cudaDeviceProp cu{};
    Luid vkLuid{}, cudaLuid{};
    BENCH_OK(vkdnnGetDeviceProperties(&vk, o.vkDevice));
    BENCH_OK(vkdnnGetDeviceLuid(vkLuid.data(), o.vkDevice));
    BENCH_OK(cudaGetDeviceProperties(&cu, o.cudaDevice));
    std::memcpy(cudaLuid.data(), cu.luid, cudaLuid.size());
    if (vk.vendorId != 0x10de || vk.deviceType != VKDNN_DEVICE_TYPE_DISCRETE_GPU
        || !std::strstr(vk.name, "RTX") || !std::strstr(cu.name, "RTX") || vkLuid == Luid{} || vkLuid != cudaLuid)
    {
        throw std::runtime_error("Selected Vulkan/CUDA devices are not the same LUID-matched NVIDIA RTX adapter");
    }
    char hex[17]{};
    for (size_t i = 0; i < vkLuid.size(); ++i) { std::snprintf(hex + i * 2, 3, "%02x", unsigned(vkLuid[i])); }
    int cudaRuntime = 0, cudaDriver = 0;
    BENCH_OK(cudaRuntimeGetVersion(&cudaRuntime));
    BENCH_OK(cudaDriverGetVersion(&cudaDriver));
    std::fprintf(stderr,
        "device luid=%s vk_ordinal=%d vk_name=\"%s\" vk_device=0x%x vk_driver=0x%x cuda_ordinal=%d cuda_name=\"%s\" "
        "cc=%d.%d cuda_runtime=%d cuda_driver=%d cudnn_header=%d cudnn_runtime=%zu\n",
        hex, o.vkDevice, vk.name, vk.deviceId, vk.driverVersion, o.cudaDevice, cu.name, cu.major, cu.minor, cudaRuntime, cudaDriver,
        CUDNN_VERSION, cudnnGetVersion());
    return hex;
}

struct Sample
{
    double gpuUs, wallUs;
};
double wallUs(Clock::time_point begin) { return std::chrono::duration<double, std::micro>(Clock::now() - begin).count(); }

struct VkApi
{
    static constexpr bool vulkan = true;
    using Buffer = Resource<void*, vkdnnFree>;
    using Tensor = Resource<vkdnnTensorDescriptor_t, vkdnnDestroyTensorDescriptor>;
    using Lrn = Resource<vkdnnLRNDescriptor_t, vkdnnDestroyLRNDescriptor>;
    using Dropout = Resource<vkdnnDropoutDescriptor_t, vkdnnDestroyDropoutDescriptor>;
    using Activation = Resource<vkdnnActivationDescriptor_t, vkdnnDestroyActivationDescriptor>;
    static constexpr auto spatial = VKDNN_BATCHNORM_SPATIAL;
    static constexpr auto crossChannel = VKDNN_LRN_CROSS_CHANNEL_DIM1;
    static constexpr auto elu = VKDNN_ACTIVATION_ELU, clippedRelu = VKDNN_ACTIVATION_CLIPPED_RELU;
};
struct CuApi
{
    static constexpr bool vulkan = false;
    using Buffer = Resource<void*, cudaFree>;
    using Tensor = Resource<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor>;
    using Lrn = Resource<cudnnLRNDescriptor_t, cudnnDestroyLRNDescriptor>;
    using Dropout = Resource<cudnnDropoutDescriptor_t, cudnnDestroyDropoutDescriptor>;
    using Activation = Resource<cudnnActivationDescriptor_t, cudnnDestroyActivationDescriptor>;
    static constexpr auto spatial = CUDNN_BATCHNORM_SPATIAL;
    static constexpr auto crossChannel = CUDNN_LRN_CROSS_CHANNEL_DIM1;
    static constexpr auto elu = CUDNN_ACTIVATION_ELU, clippedRelu = CUDNN_ACTIVATION_CLIPPED_RELU;
};

class Vulkan : public VkApi
{
public:
    explicit Vulkan(int ordinal)
    {
        BENCH_OK(vkdnnSetDevice(ordinal));
        BENCH_OK(vkdnnSetExecutionMode(vkdnnExecutionAsynchronous));
        BENCH_OK(vkdnnCreate(handle_.out()));
    }
    ~Vulkan()
    {
        handle_.reset();
        vkdnnDeviceReset();
    }
    auto handle() const { return handle_.get(); }
    void allocate(Buffer& buf, size_t bytes) const { BENCH_OK(vkdnnMalloc(buf.out(), bytes)); }
    void upload(void* to, const void* from, size_t bytes) const { BENCH_OK(vkdnnMemcpy(to, from, bytes, vkdnnMemcpyHostToDevice)); }
    void clear(void* ptr, size_t bytes) const { BENCH_OK(vkdnnMemset(ptr, 0, bytes)); }
    void sync() const { BENCH_OK(vkdnnDeviceSynchronize()); }
    static const char* timing(const Options&) { return "vulkan_window"; }

    template <typename Work, typename Reset>
    std::vector<Sample> measure(const Options& o, const Work& work, const Reset& reset) const
    {
        std::vector<Sample> result;
        for (int i = -1; i < o.samples; ++i)
        {
            reset();
            double gpu = 0;
            const auto begin = Clock::now();
            BENCH_OK(vkdnnDiagnosticWindowBegin());
            try
            {
                work();
            } catch (...)
            {
                vkdnnDiagnosticWindowEnd(&gpu);
                throw;
            }
            BENCH_OK(vkdnnDiagnosticWindowEnd(&gpu));
            const double wall = wallUs(begin);
            if (i >= 0) { result.push_back({ gpu, wall }); }
        }
        return result;
    }

private:
    Resource<vkdnnHandle_t, vkdnnDestroy> handle_;
};

class Cuda : public CuApi
{
public:
    explicit Cuda(int ordinal)
    {
        BENCH_OK(cudaSetDevice(ordinal));
        BENCH_OK(cudaStreamCreateWithFlags(stream_.out(), cudaStreamNonBlocking));
        BENCH_OK(cudnnCreate(handle_.out()));
        BENCH_OK(cudnnSetStream(handle_.get(), stream_.get()));
        BENCH_OK(cudaEventCreate(begin_.out()));
        BENCH_OK(cudaEventCreate(end_.out()));
#ifdef VKDNN_BENCH_CCCC
        cuda_set_current_stream(stream_.get());
#endif
    }
#ifdef VKDNN_BENCH_CCCC
    ~Cuda() { cuda_set_current_stream(nullptr); }
#endif
    auto handle() const { return handle_.get(); }
    void allocate(Buffer& buf, size_t bytes) const { BENCH_OK(cudaMalloc(buf.out(), bytes)); }
    void upload(void* to, const void* from, size_t bytes) const
    {
        BENCH_OK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_.get()));
        sync();
    }
    void clear(void* ptr, size_t bytes) const { BENCH_OK(cudaMemsetAsync(ptr, 0, bytes, stream_.get())); }
    void sync() const { BENCH_OK(cudaStreamSynchronize(stream_.get())); }
    static const char* timing(const Options& o) { return o.graph ? "cuda_graph_events" : "cuda_stream_events"; }

    template <typename Work, typename Reset>
    std::vector<Sample> measure(const Options& o, const Work& work, const Reset& reset) const
    {
        Resource<cudaGraph_t, cudaGraphDestroy> graph;
        Resource<cudaGraphExec_t, cudaGraphExecDestroy> exec;
        if (o.graph)
        {
            BENCH_OK(cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
            try
            {
                BENCH_OK(cudaEventRecordWithFlags(begin_.get(), stream_.get(), cudaEventRecordExternal));
                work();
                BENCH_OK(cudaEventRecordWithFlags(end_.get(), stream_.get(), cudaEventRecordExternal));
            } catch (...)
            {
                cudaStreamEndCapture(stream_.get(), graph.out());
                throw;
            }
            BENCH_OK(cudaStreamEndCapture(stream_.get(), graph.out()));
            size_t nodes = 0;
            BENCH_OK(cudaGraphGetNodes(graph.get(), nullptr, &nodes));
            if (nodes <= 2) { throw std::runtime_error("CUDA graph contains only timing events; no operation was captured"); }
            BENCH_OK(cudaGraphInstantiate(exec.out(), graph.get(), 0));
            BENCH_OK(cudaGraphUpload(exec.get(), stream_.get()));
            sync();
        }
        std::vector<Sample> result;
        for (int i = -1; i < o.samples; ++i)
        {
            reset();
            const auto begin = Clock::now();
            if (exec.get()) { BENCH_OK(cudaGraphLaunch(exec.get(), stream_.get())); }
            else
            {
                BENCH_OK(cudaEventRecord(begin_.get(), stream_.get()));
                work();
                BENCH_OK(cudaEventRecord(end_.get(), stream_.get()));
            }
            sync();
            const double wall = wallUs(begin);
            float gpuMs = 0;
            BENCH_OK(cudaEventElapsedTime(&gpuMs, begin_.get(), end_.get()));
            if (i >= 0) { result.push_back({ gpuMs * 1000.0, wall }); }
        }
        return result;
    }

private:
    Resource<cudaStream_t, cudaStreamDestroy> stream_;
    Resource<cudnnHandle_t, cudnnDestroy> handle_;
    Resource<cudaEvent_t, cudaEventDestroy> begin_, end_;
};

// Both backends use the same public API shapes; keep argument lists in one place.
#define DNN_CALL(name, ...) \
    do \
    { \
        if constexpr (Backend::vulkan) { BENCH_OK(vkdnn##name(__VA_ARGS__)); } \
        else \
        { \
            BENCH_OK(cudnn##name(__VA_ARGS__)); \
        } \
    } while (false)

std::vector<float> input(size_t n, uint32_t state, float amplitude)
{
    std::vector<float> result(n);
    for (auto& x : result)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        x = (static_cast<float>(state >> 16) + 0.5f - 32768.0f) * (amplitude / 32768.0f);
    }
    return result;
}

template <typename Backend>
class Workload
{
public:
    Workload(const Backend& b, const Shape& s, const Case& c, float beta) : b_(b), op_(c.op), elements_(s.elements()), bytes_(elements_ * sizeof(float)), bnBytes_(s.c * sizeof(float)), beta_(beta), shape_(s)
    {
        if (isFlat(op_))
        {
            prepareFlat();
            return;
        }
        const auto h = b_.handle();
        DNN_CALL(CreateTensorDescriptor, tensor_.out());
        if constexpr (Backend::vulkan)
        {
            BENCH_OK(vkdnnSetTensor4dDescriptor(tensor_.get(), VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, s.n, s.c, s.h, s.w));
        }
        else
        {
            BENCH_OK(cudnnSetTensor4dDescriptor(tensor_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, s.n, s.c, s.h, s.w));
        }
        b_.allocate(x_, bytes_);
        b_.allocate(y_, bytes_);
        b_.allocate(dy_, bytes_);
        b_.allocate(dx_, bytes_);
        b_.upload(x_.get(), input(elements_, 0x12a558c7, 8).data(), bytes_);
        b_.upload(dy_.get(), input(elements_, 0xdf789c90, 1).data(), bytes_);
        b_.clear(y_.get(), bytes_);
        b_.clear(dx_.get(), bytes_);
        if (isBatch(op_))
        {
            DNN_CALL(CreateTensorDescriptor, bn_.out());
            DNN_CALL(DeriveBNTensorDescriptor, bn_.get(), tensor_.get(), Backend::spatial);
            for (auto* p : { &scale_, &bias_, &mean_, &variance_, &savedMean_, &savedInv_, &dscale_, &dbias_ }) { b_.allocate(*p, bnBytes_); }
            b_.upload(scale_.get(), std::vector<float>(s.c, 1.25f).data(), bnBytes_);
            b_.upload(bias_.get(), std::vector<float>(s.c, 0.125f).data(), bnBytes_);
            b_.clear(mean_.get(), bnBytes_);
            b_.upload(variance_.get(), std::vector<float>(s.c, 2.0f).data(), bnBytes_);
            b_.clear(dscale_.get(), bnBytes_);
            b_.clear(dbias_.get(), bnBytes_);
            if (op_ != Op::BatchInference) { batchTraining(zero, 1.0); }
        }
        else if (isGroup(op_))
        {
            if (beta_ != 0) { throw std::runtime_error("GroupNorm benchmark requires beta=0"); }
            const size_t statsBytes = size_t(s.n) * groupCount_ * sizeof(float);
            for (auto* p : { &scale_, &bias_, &dscale_, &dbias_ }) { b_.allocate(*p, bnBytes_); }
            for (auto* p : { &savedMean_, &savedInv_ }) { b_.allocate(*p, statsBytes); }
            b_.upload(scale_.get(), std::vector<float>(s.c, 1.25f).data(), bnBytes_);
            b_.upload(bias_.get(), std::vector<float>(s.c, 0.125f).data(), bnBytes_);
            if constexpr (!Backend::vulkan)
            {
                b_.allocate(normalized_, bytes_);
                b_.allocate(normalizedGradient_, bytes_);
            }
            if (op_ == Op::GroupBackward) { groupNorm(false); }
        }
        else if (isLrn(op_))
        {
            DNN_CALL(CreateLRNDescriptor, lrn_.out());
            DNN_CALL(SetLRNDescriptor, lrn_.get(), lrnWidth, lrnAlpha, lrnBeta, lrnK);
            if (op_ == Op::LrnBackward) { lrnForward(zero); }
        }
        else if (isDropout(op_))
        {
            DNN_CALL(CreateDropoutDescriptor, dropout_.out());
            DNN_CALL(DropoutGetStatesSize, h, &stateBytes);
            DNN_CALL(DropoutGetReserveSpaceSize, tensor_.get(), &reserveBytes);
            if (stateBytes) { b_.allocate(state_, stateBytes); }
            b_.allocate(reserve_, reserveBytes);
            DNN_CALL(SetDropoutDescriptor, dropout_.get(), h, probability, state_.get(), stateBytes, seed);
            if (op_ == Op::DropoutBackward) { dropoutForward(); }
        }
        else
        {
            if constexpr (Backend::vulkan)
            {
                DNN_CALL(CreateActivationDescriptor, activation_.out());
                auto mode = Backend::clippedRelu;
                double coefficient = clippedReluCoef;
                if (isElu(op_))
                {
                    mode = Backend::elu;
                    coefficient = eluCoef;
                }
                if (isLeaky(op_))
                {
                    mode = VKDNN_ACTIVATION_LEAKY_RELU;
                    coefficient = leakyReluCoef;
                }
                BENCH_OK(vkdnnSetActivationDescriptor(activation_.get(), mode, VKDNN_NOT_PROPAGATE_NAN, coefficient));
            }
            else if (!c.custom)
            {
                DNN_CALL(CreateActivationDescriptor, activation_.out());
                BENCH_OK(cudnnSetActivationDescriptor(activation_.get(), isElu(op_) ? Backend::elu : Backend::clippedRelu,
                    CUDNN_NOT_PROPAGATE_NAN, isElu(op_) ? eluCoef : clippedReluCoef));
            }
            if (op_ == Op::EluBackward || op_ == Op::ClippedReluBackward || op_ == Op::LeakyReluBackward) { activationForward(zero); }
        }
        b_.sync();
    }

    void operator()() const
    {
        if (isFlat(op_))
        {
            runFlat();
            return;
        }
        const auto h = b_.handle();
        const auto t = tensor_.get();
        switch (op_)
        {
        case Op::BatchTraining: batchTraining(beta_, runningFactor); break;
        case Op::BatchInference:
            DNN_CALL(BatchNormalizationForwardInference, h, Backend::spatial, &one, &beta_, t, x_.get(), t, y_.get(),
                bn_.get(), scale_.get(), bias_.get(), mean_.get(), variance_.get(), epsilon);
            break;
        case Op::BatchBackward:
            DNN_CALL(BatchNormalizationBackward, h, Backend::spatial, &one, &beta_, &one, &beta_, t, x_.get(), t, dy_.get(), t, dx_.get(),
                bn_.get(), scale_.get(), dscale_.get(), dbias_.get(), epsilon, savedMean_.get(), savedInv_.get());
            break;
        case Op::GroupForward: groupNorm(false); break;
        case Op::GroupBackward: groupNorm(true); break;
        case Op::LrnForward: lrnForward(beta_); break;
        case Op::LrnBackward:
            DNN_CALL(LRNCrossChannelBackward, h, lrn_.get(), Backend::crossChannel, &one, t, y_.get(), t, dy_.get(),
                t, x_.get(), &beta_, t, dx_.get());
            break;
        case Op::DropoutForward: dropoutForward(); break;
        case Op::DropoutPair: dropoutForward(); [[fallthrough]];
        case Op::DropoutBackward:
            DNN_CALL(DropoutBackward, h, dropout_.get(), t, dy_.get(), t, dx_.get(), reserve_.get(), reserveBytes);
            break;
        case Op::EluForward:
        case Op::ClippedReluForward:
        case Op::LeakyReluForward: activationForward(beta_); break;
        case Op::EluBackward:
        case Op::ClippedReluBackward:
        case Op::LeakyReluBackward: activationBackward(); break;
        default: throw std::logic_error("Missing workload implementation");
        }
    }

    void resetAccumulation() const
    {
        if (isFlat(op_))
        {
            if (op_ == Op::AdaDelta || op_ == Op::RmsProp || op_ == Op::ReparamBackward)
            {
                b_.clear(dx_.get(), bytes_);
                b_.clear(y_.get(), bytes_);
                b_.sync();
            }
            return;
        }
        if (beta_ == 0 || isDropout(op_)) { return; }
        switch (op_)
        {
        case Op::BatchBackward:
            b_.clear(dscale_.get(), bnBytes_);
            b_.clear(dbias_.get(), bnBytes_);
            [[fallthrough]];
        case Op::LrnBackward:
        case Op::EluBackward:
        case Op::ClippedReluBackward:
        case Op::LeakyReluBackward: b_.clear(dx_.get(), bytes_); break;
        default: b_.clear(y_.get(), bytes_); break;
        }
        b_.sync();
    }

    size_t stateBytes = 0, reserveBytes = 0;

private:
    void prepareFlat()
    {
        if (beta_ != 0) { throw std::runtime_error("Flat comparison requires beta=0"); }
        if (isConversion(op_))
        {
            const auto types = conversionTypes(op_);
            if (types[0].cuda == fp32.cuda)
            {
                b_.allocate(x_, bytes_);
                b_.upload(x_.get(), input(elements_, 0x12a558c7, 8).data(), bytes_);
            }
            else
            {
                const auto bits = types[0].cuda == fp16.cuda ? uint16_t(0x3c00) : uint16_t(0x3f80);
                std::vector<uint16_t> src(elements_, bits);
                b_.allocate(x_, src.size() * sizeof(uint16_t));
                b_.upload(x_.get(), src.data(), src.size() * sizeof(uint16_t));
            }
            b_.allocate(y_, types[1].cuda == fp32.cuda ? bytes_ : bytes_ / 2);
        }
        else
        {
            for (auto* p : { &x_, &y_, &dx_, &dy_, &scale_, &bias_ }) { b_.allocate(*p, bytes_); }
            auto x = input(elements_, 0x12a558c7, 1);
            auto target = input(elements_, 0xdf789c90, 1);
            if (op_ == Op::CrossEntropy || op_ == Op::BinaryCrossEntropy)
            {
                for (size_t i = 0; i < elements_; ++i)
                {
                    x[i] = 0.5f + x[i] * 0.25f;
                    target[i] = float(i & 1u);
                }
            }
            b_.upload(x_.get(), x.data(), bytes_);
            b_.upload(scale_.get(), target.data(), bytes_);
            b_.upload(dy_.get(), input(elements_, 0xf923d985, 1).data(), bytes_);
            b_.clear(dx_.get(), bytes_);
            b_.clear(y_.get(), bytes_);
        }
        b_.sync();
    }

    void runFlat() const
    {
        const unsigned n = unsigned(elements_);
        auto* x = static_cast<float*>(x_.get());
        auto* y = static_cast<float*>(y_.get());
        auto* dx = static_cast<float*>(dx_.get());
        auto* dy = static_cast<float*>(dy_.get());
        auto* target = static_cast<float*>(scale_.get());
        auto* result = static_cast<float*>(bias_.get());
        constexpr float rho = 0.9f, eps = 1e-5f, alpha = 0.5f, bias = 0.001f;
        if constexpr (Backend::vulkan)
        {
            const auto h = b_.handle();
            if (isConversion(op_))
            {
                const auto types = conversionTypes(op_);
                BENCH_OK(vkdnnConvertDataEx(h, n, x, types[0].vk, y, types[1].vk));
                return;
            }
            switch (op_)
            {
            case Op::L1Backward: BENCH_OK(vkdnnL1LossBackwardEx(h, n, x, target, dx, alpha, 0)); break;
            case Op::KlBackward: BENCH_OK(vkdnnKlLvBackwardEx(h, n, x, dx, alpha, 0)); break;
            case Op::AdaDelta: BENCH_OK(vkdnnAdaDeltaUpdateEx(h, n, x, dx, y, result, rho, eps)); break;
            case Op::RmsProp: BENCH_OK(vkdnnRmsPropUpdateEx(h, n, x, dx, result, rho, eps)); break;
            case Op::ReparamForward: BENCH_OK(vkdnnReparamForwardEx(h, n, x, target, dy, y)); break;
            case Op::ReparamBackward: BENCH_OK(vkdnnReparamBackwardEx(h, n, x, target, dy, dx, y, alpha, alpha)); break;
            case Op::CrossEntropy:
            case Op::BinaryCrossEntropy: BENCH_OK(vkdnnCrossEntropyForwardEx(h, n, x, target, y, bias, alpha, op_ == Op::BinaryCrossEntropy)); break;
            default: throw std::logic_error("Missing flat Vulkan workload");
            }
        }
#ifdef VKDNN_BENCH_CCCC
        else
        {
            if (isConversion(op_))
            {
                const auto types = conversionTypes(op_);
                checkStatus(cuda_convert(x, types[0].cuda, y, types[1].cuda, n, one), "cuda_convert");
                return;
            }
            int status = 0;
            switch (op_)
            {
            case Op::L1Backward: status = cuda_l1_bwd(0, x, target, dx, n, alpha, 0); break;
            case Op::KlBackward: status = cuda_kl_lv_bwd(0, x, dx, n, alpha, 0); break;
            case Op::AdaDelta: status = cuda_ada_delta_update(0, dx, y, x, result, n, rho, eps); break;
            case Op::RmsProp: status = cuda_rms_prop_update(0, dx, x, result, n, rho, eps); break;
            case Op::ReparamForward: status = cuda_reparam(0, x, target, dy, y, n); break;
            case Op::ReparamBackward: status = cuda_reparam_bwd(0, x, target, dy, dx, y, n, alpha, alpha); break;
            case Op::CrossEntropy: status = cuda_cross_entropy(0, x, target, y, n, bias, alpha); break;
            case Op::BinaryCrossEntropy: status = cuda_cross_entropy2(0, x, target, y, n, bias, alpha); break;
            default: throw std::logic_error("Missing flat CUDA workload");
            }
            checkStatus(status, "CCCC flat workload");
        }
#endif
    }

    static constexpr int groupCount_ = 5;
    void groupNorm(bool backward) const
    {
        const auto& s = shape_;
        if constexpr (Backend::vulkan)
        {
            const vkdnnTensorView x{ s.n, s.c, s.h, s.w, x_.get(), dx_.get() };
            const vkdnnTensorView y{ s.n, s.c, s.h, s.w, y_.get(), dy_.get() };
            auto* scale = static_cast<float*>(scale_.get());
            auto* mean = static_cast<float*>(savedMean_.get());
            auto* inv = static_cast<float*>(savedInv_.get());
            if (backward)
            {
                BENCH_OK(vkdnnGroupNormBackwardEx(b_.handle(), x, y, groupCount_, scale, mean, inv,
                    static_cast<float*>(dscale_.get()), static_cast<float*>(dbias_.get())));
            }
            else
            {
                BENCH_OK(vkdnnGroupNormForwardEx(b_.handle(), x, y, groupCount_, float(epsilon), scale,
                    static_cast<float*>(bias_.get()), mean, inv));
            }
        }
#ifdef VKDNN_BENCH_CCCC
        else
        {
            const int outer = s.n * groupCount_, channels = s.c / groupCount_, spatial = s.h * s.w, inner = channels * spatial;
            if (backward)
            {
                b_.clear(dscale_.get(), bnBytes_);
                b_.clear(dbias_.get(), bnBytes_);
                checkStatus(cuda_group_norm_affine_bwd(0, normalized_.get(), dy_.get(), normalizedGradient_.get(),
                                scale_.get(), dscale_.get(), dbias_.get(), outer, inner, groupCount_, channels, spatial),
                    "cuda_group_norm_affine_bwd");
                checkStatus(cuda_layer_norm_bwd(0, x_.get(), normalizedGradient_.get(), dx_.get(), nullptr,
                                savedMean_.get(), savedInv_.get(), nullptr, nullptr, outer, inner),
                    "cuda_layer_norm_bwd");
            }
            else
            {
                checkStatus(cuda_layer_norm(0, x_.get(), normalized_.get(), nullptr, nullptr, savedMean_.get(),
                                savedInv_.get(), outer, inner, float(epsilon)),
                    "cuda_layer_norm");
                checkStatus(cuda_group_norm_affine(0, normalized_.get(), y_.get(), scale_.get(), bias_.get(),
                                outer, inner, groupCount_, channels, spatial),
                    "cuda_group_norm_affine");
            }
        }
#endif
    }
    void batchTraining(float blend, double factor) const
    {
        const auto t = tensor_.get();
        DNN_CALL(BatchNormalizationForwardTraining, b_.handle(), Backend::spatial, &one, &blend, t, x_.get(), t, y_.get(),
            bn_.get(), scale_.get(), bias_.get(), factor, mean_.get(), variance_.get(), epsilon, savedMean_.get(), savedInv_.get());
    }
    void lrnForward(float blend) const
    {
        const auto t = tensor_.get();
        DNN_CALL(LRNCrossChannelForward, b_.handle(), lrn_.get(), Backend::crossChannel, &one, t, x_.get(), &blend, t, y_.get());
    }
    void dropoutForward() const
    {
        const auto t = tensor_.get();
        DNN_CALL(DropoutForward, b_.handle(), dropout_.get(), t, x_.get(), t, y_.get(), reserve_.get(), reserveBytes);
    }
    void activationForward(float blend) const
    {
#ifdef VKDNN_BENCH_CCCC
        if constexpr (!Backend::vulkan)
        {
            if (isLeaky(op_))
            {
                checkStatus(cuda_leaky_relu(0, x_.get(), y_.get(), unsigned(elements_), float(leakyReluCoef), one, blend), "cuda_leaky_relu");
                return;
            }
        }
#endif
        const auto t = tensor_.get();
        DNN_CALL(ActivationForward, b_.handle(), activation_.get(), &one, t, x_.get(), &blend, t, y_.get());
    }
    void activationBackward() const
    {
#ifdef VKDNN_BENCH_CCCC
        if constexpr (!Backend::vulkan)
        {
            if (isLeaky(op_))
            {
                checkStatus(cuda_leaky_relu_bwd(0, x_.get(), dx_.get(), y_.get(), dy_.get(), unsigned(elements_), float(leakyReluCoef), one, beta_),
                    "cuda_leaky_relu_bwd");
                return;
            }
        }
#endif
        const auto t = tensor_.get();
        DNN_CALL(ActivationBackward, b_.handle(), activation_.get(), &one, t, y_.get(), t, dy_.get(), t, x_.get(), &beta_, t, dx_.get());
    }

    const Backend& b_;
    const Op op_;
    const size_t elements_, bytes_, bnBytes_;
    const float beta_;
    const Shape& shape_;
    typename Backend::Buffer x_, y_, dy_, dx_, scale_, bias_, mean_, variance_, savedMean_, savedInv_, dscale_, dbias_, state_, reserve_;
    typename Backend::Buffer normalized_, normalizedGradient_;
    typename Backend::Tensor tensor_, bn_;
    typename Backend::Lrn lrn_;
    typename Backend::Dropout dropout_;
    typename Backend::Activation activation_;
};
#undef DNN_CALL

bool selected(std::string_view name, const std::vector<std::string_view>& names)
{
    return names.empty() || std::find(names.begin(), names.end(), name) != names.end();
}

double median(std::vector<double>& values)
{
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[(n - 1) / 2] + values[n / 2]) / 2;
}

const char* signature(Op op)
{
    if (isBatch(op)) { return "spatial_eps1e-5_factor0.1"; }
    if (isGroup(op)) { return "group5_eps1e-5_per_channel_affine"; }
    if (isLrn(op)) { return "cross_channel_n5_a1e-4_b0.75_k2"; }
    if (isDropout(op)) { return "rng_reserve_p0.25_seed76543210fedcba98"; }
    if (isElu(op)) { return "coef1.6732632423543772_no_nan_propagation"; }
    if (isLeaky(op)) { return "slope0.02_finite_inputs"; }
    if (isConversion(op)) { return "scale1_round_even"; }
    if (op == Op::AdaDelta || op == Op::RmsProp) { return "rho0.9_eps1e-5"; }
    if (op == Op::CrossEntropy || op == Op::BinaryCrossEntropy) { return "bias0.001_scale0.5"; }
    if (isFlat(op)) { return "finite_inputs"; }
    return "cap6_no_nan_propagation";
}

template <typename Backend>
void run(const Backend& b, const Options& o, const std::string& luid)
{
    for (const auto& s : shapes)
    {
        if (!selected(s.name, o.shapes)) { continue; }
        for (const auto& c : cases)
        {
            if (!selected(c.name, o.cases)) { continue; }
            try
            {
                Workload<Backend> work(b, s, c, o.beta);
                const int calls = o.calls ? o.calls : s.calls;
                for (int i = 0; i < o.warmup; ++i) { work(); }
                b.sync();
                const auto timings = b.measure(o, [&]
                    {
                        for (int i = 0; i < calls; ++i) { work(); }
                    },
                    [&]
                    {
                        work.resetAccumulation();
                    });
                const char* backend = "vkdnn";
                if constexpr (!Backend::vulkan) { backend = c.custom ? "cccc_cuda" : "cudnn"; }
                const char* beta = "0";
                if (isDropout(c.op)) { beta = "implicit_0"; }
                else if (o.beta != 0) { beta = "1"; }
                const char* layout = "FP32_NCHW";
                const char* alpha = "1";
                if (isFlat(c.op))
                {
                    layout = isConversion(c.op) ? c.name.data() : "FP32_flat";
                    if (c.op == Op::L1Backward || c.op == Op::KlBackward || c.op == Op::ReparamBackward
                        || c.op == Op::CrossEntropy || c.op == Op::BinaryCrossEntropy) { alpha = "0.5"; }
                    if (c.op == Op::ReparamBackward) { beta = "implicit_1"; }
                    else if (c.op != Op::L1Backward && c.op != Op::KlBackward) { beta = "NA"; }
                }
                const auto row = [&](const char* kind, int sample, double gpu, double wall)
                {
                    std::printf("%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%s\t%zu\t%zu\t%d\t%.6f\t%.6f\n",
                        kind, backend, c.name.data(), s.name.data(), luid.c_str(), s.n, s.c, s.h, s.w, layout, signature(c.op), alpha, beta, calls, o.warmup,
                        o.samples, b.timing(o), work.stateBytes, work.reserveBytes, sample, gpu, wall);
                };
                std::vector<double> gpu, wall;
                for (size_t i = 0; i < timings.size(); ++i)
                {
                    const auto& t = timings[i];
                    if (!std::isfinite(t.gpuUs) || t.gpuUs <= 0 || !std::isfinite(t.wallUs) || t.wallUs <= 0)
                    {
                        throw std::runtime_error("Nonpositive or nonfinite timing sample");
                    }
                    gpu.push_back(t.gpuUs / calls);
                    wall.push_back(t.wallUs / calls);
                    row("sample", int(i + 1), gpu.back(), wall.back());
                }
                row("median", 0, median(gpu), median(wall));
                std::fflush(stdout);
            } catch (const std::exception& error)
            {
                throw std::runtime_error(std::string(c.name) + "/" + std::string(s.name) + " (" + b.timing(o) + "): " + error.what());
            }
        }
    }
}
}    // namespace

int main(int argc, char** argv)
{
    try
    {
        const Options o = parse(argc, argv);
        if (o.help || argc == 1)
        {
            usage();
            return 0;
        }
#ifndef NDEBUG
        throw std::runtime_error("Build the benchmark in Release mode");
#endif
        if (!o.backendSet) { throw std::runtime_error("Select --backend vkdnn|cuda for separate-process pairing"); }
        if (!o.vulkan)
        {
            const char* tf32 = std::getenv("NVIDIA_TF32_OVERRIDE");
            if (!tf32 || std::strcmp(tf32, "0") != 0) { throw std::runtime_error("Set NVIDIA_TF32_OVERRIDE=0 for the CUDA comparison"); }
        }
        const auto luid = matchRtx(o);
        std::puts("kind\tbackend\tcase\tshape\tluid\tn\tc\th\tw\tlayout\tsignature\talpha\tbeta\tcalls\twarmup\tsamples\ttiming\trng_state_bytes\treserve_bytes\tsample\tgpu_us\twall_us");
        if (o.vulkan) { run(Vulkan(o.vkDevice), o, luid); }
        else
        {
            run(Cuda(o.cudaDevice), o, luid);
        }
        return 0;
    } catch (const std::exception& error)
    {
        std::fprintf(stderr, "benchmark: %s\n", error.what());
        return 1;
    }
}
