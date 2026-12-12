#include "vkdnn/vkdnn.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

// Use the declarations from the same CCCC checkout as the compiled CUDA source.
#define C_EXPORT extern "C"
#include "cuda_functions.h"
#undef C_EXPORT

namespace
{
using Clock = std::chrono::steady_clock;
using Luid = std::array<unsigned char, 8>;
constexpr int fp32 = 0;
constexpr float maskValue = -1e9f;

enum class Op
{
    Nearest,
    Embedding,
    Mask,
    Tile,
    Route
};

struct Shape
{
    int w, h, c, n;
    size_t count() const { return size_t(w) * h * c * n; }
    vkdnnTensorView view(void* data, void* gradient) const { return { n, c, h, w, data, gradient }; }
};

struct Case
{
    const char* name;
    Op op;
    bool backward;
    Shape x, y;
    float beta = 0;
    int position = 0;
};

constexpr Case cases[] = {
    { "nearest-fwd", Op::Nearest, false, { 31, 17, 50, 50 }, { 62, 51, 50, 50 } },
    { "nearest-bwd-beta0", Op::Nearest, true, { 31, 17, 50, 50 }, { 62, 51, 50, 50 } },
    { "nearest-bwd-beta025", Op::Nearest, true, { 31, 17, 50, 50 }, { 62, 51, 50, 50 }, 0.25f },
    { "embedding-fwd", Op::Embedding, false, { 257, 1, 1, 8192 }, { 257, 257, 1, 16 } },
    { "embedding-bwd-beta0", Op::Embedding, true, { 257, 1, 1, 8192 }, { 257, 257, 1, 16 } },
    { "embedding-bwd-beta1", Op::Embedding, true, { 257, 1, 1, 8192 }, { 257, 257, 1, 16 }, 1 },
    { "causal-mask", Op::Mask, false, {}, { 263, 257, 1, 50 }, 0, 3 },
    { "causal-mask-all", Op::Mask, false, {}, { 263, 257, 1, 50 }, 0, -257 },
    { "tile-fwd", Op::Tile, false, { 31, 17, 3, 12 }, { 62, 51, 6, 24 } },
    { "tile-bwd-beta0", Op::Tile, true, { 31, 17, 3, 12 }, { 62, 51, 6, 24 } },
    { "tile-bwd-beta1", Op::Tile, true, { 31, 17, 3, 12 }, { 62, 51, 6, 24 }, 1 },
    { "route-fwd", Op::Route, false, { 31, 17, 50, 50 }, { 31, 17, 50, 50 } },
    { "route-bwd-shared-beta0", Op::Route, true, { 31, 17, 50, 50 }, { 31, 17, 50, 50 } },
    { "route-bwd-shared-beta025", Op::Route, true, { 31, 17, 50, 50 }, { 31, 17, 50, 50 }, 0.25f },
};

enum class RouteMode
{
    Single,
    Pair,
    Batch
};

struct Options
{
    bool vk = true, cuda = true, help = false, devicesOnly = false;
    RouteMode routeMode = RouteMode::Single;
    int vkDevice = 0, cudaDevice = 0, warmup = 8, samples = 7, calls = 16;
    std::vector<std::string_view> selected;
    std::string_view expectLuid;
};

void usage()
{
    std::puts(
        "Usage: vkdnn_indexing_cuda_bench [--backend both|vkdnn|cuda] [--case NAME ...]\n"
        "       [--vk-device N] [--cuda-device N] [--expect-luid 16_HEX_DIGITS] [--devices-only]\n"
        "       [--warmup N] [--samples N] [--calls N] [--route-pair | --route-batch]\n"
        "Select the Vulkan RouteSelect entry point; CUDA always uses two CCCC launches.\n"
        "Default: both, ordinals 0, 8 warmups, 7 samples, 16 calls/sample.\n"
        "In both mode adapter LUIDs must match; for split runs verify the printed LUID or set --expect-luid.\n"
        "GPU and wall medians are in microseconds per complete operator (both branches for RouteSelect).\n"
        "Cases (all by default):");
    for (const auto& c : cases) { std::printf("  %s\n", c.name); }
}

int integer(std::string_view flag, std::string_view value, int lo, int hi)
{
    int result = 0;
    const auto r = std::from_chars(value.data(), value.data() + value.size(), result);
    if (r.ec != std::errc{} || r.ptr != value.data() + value.size() || result < lo || result > hi)
    {
        throw std::runtime_error("Invalid value for " + std::string(flag) + ": " + std::string(value));
    }
    return result;
}

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view flag = argv[i];
        if (flag == "--help")
        {
            o.help = true;
            continue;
        }
        if (flag == "--devices-only")
        {
            o.devicesOnly = true;
            continue;
        }
        if (flag == "--route-pair" || flag == "--route-batch")
        {
            if (o.routeMode != RouteMode::Single) { throw std::runtime_error("Specify only one RouteSelect entry point"); }
            o.routeMode = flag == "--route-pair" ? RouteMode::Pair : RouteMode::Batch;
            continue;
        }
        if (++i == argc) { throw std::runtime_error("Missing value for " + std::string(flag)); }
        const std::string_view value = argv[i];
        if (flag == "--backend")
        {
            o.vk = value == "both" || value == "vkdnn";
            o.cuda = value == "both" || value == "cuda";
            if (!o.vk && !o.cuda) { throw std::runtime_error("Expected --backend both|vkdnn|cuda"); }
        }
        else if (flag == "--vk-device") { o.vkDevice = integer(flag, value, 0, 999); }
        else if (flag == "--cuda-device") { o.cudaDevice = integer(flag, value, 0, 999); }
        else if (flag == "--warmup") { o.warmup = integer(flag, value, 1, 10000); }
        else if (flag == "--samples") { o.samples = integer(flag, value, 1, 1000); }
        else if (flag == "--calls") { o.calls = integer(flag, value, 1, 10000); }
        else if (flag == "--expect-luid")
        {
            if (value.size() != 16 || value.find_first_not_of("0123456789abcdefABCDEF") != std::string_view::npos)
            {
                throw std::runtime_error("Expected 16 hexadecimal digits for --expect-luid");
            }
            o.expectLuid = value;
        }
        else if (flag == "--case")
        {
            const auto known = std::any_of(std::begin(cases), std::end(cases), [&](const Case& c)
                {
                    return c.name == value;
                });
            if (!known) { throw std::runtime_error("Unknown case: " + std::string(value)); }
            o.selected.push_back(value);
        }
        else
        {
            throw std::runtime_error("Unknown option: " + std::string(flag));
        }
    }
    return o;
}

void check(int code, const char* api, const char* detail = "")
{
    if (code) { throw std::runtime_error(std::string(api) + " failed (" + std::to_string(code) + ") " + detail); }
}
void check(vkdnnError_t code, const char* api)
{
    if (code != vkdnnSuccess) { check(code, api, vkdnnGetErrorString(code)); }
}
void check(cudaError_t code, const char* api)
{
    if (code != cudaSuccess) { check(code, api, cudaGetErrorString(code)); }
}
#define CHECK(expr) check((expr), #expr)

template <typename T, auto Destroy>
class Resource
{
public:
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    ~Resource()
    {
        if (value_) { Destroy(value_); }
    }
    T* out() { return &value_; }
    T get() const { return value_; }

private:
    T value_{};
};

std::string formatLuid(const Luid& luid)
{
    constexpr char hex[] = "0123456789abcdef";
    std::string s;
    for (auto byte : luid)
    {
        s += hex[byte >> 4];
        s += hex[byte & 15];
    }
    return s;
}

void verifyLuid(const Luid& luid, std::string_view expected)
{
    if (luid == Luid{}) { throw std::runtime_error("Strict adapter identity requires a valid NVIDIA adapter LUID"); }
    auto wanted = std::string(expected);
    for (auto& ch : wanted)
    {
        if (ch >= 'A' && ch <= 'F') { ch = char(ch - 'A' + 'a'); }
    }
    if (!wanted.empty() && wanted != formatLuid(luid)) { throw std::runtime_error("Adapter LUID does not match --expect-luid"); }
}

double elapsedUs(Clock::time_point start) { return std::chrono::duration<double, std::micro>(Clock::now() - start).count(); }

struct Sample
{
    double gpu, wall;
};

struct Memory
{
    void *x, *y, *ids, *branch;
    void* result(const Case& c) const { return c.backward ? x : y; }
};

class Vulkan
{
public:
    using Buffer = Resource<void*, vkdnnFree>;
    static constexpr const char* name = "vkdnn";
    static constexpr const char* timing = "window";

    static Luid identify(int device)
    {
        Luid luid{};
        vkdnnDeviceProp p{};
        CHECK(vkdnnGetDeviceProperties(&p, device));
        if (p.vendorId != 0x10de) { throw std::runtime_error("Select the NVIDIA Vulkan adapter with --vk-device"); }
        CHECK(vkdnnGetDeviceLuid(luid.data(), device));
        std::printf("device backend=%s ordinal=%d name=\"%s\" luid=%s driver=0x%x\n", name, device, p.name, formatLuid(luid).c_str(), p.driverVersion);
        return luid;
    }

    explicit Vulkan(int device, RouteMode routeMode) : routeMode_(routeMode)
    {
        CHECK(vkdnnSetDevice(device));
        CHECK(vkdnnSetExecutionMode(vkdnnExecutionAsynchronous));
        CHECK(vkdnnCreate(handle_.out()));
    }

    void allocate(Buffer& b, size_t n) const { CHECK(vkdnnMalloc(b.out(), n * sizeof(float))); }
    void upload(void* p, const std::vector<float>& v) const { CHECK(vkdnnMemcpy(p, v.data(), v.size() * sizeof(float), vkdnnMemcpyHostToDevice)); }
    void download(void* p, std::vector<float>& v) const { CHECK(vkdnnMemcpy(v.data(), p, v.size() * sizeof(float), vkdnnMemcpyDeviceToHost)); }
    void sync() const { CHECK(vkdnnDeviceSynchronize()); }

    void run(const Case& c, const Memory& m) const
    {
        const auto h = handle_.get();
        const auto x = c.x.view(m.x, m.x), y = c.y.view(m.y, m.y);
        switch (c.op)
        {
        case Op::Nearest:
            if (c.backward) { CHECK(vkdnnNearestUpsampleBackwardEx(h, x, y, c.beta)); }
            else
            {
                CHECK(vkdnnNearestUpsampleForwardEx(h, x, y));
            }
            break;
        case Op::Embedding:
        {
            const auto ids = Shape{ c.y.h, 1, 1, c.y.n }.view(m.ids, nullptr);
            if (c.backward) { CHECK(vkdnnEmbeddingBackwardEx(h, ids, x, y, c.beta != 0)); }
            else
            {
                CHECK(vkdnnEmbeddingForwardEx(h, ids, x, y));
            }
            break;
        }
        case Op::Mask: CHECK(vkdnnCausalMaskEx(h, y, c.position, maskValue)); break;
        case Op::Tile:
            if (c.backward) { CHECK(vkdnnTileBackwardEx(h, x, y, c.beta != 0)); }
            else
            {
                CHECK(vkdnnTileForwardEx(h, x, y));
            }
            break;
        case Op::Route:
        {
            const auto ids = static_cast<const float*>(m.ids);
            const auto second = c.x.view(m.branch, m.x);
            if (routeMode_ == RouteMode::Batch)
            {
                const vkdnnRouteSelectBranch branches[]{ { x, 0, c.beta }, { second, 1, 1.0f } };
                CHECK(vkdnnRouteSelectBatchEx(h, 2, branches, ids, y, c.backward));
            }
            else if (routeMode_ == RouteMode::Pair) { CHECK(vkdnnRouteSelectPairEx(h, x, second, ids, y, 0, 1, c.backward, c.beta)); }
            else
            {
                CHECK(vkdnnRouteSelectEx(h, x, ids, y, 0, c.backward, c.beta));
                CHECK(vkdnnRouteSelectEx(h, second, ids, y, 1, c.backward, 1));
            }
            break;
        }
        }
    }

    template <class Work>
    Sample measure(const Work& work) const
    {
        double gpu = 0;
        const auto start = Clock::now();
        CHECK(vkdnnDiagnosticWindowBegin());
        work();
        CHECK(vkdnnDiagnosticWindowEnd(&gpu));
        return { gpu, elapsedUs(start) };
    }

private:
    Resource<vkdnnHandle_t, vkdnnDestroy> handle_;
    RouteMode routeMode_;
};

class Cuda
{
public:
    using Buffer = Resource<void*, cudaFree>;
    static constexpr const char* name = "cuda";
    static constexpr const char* timing = "stream_events";

    static Luid identify(int device)
    {
        cudaDeviceProp p{};
        int runtime = 0, driver = 0;
        CHECK(cudaGetDeviceProperties(&p, device));
        CHECK(cudaRuntimeGetVersion(&runtime));
        CHECK(cudaDriverGetVersion(&driver));
        Luid luid{};
        std::memcpy(luid.data(), p.luid, luid.size());
        std::printf("device backend=%s ordinal=%d name=\"%s\" luid=%s cc=%d.%d runtime=%d driver=%d\n", name, device,
            p.name, formatLuid(luid).c_str(), p.major, p.minor, runtime, driver);
        return luid;
    }

    explicit Cuda(int device)
    {
        CHECK(cudaSetDevice(device));
        CHECK(cudaStreamCreateWithFlags(stream_.out(), cudaStreamNonBlocking));
        CHECK(cudaEventCreate(begin_.out()));
        CHECK(cudaEventCreate(end_.out()));
        cuda_set_current_stream(stream_.get());
    }
    ~Cuda() { cuda_set_current_stream(nullptr); }

    void allocate(Buffer& b, size_t n) const { CHECK(cudaMalloc(b.out(), n * sizeof(float))); }
    void upload(void* p, const std::vector<float>& v) const
    {
        CHECK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream_.get()));
        sync();
    }
    void download(void* p, std::vector<float>& v) const
    {
        CHECK(cudaMemcpyAsync(v.data(), p, v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_.get()));
        sync();
    }
    void sync() const { CHECK(cudaStreamSynchronize(stream_.get())); }

    void run(const Case& c, const Memory& m) const
    {
        const auto x = c.x, y = c.y;
        switch (c.op)
        {
        case Op::Nearest:
            if (c.backward) { CHECK(cuda_upsample_nearest_bwd(fp32, m.x, m.y, x.w, x.h, x.c, x.n, y.h / x.h, y.w / x.w, 1, c.beta)); }
            else
            {
                CHECK(cuda_upsample_nearest(fp32, m.x, m.y, x.w, x.h, x.c, x.n, y.h / x.h, y.w / x.w));
            }
            break;
        case Op::Embedding:
            if (c.backward)
            {
                if (c.beta == 0) { CHECK(cudaMemsetAsync(m.x, 0, x.count() * sizeof(float), stream_.get())); }
                CHECK(cuda_embed_bwd(fp32, m.ids, m.y, m.x, x.w, y.h, y.n));
            }
            else
            {
                CHECK(cuda_embed(fp32, m.ids, m.x, m.y, x.w, y.h, y.n, 1));
            }
            break;
        case Op::Mask: CHECK(cuda_causal_mask(fp32, m.y, y.h, y.w, y.n, c.position)); break;
        case Op::Tile:
            if (c.backward)
            {
                if (c.beta == 0) { CHECK(cudaMemsetAsync(m.x, 0, x.count() * sizeof(float), stream_.get())); }
                CHECK(cuda_tile_bwd(fp32, m.y, m.x, x.w, x.h, x.c, x.n, y.w, y.h, y.c, y.n));
            }
            else
            {
                CHECK(cuda_tile(fp32, m.x, m.y, x.w, x.h, x.c, x.n, y.w, y.h, y.c, y.n));
            }
            break;
        case Op::Route:
        {
            const auto route = [&](void* branch, int index, float beta)
            {
                CHECK(cuda_route_select(static_cast<const float*>(c.backward ? m.y : branch), static_cast<const float*>(m.ids),
                    static_cast<float*>(c.backward ? m.x : m.y), int64_t(x.w) * x.h * x.c, x.n, index, c.backward, beta));
            };
            route(m.x, 0, c.beta);
            route(m.branch, 1, 1);
            break;
        }
        }
    }

    template <class Work>
    Sample measure(const Work& work) const
    {
        const auto start = Clock::now();
        CHECK(cudaEventRecord(begin_.get(), stream_.get()));
        work();
        CHECK(cudaEventRecord(end_.get(), stream_.get()));
        sync();
        const auto wall = elapsedUs(start);
        float gpuMs = 0;
        CHECK(cudaEventElapsedTime(&gpuMs, begin_.get(), end_.get()));
        return { gpuMs * 1000.0, wall };
    }

private:
    Resource<cudaStream_t, cudaStreamDestroy> stream_;
    Resource<cudaEvent_t, cudaEventDestroy> begin_, end_;
};

std::vector<float> values(size_t n, uint32_t seed)
{
    std::vector<float> result(n);
    for (auto& v : result)
    {
        seed = seed * 1664525u + 1013904223u;
        v = (int(seed >> 27) - 15) / 16.0f;
    }
    return result;
}

struct HostData
{
    std::vector<float> x, y, ids, branch;

    explicit HostData(const Case& c) : x(values(c.x.count(), 123)), y(values(c.y.count(), 456))
    {
        if (c.op == Op::Embedding)
        {
            ids.resize(size_t(c.y.h) * c.y.n);
            // Include contention and both vocabulary boundaries, without invoking undefined CUDA loads.
            for (size_t i = 0; i < ids.size(); ++i) { ids[i] = float((i * 1759u) % c.x.n) + 0.75f; }
            for (size_t i = 0; i < ids.size(); i += 17) { ids[i] = -0.75f; }
            ids.back() = float(c.x.n - 1) + 0.75f;
        }
        if (c.op == Op::Route)
        {
            ids.resize(c.y.n);
            for (size_t i = 0; i < ids.size(); ++i) { ids[i] = float(i % 2); }
            if (!c.backward) { branch = values(c.x.count(), 789); }
        }
    }

    const std::vector<float>& prior(const Case& c) const { return c.backward ? x : y; }

    std::vector<float> expected(const Case& c) const
    {
        auto out = prior(c);
        if (c.backward)
        {
            for (auto& v : out) { v *= c.beta; }
        }
        const auto sx = c.x, sy = c.y;
        for (size_t i = 0; i < y.size(); ++i)
        {
            const auto w = i % sy.w, h = i / sy.w % sy.h, channel = i / sy.w / sy.h % sy.c, n = i / sy.w / sy.h / sy.c;
            size_t from = 0;
            switch (c.op)
            {
            case Op::Mask:
                if (int(w) - int(h) > c.position) { out[i] = maskValue; }
                continue;
            case Op::Nearest:
                from = w / (sy.w / sx.w) + sx.w * (h / (sy.h / sx.h) + sx.h * (channel + sx.c * n));
                break;
            case Op::Tile:
                from = w % sx.w + sx.w * (h % sx.h + sx.h * (channel % sx.c + sx.c * (n % sx.n)));
                break;
            case Op::Embedding: from = w + sx.w * int(ids[i / sy.w]); break;
            case Op::Route:
                if (c.backward) { out[i] += y[i]; }
                else
                {
                    out[i] = ids[n] == 0 ? x[i] : branch[i];
                }
                continue;
            }
            if (c.backward) { out[from] += y[i]; }
            else
            {
                out[i] = x[from];
            }
        }
        return out;
    }
};

double median(std::vector<double>& v)
{
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) * 0.5;
}

template <class Backend>
Sample run(const Backend& backend, const Case& c, const Options& o, const HostData& host)
{
    typename Backend::Buffer x, y, ids, branch;
    auto init = [&](auto& b, const std::vector<float>& data)
    {
        if (data.empty()) { return; }
        backend.allocate(b, data.size());
        backend.upload(b.get(), data);
    };
    init(x, host.x);
    init(y, host.y);
    init(ids, host.ids);
    init(branch, host.branch);
    const Memory m{ x.get(), y.get(), ids.get(), branch.get() };
    const auto runOnce = [&]
    {
        backend.run(c, m);
    };
    runOnce();
    backend.sync();
    const auto expected = host.expected(c);
    std::vector<float> actual(expected.size());
    backend.download(m.result(c), actual);
    // Binary fractions keep every one-call sum exact even when atomic adds reorder.
    for (size_t i = 0; i < expected.size(); ++i)
    {
        if (actual[i] != expected[i])
        {
            throw std::runtime_error(std::string(Backend::name) + ": " + c.name + " mismatch at " + std::to_string(i)
                + " (got " + std::to_string(actual[i]) + ", expected " + std::to_string(expected[i]) + ')');
        }
    }

    backend.upload(m.result(c), host.prior(c));
    for (int i = 0; i < o.warmup; ++i) { runOnce(); }
    backend.sync();
    std::vector<double> gpu, wall;
    for (int i = -1; i < o.samples; ++i)
    {
        // Restore incoming gradient/in-place contents once per window, outside all timing.
        backend.upload(m.result(c), host.prior(c));
        const auto t = backend.measure([&]
            {
                for (int j = 0; j < o.calls; ++j) { runOnce(); }
            });
        if (!(t.gpu > 0)) { throw std::runtime_error("GPU did not report a positive timing window"); }
        if (i >= 0)
        {
            gpu.push_back(t.gpu / o.calls);
            wall.push_back(t.wall / o.calls);
        }
    }
    const Sample t{ median(gpu), median(wall) };
    std::printf(
        "result case=%s backend=%s timing=%s fp32=1 tf32=0 alpha=1 beta=%g x_nchw=%dx%dx%dx%d y_nchw=%dx%dx%dx%d "
        "position=%d warmup=%d samples=%d calls=%d check=pass gpu_us=%.6f wall_us=%.6f\n",
        c.name, Backend::name, Backend::timing, double(c.beta), c.x.n, c.x.c, c.x.h, c.x.w, c.y.n, c.y.c, c.y.h, c.y.w,
        c.position, o.warmup, o.samples, o.calls, t.gpu, t.wall);
    return t;
}
}    // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto o = parse(argc, argv);
        if (o.help)
        {
            usage();
            return 0;
        }
        Luid vkLuid{}, cudaLuid{};
        if (o.vk)
        {
            vkLuid = Vulkan::identify(o.vkDevice);
            verifyLuid(vkLuid, o.expectLuid);
        }
        if (o.cuda)
        {
            cudaLuid = Cuda::identify(o.cudaDevice);
            verifyLuid(cudaLuid, o.expectLuid);
        }
        if (o.vk && o.cuda && vkLuid != cudaLuid) { throw std::runtime_error("Vulkan and CUDA adapter LUIDs do not match"); }
        if (o.devicesOnly) { return 0; }
        if (o.vk) { std::printf("route_pair_vulkan=%d route_batch_vulkan=%d\n", int(o.routeMode == RouteMode::Pair), int(o.routeMode == RouteMode::Batch)); }
        for (const auto& c : cases)
        {
            if (!o.selected.empty() && std::find(o.selected.begin(), o.selected.end(), c.name) == o.selected.end()) { continue; }
            const HostData host(c);
            Sample vk{}, cuda{};
            if (o.vk) { vk = run(Vulkan(o.vkDevice, o.routeMode), c, o, host); }
            if (o.cuda) { cuda = run(Cuda(o.cudaDevice), c, o, host); }
            if (o.vk && o.cuda)
            {
                const double ratio = vk.gpu / cuda.gpu;
                std::printf("comparison case=%s gpu_ratio=%.6f budget=1.10 pass=%d\n", c.name, ratio, int(ratio <= 1.10));
            }
        }
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
