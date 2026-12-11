#include "vkdnn/vkdnn.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace
{
void check(bool condition, const char* label)
{
    if (!condition)
    {
        std::fprintf(stderr, "%s\n", label);
        std::exit(1);
    }
}

struct DeviceBuffer
{
    void* data = nullptr;
    explicit DeviceBuffer(size_t bytes) { check(vkdnnMalloc(&data, bytes) == vkdnnSuccess, "allocate device buffer"); }
    ~DeviceBuffer() { check(vkdnnFree(data) == vkdnnSuccess, "free device buffer"); }
    template <typename T>
    T* as(size_t offset = 0) const { return static_cast<T*>(data) + offset; }
};

template <typename T>
void put(T* dst, const T* src, size_t count)
{
    check(vkdnnMemcpy(dst, src, count * sizeof(T), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload input");
}

template <typename T>
void get(T* dst, const T* src, size_t count)
{
    check(vkdnnMemcpy(dst, src, count * sizeof(T), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download output");
}

void testConversions(vkdnnHandle_t handle)
{
    constexpr std::array<uint32_t, 19> values{ 0, 0x80000000, 0x3f808000, 0x3f818000, 0x3f801000, 0x3f803000,
        0x00008000, 0x00018000, 0x00800000, 0x33000000, 0x33000001, 0x33800000, 0x387fc000,
        0x477fefff, 0x477ff000, 0x7f800000, 0xff800000, 0x7fa00001, 0xffa00001 };
    constexpr std::array<uint16_t, values.size()> bf16{ 0, 0x8000, 0x3f80, 0x3f82, 0x3f80, 0x3f80,
        0, 2, 0x0080, 0x3300, 0x3300, 0x3380, 0x3880, 0x4780, 0x4780, 0x7f80, 0xff80, 0x7fff, 0x7fff };
    constexpr std::array<uint16_t, values.size()> half{ 0, 0x8000, 0x3c04, 0x3c0c, 0x3c00, 0x3c02,
        0, 0, 0, 0, 1, 1, 0x03ff, 0x7bff, 0x7c00, 0x7c00, 0xfc00, 0x7fff, 0x7fff };
    constexpr size_t count = 269;
    constexpr uint16_t guard = 0x2671;
    DeviceBuffer input((count + 1) * sizeof(uint32_t)), narrow((count + 2) * sizeof(uint16_t)), wide((count + 2) * sizeof(uint32_t));
    std::vector<uint32_t> inputBits(count), expanded(count + 2, 0x1789abcd);
    for (size_t i = 0; i < count; ++i) { inputBits[i] = values[i % values.size()]; }
    put(input.as<uint32_t>(1), inputBits.data(), count);
    auto convert = [&](size_t n, const void* src, vkdnnDataType_t srcType, void* dst, vkdnnDataType_t dstType)
    {
        return vkdnnConvertDataEx(handle, n, src, srcType, dst, dstType);
    };
    for (auto format : { VKDNN_DATA_BFLOAT16, VKDNN_DATA_HALF })
    {
        for (size_t offset : { 0u, 1u })
        {
            const auto& expected = format == VKDNN_DATA_BFLOAT16 ? bf16 : half;
            std::vector<uint16_t> packed(count + 2, guard);
            put(narrow.as<uint16_t>(), packed.data(), packed.size());
            put(wide.as<uint32_t>(), expanded.data(), expanded.size());
            check(convert(count, input.as<uint32_t>(1), VKDNN_DATA_FLOAT, narrow.as<uint16_t>(offset), format) == VKDNN_STATUS_SUCCESS, "narrow conversion");
            check(convert(count, narrow.as<uint16_t>(offset), format, wide.as<uint32_t>(1), VKDNN_DATA_FLOAT) == VKDNN_STATUS_SUCCESS, "wide conversion");
            std::vector<uint32_t> read(expanded.size());
            get(packed.data(), narrow.as<uint16_t>(), packed.size());
            get(read.data(), wide.as<uint32_t>(), read.size());
            for (size_t i = 0; i < count; ++i)
            {
                const size_t j = i % values.size();
                check(packed[i + offset] == expected[j], "incorrect rounded 16-bit value");
                if (format == VKDNN_DATA_BFLOAT16) { check(read[i + 1] == uint32_t(bf16[j]) << 16, "BF16 expansion is not bit exact"); }
                else if (j == 1 || j == 11 || j == 12) { check(read[i + 1] == values[j], "FP16 signed zero or subnormal expansion"); }
            }
            check((!offset || packed.front() == guard) && packed[count + offset] == guard, "narrow conversion overwrote neighboring halfword");
            check(read.front() == expanded.front() && read.back() == expanded.back(), "wide conversion overwrote neighboring elements");
        }
    }
    check(convert(0, nullptr, VKDNN_DATA_HALF, nullptr, VKDNN_DATA_FLOAT) == VKDNN_STATUS_SUCCESS, "empty conversion");
    check(convert(2, narrow.as<uint16_t>(1), VKDNN_DATA_HALF, narrow.as<uint16_t>(2), VKDNN_DATA_BFLOAT16) == VKDNN_STATUS_NOT_SUPPORTED, "overlapping conversion");
    constexpr std::array<uint16_t, 2> halfSeed{ 0x3c00, 0x8000 };
    put(narrow.as<uint16_t>(), halfSeed.data(), halfSeed.size());
    check(convert(2, narrow.as<uint16_t>(), VKDNN_DATA_HALF, narrow.as<uint16_t>(2), VKDNN_DATA_BFLOAT16) == VKDNN_STATUS_SUCCESS, "disjoint narrow conversion");
    check(convert(1, narrow.as<uint16_t>(3), VKDNN_DATA_BFLOAT16, narrow.as<uint16_t>(), VKDNN_DATA_HALF) == VKDNN_STATUS_SUCCESS, "reverse narrow conversion");
    uint16_t back = 0;
    get(&back, narrow.as<uint16_t>(), 1);
    check(back == 0x8000, "round trip between half formats");
    check(convert(1, input.data, VKDNN_DATA_DOUBLE, narrow.data, VKDNN_DATA_HALF) == VKDNN_STATUS_NOT_SUPPORTED, "unsupported conversion type");
    check(convert(count + 1, input.as<uint32_t>(1), VKDNN_DATA_FLOAT, narrow.data, VKDNN_DATA_HALF) == VKDNN_STATUS_BAD_PARAM, "out-of-bounds conversion");
    DeviceBuffer one(sizeof(uint16_t));
    check(convert(1, input.as<uint32_t>(2), VKDNN_DATA_FLOAT, one.data, VKDNN_DATA_BFLOAT16) == VKDNN_STATUS_SUCCESS, "last word in odd allocation");
    get(&back, one.as<uint16_t>(), 1);
    check(back == 0x8000, "padded descriptor did not write final halfword");
}

void testWideConversionEdges(vkdnnHandle_t handle)
{
    constexpr size_t count = 256, srcOffset = 3, dstOffset = 2;
    constexpr uint32_t guard = 0x1789abcdu;
    constexpr std::array<uint16_t, 8> fp16{ 0x0001, 0x83ff, 0x8000, 0x7c00, 0xfc00, 0x7c01, 0xfe00, 0x3c00 };
    constexpr std::array<uint32_t, fp16.size()> fp32FromFp16{ 0x33800000, 0xb87fc000, 0x80000000, 0x7f800000, 0xff800000,
        0x7fffffff, 0x7fffffff, 0x3f800000 };
    constexpr std::array<uint16_t, 8> bf16{ 0x0001, 0x807f, 0x8000, 0x7f80, 0xff80, 0x7f81, 0xffc0, 0x3f80 };
    std::array<uint16_t, count + srcOffset> packed{};
    std::array<uint32_t, count + dstOffset + 1> initial, read{};
    initial.fill(guard);
    DeviceBuffer source(sizeof(packed)), destination(sizeof(read));
    for (const auto format : { VKDNN_DATA_HALF, VKDNN_DATA_BFLOAT16 })
    {
        const auto& seed = format == VKDNN_DATA_HALF ? fp16 : bf16;
        for (size_t i = 0; i < count; ++i) { packed[srcOffset + i] = seed[i % seed.size()]; }
        put(source.as<uint16_t>(), packed.data(), packed.size());
        put(destination.as<uint32_t>(), initial.data(), initial.size());
        // The odd start makes 256 elements span 129 words, requiring an extra workgroup.
        check(vkdnnConvertDataEx(handle, count, source.as<uint16_t>(srcOffset), format, destination.as<uint32_t>(dstOffset), VKDNN_DATA_FLOAT)
                == VKDNN_STATUS_SUCCESS,
            "wide conversion across packed workgroup boundary");
        get(read.data(), destination.as<uint32_t>(), read.size());
        for (size_t i = 0; i < count; ++i)
        {
            const auto j = i % seed.size();
            const auto expected = format == VKDNN_DATA_HALF ? fp32FromFp16[j] : uint32_t(bf16[j]) << 16;
            check(read[dstOffset + i] == expected, "incorrect widened bits at odd source offset");
        }
        for (size_t i = 0; i < dstOffset; ++i) { check(read[i] == guard, "wide conversion overwrote prefix"); }
        check(read.back() == guard, "wide conversion overwrote suffix");
    }
}

void testAlignedBf16Widening(vkdnnHandle_t handle)
{
    constexpr uint32_t count = 65538, srcOffset = 2, dstOffset = 4, guard = 0x1789abcdu;
    std::vector<uint16_t> narrow(count + srcOffset);
    std::vector<uint32_t> wide(count + dstOffset + 2, guard);
    DeviceBuffer src(narrow.size() * sizeof(uint16_t)), dst(wide.size() * sizeof(uint32_t));
    for (uint32_t i = 0; i < count; ++i) { narrow[srcOffset + i] = uint16_t(i); }
    put(src.as<uint16_t>(), narrow.data(), narrow.size());
    put(dst.as<uint32_t>(), wide.data(), wide.size());
    check(vkdnnConvertDataEx(handle, count, src.as<uint16_t>(srcOffset), VKDNN_DATA_BFLOAT16,
              dst.as<uint32_t>(dstOffset), VKDNN_DATA_FLOAT)
            == VKDNN_STATUS_SUCCESS,
        "aligned BF16 widening dispatch");
    get(wide.data(), dst.as<uint32_t>(), wide.size());
    for (uint32_t i = 0; i < count; ++i)
    {
        check(wide[dstOffset + i] == (uint32_t(narrow[srcOffset + i]) << 16), "aligned BF16 widening bits");
    }
    for (uint32_t i = 0; i < dstOffset; ++i) { check(wide[i] == guard, "aligned BF16 widening prefix"); }
    check(wide[dstOffset + count] == guard && wide.back() == guard, "aligned BF16 widening suffix");
}

void testCrossEntropy(vkdnnHandle_t handle, size_t count = 259, size_t offset = 1, bool extended = false)
{
    constexpr float guard = -125;
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 10> samples{ 0.0f, 1.0f, -0.5f, 1.5f, inf, -inf, nan, 0.125f, 0.75f, 0.995f };
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float normal = std::numeric_limits<float>::min();
    const std::array<float, 9> edges{ -0.0f, tiny, -tiny, normal, -normal, normal - tiny, 1.0f - 0x1p-24f, 1.0f + 0x1p-23f, 1.25f };
    std::vector<float> x(count), y(count), got(count + offset + 1), guarded(got.size(), guard);
    for (size_t i = 0; i < count; ++i)
    {
        x[i] = samples[i % samples.size()];
        if (extended && (i / samples.size()) % 2 == 1) { x[i] = edges[i % edges.size()]; }
        if (extended && i % 14 == 11) { x[i] = tiny; }
        y[i] = float(i % 13) / 12;
        if (extended && i == 165) { x[i] = normal; }
        if (extended && i % 31 == 14) { y[i] = -0.0f; }
        if (extended && i % 31 == 15) { y[i] = nan; }
        if (extended && i % 31 == 16) { y[i] = inf; }
    }
    const size_t bytes = got.size() * sizeof(float);
    DeviceBuffer prediction(bytes), target(bytes), output(bytes);
    auto* a = prediction.as<float>(offset);
    auto* b = target.as<float>(offset);
    for (int binary : { 0, 1 })
    {
        std::vector<std::array<float, 2>> configs{ { 0.0f, -2.25f }, { 0.125f, 0.0f }, { 0.125f, 0.75f } };
        if (extended)
        {
            configs.insert(configs.end(), { { -0.0f, 2.25f }, { 0.125f, -0.0f }, { tiny, 0.5f }, { -normal, 0.5f }, { -1.0f, -0.5f }, { nan, 1.0f } });
        }
        for (const auto& config : configs)
        {
            const float bias = config[0], scale = config[1];
            for (int alias = 0; alias < (extended ? 3 : 1); ++alias)
            {
                put(prediction.as<float>(), guarded.data(), guarded.size());
                put(target.as<float>(), guarded.data(), guarded.size());
                put(output.as<float>(), guarded.data(), guarded.size());
                put(a, x.data(), count);
                put(b, y.data(), count);
                auto* dst = binary ? b : output.as<float>(offset);
                if (extended)
                {
                    if (alias == 0) { dst = output.as<float>(offset); }
                    if (alias == 1) { dst = a; }
                    if (alias == 2) { dst = b; }
                }
                check(vkdnnCrossEntropyForwardEx(handle, count, a, b, dst, bias, scale, binary) == VKDNN_STATUS_SUCCESS, "cross entropy dispatch");
                get(got.data(), dst - offset, got.size());
                for (size_t i = 0; i < offset; ++i) { check(got[i] == guard, "loss overwrote prefix"); }
                check(got.back() == guard, "loss overwrote suffix");
                for (size_t i = 0; i < count; ++i)
                {
                    const float first = std::log(x[i] + bias);
                    float expected = (-scale * y[i]) * first;
                    if (binary) { expected = -scale * (y[i] * first + (1 - y[i]) * std::log((1 - x[i]) + bias)); }
                    const auto value = got[i + offset];
                    bool equal;
                    if (std::isnan(expected)) { equal = std::isnan(value); }
                    else if (!std::isfinite(expected) || expected == 0) { equal = value == expected && std::signbit(value) == std::signbit(expected); }
                    else
                    {
                        equal = std::abs(value - expected) < 2e-5f;
                    }
                    if (!equal)
                    {
                        std::fprintf(stderr, "count=%zu offset=%zu binary=%d bias=%a scale=%a loss[%zu] x=%a y=%a: got %.9g, expected %.9g\n", count, offset, binary, bias, scale, i, x[i], y[i], value, expected);
                        std::exit(1);
                    }
                }
            }
        }
    }
    check(vkdnnCrossEntropyForwardEx(handle, 0, nullptr, nullptr, nullptr, 0, 0, 1) == VKDNN_STATUS_SUCCESS, "empty cross entropy");
    check(vkdnnCrossEntropyForwardEx(handle, count, a, b, a + 1, 0, 1, 0) == VKDNN_STATUS_NOT_SUPPORTED, "overlapping loss output");
    check(vkdnnCrossEntropyForwardEx(handle, count, a, b, a, 0, 1, 2) == VKDNN_STATUS_BAD_PARAM, "invalid loss mode");
}

void testCrossEntropyBenchmarkInput(vkdnnHandle_t handle, size_t count)
{
    std::vector<float> x(count + 1), y(count + 1), aligned(count), scalar(count);
    uint32_t state = 0x12a558c7u;
    for (size_t i = 0; i < count; ++i)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float sample = (static_cast<float>(state >> 16) + 0.5f - 32768.0f) * (1.0f / 32768.0f);
        x[i] = 0.5f + sample * 0.25f;
        y[i] = float(i & 1u);
    }
    const size_t bytes = x.size() * sizeof(float);
    DeviceBuffer prediction(bytes), target(bytes), output(bytes);
    for (int binary : { 0, 1 })
    {
        for (size_t offset : { 0u, 1u })
        {
            auto* a = prediction.as<float>(offset);
            auto* b = target.as<float>(offset);
            auto* dst = output.as<float>(offset);
            put(a, x.data(), count);
            put(b, y.data(), count);
            check(vkdnnCrossEntropyForwardEx(handle, count, a, b, dst, 0.001f, 0.5f, binary) == VKDNN_STATUS_SUCCESS, "benchmark loss dispatch");
            get((offset ? scalar : aligned).data(), dst, count);
        }
        check(std::memcmp(aligned.data(), scalar.data(), count * sizeof(float)) == 0, "benchmark loss changed scalar result bits");
    }
}

void testColumnPrimitives()
{
    const std::array<uint16_t, 6> seed{ 0x1001, 0x2002, 0x3003, 0x4004, 0x5005, 0x6006 };
    constexpr int row = 3, columns = 5;
    DeviceBuffer storage(row * columns * sizeof(uint16_t));
    auto* p = storage.as<uint16_t>();
    put(p, seed.data(), seed.size());
    for (int i = 2; i < columns;)
    {
        const int next = i < columns - i ? i : columns - i;
        check(vkdnnMemcpy(p + row * i, p, row * next * sizeof(uint16_t), vkdnnMemcpyDeviceToDevice) == vkdnnSuccess, "repeat device columns");
        i += next;
    }
    std::array<uint16_t, row * columns> copied{};
    get(copied.data(), p, copied.size());
    for (size_t i = 0; i < copied.size(); ++i) { check(copied[i] == seed[i % seed.size()], "repeated column mismatch"); }
    vkblasHandle_t blas{};
    check(vkblasCreate(&blas) == VKBLAS_STATUS_SUCCESS, "create BLAS handle");
    const std::array<float, 9> data{ 11, 22, 33, -1, 2, -3, -4, -5, -6 };
    DeviceBuffer values(data.size() * sizeof(float));
    put(values.as<float>(), data.data(), data.size());
    float factor = -2, result = 0;
    check(vkblasSscal(blas, row, &factor, values.as<float>(row), 1) == VKBLAS_STATUS_SUCCESS, "scale column");
    check(vkblasSasum(blas, row, values.as<float>(row), 1, &result) == VKBLAS_STATUS_SUCCESS && result == 12, "column absolute sum");
    std::array<float, 9> scaled{};
    get(scaled.data(), values.as<float>(), scaled.size());
    check(scaled == std::array<float, 9>{ 11, 22, 33, 2, -4, 6, -4, -5, -6 }, "only target column should be scaled");
    check(vkblasDestroy(blas) == VKBLAS_STATUS_SUCCESS, "destroy BLAS handle");
}
}    //namespace

int main()
{
    int count = 0;
    if (vkdnnGetDeviceCount(&count) != vkdnnSuccess || !count) { return 77; }
    check(vkdnnSetDevice(0) == vkdnnSuccess, "select Vulkan device");
    vkdnnHandle_t handle{};
    check(vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS, "create DNN handle");
    for (auto mode : { vkdnnExecutionAsynchronous, vkdnnExecutionSynchronous })
    {
        check(vkdnnSetExecutionMode(mode) == vkdnnSuccess, "set execution mode");
        testConversions(handle);
        testWideConversionEdges(handle);
        testAlignedBf16Widening(handle);
        testCrossEntropy(handle);
        testCrossEntropy(handle, 524, 4, true);
        testCrossEntropy(handle, 524, 1, true);
        testCrossEntropy(handle, 525, 4, true);
        testCrossEntropyBenchmarkInput(handle, 50 * 50 * 16 * 16);
        testCrossEntropyBenchmarkInput(handle, 50 * 50 * 32 * 32);
        testColumnPrimitives();
    }
    check(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS, "destroy DNN handle");
    std::puts("PASS: packed conversion, FP32 probability losses and column primitives in both execution modes");
}
