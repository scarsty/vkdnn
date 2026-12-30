#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define REQUIRE(condition) \
    do \
    { \
        if (!(condition)) \
        { \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
            std::exit(1); \
        } \
    } while (0)
#define OK(call) REQUIRE((call) == VKBLAS_STATUS_SUCCESS)
#define RT(call) REQUIRE((call) == vkdnnSuccess)

static float decodeBf16(uint16_t value)
{
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static void bf16Numerical(vkblasHandle_t handle, vkblasOperation_t ta, vkblasOperation_t tb,
    int m, int n, int k, int batches, bool aligned, float beta, float alpha = 0.75f)
{
    const int offset = aligned ? 0 : 1;
    const int lda = (ta == VKBLAS_OP_N ? m : k) + offset;
    const int ldb = (tb == VKBLAS_OP_N ? k : n) + 2 * offset;
    const int ldc = m + 3 * offset;
    const int strideA = batches == 1 || !aligned ? 0 : lda * (ta == VKBLAS_OP_N ? k : m);
    const int strideB = ldb * (tb == VKBLAS_OP_N ? n : k) + offset;
    const int strideC = ldc * n + offset;
    std::vector<uint16_t> a(offset + lda * (ta == VKBLAS_OP_N ? k : m) + (batches - 1) * strideA);
    std::vector<uint16_t> b(offset + strideB * batches);
    std::vector<float> c(offset + strideC * batches, -123.0f);
    std::mt19937 rng(412);
    auto fill = [&](auto& values)
    {
        for (auto& v : values) { v = uint16_t((rng() & 0x8000) | (0x3c00 + rng() % 0x180)); }
    };
    fill(a);
    fill(b);
    if (beta == 0)
    {
        for (int batch = 0; batch < batches; ++batch)
        {
            for (int col = 0; col < n; ++col)
            {
                std::fill_n(c.begin() + offset + batch * strideC + col * ldc, m, std::numeric_limits<float>::quiet_NaN());
            }
        }
    }
    auto roundBf16 = [](float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    };
    std::vector<uint16_t> narrow(c.size());
    std::transform(c.begin(), c.end(), narrow.begin(), roundBf16);
    auto expected = c;
    for (int batch = 0; batch < batches; ++batch)
    {
        for (int col = 0; col < n; ++col)
        {
            for (int row = 0; row < m; ++row)
            {
                double sum = 0;
                for (int j = 0; j < k; ++j)
                {
                    int ai = ta == VKBLAS_OP_N ? row + j * lda : j + row * lda;
                    int bi = tb == VKBLAS_OP_N ? j + col * ldb : col + j * ldb;
                    sum += double(decodeBf16(a[offset + batch * strideA + ai])) * decodeBf16(b[offset + batch * strideB + bi]);
                }
                int ci = offset + batch * strideC + row + col * ldc;
                expected[ci] = float(alpha * sum);
                if (beta != 0) { expected[ci] += beta * c[ci]; }
            }
        }
    }
    void *da = nullptr, *db = nullptr, *dc = nullptr;
    RT(vkMalloc(&da, a.size() * 2));
    RT(vkMalloc(&db, b.size() * 2));
    RT(vkMalloc(&dc, c.size() * 4));
    RT(vkMemcpy(da, a.data(), a.size() * 2, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(db, b.data(), b.size() * 2, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(dc, c.data(), c.size() * 4, vkdnnMemcpyHostToDevice));
    const auto* av = static_cast<uint16_t*>(da) + offset;
    const auto* bv = static_cast<uint16_t*>(db) + offset;
    auto* cv = static_cast<float*>(dc) + offset;
    if (batches == 1)
    {
        OK(vkblasGemmEx(handle, ta, tb, m, n, k, &alpha, av, VKDNN_DATA_BFLOAT16, lda, bv, VKDNN_DATA_BFLOAT16, ldb,
            &beta, cv, VKDNN_DATA_FLOAT, ldc, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
    }
    else
    {
        OK(vkblasGemmStridedBatchedEx(handle, ta, tb, m, n, k, &alpha, av, VKDNN_DATA_BFLOAT16, lda, strideA, bv, VKDNN_DATA_BFLOAT16,
            ldb, strideB, &beta, cv, VKDNN_DATA_FLOAT, ldc, strideC, batches, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
    }
    RT(vkMemcpy(c.data(), dc, c.size() * 4, vkdnnMemcpyDeviceToHost));
    for (size_t i = 0; i < c.size(); ++i)
    {
        if (expected[i] == -123.0f) { REQUIRE(c[i] == expected[i]); }
        else
        {
            REQUIRE(std::abs(c[i] - expected[i]) < 1e-6f + std::abs(expected[i]) * 1e-6f);
        }
    }
    RT(vkFree(dc));
    RT(vkMalloc(&dc, narrow.size() * sizeof(uint16_t)));
    RT(vkMemcpy(dc, narrow.data(), narrow.size() * sizeof(uint16_t), vkdnnMemcpyHostToDevice));
    auto* output = static_cast<uint16_t*>(dc) + offset;
    if (batches == 1)
    {
        OK(vkblasGemmEx(handle, ta, tb, m, n, k, &alpha, av, VKDNN_DATA_BFLOAT16, lda, bv, VKDNN_DATA_BFLOAT16, ldb,
            &beta, output, VKDNN_DATA_BFLOAT16, ldc, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
    }
    else
    {
        OK(vkblasGemmStridedBatchedEx(handle, ta, tb, m, n, k, &alpha, av, VKDNN_DATA_BFLOAT16, lda, strideA, bv, VKDNN_DATA_BFLOAT16,
            ldb, strideB, &beta, output, VKDNN_DATA_BFLOAT16, ldc, strideC, batches, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
    }
    RT(vkMemcpy(narrow.data(), dc, narrow.size() * sizeof(uint16_t), vkdnnMemcpyDeviceToHost));
    for (size_t i = 0; i < c.size(); ++i) { REQUIRE(narrow[i] == roundBf16(c[i])); }
    RT(vkFree(dc));
    RT(vkFree(db));
    RT(vkFree(da));
}

// Check the short last panel as well as the short-K fallback. Two outer products give an exact reference.
template <int m, int n, int k, bool transposeB = false, bool packed = transposeB, bool transposeA = false>
static void panelEdges(vkblasHandle_t handle)
{
    constexpr int lda = packed ? m : m + 4, ldb = transposeB ? n : (packed ? k : k + 4), ldc = packed ? m : m + 4;
    constexpr int columnsB = transposeB ? k : n;
    constexpr float alpha = packed ? 1.f : -0.5f;
    std::vector<float> a(4 + lda * k, 0.f), b(4 + ldb * columnsB, 0.f), c(4 + ldc * n);
    for (int i = 0; i < m; ++i)
    {
        a[4 + i] = float(i + 1);
        a[4 + i + (k - 1) * lda] = 1.f;
    }
    for (int j = 0; j < n; ++j)
    {
        b[4 + (transposeB ? j : j * ldb)] = 1.f;
        b[4 + (transposeB ? j + (k - 1) * ldb : j * ldb + k - 1)] = float(-1024 * j);
    }
    // Weight all interior positions in packed panels so dropped or repeated K ranges affect the exact integer result.
    int interior = 0;
    if constexpr (packed)
    {
        for (int q = 1; q < k - 1; ++q)
        {
            const int weight = 1 + q % 7;
            std::fill_n(a.begin() + 4 + q * lda, m, 1.f);
            if constexpr (transposeB) { std::fill_n(b.begin() + 4 + q * ldb, n, float(weight)); }
            interior += weight;
        }
        if constexpr (!transposeB)
        {
            for (int j = 0; j < n; ++j)
            {
                for (int q = 1; q < k - 1; ++q) { b[4 + q + j * ldb] = float(1 + q % 7); }
            }
        }
    }
    if constexpr (transposeA)
    {
        static_assert(packed);
        for (int row = 0; row < m; ++row)
        {
            auto first = a.begin() + 4 + row * k;
            std::fill_n(first, k, 1.f);
            *first = float(row + 1);
        }
    }
    void *da = nullptr, *db = nullptr, *dc = nullptr;
    RT(vkMalloc(&da, a.size() * sizeof(float)));
    RT(vkMalloc(&db, b.size() * sizeof(float)));
    RT(vkMalloc(&dc, c.size() * sizeof(float)));
    RT(vkMemcpy(da, a.data(), a.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(db, b.data(), b.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    for (float beta : { -0.f, 0.25f })
    {
        std::fill(c.begin(), c.end(), 8.f);
        if (beta == 0)
        {
            for (int j = 0; j < n; ++j) { std::fill_n(c.begin() + 4 + j * ldc, m, std::numeric_limits<float>::quiet_NaN()); }
        }
        RT(vkMemcpy(dc, c.data(), c.size() * sizeof(float), vkdnnMemcpyHostToDevice));
        OK(vkblasSgemm(handle, transposeA ? VKBLAS_OP_T : VKBLAS_OP_N, transposeB ? VKBLAS_OP_T : VKBLAS_OP_N, m, n, k, &alpha, static_cast<float*>(da) + 4, transposeA ? k : lda, static_cast<float*>(db) + 4, ldb, &beta, static_cast<float*>(dc) + 4, ldc));
        RT(vkMemcpy(c.data(), dc, c.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < 4; ++i) { REQUIRE(c[i] == 8.f); }
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < m; ++i) { REQUIRE(c[4 + j * ldc + i] == alpha * float(i + 1 - 1024 * j + interior) + beta * 8.f); }
            for (int i = m; i < ldc; ++i) { REQUIRE(c[4 + j * ldc + i] == 8.f); }
        }
    }
    RT(vkFree(dc));
    RT(vkFree(db));
    RT(vkFree(da));
}

static void bf16LongReduction(vkblasHandle_t handle, bool transposeB, int size)
{
    const int m = size, k = size, lda = m + 8, ldc = m + 4;
    const int n = transposeB ? 1024 : size, ldb = (transposeB ? n : k) + 8;
    std::vector<uint16_t> a(8 + lda * k, 0), b(8 + ldb * (transposeB ? k : n), 0);
    // Signed outer products at the first and last reduction positions expose missing panels.
    for (int i = 0; i < m; ++i)
    {
        a[8 + i] = i % 2 ? 0xbf80 : 0x3f80;
        a[8 + i + (k - 1) * lda] = 0x4000;
    }
    for (int j = 0; j < n; ++j)
    {
        const int first = 8 + (transposeB ? j : j * ldb);
        b[first] = 0x3f80;
        b[first + (k - 1) * (transposeB ? ldb : 1)] = j % 3 ? 0xbf80 : 0x3f80;
    }
    void *da = nullptr, *db = nullptr, *dc = nullptr;
    std::vector<float> c(4 + ldc * n);
    RT(vkMalloc(&da, a.size() * 2));
    RT(vkMalloc(&db, b.size() * 2));
    RT(vkMalloc(&dc, c.size() * 4));
    RT(vkMemcpy(da, a.data(), a.size() * 2, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(db, b.data(), b.size() * 2, vkdnnMemcpyHostToDevice));
    constexpr float alpha = -0.75f;
    for (float beta : { -0.f, 0.25f })
    {
        std::fill(c.begin(), c.end(), 8.f);
        if (beta == 0)
        {
            for (int j = 0; j < n; ++j) { std::fill_n(c.begin() + 4 + j * ldc, m, std::numeric_limits<float>::quiet_NaN()); }
        }
        RT(vkMemcpy(dc, c.data(), c.size() * 4, vkdnnMemcpyHostToDevice));
        OK(vkblasGemmEx(handle, VKBLAS_OP_N, transposeB ? VKBLAS_OP_T : VKBLAS_OP_N, m, n, k, &alpha, static_cast<uint16_t*>(da) + 8, VKDNN_DATA_BFLOAT16, lda,
            static_cast<uint16_t*>(db) + 8, VKDNN_DATA_BFLOAT16, ldb, &beta, static_cast<float*>(dc) + 4, VKDNN_DATA_FLOAT, ldc, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT));
        RT(vkMemcpy(c.data(), dc, c.size() * 4, vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < 4; ++i) { REQUIRE(c[i] == 8.f); }
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < m; ++i)
            {
                float dot = (i % 2 ? -1.f : 1.f) + (j % 3 ? -2.f : 2.f);
                REQUIRE(c[4 + j * ldc + i] == alpha * dot + beta * 8.f);
            }
            for (int i = m; i < ldc; ++i) { REQUIRE(c[4 + j * ldc + i] == 8.f); }
        }
    }
    RT(vkFree(dc));
    RT(vkFree(db));
    RT(vkFree(da));
}

static void bf16Validation(vkblasHandle_t handle)
{
    void *in = nullptr, *out = nullptr;
    RT(vkMalloc(&in, 2));
    RT(vkMalloc(&out, 4));
    uint16_t a = 0x3f80;
    RT(vkMemcpy(in, &a, sizeof(a), vkdnnMemcpyHostToDevice));
    float one = 1.f, zero = -0.f, result;
    auto call = [&](int k, const float* alpha, const void* av, void* cv, vkdnnDataType_t bType)
    {
        return vkblasGemmEx(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1, 1, k, alpha, av, VKDNN_DATA_BFLOAT16, 1, av, bType, 1,
            &zero, cv, VKDNN_DATA_FLOAT, 1, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT);
    };
    OK(call(1, &one, in, out, VKDNN_DATA_BFLOAT16));
    RT(vkMemcpy(&result, out, sizeof(result), vkdnnMemcpyDeviceToHost));
    REQUIRE(result == 1.f);
    REQUIRE(call(1, &one, in, out, VKDNN_DATA_HALF) == VKBLAS_STATUS_NOT_SUPPORTED);
    REQUIRE(call(1, &one, out, out, VKDNN_DATA_BFLOAT16) == VKBLAS_STATUS_NOT_SUPPORTED);
    REQUIRE(call(1, &one, static_cast<char*>(out) + 1, out, VKDNN_DATA_BFLOAT16) == VKBLAS_STATUS_INVALID_VALUE);
    OK(call(1, &zero, nullptr, out, VKDNN_DATA_BFLOAT16));
    OK(call(0, nullptr, nullptr, out, VKDNN_DATA_BFLOAT16));
    RT(vkMemcpy(&result, out, sizeof(result), vkdnnMemcpyDeviceToHost));
    REQUIRE(result == 0.f);
    RT(vkFree(out));
    RT(vkFree(in));
}

static void asynchronous(vkblasHandle_t handle)
{
    REQUIRE(vkSetExecutionMode(static_cast<vkdnnExecutionMode>(99)) == vkdnnErrorInvalidValue);
    RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
    float identity[] = { 1, 0, 0, 1 };
    float input[] = { 1, 2, 3, 4 };
    void *weights = nullptr, *first = nullptr, *second = nullptr;
    RT(vkMalloc(&weights, sizeof(identity)));
    RT(vkMalloc(&first, sizeof(input)));
    RT(vkMalloc(&second, sizeof(input)));
    RT(vkMemcpy(weights, identity, sizeof(identity), vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(first, input, sizeof(input), vkdnnMemcpyHostToDevice));
    float alpha = 0.99f, beta = 0;
    for (int iteration = 0; iteration < 97; ++iteration)
    {
        OK(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &alpha,
            static_cast<float*>(weights), 2, static_cast<float*>(first), 2,
            &beta, static_cast<float*>(second), 2));
        std::swap(first, second);
    }
    float sum = 0;
    OK(vkblasSasum(handle, 4, static_cast<float*>(first), 1, &sum));
    REQUIRE(std::abs(sum - 10 * std::pow(double(alpha), 97)) < 1e-4);
    RT(vkMemcpy(second, first, sizeof(input), vkdnnMemcpyDeviceToDevice));
    OK(vkblasSscal(handle, 4, &alpha, static_cast<float*>(second), 1));
    RT(vkMemcpy(input, second, sizeof(input), vkdnnMemcpyDeviceToHost));
    for (int index = 0; index < 4; ++index)
    {
        REQUIRE(std::abs(input[index] - (index + 1) * std::pow(double(alpha), 98)) < 1e-4);
    }
    OK(vkblasSscal(handle, 4, &alpha, static_cast<float*>(first), 1));
    RT(vkFree(first));
    OK(vkblasSscal(handle, 4, &alpha, static_cast<float*>(second), 1));
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    RT(vkDeviceSynchronize());
    RT(vkFree(second));
    RT(vkFree(weights));
    std::puts("PASS: asynchronous dependent GEMM, slot reuse, reduction, copy, free and mode transition");
}

static void numerical(vkblasHandle_t handle, vkblasOperation_t ta, vkblasOperation_t tb,
    int m, int n, int k, float alpha, float beta, bool aligned = false, bool packed = false)
{
    int ar = ta == VKBLAS_OP_N ? m : k, ac = ta == VKBLAS_OP_N ? k : m;
    int br = tb == VKBLAS_OP_N ? k : n, bc = tb == VKBLAS_OP_N ? n : k;
    int lda = packed ? ar : ar + 3, ldb = packed ? br : br + 5, ldc = packed ? m : m + 7;
    if (aligned)
    {
        lda = (lda + 3) / 4 * 4;
        ldb = (ldb + 3) / 4 * 4;
        ldc = (ldc + 3) / 4 * 4;
    }
    const size_t prefix = aligned ? 4 : 3;
    std::vector<float> a(prefix + size_t(lda) * ac + 2), b(prefix + size_t(ldb) * bc + 2);
    std::vector<float> c(prefix + size_t(ldc) * n + 2, -123.0f);
    std::mt19937 generator(20261201);
    std::uniform_real_distribution<float> random(-0.125f, 0.125f);
    for (auto& value : a) { value = random(generator); }
    for (auto& value : b) { value = random(generator); }
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < m; ++row)
        {
            if (beta == 0) { c[prefix + row + col * ldc] = std::numeric_limits<float>::quiet_NaN(); }
            else if (ta == VKBLAS_OP_N && tb == VKBLAS_OP_N && (m == 128 || m == 1024) && n == 50) { c[prefix + row + col * ldc] = random(generator); }
            else
            {
                c[prefix + row + col * ldc] = float(row - col) / 3;
            }
        }
    }
    auto reference = c;
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < m; ++row)
        {
            double sum = 0;
            if (alpha != 0)
            {
                for (int j = 0; j < k; ++j)
                {
                    size_t ai = ta == VKBLAS_OP_N ? row + j * lda : j + row * lda;
                    size_t bi = tb == VKBLAS_OP_N ? j + col * ldb : col + j * ldb;
                    sum += double(a[prefix + ai]) * b[prefix + bi];
                }
            }
            size_t index = prefix + row + col * ldc;
            double value = k == 0 ? 0 : double(alpha) * sum;
            if (beta != 0) { value += double(beta) * c[index]; }
            reference[index] = float(value);
        }
    }
    void *da = nullptr, *db = nullptr, *dc = nullptr;
    RT(vkMalloc(&da, a.size() * 4));
    RT(vkMalloc(&db, b.size() * 4));
    RT(vkMalloc(&dc, c.size() * 4));
    RT(vkMemcpy(da, a.data(), a.size() * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(db, b.data(), b.size() * 4, vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(dc, c.data(), c.size() * 4, vkdnnMemcpyHostToDevice));
    const float* ap = nullptr;
    const float* bp = nullptr;
    if (alpha != 0 && k)
    {
        ap = static_cast<float*>(da) + prefix;
        bp = static_cast<float*>(db) + prefix;
    }
    const float* alphaPointer = k == 0 ? nullptr : &alpha;
    OK(vkblasSgemm(handle, ta, tb, m, n, k, alphaPointer, ap, lda, bp, ldb, &beta, static_cast<float*>(dc) + prefix, ldc));
    RT(vkMemcpy(c.data(), dc, c.size() * 4, vkdnnMemcpyDeviceToHost));
    for (size_t i = 0; i < c.size(); ++i)
    {
        if (!(std::abs(c[i] - reference[i]) <= 4e-5f * std::max(1.f, std::abs(reference[i]))))
        {
            std::fprintf(stderr, "index %zu: %g vs %g\n", i, c[i], reference[i]);
            REQUIRE(false);
        }
    }
    RT(vkFree(da));
    RT(vkFree(db));
    RT(vkFree(dc));
}

static void reductions(vkblasHandle_t handle)
{
    for (int count : { 1, 255, 256, 257, 65537 })
    {
        for (int stride : { 1, 3 })
        {
            std::vector<float> values(size_t(count) * stride + 3, -99);
            double expectedSum = 0, expectedDot = 0;
            for (int index = 0; index < count; ++index)
            {
                float value = float(index % 17 - 8) / 4;
                values[3 + size_t(index) * stride] = value;
                expectedSum += std::abs(value);
                expectedDot += double(value) * value;
            }
            void* allocation = nullptr;
            RT(vkMalloc(&allocation, values.size() * sizeof(float)));
            RT(vkMemcpy(allocation, values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice));
            auto view = static_cast<float*>(allocation) + 3;
            float actual = -1;
            OK(vkblasSasum(handle, count, view, stride, &actual));
            REQUIRE(std::abs(actual - expectedSum) <= 1e-5 * std::max(1.0, expectedSum));
            OK(vkblasSdot(handle, count, view, stride, view, stride, &actual));
            REQUIRE(std::abs(actual - expectedDot) <= 1e-5 * std::max(1.0, expectedDot));
            REQUIRE(vkblasSasum(handle, count, nullptr, stride, &actual) == VKBLAS_STATUS_INVALID_VALUE);
            REQUIRE(vkblasSdot(handle, count, view, stride, nullptr, stride, &actual) == VKBLAS_STATUS_INVALID_VALUE);
            REQUIRE(vkblasSasum(handle, count, view, stride, nullptr) == VKBLAS_STATUS_INVALID_VALUE);
            OK(vkblasSasum(handle, 0, nullptr, 1, &actual));
            REQUIRE(actual == 0);
            RT(vkFree(allocation));
        }
    }
    std::puts("Native Vulkan asum/dot reductions passed");
}

static void scaling(vkblasHandle_t handle)
{
    for (int n : { 1, 19, 257, 65537 })
    {
        for (int incx : { 1, 3 })
        {
            const size_t prefix = 3;
            size_t extent = size_t(n - 1) * incx + 1;
            std::vector<float> original(prefix + extent + 2, -123.f);
            for (int i = 0; i < n; ++i) { original[prefix + size_t(i) * incx] = float(i % 17 - 8) / 4; }
            for (float alpha : { -2.f, 0.f, 1.f, 0.7f })
            {
                auto actual = original;
                auto expected = original;
                for (int i = 0; i < n; ++i) { expected[prefix + size_t(i) * incx] *= alpha; }
                void* device = nullptr;
                RT(vkMalloc(&device, actual.size() * sizeof(float)));
                RT(vkMemcpy(device, actual.data(), actual.size() * sizeof(float), vkdnnMemcpyHostToDevice));
                OK(vkblasSscal(handle, n, &alpha, static_cast<float*>(device) + prefix, incx));
                RT(vkMemcpy(actual.data(), device, actual.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
                for (size_t i = 0; i < actual.size(); ++i) { REQUIRE(std::abs(actual[i] - expected[i]) <= 1e-6f); }
                RT(vkFree(device));
            }
        }
    }
    float alpha = 0;
    std::vector<float> special = { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -2.f };
    void* device = nullptr;
    RT(vkMalloc(&device, special.size() * sizeof(float)));
    RT(vkMemcpy(device, special.data(), special.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    OK(vkblasSscal(handle, 3, &alpha, static_cast<float*>(device), 1));
    RT(vkMemcpy(special.data(), device, special.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
    REQUIRE(std::isnan(special[0]) && std::isnan(special[1]) && special[2] == 0 && std::signbit(special[2]));
    RT(vkFree(device));
}

static void batchedLongReduction(vkblasHandle_t handle, vkblasOperation_t transposeA, vkblasOperation_t transposeB, float beta, int k = 129, int rows = 0, int batches = 64, bool alignedTn = false, bool unalignedOutput = false, int columns = 0, bool dense = false, float scale = 1.f)
{
    const bool nt = transposeA == VKBLAS_OP_N && transposeB == VKBLAS_OP_T;
    const bool nn = transposeA == VKBLAS_OP_N && transposeB == VKBLAS_OP_N;
    const bool tn = transposeA == VKBLAS_OP_T && transposeB == VKBLAS_OP_N;
    int m = 34;
    if (nn || nt) { m = 35; }
    if (rows != 0) { m = rows; }
    const int ldc = m + (dense ? 0 : 4);
    const int n = columns ? columns : 131;
    const int lda = (transposeA == VKBLAS_OP_N ? m : k) + (dense ? 0 : columns ? 4 :
                                                                                 2);
    const int ldb = (transposeB == VKBLAS_OP_N ? k : n) + ((alignedTn || columns) ? 4 : 3);
    const int strideA = lda * (transposeA == VKBLAS_OP_N ? k : m) + (dense ? 0 : columns ? 4 :
                                                                                           2);
    const int strideB = ldb * (transposeB == VKBLAS_OP_N ? n : k) + (dense ? 0 : columns ? 4 :
                                                                                           1 + int(alignedTn)),
              strideC = ldc * n + (dense ? 0 : 4);
    const float alpha = columns ? scale : 0.75f, guard = -99.0f;
    std::vector<float> a(strideA * batches), b(strideB * batches), c(strideC * batches, guard);
    for (size_t i = 0; i < a.size(); ++i) { a[i] = (int(i % 23) - 11) / 32.f; }
    for (size_t i = 0; i < b.size(); ++i) { b[i] = (int(i % 29) - 14) / 32.f; }
    if ((nn || nt) && beta == 0) { a[(k - 1) * lda + m - 1] = std::numeric_limits<float>::quiet_NaN(); }
    if (tn && beta == 0) { a[(m - 1) * lda + k - 1] = std::numeric_limits<float>::quiet_NaN(); }
    for (int batch = 0; batch < batches; ++batch)
    {
        for (int col = 0; col < n; ++col)
        {
            for (int row = 0; row < m; ++row) { c[batch * strideC + col * ldc + row] = beta == 0 ? std::numeric_limits<float>::quiet_NaN() : 0.5f; }
        }
    }
    void *devA = nullptr, *devB = nullptr, *devC = nullptr;
    RT(vkMalloc(&devA, a.size() * sizeof(float)));
    RT(vkMalloc(&devB, b.size() * sizeof(float)));
    RT(vkMalloc(&devC, (c.size() + size_t(unalignedOutput)) * sizeof(float)));
    RT(vkMemcpy(devA, a.data(), a.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(devB, b.data(), b.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    auto* out = static_cast<float*>(devC) + int(unalignedOutput);
    RT(vkMemcpy(out, c.data(), c.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    OK(vkblasSgemmStridedBatched(handle, transposeA, transposeB, m, n, k, &alpha, static_cast<float*>(devA), lda, strideA,
        static_cast<float*>(devB), ldb, strideB, &beta, out, ldc, strideC, batches));
    RT(vkMemcpy(c.data(), out, c.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
    for (int batch = 0; batch < batches; ++batch)
    {
        for (int i = 0; i < strideC; ++i)
        {
            const int row = i % ldc, col = i / ldc;
            double expected = guard;
            if (row < m && col < n)
            {
                double sum = 0;
                for (int j = 0; j < k; ++j)
                {
                    const int offsetA = transposeA == VKBLAS_OP_N ? j * lda + row : row * lda + j;
                    const int offsetB = transposeB == VKBLAS_OP_N ? col * ldb + j : j * ldb + col;
                    sum += double(a[batch * strideA + offsetA]) * b[batch * strideB + offsetB];
                }
                expected = alpha * sum + beta * 0.5;
            }
            if (std::isnan(expected)) { REQUIRE(std::isnan(c[batch * strideC + i])); }
            else
            {
                REQUIRE(std::abs(c[batch * strideC + i] - expected) < 1e-6);
            }
        }
    }
    RT(vkFree(devC));
    RT(vkFree(devB));
    RT(vkFree(devA));
}

static void batchBoundary(vkblasHandle_t handle, int batches, int width)
{
    std::vector<float> values(batches * width, 1.f), output(batches);
    for (int i = 0; i < batches; ++i) { values[i * width] = float(i % 127); }
    void* input = nullptr;
    void* result = nullptr;
    RT(vkMalloc(&input, values.size() * sizeof(float)));
    RT(vkMalloc(&result, output.size() * sizeof(float)));
    RT(vkMemcpy(input, values.data(), values.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    const float one = 1, zero = 0;
    const auto* x = static_cast<float*>(input);
    auto* y = static_cast<float*>(result);
    for (int stride : { width, 0 })
    {
        OK(vkblasSgemmStridedBatched(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1, 1, width, &one, x, 1, width, x, width, stride, &zero, y, 1, 1, batches));
        RT(vkMemcpy(output.data(), y, output.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        for (int i = 0; i < batches; ++i)
        {
            const auto v = values[i * width];
            REQUIRE(output[i] == width - 1 + (stride ? v * v : 0));
        }
    }
    RT(vkFree(input));
    RT(vkFree(result));
}
int main()
{
    int count = 0;
    auto result = vkGetDeviceCount(&count);
    if (result == vkdnnErrorNoDevice || (result == vkdnnSuccess && !count))
    {
        std::puts("SKIP: no Vulkan device");
        return 77;
    }
    RT(result);
    vkdnnDeviceProp prop{};
    RT(vkGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    vkblasHandle_t handle = nullptr;
    REQUIRE(vkblasCreate(nullptr) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasDestroy(nullptr) == VKBLAS_STATUS_NOT_INITIALIZED);
    REQUIRE(vkblasSetPointerMode(nullptr, VKBLAS_POINTER_MODE_HOST) == VKBLAS_STATUS_NOT_INITIALIZED);
    OK(vkblasCreate(&handle));
    batchBoundary(handle, 65537, 32);
    for (int width : { 1, 15, 16, 17, 31, 47, 49, 63, 64, 65, 81, 96, 127, 128, 129 })
    {
        batchBoundary(handle, 1025, width);
    }
    reductions(handle);
    REQUIRE(vkblasSscal(nullptr, 0, nullptr, nullptr, 1) == VKBLAS_STATUS_NOT_INITIALIZED);
    OK(vkblasSscal(handle, 0, nullptr, nullptr, 1));
    OK(vkblasSscal(handle, -1, nullptr, nullptr, 1));
    OK(vkblasSscal(handle, 3, nullptr, nullptr, 0));
    OK(vkblasSscal(handle, 3, nullptr, nullptr, -1));
    scaling(handle);
    REQUIRE(vkblasSetPointerMode(handle, VKBLAS_POINTER_MODE_DEVICE) == VKBLAS_STATUS_NOT_SUPPORTED);
    REQUIRE(vkblasSetPointerMode(handle, static_cast<vkblasPointerMode_t>(99)) == VKBLAS_STATUS_INVALID_VALUE);
    for (auto ta : { VKBLAS_OP_N, VKBLAS_OP_T, VKBLAS_OP_C })
    {
        for (auto tb : { VKBLAS_OP_N, VKBLAS_OP_T, VKBLAS_OP_C })
        {
            numerical(handle, ta, tb, 19, 23, 29, 0.7f, -0.4f);
            numerical(handle, ta, tb, 3, 5, 7, 1.f, 0.f);
        }
    }
    // Vector-aligned rows, incomplete column quartets and short reduction tails.
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 516, 13, 1028, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 1024, 9, 768, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 516, 524, 9, 1, 0, true, true);
    // Long NT reductions with exchanged panels and an uneven final split.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 96, 128, 32768, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 96, 96, 33001, 1, 0, true, true);
    // Dense linear gradients, including partial output tiles and split reductions.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 132, 156, 16, 0.7f, -0.4f, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 516, 548, 21, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 36, 996, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 20, 2048, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 64, 2048, 1, 0, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 16, 32, 16, 1, 1);
    for (int m : { 127, 128, 129 })
    {
        for (int n : { 31, 32, 33 })
        {
            for (int k : { 31, 32, 33 })
            {
                numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, m, n, k, 0.7f, -0.4f);
            }
        }
    }
    // Packed NN tiles with two and three partial outputs and a direct K16 grid.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2048, 1024, 1008, 1.0f, -0.0f, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1536, 1024, 976, 1.0f, -0.0f, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 128, 16384, 144, -0.75f, -0.0f, true, true);
    // A wide output panel uses a partial final row group and nonzero offsets.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 131, 107, 12345, 0.75f, 1);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 85, 103, 12345, 1, 0);
    // Aligned vector loads with a partial row tile, and a scalar misaligned view.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 84, 105, 12291, 0.75f, 1, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 52, 73, 9526, 1, 0, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 52, 73, 9526, 1, 0);
    // Four-row partials must not spill into the next column of a tightly packed C.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 75, 79, 4095, -0.5f, 0.25f, false, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 101, 47, 6145, 1, 0, false, true);
    // Small output tiles, partial K slabs, strided output and gradient accumulation.
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 27, 16, 102400, 1, 0, false, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 25, 50, 4097, 1, 1);
    for (auto op : { VKBLAS_OP_N, VKBLAS_OP_T })
    {
        numerical(handle, op, VKBLAS_OP_N, 83, 77, 4133, 0.75f, -0.25f);
        numerical(handle, op, VKBLAS_OP_N, 23, 91, 16391, -0.75f, 0.0f);
        numerical(handle, op, VKBLAS_OP_N, 67, 35, 12291, -0.75f, 0.25f);
        numerical(handle, op, VKBLAS_OP_N, 99, 39, 12305, 0.5f, -0.0f);
        numerical(handle, op, VKBLAS_OP_N, 1024, 1024, 144, -0.75f, -0.0f, true, true);
    }
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 17, 9, 65535, 0.7f, -0.4f);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 31, 15, 2048, 1, 0);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 68, 36, 4097, 1, 0, false, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 129, 51, 137, 1, 1);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 129, 51, 137, 0, -2);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 129, 51, 0, 1, 0);
    for (int input : { 800, 1024 })
    {
        numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, input, 0.7f, -0.4f);
        numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, input, 50, 1024, 1, 0);
        numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 1024, input, 50, 1, 1);
    }
    for (int m : { 799, 800, 801, 1024, 1025 })
    {
        numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, m, 51, 1025, 0.7f, -0.4f);
    }
    for (int n : { 31, 32, 64, 65 })
    {
        numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 800, n, 1024, 1, 0);
    }
    for (int k : { 1023, 1024, 1027, 4096, 4097 })
    {
        numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 801, 33, k, 1, 0);
    }
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 800, 50, 1024, 0, -2);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 800, 50, 0, 1, 0);
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 801, 51, 1027, 0.7f, -0.4f);
    RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
    for (auto ta : { VKBLAS_OP_N, VKBLAS_OP_T })
    {
        for (auto tb : { VKBLAS_OP_N, VKBLAS_OP_T })
        {
            numerical(handle, ta, tb, 10, 100, 784, 0.7f, -0.4f);
            numerical(handle, ta, tb, 16, 23, 129, 1.f, 0.f);
            numerical(handle, ta, tb, 129, 51, 137, 0.7f, -0.4f);
            numerical(handle, ta, tb, 128, 50, 800, 1.f, 0.f);
        }
    }
    for (float beta : { 0.f, -0.4f })
    {
        for (int n : { 7, 8, 9, 17 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 128, n, 513, 0.7f, beta, true); }
        for (int k : { 124, 128, 132 }) { numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 65, 7, k, 0.7f, beta, true); }
        for (int k : { 7, 8, 9 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 68, 68, k, 0.7f, beta, true); }
    }
    std::mt19937 scalarGenerator(20261201);
    std::uniform_real_distribution<float> scalarRandom(-2, 2);
    for (int m : { 128, 1024 })
    {
        for (int k : { 800, 1024 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, m, 50, k, scalarRandom(scalarGenerator), scalarRandom(scalarGenerator)); }
    }
    for (int m : { 127, 128, 129, 1023, 1024, 1025 })
    {
        numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, m, 50, 800, 0.7f, -0.4f);
    }
    for (int k : { 799, 800, 801, 1023, 1024, 1027, 1028 })
    {
        numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, k, 1, 0);
    }
    for (int n : { 49, 51 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, n, 1024, 1, 0); }
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, 1024, 0, -2);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, 0, 1, 0);
    RT(vkSetExecutionMode(vkdnnExecutionSynchronous));
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, 1024, 0.7f, -0.4f);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 50, 1027, 0.7f, -0.4f);
    RT(vkSetExecutionMode(vkdnnExecutionAsynchronous));
    for (float beta : { -0.f, -0.5f })
    {
        numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 512, 128, -0.75f, beta, true);
    }
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 512, 129, 0.75f, -0.f, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 512, 2048, 128, 0.75f, -0.f, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 512, 2048, 160, -0.75f, -0.5f, true);
    // Dense NT with a short K, four partials, and an odd number of eight-deep slabs.
    panelEdges<2048, 2048, 112, true>(handle);
    // Coalesced stores with a short reduction, including a half column panel.
    panelEdges<2048, 2048, 48, true>(handle);
    panelEdges<2048, 2176, 80, true>(handle);
    panelEdges<1152, 832, 64, true>(handle);
    panelEdges<1024, 704, 128, true>(handle);
    panelEdges<1536, 768, 3152, true>(handle);
    // Split NT panels at the small and large grid boundaries, including uneven slabs.
    panelEdges<512, 1024, 1040, true>(handle);
    panelEdges<768, 1024, 2048, true>(handle);
    panelEdges<2304, 768, 3152, true>(handle);
    panelEdges<2048, 1024, 3152, true>(handle);
    panelEdges<3072, 768, 1568, true>(handle);
    panelEdges<2304, 768, 12608, true>(handle);
    // Verify complete and partial vector slices, including the exchanged layout.
    panelEdges<128, 96, 32784, true>(handle);
    panelEdges<96, 384, 32784, true>(handle);
    panelEdges<192, 512, 33008, true>(handle);
    panelEdges<512, 1024, 16400, true>(handle);
    panelEdges<1024, 768, 1032, true>(handle);
    panelEdges<2048, 1024, 1032, true>(handle);
    // Dense TN panels, including a final quartet and a scalar tail fallback.
    for (int rows : { 192, 384 })
    {
        for (int cols : { 768, 772, 773 })
        {
            numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, rows, cols, 192, 1.f, 0.f, true, true);
        }
    }
    // Complete TN panels with alternating K buffers and padded leading dimensions.
    for (float beta : { -0.0f, 0.25f }) { numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 2048, 2048, 512, -0.75f, beta, true); }
    panelEdges<104, 151, 52267>(handle);
    panelEdges<116, 129, 52109>(handle);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 101, 107, 41991, -0.5f, 0.25f);
    panelEdges<105, 117, 65791>(handle);
    panelEdges<4224, 3968, 512>(handle);
    panelEdges<4224, 3968, 3072>(handle);
    // Compressed NN grids with a longer remainder and with only 136-row panels.
    panelEdges<3968, 4224, 3072>(handle);
    panelEdges<3968, 4224, 4096, false, true>(handle);
    panelEdges<2176, 7808, 3072, false, true>(handle);
    panelEdges<4096, 4096, 4096>(handle);
    // Contiguous NN, aligned subviews and signed zero beta exercise the full-tile path.
    panelEdges<4096, 4096, 4096, false, true>(handle);
    panelEdges<3840, 4096, 4128, false, true>(handle);
    // Full panels with an aligned B pitch, including the first fragment and final prefetch.
    panelEdges<3840, 4096, 4096, false, true>(handle);
    // Scalar views with misaligned bases, odd strides and an odd number of K8 slabs.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1024, 1024, 264, -0.75f, 0.25f);
    for (int width : { 640, 644 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 744, width, 128, 1.f, 0.f, true, true); }
    for (int depth : { 32, 64, 65, 96 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 768, 704, depth, 1.f, 0.f, true, true); }
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 1024, 1024, 264, 1.f, 0.f);
    // Packed NT with a partial column panel and nonzero offsets, inside and beyond the long-K range.
    // Cover both split schedules and the unsplit paths outside the long-K range.
    panelEdges<768, 1536, 6272, true>(handle);
    // Partial last K slab and a full grid with an odd number of column tiles.
    panelEdges<384, 1152, 6272, true>(handle);
    // Split NT reductions with an incomplete slab and a short final partition.
    panelEdges<768, 768, 6304, true>(handle);
    panelEdges<512, 1152, 12545, true>(handle);
    // Folded NT merge with 20 complete partitions and 19 uneven partitions.
    panelEdges<640, 1280, 10240, true>(handle);
    panelEdges<640, 1280, 9421, true>(handle);
    // Check split TN with two and four partitions and a partial last panel.
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 384, 2100, 1024, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 512, 1652, 1088, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 640, 2176, 1024, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 768, 2052, 1088, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 8320, 116, 1024, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 768, 7300, 1024, 1.f, 0.f, true, true);
    // Mask the last TN column quartet without reading past B.
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 1024, 4100, 384, 1.f, 0.f, true, true);
    panelEdges<768, 3136, 1536, false, true>(handle);
    panelEdges<2048, 1024, 2048, true>(handle);
    panelEdges<2048, 1024, 4096, true>(handle);
    // Complete output tiles with uneven final K slices in both orientations.
    panelEdges<24576, 128, 4096, false, true, true>(handle);
    panelEdges<1536, 1536, 12416, true>(handle);
    // Medium-depth NT panels with both direct and exchanged operands.
    panelEdges<3072, 768, 6304, true>(handle);
    panelEdges<896, 2560, 6272, true>(handle);
    panelEdges<1792, 1024, 8192, true>(handle);
    panelEdges<2048, 1024, 4128, true>(handle);
    panelEdges<1024, 2048, 4096, true>(handle);
    // An odd number of row panels must retain the four-way 128-row path.
    panelEdges<384, 5504, 3584, true>(handle);
    panelEdges<1664, 1280, 3584, true>(handle);
    panelEdges<2176, 1024, 4608, true>(handle);
    panelEdges<1024, 2048, 7168, true>(handle);
    panelEdges<2048, 1024, 7200, true>(handle);
    // The 88-column AMD grid has 192 groups above and 195 here.
    panelEdges<1664, 1280, 4096, true>(handle);
    // Column panels with padded leading dimensions and both beta specializations.
    for (float beta : { -0.0f, 0.25f }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2048, 2048, 512, -0.75f, beta, true); }
    // An odd number of 128-row panels keeps the shorter column kernel.
    for (float beta : { -0.0f, 0.25f }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 4224, 1024, 512, -0.75f, beta, true); }
    // Prefetched NT partials with an incomplete reduction slab and a shorter final part.
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 512, 768, 8213, 1, 0, true, true);
    // Complete wide NT panels with padded leading dimensions and both beta specializations.
    for (float beta : { -0.0f, 0.25f }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 2048, 1024, 1024, -0.75f, beta, true); }
    // Last vector-panel grid and the next row of complete tiles, both with padded views.
    for (int m : { 1024, 1088 }) { numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, m, 1792, 128, 0.75f, -0.25f, true); }
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 512, 2048, 129, 0.75f, -0.f, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 2048, 512, 128, 0.75f, -0.f, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 2048, 512, 160, -0.75f, -0.5f, true);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 576, 84, 1004, 1.f, 0.f, true, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 2048, 512, 129, 0.75f, -0.f, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 2048, 512, 128, 0.75f, -0.f);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_C, 1, 1, 1, -1, 2);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 17, 9, 0, std::numeric_limits<float>::quiet_NaN(), 0);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 17, 9, 0, 1, -2);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 17, 9, 20, 0, 0);
    numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 17, 9, 20, 0, -2);
    OK(vkblasSetPointerMode(handle, VKBLAS_POINTER_MODE_HOST));
    OK(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 5, 3, nullptr, nullptr, 1, nullptr, 3, nullptr, nullptr, 1));
    OK(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 5, 0, 3, nullptr, nullptr, 5, nullptr, 3, nullptr, nullptr, 5));
    float one = 1;
    void *a = nullptr, *b = nullptr, *c = nullptr;
    RT(vkMalloc(&a, 64));
    RT(vkMalloc(&b, 64));
    RT(vkMalloc(&c, 64));
    REQUIRE(vkblasSscal(handle, 1, nullptr, static_cast<float*>(a), 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, 1, static_cast<float*>(b), static_cast<float*>(a), 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, 1, &one, nullptr, 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, 1, &one, &one, 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, 1, &one, reinterpret_cast<float*>(static_cast<char*>(a) + 1), 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, 6, &one, static_cast<float*>(a) + 1, 3) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSscal(handle, std::numeric_limits<int>::max(), &one, static_cast<float*>(a), 3) == VKBLAS_STATUS_NOT_SUPPORTED);
    RT(vkMemset(a, 0, 64));
    OK(vkblasSscal(handle, 6, &one, static_cast<float*>(a), 3));
    auto call = [&](const float* ap, const float* bp, float* cp, int lda = 2)
    {
        return vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &one, ap, lda, bp, 2, &one, cp, 2);
    };
    REQUIRE(call(&one, static_cast<float*>(b), static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(call(static_cast<float*>(a), nullptr, static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(call(static_cast<float*>(a), static_cast<float*>(b), static_cast<float*>(c), 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(call(reinterpret_cast<float*>(static_cast<char*>(a) + 1), static_cast<float*>(b), static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(call(static_cast<float*>(a) + 15, static_cast<float*>(b), static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(call(static_cast<float*>(a), static_cast<float*>(b), static_cast<float*>(a)) == VKBLAS_STATUS_NOT_SUPPORTED);
    REQUIRE(call(static_cast<float*>(a), static_cast<float*>(b), static_cast<float*>(c) + 15) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &one, static_cast<float*>(a), 2, static_cast<float*>(b), 1, &one, static_cast<float*>(c), 2) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &one, static_cast<float*>(a), 2, static_cast<float*>(b), 2, &one, static_cast<float*>(c), 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, -1, &one, static_cast<float*>(a), 2, static_cast<float*>(b), 2, &one, static_cast<float*>(c), 2) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, nullptr, static_cast<float*>(a), 2, static_cast<float*>(b), 2, &one, static_cast<float*>(c), 2) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &one, static_cast<float*>(a), 2, static_cast<float*>(b), 2, nullptr, static_cast<float*>(c), 2) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, static_cast<vkblasOperation_t>(99), VKBLAS_OP_N, 0, 0, 0, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, -1, 0, 0, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1, 1, 1, static_cast<float*>(a), static_cast<float*>(a), 1, static_cast<float*>(b), 1, &one, static_cast<float*>(c), 1) == VKBLAS_STATUS_INVALID_VALUE);
    if (count > 1)
    {
        RT(vkSetDevice(1));
        REQUIRE(vkblasSscal(handle, 0, nullptr, nullptr, 1) == VKBLAS_STATUS_INVALID_VALUE);
        REQUIRE(call(static_cast<float*>(a), static_cast<float*>(b), static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
        void* foreign = nullptr;
        RT(vkMalloc(&foreign, 64));
        RT(vkSetDevice(0));
        REQUIRE(vkblasSscal(handle, 1, &one, static_cast<float*>(foreign), 1) == VKBLAS_STATUS_INVALID_VALUE);
        REQUIRE(call(static_cast<float*>(foreign), static_cast<float*>(b), static_cast<float*>(c)) == VKBLAS_STATUS_INVALID_VALUE);
        RT(vkSetDevice(1));
        RT(vkFree(foreign));
        RT(vkSetDevice(0));
    }
    else
    {
        std::puts("SKIP: cross-device ownership test needs two devices");
    }
    // Last-column padding is not required; all three views share one allocation.
    std::vector<float> packed = { 1, 2, -99, -99, -99, 3, 4, 5, 6, -99, -99, -99, 7, 8,
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(), -99, -99, -99,
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN() };
    void* shared = nullptr;
    RT(vkMalloc(&shared, packed.size() * 4));
    RT(vkMemcpy(shared, packed.data(), packed.size() * 4, vkdnnMemcpyHostToDevice));
    float zero = 0;
    auto view = static_cast<float*>(shared);
    OK(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 2, 2, 2, &one, view, 5, view + 7, 5, &zero, view + 14, 5));
    RT(vkMemcpy(packed.data(), shared, packed.size() * 4, vkdnnMemcpyDeviceToHost));
    REQUIRE(packed[14] == 23 && packed[15] == 34 && packed[19] == 31 && packed[20] == 46);
    REQUIRE(packed[16] == -99 && packed[17] == -99 && packed[18] == -99);
    auto batched = [&](float* out, long long stride)
    {
        return vkblasSgemmStridedBatched(handle, VKBLAS_OP_T, VKBLAS_OP_N, 1, 2, 2, &one, view, 2, 0, view + 7, 5, 1, &one, out, 5, stride, 2);
    };
    REQUIRE(batched(view + 14, 6) == VKBLAS_STATUS_INVALID_VALUE);
    REQUIRE(batched(view + 14, 1) == VKBLAS_STATUS_NOT_SUPPORTED);
    RT(vkMemcpy(packed.data(), shared, packed.size() * 4, vkdnnMemcpyDeviceToHost));
    REQUIRE(packed[14] == 23 && packed[19] == 31);
    float inputs[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    float outputs[] = { 1, 2, 3, 4 };
    RT(vkMemcpy(b, inputs, sizeof(inputs), vkdnnMemcpyHostToDevice));
    RT(vkMemcpy(c, outputs, sizeof(outputs), vkdnnMemcpyHostToDevice));
    OK(vkblasSgemmStridedBatched(handle, VKBLAS_OP_T, VKBLAS_OP_N, 1, 2, 2, &one, view, 2, 0, static_cast<float*>(b), 2, 4, &one, static_cast<float*>(c), 1, 2, 2));
    RT(vkMemcpy(outputs, c, sizeof(outputs), vkdnnMemcpyDeviceToHost));
    REQUIRE(outputs[0] == 6 && outputs[1] == 13 && outputs[2] == 20 && outputs[3] == 27);
    RT(vkFree(shared));
    REQUIRE(vkblasSgemm(handle, VKBLAS_OP_N, VKBLAS_OP_N, 1, 4, 1, &one, static_cast<float*>(a), 1,
                static_cast<float*>(b), 1, &one, static_cast<float*>(c), std::numeric_limits<int>::max())
        == VKBLAS_STATUS_NOT_SUPPORTED);
    RT(vkFree(a));
    REQUIRE(vkblasSscal(handle, 1, &one, static_cast<float*>(a), 1) == VKBLAS_STATUS_INVALID_VALUE);
    RT(vkFree(b));
    RT(vkFree(c));
    RT(vkDeviceReset());
    asynchronous(handle);
    scaling(handle);
    // Odd reduction tails, both packed orientations and an unaligned output fallback.
    // Scaled attention panels, ragged tails, and packed NT reductions with a nonzero output offset.
    // Unbiased linear panels and two-way NT splits with a partial depth panel.
    panelEdges<768, 3008, 768, false, true>(handle);
    panelEdges<1024, 1024, 816, true>(handle);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 192, 384, 12292, 1, 0, true, true);
    // Short scalar tails after whole 16-element shared panels.
    for (int k : { 33, 34, 35, 36 })
    {
        batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, k, 32, 3, false, false, 49, false, -0.5f);
        batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, k, 51, 3, false, true, 32, false, 0.25f);
    }
    // Attention products with incomplete spatial tiles, padded strides and a displaced output.
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 48, 193, 3, true, true, 199, false, -0.5f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 131, 64, 256, false, false, 194, false, -0.25f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 131, 64, 3, false, false, 193, false, 0.5f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 131, 193, 3, false, true, 64, false, -0.5f);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 64, 96, 3, false, false, 320, false, 0.25f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 77, 40, 3, false, false, 321, false, -0.5f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 516, 32, 3, false, true, 129, true, 0.125f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 1024, 80, 3, false, false, 77, true, -0.25f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0.5f, 321, 32, 3, false, false, 77, true, 0.25f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 320, 32, 3, false, false, 256);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 320, 32, 3, false, false, 256);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 32, 320, 3, false, false, 256);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 133, 64, 3, false, false, 167);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 157, 163, 4, false, false, 64);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 157, 64, 4, false, true, 163);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 143, 64, 3, false, false, 155);
    // Split reduction with short K slabs, odd output axes and padded B.
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 513, 512, 1, false, true, 512, true);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 512, 512, 1, false, false, 511, true);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 512, 513, 1, false, true, 512, true);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0.25f, 257, 448, 1, false, false, 449, true);
    // Dense batches share a merge even with an odd input pitch or an odd output width.
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 257, 127, 8, false, true, 193, true);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 257, 256, 8, false, false, 127, true);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 513, 127, 4, false, true, 192, true);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 4103, 97, 1, false, false, 131, true);
    // Forty-column attention tiles with row, column and reduction tails and a misaligned fallback.
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 56, 199, 3, false, true, 194);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 197, 64, 3, false, false, 199);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 197, 64, 3, false, true, 199);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 48, 198, 3, true, false, 199);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 151, 64, 3, false, false, 187);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0, 39, 43, 5, false, false, 51);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0, 49, 51, 4, false, false, 32);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 43, 32, 5, false, false, 51);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, -0.25f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_N, 0.f, 137, 64, 32, false, false, 269, true, 0.75f);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, 0);
    batchedLongReduction(handle, VKBLAS_OP_N, VKBLAS_OP_T, -0.25f);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0);
    // Eight by five output tiles: 51 batches fall below the packed TN grid threshold and 52 exceed it.
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 51, 225, 51);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0, 51, 225, 52);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, -0.25f, 32, 225, 52);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, -0.25f, 64, 225, 52);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, -0.25f, 65, 225, 52);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0.f, 50, 225, 52, true);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, -0.25f, 50, 226, 52, true, true);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, 0.f, 50, 226, 52, true);
    batchedLongReduction(handle, VKBLAS_OP_T, VKBLAS_OP_N, -0.25f, 50, 226, 52, true);
    numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 7, 3, 5, 1, 0);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 15, 9, 19, 3, false, -0.f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 64, 64, 64, 1, true, -0.f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 53, 71, 49, 3, false, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_C, VKBLAS_OP_T, 97, 65, 17, 2, true, 0.f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 53, 129, 128, 3, false, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 128, 128, 128, 1, true, -0.0f);
    // Full-output CPU comparisons across compact and regular cooperative tiles.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 320, 512, 192, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 384, 448, 128, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 704, 1024, 512, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 128, 128, 192, 2, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 127, 128, 192, 2, false, 0.25f);
    // Parallel reduction with nonzero beta, unaligned views, and a final partial output tile.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 35, 47, 50176, 1, false, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 63, 16, 8192, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 16, 64, 4096, 1, true, 0);
    // Aligned Tensor Core fragments, including uneven K slices and nonzero beta.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 64, 256, 1024, 1, true, 0);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 48, 32, 208, 3, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 32, 64, 48, 2, true, 0.25f);
    // Partial subgroup fragments on both axes, including an incomplete K slice.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 95, 29, 517, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 32, 111, 512, 3, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 73, 31, 256, 1, true, 0);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_T, 49, 57, 383, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_T, 16, 48, 496, 1, true, 0.25f);
    // Partial columns and long, contiguous NT reductions.
    // A partial K panel and a partial column panel in the specialized NN kernels.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 320, 455, 289, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 640, 615, 576, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 768, 93, 320, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 16, 32, 393216, 1, true, 0);
    // Specialized transposes with partial columns, partial K and nonzero beta.
    // Independent partial stacks for multi-batch input gradients and both NT panel orientations.
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 256, 288, 384, 4, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 1280, 109, 811, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 192, 768, 3584, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 768, 192, 3584, 1, true, 0.25f);
    // Deep narrow reduction and a three-way NN split with a partial column tile.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 16, 32, 4096, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 768, 688, 1296, 1, true, 0.0f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 512, 527, 512, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 768, 768, 528, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 384, 384, 3232, 1, true, -0.25f);
    // Batched split-K with a partial tile, transposed inputs and an existing output.
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 32, 16, 4096, 4, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 31, 37, 1056, 3, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 64, 128, 2048, 4, true, 0.0f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 65, 23, 1000, 1, false, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 128, 192, 511, 1, true, -0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 384, 352, 3104, 1, true, 0.25f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_N, 512, 784, 1280, 1, true, -0.25f);
    // Split reduction into FP32 partials, including a partial output column panel.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 768, 512, 1568, 1, true, 0.f, 1.f);
    bf16Numerical(handle, VKBLAS_OP_T, VKBLAS_OP_N, 384, 944, 2048, 1, true, 0.f, 1.f);
    // A long single-panel gradient uses parallel merging. The shorter one uses narrow tiles.
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 96, 96, 16416, 1, true, 0.f, 1.f);
    bf16Numerical(handle, VKBLAS_OP_N, VKBLAS_OP_T, 512, 512, 3104, 1, true, 0.f, 1.f);
    bf16LongReduction(handle, true, 2048);
    bf16LongReduction(handle, false, 2048);
    bf16LongReduction(handle, false, 1024);
    bf16LongReduction(handle, false, 4096);
    bf16Validation(handle);
    std::puts("PASS: BF16 inputs, BF16/FP32 output, batched/transposed views, guards and zero-access semantics");
    OK(vkblasDestroy(handle));
    RT(vkDeviceReset());
    std::puts("PASS: Vulkan SGEMM/Sscal and CPU reference, bounds, zero-access and lifecycle");
    return 0;
}
