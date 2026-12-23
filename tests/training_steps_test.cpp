#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
namespace vkdnn
{
using Values = std::vector<float>;
static void check(bool ok, int line)
{
    if (!ok)
    {
        std::fprintf(stderr, "Training steps failed at line %d\n", line);
        std::exit(1);
    }
}
#define REQUIRE(expr) check((expr), __LINE__)
struct Buffer
{
    void* base = nullptr;
    float* data;
    size_t n;
    explicit Buffer(const Values& v, size_t offset = 1) : n(v.size())
    {
        REQUIRE(vkMalloc(&base, (n + offset) * 4) == vkdnnSuccess);
        data = static_cast<float*>(base) + offset;
        REQUIRE(vkMemcpy(data, v.data(), n * 4, vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { REQUIRE(vkFree(base) == vkdnnSuccess); }
    void expect(const Values& ref)
    {
        Values out(n);
        REQUIRE(ref.size() == n);
        REQUIRE(vkMemcpy(out.data(), data, n * 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
        for (size_t i = 0; i < n; i++)
        {
            if (std::abs(out[i] - ref[i]) <= 2e-5f * (1 + std::abs(ref[i])))
            {
                continue;
            }
            std::fprintf(stderr, "index %zu got %g expected %g\n", i, out[i], ref[i]);
            REQUIRE(false);
        }
    }
};
// Linear regression with BF16 matrix operands and FP32 master weights.
// Check the complete update, including re-quantization after the SGD step.
static void mixedTraining(vkdnnHandle_t h)
{
    vkblasHandle_t blas = nullptr;
    REQUIRE(vkblasCreate(&blas) == VKBLAS_STATUS_SUCCESS);
    const float one = 1, zero = 0;
    auto roundBf16 = [](float x)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        std::memcpy(&x, &bits, sizeof(bits));
        return x;
    };
    Values weight = { .101f, -.23f, .333f, .451f }, target = { 1, -2, 3, -4 };
    Buffer x({ 1, 0, 0, 2 }), w(weight), truth(target), xb(Values(2), 0), wb(Values(2), 0), gb(Values(2), 0), residual(Values(4)), dw(Values(4)), dx(Values(4));
    auto convert = [&](Buffer& src, Buffer& dst)
    {
        REQUIRE(vkdnnConvertDataEx(h, 4, src.data, VKDNN_DATA_FLOAT, dst.data, VKDNN_DATA_BFLOAT16) == VKDNN_STATUS_SUCCESS);
    };
    auto multiply = [&](Buffer& left, Buffer& right, Buffer& out, vkblasOperation_t ta, vkblasOperation_t tb)
    {
        REQUIRE(vkblasGemmEx(blas, ta, tb, 2, 2, 2, &one, left.data, VKDNN_DATA_BFLOAT16, 2, right.data, VKDNN_DATA_BFLOAT16, 2, &zero, out.data, VKDNN_DATA_FLOAT, 2, VKBLAS_COMPUTE_32F, VKBLAS_GEMM_DEFAULT) == VKBLAS_STATUS_SUCCESS);
    };
    convert(x, xb);
    for (int step = 0; step < 6; ++step)
    {
        convert(w, wb);
        multiply(wb, xb, residual, VKBLAS_OP_N, VKBLAS_OP_N);
        // Gradient of half the squared error.
        REQUIRE(vkdnnAccumulateGradEx(h, 4, truth.data, residual.data, -1, 1) == VKDNN_STATUS_SUCCESS);
        convert(residual, gb);
        multiply(gb, xb, dw, VKBLAS_OP_N, VKBLAS_OP_T);
        multiply(wb, gb, dx, VKBLAS_OP_T, VKBLAS_OP_N);
        REQUIRE(vkdnnAccumulateGradEx(h, 4, dw.data, w.data, -.125f, 1) == VKDNN_STATUS_SUCCESS);
        Values diff(4), grad(4), input(4);
        for (int i = 0; i < 4; ++i)
        {
            float factor = float(i / 2 + 1);
            diff[i] = factor * roundBf16(weight[i]) - target[i];
            grad[i] = factor * roundBf16(diff[i]);
        }
        for (int i = 0; i < 4; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                input[i] += roundBf16(weight[2 * (i % 2) + j]) * roundBf16(diff[2 * (i / 2) + j]);
            }
        }
        for (int i = 0; i < 4; ++i)
        {
            weight[i] -= .125f * grad[i];
        }
        residual.expect(diff);
        dw.expect(grad);
        dx.expect(input);
        w.expect(weight);
    }
    REQUIRE(vkblasDestroy(blas) == VKBLAS_STATUS_SUCCESS);
}
static void broadcastAddGradient(vkdnnHandle_t h, int batch, int channels, int width, int inner, size_t offset)
{
    Values grad(batch * channels * width * inner), bias(channels * inner);
    for (size_t i = 0; i < grad.size(); ++i)
    {
        grad[i] = float(int(i % 23) - 11) * .125f;
        bias[(i / inner / width % channels) * inner + i % inner] += grad[i];
    }
    Buffer dy(grad, offset), dx(Values(grad.size(), NAN), offset), db(Values(bias.size(), NAN));
    REQUIRE(vkdnnAddBroadcastBackwardEx(h, batch, channels, width, inner, dy.data, dx.data, db.data) == VKDNN_STATUS_SUCCESS);
    dx.expect(grad);
    db.expect(bias);
    REQUIRE(vkdnnAddBroadcastBackwardEx(h, batch, channels, width, inner, dy.data, dy.data, db.data) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnAddBroadcastBackwardEx(h, 0, channels, width, inner, dy.data, dx.data, db.data) == VKDNN_STATUS_BAD_PARAM);
}
static void panelProjection(vkdnnHandle_t h)
{
    for (int rows : { 11, 25, 81, 223 })
    {
        const int k = 96, n = 64, e = 3;
        int32_t cuts[] = { 0, 3, 3, rows - 2 };
        Buffer offsets(Values(4)), x(Values(rows * k, 1), 4), w(Values(e * n * k, 1), 4), dy(Values(rows * n, 1), 4), y(Values(rows * n, NAN), 4), dx(Values(rows * k, NAN), 4), dw(Values(e * n * k, NAN), 4);
        auto edges = reinterpret_cast<int32_t*>(offsets.data);
        REQUIRE(vkMemcpy(edges, cuts, sizeof(cuts), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
        REQUIRE(vkdnnExpertLinearForwardEx(h, rows, e, k, n, 0, edges, x.data, w.data, nullptr, y.data) == VKDNN_STATUS_SUCCESS);
        REQUIRE(vkdnnExpertLinearBackwardEx(h, rows, e, k, n, 0, edges, x.data, w.data, nullptr, dy.data, nullptr, dx.data, dw.data) == VKDNN_STATUS_SUCCESS);
        Values output(rows * n), input(rows * k), weights(e * n * k);
        std::fill_n(output.begin(), (rows - 2) * n, float(k));
        std::fill_n(input.begin(), (rows - 2) * k, float(n));
        for (int i = 0; i < e; ++i)
        {
            std::fill_n(weights.begin() + i * n * k, n * k, float(cuts[i + 1] - cuts[i]));
        }
        y.expect(output);
        dx.expect(input);
        dw.expect(weights);
    }
}
static void packedProjection(vkdnnHandle_t h)
{
    int32_t cuts[] = { 0, 1, 1, 2 };
    Buffer offsets(Values(4)), x({ 1, 2, 3 }), weights({ 0, 2, 7, 9, 0, 3 }), saved(Values(6, NAN)), dy({ 1, 2, 3 }), y(Values(3, NAN)), tmp(Values(6, NAN)), dx(Values(3, NAN)), dw(Values(6, NAN));
    auto edges = reinterpret_cast<int32_t*>(offsets.data);
    REQUIRE(vkMemcpy(edges, cuts, sizeof(cuts), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    REQUIRE(vkdnnExpertLinearForwardEx(h, 3, 3, 1, 1, 1, nullptr, x.data, weights.data, saved.data, y.data) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnExpertLinearForwardEx(h, 3, 3, 1, 1, 1, edges, x.data, weights.data, saved.data, y.data) == VKDNN_STATUS_SUCCESS);
    saved.expect({ 0, 2, 0, 6, 0, 0 });
    y.expect({ 0, 0, 0 });
    REQUIRE(vkdnnExpertLinearBackwardEx(h, 3, 3, 1, 1, 1, edges, x.data, weights.data, saved.data, dy.data, tmp.data, dx.data, dw.data) == VKDNN_STATUS_SUCCESS);
    tmp.expect({ 1, 0, 6, 0, 0, 0 });
    dx.expect({ 0, 0, 0 });
    dw.expect({ 1, 0, 0, 0, 12, 0 });
    // Four interleaved pairs with aligned and unaligned buffer offsets.
    for (size_t offset : { 4u, 1u })
    {
        Buffer pairs({ 1, 2, -1, 3, 2, -4, 0, 5 }, offset), out(Values(4, NAN), offset);
        REQUIRE(vkdnnSwiGLUForwardEx(h, 4, pairs.data, out.data) == VKDNN_STATUS_SUCCESS);
        out.expect({ 2 / (1 + std::exp(-1.f)), -3 / (1 + std::exp(1.f)), -8 / (1 + std::exp(-2.f)), 0 });
    }
    REQUIRE(vkdnnSwiGLUForwardEx(h, 3, saved.data, y.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnSwiGLUBackwardEx(h, 3, saved.data, dy.data, tmp.data) == VKDNN_STATUS_SUCCESS);
    tmp.expect({ 1, 0, 6, 0, 0, 0 });
    Buffer plain({ 2, 3, 4 }), grad(Values(3, NAN));
    REQUIRE(vkdnnExpertLinearForwardEx(h, 3, 3, 1, 1, 0, edges, x.data, plain.data, nullptr, y.data) == VKDNN_STATUS_SUCCESS);
    y.expect({ 2, 8, 0 });
    REQUIRE(vkdnnExpertLinearBackwardEx(h, 3, 3, 1, 1, 0, edges, x.data, plain.data, nullptr, dy.data, nullptr, dx.data, grad.data) == VKDNN_STATUS_SUCCESS);
    dx.expect({ 2, 8, 0 });
    grad.expect({ 1, 0, 4 });
}
static void rangeAttention(vkdnnHandle_t h)
{
    for (int n : { 3, 128 })
    {
        vkdnnSdpaOptions options{ { 1, 1, 1, n, n, 32, 0, 1 }, VKDNN_SDPA_MASK_NONE, 0, 0 };
        std::vector<int32_t> limits(2 * n);
        Values expected(n * 32, 0);
        for (int i = 0; i < n; ++i)
        {
            limits[2 * i] = i;
            limits[2 * i + 1] = i + (i % 2);
            if (i % 2)
            {
                std::fill_n(expected.begin() + i * 32, 32, 1.f);
            }
        }
        Buffer bounds(Values(2 * n)), q(Values(n * 32, 0), 4), k(Values(n * 32, 0), 4), v(Values(n * 32, 1), 4), dy(Values(n * 32, 1), 4), y(Values(n * 32, NAN), 4), stats(Values(n * 3, NAN), 4), dq(Values(n * 32, NAN), 4), dk(Values(n * 32, NAN), 4), dv(Values(n * 32, NAN), 4);
        auto edges = reinterpret_cast<int32_t*>(bounds.data);
        REQUIRE(vkMemcpy(edges, limits.data(), limits.size() * sizeof(int32_t), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
        REQUIRE(vkdnnSdpaRangeForwardEx(h, &options, q.data, k.data, v.data, edges, 0, stats.data, y.data) == VKDNN_STATUS_SUCCESS);
        REQUIRE(vkdnnSdpaRangeBackwardEx(h, &options, q.data, k.data, v.data, edges, stats.data, y.data, dy.data, dq.data, dk.data, dv.data) == VKDNN_STATUS_SUCCESS);
        y.expect(expected);
        dv.expect(expected);
        dq.expect(Values(n * 32));
        dk.expect(Values(n * 32));
        REQUIRE(vkdnnSdpaRangeForwardEx(h, &options, q.data, k.data, v.data, edges, 1, stats.data, y.data) == VKDNN_STATUS_SUCCESS);
        y.expect(expected);
        options.mask = VKDNN_SDPA_MASK_QK;
        REQUIRE(vkdnnSdpaRangeForwardEx(h, &options, q.data, k.data, v.data, edges, 0, stats.data, y.data) == VKDNN_STATUS_BAD_PARAM);
    }
}
static void blocks(vkdnnHandle_t h, int width, int k)
{
    Values scores(3 * width);
    std::vector<int32_t> reference;
    for (int r = 0; r < 3; ++r)
    {
        float* row = scores.data() + r * width;
        for (int i = 0; i < width; i++)
        {
            row[i] = r == 0 ? float((i * 47) % 17 - 8) : 0;
        }
        if (r == 2)
        {
            row[0] = NAN;
            row[1] = -INFINITY;
            row[2] = INFINITY;
            row[3] = -0.0f;
        }
        std::vector<int> order(width);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j)
            {
                return !std::isnan(row[i]) && (std::isnan(row[j]) || row[i] > row[j]);
            });
        order.resize(k);
        std::sort(order.begin(), order.end());
        reference.insert(reference.end(), order.begin(), order.end());
    }
    Buffer x(scores), out(Values(k * 3, 0));
    auto ids = reinterpret_cast<int32_t*>(out.data);
    REQUIRE(vkdnnSelectBlocksEx(h, 3, width, k, x.data, ids) == VKDNN_STATUS_SUCCESS);
    std::vector<int32_t> result(3 * k);
    REQUIRE(vkMemcpy(result.data(), ids, result.size() * 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
    REQUIRE(reference == result);
    REQUIRE(vkdnnSelectBlocksEx(h, 3, width, width + 1, x.data, ids) == VKDNN_STATUS_BAD_PARAM);
}
static Values sequence(int n, int stride)
{
    Values x(n);
    for (int i = 0; i < n; i++)
    {
        x[i] = float((i * stride) % 29 - 14) / 17;
    }
    return x;
}
static void attention(vkdnnHandle_t h, vkdnnSdpaShape s, size_t offset = 1)
{
    int rows = s.batch * s.heads * s.queries, D = s.depth, K = s.keys, G = s.heads / s.kvHeads;
    auto q = sequence(rows * D, 7), k = sequence(s.batch * s.kvHeads * K * D, 3), v = sequence(int(k.size()), 11), dy = sequence(rows * D, 17);
    Values y(q.size()), prob(rows * K), dq(q.size()), dk(k.size()), dv(v.size());
    Buffer Q(q, offset), Keys(k, offset), V(v, offset), P(prob), Y(y), DY(dy, offset), S(prob), DQ(dq), DK(dk), DV(dv);
    REQUIRE(vkdnnSdpaForwardEx(h, s, Q.data, Keys.data, V.data, P.data, Y.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnSdpaBackwardEx(h, s, Q.data, Keys.data, V.data, P.data, DY.data, S.data, DQ.data, DK.data, DV.data) == VKDNN_STATUS_SUCCESS);
    for (int r = 0; r < rows; r++)
    {
        int start = r / s.queries / G * K;
        int limit = s.causal ? std::min(K, 1 + r % s.queries) : K;
        std::vector<double> scores(limit), dp(limit);
        double total = 0, mean = 0;
        for (int j = 0; j < limit; j++)
        {
            double dot = 0;
            for (int t = 0; t < D; t++)
            {
                dot += double(q[r * D + t]) * k[(start + j) * D + t];
                dp[j] += double(dy[r * D + t]) * v[(start + j) * D + t];
            }
            scores[j] = std::exp(s.scale * dot);
            total += scores[j];
        }
        for (int j = 0; j < limit; j++)
        {
            mean += dp[j] * scores[j] / total;
        }
        for (int j = 0; j < limit; j++)
        {
            double a = scores[j] / total, ds = s.scale * a * (dp[j] - mean);
            prob[r * K + j] = float(a);
            for (int t = 0; t < D; t++)
            {
                int i = r * D + t, u = (start + j) * D + t;
                y[i] += float(a * v[u]);
                dq[i] += float(ds * k[u]);
                dk[u] += float(ds * q[i]);
                dv[u] += float(a * dy[i]);
            }
        }
    }
    P.expect(prob);
    Y.expect(y);
    DQ.expect(dq);
    DK.expect(dk);
    DV.expect(dv);
    REQUIRE(vkdnnSdpaForwardEx(h, s, Q.data, Keys.data, V.data, P.data, Q.data) != VKDNN_STATUS_SUCCESS);
    vkdnnSdpaOptions options{ s, VKDNN_SDPA_MASK_NONE, 0, 0 };
    Buffer stats(Values(3 * rows, NAN), offset), streamY(Values(y.size(), NAN), offset), streamQ(Values(q.size(), NAN), offset), streamK(Values(k.size(), NAN), offset), streamV(Values(v.size(), NAN), offset);
    REQUIRE(vkdnnSdpaStreamingForwardEx(h, &options, Q.data, Keys.data, V.data, nullptr, stats.data, streamY.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnSdpaStreamingBackwardEx(h, &options, Q.data, Keys.data, V.data, nullptr, stats.data, streamY.data, DY.data, streamQ.data, streamK.data, streamV.data) == VKDNN_STATUS_SUCCESS);
    streamY.expect(y);
    streamQ.expect(dq);
    streamK.expect(dk);
    streamV.expect(dv);
}

// Cross-check tiled mask and dropout against unaligned streaming execution.
static void maskedTiles(vkdnnHandle_t h)
{
    constexpr int q = 97, k = 129, w = 32;
    vkdnnSdpaOptions o{ { 1, 4, 2, q, k, w, 1, .125f }, VKDNN_SDPA_MASK_QK, .25f, 12345678912345ull };
    Values bias = sequence(q * k, 5);
    std::fill_n(bias.begin() + k, k, -INFINITY);
    Buffer mask(bias, 3);
    auto run = [&](size_t offset)
    {
        Buffer Q(sequence(4 * q * w, 7), offset), K(sequence(2 * k * w, 3), offset), V(sequence(2 * k * w, 11), offset), DY(sequence(4 * q * w, 17), offset);
        Buffer stats(Values(12 * q, NAN), offset), Y(Values(Q.n, NAN), offset), DQ(Values(Q.n, NAN), offset), DK(Values(K.n, NAN), offset), DV(Values(V.n, NAN), offset);
        REQUIRE(vkdnnSdpaStreamingForwardEx(h, &o, Q.data, K.data, V.data, mask.data, stats.data, Y.data) == VKDNN_STATUS_SUCCESS);
        REQUIRE(vkdnnSdpaStreamingBackwardEx(h, &o, Q.data, K.data, V.data, mask.data, stats.data, Y.data, DY.data, DQ.data, DK.data, DV.data) == VKDNN_STATUS_SUCCESS);
        Values result;
        for (const Buffer* buf : { &Y, &DQ, &DK, &DV })
        {
            auto start = result.size();
            result.resize(start + buf->n);
            REQUIRE(vkMemcpy(result.data() + start, buf->data, buf->n * 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
        }
        return result;
    };
    auto expected = run(1), actual = run(4);
    for (size_t i = 0; i < actual.size(); ++i)
    {
        REQUIRE(std::abs(expected[i] - actual[i]) <= 3e-5f * (1 + std::abs(expected[i])));
    }
}
static void sparseExperts(vkdnnHandle_t h, int tokens, int experts, int k, int width, bool shared, float beta)
{
    const int slots = tokens * k, n = tokens * width;
    auto logits = sequence(tokens * experts, 11), x = sequence(slots * width, 9), dy = sequence(n, 5), skip = sequence(n, 7);
    Buffer L(logits), X(x), DY(dy), S(skip), I(Values(slots, 0)), P(Values(slots, 0)), Y(Values(n, 0));
    auto ids = reinterpret_cast<int32_t*>(I.data);
    const float initial = beta == 0 ? NAN : 2;
    Buffer DX(Values(x.size(), initial)), DW(Values(slots, initial)), DS(Values(n, initial)), DL(Values(logits.size(), initial));
    REQUIRE(vkdnnSelectBlocksEx(h, tokens, experts, k, L.data, ids) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeGateForwardEx(h, tokens, experts, k, L.data, ids, P.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeCombineForwardEx(h, tokens, k, width, X.data, P.data, shared ? S.data : nullptr, Y.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeCombineBackwardEx(h, tokens, k, width, X.data, P.data, DY.data, DX.data, DW.data, shared ? DS.data : nullptr, beta) == VKDNN_STATUS_SUCCESS);
    // Pass just the newly computed gradient into the gate.
    Buffer raw(Values(slots, 0)), temp(Values(x.size(), 0));
    REQUIRE(vkdnnMoeCombineBackwardEx(h, tokens, k, width, X.data, P.data, DY.data, temp.data, raw.data, nullptr, 0) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeGateBackwardEx(h, tokens, experts, k, P.data, ids, raw.data, DL.data, beta) == VKDNN_STATUS_SUCCESS);
    Values y(n), prob(slots), dx(x.size(), 2 * beta), dw(slots, 2 * beta), dl(logits.size(), 2 * beta), ds(n, 2 * beta);
    for (int r = 0; r < tokens; r++)
    {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b)
            {
                return logits[r * experts + a] > logits[r * experts + b];
            });
        order.resize(k);
        std::sort(order.begin(), order.end());
        double total = 0, mean = 0;
        std::vector<double> dot(k);
        for (int id : order)
        {
            total += std::exp(double(logits[r * experts + id]));
        }
        for (int j = 0; j < k; j++)
        {
            const int slot = r * k + j;
            double p = std::exp(double(logits[r * experts + order[j]])) / total;
            prob[slot] = float(p);
            for (int i = 0; i < width; i++)
            {
                int a = r * width + i, b = slot * width + i;
                y[a] += float(p * x[b]);
                dx[b] += float(p * dy[a]);
                dot[j] += double(dy[a]) * x[b];
            }
            dw[slot] += float(dot[j]);
            mean += p * dot[j];
        }
        for (int j = 0; j < k; j++)
        {
            dl[r * experts + order[j]] += float(prob[r * k + j] * (dot[j] - mean));
        }
    }
    if (shared)
    {
        for (int i = 0; i < n; i++)
        {
            y[i] += skip[i];
            ds[i] += dy[i];
        }
        DS.expect(ds);
    }
    P.expect(prob);
    Y.expect(y);
    DX.expect(dx);
    DW.expect(dw);
    DL.expect(dl);
    REQUIRE(vkdnnMoeCombineForwardEx(h, tokens, k, width, X.data, P.data, nullptr, X.data) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnMoeGateForwardEx(h, tokens, experts, k, L.data, nullptr, P.data) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnMoeCombineBackwardEx(h, tokens, k, width, X.data, P.data, DY.data, DX.data, nullptr, nullptr, 0) == VKDNN_STATUS_BAD_PARAM);
}
static void maskedExperts(vkdnnHandle_t h)
{
    Buffer logits({ 999, 1000, 1000, -1000, 2, 3, 4, 5 }), index(Values(8, 0)), p(Values(8, 0)), dw({ 1, 4, 7, 9, 2, 3, 4, 5 }), dl(Values(8, NAN));
    int32_t indices[] = { 1, 2, 2, -1, 4, -1, 8, 99 };
    auto ids = reinterpret_cast<int32_t*>(index.data);
    REQUIRE(vkMemcpy(ids, indices, sizeof(indices), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    REQUIRE(vkdnnMoeGateForwardEx(h, 2, 4, 4, logits.data, ids, p.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeGateBackwardEx(h, 2, 4, 4, p.data, ids, dw.data, dl.data, 0) == VKDNN_STATUS_SUCCESS);
    p.expect({ 1.f / 3, 1.f / 3, 1.f / 3, 0, 0, 0, 0, 0 });
    dl.expect({ 0, -1, 1, 0, 0, 0, 0, 0 });
    REQUIRE(vkdnnMoeGateForwardEx(h, 2, 4, 5, logits.data, ids, p.data) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnMoeCombineForwardEx(h, 65536, 65536, 1, logits.data, p.data, nullptr, dl.data) == VKDNN_STATUS_NOT_SUPPORTED);
}

static int32_t* words(Buffer& b) { return reinterpret_cast<int32_t*>(b.data); }
static void expectInts(Buffer& b, const std::vector<int32_t>& expected)
{
    std::vector<int32_t> out(b.n);
    REQUIRE(vkMemcpy(out.data(), b.data, b.n * 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
    REQUIRE(out == expected);
}
static void parallelTraining(vkdnnHandle_t h)
{
    // Nonuniform routes, invalid IDs and a partially filled final chunk.
    constexpr int tokens = 1051, k = 3, experts = 37, n = tokens * k;
    std::vector<int32_t> ids(n), prefix(experts + 1), packed(n, -1), inverse(n, -1);
    for (int i = 0; i < n; ++i)
    {
        ids[i] = i % 5 == 0 ? 0 : (i * 17) % 41 - 1;
    }
    int cursor = 0;
    for (int e = 0; e < experts; ++e)
    {
        prefix[e] = cursor;
        for (int i = 0; i < n; ++i)
        {
            if (ids[i] == e)
            {
                packed[cursor] = i;
                inverse[i] = cursor++;
            }
        }
    }
    prefix[experts] = cursor;
    Buffer input(Values(n, 0)), offsets(Values(experts + 1, 0)), map(Values(n, 0)), slots(Values(n, 0));
    REQUIRE(vkMemcpy(words(input), ids.data(), n * 4, vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    REQUIRE(vkdnnMoePlanEx(h, tokens, experts, k, words(input), words(offsets), words(map), words(slots)) == VKDNN_STATUS_SUCCESS);
    expectInts(offsets, prefix);
    expectInts(map, packed);
    expectInts(slots, inverse);
    for (int inner : { 1, 64, 67, 513 })
    {
        int outer = inner == 1 ? 257 : 65;
        int width = inner == 1 ? 768 : 39;
        Values x(outer * width * inner), sum(outer * inner), norm(outer * inner), peak(outer * inner, -INFINITY);
        for (int i = 0; i < int(x.size()); ++i)
        {
            int row = i / (width * inner) * inner + i % inner;
            float value = float(i % 17 - 8) * .125f;
            x[i] = value;
            sum[row] += value;
            norm[row] += value * value;
            peak[row] = std::max(peak[row], value);
        }
        for (auto& v : norm)
        {
            v = std::sqrt(v);
        }
        Buffer src(x, 4), dst(Values(sum.size(), 0));
        REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_NORM2, outer, width, inner, src.data, dst.data) == VKDNN_STATUS_SUCCESS);
        dst.expect(norm);
        REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_ADD, outer, width, inner, src.data, dst.data) == VKDNN_STATUS_SUCCESS);
        dst.expect(sum);
        REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_AVG, outer, width, inner, src.data, dst.data) == VKDNN_STATUS_SUCCESS);
        for (auto& v : sum) { v /= width; }
        dst.expect(sum);
        REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_MAX, outer, width, inner, src.data, dst.data) == VKDNN_STATUS_SUCCESS);
        dst.expect(peak);
    }
}
static void expertDispatch(vkdnnHandle_t h)
{
    const int32_t routes[] = { 2, 0, -1, 2, 7, 0 };
    Buffer ids(Values(6, 0)), offsets(Values(4, 0)), packed(Values(6, 0)), slots(Values(6, 0));
    REQUIRE(vkMemcpy(ids.data, routes, sizeof(routes), vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    REQUIRE(vkdnnMoePlanEx(h, 3, 3, 2, words(ids), words(offsets), words(packed), words(slots)) == VKDNN_STATUS_SUCCESS);
    Buffer input({ 1, 2, 3, 4, 5, 6 }), expert(Values(12, NAN)), output(Values(12, NAN)), dx(Values(6, 2));
    REQUIRE(vkdnnMoeReorderEx(h, 3, 2, 2, 2, words(packed), input.data, expert.data, 0) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeReorderEx(h, 3, 2, 2, 1, words(slots), expert.data, output.data, 0) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnMoeDispatchBackwardEx(h, 3, 2, 2, words(slots), expert.data, dx.data, .5f) == VKDNN_STATUS_SUCCESS);
    expectInts(offsets, { 0, 2, 2, 4 });
    expectInts(packed, { 1, 5, 0, 3, -1, -1 });
    expectInts(slots, { 2, 0, -1, 3, -1, 1 });
    expert.expect({ 1, 2, 5, 6, 1, 2, 3, 4, 0, 0, 0, 0 });
    output.expect({ 1, 2, 1, 2, 0, 0, 3, 4, 0, 0, 5, 6 });
    dx.expect({ 3, 5, 4, 5, 6, 7 });
    Buffer logits(Values(9, 0)), scratch(Values(3, NAN)), loss({ NAN }), dl(Values(9, NAN));
    REQUIRE(vkdnnMoeBalanceLossEx(h, 3, 3, 2, logits.data, words(offsets), 1, scratch.data, loss.data, dl.data, 0) == VKDNN_STATUS_SUCCESS);
    loss.expect({ 2.f / 3 });
    Values ref(9, 1.f / 27);
    for (int i = 1; i < 9; i += 3)
    {
        ref[i] = -2.f / 27;
    }
    dl.expect(ref);
    REQUIRE(vkdnnMoePlanEx(h, 3, 3, 2, words(ids), words(offsets), words(slots), words(slots)) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnMoeReorderEx(h, 3, 2, 2, 3, words(packed), input.data, expert.data, 0) == VKDNN_STATUS_BAD_PARAM);
}
static void gradientUtilities(vkdnnHandle_t h)
{
    Buffer x({ -2, 3, 0, 4 }), y(Values(4, NAN)), flag({ 0 }), bad({ NAN, INFINITY });
    REQUIRE(vkdnnUnscaleCheckEx(h, 4, x.data, .5f, words(flag)) == VKDNN_STATUS_SUCCESS);
    expectInts(flag, { 0 });
    REQUIRE(vkdnnAccumulateGradEx(h, 4, x.data, y.data, 2, 0) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnAccumulateGradEx(h, 4, x.data, y.data, 1, .5f) == VKDNN_STATUS_SUCCESS);
    y.expect({ -2, 3, 0, 4 });
    REQUIRE(vkdnnUnscaleCheckEx(h, 2, bad.data, 1, words(flag)) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnUnscaleCheckEx(h, 4, x.data, 1, words(flag)) == VKDNN_STATUS_SUCCESS);
    expectInts(flag, { 1 });
    REQUIRE(vkdnnUnscaleCheckEx(h, 4, x.data, 0, words(flag)) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnAccumulateGradEx(h, 5, x.data, y.data, 1, 0) == VKDNN_STATUS_BAD_PARAM);
}
static void maskedAttention(vkdnnHandle_t h)
{
    vkdnnSdpaOptions o{ { 1, 1, 1, 2, 2, 1, 0, 1 }, VKDNN_SDPA_MASK_QK, 0, 123 };
    Buffer q({ 1, 2 }), k({ 0, 0 }), v({ 1, 3 }), mask({ 0, 0, -INFINITY, -INFINITY }), stats(Values(6, NAN)), y({ NAN, NAN }), dy({ 2, 3 }), dq({ NAN, NAN }), dk({ NAN, NAN }), dv({ NAN, NAN });
    auto forward = [&]
    {
        return vkdnnSdpaStreamingForwardEx(h, &o, q.data, k.data, v.data, mask.data, stats.data, y.data);
    };
    auto backward = [&]
    {
        return vkdnnSdpaStreamingBackwardEx(h, &o, q.data, k.data, v.data, mask.data, stats.data, y.data, dy.data, dq.data, dk.data, dv.data);
    };
    REQUIRE(forward() == VKDNN_STATUS_SUCCESS);
    REQUIRE(backward() == VKDNN_STATUS_SUCCESS);
    y.expect({ 2, 0 });
    dq.expect({ 0, 0 });
    dk.expect({ -1, 1 });
    dv.expect({ 1, 1 });
    o.dropout = .5f;
    for (int i = 0; i < 2; ++i)
    {
        REQUIRE(forward() == VKDNN_STATUS_SUCCESS);
        REQUIRE(backward() == VKDNN_STATUS_SUCCESS);
        float value = 0;
        REQUIRE(vkMemcpy(&value, y.data, 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
        REQUIRE(value == 0 || value == 1 || value == 3 || value == 4);
        float first = (value == 1 || value == 4) ? 1.f : 0.f, second = value >= 3 ? 1.f : 0.f;
        y.expect({ value, 0 });
        dv.expect({ 2 * first, 2 * second });
        dk.expect({ 2 * first - value, 6 * second - value });
        dq.expect({ 0, 0 });
    }
    o.dropout = 1;
    REQUIRE(forward() == VKDNN_STATUS_BAD_PARAM);
    o.dropout = 0;
    o.mask = VKDNN_SDPA_MASK_NONE;
    REQUIRE(forward() == VKDNN_STATUS_BAD_PARAM);
}
static void train(vkdnnHandle_t h)
{
    Buffer a({ 3, -4, 4, 3, 0, 0 }), b({ 0, 0 }), norm({ 0 });
    for (auto op : { VKDNN_REDUCE_TENSOR_ADD, VKDNN_REDUCE_TENSOR_AVG, VKDNN_REDUCE_TENSOR_MAX, VKDNN_REDUCE_TENSOR_NORM2 })
    {
        REQUIRE(vkdnnReduceAxisEx(h, op, 1, 3, 2, a.data, b.data) == VKDNN_STATUS_SUCCESS);
        if (op == VKDNN_REDUCE_TENSOR_ADD)
        {
            b.expect({ 7, -1 });
        }
        if (op == VKDNN_REDUCE_TENSOR_AVG)
        {
            b.expect({ 7.f / 3, -1.f / 3 });
        }
        if (op == VKDNN_REDUCE_TENSOR_MAX)
        {
            b.expect({ 4, 3 });
        }
    }
    b.expect({ 5, 5 });
    REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_NORM2, 1, 2, 1, b.data, norm.data) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkdnnClipGradNormEx(h, 6, a.data, norm.data, std::sqrt(12.5f)) == VKDNN_STATUS_SUCCESS);
    a.expect({ 1.5f, -2, 2, 1.5f, 0, 0 });
    Buffer g(sequence(129, 3)), w(Values(129, 1)), m(Values(129, 0)), v(Values(129, 0));
    Values weights(129, 1), first(129), second(129);
    auto grad = sequence(129, 3);
    for (int t = 1; t <= 4; t++)
    {
        REQUIRE(vkdnnAdamWUpdateEx(h, 129, g.data, w.data, m.data, v.data, .01f, .9f, .99f, 1e-6f, .1f, t) == VKDNN_STATUS_SUCCESS);
        for (int i = 0; i < 129; i++)
        {
            first[i] = .9f * first[i] + .1f * grad[i];
            second[i] = .99f * second[i] + .01f * grad[i] * grad[i];
            weights[i] = .999f * weights[i] - .01f * grad[i] / (std::abs(grad[i]) + 1e-6f);
        }
    }
    w.expect(weights);
    m.expect(first);
    v.expect(second);
    REQUIRE(vkdnnAdamWUpdateEx(h, 129, g.data, w.data, m.data, v.data, .01f, .9f, .99f, 1e-6f, .1f, 0) == VKDNN_STATUS_BAD_PARAM);
    REQUIRE(vkdnnClipGradNormEx(h, 7, a.data, norm.data, 1) == VKDNN_STATUS_BAD_PARAM);
}
}    //namespace vkdnn
int main()
{
    using namespace vkdnn;
    int count = 0;
    auto status = vkGetDeviceCount(&count);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && !count))
    {
        return 77;
    }
    REQUIRE(status == vkdnnSuccess && vkSetDevice(0) == vkdnnSuccess);
    vkdnnHandle_t h = nullptr;
    REQUIRE(vkdnnCreate(&h) == VKDNN_STATUS_SUCCESS);
    for (auto mode : { vkdnnExecutionAsynchronous, vkdnnExecutionSynchronous })
    {
        REQUIRE(vkSetExecutionMode(mode) == vkdnnSuccess);
        blocks(h, 7, 1);
        blocks(h, 4, 4);
        blocks(h, 19, 2);
        blocks(h, 32, 4);
        blocks(h, 64, 64);
        blocks(h, 257, 65);
        blocks(h, 4097, 256);
        maskedTiles(h);
        // Output and dQ split over keys, including a partial last batch of KV heads.
        attention(h, { 1, 3, 3, 512, 1024, 32, 0, .125f }, 4);
        attention(h, { 1, 4, 1, 16, 1024, 64, 0, .125f }, 4);
        // Split online softmax, dense gradients and wide forward normalization.
        attention(h, { 1, 4, 1, 3, 1031, 64, 0, .125f }, 4);
        attention(h, { 2, 4, 2, 16, 77, 40, 0, .125f }, 4);
        attention(h, { 1, 2, 2, 31, 55, 32, 1, .125f }, 4);
        attention(h, { 1, 1, 1, 1056, 2048, 32, 1, .125f }, 4);
        // Aligned GQA, partial tiles, scalar depth, and long single-head splits.
        attention(h, { 1, 4, 1, 128, 128, 64, 1, .125f }, 4);
        attention(h, { 2, 6, 2, 75, 99, 32, 0, .125f }, 4);
        attention(h, { 2, 4, 2, 65, 129, 67, 1, .125f }, 4);
        attention(h, { 1, 1, 1, 576, 2048, 32, 1, .125f }, 4);
        attention(h, { 2, 3, 3, 7, 5, 11, 0, .25f });
        attention(h, { 2, 8, 2, 11, 129, 67, 0, .125f });
        attention(h, { 1, 8, 2, 128, 65, 16, 1, .125f });
        attention(h, { 1, 3, 3, 2, 513, 33, 0, .25f });
        attention(h, { 1, 8, 1, 9, 64, 32, 1, .5f });
        attention(h, { 1, 4, 1, 1, 8192, 64, 0, .125f });
        attention(h, { 1, 2, 1, 65, 513, 68, 0, .125f }, 4);
        attention(h, { 1, 2, 1, 2, 515, 128, 0, .125f }, 4);
        attention(h, { 1, 2, 1, 65, 513, 32, 1, .125f }, 4);
        sparseExperts(h, 1, 8, 1, 1, false, 0);
        sparseExperts(h, 7, 17, 4, 129, true, 0);
        sparseExperts(h, 3, 131, 65, 67, true, -0.5f);
        maskedExperts(h);
        mixedTraining(h);
        broadcastAddGradient(h, 1, 3, 5, 17, 1);
        broadcastAddGradient(h, 19, 4, 6, 33, 4);
        broadcastAddGradient(h, 17, 3, 7, 11, 1);
        for (int width : { 1, 31, 32, 33, 241, 256, 257 })
        {
            Values x(3 * width, 0);
            x[width - 1] = -3;
            x[2 * width] = 4;
            Buffer input(x), output(Values(3, NAN));
            REQUIRE(vkdnnReduceAxisEx(h, VKDNN_REDUCE_TENSOR_NORM2, 3, width, 1, input.data, output.data) == VKDNN_STATUS_SUCCESS);
            output.expect({ 3, 0, 4 });
        }
        panelProjection(h);
        packedProjection(h);
        rangeAttention(h);
        parallelTraining(h);
        expertDispatch(h);
        gradientUtilities(h);
        maskedAttention(h);
        train(h);
    }
    REQUIRE(vkdnnDestroy(h) == VKDNN_STATUS_SUCCESS);
    REQUIRE(vkDeviceReset() == vkdnnSuccess);
}
