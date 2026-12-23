#include "vkdnn/vkdnn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace
{
void check(bool ok, int line)
{
    if (!ok)
    {
        std::fprintf(stderr, "training_primitives:%d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) check((x), __LINE__)
#define DNN(x) CHECK((x) == VKDNN_STATUS_SUCCESS)
#define RT(x) CHECK((x) == vkdnnSuccess)

struct Device
{
    float* base = nullptr;
    int size, offset;
    explicit Device(int n, int prefix = 1) : size(n), offset(prefix)
    {
        void* ptr = nullptr;
        RT(vkMalloc(&ptr, (n + offset + 1) * sizeof(float)));
        base = static_cast<float*>(ptr);
        put(std::vector<float>(n, nan()));
    }
    ~Device() { RT(vkFree(base)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    static float nan() { return std::numeric_limits<float>::quiet_NaN(); }
    float* data() const { return base + offset; }
    void put(const std::vector<float>& x)
    {
        CHECK(int(x.size()) == size);
        std::vector<float> src(offset, 321);
        src.insert(src.end(), x.begin(), x.end());
        src.push_back(-789);
        RT(vkMemcpy(base, src.data(), src.size() * sizeof(float), vkdnnMemcpyHostToDevice));
    }
    std::vector<float> get() const
    {
        std::vector<float> dst(size + offset + 1);
        RT(vkMemcpy(dst.data(), base, dst.size() * sizeof(float), vkdnnMemcpyDeviceToHost));
        CHECK(std::all_of(dst.begin(), dst.begin() + offset, [](float v)
                  {
                      return v == 321;
                  })
            && dst.back() == -789);
        return { dst.begin() + offset, dst.end() - 1 };
    }
};

struct Descriptor
{
    vkdnnTensorDescriptor_t d = nullptr;
    Descriptor() { DNN(vkdnnCreateTensorDescriptor(&d)); }
    Descriptor(int n, int c, int h, int w) : Descriptor()
    {
        DNN(vkdnnSetTensor4dDescriptor(d, VKDNN_TENSOR_NCHW, VKDNN_DATA_FLOAT, n, c, h, w));
    }
    ~Descriptor() { DNN(vkdnnDestroyTensorDescriptor(d)); }
};

const float one = 1, zero = 0;
constexpr double eps = 1e-4;

std::vector<float> signal(int size, int salt)
{
    std::vector<float> x(size);
    for (int i = 0; i < size; ++i) { x[i] = ((i * salt + 29) % 41 - 20) * 0.07f; }
    return x;
}

void compare(const Device& actual, const std::vector<double>& expected)
{
    auto values = actual.get();
    CHECK(values.size() == expected.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        if (!(std::abs(values[i] - expected[i]) <= 4e-5 * (1 + std::abs(expected[i]))))
        {
            std::fprintf(stderr, "offset %zu: expected %.9f, got %.9f\n", i, expected[i], values[i]);
            CHECK(false);
        }
    }
}

void batch(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, int n = 3, int c = 4, int h = 5, int w = 7, int alignment = 1)
{
    const int spatial = h * w, count = n * c * spatial;
    bool activation = mode == VKDNN_BATCHNORM_PER_ACTIVATION;
    int owners = activation ? c * spatial : c, inner = count / owners;
    Descriptor full(n, c, h, w), param;
    DNN(vkdnnDeriveBNTensorDescriptor(param.d, full.d, mode));
    Device x(count, alignment), y(count, alignment), dy(count, alignment), dx(count, alignment), scale(owners), bias(owners), runningMean(owners), runningVar(owners), savedMean(owners), savedInv(owners), ds(owners), db(owners);
    auto hx = signal(count, 17), hy = signal(count, 11), hd = signal(count, 7), hs = signal(owners, 19), hb = signal(owners, 23);
    x.put(hx);
    dy.put(hd);
    scale.put(hs);
    bias.put(hb);
    float alpha = 0.8f, beta = -0.25f;
    float alphaParam = 0.7f, betaParam = 0.5f;
    auto owner = [&](int i)
    {
        return activation ? i % owners : (i / spatial) % c;
    };
    std::vector<double> mean(owners), sum2(owners), inv(owners), expected(count), xv(count), dsRef(owners), dbRef(owners), dxRef(count), runningM(owners), runningV(owners);
    for (int i = 0; i < count; ++i) { mean[owner(i)] += double(hx[i]) / inner; }
    for (int i = 0; i < count; ++i)
    {
        double dev = hx[i] - mean[owner(i)];
        sum2[owner(i)] += dev * dev;
    }
    for (int j = 0; j < owners; ++j) { inv[j] = 1 / std::sqrt(sum2[j] / inner + eps); }
    DNN(vkdnnBatchNormalizationForwardTraining(handle, mode, &one, &zero, full.d, x.data(), full.d, y.data(), param.d,
        scale.data(), bias.data(), 1, runningMean.data(), runningVar.data(), eps, savedMean.data(), savedInv.data()));
    for (int j = 0; j < owners; ++j) { runningV[j] = sum2[j] / (inner - 1); }
    compare(runningMean, mean);
    compare(runningVar, runningV);
    compare(savedMean, mean);
    compare(savedInv, inv);
    for (int i = 0; i < count; ++i)
    {
        int j = owner(i);
        xv[i] = (hx[i] - mean[j]) * inv[j];
        expected[i] = hs[j] * xv[i] + hb[j];
        dsRef[j] += hd[i] * xv[i];
        dbRef[j] += hd[i];
    }
    compare(y, expected);
    for (int i = 0; i < count; ++i)
    {
        int j = owner(i);
        dxRef[i] = hs[j] * inv[j] * (hd[i] - (dbRef[j] + xv[i] * dsRef[j]) / inner);
    }
    DNN(vkdnnBatchNormalizationBackward(handle, mode, &one, &zero, &one, &zero, full.d, x.data(), full.d, dy.data(), full.d, dx.data(), param.d,
        scale.data(), ds.data(), db.data(), eps, savedMean.data(), savedInv.data()));
    compare(ds, dsRef);
    compare(db, dbRef);
    compare(dx, dxRef);
    DNN(vkdnnBatchNormalizationBackward(handle, mode, &alpha, &beta, &alphaParam, &betaParam, full.d, x.data(), full.d, dy.data(), full.d, dx.data(), param.d,
        scale.data(), ds.data(), db.data(), eps, nullptr, nullptr));
    for (double& v : dsRef) { v *= alphaParam + betaParam; }
    for (double& v : dbRef) { v *= alphaParam + betaParam; }
    for (double& v : dxRef) { v *= alpha + beta; }
    compare(ds, dsRef);
    compare(db, dbRef);
    compare(dx, dxRef);
    for (float& v : hx) { v = v * 2 + 1; }
    x.put(hx);
    DNN(vkdnnBatchNormalizationForwardTraining(handle, mode, &alpha, &beta, full.d, x.data(), full.d, y.data(), param.d,
        scale.data(), bias.data(), 0.25, runningMean.data(), runningVar.data(), eps, nullptr, nullptr));
    for (int i = 0; i < count; ++i)
    {
        int j = owner(i);
        const double inv2 = 1.0 / std::sqrt(4 * sum2[j] / inner + eps);
        expected[i] = alpha * (hs[j] * ((hx[i] - (2 * mean[j] + 1)) * inv2) + hb[j]) + beta * expected[i];
    }
    compare(y, expected);
    for (int j = 0; j < owners; ++j)
    {
        runningM[j] = 1.25 * mean[j] + 0.25;
        runningV[j] *= 1.75;
    }
    compare(runningMean, runningM);
    compare(runningVar, runningV);
    y.put(hy);
    DNN(vkdnnBatchNormalizationForwardInference(handle, mode, &alpha, &beta, full.d, x.data(), full.d, y.data(), param.d,
        scale.data(), bias.data(), runningMean.data(), runningVar.data(), eps));
    for (int i = 0; i < count; ++i)
    {
        int j = owner(i);
        expected[i] = alpha * (hs[j] * ((hx[i] - runningM[j]) / std::sqrt(runningV[j] + eps)) + hb[j]) + beta * hy[i];
    }
    compare(y, expected);
    CHECK(vkdnnBatchNormalizationForwardTraining(handle, mode, &one, &zero, full.d, x.data(), full.d, y.data(), param.d,
              scale.data(), bias.data(), 0.5, runningMean.data(), nullptr, eps, nullptr, nullptr)
        == VKDNN_STATUS_BAD_PARAM);
    compare(y, expected);
}

void batchInferenceVector(vkdnnHandle_t handle, int width)
{
    constexpr int n = 2, c = 3;
    int spatial = 4 * width, count = n * c * spatial;
    constexpr auto mode = VKDNN_BATCHNORM_SPATIAL;
    Descriptor full(n, c, 4, width), param;
    DNN(vkdnnDeriveBNTensorDescriptor(param.d, full.d, mode));
    Device x(count, 4), y(count, 8), scale(c), bias(c), mean(c), var(c);
    auto hx = signal(count, 13), hy = signal(count, 17);
    auto hs = signal(c, 7), hb = signal(c, 19), hm = signal(c, 23);
    const std::vector<float> hv{ 0.2f, 1.0f, 2.0f };
    x.put(hx);
    scale.put(hs);
    bias.put(hb);
    mean.put(hm);
    var.put(hv);
    auto infer = [&](float alpha, float beta)
    {
        DNN(vkdnnBatchNormalizationForwardInference(handle, mode, &alpha, &beta, full.d, x.data(), full.d, y.data(), param.d,
            scale.data(), bias.data(), mean.data(), var.data(), eps));
    };
    std::vector<double> expected(count);
    infer(one, zero);
    for (int i = 0; i < count; ++i)
    {
        int ch = i / spatial % c;
        expected[i] = hs[ch] * (double(hx[i]) - hm[ch]) / std::sqrt(hv[ch] + eps) + hb[ch];
    }
    compare(y, expected);
    y.put(hy);
    infer(0.75f, -0.5f);
    for (int i = 0; i < count; ++i) { expected[i] = 0.75 * expected[i] - 0.5 * hy[i]; }
    compare(y, expected);
    hx.back() = Device::nan();
    x.put(hx);
    infer(one, zero);
    CHECK(std::isnan(y.get().back()));
    infer(zero, zero);
    compare(y, std::vector<double>(count));
}

void batchNonfinite(vkdnnHandle_t handle, int n = 2, int spatial = 1024, int alignment = 1)
{
    constexpr int channels = 2;
    const int count = n * channels * spatial;
    constexpr auto mode = VKDNN_BATCHNORM_SPATIAL;
    Descriptor full(n, channels, 1, spatial), param;
    DNN(vkdnnDeriveBNTensorDescriptor(param.d, full.d, mode));
    Device x(count, alignment), y(count, alignment), dy(count, alignment), dx(count, alignment), scale(channels), bias(channels), runningMean(channels), runningVar(channels);
    Device mean(channels), inv(channels), ds(channels), db(channels);
    constexpr float common = 1048576.0f;
    std::vector<float> input(count, 2.0f);
    input[spatial / 2] = Device::nan();
    for (int batch = 0; batch < n; ++batch)
    {
        std::fill_n(input.begin() + (batch * channels + 1) * spatial, spatial, common + (batch % 2 == 0 ? 1.0f : -1.0f));
    }
    x.put(input);
    dy.put(std::vector<float>(count, 1.0f));
    scale.put({ 1.0f, 1.0f });
    bias.put({ 3.0f, 3.0f });
    runningMean.put({ 7.0f, 8.0f });
    runningVar.put({ 9.0f, 10.0f });
    DNN(vkdnnBatchNormalizationForwardTraining(handle, mode, &one, &zero, full.d, x.data(), full.d, y.data(), param.d,
        scale.data(), bias.data(), 0, runningMean.data(), runningVar.data(), eps, mean.data(), inv.data()));
    CHECK(runningMean.get() == std::vector<float>({ 7.0f, 8.0f }));
    CHECK(runningVar.get() == std::vector<float>({ 9.0f, 10.0f }));
    auto output = y.get();
    const double expectedInv = 1.0 / std::sqrt(1.0 + eps);
    for (int i = 0; i < count; ++i)
    {
        if (i / spatial % channels == 0) { CHECK(std::isnan(output[i])); }
        else
        {
            CHECK(std::abs(output[i] - (3.0 + (input[i] - common) * expectedInv)) < 1e-5);
        }
    }
    CHECK(std::isnan(mean.get()[0]) && std::isnan(inv.get()[0]));
    CHECK(mean.get()[1] == common && std::abs(inv.get()[1] - expectedInv) < 1e-5);
    DNN(vkdnnBatchNormalizationBackward(handle, mode, &one, &zero, &one, &zero, full.d, x.data(), full.d, dy.data(), full.d, dx.data(), param.d,
        scale.data(), ds.data(), db.data(), eps, mean.data(), inv.data()));
    auto gradient = dx.get();
    for (int i = 0; i < count; ++i)
    {
        CHECK(i / spatial % channels == 0 ? std::isnan(gradient[i]) : gradient[i] == 0.0f);
    }
    auto dsResult = ds.get();
    CHECK(std::isnan(dsResult[0]) && dsResult[1] == 0.0f);
    const double samples = double(n) * spatial;
    compare(db, { samples, samples });
    DNN(vkdnnBatchNormalizationBackward(handle, mode, &zero, &zero, &zero, &zero, full.d, x.data(), full.d, dy.data(), full.d, dx.data(), param.d,
        scale.data(), ds.data(), db.data(), eps, nullptr, nullptr));
    compare(dx, std::vector<double>(count));
    compare(ds, { 0, 0 });
    compare(db, { 0, 0 });
}

void group(vkdnnHandle_t handle, int width = 7, int height = 5, int n = 3, int groups = 2)
{
    constexpr int channels = 6;
    const int spatial = width * height, inner = channels / groups * spatial, count = n * channels * spatial;
    Device x(count), y(count), dy(count), dx(count), scale(channels), bias(channels), mean(n * groups), inv(n * groups), ds(channels), db(channels);
    auto hx = signal(count, 13), hd = signal(count, 5), hs = signal(channels, 23), hb = signal(channels, 17);
    x.put(hx);
    dy.put(hd);
    scale.put(hs);
    bias.put(hb);
    vkdnnTensorView xv{ n, channels, height, width, x.data(), dx.data() };
    vkdnnTensorView yv{ n, channels, height, width, y.data(), dy.data() };
    DNN(vkdnnGroupNormForwardEx(handle, xv, yv, groups, float(eps), scale.data(), bias.data(), mean.data(), inv.data()));
    DNN(vkdnnGroupNormBackwardEx(handle, xv, yv, groups, scale.data(), mean.data(), inv.data(), ds.data(), db.data()));
    std::vector<double> ym(count), dm(count), mm(n * groups), im(n * groups), dsRef(channels), dbRef(channels);
    for (int g = 0; g < n * groups; ++g)
    {
        int base = g * inner;
        double m = 0, s2 = 0;
        for (int j = 0; j < inner; ++j) { m += double(hx[base + j]) / inner; }
        for (int j = 0; j < inner; ++j)
        {
            double dev = hx[base + j] - m;
            s2 += dev * dev;
        }
        mm[g] = m;
        im[g] = 1 / std::sqrt(s2 / inner + eps);
        double dg = 0, xdg = 0;
        for (int i = base; i < base + inner; ++i)
        {
            int c = i / spatial % channels;
            double hat = (hx[i] - m) * im[g];
            ym[i] = hat * hs[c] + hb[c];
            dsRef[c] += hat * hd[i];
            dbRef[c] += hd[i];
            double grad = double(hs[c]) * hd[i];
            dg += grad;
            xdg += hat * grad;
        }
        for (int i = base; i < base + inner; ++i)
        {
            int c = i / spatial % channels;
            double hat = (hx[i] - m) * im[g];
            dm[i] = im[g] * (double(hs[c]) * hd[i] - (dg + hat * xdg) / inner);
        }
    }
    compare(y, ym);
    compare(dx, dm);
    compare(mean, mm);
    compare(inv, im);
    compare(ds, dsRef);
    compare(db, dbRef);
    CHECK(vkdnnGroupNormForwardEx(handle, xv, yv, 4, float(eps), scale.data(), bias.data(), mean.data(), inv.data()) == VKDNN_STATUS_BAD_PARAM);
    yv.data = x.data();
    CHECK(vkdnnGroupNormForwardEx(handle, xv, yv, groups, float(eps), scale.data(), bias.data(), mean.data(), inv.data()) == VKDNN_STATUS_NOT_SUPPORTED);
}

void lrn(vkdnnHandle_t handle)
{
    constexpr int n = 2, channels = 5, spatial = 7, width = 4, count = n * channels * spatial;
    constexpr double alpha = 0.4, beta = 0.6, k = 1.1;
    Descriptor full(n, channels, 1, spatial);
    Device x(count), y(count), dx(count), dy(count);
    auto hx = signal(count, 11), hd = signal(count, 17), old = signal(count, 5);
    x.put(hx);
    dy.put(hd);
    dx.put(old);
    vkdnnLRNDescriptor_t desc;
    DNN(vkdnnCreateLRNDescriptor(&desc));
    DNN(vkdnnSetLRNDescriptor(desc, width, alpha, beta, k));
    CHECK(vkdnnSetLRNDescriptor(desc, 17, alpha, beta, k) == VKDNN_STATUS_BAD_PARAM);
    unsigned actualWidth = 0;
    double actualAlpha = 0, actualBeta = 0, actualK = 0;
    DNN(vkdnnGetLRNDescriptor(desc, &actualWidth, &actualAlpha, &actualBeta, &actualK));
    CHECK(actualWidth == width && actualAlpha == alpha && actualBeta == beta && actualK == k);
    CHECK(vkdnnGetLRNDescriptor(desc, nullptr, &actualAlpha, &actualBeta, &actualK) == VKDNN_STATUS_BAD_PARAM);

    DNN(vkdnnLRNCrossChannelForward(handle, desc, VKDNN_LRN_CROSS_CHANNEL_DIM1, &one, full.d, x.data(), &zero, full.d, y.data()));
    auto f = [&](const std::vector<float>& input, std::vector<double>* output)
    {
        double loss = 0;
        for (int i = 0; i < count; ++i)
        {
            int c = i / spatial % channels;
            double sum = 0;
            for (int j = std::max(0, c - 1); j <= std::min(channels - 1, c + 2); ++j)
            {
                double v = input[i + (j - c) * spatial];
                sum += v * v;
            }
            double v = input[i] * std::pow(k + (alpha / width) * sum, -beta);
            if (output) { (*output)[i] = v; }
            loss += hd[i] * v;
        }
        return loss;
    };
    std::vector<double> expected(count), derivative(count);
    f(hx, &expected);
    compare(y, expected);
    float da = -0.5f, db = 0.875f;
    DNN(vkdnnLRNCrossChannelBackward(handle, desc, VKDNN_LRN_CROSS_CHANNEL_DIM1, &da, full.d, y.data(), full.d, dy.data(), full.d, x.data(), &db, full.d, dx.data()));
    for (int i = 0; i < count; ++i)
    {
        auto a = hx, b = hx;
        a[i] += 0.002f;
        b[i] -= 0.002f;
        derivative[i] = da * (f(a, nullptr) - f(b, nullptr)) / (a[i] - b[i]) + db * old[i];
    }
    compare(dx, derivative);
    DNN(vkdnnDestroyLRNDescriptor(desc));
}

void lrnBackwardTile(vkdnnHandle_t handle, int spatial, unsigned width, bool aligned, int n = 42, int channels = 49, bool nonfinite = false)
{
    constexpr double alpha = 0.4, beta = 0.6, k = 1.1;
    const int count = n * channels * spatial;
    const int offset = aligned ? 4 : 1;
    Descriptor full(n, channels, 1, spatial);
    Device x(count, offset), y(count, offset * 2), dy(count, offset * 3), dx(count, offset * 4);
    auto hx = signal(count, 11), hy = signal(count, 13), hd = signal(count, 17), old = signal(count, 5);
    if (nonfinite)
    {
        hx[spatial + 1] = Device::nan();
        hx[7 * spatial + 2] = std::numeric_limits<float>::infinity();
        hx[8 * spatial + 3] = (std::numeric_limits<float>::max)();
        hy[11 * spatial + 4] = Device::nan();
        hy[12 * spatial + 5] = (std::numeric_limits<float>::max)();
        hd[12 * spatial + 5] = 2.0f;
        old[0] = Device::nan();
    }
    x.put(hx);
    y.put(hy);
    dy.put(hd);
    vkdnnLRNDescriptor_t desc;
    DNN(vkdnnCreateLRNDescriptor(&desc));
    DNN(vkdnnSetLRNDescriptor(desc, width, alpha, beta, k));
    const int behind = int(width - 1) / 2, ahead = int(width) - behind - 1;
    std::vector<double> base(count), term(count), expected(count);
    for (int i = 0; i < count; ++i)
    {
        const int c = i / spatial % channels;
        double sum = 0;
        for (int j = std::max(0, c - behind); j <= std::min(channels - 1, c + ahead); ++j)
        {
            const double v = hx[i + (j - c) * spatial];
            sum += v * v;
        }
        if (nonfinite && sum > (std::numeric_limits<float>::max)()) { sum = std::numeric_limits<double>::infinity(); }
        base[i] = k + alpha / width * sum;
        double product = double(hd[i]) * hy[i];
        if (nonfinite && product > (std::numeric_limits<float>::max)()) { product = std::numeric_limits<double>::infinity(); }
        term[i] = product / base[i];
    }
    const float da = -0.75f;
    for (const float db : { -zero, 0.625f })
    {
        if (db != 0) { dx.put(old); }
        DNN(vkdnnLRNCrossChannelBackward(handle, desc, VKDNN_LRN_CROSS_CHANNEL_DIM1, &da, full.d, y.data(), full.d, dy.data(), full.d, x.data(), &db, full.d, dx.data()));
        for (int i = 0; i < count; ++i)
        {
            const int c = i / spatial % channels;
            double sum = 0;
            for (int j = std::max(0, c - ahead); j <= std::min(channels - 1, c + behind); ++j)
            {
                sum += term[i + (j - c) * spatial];
            }
            const double direct = hd[i] * std::pow(base[i], -beta);
            expected[i] = da * (direct - 2 * alpha / width * beta * hx[i] * sum);
            if (db != 0) { expected[i] += db * old[i]; }
        }
        if (!nonfinite) { compare(dx, expected); }
        else
        {
            const auto got = dx.get();
            for (int i = 0; i < count; ++i)
            {
                if (std::isnan(expected[i])) { CHECK(std::isnan(got[i])); }
                else if (std::isinf(expected[i])) { CHECK(got[i] == expected[i]); }
                else
                {
                    CHECK(std::abs(got[i] - expected[i]) <= 4e-5 * (1 + std::abs(expected[i])));
                }
            }
        }
    }
    DNN(vkdnnDestroyLRNDescriptor(desc));
}

void lrnForwardVector(vkdnnHandle_t handle, int spatial, int inputOffset, int outputOffset, unsigned width, bool nonfinite, int channels = 5)
{
    constexpr int n = 2;
    const int count = n * channels * spatial;
    const float alpha = -0.75f, beta = 0.625f;
    constexpr double lrnAlpha = 0.4, lrnBeta = 0.6, k = 1.1;
    Descriptor full(n, channels, 1, spatial);
    Device x(count, inputOffset), y(count, outputOffset);
    auto hx = signal(count, 11), old = signal(count, 5);
    if (nonfinite)
    {
        hx[2 * spatial + 1] = Device::nan();
        hx[4 * spatial + 2] = std::numeric_limits<float>::infinity();
        if (width == 5) { hx[3] = (std::numeric_limits<float>::max)(); }
        old[0] = Device::nan();
    }
    x.put(hx);
    vkdnnLRNDescriptor_t desc;
    DNN(vkdnnCreateLRNDescriptor(&desc));
    DNN(vkdnnSetLRNDescriptor(desc, width, lrnAlpha, lrnBeta, k));
    const int behind = int(width - 1) / 2, ahead = int(width) - behind - 1;
    for (float blend : { -zero, beta })
    {
        if (blend != 0) { y.put(old); }
        DNN(vkdnnLRNCrossChannelForward(handle, desc, VKDNN_LRN_CROSS_CHANNEL_DIM1, &alpha, full.d, x.data(), &blend, full.d, y.data()));
        auto got = y.get();
        for (int i = 0; i < count; ++i)
        {
            int c = i / spatial % channels;
            double sum = 0;
            for (int j = std::max(0, c - behind); j <= std::min(channels - 1, c + ahead); ++j)
            {
                double v = hx[i + (j - c) * spatial];
                sum += v * v;
            }
            if (width == 5 && sum > (std::numeric_limits<float>::max)()) { sum = std::numeric_limits<double>::infinity(); }
            double expected = alpha * double(hx[i]) * std::pow(k + (lrnAlpha / width) * sum, -lrnBeta);
            if (blend != 0) { expected += blend * old[i]; }
            if (std::isnan(expected)) { CHECK(std::isnan(got[i])); }
            else
            {
                CHECK(std::abs(got[i] - expected) <= 4e-5 * (1 + std::abs(expected)));
            }
        }
    }
    if (nonfinite)
    {
        DNN(vkdnnLRNCrossChannelForward(handle, desc, VKDNN_LRN_CROSS_CHANNEL_DIM1, &zero, full.d, x.data(), &zero, full.d, y.data()));
        compare(y, std::vector<double>(count, 0));
    }
    DNN(vkdnnDestroyLRNDescriptor(desc));
}

void adamSteps(vkdnnHandle_t handle)
{
    constexpr int count = 259;
    constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    Device gradient(count), first(count), second(count), direction(count);
    std::vector<float> input(count);
    first.put(input);
    second.put(input);
    std::vector<double> m(count), v(count);
    auto view = [](Device& buffer)
    {
        return vkdnnTensorView{ 1, 1, 1, buffer.size, buffer.data(), nullptr };
    };
    for (int step = 1; step <= 100; ++step)
    {
        for (int i = 0; i < count; ++i) { input[i] = float((i * 7 + step * 5) % 19 - 9) / 32; }
        gradient.put(input);
        DNN(vkdnnAdamUpdateEx(handle, view(gradient), view(first), view(second), view(direction), b1, b2, eps, float(step)));
        const auto a = first.get(), b = second.get(), d = direction.get();
        const double bias1 = 1 - std::pow(double(b1), step), bias2 = 1 - std::pow(double(b2), step);
        for (int i = 0; i < count; ++i)
        {
            const double g = input[i];
            m[i] = b1 * m[i] + (1.0 - b1) * g;
            v[i] = b2 * v[i] + (1.0 - b2) * g * g;
            const double expected = (m[i] / bias1) / (std::sqrt(v[i] / bias2) + eps);
            CHECK(std::abs(a[i] - m[i]) < 1e-6 && std::abs(b[i] - v[i]) < 1e-6 && std::abs(d[i] - expected) < 2e-5);
        }
    }
}

void dropout(vkdnnHandle_t handle)
{
    constexpr int count = 2053;
    Descriptor full(1, 1, 1, count);
    Device x(count), y(count), dy(count), dx(count);
    const auto hd = signal(count, 7);
    dy.put(hd);
    std::vector<float> hx(count, 1);
    std::fill_n(hx.begin(), 32, 0.0f);
    x.put(hx);
    vkdnnDropoutDescriptor_t desc;
    DNN(vkdnnCreateDropoutDescriptor(&desc));
    size_t states = 17, reserveBytes = 0;
    DNN(vkdnnDropoutGetStatesSize(handle, &states));
    DNN(vkdnnDropoutGetReserveSpaceSize(full.d, &reserveBytes));
    CHECK(states == 0 && reserveBytes < count * sizeof(float));
    Device reserve(int(reserveBytes / sizeof(float)));
    constexpr unsigned long long seed = 0xa5c37d291dc7642full;
    DNN(vkdnnSetDropoutDescriptor(desc, handle, 0.5f, nullptr, 0, seed));
    float probability = 0;
    void* state = reserve.data();
    unsigned long long actualSeed = 0;
    DNN(vkdnnGetDropoutDescriptor(desc, handle, &probability, &state, &actualSeed));
    CHECK(probability == 0.5f && state == nullptr && actualSeed == seed);
    CHECK(vkdnnGetDropoutDescriptor(desc, handle, nullptr, &state, &actualSeed) == VKDNN_STATUS_BAD_PARAM);

    CHECK(vkdnnDropoutForward(handle, desc, full.d, x.data(), full.d, y.data(), reserve.data(), reserveBytes - 1) == VKDNN_STATUS_BAD_PARAM);
    DNN(vkdnnDropoutForward(handle, desc, full.d, x.data(), full.d, y.data(), reserve.data(), reserveBytes));
    DNN(vkdnnDropoutBackward(handle, desc, full.d, dy.data(), full.d, dx.data(), reserve.data(), reserveBytes));
    auto first = y.get(), actualDx = dx.get();
    int dropped = 0;
    bool keptZero = false;
    for (int i = 0; i < count; ++i)
    {
        if (hx[i] != 0)
        {
            CHECK(first[i] == 0 || first[i] == 2);
            CHECK(actualDx[i] == first[i] * hd[i]);
            if (first[i] == 0) { ++dropped; }
        }
        else
        {
            CHECK(first[i] == 0 && (actualDx[i] == 0 || actualDx[i] == 2 * hd[i]));
        }
        if (hx[i] == 0 && actualDx[i] != 0) { keptZero = true; }
    }
    CHECK(keptZero && dropped > count * 0.4 && dropped < count * 0.6);
    DNN(vkdnnDropoutForward(handle, desc, full.d, x.data(), full.d, y.data(), reserve.data(), reserveBytes));
    CHECK(y.get() != first);
    DNN(vkdnnSetDropoutDescriptor(desc, handle, 0.5f, nullptr, 0, seed));
    DNN(vkdnnDropoutForward(handle, desc, full.d, x.data(), full.d, y.data(), reserve.data(), reserveBytes));
    CHECK(y.get() == first);
    DNN(vkdnnSetDropoutDescriptor(desc, handle, 0, nullptr, 0, seed));
    DNN(vkdnnDropoutForward(handle, desc, full.d, x.data(), full.d, x.data(), reserve.data(), reserveBytes));
    DNN(vkdnnDropoutBackward(handle, desc, full.d, dy.data(), full.d, dy.data(), reserve.data(), reserveBytes));
    CHECK(x.get() == hx && dy.get() == hd);
    CHECK(reserve.get().size() == reserveBytes / sizeof(float));

    // Aligned vectors exercise the other IO path and mask NaNs in dropped lanes.
    Descriptor aligned(1, 1, 1, 257);
    Device ax(261), ay(261), adx(261), ady(261), ar(67);
    ax.put(std::vector<float>(261, 1.0f));
    ady.put(std::vector<float>(261, Device::nan()));
    DNN(vkdnnDropoutGetReserveSpaceSize(aligned.d, &reserveBytes));
    DNN(vkdnnSetDropoutDescriptor(desc, handle, 0.5f, nullptr, 0, seed));
    DNN(vkdnnDropoutForward(handle, desc, aligned.d, ax.base + 4, aligned.d, ay.base + 4, ar.data(), reserveBytes));
    DNN(vkdnnSetDropoutDescriptor(desc, handle, 0, nullptr, 0, seed));
    DNN(vkdnnDropoutBackward(handle, desc, aligned.d, ady.base + 4, aligned.d, adx.base + 4, ar.data(), reserveBytes));
    auto ayHost = ay.get(), adxHost = adx.get();
    for (int i = 3; i < 260; ++i)
    {
        CHECK((ayHost[i] == 2 && std::isnan(adxHost[i])) || (ayHost[i] == 0 && adxHost[i] == 0));
    }
    // Exercise full vector groups, partial groups and unaligned in-place gradients.
    for (int size : { 512, 516, 519 })
    {
        for (int prefix : { 1, 4 })
        {
            Descriptor shape(1, 1, 1, size);
            DNN(vkdnnDropoutGetReserveSpaceSize(shape.d, &reserveBytes));
            Device input(size, prefix), output(size, prefix), mask(int(reserveBytes / sizeof(float)));
            input.put(std::vector<float>(size, 1.0f));
            DNN(vkdnnSetDropoutDescriptor(desc, handle, 0.5f, nullptr, 0, seed));
            DNN(vkdnnDropoutForward(handle, desc, shape.d, input.data(), shape.d, output.data(), mask.data(), reserveBytes));
            DNN(vkdnnDropoutBackward(handle, desc, shape.d, input.data(), shape.d, input.data(), mask.data(), reserveBytes));
            CHECK(input.get() == output.get());
        }
    }
    DNN(vkdnnDestroyDropoutDescriptor(desc));
}
}    //namespace

int main(int argc, char** argv)
{
    const bool softwareOnly = argc == 2 && std::strcmp(argv[1], "--software-only") == 0;
    int devices = 0;
    if (vkGetDeviceCount(&devices) != vkdnnSuccess || devices == 0) { return 77; }
    vkdnnDeviceProp properties{};
    RT(vkGetDeviceProperties(&properties, 0));
    if (softwareOnly && properties.deviceType != VKDNN_DEVICE_TYPE_CPU) { return 77; }
    vkdnnHandle_t handle;
    DNN(vkdnnCreate(&handle));
    batch(handle, VKDNN_BATCHNORM_SPATIAL);
    batch(handle, VKDNN_BATCHNORM_PER_ACTIVATION);
    batchNonfinite(handle);
    batchNonfinite(handle, 6, 256, 4);
    batchNonfinite(handle, 32, 196, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 29, 7, 12, 17, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 15, 5, 28, 28, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 29, 7, 12, 17, 1);
    batchInferenceVector(handle, 64);
    batchInferenceVector(handle, 128);
    batchInferenceVector(handle, 256);
    batchInferenceVector(handle, 384);
    batchInferenceVector(handle, 512);
    batchInferenceVector(handle, 65);
    batchInferenceVector(handle, 129);
    for (int n : { 16, 32, 64, 128 })
    {
        batch(handle, VKDNN_BATCHNORM_SPATIAL, n, 7, 7, 7);
        batch(handle, VKDNN_BATCHNORM_SPATIAL, n, 5, 10, 10, 4);
    }
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 31, 3, 8, 8);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 5, 3, 32, 32);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 9, 7, 16, 16, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL_PERSISTENT, 13, 5, 12, 12, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL_PERSISTENT, 7, 5, 17, 19);
    group(handle);
    group(handle, 20, 12);
    group(handle, 73, 7);
    group(handle, 32, 16);
    group(handle, 57, 9);
    group(handle, 68, 39);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 32, 5, 17, 19, 4);
    group(handle, 12, 20, 17);
    group(handle, 32, 24, 17, 6);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 65, 5, 14, 14, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 99, 3, 19, 19);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 128, 5, 28, 28, 4);
    // Aligned full-plane reductions and their batch and spatial boundaries.
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 33, 3, 32, 64, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 64, 3, 36, 57, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 128, 3, 64, 64, 4);
    batch(handle, VKDNN_BATCHNORM_SPATIAL, 129, 3, 36, 57, 4);
    lrn(handle);
    lrnBackwardTile(handle, 252, 5, true);
    lrnBackwardTile(handle, 256, 5, true);
    lrnBackwardTile(handle, 260, 5, true);
    lrnBackwardTile(handle, 256, 5, false);
    lrnBackwardTile(handle, 69, 16, false);
    lrnForwardVector(handle, 68, 4, 8, 4, true);
    lrnForwardVector(handle, 20, 8, 4, 16, false);
    lrnForwardVector(handle, 19, 4, 8, 5, false);
    lrnForwardVector(handle, 20, 1, 8, 5, false);
    lrnForwardVector(handle, 20, 4, 1, 5, false);
    batch(handle, VKDNN_BATCHNORM_SPATIAL_PERSISTENT, 9, 5, 11, 12, 4);
    lrnForwardVector(handle, 260, 4, 8, 5, true, 11);
    lrnBackwardTile(handle, 260, 5, true, 3, 13, true);
    adamSteps(handle);
    dropout(handle);
    DNN(vkdnnDestroy(handle));
    RT(vkDeviceReset());
}
