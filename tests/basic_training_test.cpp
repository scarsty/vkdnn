#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace
{
constexpr size_t count = 259;
constexpr size_t stride = count + 17;
constexpr float guard = -9876.5f;
using Values = std::vector<float>;

void check(bool condition, const char* what)
{
    if (!condition)
    {
        std::fprintf(stderr, "%s\n", what);
        std::exit(1);
    }
}

struct Fixture
{
    vkdnnHandle_t handle{};
    float* buffer{};

    Fixture()
    {
        void* storage = nullptr;
        check(vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS, "create handle");
        check(vkdnnMalloc(&storage, 6 * stride * sizeof(float)) == vkdnnSuccess, "allocate guarded slices");
        buffer = static_cast<float*>(storage);
        Values initial(6 * stride, guard);
        check(vkdnnMemcpy(buffer, initial.data(), initial.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "initialize guards");
    }

    ~Fixture()
    {
        check(vkdnnFree(buffer) == vkdnnSuccess, "free guarded slices");
        check(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS, "destroy handle");
    }

    float* at(size_t slot) const { return buffer + slot * stride + slot + 1; }

    void put(size_t slot, const Values& values) const
    {
        check(vkdnnMemcpy(at(slot), values.data(), count * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload slice");
    }

    void expect(size_t slot, const Values& expected, const char* what) const
    {
        Values actual(count + 2);
        check(vkdnnMemcpy(actual.data(), at(slot) - 1, actual.size() * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download slice");
        check(actual.front() == guard && actual.back() == guard, "slice guard overwritten");
        for (size_t i = 0; i < count; ++i)
        {
            const auto want = expected[i], got = actual[i + 1];
            bool close = got == want;
            if (want == 0 && got == 0) { close = std::signbit(want) == std::signbit(got); }
            else if (std::isnan(want)) { close = std::isnan(got); }
            else if (std::isfinite(want) && std::isfinite(got)) { close = std::abs(want - got) < 3e-6f * std::max(1.0f, std::abs(want)); }
            if (!close)
            {
                std::fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", what, i, got, want);
                std::exit(1);
            }
        }
    }
};

void elementwise(const Fixture& f)
{
    Values a(count), b(count), want(count);
    for (size_t i = 0; i < count; ++i)
    {
        a[i] = float(int(i % 11) - 5) * 0.25f;
        b[i] = float(i % 7) * 0.25f;
    }
    f.put(0, a);
    f.put(1, b);
    auto sum = vkdnnAddNumberEx(f.handle, count, f.at(0), f.at(0), 0.25f, -0.75f);
    auto divide = vkdnnElementDivEx(f.handle, count, f.at(0), f.at(1), f.at(1), -0.25f, 1.5f, 2.0f);
    check(sum == VKDNN_STATUS_SUCCESS && divide == VKDNN_STATUS_SUCCESS, "chained in-place add and divide");
    for (size_t i = 0; i < count; ++i)
    {
        const auto shifted = 0.25f + a[i] * -0.75f;
        want[i] = 2.0f * (shifted - 0.25f) / (b[i] + 1.5f);
    }
    f.expect(1, want, "in-place divide with bias and scale");

    a[1] = std::numeric_limits<float>::quiet_NaN();
    f.put(0, a);
    check(vkdnnSignEx(f.handle, count, f.at(0), f.at(2), 0.375f, 0.5f) == VKDNN_STATUS_SUCCESS, "sign launch");
    for (size_t i = 0; i < count; ++i)
    {
        want[i] = 0;
        if (a[i] > 0.5f) { want[i] = 0.375f; }
        else if (a[i] < -0.5f) { want[i] = -0.375f; }
    }
    f.expect(2, want, "scaled sign threshold");
    b[3] = std::numeric_limits<float>::quiet_NaN();
    f.put(1, b);
    check(vkdnnZeroLimitEx(f.handle, count, f.at(0), f.at(1), f.at(0), 0.5f) == VKDNN_STATUS_SUCCESS, "zero-limit launch");
    for (size_t i = 0; i < count; ++i) { want[i] = b[i] > 0.5f ? 0.0f : a[i] - b[i]; }
    f.expect(0, want, "zero-limit threshold and in-place subtraction");

    check(vkdnnSignEx(f.handle, count, f.at(0), f.at(0) + 1, 1, 0) == VKDNN_STATUS_NOT_SUPPORTED, "reject shifted output alias");
    check(vkdnnSignEx(f.handle, count, f.at(0), f.buffer + 6 * stride - 1, 1, 0) == VKDNN_STATUS_BAD_PARAM, "reject short output range");
    check(vkdnnSignEx(f.handle, count, a.data(), f.at(2), 1, 0) == VKDNN_STATUS_BAD_PARAM, "reject non-device buffer");
    check(vkdnnSignEx(f.handle, 0, nullptr, nullptr, 1, 0) == VKDNN_STATUS_SUCCESS, "empty operation");
}

void maximum(const Fixture& f)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float first[] = { 2.0f, 1.0f, 0.0f, nan, 7.0f };
    const float second[] = { 1.0f, 2.0f, -0.0f, 7.0f, nan };
    Values a(count), b(count), y(count), dy(count), da(count), db(count);
    for (size_t i = 0; i < count; ++i)
    {
        a[i] = first[i % 5];
        b[i] = second[i % 5];
        y[i] = a[i] > b[i] ? a[i] : b[i];
        dy[i] = float(i % 11) - 5;
    }
    f.put(0, a);
    f.put(1, b);
    f.put(3, dy);
    f.put(4, Values(count, 2));
    f.put(5, Values(count, 4));
    check(vkdnnMatrixMaxEx(f.handle, count, f.at(0), f.at(1), f.at(2)) == VKDNN_STATUS_SUCCESS, "maximum launch");
    check(vkdnnMatrixMaxBackwardEx(f.handle, count, f.at(0), f.at(2), f.at(3), f.at(4), f.at(5), 0.5f, 0.75f, 1.25f) == VKDNN_STATUS_SUCCESS, "maximum backward launch");
    f.expect(2, y, "maximum selects second on ties and unordered comparisons");
    for (size_t i = 0; i < count; ++i)
    {
        da[i] = 1 + (a[i] == y[i] ? 1.25f * dy[i] : 0);
        db[i] = 3 + (a[i] == y[i] ? 0 : 1.25f * dy[i]);
    }
    f.expect(4, da, "maximum backward first (including ties)");
    f.expect(5, db, "maximum backward second (including unordered)");

    f.put(4, Values(count, 2));
    check(vkdnnMatrixMaxBackwardEx(f.handle, count, f.at(0), f.at(2), f.at(3), f.at(4), f.at(4), 0.5f, 0.75f, 1.25f) == VKDNN_STATUS_SUCCESS, "maximum backward shared gradient launch");
    for (size_t i = 0; i < count; ++i) { da[i] = 0.75f * da[i] + (a[i] == y[i] ? 0 : 1.25f * dy[i]); }
    f.expect(4, da, "maximum backward shared gradient respects operand order");
}

void losses(const Fixture& f)
{
    Values a(count), y(count), gradient(count), want(count);
    for (size_t i = 0; i < count; ++i)
    {
        a[i] = float(int(i % 9) - 4) * 0.25f;
        y[i] = 0.25f;
        gradient[i] = 0.25f + float(i % 3);
    }
    a[1] = y[1] = std::numeric_limits<float>::infinity();
    a[3] = std::numeric_limits<float>::quiet_NaN();
    f.put(0, a);
    f.put(1, y);
    f.put(2, gradient);
    check(vkdnnL1LossBackwardEx(f.handle, count, f.at(0), f.at(1), f.at(2), -0.75f, 0.5f) == VKDNN_STATUS_SUCCESS, "L1 launch");
    for (size_t i = 0; i < count; ++i)
    {
        const auto diff = a[i] - y[i];
        want[i] = 0.5f * gradient[i] - 0.75f * (float(diff > 0) - float(diff < 0));
    }
    f.expect(2, want, "L1 gradient and accumulation");

    a[1] = -1.5f;
    a[3] = 2;
    f.put(0, a);
    check(vkdnnKlLvBackwardEx(f.handle, count, f.at(0), f.at(2), 0.625f, -0.25f) == VKDNN_STATUS_SUCCESS, "KL launch");
    for (size_t i = 0; i < count; ++i) { want[i] = -0.25f * want[i] + 0.625f * 0.5f * (std::exp(a[i]) - 1.0f); }
    f.expect(2, want, "KL gradient and accumulation");

    gradient.assign(count, std::numeric_limits<float>::quiet_NaN());
    f.put(2, gradient);
    check(vkdnnL1LossBackwardEx(f.handle, count, f.at(0), f.at(1), f.at(2), 0.625f, 0) == VKDNN_STATUS_SUCCESS, "L1 beta zero launch");
    f.expect(2, gradient, "L1 beta zero preserves old NaNs as CUDA does");
    check(vkdnnKlLvBackwardEx(f.handle, count, f.at(0), f.at(2), 0.625f, 0) == VKDNN_STATUS_SUCCESS, "KL beta zero launch");
    f.expect(2, gradient, "KL beta zero preserves old NaNs as CUDA does");
}

void solvers(const Fixture& f)
{
    constexpr float rho = 0.8f, epsilon = 0.003f;
    Values gradient(count), deltaG(count, 0.3f), deltaU(count, 0.1f), rmsG = deltaG, delta(count), rms(count);
    f.put(1, deltaG);
    f.put(2, deltaU);
    f.put(4, rmsG);
    for (int step = 0; step < 3; ++step)
    {
        for (size_t i = 0; i < count; ++i) { gradient[i] = float(int((i + step) % 17) - 8) * 0.125f; }
        f.put(0, gradient);
        check(vkdnnAdaDeltaUpdateEx(f.handle, count, f.at(0), f.at(1), f.at(2), f.at(3), rho, epsilon) == VKDNN_STATUS_SUCCESS, "AdaDelta launch");
        check(vkdnnRmsPropUpdateEx(f.handle, count, f.at(0), f.at(4), f.at(0), rho, epsilon) == VKDNN_STATUS_SUCCESS, "in-place RMSProp launch");
        for (size_t i = 0; i < count; ++i)
        {
            float g = gradient[i];
            deltaG[i] = rho * deltaG[i] + g * g * (1 - rho);
            delta[i] = g * std::sqrt((deltaU[i] + epsilon) / (deltaG[i] + epsilon));
            deltaU[i] = rho * deltaU[i] + delta[i] * delta[i] * (1 - rho);
            rmsG[i] = rho * rmsG[i] + g * g * (1 - rho);
            rms[i] = g / std::sqrt(rmsG[i] + epsilon);
        }
        f.expect(1, deltaG, "AdaDelta gradient state");
        f.expect(2, deltaU, "AdaDelta update state");
        f.expect(3, delta, "AdaDelta direction");
        f.expect(4, rmsG, "RMSProp gradient state");
        f.expect(0, rms, "RMSProp direction");
    }
    check(vkdnnAdaDeltaUpdateEx(f.handle, count, f.at(0), f.at(1), f.at(1), f.at(2), rho, epsilon) == VKDNN_STATUS_NOT_SUPPORTED, "reject overlapping optimizer states");
}

void reparam(const Fixture& f)
{
    Values mean(count), lv(count), noise(count), dy(count), z(count), dMean(count), dLv(count);
    for (size_t i = 0; i < count; ++i)
    {
        mean[i] = float(i % 5);
        lv[i] = float(int(i % 7) - 3) * 0.5f;
        noise[i] = float(int(i % 13) - 6) * 0.25f;
        dy[i] = float(int(i % 9) - 4);
        z[i] = mean[i] + std::exp(0.5f * lv[i]) * noise[i];
        dMean[i] = 1 + 0.5f * dy[i];
        dLv[i] = 2 - 0.75f * dy[i] * std::exp(0.5f * lv[i]) * 0.5f * noise[i];
    }
    f.put(0, mean);
    f.put(1, lv);
    f.put(2, noise);
    f.put(3, dy);
    f.put(4, Values(count, 1));
    f.put(5, Values(count, 2));
    check(vkdnnReparamForwardEx(f.handle, count, f.at(0), f.at(1), f.at(2), f.at(0)) == VKDNN_STATUS_SUCCESS, "reparam forward launch");
    check(vkdnnReparamBackwardEx(f.handle, count, f.at(1), f.at(2), f.at(3), f.at(4), f.at(5), 0.5f, -0.75f) == VKDNN_STATUS_SUCCESS, "reparam backward launch");
    f.expect(0, z, "reparam forward with supplied noise");
    f.expect(4, dMean, "reparam dMean");
    f.expect(5, dLv, "reparam dLogVariance");
    check(vkdnnReparamBackwardEx(f.handle, count, f.at(1), f.at(2), f.at(3), f.at(4), nullptr, 1.0f, 0.0f) == VKDNN_STATUS_SUCCESS, "reparam backward skips disabled gradient");
    for (size_t i = 0; i < count; ++i) { dMean[i] += dy[i]; }
    f.expect(4, dMean, "reparam mean-only gradient");
    f.expect(5, dLv, "disabled variance gradient unchanged");
}
}    //namespace

int main()
{
    int devices = 0;
    if (vkdnnGetDeviceCount(&devices) != vkdnnSuccess || !devices) { return 77; }
    check(vkdnnSetDevice(0) == vkdnnSuccess, "select device");
    Fixture fixture;
    elementwise(fixture);
    maximum(fixture);
    losses(fixture);
    solvers(fixture);
    reparam(fixture);
    return 0;
}
