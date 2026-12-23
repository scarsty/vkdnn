#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
namespace
{
void check(bool pass, const char* what)
{
    if (!pass) { throw std::runtime_error(what); }
}
using Vec = std::vector<double>;
struct Buffer
{
    void* p = nullptr;
    explicit Buffer(size_t n) { check(vkMalloc(&p, n * 4) == vkdnnSuccess, "malloc"); }
    ~Buffer() { vkFree(p); }
    void put(const Vec& v)
    {
        std::vector<float> f(v.size());
        std::transform(v.begin(), v.end(), f.begin(), [](double x)
            {
                return static_cast<float>(x);
            });
        check(vkMemcpy(p, f.data(), 4 * f.size(), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    void compare(const Vec& ref)
    {
        std::vector<float> f(ref.size());
        check(vkMemcpy(f.data(), p, 4 * f.size(), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        for (size_t i = 0; i < f.size(); ++i)
        {
            if (!(std::abs(f[i] - ref[i]) < 3e-4 * (1 + std::abs(ref[i]))))
            {
                std::fprintf(stderr, "[%zu] %.9g != %.9g\n", i, f[i], ref[i]);
                throw std::runtime_error("numeric mismatch");
            }
        }
    }
};
constexpr int L = 4, D = 6, S = 3, H = 2, E = L * S * H;
const Vec ids = { 2, 2, 1, -1, -1, -1, 0, 3, -1, 1, 0, 2 };
Vec forward(const Vec& q, const Vec& k, const Vec& v, const Vec& b)
{
    Vec out(L * D);
    for (int i = 0; i < L; ++i)
    {
        for (int h = 0; h < H; ++h)
        {
            double z[S]{}, sum = 0, m = -INFINITY;
            for (int s = 0; s < S; ++s)
            {
                int j = int(ids[i * S + s]);
                if (j < 0) { continue; }
                double dot = 0;
                for (int d = h * D / H; d < (h + 1) * D / H; ++d) { dot += q[i * D + d] * k[j * D + d]; }
                z[s] = dot / std::sqrt(double(D / H)) + b[(i * S + s) * H + h];
                m = std::max(m, z[s]);
            }
            for (int s = 0; s < S; ++s)
            {
                if (ids[i * S + s] >= 0)
                {
                    z[s] = std::exp(z[s] - m);
                    sum += z[s];
                }
            }
            for (int s = 0; s < S; ++s)
            {
                int j = int(ids[i * S + s]);
                if (j < 0) { continue; }
                for (int d = h * D / H; d < (h + 1) * D / H; ++d) { out[i * D + d] += z[s] / sum * v[j * D + d]; }
            }
        }
    }
    return out;
}
void run(vkdnnHandle_t h, bool shared)
{
    Vec x[4] = { Vec(L * D), Vec(L * D), Vec(L * D), Vec(E) }, dy(L * D);
    for (int a = 0; a < 4; ++a)
    {
        for (size_t i = 0; i < x[a].size(); ++i) { x[a][i] = std::sin(double(i + 1) * (a + 1)) + (a == 3 ? 1000 : 0); }
    }
    if (shared)
    {
        x[1] = x[0];
        x[2] = x[0];
    }
    for (size_t i = 0; i < dy.size(); ++i) { dy[i] = std::cos(i + 0.5); }
    Buffer q(L * D), k(L * D), v(L * D), idx(L * S), b(E), y(L * D), gq(L * D), gk(L * D), gv(L * D), gb(E), gy(L * D), ws(2 * E + 1);
    q.put(x[0]);
    k.put(x[1]);
    v.put(x[2]);
    idx.put(ids);
    b.put(x[3]);
    gy.put(dy);
    vkdnnTensorView Q{ 2, 1, 2, D, q.p, gq.p }, K{ 2, 1, 2, D, k.p, gk.p }, V{ 2, 1, 2, D, v.p, gv.p }, I{ 2, 1, 2, S, idx.p, nullptr }, B{ 2, 2, S, H, b.p, gb.p }, Y{ 2, 1, 2, D, y.p, gy.p };
    if (shared)
    {
        K = Q;
        V = Q;
    }
    const size_t bytes = (2 * E + 1) * 4;
    auto fwd = [&]()
    {
        return vkdnnLocalAttentionForward(h, Q, K, V, I, B, Y, H, ws.p, bytes);
    };
    auto expected = forward(x[0], x[1], x[2], x[3]);
    check(fwd() == VKDNN_STATUS_SUCCESS, "forward");
    y.compare(expected);
    // Replace the masked slots with invalid values, including nonintegral IDs.
    auto bad = ids;
    bad[3] = 0.5;
    bad[4] = INFINITY;
    bad[5] = L;
    bad[8] = NAN;
    idx.put(bad);
    check(fwd() == VKDNN_STATUS_SUCCESS, "invalid slots masked on device");
    y.compare(expected);
    bad[0] = -2;
    bad[1] = 1e30;
    bad[2] = -INFINITY;
    idx.put(bad);
    check(fwd() == VKDNN_STATUS_SUCCESS, "fully masked row");
    auto masked = expected;
    std::fill_n(masked.begin(), D, 0.0);
    y.compare(masked);
    bad[0] = ids[0];
    bad[1] = ids[1];
    bad[2] = ids[2];
    idx.put(bad);
    check(fwd() == VKDNN_STATUS_SUCCESS, "restore active neighbors");
    float beta[4] = { -.5f, 0, 0.25f, 1 };
    if (shared) { beta[1] = beta[2] = beta[0]; }
    Buffer* dst[] = { &gq, &gk, &gv, &gb };
    Vec grad[4];
    auto loss = [&]()
    {
        auto value = forward(x[0], x[1], x[2], x[3]);
        double sum = 0;
        for (size_t i = 0; i < value.size(); ++i) { sum += dy[i] * value[i]; }
        return sum;
    };
    for (int a = 0; a < 4; ++a)
    {
        grad[a].resize(x[a].size());
        dst[a]->put(Vec(x[a].size(), beta[a] == 0 ? std::numeric_limits<double>::quiet_NaN() : 2.0));
        for (size_t i = 0; i < x[a].size(); ++i)
        {
            double saved = x[a][i], eps = 1e-4;
            x[a][i] = saved + eps;
            double hi = loss();
            x[a][i] = saved - eps;
            grad[a][i] = (hi - loss()) / (2 * eps);
            x[a][i] = saved;
        }
    }
    check(vkdnnLocalAttentionBackward(h, Q, K, V, I, B, Y, H, beta[0], beta[1], beta[2], beta[3], ws.p, bytes) == VKDNN_STATUS_SUCCESS, "backward");
    for (int a = 0; a < 4; ++a)
    {
        if (shared && (a == 1 || a == 2)) { continue; }
        for (size_t i = 0; i < grad[a].size(); ++i)
        {
            if (shared && a == 0) { grad[a][i] += grad[1][i] + grad[2][i]; }
            grad[a][i] += 2 * beta[a];
        }
        dst[a]->compare(grad[a]);
    }
}
}    //namespace
int main()
{
    int n = 0;
    auto status = vkGetDeviceCount(&n);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && !n)) { return 77; }
    try
    {
        check(status == vkdnnSuccess, "device enumeration");
        vkdnnHandle_t h{};
        check(vkdnnCreate(&h) == VKDNN_STATUS_SUCCESS, "create");
        run(h, false);
        run(h, true);
        check(vkdnnDestroy(h) == VKDNN_STATUS_SUCCESS, "destroy");
        std::puts("local_attention passed");
        return 0;
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
