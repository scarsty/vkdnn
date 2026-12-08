#include "vkdnn/vkdnn_moe.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace
{
void check(bool ok)
{
    if (!ok)
    {
        throw std::runtime_error("MoE API failure");
    }
}
struct Case
{
    vkdnnHandle_t h;
    vkdnnMoeKind k;
    vkdnnMoeShape d;
    vkdnnMoeLayout l{};
    vkdnnMoeParams p{};
    void* allocation = nullptr;
    char* a;
    Case(vkdnnHandle_t handle, vkdnnMoeKind kind, vkdnnMoeShape shape) : h(handle), k(kind), d(shape)
    {
        check(vkdnnGetMoeLayout(k, &d, &l) == VKDNN_STATUS_SUCCESS);
        check(vkdnnMalloc(&allocation, l.bytes + 4) == vkdnnSuccess);
        a = static_cast<char*>(allocation) + 4;
        check(vkdnnMemset(a, 0, l.bytes) == vkdnnSuccess);
    }
    ~Case() { vkdnnFree(allocation); }
    void put(vkdnnMoeSlot slot, std::vector<float> values)
    {
        check(values.size() == l.elements[slot]);
        check(vkdnnMemcpy(a + l.offset[slot], values.data(), values.size() * 4, vkdnnMemcpyHostToDevice) == vkdnnSuccess);
    }
    void expect(vkdnnMoeSlot slot, std::vector<float> expected)
    {
        check(expected.size() == l.elements[slot]);
        auto got = expected;
        check(vkdnnMemcpy(got.data(), a + l.offset[slot], got.size() * 4, vkdnnMemcpyDeviceToHost) == vkdnnSuccess);
        for (size_t i = 0; i < got.size(); i++)
        {
            if (!(std::abs(got[i] - expected[i]) < 4e-5f))
            {
                std::fprintf(stderr, "kind=%d slot=%d idx=%zu actual=%g expected=%g\n", k, slot, i, got[i], expected[i]);
                throw std::runtime_error("MoE mismatch");
            }
        }
    }
    void forward() { check(vkdnnMoeForward(h, k, &d, &p, a) == VKDNN_STATUS_SUCCESS); }
    void backward() { check(vkdnnMoeBackward(h, k, &d, &p, a) == VKDNN_STATUS_SUCCESS); }
};
void global(vkdnnHandle_t h)
{
    Case u(h, VKDNN_MOE_GLOBAL, { 2, 2, 1, 2, 3, 0, 2, 0 });
    u.put(MOE_X, { 1, 2, 3, 4, -1, -2, -3, -4 });
    u.p.initialize = 1;
    u.p.update = 1;
    u.p.ema = .5f;
    u.forward();
    u.expect(MOE_Y, { 1, 2, 3, 4, -1, -2, -3, -4 });
    u.expect(MOE_GROUP, { 0, 1 });
    u.expect(MOE_COUNT, { 1, 1, 0 });
    float inv = 1 / std::sqrt(36.25f);
    std::vector<float> centers;
    for (float sign : { 1.f, -1.f, 1.f })
    {
        for (float x : { 2.5f, 1.f, 2.f, 3.f, 4.f })
        {
            centers.push_back(sign * x * inv);
        }
    }
    u.expect(MOE_CENTER, centers);
    u.put(MOE_CENTER, centers);
    u.p.initialize = u.p.update = 0;
    u.put(MOE_X, { -2, -4, -6, -8, 1, 2, 3, 4 });
    u.forward();
    u.expect(MOE_GROUP, { 1, 0 });
    u.expect(MOE_CENTER, centers);
    u.put(MOE_DY, { 1, 2, 3, 4, 5, 6, 7, 8 });
    u.put(MOE_DX, { 2, 2, 2, 2, 2, 2, 2, 2 });
    u.p.betaX = .5f;
    u.backward();
    u.expect(MOE_DX, { 2, 3, 4, 5, 6, 7, 8, 9 });
    Case ema(h, VKDNN_MOE_GLOBAL, { 1, 1, 2, 1, 1, 0, 1, 0 });
    ema.put(MOE_CENTER, { 0, 1 });
    ema.put(MOE_X, { 1, 0 });
    ema.p.update = 1;
    ema.p.ema = .25f;
    ema.forward();
    ema.expect(MOE_CENTER, { 1 / std::sqrt(10.f), 3 / std::sqrt(10.f) });
}
void fc(vkdnnHandle_t h)
{
    Case u(h, VKDNN_MOE_FC, { 0, 0, 2, 3, 2, 0, 0, 2 });
    u.put(MOE_GROUP, { -1, 9, 1 });
    u.put(MOE_X, { 1, 2, 3, 4, 5, 6 });
    u.put(MOE_EXPERT_W, { 1, 0, 0, 2, 1, -1, 2, 1 });
    u.put(MOE_EXPERT_B, { 1, 2, 3, 4 });
    u.forward();
    u.expect(MOE_Y, { 2, 6, 2, 14, 2, 20 });
    u.put(MOE_DY, { 1, -1, 2, 1, -1, 3 });
    u.backward();
    u.expect(MOE_DX, { 1, -2, 4, -1, 5, 4 });
    u.expect(MOE_DEB, { 1, -1, 1, 4 });
    u.expect(MOE_DEW, { 1, 2, -1, -2, 1, 2, 18, 22 });
}
float gel(float z) { return .5f * z * (1 + std::tanh(.7978845608f * z * (1 + .044715f * z * z))); }
float slope(float z)
{
    float v = std::tanh(.7978845608f * z * (1 + .044715f * z * z));
    return .5f * (1 + v) + .5f * z * (1 - v * v) * .7978845608f * (1 + .134145f * z * z);
}
void token(vkdnnHandle_t h)
{
    Case u(h, VKDNN_MOE_TOKEN, { 2, 1, 1, 1, 2, 2, 0, 0 });
    u.put(MOE_GROUP, { 1 });
    u.put(MOE_X, { 2, 1 });
    u.put(MOE_CONTEXT, { 0, 1 });
    u.put(MOE_ROUTER_W, { 0, 0, 0, 1 });
    u.put(MOE_EXPERT_W, { 0, 0, 1, -1 });
    u.put(MOE_EXPERT_B, { 0, 0, 0, .5f });
    u.p.identity = .25f;
    u.p.residual = .5f;
    u.p.balance = .7f;
    u.p.smooth = .3f;
    u.p.contextScale = .8f;
    u.forward();
    float q = 1 / (1 + std::exp(1.f));
    u.expect(MOE_ROUTE, { 2, 3 });
    u.expect(MOE_CROP, { 2 });
    u.expect(MOE_COUNT, { 0, 2 });
    u.expect(MOE_PROB, { .5f, .5f, q, 1 - q });
    u.expect(MOE_HARD_COUNT, { 0, 0, 1, 1 });
    u.expect(MOE_PROB_SUM, { 0, 0, .5f + q, 1.5f - q });
    u.expect(MOE_Y, { .5f + .5f * gel(2), .25f + .5f * gel(-.5f) });
    u.put(MOE_DY, { 2, -1 });
    u.backward();
    float a = slope(2), b = -.5f * slope(-.5f);
    u.expect(MOE_DX, { .5f + a, -.25f - b });
    u.expect(MOE_DEW, { 0, 0, 2 * a, b });
    u.expect(MOE_DEB, { 0, 0, a, b });
    float edge = 1.2f * (.5f - q);
    float d0 = .25f * (gel(2) - gel(-1.5f) + edge), d1 = q * (1 - q) * (-.5f * (gel(1) - gel(-.5f)) - edge);
    u.expect(MOE_DRB, { 0, 0, d0 + d1, -d0 - d1 });
    u.expect(MOE_DRW, { 0, 0, d1, -d1 });
    u.expect(MOE_DCONTEXT, { -.8f * d0, -.8f * d1 });
    // Equal logits route both tokens to the first expert: isolate the balance gradient.
    u.put(MOE_ROUTER_W, { 0, 0, 0, 0 });
    u.p.residual = 0;
    u.forward();
    u.backward();
    u.expect(MOE_DRB, { 0, 0, .35f, -.35f });
}
}    //namespace
int main(int argc, char** argv)
{
    try
    {
        vkdnnMoeLayout layout{};
        vkdnnMoeShape bad{ 1, 1, 1, 1, 1, 1, 4, 1 };
        check(vkdnnGetMoeLayout(VKDNN_MOE_GLOBAL, &bad, &layout) == VKDNN_STATUS_BAD_PARAM);
        for (auto kind : { VKDNN_MOE_GLOBAL, VKDNN_MOE_TOKEN, VKDNN_MOE_FC })
        {
            vkdnnMoeShape shape{ 4, 4, 2, 3, 2, 2, 4, 5 };
            check(vkdnnGetMoeLayout(kind, &shape, &layout) == VKDNN_STATUS_SUCCESS);
            std::vector<int> occupied(layout.bytes / 4);
            for (int j = 0; j < MOE_SLOTS; j++)
            {
                for (size_t k = 0; k < layout.elements[j]; k++)
                {
                    check(++occupied.at(layout.offset[j] / 4 + k) == 1);
                }
            }
            for (int slot : occupied)
            {
                check(slot == 1);
            }
        }
        if (argc == 2 && std::strcmp(argv[1], "--layout-only") == 0)
        {
            return 0;
        }
        vkdnnHandle_t h = nullptr;
        check(vkdnnCreate(&h) == VKDNN_STATUS_SUCCESS);
        global(h);
        token(h);
        fc(h);
        check(vkdnnDestroy(h) == VKDNN_STATUS_SUCCESS);
        return 0;
    } catch (const std::exception& e)
    {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
