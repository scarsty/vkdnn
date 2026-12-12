#include "vkdnn/vkdnn.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace
{
void require(bool pass, const char* message)
{
    if (pass) { return; }
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

void ok(vkdnnStatus_t status)
{
    if (status == VKDNN_STATUS_SUCCESS) { return; }
    std::fprintf(stderr, "vkdnn status %d\n", int(status));
    std::exit(1);
}

float bits(uint32_t raw)
{
    float value;
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

bool sameBits(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

class Buffer
{
public:
    Buffer(size_t count, size_t offset) : count_(count), offset_(offset)
    {
        require(vkdnnMalloc(&base_, (count + offset + 2) * sizeof(float)) == vkdnnSuccess, "allocate");
        std::vector<float> initial(count + offset + 2, sentinel);
        require(vkdnnMemcpy(base_, initial.data(), initial.size() * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "initialize");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { vkdnnFree(base_); }
    float* data() const { return static_cast<float*>(base_) + offset_; }
    void put(const std::vector<float>& input)
    {
        require(input.size() == count_, "put size");
        require(vkdnnMemcpy(data(), input.data(), count_ * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    std::vector<float> get() const
    {
        std::vector<float> result(count_ + offset_ + 2);
        require(vkdnnMemcpy(result.data(), base_, result.size() * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        for (size_t i = 0; i < offset_; ++i) { require(result[i] == sentinel, "prefix guard"); }
        require(result[result.size() - 2] == sentinel && result.back() == sentinel, "suffix guards");
        return { result.begin() + offset_, result.end() - 2 };
    }

private:
    static constexpr float sentinel = -123.0f;
    void* base_ = nullptr;
    size_t count_, offset_;
};

void pair(vkdnnHandle_t handle, int sample)
{
    constexpr int firstId = 16777216, secondId = 7;
    const float nan = bits(0x7fc12345u), inf = std::numeric_limits<float>::infinity();
    const std::vector<float> ids{ 7, 16777216.0f, 13, nan, inf, -inf, -1, 7.75f, 2147483648.0f, 0, -0.0f, bits(1u), bits(0x80000001u), 7 };
    const int n = int(ids.size()), count = n * sample;
    Buffer aid(count, 1), bid(count, 3), out(count, 2), control(count, 5), route(n, 4), dy(count, 7);
    route.put(ids);
    std::vector<float> a, b, gradients, prior;
    const float pattern[]{ -0.0f, inf, -inf, nan, -1.25f, 3.0f, 0.0f, bits(1u) };
    const float arithmeticPattern[]{ -0.0f, inf, -inf, nan, -1.25f, 3.0f, 0.0f, 1.0f };
    for (int i = 0; i < count; ++i)
    {
        a.push_back(pattern[i % 8]);
        b.push_back(pattern[(i + 2) % 8]);
        gradients.push_back(arithmeticPattern[(i + 1) % 8]);
        prior.push_back(arithmeticPattern[(i + 3) % 8]);
    }
    aid.put(a);
    bid.put(b);
    dy.put(gradients);
    const vkdnnTensorView first{ n, 1, 1, sample, aid.data(), out.data() };
    const vkdnnTensorView second{ n, 1, 1, sample, bid.data(), out.data() };
    const vkdnnTensorView output{ n, 1, 1, sample, out.data(), dy.data() };
    out.put(prior);
    // Forward ignores beta and copies NaNs as raw bits.
    ok(vkdnnRouteSelectPairEx(handle, first, second, route.data(), output, firstId, secondId, 0, nan));
    const auto routed = out.get();
    for (int i = 0; i < count; ++i)
    {
        float expected = prior[i];
        if (ids[i / sample] == float(firstId)) { expected = a[i]; }
        if (ids[i / sample] == float(secondId)) { expected = b[i]; }
        require(sameBits(routed[i], expected), "forward bitwise route");
    }

    out.put(prior);
    ok(vkdnnRouteSelectPairEx(handle, first, second, route.data(), output, 0, secondId, 0, 0));
    const auto zeroBranch = out.get();
    for (int i = 0; i < count; ++i)
    {
        float expected = prior[i];
        if (ids[i / sample] == 0.0f) { expected = a[i]; }
        if (ids[i / sample] == float(secondId)) { expected = b[i]; }
        require(sameBits(zeroBranch[i], expected), "signed zero IDs are valid; nonzero subnormals are invalid");
    }

    auto firstLegacy = first, secondLegacy = second;
    firstLegacy.gradient = secondLegacy.gradient = control.data();
    for (float beta : { 0.0f, -0.0f, 0.25f, 1.0f, -1.0f, inf, nan })
    {
        out.put(prior);
        control.put(prior);
        ok(vkdnnRouteSelectEx(handle, firstLegacy, route.data(), output, firstId, 1, beta));
        ok(vkdnnRouteSelectEx(handle, secondLegacy, route.data(), output, secondId, 1, 1.0f));
        ok(vkdnnRouteSelectPairEx(handle, first, second, route.data(), output, firstId, secondId, 1, beta));
        const auto actual = out.get(), expected = control.get();
        for (int i = 0; i < count; ++i)
        {
            float firstAdd = 0.0f, secondAdd = 0.0f;
            if (ids[i / sample] == float(firstId)) { firstAdd = gradients[i]; }
            if (ids[i / sample] == float(secondId)) { secondAdd = gradients[i]; }
            const float old = beta == 0 ? 0.0f : beta * prior[i];
            const float reference = (old + firstAdd) * 1.0f + secondAdd;
            if (std::isnan(reference)) { require(std::isnan(actual[i]) && std::isnan(expected[i]), "NaN classification"); }
            else
            {
                require(sameBits(actual[i], expected[i]) && sameBits(actual[i], reference), "ordered shared gradient");
            }
        }
    }

    // Vulkan compares the exact branch int, not its rounded FP32 representation.
    out.put(prior);
    ok(vkdnnRouteSelectPairEx(handle, first, second, route.data(), output, firstId + 1, secondId + 1, 0, 0));
    const auto untouched = out.get();
    for (int i = 0; i < count; ++i) { require(sameBits(untouched[i], prior[i]), "integer branch identity"); }

    auto invalid = second;
    invalid.data = out.data() + 1;
    require(vkdnnRouteSelectPairEx(handle, first, invalid, route.data(), output, firstId, secondId, 0, 0) == VKDNN_STATUS_NOT_SUPPORTED, "reject partial second/output overlap");
    invalid = second;
    invalid.data = bid.data() + 3;
    require(vkdnnRouteSelectPairEx(handle, first, invalid, route.data(), output, firstId, secondId, 0, 0) == VKDNN_STATUS_BAD_PARAM, "reject short second view");
    invalid = second;
    invalid.gradient = control.data();
    require(vkdnnRouteSelectPairEx(handle, first, invalid, route.data(), output, firstId, secondId, 1, 0) == VKDNN_STATUS_BAD_PARAM, "reject different gradients");
    invalid = output;
    invalid.gradient = out.data();
    require(vkdnnRouteSelectPairEx(handle, first, second, route.data(), invalid, firstId, secondId, 1, 0) == VKDNN_STATUS_NOT_SUPPORTED, "reject dx/dy alias");
    require(vkdnnRouteSelectPairEx(handle, first, second, out.data(), output, firstId, secondId, 0, 0) == VKDNN_STATUS_NOT_SUPPORTED, "reject IDs/output alias");
    require(vkdnnRouteSelectPairEx(handle, first, second, route.data(), output, firstId, firstId, 0, 0) == VKDNN_STATUS_BAD_PARAM, "reject duplicate branch IDs");
    invalid = second;
    invalid.w += 1;
    require(vkdnnRouteSelectPairEx(handle, first, invalid, route.data(), output, firstId, secondId, 0, 0) == VKDNN_STATUS_BAD_PARAM, "reject shape mismatch");
    invalid = second;
    invalid.data = first.data;
    ok(vkdnnRouteSelectPairEx(handle, first, invalid, route.data(), output, firstId, secondId, 0, 0));
    const auto readAlias = out.get();
    for (int i = 0; i < count; ++i)
    {
        const auto id = ids[i / sample];
        require(sameBits(readAlias[i], id == float(firstId) || id == float(secondId) ? a[i] : prior[i]), "read/read alias is safe");
    }
}
void batch(vkdnnHandle_t handle)
{
    Buffer route(4, 1), a(4, 1), b(4, 2), c(4, 3), y(4, 1), dy(4, 2), dx(5, 1);
    route.put({ 2, 0, 1, 3 });
    a.put({ 1, 2, 3, 4 });
    b.put({ 5, 6, 7, 8 });
    c.put({ 9, 10, 11, 12 });
    y.put({ -1, -1, -1, -1 });
    dy.put({ 1, 2, 4, 8 });
    const vkdnnTensorView output{ 4, 1, 1, 1, y.data(), dy.data() };
    vkdnnRouteSelectBranch branches[]{
        { { 4, 1, 1, 1, a.data(), dx.data() }, 0, 0.25f },
        { { 4, 1, 1, 1, c.data(), dx.data() }, 2, 1.0f },
        { { 4, 1, 1, 1, b.data(), dx.data() }, 1, 1.0f },
    };
    ok(vkdnnRouteSelectBatchEx(handle, 0, nullptr, nullptr, {}, 1));
    ok(vkdnnRouteSelectBatchEx(handle, 2, branches, route.data(), output, 0));
    require(y.get() == std::vector<float>{ 9, 2, -1, -1 }, "batch forward skips omitted branches");
    ok(vkdnnRouteSelectBatchEx(handle, 3, branches, route.data(), output, 0));
    require(y.get() == std::vector<float>{ 9, 2, 7, -1 }, "batch forward with third branch");

    for (auto& branch : branches) { branch.tensor.data = nullptr; }
    dx.put({ 4, 8, 12, 16, 20 });
    ok(vkdnnRouteSelectBatchEx(handle, 3, branches, route.data(), output, 1));
    require(dx.get() == std::vector<float>{ 2, 4, 7, 4, 20 }, "ordered batch backward without input data");
    branches[1].beta = 0.5f;
    dx.put({ 4, 8, 12, 16, 20 });
    ok(vkdnnRouteSelectBatchEx(handle, 2, branches, route.data(), output, 1));
    require(dx.get() == std::vector<float>{ 1.5f, 2, 1.5f, 2, 20 }, "distinct beta must not fuse shared gradient");
    branches[1].tensor.gradient = dx.data() + 1;
    dx.put({ 4, 8, 12, 16, 20 });
    ok(vkdnnRouteSelectBatchEx(handle, 2, branches, route.data(), output, 1));
    require(dx.get() == std::vector<float>{ 1, 3, 1.5f, 2, 10 }, "partially overlapping gradients preserve dispatch order");
}
}    //namespace

int main()
{
    int count = 0;
    if (vkdnnGetDeviceCount(&count) != vkdnnSuccess || !count) { return 77; }
    vkdnnHandle_t handle = nullptr;
    ok(vkdnnCreate(&handle));
    for (auto mode : { vkdnnExecutionSynchronous, vkdnnExecutionAsynchronous })
    {
        require(vkdnnSetExecutionMode(mode) == vkdnnSuccess, "set execution mode");
        for (int sample : { 1, 67, 259 }) { pair(handle, sample); }
        batch(handle);
    }
    ok(vkdnnDestroy(handle));
}
