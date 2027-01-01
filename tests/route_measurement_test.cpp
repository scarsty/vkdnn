#include "route_measurement.h"
#include "route_trials.h"
#include <cstdio>
#include <memory>

// Exercise the production selection protocol without a GPU or a wall-clock race.
namespace vkdnn
{
static vkdnnMemory scratch;
static vkdnnError_t allocation = vkdnnSuccess, copyStatus = vkdnnSuccess, endStatus = vkdnnSuccess;
static int lastTrial, released;
static vkdnnError_t beginStatus = vkdnnSuccess;
vkdnnError_t allocateMemory(ContextHandle, vkdnnMemory_t* out, size_t)
{
    *out = &scratch;
    return allocation;
}
vkdnnError_t freeMemory(ContextHandle, vkdnnMemory_t)
{
    ++released;
    return vkdnnSuccess;
}
vkdnnError_t copyDtoD(ContextHandle, vkdnnMemory_t, size_t, vkdnnMemory_t, size_t, size_t) { return copyStatus; }
vkdnnError_t synchronizeContext(ContextHandle) { return vkdnnSuccess; }
vkdnnError_t windowBegin(ContextHandle context)
{
    context->windowActive = beginStatus == vkdnnSuccess;
    context->windowStarted = false;
    return beginStatus;
}
vkdnnError_t windowEnd(ContextHandle context, double* time)
{
    context->windowActive = false;
    if (!context->windowStarted && endStatus == vkdnnSuccess)
    {
        return vkdnnErrorInvalidValue;
    }
    *time = lastTrial == 1 ? 1 : 2;
    return endStatus;
}
}    //namespace vkdnn

using namespace vkdnn;
#define CHECK(condition) \
    do \
    { \
        if (!(condition)) \
        { \
            std::fprintf(stderr, "route cache check failed at line %d\n", __LINE__); \
            return 1; \
        } \
    } while (false)

int main()
{
    auto context = std::make_unique<vkdnnContext>();
    auto& cache = context->measuredRoutes;
    vkdnnContext::RouteKey key{ MEASURED_CONVOLUTION_FORWARD, 8 };
    auto neighbor = key;
    neighbor[1] = 16;
    RouteCandidates candidates;
    candidates.add(10);
    candidates.add(20);
    candidates.add(30);
    vkdnnMemory output;
    std::vector<int> calls;
    std::array<vkdnnError_t, 3> result{}, trial{};
    bool recorded = false;
    bool partialTrial = false;
    vkdnnError_t timedFault = vkdnnSuccess;
    auto run = [&](bool tune = false)
    {
        calls.clear();
        return measureCandidates(context.get(), candidates, cache, key, &output, 7, 16, true, [&](int slot, vkdnnMemory_t out, size_t offset)
            {
                if (out == &scratch)
                {
                    lastTrial = slot;
                    if (context->windowActive && slot == 1 && timedFault != vkdnnSuccess)
                    {
                        if (partialTrial)
                        {
                            context->windowStarted = true;
                            ++context->recordedWork;
                        }
                        return timedFault;
                    }
                    if (context->windowActive)
                    {
                        context->windowStarted = true;
                    }
                    return trial[slot];
                }
                if (out != &output || offset != 7) { return vkdnnErrorInvalidValue; }
                calls.push_back(slot);
                if (recorded) { ++context->recordedWork; }
                return result[slot];
            },
            1, tune, 1, true, true);
    };
    for (auto error : { vkdnnErrorNotSupported, vkdnnErrorMemoryAllocation })
    {
        for (int preferred = 0; preferred < 3; ++preferred)
        {
            cache.clear();
            cache[key] = candidates[preferred];
            result = {};
            result[preferred] = error;
            const std::vector<int> expected{ preferred, preferred == 0 ? 1 : 0 };
            CHECK(run() == vkdnnSuccess && calls == expected && cache.empty());
            cache[neighbor] = candidates[preferred];
            CHECK(run() == vkdnnSuccess && calls == expected && cache.size() == 1 && cache.count(neighbor));
            result = {};
            CHECK(run() == vkdnnSuccess && calls == std::vector<int>{ preferred } && cache.at(key).algorithm == candidates[preferred].algorithm);
            recorded = true;
            result[preferred] = error;
            CHECK(run() == error && calls == std::vector<int>{ preferred } && !cache.count(key));
            recorded = false;
        }
    }
    cache.clear();
    result = {};
    cache[key] = { 99 };
    CHECK(run() == vkdnnSuccess && calls == std::vector<int>{ 0 } && cache.empty());
    CHECK(run(true) == vkdnnSuccess && calls == std::vector<int>{ 1 } && cache.at(key).algorithm == 20);
    result[1] = vkdnnErrorInvalidValue;
    CHECK(run() == vkdnnErrorInvalidValue && calls.size() == 1 && cache.empty());
    result[1] = vkdnnErrorMemoryAllocation;
    trial[0] = vkdnnErrorNotSupported;
    CHECK(run(true) == vkdnnSuccess && calls == std::vector<int>({ 1, 2 }) && cache.empty());
    trial.fill(vkdnnErrorNotSupported);
    CHECK(run(true) == vkdnnErrorNotSupported && calls.empty() && cache.empty());
    trial = {};
    result.fill(vkdnnErrorMemoryAllocation);
    allocation = vkdnnErrorMemoryAllocation;
    CHECK(run(true) == vkdnnErrorMemoryAllocation && calls == std::vector<int>({ 0, 1, 2 }) && cache.empty());
    allocation = vkdnnSuccess;
    copyStatus = vkdnnErrorNotSupported;
    CHECK(run(true) == copyStatus && calls.empty() && cache.empty());
    copyStatus = vkdnnSuccess;
    endStatus = vkdnnErrorMemoryAllocation;
    CHECK(run(true) == endStatus && calls.empty() && cache.empty() && released == 5);
    endStatus = vkdnnSuccess;
    result = {};
    for (auto error : { vkdnnErrorNotSupported, vkdnnErrorMemoryAllocation })
    {
        cache.clear();
        timedFault = error;
        CHECK(run(true) == vkdnnSuccess && calls == std::vector<int>{ 0 } && !context->windowActive);
        CHECK(cache.count(key) == (error == vkdnnErrorNotSupported ? 1u : 0u));
        cache.clear();
        partialTrial = true;
        CHECK(run(true) == error && calls.empty() && cache.empty() && !context->windowActive);
        partialTrial = false;
    }
    timedFault = vkdnnErrorDeviceLost;
    CHECK(run(true) == vkdnnErrorDeviceLost && calls.empty() && cache.empty());
    timedFault = vkdnnSuccess;
    trial = { vkdnnErrorMemoryAllocation, vkdnnErrorNotSupported, vkdnnErrorNotSupported };
    CHECK(run(true) == vkdnnErrorMemoryAllocation && calls.empty() && cache.empty());
    trial = {};
    result = { vkdnnErrorMemoryAllocation, vkdnnErrorNotSupported, vkdnnErrorNotSupported };
    CHECK(run() == vkdnnErrorMemoryAllocation && calls == std::vector<int>({ 0, 1, 2 }));
    result = {};
    CHECK(run(true) == vkdnnSuccess && calls == std::vector<int>{ 1 } && cache.at(key).algorithm == 20);
    cache.clear();
    candidates.count = 0;
    CHECK(run() == vkdnnErrorNotSupported && calls.empty());
    RouteTrials trials{ context.get() };
    double us = 0;
    for (auto error : { vkdnnErrorNotSupported, vkdnnErrorMemoryAllocation })
    {
        auto status = trials.run([&]()
            {
                return error;
            });
        CHECK(status == error && trials.discard(status) && status == vkdnnSuccess);
        status = trials.run([&]()
            {
                ++context->recordedWork;
                return error;
            });
        CHECK(status == error && !trials.discard(status));
        endStatus = vkdnnErrorInvalidValue;
        status = trials.batch(4, us, [&]()
            {
                return error;
            });
        CHECK(status == error && !context->windowActive && trials.discard(status));
        endStatus = vkdnnSuccess;
        int attempts = 0;
        status = trials.batch(4, us, [&]()
            {
                if (++attempts == 2)
                {
                    return error;
                }
                context->windowStarted = true;
                ++context->recordedWork;
                return vkdnnSuccess;
            });
        CHECK(attempts == 2 && status == error && trials.discard(status));
        beginStatus = error;
        status = trials.batch(1, us, []()
            {
                return vkdnnSuccess;
            });
        CHECK(status == error && !trials.discard(status));
        beginStatus = vkdnnSuccess;
        endStatus = error;
        status = trials.batch(1, us, []()
            {
                return vkdnnErrorNotSupported;
            });
        CHECK(status == error && !trials.discard(status));
    }
    CHECK(trials.exhausted == vkdnnErrorMemoryAllocation);
    auto hard = trials.run([]()
        {
            return vkdnnErrorDeviceLost;
        });
    CHECK(hard == vkdnnErrorDeviceLost && !trials.discard(hard));
    endStatus = vkdnnSuccess;
    lastTrial = 0;
    CHECK(trials.batch(4, us, [&]()
              {
                  context->windowStarted = true;
                  return vkdnnSuccess;
              })
            == vkdnnSuccess
        && us == 0.5);
    std::puts("PASS convolution candidate rejection, timed retries and window errors");
    std::puts("PASS measured route cache, fallback order and partial dispatch protection");
}
