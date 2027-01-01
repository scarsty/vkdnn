#pragma once
#include "context_internal.h"

namespace vkdnn
{
// Only errors from the individual dispatch can reject a candidate. A timing
// or synchronization failure invalidates the whole search.
struct RouteTrials
{
    ContextHandle context;
    bool rejected = false;
    vkdnnError_t exhausted = vkdnnErrorNotSupported;

    template <class Dispatch>
    vkdnnError_t run(Dispatch&& dispatch)
    {
        rejected = false;
        const auto before = context->recordedWork;
        const auto result = dispatch();
        if (context->recordedWork == before && (result == vkdnnErrorNotSupported || result == vkdnnErrorMemoryAllocation))
        {
            rejected = true;
            if (result == vkdnnErrorMemoryAllocation) { exhausted = result; }
        }
        return result;
    }

    template <class Dispatch>
    vkdnnError_t batch(int iterations, double& us, Dispatch&& dispatch)
    {
        rejected = false;
        auto status = windowBegin(context);
        if (status != vkdnnSuccess) { return status; }
        for (int i = 0; i < iterations && status == vkdnnSuccess; ++i) { status = run(dispatch); }
        status = finishWindow(status, us);
        if (status == vkdnnSuccess) { us /= iterations; }
        return status;
    }

    vkdnnError_t finishWindow(vkdnnError_t status, double& us)
    {
        const bool empty = !context->windowStarted;
        const auto ended = windowEnd(context, &us);
        // windowEnd closes an empty window with InvalidValue. No timestamps
        // exist when the first dispatch failed before recording any work.
        if (ended != vkdnnSuccess && !(empty && ended == vkdnnErrorInvalidValue && status != vkdnnSuccess))
        {
            rejected = false;
            return ended;
        }
        return status;
    }

    bool discard(vkdnnError_t& status)
    {
        if (!rejected) { return false; }
        rejected = false;
        status = vkdnnSuccess;
        return true;
    }
};
}    //namespace vkdnn
