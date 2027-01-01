#pragma once
#include "gemm_routes_common.h"
#include "route_trials.h"

namespace vkdnn
{
// Trial order breaks timing ties. Cache the plan independently of its slot.
struct GemmCandidates
{
    std::array<GemmPlan, 14> plans{};
    int count = 0;
    constexpr void add(GemmAlgorithm algorithm, uint32_t slices = 0, uint32_t columns = 0)
    {
        plans.at(count++) = { algorithm, slices, columns };
    }
    constexpr const GemmPlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const GemmPlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& candidate = plans[i];
            if (candidate.algorithm == plan.algorithm && candidate.slices == plan.slices && candidate.columns == plan.columns) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey& key, const std::vector<std::array<double, 3>>& samples, const std::vector<bool>& eligible, int selected) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& plan = plans[i];
            std::fprintf(stderr, "VKGEMM,op=%u,dims=%u:%u:%u,algorithm=%d,slices=%u,columns=%u,eligible=%d,median_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], int(plan.algorithm), plan.slices, plan.columns, int(eligible[i]), samples[i][1], int(i == selected));
        }
    }
#endif
};

inline GemmCandidates makeMainGemmCandidates(const GemmRouteFlags& flags)
{
    GemmCandidates routes;
    routes.add(GemmAlgorithm::Default);
    if (flags.scalar) { routes.add(GemmAlgorithm::ScalarPanel); }
    if (flags.vector) { routes.add(GemmAlgorithm::VectorPanel); }
    if (flags.edge) { routes.add(GemmAlgorithm::EdgePanel); }
    if (flags.splitEdge)
    {
        routes.add(GemmAlgorithm::SplitEdge, flags.maxSlices);
        routes.add(GemmAlgorithm::SplitEdge, flags.maxSlices / 2);
        routes.add(GemmAlgorithm::SplitEdge, flags.maxSlices, 64);
        routes.add(GemmAlgorithm::SplitEdge, flags.maxSlices / 2, 64);
    }
    if (flags.splitEdge && flags.maxSlices == 4)
    {
        routes.add(GemmAlgorithm::SplitEdge, 3);
        routes.add(GemmAlgorithm::SplitEdge, 3, 64);
    }
    if (flags.maskedBatch) { routes.add(GemmAlgorithm::MaskedBatch); }
    if (flags.maskedVector) { routes.add(GemmAlgorithm::MaskedVector); }
    if (flags.narrowSplit) { routes.add(GemmAlgorithm::SplitNarrow); }
    if (flags.wantsSlices) { routes.add(GemmAlgorithm::PerBatch); }
    return routes;
}

// A cached plan must survive insertion, reordering and removal of other candidates.
static_assert([]
    {
        GemmCandidates original;
        original.add(GemmAlgorithm::Default);
        original.add(GemmAlgorithm::SplitEdge, 8);
        original.add(GemmAlgorithm::Prefetch, 0, 96);
        GemmCandidates changed;
        changed.add(GemmAlgorithm::Default);
        changed.add(GemmAlgorithm::SplitEdge, 4);
        changed.add(GemmAlgorithm::Prefetch, 0, 128);
        if (changed.index(original[1]) != -1 || changed.index(original[2]) != -1) { return false; }
        changed.add(GemmAlgorithm::SplitEdge, 8);
        return changed.index(original[1]) == 3 && changed.index(original[0]) == 0;
    }());
// First-use trials write only private storage. Include dispatch, dependencies and submission
// in the timed batch, and warm both pipelines before comparing their median costs.
template <class Dispatch, class Candidates, class Cache>
static vkdnnError_t measureCandidates(ContextHandle context, const Candidates& candidates, Cache& cache, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, Dispatch dispatch, int repetitions, bool allowTuning, int batchIndex, bool allowSmallerBatch, bool timeGpu)
{
    const int variants = candidates.count;
    if (variants <= 0) { return vkdnnErrorNotSupported; }
    RouteTrials trials{ context };
    // Only a rejection before recording work can be retried on the caller's output.
    // A fallback chosen under temporary resource pressure is not a measured winner.
    auto execute = [&](int preferred, bool remember, const std::vector<bool>* eligible = nullptr)
    {
        vkdnnError_t last = vkdnnErrorNotSupported;
        for (int attempt = -1; attempt < variants; ++attempt)
        {
            if (attempt == preferred) { continue; }
            const int slot = attempt < 0 ? preferred : attempt;
            if (eligible && !(*eligible)[slot]) { continue; }
            last = trials.run([&]()
                {
                    return dispatch(slot, output, offset);
                });
            if (last == vkdnnSuccess)
            {
                if (remember && slot == preferred) { cache.emplace(key, candidates[slot]); }
                return last;
            }
            if (slot == preferred) { cache.erase(key); }
            if (!trials.discard(last)) { return last; }
        }
        return trials.exhausted;
    };
    auto found = cache.find(key);
    if (found != cache.end())
    {
        const int index = candidates.index(found->second);
        if (index >= 0) { return execute(index, false); }
        cache.erase(found);
    }
    if (batchIndex >= 0)
    {
        auto searchCached = [&](bool ignoreTrailingVariants) -> int
        {
            int largerSelected = -1;
            uint32_t largerBatch = UINT32_MAX;
            int smallerSelected = -1;
            uint32_t smallerBatch = 0;
            for (const auto& entry : cache)
            {
                bool same = true;
                for (size_t i = 0; i < key.size(); ++i)
                {
                    if (int(i) == batchIndex) { continue; }
                    if (ignoreTrailingVariants && i == 19) { continue; }
                    if (entry.first[i] != key[i])
                    {
                        same = false;
                        break;
                    }
                }
                if (!same) { continue; }
                const int index = candidates.index(entry.second);
                if (index < 0) { continue; }
                const uint32_t cachedBatch = entry.first[batchIndex];
                if (cachedBatch >= key[batchIndex] && cachedBatch < largerBatch)
                {
                    largerBatch = cachedBatch;
                    largerSelected = index;
                }
                else if (cachedBatch < key[batchIndex] && cachedBatch > smallerBatch)
                {
                    smallerBatch = cachedBatch;
                    smallerSelected = index;
                }
            }
            if (largerSelected >= 0) { return largerSelected; }
            if (allowSmallerBatch && smallerSelected >= 0) { return smallerSelected; }
            return -1;
        };
        int cached = searchCached(false);
        if (cached < 0 && !allowTuning && key[0] >= MEASURED_CONVOLUTION_FORWARD && key[0] <= MEASURED_CONVOLUTION_BACKWARD_FILTER)
        {
            cached = searchCached(true);
        }
        if (cached >= 0) { return execute(cached, true); }
    }
    if (!allowTuning || (timeGpu && context->windowActive)) { return execute(0, false); }
    vkdnnMemory_t scratch = nullptr;
    auto status = allocateMemory(context, &scratch, bytes);
    if (status == vkdnnErrorMemoryAllocation) { return execute(0, false); }
    if (status != vkdnnSuccess) { return status; }
    std::vector<std::array<double, 3>> samples(variants);
    std::vector<bool> eligible(variants, true);

    for (int round = -1; round < 3 && status == vkdnnSuccess; ++round)
    {
        for (int i = 0; i < variants && status == vkdnnSuccess; ++i)
        {
            int variant = (round + 1 + i) % variants;
            if (!eligible[variant]) { continue; }
            if (readsOutput) { status = copyDtoD(context, scratch, 0, output, offset * sizeof(float), bytes); }
            if (status == vkdnnSuccess) { status = synchronizeContext(context); }
            bool timed = false;
            if (timeGpu && round >= 0 && status == vkdnnSuccess && !context->windowActive)
            {
                const auto opened = windowBegin(context);
                if (opened == vkdnnSuccess) { timed = true; }
                else if (opened != vkdnnErrorNotSupported) { status = opened; }
            }
            if (status != vkdnnSuccess) { break; }
            auto start = std::chrono::steady_clock::now();
            int iterations = round < 0 ? 1 : repetitions;
            for (int j = 0; j < iterations && status == vkdnnSuccess; ++j)
            {
                status = trials.run([&]()
                    {
                        return dispatch(variant, scratch, 0);
                    });
            }
            double gpuTime = 0;
            if (timed) { status = trials.finishWindow(status, gpuTime); }
            if (trials.discard(status))
            {
                eligible[variant] = false;
                status = synchronizeContext(context);
                continue;
            }
            if (status == vkdnnSuccess) { status = synchronizeContext(context); }
            // Keep the same repetition count across variants. A millisecond-scale warmup
            // already spans a useful timing interval and needs no long submission batch.
            if (round < 0 && key[0] >= MEASURED_CONVOLUTION_FORWARD && key[0] <= MEASURED_CONVOLUTION_BACKWARD_FILTER && std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(2)) { repetitions = std::min(repetitions, 2); }
            if (round >= 0)
            {
                const double us = timed ? gpuTime : std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                samples[variant][round] = us / iterations;
            }
        }
    }
    auto released = freeMemory(context, scratch);
    if (status != vkdnnSuccess) { return status; }
    if (released != vkdnnSuccess) { return released; }
    for (auto& sample : samples) { std::sort(std::begin(sample), std::end(sample)); }
    int selected = -1;
    for (int i = 0; i < variants; ++i)
    {
        if (eligible[i] && (selected < 0 || samples[i][1] < samples[selected][1])) { selected = i; }
    }
    if (selected < 0) { return trials.exhausted; }
#ifdef VKDNN_TUNING_LOG
    candidates.log(key, samples, eligible, selected);
    std::fprintf(stderr, "VKROUTE,op=%u,dims=%u:%u:%u:%u,base_us=%.4f,alternative_us=%.4f,third_us=%.4f,fourth_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], key[4], samples[0][1], variants > 1 ? samples[1][1] : 0.0, variants > 2 ? samples[2][1] : 0.0, variants > 3 ? samples[3][1] : 0.0, selected);
#endif
    // Temporary memory pressure can change the winner for this call only.
    return execute(selected, trials.exhausted != vkdnnErrorMemoryAllocation, &eligible);
}

template <class Dispatch>
static vkdnnError_t measuredGemm(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, const GemmCandidates& candidates, Dispatch dispatch, int repetitions, int batchIndex, bool timeGpu = false)
{
    return measureCandidates(context, candidates, context->gemmRoutes, key, output, offset, bytes, readsOutput, [&](int slot, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[slot], out, targetOffset);
        },
        repetitions, true, batchIndex, true, timeGpu);
}

struct RouteCandidates
{
    std::array<RoutePlan, 16> plans{};
    int count = 0;
    constexpr void add(uint32_t algorithm) { plans.at(count++) = { algorithm }; }
    constexpr const RoutePlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const RoutePlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            if (plans[i].algorithm == plan.algorithm) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey&, const std::vector<std::array<double, 3>>&, const std::vector<bool>&, int) const {}
#endif
};

template <class Dispatch>
static vkdnnError_t measuredRoute(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, Dispatch dispatch, int variants = 2, int repetitions = 32, bool allowTuning = true, int batchIndex = -1, bool allowSmallerBatch = true, bool timeGpu = false)
{
    RouteCandidates candidates;
    for (int i = 0; i < variants; ++i) { candidates.add(uint32_t(i)); }
    return measureCandidates(context, candidates, context->measuredRoutes, key, output, offset, bytes, readsOutput, [&](int index, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[index].algorithm, out, targetOffset);
        },
        repetitions, allowTuning, batchIndex, allowSmallerBatch, timeGpu);
}

}    // namespace vkdnn
