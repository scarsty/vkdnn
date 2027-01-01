#include "convolution_bias_routes.h"
#include "convolution_candidates.h"
#include "convolution_execution.h"
#include "convolution_verify_routes.h"
#include "route_trials.h"
#include <cmath>
#include <limits>
using namespace vkdnn;

#if defined(VKDNN_PROFILE) && defined(VKDNN_H8_FINITE_PROBE) && !defined(VKDNN_TRACE_CONVOLUTION)
#define VKDNN_TRACE_CONVOLUTION
#endif
#if defined(VKDNN_PROFILE) && defined(VKDNN_TRACE_CONVOLUTION)
static std::atomic<uint64_t> convolutionSequence{ 0 };
extern thread_local std::string activeConvolution;
extern thread_local bool firstConvolutionStage;
#endif
#if defined(VKDNN_GPU_LABELS) || defined(VKDNN_STAGE_PROFILE)
extern thread_local std::string convolutionLabel;
#endif

static constexpr uint32_t convolutionBiasChunkSpirv32[] =
#include "convolution_bias_chunk_spv.inc"
    ;
static constexpr uint32_t convolutionBiasChunkSpirv64[] =
#include "convolution_bias_chunk_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionBiasChunkSpirv[] = { convolutionBiasChunkSpirv32, convolutionBiasChunkSpirv64 };
static constexpr uint32_t convolutionBiasMergeSpirv32[] =
#include "convolution_bias_merge_spv.inc"
    ;
static constexpr uint32_t convolutionBiasMergeSpirv64[] =
#include "convolution_bias_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionBiasMergeSpirv[] = { convolutionBiasMergeSpirv32, convolutionBiasMergeSpirv64 };

static vkdnnError_t convolutionBiasChunks(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t planeElements, uint32_t chunksPerPlane, uint32_t chunksPerChannel)
{
    if (!context->biasPartial)
    {
        auto status = allocateMemory(context, &context->biasPartial, biasPartialCapacity * sizeof(float));
        if (status != vkdnnSuccess) { return status; }
    }
    const uint32_t chunk[] = { planeElements, params.k, params.aOffset, chunksPerPlane, chunksPerChannel };
    vkdnnMemory_t partial[] = { x, x, context->biasPartial };
    auto status = dispatchBuffers(context, partial, 3, convolutionBiasChunkSpirv,
        chunk, sizeof(chunk), chunksPerChannel, params.k);
    if (status != vkdnnSuccess) { return status; }
    const struct
    {
        uint32_t chunksPerChannel, outputOffset;
        float alpha, beta;
    } merge{ chunksPerChannel, params.cOffset, params.alpha, params.beta };
    vkdnnMemory_t output[] = { context->biasPartial, y };
    return dispatchBuffers(context, output, 2, convolutionBiasMergeSpirv, &merge, sizeof(merge), params.k, 1);
}

static ConvolutionEligibility convolutionEligibility(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t temporary, const ConvolutionParams& params)
{
    ConvolutionEligibility result{ deviceVendorFromId(context->properties.vendorID) };
    auto trial = params;
    trial.alpha = 1;
    trial.beta = 0;
    if (params.groups > 1)
    {
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
        {
            trial.nan = uint32_t(CONV_ALGO_WINOGRAD);
            result.wideFilter = wideFilter(context, x, w, temporary, trial, true) == vkdnnSuccess;
        }
        else if (params.op < uint32_t(ConvolutionOperation::BackwardFilter))
        {
            result.wideImage = wideImage(context, x, w, temporary, trial, true) == vkdnnSuccess;
        }
    }
    result.pointPanel = checkPointPanel(context, params) == vkdnnSuccess;
    uint32_t gx, gy;
    result.pointBatch = pointBatchGrid(context, params, gx, gy);
    return result;
}

static vkdnnError_t executeConvolution(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool forwardTuning)
{
    if (params.op == CONV_OP_ELEMENTWISE && params.mode <= VKDNN_OP_TENSOR_MUL && params.gamma == 1 && params.delta == 1 && params.beta == 0
        && params.c == params.k && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128
        && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
    {
        bool plane = params.h == 1 && params.w == 1;
        if (!plane && params.h == 1 && params.w == params.ow && params.oh > 1 && params.n == 1 && params.mode == VKDNN_OP_TENSOR_ADD)
        {
            uint32_t groups = (params.count - 1) / 512 + 1;
            uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t push[] = { params.count, params.ow, params.c, params.aOffset, params.bOffset, params.cOffset, params.nan, params.oh };
            return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (groups - 1) / grid + 1, CHANNEL_ADD_ROWS);
        }
        if (plane || (params.h == params.oh && params.w == params.ow))
        {
            uint32_t width = plane ? params.oh * params.ow : 1;
            uint32_t cycle = params.n * params.c * params.h * params.w;
            uint32_t groups = (params.count - 1) / 512 + 1;
            uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t push[] = { params.count, width, cycle, params.aOffset, params.bOffset, params.cOffset, params.nan, 0 };
            const bool add = params.mode == VKDNN_OP_TENSOR_ADD;
            uint32_t variant = add ? CHANNEL_ADD : CHANNEL_MULTIPLY;
            if (!plane && cycle == params.count && ((params.count | params.aOffset | params.bOffset | params.cOffset) & 3u) == 0)
            {
                variant = add ? CHANNEL_ADD_VECTOR : CHANNEL_MULTIPLY_VECTOR;
                // When the right operand is reused, start near the end visited last.
                // The low bit records direction. The rest is only a locality hint:
                // collisions and concurrent updates cannot affect indexing or
                // results.
                if (params.count >= 4194304)
                {
                    const uintptr_t key = (reinterpret_cast<uintptr_t>(w) ^ uintptr_t(params.bOffset)) & ~uintptr_t(1);
                    const uintptr_t prev = context->denseInputHint.load(std::memory_order_relaxed);
                    const uint32_t reverse = uint32_t(prev == key);
                    context->denseInputHint.store(key | reverse, std::memory_order_relaxed);
                    push[7] = reverse;
                }
            }

            return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (groups - 1) / grid + 1, variant);
        }
    }
    if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_MUL && params.gamma == 1 && params.delta == 1 && params.beta == 0
        && params.c == params.k && ((params.h == params.oh && params.w == params.ow) || (params.h == 1 && params.w == 1))
        && uint64_t(params.n) * params.k * params.oh * params.ow == params.count && params.count % 512 == 0
        && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto mul = params;
        mul.op = CONV_OP_MULTIPLY_VECTOR;
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionSpirv, &mul, sizeof(mul), params.count / 512, 1);
    }
    if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_ADD && params.gamma == 1 && params.delta == 1 && params.beta == 0
        && params.c == params.k && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count
        && params.count >= 512 && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto sum = params;
        sum.op = CONV_OP_ADD_VECTOR;
        vkdnnMemory_t buffers[] = { x, w, y };
        return dispatchBuffers(context, buffers, 3, convolutionSpirv, &sum, sizeof(sum), params.count / 512, 1);
    }
    // Same-shape ADD with PROPAGATE_NAN: the old destination is not an input.
    if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_ADD && params.nan == NAN_PROPAGATE && params.gamma == 0 && params.delta == 1
        && params.beta == 0 && params.c == params.k && params.h == params.oh && params.w == params.ow
        && uint64_t(params.n) * params.c * params.h * params.w == params.count && params.count % 512 == 0
        && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto run = [&](bool specialized, vkdnnMemory_t out, size_t offset)
        {
            if (!specialized)
            {
                auto p = params;
                p.cOffset = uint32_t(offset);
                return convolutionCandidate(context, x, w, out, p, 1);
            }
            ComputeParams copy{};
            copy.op = COMPUTE_COPY;
            copy.alpha = params.delta;
            copy.beta = 0.0f;
            copy.xOffset = params.bOffset;
            copy.yOffset = uint32_t(offset);
            vkdnnMemory_t buffers[] = { w, out };
            return dispatchBuffers(context, buffers, 2, forwardSpirv, &copy, sizeof(copy), params.count / 512, 1);
        };
        if (params.count / 64 > context->properties.limits.maxComputeWorkGroupCount[0]) { return run(true, y, params.cOffset); }
        ConvolutionCandidates routes;
        routes.add(ELEMENTWISE_GENERAL);
        routes.add(ELEMENTWISE_COPY);
        return measuredConvolution(
            context, { 5, params.count, params.c, params.oh, params.ow, uint32_t(context->asynchronous) }, y, params.cOffset, size_t(params.count) * 4,
            false, routes,
            [&](const ConvolutionPlan& plan, vkdnnMemory_t out, size_t offset)
            {
                return run(plan.algorithm == ELEMENTWISE_COPY, out, offset);
            },
            32, 1);
    }
    const auto bias = planConvolutionBias(params, context->properties, context->preserveFloat32, context->biasChunkSupported);
    if (bias.columns)
    {
        static constexpr uint32_t reduce32[] =
#include "bias_column_reduce_spv.inc"
            ;
        static constexpr uint32_t reduce64[] =
#include "bias_column_reduce_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary columns[] = { reduce32, reduce64 };
        uint32_t push[] = { params.n, params.k, params.aOffset, params.cOffset };
        vkdnnMemory_t io[] = { x, y };
        return dispatchBuffers(context, io, 2, columns, push, sizeof(push), params.k / 16, 1);
    }
    if (bias.rowSum)
    {
        uint32_t push[] = { params.k, params.n, 0, params.aOffset, 0, params.cOffset, 0, 0 };
        vkdnnMemory_t io[] = { x, x, y };
        return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), (params.k - 1) / 128 + 1, 1, CHANNEL_ROW_SUM);
    }
    if (bias.split)
    {
        uint32_t parts = (params.n + 63) / 64;
        const bool longRows = params.n > 65536;
        const uint32_t intermediate = longRows ? (parts + 63) / 64 : 0;
        size_t bytes = size_t(parts + intermediate) * params.k * sizeof(float);
        if (bytes <= context->properties.limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                uint32_t push[] = { params.k, params.n, 0, params.aOffset, 0, 0, 0, 0 };
                vkdnnMemory_t buffers[] = { x, x, scratch };
                auto status = dispatchBuffers(context, buffers, 3, channelElementwiseSpirv, push, sizeof(push), (params.k + 31) / 32, parts, (longRows || params.k > 4096) && params.k % 32 == 0 && params.n % 64 == 0 ? CHANNEL_ROW_SUM_ALIGNED : CHANNEL_ROW_SUM_TILE);
                if (status != vkdnnSuccess) { return status; }
                uint32_t finalOffset = 0;
                if (longRows)
                {
                    finalOffset = parts * params.k;
                    uint32_t reduce[] = { params.k, parts, 0, 0, 0, finalOffset, 0, 0 };
                    vkdnnMemory_t partials[] = { scratch, scratch, scratch };
                    status = dispatchBuffers(context, partials, 3, channelElementwiseSpirv, reduce, sizeof(reduce), (params.k + 31) / 32, intermediate, CHANNEL_ROW_SUM_TILE);
                    if (status != vkdnnSuccess) { return status; }
                    parts = intermediate;
                }
                uint32_t finalPush[] = { params.k, parts, 0, finalOffset, 0, params.cOffset, 0, 0 };
                vkdnnMemory_t out[] = { scratch, scratch, y };
                return dispatchBuffers(context, out, 3, channelElementwiseSpirv, finalPush, sizeof(finalPush), (params.k + 7) / 8, 1, CHANNEL_ROW_SUM_FINAL);
            }
        }
    }
    if (bias.channels)
    {
        const auto biasChannels = bias.channels;
        static constexpr uint32_t code32[] =
#include "convolution_bias_rows_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "convolution_bias_rows_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { x, w, y };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.k - 1) / biasChannels + 1, 1, biasChannels);
    }
    if (bias.chunksPerChannel)
    {
        return convolutionBiasChunks(context, x, y, params, bias.planeElements, bias.chunksPerPlane, bias.chunksPerChannel);
    }
    const int implementation = -1;
    const bool allowTuning = forwardTuning;
    uint32_t candidate = uint32_t(CONV_ALGO_DIRECT);
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.nan) { candidate = params.nan; }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == CONV_ALGO_POINT_PANEL || params.nan == CONV_ALGO_POINT_BATCH)) { candidate = params.nan; }
    if (bias.parts) { candidate = bias.parts; }
    if (bias.measure)
    {
        return measuredRoute(context, { MEASURED_ROUTE_CONVOLUTION_POINT, params.n, params.k, params.oh, params.ow, candidate, uint32_t(params.beta != 0), uint32_t(context->asynchronous) }, y, params.cOffset, size_t(params.count) * 4, params.beta != 0, [&](bool specialized, vkdnnMemory_t out, size_t offset)
            {
                auto p = params;
                p.cOffset = uint32_t(offset);
                p.mode = uint32_t(specialized);
                return convolutionCandidate(context, x, w, out, p, candidate);
            },
            2, 32, true, 1);
    }
#if defined(VKDNN_PROFILE) && defined(VKDNN_TRACE_CONVOLUTION)
    activeConvolution = "gpu.executed;op=" + std::to_string(params.op) + ";selector=" + std::to_string(params.nan)
        + ";candidate=" + std::to_string(candidate) + ";n=" + std::to_string(params.n) + ";c=" + std::to_string(params.c)
        + ";h=" + std::to_string(params.h) + ";w=" + std::to_string(params.w) + ";k=" + std::to_string(params.k);
    auto sequence = ++convolutionSequence;
    activeConvolution += ";id=" + std::to_string(sequence);
    std::fflush(stdout);
    std::fprintf(stderr, "VKEXEC,%llu\n", static_cast<unsigned long long>(sequence));
    firstConvolutionStage = true;
#ifdef VKDNN_H8_FINITE_PROBE
    static thread_local bool foundNonfinite = false;
    bool probe = !foundNonfinite && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL);
    auto inspect = [&](const char* name, vkdnnMemory_t memory, size_t offset, size_t count)
    {
        std::vector<float> values(count);
        auto status = copyDtoH(context, values.data(), memory, offset * sizeof(float), count * sizeof(float));
        if (status != vkdnnSuccess) { return status; }
        auto bad = std::find_if(values.begin(), values.end(), [](float value)
            {
                return !std::isfinite(value);
            });
        if (bad != values.end()) { foundNonfinite = true; }
        std::fprintf(stderr, "VKH8,%llu,%s,%zu,%td\n", static_cast<unsigned long long>(sequence), name, count, bad == values.end() ? ptrdiff_t(-1) : bad - values.begin());
        return status;
    };
    if (probe)
    {
        auto status = inspect("dy", w, params.bOffset, size_t(params.n) * params.k * params.oh * params.ow);
        if (status == vkdnnSuccess) { status = inspect("weights", x, params.aOffset, size_t(params.k) * params.fc * params.kh * params.kw); }
        if (status == vkdnnSuccess && params.beta != 0) { status = inspect("dx_before", y, params.cOffset, params.count); }
        if (status != vkdnnSuccess)
        {
            activeConvolution.clear();
            return status;
        }
    }
#endif
    auto result = convolutionCandidate(context, x, w, y, params, candidate, implementation, false, allowTuning);
#ifdef VKDNN_H8_FINITE_PROBE
    if (probe && result == vkdnnSuccess) { result = inspect("dx", y, params.cOffset, params.count); }
#endif
    activeConvolution.clear();
    return result;
#else
    return convolutionCandidate(context, x, w, y, params, candidate, implementation, false, allowTuning);
#endif
}

static vkdnnError_t findConvolution(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, std::vector<std::pair<uint32_t, double>>* timings, bool fastFind, bool bestOnly)
{
    uint64_t length = params.n * uint64_t(params.oh) * params.ow;
    uint32_t splits = 1;
    if (params.count <= 256 && (params.op == uint32_t(ConvolutionOperation::BackwardFilter) || params.op == uint32_t(ConvolutionOperation::Bias)) && length >= 8192) { splits = 32; }
    if (params.op <= uint32_t(ConvolutionOperation::Bias) && params.alpha != 0)
    {
#ifdef VKDNN_TUNING_LOG
        auto findStart = std::chrono::steady_clock::now();
#endif
        vkdnnContext::ConvolutionChoice choice;
        {
            if (!context->tuningQueries)
            {
                uint32_t familyCount = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &familyCount, nullptr);
                std::vector<VkQueueFamilyProperties> families(familyCount);
                vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &familyCount, families.data());
                uint32_t bits = families[context->family].timestampValidBits;
                if (bits)
                {
                    VkQueryPoolCreateInfo query{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
                    query.queryType = VK_QUERY_TYPE_TIMESTAMP;
                    query.queryCount = 2;
                    auto result = vkCreateQueryPool(context->device, &query, nullptr, &context->tuningQueries);
                    if (result == VK_ERROR_DEVICE_LOST) { return vkdnnErrorDeviceLost; }
                    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) { return vkdnnErrorMemoryAllocation; }
                    if (result != VK_SUCCESS) { return vkdnnErrorUnknown; }
                    context->tuningTimestampMask = UINT64_MAX >> (64 - bits);
                }
            }
            // A tensor may occupy a small slice of a much larger allocation.
            // Preserve its offset for algorithm eligibility, but omit unrelated trailing storage.
            const size_t outputBytes = (size_t(params.cOffset) + params.count) * sizeof(float);
            const size_t previousScratch = context->convolutionPartial ? context->convolutionPartial->size : 0;
            auto& temporary = context->findTemporary;
            auto status = vkdnnSuccess;
            if (temporary && temporary->size < outputBytes)
            {
                status = freeMemory(context, temporary);
                if (status != vkdnnSuccess) { return status; }
                temporary = nullptr;
            }
            if (!temporary) { status = allocateMemory(context, &temporary, outputBytes); }
            if (status != vkdnnSuccess) { return status; }
            auto trial = params;
            trial.alpha = 1;
            trial.beta = 0;
#ifdef VKDNN_VERIFY_AUTOTUNE
            std::vector<float> reference(params.count), actual(params.count);
            float referenceMax = 1.0f;
            bool hasReference = false;
#endif
            double fastest = std::numeric_limits<double>::max();
            const ConvolutionRoutes tuningRoutes{ params, context->properties.limits, context->preserveFloat32, deviceVendorFromId(context->properties.vendorID) };
            const auto verification = planConvolutionVerification(tuningRoutes, fastFind);
            const auto candidates = makeConvolutionCandidates(params, convolutionEligibility(context, x, w, temporary, params), verification.winogradBackward, fastFind);
            const bool timedBatch = context->asynchronous && !context->windowActive && context->properties.limits.timestampComputeAndGraphics && context->tuningQueries;
            // The completion submission can dominate a single short dispatch.
            // Retain a time margin until a batch amortizes that submission.
            constexpr double shortTrialUs = 256.0;
            const auto transform = verification.transformAlgorithm;
            RouteTrials trials{ context };
            auto dispatchTrial = [&]()
            {
                const uint32_t route = params.op == uint32_t(ConvolutionOperation::Forward) ? 1 : trial.nan;
                return convolutionCandidate(context, x, w, temporary, trial, route);
            };
            for (uint32_t candidate : candidates)
            {
                if (verification.skipTransform && candidate == transform) { continue; }
                uint64_t candidateGroups = uint64_t(params.count) * filterPartitions(candidate);
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_TILED)) { candidateGroups = uint64_t(params.count) / 3 * 8; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_TAP)) { candidateGroups = uint64_t(params.count) / 5 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 5 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 5 * 64; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP32)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP8)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 8; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP64)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 64; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_MATRIX_TILE32)) { candidateGroups = uint64_t((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_MATRIX_TILE64)) { candidateGroups = uint64_t((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * 64; }
                // Only per-coefficient and tap kernels use this one-dimensional grid.
                // Transforms and panel kernels validate their own dispatch dimensions.
                const bool filterGrid = filterPartitions(candidate) > 1 || candidate == CONV_ALGO_DW_TILED
                    || candidate == CONV_ALGO_DW_FIVE_TAP || candidate == CONV_ALGO_DW_FIVE_CHANNEL32 || candidate == CONV_ALGO_DW_FIVE_CHANNEL64
                    || candidate == CONV_ALGO_DW_THREE_TAP32 || candidate == CONV_ALGO_DW_THREE_TAP8 || candidate == CONV_ALGO_DW_THREE_TAP64
                    || candidate == CONV_ALGO_DW_MATRIX_TILE32 || candidate == CONV_ALGO_DW_MATRIX_TILE64;
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && filterGrid)
                {
                    if (candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32) || candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64))
                    {
                        const uint64_t filterGroups = uint64_t((params.k + 1) / 2) * params.fc * 5;
                        if (filterGroups * (candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32) ? 32 : 64) > 65535)
                        {
                            continue;
                        }
                    }
                    else if (candidateGroups > 65535)
                    {
                        continue;
                    }
                }
                if (filterGrid && candidateGroups > context->properties.limits.maxComputeWorkGroupCount[0]) { continue; }
                trial.nan = candidate == CONV_ALGO_DIRECT ? verification.directAlgorithm : candidate;
                status = trials.run(dispatchTrial);
                if (trials.discard(status)) { continue; }
                if (status != vkdnnSuccess) { break; }
                double contenderUs = 0;
                // Measure in the caller's execution mode. Switching to synchronous
                // submissions can trigger another route search inside the timed call.
                if (timedBatch)
                {
                    status = trials.batch(1, contenderUs, dispatchTrial);
                    if (trials.discard(status)) { continue; }
                    if (status != vkdnnSuccess) { break; }
                    if (fastFind && bestOnly && candidate != uint32_t(CONV_ALGO_DIRECT) && !(verification.keepThinForward && candidate == transform) && contenderUs > std::max(shortTrialUs, fastest * 1.6)) { continue; }
                }
                else if (fastFind && bestOnly)
                {
                    // Drain the untimed warmup before reusing the synchronous timestamp pair.
                    status = synchronizeContext(context);
                    if (status != vkdnnSuccess) { break; }
                    const bool asynchronous = context->asynchronous;
                    context->asynchronous = false;
                    context->tuning = true;
                    context->tuningMicroseconds = 0;
                    const auto start = std::chrono::steady_clock::now();
                    status = trials.run(dispatchTrial);
                    context->tuning = false;
                    context->asynchronous = asynchronous;
                    if (trials.discard(status)) { continue; }
                    if (status != vkdnnSuccess) { break; }
                    contenderUs = context->tuningQueries ? context->tuningMicroseconds : std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    if (candidate != uint32_t(CONV_ALGO_DIRECT) && contenderUs >= fastest) { continue; }
                }
#ifdef VKDNN_VERIFY_AUTOTUNE
                status = copyDtoH(context, actual.data(), temporary, size_t(params.cOffset) * sizeof(float), actual.size() * sizeof(float));
                if (status != vkdnnSuccess) { break; }
                if (candidate == uint32_t(CONV_ALGO_DIRECT))
                {
                    reference = actual;
                    hasReference = true;
                    referenceMax = 1.0f;
                    for (float value : reference)
                    {
                        if (std::isfinite(value)) { referenceMax = std::max(referenceMax, std::abs(value)); }
                    }
                }
                if (!hasReference)
                {
                    status = trials.exhausted;
                    break;
                }
                bool valid = true;
                const float toleranceBase = 0.005f * referenceMax;
                for (size_t index = 0; index < actual.size(); ++index)
                {
                    if (std::isnan(reference[index]))
                    {
                        if (!std::isnan(actual[index])) { valid = false; }
                    }
                    else if (std::isinf(reference[index]))
                    {
                        if (actual[index] != reference[index]) { valid = false; }
                    }
                    else if (!std::isfinite(actual[index]) || std::abs(actual[index] - reference[index]) > toleranceBase + 0.005f * std::abs(reference[index]))
                    {
                        if (valid) { std::fprintf(stderr, "VKAUTOTUNE,mismatch,index=%zu,reference=%.9g,actual=%.9g\n", index, reference[index], actual[index]); }
                        valid = false;
                    }
                }
                if (!valid)
                {
                    std::fprintf(stderr, "VKAUTOTUNE,rejected,op=%u,count=%u,splits=%u,numerical_mismatch\n", params.op, params.count, candidate);
                    continue;
                }
#endif
                double best = contenderUs;
                if (timedBatch && !fastFind)
                {
                    std::array<double, 3> samples{ contenderUs, 0, 0 };
                    const int iterations = contenderUs >= 2000.0 ? 1 : 4;
                    for (int i = iterations == 1 ? 1 : 0; i < 3 && status == vkdnnSuccess; ++i) { status = trials.batch(iterations, samples[i], dispatchTrial); }
                    if (trials.discard(status)) { continue; }
                    if (status != vkdnnSuccess) { break; }
                    std::sort(samples.begin(), samples.end());
                    best = samples[1];
                }
                else if (!timedBatch && (!fastFind || !bestOnly))
                {
                    double samples[3]{};
                    bool asynchronous = context->asynchronous;
                    context->asynchronous = false;
                    context->tuning = true;
                    auto measure = [&](int iterations, double& sample)
                    {
                        context->tuningMicroseconds = 0;
                        auto start = std::chrono::steady_clock::now();
                        for (int iteration = 0; iteration < iterations; ++iteration)
                        {
                            auto measured = trials.run(dispatchTrial);
                            if (measured != vkdnnSuccess) { return measured; }
                        }
                        auto measured = synchronizeContext(context);
                        if (measured != vkdnnSuccess) { return measured; }
                        double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                        sample = (context->tuningQueries ? context->tuningMicroseconds : elapsed) / iterations;
                        return vkdnnSuccess;
                    };
                    status = measure(1, samples[0]);
                    // Keep three samples; a single slow invocation already provides a long timing window.
                    constexpr double longSampleUs = 2000.0;
                    if (!fastFind)
                    {
                        int iterations = samples[0] >= longSampleUs ? 1 : 4;
                        int firstRepeat = iterations == 1 ? 1 : 0;
                        for (int repeat = firstRepeat; status == vkdnnSuccess && repeat < 3; ++repeat)
                        {
                            status = measure(iterations, samples[repeat]);
                        }
                        std::sort(std::begin(samples), std::end(samples));
                    }
                    context->tuning = false;
                    context->asynchronous = asynchronous;
                    if (trials.discard(status)) { continue; }
                    if (status != vkdnnSuccess) { break; }
                    best = samples[fastFind ? 0 : 1];
                }
                choice.microseconds.emplace(candidate, best);
#ifdef VKDNN_TUNING_LOG
                std::fprintf(stderr, "VKAUTOTUNE,candidate,op=%u,n=%u,c=%u,h=%u,w=%u,k=%u,count=%u,splits=%u,us=%.3f\n",
                    params.op, params.n, params.c, params.h, params.w, params.k, params.count, candidate, best);
#endif
                if (best < fastest)
                {
                    fastest = best;
                    splits = candidate;
                }
            }
            // Single-dispatch timestamps omit dependencies and overestimate short
            // kernels differently. Compare near ties in asynchronous batches on private output.
            const bool verifyTransform = verification.recheckTransform && choice.microseconds.count(transform);
            const bool verifyDirect = verification.recheckDirect(splits);
            if (status == vkdnnSuccess && timedBatch && (fastest < shortTrialUs || verifyTransform || (verifyDirect && (fastest < 512 || splits != 1))))
            {
                std::vector<uint32_t> finalists;
                for (auto& item : choice.microseconds)
                {
                    if ((verifyTransform && item.first == transform) || (verifyDirect && item.first == uint32_t(CONV_ALGO_DIRECT)) || item.second <= std::max(shortTrialUs, fastest * 1.6))
                    {
                        finalists.push_back(item.first);
                    }
                }
                if (finalists.size() > 1)
                {
                    // Keep three independent samples. For longer fast-Find trials,
                    // target about half a millisecond per sample instead of 16 launches.
                    int batch = fastest < shortTrialUs ? 16 : 4;
                    // Short grouped filter trials can underestimate the cost of repeatedly reading a large plane.
                    if (fastFind && fastest >= 64.0 && !(verifyTransform && verification.groupedFilter)) { batch = fastest >= 128.0 ? 4 : 8; }
                    // A single-dispatch runner-up can overtake the batched winner.
                    // Verify every such contender before allowing it to win.
                    for (size_t i = 0; i < finalists.size(); ++i)
                    {
                        const auto candidate = finalists[i];
                        trial.nan = candidate == CONV_ALGO_DIRECT ? verification.directAlgorithm : candidate;
                        std::array<double, 3> times{};
                        for (auto& us : times)
                        {
                            status = trials.batch(batch, us, dispatchTrial);
                            if (status != vkdnnSuccess)
                            {
                                break;
                            }
                        }
                        if (trials.discard(status))
                        {
                            choice.microseconds.erase(candidate);
                        }
                        else if (status != vkdnnSuccess)
                        {
                            break;
                        }
                        else
                        {
                            std::sort(times.begin(), times.end());
                            choice.microseconds.at(candidate) = times[1];
                        }
                        if (i + 1 == finalists.size() && !choice.microseconds.empty())
                        {
                            const auto best = std::min_element(choice.microseconds.begin(), choice.microseconds.end(), [](const auto& a, const auto& b)
                                {
                                    return a.second < b.second;
                                });
                            if (std::find(finalists.begin(), finalists.end(), best->first) == finalists.end()) { finalists.push_back(best->first); }
                        }
                    }
                }
            }
            // Trial kernels can require far more scratch than the selected algorithm.
            // Discard only growth from the search. Normal execution still reuses its workspace.
            auto released = freeMemory(context, temporary);
            if (released == vkdnnSuccess) { temporary = nullptr; }
            auto& scratch = context->convolutionPartial;
            if (released == vkdnnSuccess && scratch && scratch->size > previousScratch)
            {
                released = freeMemory(context, scratch);
                if (released == vkdnnSuccess) { scratch = nullptr; }
            }
            if (status != vkdnnSuccess) { return status; }
            if (released != vkdnnSuccess) { return released; }
            if (choice.microseconds.empty()) { return trials.exhausted; }
            // The batched final can change the order of close candidates.
            {
                const auto winner = std::min_element(choice.microseconds.begin(), choice.microseconds.end(), [](const auto& a, const auto& b)
                    {
                        return a.second < b.second;
                    });
                splits = winner->first;
                fastest = winner->second;
            }
            choice.candidate = splits;
#ifdef VKDNN_TUNING_LOG
            double findUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - findStart).count();
            std::fprintf(stderr, "VKAUTOTUNE,selected,op=%u,n=%u,c=%u,h=%u,w=%u,k=%u,count=%u,splits=%u,us=%.3f,find_wall_us=%.3f\n",
                params.op, params.n, params.c, params.h, params.w, params.k, params.count, splits, fastest, findUs);
#endif
        }
        timings->assign(choice.microseconds.begin(), choice.microseconds.end());
        std::sort(timings->begin(), timings->end(), [](const auto& first, const auto& second)
            {
                return first.second < second.second;
            });
    }
    return vkdnnSuccess;
}

vkdnnError_t vkdnn::convolutionBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params,
    std::vector<std::pair<uint32_t, double>>* timings, bool fastFind, bool bestOnly, bool forwardTuning)
{
#if defined(VKDNN_GPU_LABELS) || defined(VKDNN_STAGE_PROFILE)
    struct LabelScope
    {
        std::string previous = std::move(convolutionLabel);
        ~LabelScope() { convolutionLabel = std::move(previous); }
    } labelScope;
    convolutionLabel
        = "conv;direction=" + std::to_string(params.op) + ";selector=" + std::to_string(params.nan) + ";find=" + std::to_string(timings != nullptr);
#endif
    if (timings) { return findConvolution(context, x, w, y, params, timings, fastFind, bestOnly); }
    return executeConvolution(context, x, w, y, params, forwardTuning);
}
