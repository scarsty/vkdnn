#pragma once
#include "../core/training_steps_internal.h"

namespace vkdnn
{
static vkdnnStatus_t submitStep(vkdnnHandle_t handle, StepParams p, const StepBuffers& data)
{
    return guarded(handle, [&]
        {
            return mapStatus(runSteps(handle->device, p, data));
        });
}
static vkdnnStatus_t submitTrackedBf16Step(vkdnnHandle_t handle, StepParams p, const StepBuffers& data, vkdnn::RouteAttempt* attempt)
{
    return guarded(handle, [&]
        {
            return mapStatus(runSteps(handle->device, p, data, true, attempt));
        });
}
static vkdnnStatus_t submitDirectBf16Step(vkdnnHandle_t handle, StepParams p, const StepBuffers& data)
{
    return submitTrackedBf16Step(handle, p, data, nullptr);
}
// Only explicitly typed operands are staged. Masks, offsets, probabilities,
// saved statistics, parameter gradients and optimizer state stay full precision.
static vkdnnStatus_t submitBFloat16Step(vkdnnHandle_t handle, StepParams p, StepBuffers data,
    std::initializer_list<unsigned> inputs, std::initializer_list<unsigned> outputs)
{
    return guarded(handle, [&]
        {
            std::lock_guard<std::mutex> lock(handle->workspaceMutex);
            auto contains = [](std::initializer_list<unsigned> list, unsigned index)
            {
                for (auto value : list)
                {
                    if (index == value) { return true; }
                }
                return false;
            };
            size_t sizes[10]{};
            for (unsigned i = 0; i < 10; ++i)
            {
                if (!data.count[i]) { continue; }
                const bool narrow = contains(inputs, i) || contains(outputs, i);
                const size_t element = narrow ? sizeof(uint16_t) : sizeof(float);
                sizes[i] = size_t(data.count[i]) * element;
                auto status = validateTensorBuffer(handle->device, data.address[i], sizes[i], element);
                if (status != vkdnnSuccess) { return mapStatus(status); }
                auto start = reinterpret_cast<uintptr_t>(data.address[i]);
                for (unsigned j = 0; j < i; ++j)
                {
                    if (!sizes[j]) { continue; }
                    auto previous = reinterpret_cast<uintptr_t>(data.address[j]);
                    if (start < previous + sizes[j] && previous < start + sizes[i]) { return VKDNN_STATUS_BAD_PARAM; }
                }
            }
            const auto original = data;
            unsigned slot = 0;
            for (auto list : { inputs, outputs })
            {
                for (auto index : list)
                {
                    auto& buffer = handle->buffers[slot++];
                    auto status = buffer.reserve(size_t(data.count[index]) * sizeof(float));
                    if (status != vkdnnSuccess) { return mapStatus(status); }
                    data.address[index] = buffer.data;
                    if (contains(inputs, index))
                    {
                        status = runtimeConvertData(handle->device, data.count[index], original.address[index], VKDNN_DATA_BFLOAT16, buffer.data, VKDNN_DATA_FLOAT);
                        if (status != vkdnnSuccess) { return mapStatus(status); }
                    }
                }
            }
            auto result = runSteps(handle->device, p, data);
            if (result != vkdnnSuccess) { return mapStatus(result); }
            for (auto index : outputs)
            {
                result = runtimeConvertData(handle->device, data.count[index], data.address[index], VKDNN_DATA_FLOAT, const_cast<void*>(original.address[index]), VKDNN_DATA_BFLOAT16);
                if (result != vkdnnSuccess) { return mapStatus(result); }
            }
            return VKDNN_STATUS_SUCCESS;
        });
}
static vkdnnStatus_t attentionStep(vkdnnHandle_t handle, vkdnnSdpaShape s, StepBuffers data, bool backward, bool bf16 = false)
{
    if (s.batch <= 0 || s.heads <= 0 || s.kvHeads <= 0 || s.heads % s.kvHeads || s.queries <= 0 || s.keys <= 0 || s.depth <= 0 || s.causal < 0 || s.causal > 1 || !std::isfinite(s.scale))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    const uint64_t heads = uint64_t(s.batch) * s.heads;
    if (heads > INT_MAX / s.queries)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t rows = uint32_t(heads * s.queries);
    const uint32_t group = s.heads / s.kvHeads;
    if (rows > uint32_t(INT_MAX / s.keys) || rows > uint32_t(INT_MAX / s.depth) || heads / group > uint32_t(INT_MAX / s.keys) / s.depth)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t q = rows * s.depth, k = uint32_t(heads / group * s.keys * s.depth), probs = rows * s.keys;
    data.count[0] = data.count[4] = q;
    data.count[1] = data.count[2] = k;
    data.count[3] = probs;
    if (backward)
    {
        data.count[5] = probs;
        data.count[6] = q;
        data.count[7] = data.count[8] = k;
    }
    StepParams p{ backward ? TrainingStep::scoreGrad : TrainingStep::scores, rows, uint32_t(s.keys), uint32_t(s.depth), group, uint32_t(s.queries), uint32_t(s.causal) };
    p.scale = s.scale;
    if (bf16)
    {
        // Aligned shapes can use the tiled fallback, but small score matrices favor one group per row.
        const bool aligned = ((s.keys | s.depth | s.queries) & 31) == 0;
        const bool shortRows = s.keys <= 128 && s.depth <= 64 && s.depth % 4 == 0
            && (!aligned || probs <= 128 * 1024 || (s.depth <= 32 && rows <= 4608));
        const bool matrix = rows >= 8192 && s.keys >= 384 && s.keys <= 512 && s.keys % 128 == 0 && s.queries % 64 == 0 && s.depth == 128;
        // Each KV tile reduces all query rows in its head group serially.
        const bool tiledGradient = group > 1 && group <= 12 && s.queries >= 64 && s.queries <= 384
            && s.keys >= 64 && s.keys <= 256 && group * s.queries <= 24u * s.keys
            && s.depth % 8 == 0 && ((s.depth >= 72 && s.depth <= 96) || (s.depth >= 32 && s.depth <= 64 && s.keys > 128 && s.queries <= 128));
        const bool sharedHeads = group > 1 && group <= 8 && s.queries <= 512 / group && rows <= 4096;
        const bool gradient = s.keys <= 128 && s.keys % 32 == 0 && s.queries % 4 == 0 && s.queries <= 128
            && ((group == 1 && ((s.depth == 32 && rows <= 4608) || (s.depth == 64 && rows <= 512)))
                || (sharedHeads && (s.depth == 32 || s.depth == 64)));
        if (handle && isNvidiaVendor(handle->vendorId) && (backward ? (gradient || tiledGradient || (matrix && group == 1 && !s.causal)) : (shortRows || matrix)))
        {
            vkdnn::RouteAttempt attempt;
            auto status = submitTrackedBf16Step(handle, p, data, &attempt);
            if (status != VKDNN_STATUS_NOT_SUPPORTED || attempt.recorded) { return status; }
        }
        if (backward) { return submitBFloat16Step(handle, p, data, { 0, 1, 2, 4 }, { 6, 7, 8 }); }
        return submitBFloat16Step(handle, p, data, { 0, 1, 2 }, { 4 });
    }
    return submitStep(handle, p, data);
}
}    //namespace vkdnn
vkdnnStatus_t vkdnnSdpaForwardEx(vkdnnHandle_t h, vkdnnSdpaShape s, const float* q, const float* k, const float* v, float* probs, float* y)
{
    return vkdnn::attentionStep(h, s, { { q, k, v, probs, y } }, false);
}
vkdnnStatus_t vkdnnSdpaBackwardEx(vkdnnHandle_t h, vkdnnSdpaShape s, const float* q, const float* k, const float* v, const float* probs, const float* dy, float* scratch, float* dq, float* dk, float* dv)
{
    return vkdnn::attentionStep(h, s, { { q, k, v, probs, dy, scratch, dq, dk, dv } }, true);
}
vkdnnStatus_t vkdnnSelectBlocksEx(vkdnnHandle_t h, int rows, int blocks, int k, const float* scores, int32_t* indices)
{
    if (rows <= 0 || blocks <= 0 || k <= 0 || k > blocks)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (rows > INT_MAX / blocks)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    return vkdnn::submitStep(h, { vkdnn::TrainingStep::blocks, uint32_t(rows), uint32_t(blocks), uint32_t(k) }, { { scores, indices }, { uint32_t(rows * blocks), uint32_t(rows * k) } });
}
vkdnnStatus_t vkdnnSelectBlocksBFloat16(vkdnnHandle_t h, int rows, int blocks, int k, const uint16_t* scores, int32_t* indices)
{
    if (rows <= 0 || blocks <= 0 || k <= 0 || k > blocks)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (rows > INT_MAX / blocks)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    return vkdnn::submitBFloat16Step(h, { vkdnn::TrainingStep::blocks, uint32_t(rows), uint32_t(blocks), uint32_t(k) }, { { scores, indices }, { uint32_t(rows * blocks), uint32_t(rows * k) } }, { 0 }, {});
}
vkdnnStatus_t vkdnnAddBroadcastBackwardEx(vkdnnHandle_t h, int batch, int channels, int width, int inner, const float* dy, float* dx, float* db)
{
    if (batch <= 0 || channels <= 0 || width <= 0 || inner <= 0 || !dy || !dx || !db)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (batch > INT_MAX / channels / width / inner)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t count = batch * channels * width * inner;
    return vkdnn::submitStep(h, { vkdnn::TrainingStep::addBroadcastGrad, uint32_t(batch), uint32_t(width), uint32_t(inner), uint32_t(channels) }, { { dy, dx, db }, { count, count, uint32_t(channels * inner) } });
}
vkdnnStatus_t vkdnnAddBroadcastBackwardBFloat16(vkdnnHandle_t h, int batch, int channels, int width, int inner, const uint16_t* dy, uint16_t* dx, uint16_t* db)
{
    if (batch <= 0 || channels <= 0 || width <= 0 || inner <= 0 || !dy || !dx || !db)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (batch > INT_MAX / channels / width / inner)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t count = batch * channels * width * inner;
    return vkdnn::submitDirectBf16Step(h, { vkdnn::TrainingStep::addBroadcastGrad, uint32_t(batch), uint32_t(width), uint32_t(inner), uint32_t(channels) }, { { dy, dx, db }, { count, count, uint32_t(channels * inner) } });
}
vkdnnStatus_t vkdnnReduceAxisEx(vkdnnHandle_t h, vkdnnReduceTensorOp_t op, int outer, int width, int inner, const float* x, float* y)
{
    if (outer <= 0 || width <= 0 || inner <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (op != VKDNN_REDUCE_TENSOR_ADD && op != VKDNN_REDUCE_TENSOR_MAX && op != VKDNN_REDUCE_TENSOR_AVG && op != VKDNN_REDUCE_TENSOR_NORM2)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (outer > INT_MAX / width / inner)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t rows = outer * inner;
    return vkdnn::submitStep(h, { static_cast<vkdnn::TrainingStep>(op), rows, uint32_t(width), uint32_t(inner) }, { { x, y }, { rows * width, rows } });
}
vkdnnStatus_t vkdnnReduceAxisBFloat16(vkdnnHandle_t h, vkdnnReduceTensorOp_t op, int outer, int width, int inner, const uint16_t* x, uint16_t* y)
{
    if (outer <= 0 || width <= 0 || inner <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (op != VKDNN_REDUCE_TENSOR_ADD && op != VKDNN_REDUCE_TENSOR_MAX && op != VKDNN_REDUCE_TENSOR_AVG && op != VKDNN_REDUCE_TENSOR_NORM2)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (outer > INT_MAX / width / inner)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t rows = outer * inner;
    return vkdnn::submitDirectBf16Step(h, { static_cast<vkdnn::TrainingStep>(op), rows, uint32_t(width), uint32_t(inner) }, { { x, y }, { rows * width, rows } });
}
vkdnnStatus_t vkdnnClipGradNormEx(vkdnnHandle_t h, size_t count, float* g, const float* norm, float limit)
{
    if (!count || limit < 0 || !std::isfinite(limit))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::clip, uint32_t(count) };
    p.scale = limit;
    return vkdnn::submitStep(h, p, { { g, norm }, { p.rows, 1 } });
}
vkdnnStatus_t vkdnnClipGradNormBFloat16(vkdnnHandle_t h, size_t count, uint16_t* g, const float* norm, float limit)
{
    if (!count || limit < 0 || !std::isfinite(limit))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::clip, uint32_t(count) };
    p.scale = limit;
    return vkdnn::submitDirectBf16Step(h, p, { { g, norm }, { p.rows, 1 } });
}
vkdnnStatus_t vkdnnAdamUpdateBFloat16(vkdnnHandle_t h, vkdnnTensorView g, vkdnnTensorView m, vkdnnTensorView v, vkdnnTensorView update, float b1, float b2, float eps, float step)
{
    const auto n = viewCount(g);
    const auto same = [&](vkdnnTensorView t)
    {
        return g.n == t.n && g.c == t.c && g.h == t.h && g.w == t.w;
    };
    if (!n || !same(m) || !same(v) || !same(update) || !(b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps > 0 && step >= 1 && std::isfinite(eps) && std::isfinite(step))) { return VKDNN_STATUS_BAD_PARAM; }
    vkdnn::StepParams p{ vkdnn::TrainingStep::adam, n };
    p.b1 = b1;
    p.b2 = b2;
    p.eps = eps;
    p.invFirst = float(1 / (1 - std::pow(double(b1), double(step))));
    p.invSecond = float(1 / (1 - std::pow(double(b2), double(step))));
    return vkdnn::submitDirectBf16Step(h, p, { { g.data, m.data, v.data, update.data }, { n, n, n, n } });
}

static vkdnnStatus_t adamWUpdate(vkdnnHandle_t h, size_t count, const void* g, float* w, float* m, float* v, float lr, float b1, float b2, float eps, float decay, uint64_t step, bool bf16)
{
    if (!count || !step || !(lr >= 0 && std::isfinite(lr) && b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps > 0 && std::isfinite(eps) && decay >= 0 && std::isfinite(decay)))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::adamW, uint32_t(count) };
    p.scale = lr;
    p.b1 = b1;
    p.b2 = b2;
    p.eps = eps;
    p.decay = decay;
    p.invFirst = float(1 / (1 - std::pow(double(b1), double(step))));
    p.invSecond = float(1 / (1 - std::pow(double(b2), double(step))));
    vkdnn::StepBuffers data{ { g, w, m, v }, { p.rows, p.rows, p.rows, p.rows } };
    if (bf16) { return vkdnn::submitBFloat16Step(h, p, data, { 0 }, {}); }
    return vkdnn::submitStep(h, p, data);
}
vkdnnStatus_t vkdnnAdamWUpdateEx(vkdnnHandle_t h, size_t count, const float* g, float* w, float* m, float* v, float lr, float b1, float b2, float eps, float decay, uint64_t step)
{ return adamWUpdate(h, count, g, w, m, v, lr, b1, b2, eps, decay, step, false); }
vkdnnStatus_t vkdnnAdamWUpdateBFloat16(vkdnnHandle_t h, size_t count, const uint16_t* g, float* w, float* m, float* v, float lr, float b1, float b2, float eps, float decay, uint64_t step)
{ return adamWUpdate(h, count, g, w, m, v, lr, b1, b2, eps, decay, step, true); }

namespace vkdnn
{
static vkdnnStatus_t gateStep(vkdnnHandle_t h, int tokens, int experts, int k, const void* x, const int32_t* ids, const void* dy, void* out, float beta, bool backward, bool bf16 = false)
{
    const auto submit = bf16 ? submitDirectBf16Step : submitStep;
    if (tokens <= 0 || experts <= 0 || k <= 0 || k > experts || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / experts)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t full = tokens * experts, slots = tokens * k;
    StepParams p{ backward ? TrainingStep::gateGrad : TrainingStep::gate, uint32_t(tokens), uint32_t(k), uint32_t(experts) };
    p.scale = beta;
    if (backward)
    {
        return submit(h, p, { { x, ids, dy, out }, { slots, slots, slots, full } });
    }
    return submit(h, p, { { x, ids, out }, { full, slots, slots } });
}
static vkdnnStatus_t combineStep(vkdnnHandle_t h, int tokens, int k, int width, StepBuffers data, float beta, bool backward, bool bf16 = false)
{
    const auto submit = bf16 ? submitDirectBf16Step : submitStep;
    if (tokens <= 0 || k <= 0 || width <= 0 || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / k / width)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    const uint32_t slots = tokens * k, features = tokens * width;
    data.count[0] = slots * width;
    data.count[1] = slots;
    data.count[2] = features;
    if (backward)
    {
        data.count[3] = data.count[0];
        data.count[4] = slots;
        if (data.address[5])
        {
            data.count[5] = features;
        }
    }
    else if (data.address[3])
    {
        data.count[3] = features;
    }
    StepParams p{ backward ? TrainingStep::expertGrad : TrainingStep::combine, uint32_t(tokens), uint32_t(k), uint32_t(width) };
    p.scale = beta;
    p.groupSize = uint32_t(!backward && data.address[3] != nullptr);
    return submit(h, p, data);
}
}    //namespace vkdnn
vkdnnStatus_t vkdnnMoeGateForwardEx(vkdnnHandle_t h, int tokens, int experts, int k, const float* x, const int32_t* ids, float* weights)
{
    return vkdnn::gateStep(h, tokens, experts, k, x, ids, nullptr, weights, 0, false);
}
vkdnnStatus_t vkdnnMoeGateForwardBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* x, const int32_t* ids, uint16_t* weights)
{
    return vkdnn::gateStep(h, tokens, experts, k, x, ids, nullptr, weights, 0, false, true);
}
vkdnnStatus_t vkdnnMoeGateBackwardEx(vkdnnHandle_t h, int tokens, int experts, int k, const float* weights, const int32_t* ids, const float* dy, float* dx, float beta)
{
    return vkdnn::gateStep(h, tokens, experts, k, weights, ids, dy, dx, beta, true);
}
vkdnnStatus_t vkdnnMoeGateBackwardBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* weights, const int32_t* ids, const uint16_t* dy, uint16_t* dx, float beta)
{
    return vkdnn::gateStep(h, tokens, experts, k, weights, ids, dy, dx, beta, true, true);
}
vkdnnStatus_t vkdnnMoeCombineForwardEx(vkdnnHandle_t h, int tokens, int k, int width, const float* x, const float* weights, const float* shared, float* y)
{
    return vkdnn::combineStep(h, tokens, k, width, { { x, weights, y, shared } }, 0, false);
}
vkdnnStatus_t vkdnnMoeCombineForwardBFloat16(vkdnnHandle_t h, int tokens, int k, int width, const uint16_t* x, const uint16_t* weights, const uint16_t* shared, uint16_t* y)
{
    return vkdnn::combineStep(h, tokens, k, width, { { x, weights, y, shared } }, 0, false, true);
}
vkdnnStatus_t vkdnnMoeCombineBackwardEx(vkdnnHandle_t h, int tokens, int k, int width, const float* x, const float* weights, const float* dy, float* dx, float* dw, float* ds, float beta)
{
    return vkdnn::combineStep(h, tokens, k, width, { { x, weights, dy, dx, dw, ds } }, beta, true);
}
vkdnnStatus_t vkdnnMoeCombineBackwardBFloat16(vkdnnHandle_t h, int tokens, int k, int width, const uint16_t* x, const uint16_t* weights, const uint16_t* dy, uint16_t* dx, uint16_t* dw, uint16_t* ds, float beta)
{
    return vkdnn::combineStep(h, tokens, k, width, { { x, weights, dy, dx, dw, ds } }, beta, true, true);
}
namespace vkdnn
{
static vkdnnStatus_t reorderExperts(vkdnnHandle_t h, int tokens, int k, int width, int divisor, const int32_t* map, const void* x, void* y, float beta, bool backward, bool bf16 = false)
{
    const auto submit = bf16 ? submitDirectBf16Step : submitStep;
    if (tokens <= 0 || k <= 0 || width <= 0 || (divisor != 1 && divisor != k) || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / k / width)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t slots = tokens * k, n = slots * width;
    StepParams p{ backward ? TrainingStep::dispatchGrad : TrainingStep::reorder, slots, uint32_t(k), uint32_t(width), uint32_t(divisor) };
    p.scale = beta;
    return submit(h, p, { { x, map, y }, { n / divisor, slots, backward ? n / k : n } });
}
static vkdnnStatus_t streamingAttention(vkdnnHandle_t h, const vkdnnSdpaOptions* options, StepBuffers data, bool backward, bool ranged = false, bool bf16 = false)
{
    if (!options)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    auto s = options->shape;
    if (s.batch <= 0 || s.heads <= 0 || s.kvHeads <= 0 || s.heads % s.kvHeads || s.queries <= 0 || s.keys <= 0 || s.depth <= 0 || s.causal < 0 || s.causal > 1 || !std::isfinite(s.scale) || !(options->dropout >= 0 && options->dropout < 1))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (s.batch > INT_MAX / s.heads / s.queries / s.depth || s.batch > INT_MAX / s.kvHeads / s.keys / s.depth || s.batch > INT_MAX / s.heads / s.queries / 3)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t rows = s.batch * s.heads * s.queries, q = rows * s.depth, kv = s.batch * s.kvHeads * s.keys * s.depth;
    uint32_t maskRows = 0;
    switch (options->mask)
    {
    case VKDNN_SDPA_MASK_NONE: break;
    case VKDNN_SDPA_MASK_K: maskRows = 1; break;
    case VKDNN_SDPA_MASK_QK: maskRows = s.queries; break;
    case VKDNN_SDPA_MASK_BQK: maskRows = s.batch * s.queries; break;
    case VKDNN_SDPA_MASK_BHQK: maskRows = rows; break;
    case VKDNN_SDPA_MASK_BK: maskRows = s.batch; break;
    default: return VKDNN_STATUS_BAD_PARAM;
    }
    if (ranged && (maskRows != 0 || !data.address[9]))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (!ranged && (maskRows == 0) != (data.address[9] == nullptr))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (maskRows > uint32_t(INT_MAX / s.keys))
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    data.count[0] = data.count[4] = q;
    data.count[1] = data.count[2] = kv;
    data.count[3] = rows * 3;
    data.count[9] = ranged ? uint32_t(s.batch * s.queries * 2) : maskRows * s.keys;
    if (backward)
    {
        data.count[5] = data.count[6] = q;
        data.count[7] = data.count[8] = kv;
    }
    StepParams p{ backward ? TrainingStep::streamDelta : TrainingStep::streamStats, rows, uint32_t(s.keys), uint32_t(s.depth), uint32_t(s.heads / s.kvHeads), uint32_t(s.queries), uint32_t(s.causal) };
    p.scale = s.scale;
    p.dropout = options->dropout;
    p.seedLow = uint32_t(options->seed);
    p.seedHigh = uint32_t(options->seed >> 32);
    p.mask = ranged ? intervalMask : uint32_t(options->mask);
    p.heads = s.heads;
    if (bf16)
    {
        const bool shortRows = s.keys <= 128 && s.depth <= 64 && s.depth % 4 == 0 && (rows <= 1024 || (s.depth <= 48 && rows <= 4096));
        const bool tiled = s.keys >= 32 && s.keys <= 256 && s.queries >= 32 && rows > 1024 && (s.depth == 64 || (s.depth % 8 == 0 && s.depth >= 32 && s.depth <= 80 && s.keys > 128));
        // Each shared K/V tile reduces all query heads serially.
        const bool grouped = p.groupSize > 1 && p.groupSize <= 12 && s.queries <= 1536 / p.groupSize
            && (!s.causal || s.queries <= 128 || s.depth < 64);
        const bool splitHeads = p.groupSize >= 4 && p.groupSize <= 12 && s.queries > 256 && s.queries <= 384
            && s.keys >= 64 && s.keys <= 256 && s.depth >= 32 && s.depth <= 64 && s.depth % 8 == 0;
        const bool gradient = (p.groupSize == 1 || grouped) && s.queries >= 16 && s.queries <= 256 && s.keys >= 16 && s.keys <= 256
            && s.depth >= 32 && s.depth <= 128 && s.depth % 8 == 0;
        if (h && isNvidiaVendor(h->vendorId) && !p.mask && !p.dropout && (backward ? (gradient || splitHeads) : (shortRows || tiled)))
        {
            RouteAttempt attempt;
            auto status = submitTrackedBf16Step(h, p, data, &attempt);
            if (status != VKDNN_STATUS_NOT_SUPPORTED || attempt.recorded) { return status; }
        }
        if (backward) { return submitBFloat16Step(h, p, data, { 0, 1, 2, 4, 5 }, { 6, 7, 8 }); }
        return submitBFloat16Step(h, p, data, { 0, 1, 2 }, { 4 });
    }
    return submitStep(h, p, data);
}
}    //namespace vkdnn
vkdnnStatus_t vkdnnMoePlanEx(vkdnnHandle_t h, int tokens, int experts, int k, const int32_t* ids, int32_t* offsets, int32_t* packed, int32_t* slots)
{
    if (tokens <= 0 || experts <= 0 || k <= 0 || k > experts)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / k || experts == INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t n = tokens * k, e = experts;
    return vkdnn::submitStep(h, { vkdnn::TrainingStep::planCount, n, e }, { { ids, offsets, packed, slots }, { n, e + 1, n, n } });
}
vkdnnStatus_t vkdnnMoeReorderEx(vkdnnHandle_t h, int t, int k, int width, int divisor, const int32_t* map, const float* x, float* y, float beta)
{
    return vkdnn::reorderExperts(h, t, k, width, divisor, map, x, y, beta, false);
}
vkdnnStatus_t vkdnnMoeReorderBFloat16(vkdnnHandle_t h, int t, int k, int width, int divisor, const int32_t* map, const uint16_t* x, uint16_t* y, float beta)
{
    return vkdnn::reorderExperts(h, t, k, width, divisor, map, x, y, beta, false, true);
}
vkdnnStatus_t vkdnnMoeDispatchBackwardEx(vkdnnHandle_t h, int t, int k, int width, const int32_t* map, const float* x, float* y, float beta)
{
    return vkdnn::reorderExperts(h, t, k, width, 1, map, x, y, beta, true);
}
vkdnnStatus_t vkdnnMoeDispatchBackwardBFloat16(vkdnnHandle_t h, int t, int k, int width, const int32_t* map, const uint16_t* x, uint16_t* y, float beta)
{
    return vkdnn::reorderExperts(h, t, k, width, 1, map, x, y, beta, true, true);
}
vkdnnStatus_t vkdnnMoeBalanceLossEx(vkdnnHandle_t h, int tokens, int experts, int k, const float* logits, const int32_t* offsets, float coefficient, float* scratch, float* loss, float* dx, float beta)
{
    if (tokens <= 0 || experts <= 0 || k <= 0 || k > experts || !std::isfinite(coefficient) || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / experts || experts == INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t t = tokens, e = experts;
    vkdnn::StepParams p{ vkdnn::TrainingStep::balance, t, e, uint32_t(k) };
    p.scale = beta;
    p.b1 = coefficient;
    return vkdnn::submitStep(h, p, { { logits, offsets, scratch, dx, loss }, { t * e, e + 1, t, t * e, 1 } });
}
vkdnnStatus_t vkdnnMoeBalanceLossBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* logits, const int32_t* offsets, float coefficient, float* scratch, float* loss, uint16_t* dx, float beta)
{
    if (tokens <= 0 || experts <= 0 || k <= 0 || k > experts || !std::isfinite(coefficient) || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (tokens > INT_MAX / experts || experts == INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t t = tokens, e = experts;
    vkdnn::StepParams p{ vkdnn::TrainingStep::balance, t, e, uint32_t(k) };
    p.scale = beta;
    p.b1 = coefficient;
    return vkdnn::submitDirectBf16Step(h, p, { { logits, offsets, scratch, dx, loss }, { t * e, e + 1, t, t * e, 1 } });
}
vkdnnStatus_t vkdnnUnscaleCheckEx(vkdnnHandle_t h, size_t count, float* g, float inverse, int32_t* flag)
{
    if (!count || !std::isfinite(inverse) || inverse <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::unscale, uint32_t(count) };
    p.scale = inverse;
    return vkdnn::submitStep(h, p, { { g, flag }, { p.rows, 1 } });
}
vkdnnStatus_t vkdnnUnscaleCheckBFloat16(vkdnnHandle_t h, size_t count, uint16_t* g, float inverse, int32_t* flag)
{
    if (!count || !std::isfinite(inverse) || inverse <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::unscale, uint32_t(count) };
    p.scale = inverse;
    return vkdnn::submitDirectBf16Step(h, p, { { g, flag }, { p.rows, 1 } });
}
vkdnnStatus_t vkdnnAccumulateGradEx(vkdnnHandle_t h, size_t count, const float* x, float* y, float alpha, float beta)
{
    if (!count || !std::isfinite(alpha) || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::accumulate, uint32_t(count) };
    p.scale = beta;
    p.b1 = alpha;
    return vkdnn::submitStep(h, p, { { x, y }, { p.rows, p.rows } });
}
vkdnnStatus_t vkdnnAccumulateGradBFloat16(vkdnnHandle_t h, size_t count, const uint16_t* x, uint16_t* y, float alpha, float beta)
{
    if (!count || !std::isfinite(alpha) || !std::isfinite(beta))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnn::StepParams p{ vkdnn::TrainingStep::accumulate, uint32_t(count) };
    p.scale = beta;
    p.b1 = alpha;
    return vkdnn::submitDirectBf16Step(h, p, { { x, y }, { p.rows, p.rows } });
}
vkdnnStatus_t vkdnnSdpaStreamingForwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const float* mask, float* stats, float* y)
{
    return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, nullptr, nullptr, nullptr, nullptr, mask } }, false);
}
vkdnnStatus_t vkdnnSdpaStreamingBackwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const float* mask, float* stats, const float* y, const float* dy, float* dq, float* dk, float* dv)
{
    return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, dy, dq, dk, dv, mask } }, true);
}

namespace vkdnn
{
static vkdnnStatus_t expertStep(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, StepBuffers data, bool backward, bool bf16 = false)
{
    if (rows <= 0 || experts <= 0 || inputs <= 0 || outputs <= 0 || (gated != 0 && gated != 1) || (!data.address[2] && experts != 1) || (!gated && (data.address[4] || data.address[5])))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (experts == INT_MAX || rows > INT_MAX / inputs || outputs > INT_MAX / rows / (1 + gated) || experts > INT_MAX / outputs / (1 + gated) / inputs)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t x = rows * inputs, w = experts * outputs * (1 + gated) * inputs, y = rows * outputs;
    data.count[0] = x;
    data.count[1] = w;
    data.count[2] = data.address[2] ? uint32_t(experts) + 1 : 0;
    data.count[3] = y;
    data.count[4] = gated ? 2 * y : 0;
    if (backward)
    {
        data.count[5] = data.count[4];
        data.count[6] = x;
        data.count[7] = w;
    }
    // The expert shader interprets groupSize, queries and causal as expert count, gate flag and dense flag.
    StepParams p{ backward ? TrainingStep::expertDX : TrainingStep::expertLinear, uint32_t(rows), uint32_t(outputs), uint32_t(inputs), uint32_t(experts), uint32_t(gated), uint32_t(!data.address[2]) };
    if (bf16)
    {
        const int alignment = h && isNvidiaVendor(h->vendorId) ? 32 : 64;
        if (!gated && data.address[2] && inputs % alignment == 0 && outputs % alignment == 0)
        {
            vkdnn::RouteAttempt attempt;
            auto result = submitTrackedBf16Step(h, p, data, &attempt);
            if (result != VKDNN_STATUS_NOT_SUPPORTED || attempt.recorded) { return result; }
        }
        if (backward) { return submitBFloat16Step(h, p, data, { 0, 1, 3 }, { 6 }); }
        return submitBFloat16Step(h, p, data, { 0, 1 }, { 3 });
    }
    return submitStep(h, p, data);
}
}    //namespace vkdnn
vkdnnStatus_t vkdnnSwiGLUForwardEx(vkdnnHandle_t h, int count, const float* pairs, float* output)
{
    if (count <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX / 2)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t n = count;
    return vkdnn::submitStep(h, { vkdnn::TrainingStep::swiglu, n }, { { pairs, output }, { 2 * n, n } });
}
vkdnnStatus_t vkdnnSwiGLUForwardBFloat16(vkdnnHandle_t h, int count, const uint16_t* pairs, uint16_t* output)
{
    if (count <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX / 2)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t n = count;
    return vkdnn::submitDirectBf16Step(h, { vkdnn::TrainingStep::swiglu, n }, { { pairs, output }, { 2 * n, n } });
}
vkdnnStatus_t vkdnnSwiGLUBackwardEx(vkdnnHandle_t h, int count, const float* pairs, const float* dy, float* dPairs)
{
    if (count <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX / 2)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t n = count;
    return vkdnn::submitStep(h, { vkdnn::TrainingStep::swigluGrad, n }, { { pairs, dy, dPairs }, { 2 * n, n, 2 * n } });
}
vkdnnStatus_t vkdnnSwiGLUBackwardBFloat16(vkdnnHandle_t h, int count, const uint16_t* pairs, const uint16_t* dy, uint16_t* dPairs)
{
    if (count <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (count > INT_MAX / 2)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    uint32_t n = count;
    return vkdnn::submitDirectBf16Step(h, { vkdnn::TrainingStep::swigluGrad, n }, { { pairs, dy, dPairs }, { 2 * n, n, 2 * n } });
}
vkdnnStatus_t vkdnnExpertLinearForwardEx(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const float* x, const float* weights, float* saved, float* y)
{ return vkdnn::expertStep(h, rows, experts, inputs, outputs, gated, { { x, weights, offsets, y, saved } }, false); }
vkdnnStatus_t vkdnnExpertLinearBackwardEx(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const float* x, const float* weights, const float* saved, const float* dy, float* scratch, float* dx, float* dw)
{ return vkdnn::expertStep(h, rows, experts, inputs, outputs, gated, { { x, weights, offsets, dy, saved, scratch, dx, dw } }, true); }
vkdnnStatus_t vkdnnSdpaRangeForwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const int32_t* bounds, uint32_t windowHint, float* stats, float* y)
{ return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, nullptr, nullptr, nullptr, nullptr, bounds }, {}, windowHint }, false, true); }
vkdnnStatus_t vkdnnSdpaRangeBackwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const int32_t* bounds, float* stats, const float* y, const float* dy, float* dq, float* dk, float* dv)
{ return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, dy, dq, dk, dv, bounds } }, true, true); }

vkdnnStatus_t vkdnnSdpaForwardBFloat16(vkdnnHandle_t h, vkdnnSdpaShape s, const uint16_t* q, const uint16_t* k, const uint16_t* v, float* probs, uint16_t* y)
{
    return vkdnn::attentionStep(h, s, { { q, k, v, probs, y } }, false, true);
}
vkdnnStatus_t vkdnnSdpaBackwardBFloat16(vkdnnHandle_t h, vkdnnSdpaShape s, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* probs, const uint16_t* dy, float* scratch, uint16_t* dq, uint16_t* dk, uint16_t* dv)
{
    return vkdnn::attentionStep(h, s, { { q, k, v, probs, dy, scratch, dq, dk, dv } }, true, true);
}
vkdnnStatus_t vkdnnSdpaStreamingForwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* mask, float* stats, uint16_t* y)
{
    return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, nullptr, nullptr, nullptr, nullptr, mask } }, false, false, true);
}
vkdnnStatus_t vkdnnSdpaStreamingBackwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* mask, float* stats, const uint16_t* y, const uint16_t* dy, uint16_t* dq, uint16_t* dk, uint16_t* dv)
{
    return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, dy, dq, dk, dv, mask } }, true, false, true);
}
vkdnnStatus_t vkdnnExpertLinearForwardBFloat16(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const uint16_t* x, const uint16_t* weights, float* saved, uint16_t* y)
{ return vkdnn::expertStep(h, rows, experts, inputs, outputs, gated, { { x, weights, offsets, y, saved } }, false, true); }
vkdnnStatus_t vkdnnExpertLinearBackwardBFloat16(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const uint16_t* x, const uint16_t* weights, const float* saved, const uint16_t* dy, float* scratch, uint16_t* dx, float* dw)
{ return vkdnn::expertStep(h, rows, experts, inputs, outputs, gated, { { x, weights, offsets, dy, saved, scratch, dx, dw } }, true, true); }
vkdnnStatus_t vkdnnSdpaRangeForwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* bounds, uint32_t windowHint, float* stats, uint16_t* y)
{ return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, nullptr, nullptr, nullptr, nullptr, bounds }, {}, windowHint }, false, true, true); }
vkdnnStatus_t vkdnnSdpaRangeBackwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* bounds, float* stats, const uint16_t* y, const uint16_t* dy, uint16_t* dq, uint16_t* dk, uint16_t* dv)
{ return vkdnn::streamingAttention(h, o, { { q, k, v, stats, y, dy, dq, dk, dv, bounds } }, true, true, true); }
