#pragma once

#include "../core/descriptor_routes_bf16.h"
#include "../core/training_internal.h"
#include <limits>

struct vkdnnLRNStruct
{
    unsigned width = 5;
    double alpha = 1e-4, beta = 0.75, k = 2.0;
};
struct vkdnnDropoutStruct
{
    bool initialized = false;
    int device = 0;
    float probability = 0;
    unsigned long long seed = 0;
    uint64_t next = 0;
};

namespace
{
using namespace vkdnn;
std::unordered_set<vkdnnLRNDescriptor_t> lrnDescriptors;
std::unordered_set<vkdnnDropoutDescriptor_t> dropoutDescriptors;

// BatchNorm statistics, parameters and dropout masks retain their original precision.
vkdnnError_t runTraining(vkdnnHandle_t handle, vkdnnDataType_t type, Params p, Argument (&args)[8], unsigned output)
{
    const bool dropout = p.op == DropoutForward || p.op == DropoutBackward;
    const float beta = dropout ? 0 : p.beta;
    if (type == VKDNN_DATA_BFLOAT16)
    {
        const bool batch = (p.op == BatchTrain && p.flags == 2u)
            || (p.op == BatchBackward && p.flags == 2u && p.alphaParam == 1 && p.betaParam == 0);
        if (batch && !p.activation && p.alpha == 1 && p.beta == 0 && p.inner >= 1024 && p.inner <= 16384
            && bf16PackedBuffers(handle->vendorId, p.spatial, args[0].address, args[1].address, args[output].address))
        {
            RouteAttempt attempt;
            auto status = run(handle->device, p, args, true, &attempt);
            if (!attempt.canFallback(status)) { return status; }
        }
        if (dropout && bf16PackedBuffers(handle->vendorId, p.count, args[0].address, args[1].address))
        {
            return run(handle->device, p, args, true);
        }
        for (unsigned i = 0; i <= output; ++i)
        {
            const auto start = reinterpret_cast<uintptr_t>(args[i].address);
            for (unsigned j = i + 1; j < 8; ++j)
            {
                if (!args[j].elements) { continue; }
                const auto other = reinterpret_cast<uintptr_t>(args[j].address);
                const size_t width = j <= output ? sizeof(uint16_t) : sizeof(float);
                if (dropout && j == output && start == other) { continue; }
                if (start < other + args[j].elements * width && other < start + p.count * sizeof(uint16_t)) { return vkdnnErrorNotSupported; }
            }
        }
    }
    return tensorCompute(handle, type, { args[0].address, p.count }, { args[1].address, output > 1 ? p.count : 0 },
        { args[2].address, output > 2 ? p.count : 0 }, const_cast<void*>(args[output].address), p.count, beta, dropout,
        [&](const void* first, const void* second, const void* third, void* result)
        {
            args[0].address = first;
            if (output > 1) { args[1].address = second; }
            if (output > 2) { args[2].address = third; }
            args[output].address = result;
            return run(handle->device, p, args);
        });
}

bool finiteFloat(double value)
{
    return std::isfinite(value) && std::abs(value) <= (std::numeric_limits<float>::max)();
}

vkdnnStatus_t trainingScalars(const void* alpha, const void* beta, float& a, float& b)
{
    auto s = runtimeHostScalar(static_cast<const float*>(alpha), a);
    if (s == vkdnnSuccess) { s = runtimeHostScalar(static_cast<const float*>(beta), b); }
    return mapStatus(s);
}

bool batchMode(vkdnnBatchNormMode_t mode)
{
    return mode == VKDNN_BATCHNORM_PER_ACTIVATION || mode == VKDNN_BATCHNORM_SPATIAL || mode == VKDNN_BATCHNORM_SPATIAL_PERSISTENT;
}

vkdnnTensorStruct batchShape(vkdnnTensorDescriptor_t x, vkdnnBatchNormMode_t mode)
{
    if (mode == VKDNN_BATCHNORM_PER_ACTIVATION) { return { 1, x->c, x->h, x->w, x->count / x->n }; }
    return { 1, x->c, 1, 1, x->c };
}

vkdnnStatus_t batchParams(Params& p, vkdnnBatchNormMode_t mode, vkdnnTensorDescriptor_t x,
    vkdnnTensorDescriptor_t y, vkdnnTensorDescriptor_t bn, double epsilon, const void* alpha, const void* beta)
{
    if (!batchMode(mode) || !tensor(x) || !tensor(y) || !equal(x, y) || !tensor(bn)
        || !finiteFloat(epsilon) || epsilon < VKDNN_BN_MIN_EPSILON) { return VKDNN_STATUS_BAD_PARAM; }
    auto shape = batchShape(x, mode);
    if (!equal(&shape, bn)) { return VKDNN_STATUS_BAD_PARAM; }
    p.count = x->count;
    p.channels = x->c;
    p.spatial = x->h * x->w;
    p.owners = shape.count;
    p.inner = p.count / p.owners;
    p.activation = mode == VKDNN_BATCHNORM_PER_ACTIVATION;
    p.epsilon = float(epsilon);
    return trainingScalars(alpha, beta, p.alpha, p.beta);
}

vkdnnStatus_t batchForward(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    vkdnnTensorDescriptor_t xd, const void* x, vkdnnTensorDescriptor_t yd, void* y, vkdnnTensorDescriptor_t bd,
    const void* scale, const void* bias, bool inference, double factor, const void* mean, const void* variance,
    double epsilon, void* savedMean, void* savedInv)
{
    return guarded(handle, [&]
        {
            if ((!mean != !variance) || (!savedMean != !savedInv) || (inference && !mean) || !(factor >= 0 && factor <= 1))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            Params p{};
            auto s = batchParams(p, mode, xd, yd, bd, epsilon, alpha, beta);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (!inference && mean && float(factor) != 0 && p.inner < 2) { return VKDNN_STATUS_NOT_SUPPORTED; }
            p.op = inference ? BatchInference : BatchTrain;
            p.factor = float(factor);
            if (mean) { p.flags |= 1; }
            if (savedMean) { p.flags |= 2; }
            const uint32_t running = mean ? p.owners : 0;
            const uint32_t saved = savedMean ? p.owners : 0;
            Argument args[8]{ { x, p.count }, { y, p.count }, { scale, p.owners }, { bias, p.owners },
                { mean, running }, { variance, running }, { savedMean, saved }, { savedInv, saved } };
            return mapStatus(runTraining(handle, xd->type, p, args, 1));
        });
}

vkdnnStatus_t groupParams(Params& p, vkdnnTensorView x, vkdnnTensorView y, int groups)
{
    p.count = viewCount(x);
    if (!p.count || groups < 1 || x.c % groups || x.n != y.n || x.c != y.c || x.h != y.h || x.w != y.w)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    p.channels = uint32_t(x.c);
    p.spatial = uint32_t(x.h) * uint32_t(x.w);
    p.owners = uint32_t(x.n) * uint32_t(groups);
    p.inner = p.count / p.owners;
    return VKDNN_STATUS_SUCCESS;
}

vkdnnStatus_t lrnParams(Params& p, vkdnnLRNDescriptor_t descriptor, vkdnnLRNMode_t mode,
    vkdnnTensorDescriptor_t xd, vkdnnTensorDescriptor_t yd, const void* alpha, const void* beta)
{
    if (!lrnDescriptors.count(descriptor) || mode != VKDNN_LRN_CROSS_CHANNEL_DIM1 || !tensor(xd) || !tensor(yd) || !equal(xd, yd))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    p.count = xd->count;
    p.channels = xd->c;
    p.spatial = xd->h * xd->w;
    p.inner = descriptor->width;
    p.epsilon = float(descriptor->k);
    p.lrnAlpha = float(descriptor->alpha / descriptor->width);
    p.lrnBeta = float(descriptor->beta);
    return trainingScalars(alpha, beta, p.alpha, p.beta);
}

uint32_t dropoutReserveWords(uint32_t count) { return (count - 1) / 4 + 2; }

vkdnnStatus_t dropoutRun(vkdnnHandle_t handle, vkdnnDropoutDescriptor_t descriptor, vkdnnTensorDescriptor_t xd, const void* x,
    vkdnnTensorDescriptor_t yd, void* y, void* reserve, size_t bytes, bool backward)
{
    return guarded(handle, [&]
        {
            if (!dropoutDescriptors.count(descriptor) || !descriptor->initialized || descriptor->device != handle->device
                || !tensor(xd) || !tensor(yd) || !equal(xd, yd) || bytes < size_t(dropoutReserveWords(xd->count)) * sizeof(uint32_t))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            Params p{};
            p.op = backward ? DropoutBackward : DropoutForward;
            p.count = xd->count;
            if (!backward)
            {
                if (descriptor->next > UINT64_MAX - p.count) { return VKDNN_STATUS_NOT_SUPPORTED; }
                p.flags = uint32_t(double(descriptor->probability) * 4294967296.0);
                p.factor = 1.0f / (1.0f - descriptor->probability);
                p.seedLow = uint32_t(descriptor->seed);
                p.seedHigh = uint32_t(descriptor->seed >> 32);
                p.activation = uint32_t(descriptor->next % 4);
                p.counterLow = uint32_t(descriptor->next / 4);
                p.counterHigh = uint32_t(descriptor->next >> 34);
            }
            Argument args[8]{ { x, p.count }, { y, p.count }, { reserve, dropoutReserveWords(p.count) } };
            auto s = runTraining(handle, xd->type, p, args, 1);
            if (!backward && s == vkdnnSuccess) { descriptor->next += p.count; }
            return mapStatus(s);
        });
}
}    //namespace

vkdnnStatus_t vkdnnDeriveBNTensorDescriptor(vkdnnTensorDescriptor_t derived, const vkdnnTensorDescriptor_t x, vkdnnBatchNormMode_t mode)
{
    return guarded([&]
        {
            if (!tensors.count(derived) || !tensor(x) || !batchMode(mode)) { return VKDNN_STATUS_BAD_PARAM; }
            *derived = batchShape(x, mode);
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnBatchNormalizationForwardTraining(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    const vkdnnTensorDescriptor_t xd, const void* x, const vkdnnTensorDescriptor_t yd, void* y, const vkdnnTensorDescriptor_t bd,
    const void* scale, const void* bias, double factor, void* mean, void* variance, double epsilon, void* savedMean, void* savedInv)
{
    return batchForward(handle, mode, alpha, beta, xd, x, yd, y, bd, scale, bias, false, factor, mean, variance, epsilon, savedMean, savedInv);
}

vkdnnStatus_t vkdnnBatchNormalizationForwardInference(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    const vkdnnTensorDescriptor_t xd, const void* x, const vkdnnTensorDescriptor_t yd, void* y, const vkdnnTensorDescriptor_t bd,
    const void* scale, const void* bias, const void* mean, const void* variance, double epsilon)
{
    return batchForward(handle, mode, alpha, beta, xd, x, yd, y, bd, scale, bias, true, 0, mean, variance, epsilon, nullptr, nullptr);
}

vkdnnStatus_t vkdnnBatchNormalizationBackward(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    const void* alphaParam, const void* betaParam, const vkdnnTensorDescriptor_t xd, const void* x, const vkdnnTensorDescriptor_t dyd,
    const void* dy, const vkdnnTensorDescriptor_t dxd, void* dx, const vkdnnTensorDescriptor_t bd, const void* scale, void* dscale,
    void* dbias, double epsilon, const void* mean, const void* inv)
{
    return guarded(handle, [&]
        {
            if (!tensor(dxd) || !tensor(xd) || !equal(xd, dxd) || (!mean != !inv)) { return VKDNN_STATUS_BAD_PARAM; }
            Params p{};
            auto s = batchParams(p, mode, xd, dyd, bd, epsilon, alpha, beta);
            if (s == VKDNN_STATUS_SUCCESS) { s = trainingScalars(alphaParam, betaParam, p.alphaParam, p.betaParam); }
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            p.op = BatchBackward;
            if (mean) { p.flags |= 2; }
            const uint32_t saved = mean ? p.owners : 0;
            Argument args[8]{ { x, p.count }, { dy, p.count }, { dx, p.count }, { scale, p.owners },
                { dscale, p.owners }, { dbias, p.owners }, { mean, saved }, { inv, saved } };
            return mapStatus(runTraining(handle, xd->type, p, args, 2));
        });
}

static vkdnnStatus_t groupNormForward(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, float epsilon, const float* scale, const float* bias, float* mean, float* inv, bool bf16)
{
    return guarded(handle, [&]
        {
            if (!std::isfinite(epsilon) || epsilon < 0) { return VKDNN_STATUS_BAD_PARAM; }
            Params p{};
            auto s = groupParams(p, x, y, groups);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            p.op = GroupForward;
            p.epsilon = epsilon;
            const Argument args[8]{ { x.data, p.count }, { y.data, p.count }, { scale, p.channels }, { bias, p.channels }, { mean, p.owners }, { inv, p.owners } };
            return mapStatus(run(handle->device, p, args, bf16));
        });
}
vkdnnStatus_t vkdnnGroupNormForwardEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, float epsilon, const float* scale, const float* bias, float* mean, float* inv)
{
    return groupNormForward(handle, x, y, groups, epsilon, scale, bias, mean, inv, false);
}
vkdnnStatus_t vkdnnGroupNormForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, float epsilon, const float* scale, const float* bias, float* mean, float* inv)
{
    return groupNormForward(handle, x, y, groups, epsilon, scale, bias, mean, inv, true);
}

static vkdnnStatus_t groupNormBackward(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, const float* scale, const float* mean, const float* inv, float* dscale, float* dbias, bool bf16)
{
    return guarded(handle, [&]
        {
            Params p{};
            auto s = groupParams(p, x, y, groups);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            const uint32_t stats = p.owners;
            p.owners += p.channels;
            p.op = GroupBackward;
            const Argument args[8]{ { x.data, p.count }, { y.gradient, p.count }, { x.gradient, p.count }, { scale, p.channels },
                { dscale, p.channels }, { dbias, p.channels }, { mean, stats }, { inv, stats } };
            return mapStatus(run(handle->device, p, args, bf16));
        });
}
vkdnnStatus_t vkdnnGroupNormBackwardEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, const float* scale, const float* mean, const float* inv, float* dscale, float* dbias)
{
    return groupNormBackward(handle, x, y, groups, scale, mean, inv, dscale, dbias, false);
}
vkdnnStatus_t vkdnnGroupNormBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y,
    int groups, const float* scale, const float* mean, const float* inv, float* dscale, float* dbias)
{
    return groupNormBackward(handle, x, y, groups, scale, mean, inv, dscale, dbias, true);
}

vkdnnStatus_t vkdnnCreateLRNDescriptor(vkdnnLRNDescriptor_t* desc)
{
    return guarded([&]
        {
            return create(desc, lrnDescriptors);
        });
}

vkdnnStatus_t vkdnnDestroyLRNDescriptor(vkdnnLRNDescriptor_t desc)
{
    return guarded([&]
        {
            return destroy(desc, lrnDescriptors);
        });
}

vkdnnStatus_t vkdnnSetLRNDescriptor(vkdnnLRNDescriptor_t desc, unsigned width, double alpha, double beta, double k)
{
    return guarded([&]
        {
            if (!lrnDescriptors.count(desc) || width < VKDNN_LRN_MIN_N || width > VKDNN_LRN_MAX_N
                || !finiteFloat(alpha) || !finiteFloat(beta) || !finiteFloat(k) || beta < VKDNN_LRN_MIN_BETA || k < VKDNN_LRN_MIN_K)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            *desc = { width, alpha, beta, k };
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnGetLRNDescriptor(vkdnnLRNDescriptor_t desc, unsigned* width, double* alpha, double* beta, double* k)
{
    return guarded([&]
        {
            if (!lrnDescriptors.count(desc) || !width || !alpha || !beta || !k) { return VKDNN_STATUS_BAD_PARAM; }
            *width = desc->width;
            *alpha = desc->alpha;
            *beta = desc->beta;
            *k = desc->k;
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnLRNCrossChannelForward(vkdnnHandle_t handle, vkdnnLRNDescriptor_t desc, vkdnnLRNMode_t mode,
    const void* alpha, const vkdnnTensorDescriptor_t xd, const void* x, const void* beta, const vkdnnTensorDescriptor_t yd, void* y)
{
    return guarded(handle, [&]
        {
            Params p{};
            auto s = lrnParams(p, desc, mode, xd, yd, alpha, beta);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            p.op = LrnForward;
            Argument args[8]{ { x, p.count }, { y, p.count } };
            return mapStatus(runTraining(handle, xd->type, p, args, 1));
        });
}

vkdnnStatus_t vkdnnLRNCrossChannelBackward(vkdnnHandle_t handle, vkdnnLRNDescriptor_t desc, vkdnnLRNMode_t mode,
    const void* alpha, const vkdnnTensorDescriptor_t yd, const void* y, const vkdnnTensorDescriptor_t dyd, const void* dy,
    const vkdnnTensorDescriptor_t xd, const void* x, const void* beta, const vkdnnTensorDescriptor_t dxd, void* dx)
{
    return guarded(handle, [&]
        {
            if (!tensor(dxd) || !tensor(dyd) || !tensor(xd) || !equal(xd, dxd) || !equal(xd, dyd)) { return VKDNN_STATUS_BAD_PARAM; }
            Params p{};
            auto s = lrnParams(p, desc, mode, xd, yd, alpha, beta);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            p.op = LrnBackward;
            Argument args[8]{ { x, p.count }, { y, p.count }, { dy, p.count }, { dx, p.count } };
            return mapStatus(runTraining(handle, xd->type, p, args, 3));
        });
}

vkdnnStatus_t vkdnnCreateDropoutDescriptor(vkdnnDropoutDescriptor_t* desc)
{
    return guarded([&]
        {
            return create(desc, dropoutDescriptors);
        });
}

vkdnnStatus_t vkdnnDestroyDropoutDescriptor(vkdnnDropoutDescriptor_t desc)
{
    return guarded([&]
        {
            return destroy(desc, dropoutDescriptors);
        });
}

vkdnnStatus_t vkdnnDropoutGetStatesSize(vkdnnHandle_t handle, size_t* bytes)
{
    return guarded(handle, [&]
        {
            if (!bytes) { return VKDNN_STATUS_BAD_PARAM; }
            *bytes = 0;
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnDropoutGetReserveSpaceSize(vkdnnTensorDescriptor_t xd, size_t* bytes)
{
    return guarded([&]
        {
            if (!tensor(xd) || !bytes) { return VKDNN_STATUS_BAD_PARAM; }
            *bytes = size_t(dropoutReserveWords(xd->count)) * sizeof(uint32_t);
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnSetDropoutDescriptor(vkdnnDropoutDescriptor_t desc, vkdnnHandle_t handle, float probability,
    void* states, size_t stateBytes, unsigned long long seed)
{
    return guarded(handle, [&]
        {
            if (!dropoutDescriptors.count(desc) || !(probability >= 0 && probability < 1)) { return VKDNN_STATUS_BAD_PARAM; }
            if (states || stateBytes) { return VKDNN_STATUS_NOT_SUPPORTED; }
            *desc = { true, handle->device, probability, seed, 0 };
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnGetDropoutDescriptor(vkdnnDropoutDescriptor_t desc, vkdnnHandle_t handle, float* probability,
    void** states, unsigned long long* seed)
{
    return guarded(handle, [&]
        {
            if (!dropoutDescriptors.count(desc) || !desc->initialized || desc->device != handle->device || !probability || !states || !seed)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            *probability = desc->probability;
            *states = nullptr;
            *seed = desc->seed;
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnDropoutForward(vkdnnHandle_t handle, const vkdnnDropoutDescriptor_t desc,
    const vkdnnTensorDescriptor_t xd, const void* x, const vkdnnTensorDescriptor_t yd, void* y, void* reserve, size_t bytes)
{
    return dropoutRun(handle, desc, xd, x, yd, y, reserve, bytes, false);
}

vkdnnStatus_t vkdnnDropoutBackward(vkdnnHandle_t handle, const vkdnnDropoutDescriptor_t desc,
    const vkdnnTensorDescriptor_t dyd, const void* dy, const vkdnnTensorDescriptor_t dxd, void* dx, void* reserve, size_t bytes)
{
    return dropoutRun(handle, desc, dyd, dy, dxd, dx, reserve, bytes, true);
}
