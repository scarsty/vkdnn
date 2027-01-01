#pragma once
#include "compute_internal.h"
#include "device_vendor.h"

namespace vkdnn
{
template <class Params>
bool isSpatialMean(const Params& p)
{
    return p.mode != VKDNN_POOLING_MAX && p.nan == VKDNN_NOT_PROPAGATE_NAN && !p.ph && !p.pw
        && p.kh == p.h && p.kw == p.w && p.alpha == 1 && p.beta == 0;
}

template <class... Pointers>
inline bool bf16PackedBuffers(uint32_t vendor, uint32_t count, Pointers... addresses)
{
    return isNvidiaVendor(vendor) && count % 4 == 0 && ((reinterpret_cast<uintptr_t>(addresses) | ...) % 8 == 0);
}

inline bool bf16LayerNormRows(uint32_t vendor, const RmsParams& p)
{
    return isNvidiaVendor(vendor) && p.width % 32 == 0 && p.width <= 2048;
}

inline bool bf16LinearTiles(uint32_t vendor, uint32_t rows, uint32_t cols, uint32_t depth)
{
    if (!isNvidiaVendor(vendor)) { return false; }
    const uint64_t elements = uint64_t(rows) * cols;
    const bool fullTiles = cols % 64 == 0 && elements >= 1024 * 1024 && depth >= 128 && depth <= 4096 && depth % 64 == 0;
    const bool compactTiles = (elements < 1024 * 1024 && (depth <= 1024 || (depth <= 2048 && elements >= 32768)))
        || (rows >= 128 && cols % 64 && depth >= 32 && depth <= 1024 && depth % 8 == 0);
    const bool splitTiles = depth > 2048 && depth <= 32768 && depth % 32 == 0 && cols % 8 == 0 && elements >= 32768 && elements <= 524288;
    const bool longProjection = (rows | cols) % 128 == 0 && depth > 4096 && depth <= 6144 && depth % 32 == 0
        && elements >= 96ull * 128 * 128 && elements < 128ull * 128 * 128;
    return fullTiles || compactTiles || splitTiles || longProjection;
}

template <class FilterEligibility>
ConvolutionDefaults bf16ConvolutionDefaults(uint32_t vendor, const ConvolutionParams& p, uint32_t filterCount, bool specialized, bool point, FilterEligibility filterAlgorithm)
{
    ConvolutionDefaults result;
    if (!isNvidiaVendor(vendor) || p.mode != VKDNN_CROSS_CORRELATION || p.dh != 1 || p.dw != 1) { return result; }
    if (specialized)
    {
        // Transform setup dominates short channel reductions and small images.
        const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
        const bool smallChannels = p.c <= 4 || p.k <= 32;
        const bool vectorPatches = sites % 4 == 0 && sites >= 4096 && p.c >= 32 && p.k >= 32
            && sites * (9ull * p.c + p.k) <= 28ull * 1024 * 1024;
        if (!vectorPatches && !smallChannels && !(sites <= 2048 && p.c <= 128))
        {
            result.forward = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
        }
        const bool packedFilter = sites >= 768 && p.c >= 64 && p.k >= 128
            && ((sites <= 2048 && (p.c <= 320 || p.k >= 384)) || (sites <= 4096 && p.k >= 192 && p.c <= 128));
        if (!(vectorPatches || smallChannels || packedFilter || (sites <= 2048 && p.c <= 64 && p.k <= 64)))
        {
            result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
        }
        const bool shortGradient = sites <= 2048 && p.c >= 16 && p.c <= 128 && p.k >= 16 && p.k <= 128;
        const bool foldGradient = p.c >= 8 && p.k >= 16 && p.oh * p.ow >= 32 && sites * p.c <= (16u * 1024 * 1024) / 9;
        if (!shortGradient && !foldGradient) { result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED; }
    }
    else if (point)
    {
        result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_0;
        if (filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP))
        {
            result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP;
        }
    }
    // Short grouped filters have few independent weights. Split long spatial reductions
    // across workgroups when the filter has too little parallelism for gather.
    else if (p.groups > 1 && uint64_t(p.n) * p.oh * p.ow >= 8192
        && ((p.kh == 1 && p.kw == 1 && filterCount <= 512)
            || (uint64_t(p.kh) * p.kw == 3 && filterCount <= 288))
        && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64))
    {
        result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64;
    }
    else if (p.groups > 1 && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH))
    {
        result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH;
    }
    else if (p.groups == 1 && p.sh == 2 && p.sw == 2
        && p.kh == p.kw && (p.kh == 1 || p.kh == 3))
    {
        result.forward = VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    }
    return result;
}

struct Bf16ForwardPlan
{
    bool spatialMean, reduction, activation;
};

inline Bf16ForwardPlan planBf16Forward(uint32_t vendor, const ComputeParams& p, const void* x, const void* y)
{
    const bool pool = p.op == COMPUTE_POOLING_FORWARD;
    const bool unit = p.alpha == 1 && p.beta == 0;
    const bool reduction = (pool && p.nan == VKDNN_NOT_PROPAGATE_NAN) || p.op == COMPUTE_SOFTMAX_FORWARD || p.op == COMPUTE_SOFTMAX_LOG_FORWARD;
    const bool activation = p.op == COMPUTE_ACTIVATION_FORWARD && p.mode != VKDNN_ACTIVATION_SIN_STEP && bf16PackedBuffers(vendor, p.count, x, y);
    return { pool && isSpatialMean(p), unit && reduction && isNvidiaVendor(vendor), unit && activation };
}

struct Bf16DescriptorPlan
{
    bool bias, spatialMean, softmaxGradient, reduction, tensor, pointProduct;
};

inline Bf16DescriptorPlan planBf16Descriptor(DeviceVendor vendor, const ConvolutionParams& q, const void* a, const void* b, const void* out, bool timing)
{
    Bf16DescriptorPlan plan{};
    const bool pool = q.op == CONV_OP_POOL;
    plan.spatialMean = pool && isSpatialMean(q);
    if (vendor == DeviceVendor::Nvidia && q.alpha == 1 && q.beta == 0)
    {
        const bool softmax = q.op == CONV_OP_SOFTMAX_BACKWARD;
        plan.bias = q.op == CONV_OP_BIAS && q.oh == 1 && q.ow == 1;
        plan.softmaxGradient = softmax && q.mode == VKDNN_SOFTMAX_MODE_INSTANCE && q.nan == VKDNN_SOFTMAX_ACCURATE
            && q.n && q.n % 2 == 0 && q.count / q.n <= 64
            && (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) % 4 == 0;
        plan.reduction = (pool && q.nan == VKDNN_NOT_PROPAGATE_NAN) || softmax;
    }
    if (!q.groups || q.alpha == 0) { return plan; }
    const bool point = q.kh == 1 && q.kw == 1 && !q.ph && !q.pw && q.sh == q.sw;
    const bool direct = q.op == CONV_OP_DIRECT && q.nan == CONV_ALGO_DIRECT;
    const bool dx = q.op == CONV_OP_DX;
    const bool filter = q.op == CONV_OP_FILTER;
    plan.pointProduct = point && q.groups == 1 && q.sh == 1 && (direct || (dx && (timing || q.nan == CONV_ALGO_DX_GATHER)));
    if (vendor != DeviceVendor::Nvidia || timing) { return plan; }
    const bool common = direct || (q.op == CONV_OP_DIRECT && q.nan == CONV_ALGO_FORWARD_LOCAL)
        || ((filter || dx) && q.nan == CONV_ALGO_GATHER);
    if (point && (q.sh == 1 || q.sh == 2))
    {
        plan.tensor = common || (dx && q.nan == CONV_ALGO_DX_GATHER)
            || (filter && (q.nan == CONV_ALGO_POINT_DW_SUBGROUP || q.nan == CONV_ALGO_POINT_BATCH_FILTER));
    }
    else
    {
        plan.tensor = common && q.fc && q.mode == VKDNN_CROSS_CORRELATION && (q.kh > 1 || q.kw > 1) && q.kh <= 11 && q.kw <= 11;
    }
    return plan;
}
}    //namespace vkdnn
