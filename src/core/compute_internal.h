#pragma once
#include "../ops/shader_constants.h"
#include "vkdnn/vkdnn.h"
#include <cstdint>
#include <utility>
#include <vector>

namespace vkdnn
{
// A descriptor may try a different implementation only before its first GPU command.
struct RouteAttempt
{
    bool recorded = false;
    template <class Execute>
    vkdnnError_t run(const uint64_t& serial, Execute&& execute)
    {
        const auto before = serial;
        const auto status = execute();
        recorded = serial != before;
        return status;
    }
    bool canFallback(vkdnnError_t status) const
    {
        return !recorded && status == vkdnnErrorNotSupported;
    }
};
}    //namespace vkdnn
struct ComputeParams
{
    uint32_t op, count, n, c, h, w, oh, ow;
    uint32_t kh, kw, ph, pw, sh, sw, mode, nan;
    float alpha, beta;
    uint32_t xOffset, yOffset;
    uint32_t outputC;
    float activationCoef;
};

vkdnnError_t runtimeCompute(int device, const void* x, size_t xBytes, void* y, size_t yBytes, ComputeParams params, bool allowExactInPlace = false, bool bf16Storage = false);
vkdnnStatus_t vkdnnActivationForwardInPlace(vkdnnHandle_t handle, vkdnnActivationDescriptor_t a, const void* alpha,
    vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t yd, void* y);

struct ActivationBackwardParams
{
    uint32_t count, mode, nan, xOffset, yOffset, dyOffset, dxOffset;
    float alpha, beta;
    float epsilon, correction1, correction2;
    float activationCoef;
};
vkdnnError_t runtimeActivationBackward(int device, const void* x, const void* y, const void* dy,
    void* dx, size_t bytes, ActivationBackwardParams params, bool packed = false);

struct RmsParams
{
    uint32_t rows, width, mode, offset[4];
    float epsilon;
};
struct RmsBackwardDxParams
{
    uint32_t width, offset[5];
};
namespace vkdnn
{
constexpr int maxConcatInputs = 32;
}
namespace vkdnn
{
struct CtcParams
{
    uint32_t steps, batch, classes, capacity, blank, zeroInfinity, backward, offsets[6];
};
vkdnnError_t runtimeCtc(int device, const void* const* addresses, const size_t* elements, CtcParams params);
}    //namespace vkdnn
enum class SpatialOperation : uint32_t
{
    BlurPoolForward = SPATIAL_BLUR_POOL_FORWARD,
    BlurPoolBackward = SPATIAL_BLUR_POOL_BACKWARD,
    ApsForward = SPATIAL_APS_FORWARD,
    ApsBackward = SPATIAL_APS_BACKWARD,
    SpatialNormalize = SPATIAL_SPATIAL_NORMALIZE,
    RopeForward = SPATIAL_ROPE_FORWARD,
    RopeBackward = SPATIAL_ROPE_BACKWARD,
    PrependTokenForward = SPATIAL_PREPEND_TOKEN_FORWARD,
    PrependTokenBackward = SPATIAL_PREPEND_TOKEN_BACKWARD,
    FirstTokenForward = SPATIAL_FIRST_TOKEN_FORWARD,
    FirstTokenBackward = SPATIAL_FIRST_TOKEN_BACKWARD,
    BilinearForward = SPATIAL_BILINEAR_FORWARD,
    BilinearBackward = SPATIAL_BILINEAR_BACKWARD,
    RelativeFourierForward = SPATIAL_RELATIVE_FOURIER_FORWARD,
    RelativeFourierBackward = SPATIAL_RELATIVE_FOURIER_BACKWARD,
    MaskedLossForward = SPATIAL_MASKED_LOSS_FORWARD,
    MaskedLossBackward = SPATIAL_MASKED_LOSS_BACKWARD,
    OverlapFusionForward = SPATIAL_OVERLAP_FUSION_FORWARD,
    OverlapFusionBackward = SPATIAL_OVERLAP_FUSION_BACKWARD,
    ZeroInvalid = SPATIAL_ZERO_INVALID,
    SpatialNeighborsForward = SPATIAL_SPATIAL_NEIGHBORS_FORWARD,
    WindowMergeForward = SPATIAL_WINDOW_MERGE_FORWARD,
    WindowMergeBackward = SPATIAL_WINDOW_MERGE_BACKWARD,
    ConcatForward = SPATIAL_CONCAT_FORWARD,
    ConcatBackward = SPATIAL_CONCAT_BACKWARD,
    ReflectPadForward = SPATIAL_REFLECT_PAD_FORWARD,
    ReflectPadBackward = SPATIAL_REFLECT_PAD_BACKWARD,
    SpatialMerge = SPATIAL_SPATIAL_MERGE,
    L1LossMean = SPATIAL_L1_LOSS_MEAN,
    IndexedCrossEntropyForward = SPATIAL_INDEXED_CROSS_ENTROPY_FORWARD,
    IndexedCrossEntropyBackward = SPATIAL_INDEXED_CROSS_ENTROPY_BACKWARD,
    LinearForward = SPATIAL_LINEAR_FORWARD,
    ConcatMany = SPATIAL_CONCAT_MANY,
    PReluForward = SPATIAL_PRELU_FORWARD,
    PReluBackwardData = SPATIAL_PRELU_BACKWARD_DATA,
    PReluBackwardSlope = SPATIAL_PRELU_BACKWARD_SLOPE,
    WarpForward = SPATIAL_WARP_FORWARD,
    WarpBackwardData = SPATIAL_WARP_BACKWARD_DATA,
    WarpBackwardFlow = SPATIAL_WARP_BACKWARD_FLOW,
    WindowMask = SPATIAL_WINDOW_MASK,
    WarpBackward = SPATIAL_WARP_BACKWARD,
};

constexpr uint32_t spatialValue(SpatialOperation op)
{
    return static_cast<uint32_t>(op);
}

struct SpatialParams
{
    uint32_t op, count, w, h, c, n, position, interleaved, offset[4];
    float beta, betaCls, epsilon;
};
vkdnnError_t runtimeSpatial(int device, const void* const* addresses, const size_t* elements, SpatialParams params, bool bf16 = false);
vkdnnError_t runtimeRms(int device, RmsParams params, const void* x, const void* scale, const void* inverse, const void* dy, void* output, void* auxiliary, bool backward, bool layer = false, const void* extra = nullptr, bool stats = false, bool bf16 = false, vkdnn::RouteAttempt* attempt = nullptr);
struct GemmParams
{
    uint32_t m, n, k, lda, ldb, ldc, transa, transb;
    uint32_t aOffset, bOffset, cOffset;
    float alpha, beta;
    uint32_t strideA = 0, strideB = 0, strideC = 0, batches = 0;
};
vkdnnError_t runtimeBf16Linear(int device, const uint16_t* weight, const uint16_t* input, float* output, const float* bias, GemmParams params, vkdnn::RouteAttempt& attempt);
vkdnnError_t runtimeBf16Gemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes,
    void* c, size_t cBytes, GemmParams params, bool narrow);
vkdnnError_t runtimeHostScalar(const float* pointer, float& value);
vkdnnError_t runtimeReduce(int device, const void* x, size_t xBytes, const void* y, size_t yBytes,
    float* result, GemmParams params);
vkdnnError_t runtimeGemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes,
    void* c, size_t cBytes, GemmParams params);
vkdnnError_t runtimeBatchedGemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes, void* c, size_t cBytes, GemmParams params, uint32_t strideA, uint32_t strideB, uint32_t strideC, int batches);

namespace vkdnn
{
inline bool groupImageGeometry(uint32_t n, uint32_t c, uint32_t k, uint32_t h, uint32_t w, uint32_t groups, bool allowFused = true)
{
    if (groups < 2 || groups > 16 || !n || n > 64 || c > 2048 || k > 2048 || c % groups || k % groups || c / groups < 16 || k / groups < 16 || h < 16 || w < 16 || h > 2048 || w > 2048) { return false; }
    // The fused transform only stores padded filter tiles. The device checks grid and scratch limits separately.
    if (allowFused && c / groups <= 128 && k / groups <= 128)
    {
        return true;
    }
    // Limit the three transformed matrices for either image direction.
    const uint64_t tiles = uint64_t(n) * ((h + 3) / 4) * ((w + 3) / 4);
    const uint64_t pitch = (tiles + 63) / 64 * 64;
    const uint64_t a = ((c / groups + 63) / 64) * 64, b = ((k / groups + 63) / 64) * 64;
    return (pitch * (a + b) + a * b) * groups * 36 * sizeof(float) <= 256ull * 1024 * 1024;
}
// Restrict transformed grouped filters to long reductions and bound scratch
// for the 36 components, including padded transform tiles.
inline bool groupTransform(uint32_t n, uint32_t c, uint32_t k, uint32_t h, uint32_t w, uint32_t groups)
{
    if (groups < 2 || groups > 16 || c > 2048 || k > 2048 || c % groups || k % groups || c / groups < 32 || k / groups < 32 || !n || n > 64 || h < 16 || w < 16 || h > 2048 || w > 2048 || uint64_t(n) * h * w < 2048) { return false; }
    const uint64_t tiles = uint64_t(n) * ((h + 3) / 4) * ((w + 3) / 4);
    const auto parts = (tiles + 767) / 768;
    const auto padded = ((tiles + parts * 32 - 1) / (parts * 32)) * parts * 32;
    return (padded * (c + k) + parts * (c / groups) * k) * 36 * sizeof(float) <= 256ull * 1024 * 1024;
}
}    //namespace vkdnn
enum class ConvolutionOperation : uint32_t
{
    Forward = CONV_OP_DIRECT,
    BackwardData = CONV_OP_DX,
    BackwardFilter = CONV_OP_FILTER,
    Bias = CONV_OP_BIAS
};

namespace vkdnn
{
struct ConvolutionDefaults
{
    vkdnnConvolutionFwdAlgo_t forward = VKDNN_CONVOLUTION_FWD_ALGO_DIRECT;
    vkdnnConvolutionBwdDataAlgo_t data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER;
    vkdnnConvolutionBwdFilterAlgo_t filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER;
};
ConvolutionDefaults convolutionDefaults(vkdnnHandle_t handle, vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t filter,
    vkdnnConvolutionDescriptor_t convolution, vkdnnTensorDescriptor_t y);
}    //namespace vkdnn

struct ConvolutionParams
{
    uint32_t count, c, h, w, k, fc, kh, kw, oh, ow;
    uint32_t ph, pw, sh, sw, dh, dw, groups, mode;
    uint32_t aOffset, bOffset, cOffset;
    float alpha, beta;
    uint32_t op, n, nan;
    float gamma, delta;
};
namespace vkdnn
{
inline bool phaseWinogradGeometry(const ConvolutionParams& p)
{
    return p.c >= 1 && p.c <= 3 && p.fc == p.c && p.groups == 1 && p.mode == VKDNN_CROSS_CORRELATION
        && p.kh == 5 && p.kw == 5 && p.ph == 2 && p.pw == 2 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.oh % 8 == 0 && p.ow % 16 == 0 && p.h == 2ull * p.oh && p.w == 2ull * p.ow;
}
}    //namespace vkdnn
vkdnnError_t runtimeTensorConvBf16(int device, const void* a, size_t aBytes, const void* b, size_t bBytes, void* out, size_t outBytes, ConvolutionParams p, vkdnn::RouteAttempt& attempt);
vkdnnError_t runtimeBf16Reduction(int device, const void* x, const void* dy, void* out, const void* saved, ConvolutionParams params, bool backward, vkdnn::RouteAttempt& attempt);
vkdnnError_t runtimeBf16SpatialMean(int device, const void* x, const void* dy, void* out, const void* saved, uint32_t count, uint32_t plane, bool backward, vkdnn::RouteAttempt& attempt);
vkdnnError_t runtimeBf16SoftmaxGradient(int device, const void* y, const void* dy, void* dx, ConvolutionParams params, vkdnn::RouteAttempt& attempt);
vkdnnError_t runtimeCheckPointPanel(int device, const ConvolutionParams&);
vkdnnError_t runtimeConvolution(int device, const void* x, size_t xBytes, const void* w, size_t wBytes,
    void* y, size_t yBytes, ConvolutionParams params, const void* extra = nullptr, size_t extraBytes = 0,
    std::vector<std::pair<uint32_t, double>>* timings = nullptr, bool fastFind = false, bool bestOnly = false, bool forwardTuning = true);

struct ScopedExecutionContext
{
    int previousDevice = 0;
    vkdnnStream_t previousStream = nullptr;
    bool active = false;
    ScopedExecutionContext(int device, vkdnnStream_t stream);
    ~ScopedExecutionContext();
};
vkdnnStream_t currentExecutionStream();
vkdnnError_t validateStreamForDevice(vkdnnStream_t stream, int device);

namespace vkdnn
{
struct DeviceScratch
{
    void* data = nullptr;
    size_t capacity = 0;
    DeviceScratch() = default;
    DeviceScratch(const DeviceScratch&) = delete;
    DeviceScratch& operator=(const DeviceScratch&) = delete;
    ~DeviceScratch() { release(); }

    vkdnnError_t release()
    {
        if (!data) { return vkdnnSuccess; }
        auto status = vkFree(data);
        if (status == vkdnnSuccess)
        {
            data = nullptr;
            capacity = 0;
        }
        return status;
    }
    vkdnnError_t reserve(size_t bytes)
    {
        if (capacity >= bytes) { return vkdnnSuccess; }
        auto status = release();
        if (status != vkdnnSuccess) { return status; }
        status = vkMalloc(&data, bytes);
        if (status == vkdnnSuccess) { capacity = bytes; }
        return status;
    }
};
}    //namespace vkdnn
vkdnnError_t validateTensorBuffer(int device, const void* ptr, size_t bytes, size_t alignment);
