#include "../core/absmax_internal.h"
#include "../core/compute_internal.h"
#include "vkdnn/vkdnn.h"
#include <algorithm>
#include <new>

struct vkblasContext
{
    int device;
    vkblasPointerMode_t mode = VKBLAS_POINTER_MODE_HOST;
    vkdnnStream_t stream = nullptr;
};

namespace
{
vkblasStatus_t status(vkdnnError_t error)
{
    switch (error)
    {
    case vkdnnSuccess: return VKBLAS_STATUS_SUCCESS;
    case vkdnnErrorMemoryAllocation: return VKBLAS_STATUS_ALLOC_FAILED;
    case vkdnnErrorInvalidValue:
    case vkdnnErrorInvalidDevice: return VKBLAS_STATUS_INVALID_VALUE;
    case vkdnnErrorNoDevice: return VKBLAS_STATUS_NOT_INITIALIZED;
    case vkdnnErrorNotSupported: return VKBLAS_STATUS_NOT_SUPPORTED;
    default: return VKBLAS_STATUS_EXECUTION_FAILED;
    }
}
bool operation(vkblasOperation_t op) { return op == VKBLAS_OP_N || op == VKBLAS_OP_T || op == VKBLAS_OP_C; }
uint64_t extent(int rows, int columns, int ld, uint32_t elementBytes)
{
    return (uint64_t(columns - 1) * uint64_t(ld) + uint64_t(rows)) * elementBytes;
}
}    //namespace

vkblasStatus_t vkblasCreate(vkblasHandle_t* handle)
{
    if (!handle) { return VKBLAS_STATUS_INVALID_VALUE; }
    int device;
    auto result = vkGetDevice(&device);
    if (result != vkdnnSuccess) { return status(result); }
    result = vkDeviceSynchronize();
    if (result != vkdnnSuccess) { return status(result); }
    auto context = new (std::nothrow) vkblasContext{ device };
    if (!context) { return VKBLAS_STATUS_ALLOC_FAILED; }
    auto inherited = currentExecutionStream();
    if (inherited && validateStreamForDevice(inherited, device) == vkdnnSuccess)
    {
        context->stream = inherited;
    }
    *handle = context;
    return VKBLAS_STATUS_SUCCESS;
}

vkblasStatus_t vkblasDestroy(vkblasHandle_t handle)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    delete handle;
    return VKBLAS_STATUS_SUCCESS;
}

vkblasStatus_t vkblasSetStream(vkblasHandle_t handle, vkdnnStream_t stream)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    auto result = validateStreamForDevice(stream, handle->device);
    if (result != vkdnnSuccess) { return status(result); }
    handle->stream = stream;
    return VKBLAS_STATUS_SUCCESS;
}

vkblasStatus_t vkblasSetPointerMode(vkblasHandle_t handle, vkblasPointerMode_t mode)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    if (mode == VKBLAS_POINTER_MODE_DEVICE) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    if (mode != VKBLAS_POINTER_MODE_HOST) { return VKBLAS_STATUS_INVALID_VALUE; }
    handle->mode = mode;
    return VKBLAS_STATUS_SUCCESS;
}

vkblasStatus_t vkblasSscal(vkblasHandle_t handle, int n, const float* alpha, float* x, int incx)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    ScopedExecutionContext scope(handle->device, handle->stream);
    int device;
    auto result = vkGetDevice(&device);
    if (result != vkdnnSuccess) { return status(result); }
    if (device != handle->device) { return VKBLAS_STATUS_INVALID_VALUE; }
    if (n <= 0 || incx <= 0) { return VKBLAS_STATUS_SUCCESS; }
    GemmParams p{};
    result = runtimeHostScalar(alpha, p.alpha);
    if (result != vkdnnSuccess) { return status(result); }
    uint64_t elements = uint64_t(n - 1) * uint64_t(incx) + 1;
    if (elements > UINT32_MAX) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    // Reuse the GEMM registry, descriptors and dispatch without input buffers.
    p.transa = GEMM_OP_SCALE;
    p.transb = uint32_t(n);
    p.lda = uint32_t(incx);
    p.m = uint32_t(std::min(n, 65520));
    p.n = (uint32_t(n) + p.m - 1) / p.m;
    return status(runtimeGemm(device, nullptr, 0, nullptr, 0, x, size_t(elements * sizeof(float)), p));
}

static vkblasStatus_t reduceVector(vkblasHandle_t handle, int n, const float* x, int incx,
    const float* y, int incy, float* result, bool absolute)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    ScopedExecutionContext scope(handle->device, handle->stream);
    int device = -1;
    auto error = vkGetDevice(&device);
    if (error != vkdnnSuccess) { return status(error); }
    if (device != handle->device || !result) { return VKBLAS_STATUS_INVALID_VALUE; }
    if (n <= 0 || incx <= 0 || (!absolute && incy <= 0))
    {
        *result = 0;
        return VKBLAS_STATUS_SUCCESS;
    }
    uint64_t xElements = uint64_t(n - 1) * uint64_t(incx) + 1;
    uint64_t yElements = absolute ? 0 : uint64_t(n - 1) * uint64_t(incy) + 1;
    if (xElements > UINT32_MAX || yElements > UINT32_MAX) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    GemmParams params{};
    params.m = 1;
    params.n = 1;
    params.k = uint32_t(n);
    params.lda = uint32_t(incx);
    params.ldb = uint32_t(incy);
    params.transa = absolute ? GEMM_OP_ABS_SUM : GEMM_OP_DOT;
    return status(runtimeReduce(device, x, size_t(xElements * sizeof(float)), y, size_t(yElements * sizeof(float)), result, params));
}

vkblasStatus_t vkblasSasum(vkblasHandle_t handle, int n, const float* x, int incx, float* result)
{
    return reduceVector(handle, n, x, incx, nullptr, 1, result, true);
}

vkblasStatus_t vkblasSdot(vkblasHandle_t handle, int n, const float* x, int incx, const float* y, int incy, float* result)
{
    return reduceVector(handle, n, x, incx, y, incy, result, false);
}

vkblasStatus_t vkblasIsamax(vkblasHandle_t handle, int n, const float* x, int incx, int* result)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    ScopedExecutionContext scope(handle->device, handle->stream);
    return status(runtimeIsamax(handle->device, n, x, incx, result));
}

vkblasStatus_t vkblasSgemm(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const float* alpha, const float* A, int lda,
    const float* B, int ldb, const float* beta, float* C, int ldc)
{
    return vkblasSgemmStridedBatched(handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1);
}

static vkblasStatus_t gemmStrided(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const float* alpha, const void* A, int lda, long long strideA, const void* B, int ldb, long long strideB,
    const float* beta, void* C, int ldc, long long strideC, int batchCount, bool bf16, bool narrow = false)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    ScopedExecutionContext scope(handle->device, handle->stream);
    if (batchCount < 0) { return VKBLAS_STATUS_INVALID_VALUE; }
    if (strideA < 0 || strideB < 0 || strideC < 0) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    if (!operation(transa) || !operation(transb) || m < 0 || n < 0 || k < 0
        || lda < std::max(1, transa == VKBLAS_OP_N ? m : k)
        || ldb < std::max(1, transb == VKBLAS_OP_N ? k : n)
        || ldc < std::max(1, m)) { return VKBLAS_STATUS_INVALID_VALUE; }
    int device;
    auto result = vkGetDevice(&device);
    if (result != vkdnnSuccess) { return status(result); }
    if (device != handle->device) { return VKBLAS_STATUS_INVALID_VALUE; }
    if (!m || !n || !batchCount) { return VKBLAS_STATUS_SUCCESS; }
    GemmParams p{};
    result = runtimeHostScalar(beta, p.beta);
    if (result != vkdnnSuccess) { return status(result); }
    if (k)
    {
        result = runtimeHostScalar(alpha, p.alpha);
        if (result != vkdnnSuccess) { return status(result); }
    }
    p.m = m;
    p.n = n;
    p.k = k;
    p.lda = lda;
    p.ldb = ldb;
    p.ldc = ldc;
    p.transa = transa != VKBLAS_OP_N;
    p.transb = transb != VKBLAS_OP_N;
    const uint32_t inputBytes = bf16 ? 2 : 4;
    uint64_t aBytes = 0, bBytes = 0;
    if (k && p.alpha != 0)
    {
        aBytes = extent(transa == VKBLAS_OP_N ? m : k, transa == VKBLAS_OP_N ? k : m, lda, inputBytes);
        bBytes = extent(transb == VKBLAS_OP_N ? k : n, transb == VKBLAS_OP_N ? n : k, ldb, inputBytes);
    }
    else
    {
        p.k = 0;
    }
    const uint32_t outputBytes = narrow ? 2 : 4;
    uint64_t cBytes = extent(m, n, ldc, outputBytes);
    if (aBytes / inputBytes > UINT32_MAX || bBytes / inputBytes > UINT32_MAX || cBytes / outputBytes > UINT32_MAX) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    if (batchCount > 1)
    {
        if (uint64_t(strideC) < cBytes / outputBytes) { return VKBLAS_STATUS_NOT_SUPPORTED; }
        auto expand = [&](uint64_t& bytes, long long stride, uint32_t elementBytes)
        {
            if (!bytes) { return true; }
            if (uint64_t(stride) > (UINT32_MAX - bytes / elementBytes) / uint32_t(batchCount - 1)) { return false; }
            bytes += uint64_t(stride) * uint32_t(batchCount - 1) * elementBytes;
            return true;
        };
        if (!expand(aBytes, strideA, inputBytes) || !expand(bBytes, strideB, inputBytes) || !expand(cBytes, strideC, outputBytes)) { return VKBLAS_STATUS_NOT_SUPPORTED; }
        p.strideA = aBytes ? uint32_t(strideA) : 0;
        p.strideB = bBytes ? uint32_t(strideB) : 0;
        p.strideC = uint32_t(strideC);
    }
    if (bf16)
    {
        p.batches = uint32_t(batchCount);
        return status(runtimeBf16Gemm(device, A, size_t(aBytes), B, size_t(bBytes), C, size_t(cBytes), p, narrow));
    }
    if (batchCount == 1) { return status(runtimeGemm(device, A, size_t(aBytes), B, size_t(bBytes), C, size_t(cBytes), p)); }
    const auto strides = p;
    p.strideA = p.strideB = p.strideC = 0;
    return status(runtimeBatchedGemm(device, A, size_t(aBytes), B, size_t(bBytes), C, size_t(cBytes), p, strides.strideA, strides.strideB, strides.strideC, batchCount));
}

vkblasStatus_t vkblasSgemmStridedBatched(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const float* alpha, const float* A, int lda, long long strideA, const float* B, int ldb, long long strideB,
    const float* beta, float* C, int ldc, long long strideC, int batchCount)
{
    return gemmStrided(handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc, strideC, batchCount, false);
}

vkblasStatus_t vkblasGemmEx(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* A, vkdnnDataType_t Atype, int lda,
    const void* B, vkdnnDataType_t Btype, int ldb, const void* beta, void* C, vkdnnDataType_t Ctype, int ldc,
    vkblasComputeType_t computeType, vkblasGemmAlgo_t algo)
{
    return vkblasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, 0, B, Btype, ldb, 0,
        beta, C, Ctype, ldc, 0, 1, computeType, algo);
}

vkblasStatus_t vkblasGemmStridedBatchedEx(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* A, vkdnnDataType_t Atype, int lda, long long strideA,
    const void* B, vkdnnDataType_t Btype, int ldb, long long strideB, const void* beta, void* C, vkdnnDataType_t Ctype,
    int ldc, long long strideC, int batchCount, vkblasComputeType_t computeType, vkblasGemmAlgo_t algo)
{
    if (!handle) { return VKBLAS_STATUS_NOT_INITIALIZED; }
    if (computeType != VKBLAS_COMPUTE_32F || algo != VKBLAS_GEMM_DEFAULT || (Ctype != VKDNN_DATA_FLOAT && !(Ctype == VKDNN_DATA_BFLOAT16 && Atype == VKDNN_DATA_BFLOAT16))
        || Atype != Btype || (Atype != VKDNN_DATA_BFLOAT16 && Atype != VKDNN_DATA_FLOAT)) { return VKBLAS_STATUS_NOT_SUPPORTED; }
    return gemmStrided(handle, transa, transb, m, n, k, static_cast<const float*>(alpha), A, lda, strideA, B, ldb, strideB,
        static_cast<const float*>(beta), C, ldc, strideC, batchCount, Atype == VKDNN_DATA_BFLOAT16, Ctype == VKDNN_DATA_BFLOAT16);
}
