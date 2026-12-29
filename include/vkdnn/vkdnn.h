#ifndef VKDNN_VKDNN_H
#define VKDNN_VKDNN_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(VKDNN_BUILDING_LIBRARY)
#define VKDNN_API __declspec(dllexport)
#elif defined(VKDNN_STATIC)
#define VKDNN_API
#elif defined(_WIN32)
#define VKDNN_API __declspec(dllimport)
#else
#define VKDNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C"
{
#endif

/* Prefixes follow API ownership: vk for runtime, vkdnn for DNN, vkblas for BLAS.
 * Runtime signatures follow CUDA Runtime; numeric error values are not ABI compatible. */
typedef enum vkdnnError
{
    vkdnnSuccess = 0,
    vkdnnErrorInvalidValue = 1,
    vkdnnErrorMemoryAllocation = 2,
    vkdnnErrorInitializationError = 3,
    vkdnnErrorInvalidDevice = 4,
    vkdnnErrorInvalidMemcpyDirection = 5,
    vkdnnErrorNoDevice = 6,
    vkdnnErrorNotSupported = 7,
    vkdnnErrorDeviceLost = 8,
    vkdnnErrorNotImplemented = 9,
    vkdnnErrorNotReady = 10,
    vkdnnErrorUnknown = 11
} vkdnnError_t;

typedef enum vkdnnMemcpyKind
{
    vkdnnMemcpyHostToHost = 0,
    vkdnnMemcpyHostToDevice = 1,
    vkdnnMemcpyDeviceToHost = 2,
    vkdnnMemcpyDeviceToDevice = 3,
    vkdnnMemcpyDefault = 4
} vkdnnMemcpyKind;

typedef enum vkdnnDeviceType_t
{
    VKDNN_DEVICE_TYPE_OTHER = 0,
    VKDNN_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VKDNN_DEVICE_TYPE_DISCRETE_GPU = 2,
    VKDNN_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VKDNN_DEVICE_TYPE_CPU = 4
} vkdnnDeviceType_t;

/* Vulkan-specific properties are retained rather than inventing CUDA hardware limits. */
typedef struct vkdnnDeviceProp
{
    char name[256];
    uint32_t vendorId;
    uint32_t deviceId;
    vkdnnDeviceType_t deviceType;
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint64_t totalGlobalMem;
    uint64_t maxStorageBufferRange;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t maxComputeWorkGroupCount[3];
} vkdnnDeviceProp;

VKDNN_API const char* vkGetErrorString(vkdnnError_t error);
/* Queries include software Vulkan 1.2 compute devices and preserve outputs on error. */
VKDNN_API vkdnnError_t vkGetDeviceCount(int* count);
VKDNN_API vkdnnError_t vkGetDeviceProperties(struct vkdnnDeviceProp* prop, int device);
/* Returns an eight-byte adapter LUID when the driver supplies one. */
VKDNN_API vkdnnError_t vkGetDeviceLuid(void* luid, int device);
/* Current device is thread-local, initially zero. Contexts are created lazily and
 * shared across threads. Calls are internally serialized. */
VKDNN_API vkdnnError_t vkSetDevice(int device);
VKDNN_API vkdnnError_t vkGetDevice(int* device);
VKDNN_API vkdnnError_t vkDeviceSynchronize(void);
/* Vulkan extension, not a CUDA API. Per-device and shared across threads.
 * Default is asynchronous. Mode changes wait for outstanding work. Asynchronous
 * compute uses a bounded queue and may wait for resource reuse. Copies, free,
 * reset and host scalar reductions remain completion boundaries. */
typedef enum vkdnnExecutionMode
{
    vkdnnExecutionSynchronous = 0,
    vkdnnExecutionAsynchronous = 1
} vkdnnExecutionMode;
VKDNN_API vkdnnError_t vkSetExecutionMode(enum vkdnnExecutionMode mode);
#ifdef VKDNN_WINDOW_TIMING
/* Diagnostic-only exports. One window per current device; caller must exclude
 * other threads. Begin drains prior work. End submits one tail marker, waits,
 * and returns GPU microseconds from first dispatch entry to queue tail.
 * Empty/nested windows are invalid. Reset destroys the context-owned query pool.
 * A failed End must not be retried: reset the device before further timing. */
VKDNN_API vkdnnError_t vkDiagnosticWindowBegin(void);
VKDNN_API vkdnnError_t vkDiagnosticWindowEnd(double* microseconds);
#endif
/* Frees all allocations on the current device. Caller must coordinate other
 * threads; all old pointers become invalid. Reset before unloading the library. */
VKDNN_API vkdnnError_t vkDeviceReset(void);
/* Device pointers reserve inaccessible host virtual addresses, not host memory.
 * Byte pointer arithmetic is supported; CPU dereferencing is forbidden.
 * Zero-sized malloc succeeds with NULL; free(NULL) succeeds. Free needs the base
 * pointer, and operates on its owning device without changing the current device. */
VKDNN_API vkdnnError_t vkMalloc(void** devPtr, size_t size);
VKDNN_API vkdnnError_t vkFree(void* devPtr);
/* Copies are synchronous. Default infers direction from registered allocations.
 * Explicit directions must match pointers. Device-to-device copies across devices
 * are unsupported; overlapping ranges are invalid. Zero count is a no-op.
 * Failed validation preserves destination; runtime failures may partially write. */
VKDNN_API vkdnnError_t vkMemcpy(void* dst, const void* src, size_t count, enum vkdnnMemcpyKind kind);
/* Synchronous same-device D2D pitched copy. Offsets, pitches and width must be
 * multiples of four. Overlapping bounding ranges are rejected. */
VKDNN_API vkdnnError_t vkMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum vkdnnMemcpyKind kind);
typedef struct vkdnnStream* vkdnnStream_t;
VKDNN_API vkdnnError_t vkStreamCreate(vkdnnStream_t* stream);
VKDNN_API vkdnnError_t vkStreamDestroy(vkdnnStream_t stream);
VKDNN_API vkdnnError_t vkStreamSynchronize(vkdnnStream_t stream);
VKDNN_API vkdnnError_t vkStreamQuery(vkdnnStream_t stream);
VKDNN_API vkdnnError_t vkSetCurrentStream(vkdnnStream_t stream);
/* NULL selects the current stream. Aligned uploads stage the host data before
 * returning and may queue the device copy. Synchronize the producer stream
 * before using the destination on another stream. Downloads, host copies and
 * unaligned uploads complete before return. */
VKDNN_API vkdnnError_t vkMemcpyAsync(void* dst, const void* src, size_t count, enum vkdnnMemcpyKind kind, vkdnnStream_t stream);
/* Same alignment/range restrictions as Memcpy2D. An explicit stream or NULL (current stream)
 * is supported. Ordered with compute; free/reset/synchronous copies wait for it.
 * In synchronous execution mode the call completes before returning. */
VKDNN_API vkdnnError_t vkMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum vkdnnMemcpyKind kind, vkdnnStream_t stream);
VKDNN_API vkdnnError_t vkMemset(void* devPtr, int value, size_t count);

typedef struct vkblasContext* vkblasHandle_t;
typedef enum vkblasStatus_t
{
    VKBLAS_STATUS_SUCCESS = 0,
    VKBLAS_STATUS_NOT_INITIALIZED = 1,
    VKBLAS_STATUS_ALLOC_FAILED = 2,
    VKBLAS_STATUS_INVALID_VALUE = 3,
    VKBLAS_STATUS_EXECUTION_FAILED = 4,
    VKBLAS_STATUS_INTERNAL_ERROR = 5,
    VKBLAS_STATUS_NOT_SUPPORTED = 6
} vkblasStatus_t;
typedef enum vkblasOperation_t
{
    VKBLAS_OP_N = 0,
    VKBLAS_OP_T = 1,
    VKBLAS_OP_C = 2
} vkblasOperation_t;
typedef enum vkblasPointerMode_t
{
    VKBLAS_POINTER_MODE_HOST = 0,
    VKBLAS_POINTER_MODE_DEVICE = 1
} vkblasPointerMode_t;
/* cuBLAS-style column-major matrices; scalar pointer mode defaults to HOST.
 * FP32 Vulkan GEMM; completion follows vkSetExecutionMode (asynchronous by default).
 * Real OP_C is OP_T. Leading dimensions include padding.
 * DEVICE pointer mode returns NOT_SUPPORTED and leaves HOST mode unchanged.
 * Handles bind the current device. Caller serializes handle access/destruction.
 * Matrices must be runtime allocations (aligned offsets allowed); overlapping
 * input/output ranges are NOT_SUPPORTED. A/B are unused for alpha=0 or k=0;
 * beta=0 does not read C. m=0 or n=0 needs no pointers (dimensions still checked).
 * k=0 does not read alpha. Nonempty C must always be valid, even for beta=1.
 * Destroyed handles must not be reused. */
VKDNN_API vkblasStatus_t vkblasCreate(vkblasHandle_t* handle);
VKDNN_API vkblasStatus_t vkblasDestroy(vkblasHandle_t handle);
VKDNN_API vkblasStatus_t vkblasSetStream(vkblasHandle_t handle, vkdnnStream_t stream);
VKDNN_API vkblasStatus_t vkblasSetPointerMode(vkblasHandle_t handle, vkblasPointerMode_t mode);
/* In-place FP32 scaling: x[i*incx] *= *alpha (0 <= i < n).
 * Completion follows vkSetExecutionMode.
 * n<=0 or incx<=0 is a successful no-op without accessing alpha/x, after
 * handle/current-device validation. Otherwise alpha is HOST and x must be an
 * aligned runtime allocation/view spanning (n-1)*incx+1 floats on that device.
 * Gaps are preserved; multiplication reads x even when alpha is zero. */
VKDNN_API vkblasStatus_t vkblasSscal(vkblasHandle_t handle, int n, const float* alpha, float* x, int incx);
/* Synchronous FP32 GPU reductions with a HOST result pointer, matching CUDA 13.2
 * cuBLAS signatures. n<=0 or nonpositive increments write zero without reading
 * inputs. Positive increments and aligned runtime views are supported. Only the
 * final scalar is copied to HOST; inputs are never reduced on the CPU. */
VKDNN_API vkblasStatus_t vkblasSasum(vkblasHandle_t handle, int n, const float* x, int incx, float* result);
VKDNN_API vkblasStatus_t vkblasSdot(vkblasHandle_t handle, int n, const float* x, int incx, const float* y, int incy, float* result);
VKDNN_API vkblasStatus_t vkblasSgemm(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const float* alpha, const float* A, int lda,
    const float* B, int ldb, const float* beta, float* C, int ldc);
/* Strides are nonnegative element counts. Zero input stride broadcasts a matrix.
 * Output slices must be disjoint; allocation ranges spanning each batch are
 * checked before dispatch. Negative strides are not supported. */
VKDNN_API vkblasStatus_t vkblasSgemmStridedBatched(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const float* alpha, const float* A, int lda, long long strideA,
    const float* B, int ldb, long long strideB, const float* beta, float* C, int ldc, long long strideC, int batchCount);

typedef struct vkdnnDnnContext* vkdnnHandle_t;
typedef struct vkdnnTensorStruct* vkdnnTensorDescriptor_t;
typedef struct vkdnnFilterStruct* vkdnnFilterDescriptor_t;
typedef struct vkdnnConvolutionStruct* vkdnnConvolutionDescriptor_t;
typedef struct vkdnnActivationStruct* vkdnnActivationDescriptor_t;
typedef struct vkdnnPoolingStruct* vkdnnPoolingDescriptor_t;
typedef struct vkdnnOpTensorStruct* vkdnnOpTensorDescriptor_t;
typedef enum vkdnnOpTensorOp_t
{
    VKDNN_OP_TENSOR_ADD = 0,
    VKDNN_OP_TENSOR_MUL = 1
} vkdnnOpTensorOp_t;
typedef enum vkdnnStatus_t
{
    VKDNN_STATUS_SUCCESS = 0,
    VKDNN_STATUS_NOT_INITIALIZED = 1,
    VKDNN_STATUS_ALLOC_FAILED = 2,
    VKDNN_STATUS_BAD_PARAM = 3,
    VKDNN_STATUS_INTERNAL_ERROR = 4,
    VKDNN_STATUS_EXECUTION_FAILED = 5,
    VKDNN_STATUS_NOT_SUPPORTED = 6
} vkdnnStatus_t;
typedef enum vkdnnDataType_t
{
    VKDNN_DATA_FLOAT = 0,
    VKDNN_DATA_DOUBLE = 1,
    VKDNN_DATA_HALF = 2,
    VKDNN_DATA_BFLOAT16 = 3
} vkdnnDataType_t;
typedef enum vkblasComputeType_t
{
    VKBLAS_COMPUTE_32F = 0
} vkblasComputeType_t;
typedef enum vkblasGemmAlgo_t
{
    VKBLAS_GEMM_DEFAULT = 0
} vkblasGemmAlgo_t;
/* Same column-major and HOST scalar semantics as SGEMM. Supports BF16 A/B
 * with BF16 or FP32 C and FP32 computation, or FP32 throughout. BF16 views use
 * two-byte alignment. Only COMPUTE_32F and GEMM_DEFAULT are supported. */
VKDNN_API vkblasStatus_t vkblasGemmEx(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* A, vkdnnDataType_t Atype, int lda,
    const void* B, vkdnnDataType_t Btype, int ldb, const void* beta, void* C, vkdnnDataType_t Ctype, int ldc,
    vkblasComputeType_t computeType, vkblasGemmAlgo_t algo);
VKDNN_API vkblasStatus_t vkblasGemmStridedBatchedEx(vkblasHandle_t handle, vkblasOperation_t transa, vkblasOperation_t transb,
    int m, int n, int k, const void* alpha, const void* A, vkdnnDataType_t Atype, int lda, long long strideA,
    const void* B, vkdnnDataType_t Btype, int ldb, long long strideB, const void* beta, void* C, vkdnnDataType_t Ctype,
    int ldc, long long strideC, int batchCount, vkblasComputeType_t computeType, vkblasGemmAlgo_t algo);
typedef enum vkdnnTensorFormat_t
{
    VKDNN_TENSOR_NCHW = 0,
    VKDNN_TENSOR_NHWC = 1
} vkdnnTensorFormat_t;
typedef enum vkdnnConvolutionMode_t
{
    VKDNN_CONVOLUTION = 0,
    VKDNN_CROSS_CORRELATION = 1
} vkdnnConvolutionMode_t;
typedef enum vkdnnNanPropagation_t
{
    VKDNN_NOT_PROPAGATE_NAN = 0,
    VKDNN_PROPAGATE_NAN = 1
} vkdnnNanPropagation_t;
typedef enum vkdnnActivationMode_t
{
    VKDNN_ACTIVATION_SIGMOID = 0,
    VKDNN_ACTIVATION_RELU = 1,
    VKDNN_ACTIVATION_TANH = 2,
    VKDNN_ACTIVATION_CLIPPED_RELU = 3,
    VKDNN_ACTIVATION_ELU = 4,
    VKDNN_ACTIVATION_IDENTITY = 5,
    VKDNN_ACTIVATION_GELU_TANH = 6,
    VKDNN_ACTIVATION_LEAKY_RELU = 7,
    VKDNN_ACTIVATION_SELU = 8,
    VKDNN_ACTIVATION_SIN = 9,
    VKDNN_ACTIVATION_COS = 10,
    VKDNN_ACTIVATION_SIN_PLUS = 11,
    VKDNN_ACTIVATION_SIN_STEP = 12,
    VKDNN_ACTIVATION_ZIGZAG = 13,
    VKDNN_ACTIVATION_ABS = 14,
    VKDNN_ACTIVATION_SOFTPLUS = 15,
    VKDNN_ACTIVATION_SILU = 16,
    VKDNN_ACTIVATION_HARDSWISH = 17,
    VKDNN_ACTIVATION_HARDSIGMOID = 18,
    VKDNN_ACTIVATION_GELU_ERF = 19
} vkdnnActivationMode_t;
typedef enum vkdnnPoolingMode_t
{
    VKDNN_POOLING_MAX = 0,
    VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING = 1,
    VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING = 2,
    VKDNN_POOLING_MAX_DETERMINISTIC = 3
} vkdnnPoolingMode_t;
typedef enum vkdnnSoftmaxAlgorithm_t
{
    VKDNN_SOFTMAX_FAST = 0,
    VKDNN_SOFTMAX_ACCURATE = 1,
    VKDNN_SOFTMAX_LOG = 2
} vkdnnSoftmaxAlgorithm_t;
typedef enum vkdnnSoftmaxMode_t
{
    VKDNN_SOFTMAX_MODE_INSTANCE = 0,
    VKDNN_SOFTMAX_MODE_CHANNEL = 1
} vkdnnSoftmaxMode_t;
/* Initial algorithm subset, not a promise of implemented algorithms. */
typedef enum vkdnnConvolutionFwdAlgo_t
{
    VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM = 0,
    VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM = 1,
    VKDNN_CONVOLUTION_FWD_ALGO_GEMM = 2,
    VKDNN_CONVOLUTION_FWD_ALGO_DIRECT = 3,
    VKDNN_CONVOLUTION_FWD_ALGO_FFT = 4,
    VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING = 5,
    VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD = 6,
    VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED = 7,
    VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL = 8,
    VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH = 9
} vkdnnConvolutionFwdAlgo_t;
typedef enum vkdnnConvolutionBwdDataAlgo_t
{
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_0 = 0,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_1 = 1,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT = 2,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING = 3,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER = 4,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3 = 5,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3 = 6,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD = 7,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED = 8,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL = 9,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH = 10
} vkdnnConvolutionBwdDataAlgo_t;
typedef enum vkdnnConvolutionBwdFilterAlgo_t
{
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0 = 0,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1 = 1,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT = 2,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING = 3,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3 = 4,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED = 5,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD = 6,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER = 7,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8 = 8,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32 = 9,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64 = 10,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3 = 11,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32 = 12,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32 = 13,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 = 14,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32 = 15,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8 = 16,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64 = 17,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32 = 18,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64 = 19,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP = 20,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH = 21
} vkdnnConvolutionBwdFilterAlgo_t;

/* Implemented: handle/tensor/filter/convolution/ReLU/sigmoid/tanh/pooling descriptors and their forward calls,
 * AddTensor broadcasting, ACCURATE/LOG softmax, activation/pooling and convolution dx/dw/db backward.
 * Contiguous NCHW, matching FP32 or BF16 data with FP32 computation.
 * SetTensor, OpTensor ADD/MUL and FAST/ACCURATE/LOG softmax backward are implemented. */
VKDNN_API vkdnnStatus_t vkdnnCreate(vkdnnHandle_t* handle);
VKDNN_API vkdnnStatus_t vkdnnDestroy(vkdnnHandle_t handle);
VKDNN_API vkdnnStatus_t vkdnnSetStream(vkdnnHandle_t handle, vkdnnStream_t stream);
VKDNN_API vkdnnStatus_t vkdnnSetConvolutionFindFast(vkdnnHandle_t handle, int enabled);
/* Set to 0 to execute requested convolution algorithms without timing internal
 * implementations (reusing already-measured routes for the same geometry when
 * available, otherwise using baseline implementation 0). The default is 1.
 * Explicit Find calls still time candidates and record their winning routes. */
VKDNN_API vkdnnStatus_t vkdnnSetConvolutionForwardTuning(vkdnnHandle_t handle, int enabled);
VKDNN_API vkdnnStatus_t vkdnnCreateTensorDescriptor(vkdnnTensorDescriptor_t* tensorDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyTensorDescriptor(vkdnnTensorDescriptor_t tensorDesc);
VKDNN_API vkdnnStatus_t vkdnnSetTensor4dDescriptor(vkdnnTensorDescriptor_t tensorDesc,
    vkdnnTensorFormat_t format, vkdnnDataType_t dataType, int n, int c, int h, int w);
VKDNN_API vkdnnStatus_t vkdnnCreateFilterDescriptor(vkdnnFilterDescriptor_t* filterDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyFilterDescriptor(vkdnnFilterDescriptor_t filterDesc);
VKDNN_API vkdnnStatus_t vkdnnSetFilter4dDescriptor(vkdnnFilterDescriptor_t filterDesc,
    vkdnnDataType_t dataType, vkdnnTensorFormat_t format, int k, int c, int h, int w);
VKDNN_API vkdnnStatus_t vkdnnCreateConvolutionDescriptor(vkdnnConvolutionDescriptor_t* convDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyConvolutionDescriptor(vkdnnConvolutionDescriptor_t convDesc);
VKDNN_API vkdnnStatus_t vkdnnSetConvolution2dDescriptor(vkdnnConvolutionDescriptor_t convDesc,
    int pad_h, int pad_w, int u, int v, int dilation_h, int dilation_w,
    vkdnnConvolutionMode_t mode, vkdnnDataType_t computeType);
VKDNN_API vkdnnStatus_t vkdnnSetConvolutionGroupCount(vkdnnConvolutionDescriptor_t convDesc, int groupCount);
VKDNN_API vkdnnStatus_t vkdnnGetConvolution2dForwardOutputDim(vkdnnConvolutionDescriptor_t convDesc,
    vkdnnTensorDescriptor_t inputTensorDesc, vkdnnFilterDescriptor_t filterDesc, int* n, int* c, int* h, int* w);
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionForwardWorkspaceSize(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, vkdnnFilterDescriptor_t wDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnTensorDescriptor_t yDesc, vkdnnConvolutionFwdAlgo_t algo, size_t* sizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnConvolutionForward(vkdnnHandle_t handle, const void* alpha,
    vkdnnTensorDescriptor_t xDesc, const void* x, vkdnnFilterDescriptor_t wDesc, const void* w,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnConvolutionFwdAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes, const void* beta, vkdnnTensorDescriptor_t yDesc, void* y);
/* Backward: FP32 or BF16 contiguous NCHW, host float alpha/beta; out=alpha*gradient+beta*out.
 * ALGO_0 is the local gather baseline (zero workspace; optional workspace arguments ignored).
 * alpha=0 ignores input addresses; beta=0 never reads old output. Inputs may alias each other,
 * but accessed input/output ranges must not overlap. Bias descriptor must be [1,K,1,1]. */
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionBackwardDataWorkspaceSize(vkdnnHandle_t handle,
    vkdnnFilterDescriptor_t wDesc, vkdnnTensorDescriptor_t dyDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnTensorDescriptor_t dxDesc, vkdnnConvolutionBwdDataAlgo_t algo, size_t* sizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnConvolutionBackwardData(vkdnnHandle_t handle, const void* alpha,
    vkdnnFilterDescriptor_t wDesc, const void* w, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnConvolutionBwdDataAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes, const void* beta, vkdnnTensorDescriptor_t dxDesc, void* dx);
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionBackwardFilterWorkspaceSize(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, vkdnnTensorDescriptor_t dyDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnFilterDescriptor_t dwDesc, vkdnnConvolutionBwdFilterAlgo_t algo, size_t* sizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnConvolutionBackwardFilter(vkdnnHandle_t handle, const void* alpha,
    vkdnnTensorDescriptor_t xDesc, const void* x, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnConvolutionBwdFilterAlgo_t algo,
    void* workSpace, size_t workSpaceSizeInBytes, const void* beta, vkdnnFilterDescriptor_t dwDesc, void* dw);
VKDNN_API vkdnnStatus_t vkdnnConvolutionBackwardBias(vkdnnHandle_t handle, const void* alpha,
    vkdnnTensorDescriptor_t dyDesc, const void* dy, const void* beta, vkdnnTensorDescriptor_t dbDesc, void* db);
/* C=alpha*A+beta*C; each A dimension equals C or 1. Host float scalars.
 * alpha=0 skips A access/validation; beta=0 skips old C reads. Actual A/C overlap is rejected.
 * Registered, element-aligned device ranges only; errors leave C unchanged. */
VKDNN_API vkdnnStatus_t vkdnnAddTensor(vkdnnHandle_t handle, const void* alpha,
    vkdnnTensorDescriptor_t aDesc, const void* A, const void* beta, vkdnnTensorDescriptor_t cDesc, void* C);
VKDNN_API vkdnnStatus_t vkdnnSetTensor(vkdnnHandle_t handle, vkdnnTensorDescriptor_t yDesc, void* y, const void* valuePtr);
VKDNN_API vkdnnStatus_t vkdnnCreateOpTensorDescriptor(vkdnnOpTensorDescriptor_t* opTensorDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc);
VKDNN_API vkdnnStatus_t vkdnnSetOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc,
    vkdnnOpTensorOp_t opTensorOp, vkdnnDataType_t opTensorCompType, vkdnnNanPropagation_t opTensorNanOpt);
VKDNN_API vkdnnStatus_t vkdnnGetOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc,
    vkdnnOpTensorOp_t* opTensorOp, vkdnnDataType_t* opTensorCompType, vkdnnNanPropagation_t* opTensorNanOpt);
/* FP32 or BF16 NCHW. A matches C, B broadcasts per axis. Accessed inputs must not overlap C.
 * C=op(alpha1*A,alpha2*B)+beta*C. Host scalars; zero scales skip input access. */
VKDNN_API vkdnnStatus_t vkdnnOpTensor(vkdnnHandle_t handle, vkdnnOpTensorDescriptor_t opTensorDesc,
    const void* alpha1, vkdnnTensorDescriptor_t aDesc, const void* A,
    const void* alpha2, vkdnnTensorDescriptor_t bDesc, const void* B,
    const void* beta, vkdnnTensorDescriptor_t cDesc, void* C);
VKDNN_API vkdnnStatus_t vkdnnCreateActivationDescriptor(vkdnnActivationDescriptor_t* activationDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyActivationDescriptor(vkdnnActivationDescriptor_t activationDesc);
/* coef: nonnegative cap for CLIPPED_RELU, negative-branch multiplier for ELU,
 * negative slope for LEAKY_RELU; all other supported modes require zero. */
VKDNN_API vkdnnStatus_t vkdnnSetActivationDescriptor(vkdnnActivationDescriptor_t activationDesc,
    vkdnnActivationMode_t mode, vkdnnNanPropagation_t reluNanOpt, double coef);
VKDNN_API vkdnnStatus_t vkdnnActivationForward(vkdnnHandle_t handle, vkdnnActivationDescriptor_t activationDesc,
    const void* alpha, vkdnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, vkdnnTensorDescriptor_t yDesc, void* y);
/* FP32 or BF16 contiguous NCHW, equal shapes. Sigmoid and tanh use unscaled y;
 * all other supported modes use x. See docs for kink/surrogate derivatives.
 * Host float alpha/beta; alpha=0 ignores all input addresses, beta=0 ignores old dx.
 * Otherwise all input ranges must be valid and disjoint from dx (no in-place).
 * See docs/CNN_OPERATORS.md for NaN semantics and supported configurations. */
VKDNN_API vkdnnStatus_t vkdnnActivationBackward(vkdnnHandle_t handle, vkdnnActivationDescriptor_t activationDesc,
    const void* alpha, vkdnnTensorDescriptor_t yDesc, const void* y, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnTensorDescriptor_t xDesc, const void* x, const void* beta, vkdnnTensorDescriptor_t dxDesc, void* dx);
VKDNN_API vkdnnStatus_t vkdnnCreatePoolingDescriptor(vkdnnPoolingDescriptor_t* poolingDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyPoolingDescriptor(vkdnnPoolingDescriptor_t poolingDesc);
VKDNN_API vkdnnStatus_t vkdnnSetPooling2dDescriptor(vkdnnPoolingDescriptor_t poolingDesc,
    vkdnnPoolingMode_t mode, vkdnnNanPropagation_t maxpoolingNanOpt, int windowHeight, int windowWidth,
    int verticalPadding, int horizontalPadding, int verticalStride, int horizontalStride);
VKDNN_API vkdnnStatus_t vkdnnGetPooling2dForwardOutputDim(vkdnnPoolingDescriptor_t poolingDesc,
    vkdnnTensorDescriptor_t inputTensorDesc, int* n, int* c, int* h, int* w);
VKDNN_API vkdnnStatus_t vkdnnPoolingForward(vkdnnHandle_t handle, vkdnnPoolingDescriptor_t poolingDesc,
    const void* alpha, vkdnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, vkdnnTensorDescriptor_t yDesc, void* y);
/* Pooling backward recomputes winners from x: first row-major maximum wins ties (including -Inf).
 * y must describe the matching unscaled forward result; its range is validated, values are not read.
 * PROPAGATE_NAN: a NaN window gives NaN to every covered dx. NOT_PROPAGATE_NAN:
 * NaN x entries receive no gradient; all-NaN max windows have no winner.
 * Average uses the forward divisor; ignored NaNs still count. Same scalar/range rules as above. */
VKDNN_API vkdnnStatus_t vkdnnPoolingBackward(vkdnnHandle_t handle, vkdnnPoolingDescriptor_t poolingDesc,
    const void* alpha, vkdnnTensorDescriptor_t yDesc, const void* y, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnTensorDescriptor_t xDesc, const void* x, const void* beta, vkdnnTensorDescriptor_t dxDesc, void* dx);
VKDNN_API vkdnnStatus_t vkdnnSoftmaxForward(vkdnnHandle_t handle, vkdnnSoftmaxAlgorithm_t algo,
    vkdnnSoftmaxMode_t mode, const void* alpha, vkdnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, vkdnnTensorDescriptor_t yDesc, void* y);
VKDNN_API vkdnnStatus_t vkdnnSoftmaxBackward(vkdnnHandle_t handle, vkdnnSoftmaxAlgorithm_t algo,
    vkdnnSoftmaxMode_t mode, const void* alpha, vkdnnTensorDescriptor_t yDesc, const void* y,
    vkdnnTensorDescriptor_t dyDesc, const void* dy, const void* beta, vkdnnTensorDescriptor_t dxDesc, void* dx);

typedef enum vkdnnMathType_t
{
    VKDNN_DEFAULT_MATH = 0,
    VKDNN_TENSOR_OP_MATH = 1,
    VKDNN_TENSOR_OP_MATH_ALLOW_CONVERSION = 2,
    VKDNN_FMA_MATH = 3
} vkdnnMathType_t;
typedef enum vkdnnDeterminism_t
{
    VKDNN_NON_DETERMINISTIC = 0,
    VKDNN_DETERMINISTIC = 1
} vkdnnDeterminism_t;

typedef struct vkdnnConvolutionFwdAlgoPerfStruct
{
    vkdnnConvolutionFwdAlgo_t algo;
    vkdnnStatus_t status;
    float time;
    size_t memory;
    vkdnnDeterminism_t determinism;
    vkdnnMathType_t mathType;
    int reserved[3];
} vkdnnConvolutionFwdAlgoPerf_t;
typedef struct vkdnnConvolutionBwdDataAlgoPerfStruct
{
    vkdnnConvolutionBwdDataAlgo_t algo;
    vkdnnStatus_t status;
    float time;
    size_t memory;
    vkdnnDeterminism_t determinism;
    vkdnnMathType_t mathType;
    int reserved[3];
} vkdnnConvolutionBwdDataAlgoPerf_t;
typedef struct vkdnnConvolutionBwdFilterAlgoPerfStruct
{
    vkdnnConvolutionBwdFilterAlgo_t algo;
    vkdnnStatus_t status;
    float time;
    size_t memory;
    vkdnnDeterminism_t determinism;
    vkdnnMathType_t mathType;
    int reserved[3];
} vkdnnConvolutionBwdFilterAlgoPerf_t;

/* DEFAULT is a no-op on a registered live descriptor. Invalid descriptors return BAD_PARAM;
 * other math modes return NOT_SUPPORTED without changing the convolution configuration. */
VKDNN_API vkdnnStatus_t vkdnnSetConvolutionMathType(vkdnnConvolutionDescriptor_t convDesc, vkdnnMathType_t mathType);
/* One validated local algorithm only; time is NaN (not measured), never a timing estimate.
 * Errors leave returnedAlgoCount and perfResults unchanged. Positive requestedAlgoCount required. */
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionForwardAlgorithm(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, vkdnnFilterDescriptor_t wDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnTensorDescriptor_t yDesc, int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionFwdAlgoPerf_t* perfResults);
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionBackwardDataAlgorithm(vkdnnHandle_t handle,
    vkdnnFilterDescriptor_t wDesc, vkdnnTensorDescriptor_t dyDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnTensorDescriptor_t dxDesc, int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionBwdDataAlgoPerf_t* perfResults);
VKDNN_API vkdnnStatus_t vkdnnGetConvolutionBackwardFilterAlgorithm(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, vkdnnTensorDescriptor_t dyDesc, vkdnnConvolutionDescriptor_t convDesc,
    vkdnnFilterDescriptor_t dwDesc, int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionBwdFilterAlgoPerf_t* perfResults);
/* All three Find functions execute applicable algorithms on the supplied device data each call,
 * validate candidates against the direct baseline using temporary output,
 * preserves the destination, and returns results sorted by measured milliseconds.
 * Timings are the median of three four-execution groups after warmup, using summed GPU dispatch
 * timestamps when supported, otherwise completed host timings. Transform/merge dispatches count.
 * No shape-only timing cache is used. Inputs and destination are preserved; temporary storage
 * is internally managed (external workspace requirement is zero). Unsupported candidates are skipped.
 * Callers may retain successful results for the same device and descriptors; ordinary execution
 * honors the explicit algorithm and never performs algorithm search.
 * Errors preserve count/results. Data ranges and aliasing follow the operator contract. */
VKDNN_API vkdnnStatus_t vkdnnFindConvolutionForwardAlgorithmEx(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, const void* x, vkdnnFilterDescriptor_t wDesc, const void* w,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnTensorDescriptor_t yDesc, void* y,
    int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionFwdAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnFindConvolutionBackwardDataAlgorithmEx(vkdnnHandle_t handle,
    vkdnnFilterDescriptor_t wDesc, const void* w, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnTensorDescriptor_t dxDesc, void* dx,
    int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionBwdDataAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnFindConvolutionBackwardFilterAlgorithmEx(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t xDesc, const void* x, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    vkdnnConvolutionDescriptor_t convDesc, vkdnnFilterDescriptor_t dwDesc, void* dw,
    int requestedAlgoCount, int* returnedAlgoCount, vkdnnConvolutionBwdFilterAlgoPerf_t* perfResults,
    void* workSpace, size_t workSpaceSizeInBytes);

typedef struct vkdnnTensorView
{
    int n, c, h, w;
    void* data;
    void* gradient;
} vkdnnTensorView;

// Dense FP32 NCHW. Pooling uses 1, 5, or 21 blocks per channel for pyramidGrid 1, 2, or 4.
// Caller owns device buffers: N route IDs, N*featureDim features, G*featureDim centroids,
// G batch counts, and G*featureDim nextCentroids scratch. Only input/output may alias exactly.
// initialize seeds from sample group % N even when updateCentroids is false. Empty groups
// choose against a common pre-update centroid snapshot. Counts and IDs are written even when frozen.
VKDNN_API vkdnnStatus_t vkdnnMoeGlobalGroupForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    float* routeIds, float* features, float* centroids, float* batchCounts, float* nextCentroids,
    int groupCount, int pyramidGrid, float ema, int initialize, int updateCentroids);

// Dense FP32 NCHW: N scalar times -> N vectors of cos/sin pairs stored in two halves.
// A final unpaired element for an odd width is zero. No time gradient is defined by CCCC.
VKDNN_API vkdnnStatus_t vkdnnSinTimeEmbedForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float base);

typedef enum vkdnnActivationKind
{
    VKDNN_HELPER_RELU = 0,
    VKDNN_HELPER_SIGMOID = 1,
    VKDNN_HELPER_TANH = 2,
    VKDNN_HELPER_SOFTMAX = 3,
    VKDNN_HELPER_SOFTMAX_FAST = 4,
    VKDNN_HELPER_SOFTMAX_LOG = 5,
    VKDNN_HELPER_SOFTMAX_CHANNEL = 6,
    VKDNN_HELPER_GELU_TANH = 7,
    VKDNN_HELPER_CLIPPED_RELU = 8,
    VKDNN_HELPER_ELU = 9,
    VKDNN_HELPER_LEAKY_RELU = 10,
    VKDNN_HELPER_SELU = 11,
    VKDNN_HELPER_SIN = 12,
    VKDNN_HELPER_COS = 13,
    VKDNN_HELPER_SIN_PLUS = 14,
    VKDNN_HELPER_SIN_STEP = 15,
    VKDNN_HELPER_ZIGZAG = 16,
    VKDNN_HELPER_ABS = 17,
    VKDNN_HELPER_SOFTPLUS = 18,
    VKDNN_HELPER_SILU = 19,
    VKDNN_HELPER_HARDSWISH = 20,
    VKDNN_HELPER_HARDSIGMOID = 21
} vkdnnActivationKind;

/* Dense disjoint FP32 views. Pool output has ceil(H/2),ceil(W/2).
 * APS saves one FP32 phase per batch; backward consumes that unchanged buffer. */
VKDNN_API vkdnnStatus_t vkdnnBlurPoolForwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView pooled);
VKDNN_API vkdnnStatus_t vkdnnBlurPoolBackwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView pooled, float beta);
VKDNN_API vkdnnStatus_t vkdnnApsForwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView pooled, float* phase);
VKDNN_API vkdnnStatus_t vkdnnApsBackwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView pooled, const float* phase, float beta);
/* [N,1,T,D], even D; tables [positions,D/2]. Flags are 0 or 1.
 * Transpose rotates incoming gradients with the same position offset. */
VKDNN_API vkdnnStatus_t vkdnnRopeEx(vkdnnHandle_t, vkdnnTensorView input, vkdnnTensorView output, const float* cosTable, const float* sinTable, int position, int interleaved, int transpose);
VKDNN_API vkdnnStatus_t vkdnnRopeBFloat16(vkdnnHandle_t, vkdnnTensorView input, vkdnnTensorView output, const float* cosTable, const float* sinTable, int position, int interleaved, int transpose);
typedef enum vkdnnBlockLayout
{
    VKDNN_SPACE_TO_DEPTH = 0,
    VKDNN_PATCH_TOKENS = 1
} vkdnnBlockLayout;
/* Dense disjoint FP32. Window records contain [originX,originY,validW,validH,slideId]
 * per batch; valid is [N,1,H,W]. Origins, extents and IDs are exact integers. */
VKDNN_API vkdnnStatus_t vkdnnOverlapFusionForwardEx(vkdnnHandle_t, vkdnnTensorView image, const float* windows, const float* valid, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnOverlapFusionBackwardEx(vkdnnHandle_t, vkdnnTensorView image, const float* windows, const float* valid, vkdnnTensorView output, float beta);
/* Valid is a nonnegative finite weight per token; positive values select rather than scale. */
VKDNN_API vkdnnStatus_t vkdnnZeroInvalidEx(vkdnnHandle_t, vkdnnTensorView input, const float* valid, vkdnnTensorView output, float beta);
/* XY [N,1,T,2], ids [N], valid [N,T], edges [N,1,T,K]. */
VKDNN_API vkdnnStatus_t vkdnnSpatialNeighborsEx(vkdnnHandle_t, vkdnnTensorView xy, const float* ids, const float* valid, float radius, vkdnnTensorView edges);
typedef enum vkdnnMaskedLoss
{
    VKDNN_MASKED_BCE_WITH_LOGITS = 0,
    VKDNN_MASKED_DICE = 1
} vkdnnMaskedLoss;
/* Device scalar output. Weights are nonnegative and zero masks out even NaNs.
 * Active labels are in [0,1]. Invalid active data yields NaN. */
VKDNN_API vkdnnStatus_t vkdnnMaskedLossForwardEx(vkdnnHandle_t, vkdnnTensorView logits, const float* labels, const float* weights, vkdnnMaskedLoss loss, float epsilon, float* result);
VKDNN_API vkdnnStatus_t vkdnnMaskedLossBackwardEx(vkdnnHandle_t, vkdnnTensorView logits, const float* labels, const float* weights, vkdnnMaskedLoss loss, float epsilon, float alpha, float beta);
/* Edges [N,1,T,K] store global token indices, -1 for padding. XY has width 2;
 * features are [N,T,K,2+4*bands]. All storage is dense FP32 and disjoint. */
VKDNN_API vkdnnStatus_t vkdnnRelativeFourierForwardEx(vkdnnHandle_t, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float referenceSize);
VKDNN_API vkdnnStatus_t vkdnnRelativeFourierBackwardEx(vkdnnHandle_t, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float referenceSize, float beta);
/* FP32 dense disjoint NCHW. Finite [N,2,H,W] flow adds (dx,dy) in pixels.
 * Bilinear sampling clamps to the border. Flow derivatives vanish at and beyond
 * each clamped boundary. Data gradients accumulate in unspecified order. */
VKDNN_API vkdnnStatus_t vkdnnWarpForwardEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y);
VKDNN_API vkdnnStatus_t vkdnnWarpBackwardDataEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float beta);
VKDNN_API vkdnnStatus_t vkdnnWarpBackwardFlowEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float beta);
VKDNN_API vkdnnStatus_t vkdnnWarpBackwardEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float betaData, float betaFlow);
/* CTC on dense FP32 log-softmax [time,batch,classes]. All arrays are disjoint
 * device buffers. Labels are padded int32 [batch,maxLabels] and may be NULL
 * when maxLabels=0. Both int32 length arrays and costs have batch elements.
 * Optional gradients are with respect to logits for the sum of the sample costs.
 * An impossible alignment gives +Inf and NaN gradients on valid steps, or zeros
 * when zeroInfinity=1. Invalid lengths or non-padding labels (including blank)
 * outside the allowed set give NaN costs and gradients for that sample. */
VKDNN_API vkdnnStatus_t vkdnnCTCLossEx(vkdnnHandle_t handle, int timeSteps, int batch, int classes, const float* logProbabilities,
    const int* labels, int maxLabels, const int* labelLengths, const int* inputLengths, int blank, int zeroInfinity, float* costs, float* gradients);
/* Bilinear sampling with zero padding. Dense FP32 NCHW input/output, interleaved
 * grid and dGrid [N,output.h,output.w,2] in normalized (x,y) coordinates.
 * alignCorners=1 maps -1 and +1 to corner centers, 0 maps them to outer edges.
 * Nonfinite coordinates give zero samples and gradients. Buffers must be disjoint.
 * Backward adds betaData*dx and betaGrid*dGrid. Accumulation order for dx can vary. */
VKDNN_API vkdnnStatus_t vkdnnSpatialTfSamplerForwardEx(vkdnnHandle_t, vkdnnTensorView x, const float* grid, vkdnnTensorView y, int alignCorners);
VKDNN_API vkdnnStatus_t vkdnnSpatialTfSamplerBackwardEx(vkdnnHandle_t, vkdnnTensorView x, const float* grid, vkdnnTensorView y, float* dGrid, int alignCorners, float betaData, float betaGrid);
/* FP32 region labels [N,C,1,L] to [N,C,L,L]. Equal labels map to zero. */
VKDNN_API vkdnnStatus_t vkdnnWindowMaskEx(vkdnnHandle_t handle, vkdnnTensorView labels, vkdnnTensorView mask, float maskedValue);
/* Dense FP32 NCHW, disjoint storage. One slope per channel or one shared slope.
 * Backward uses the slope at zero and accumulates beta times the destination. */
/* BF16 activations and data gradients. Slopes and slope gradients are FP32. */
VKDNN_API vkdnnStatus_t vkdnnPReluForwardBFloat16(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y);
VKDNN_API vkdnnStatus_t vkdnnPReluBackwardDataBFloat16(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta);
VKDNN_API vkdnnStatus_t vkdnnPReluBackwardSlopeBFloat16(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta);
VKDNN_API vkdnnStatus_t vkdnnPReluForwardEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y);
VKDNN_API vkdnnStatus_t vkdnnPReluBackwardDataEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta);
VKDNN_API vkdnnStatus_t vkdnnPReluBackwardSlopeEx(vkdnnHandle_t, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta);
/* Bilinear resize uses half-pixel coordinates without antialiasing. */
VKDNN_API vkdnnStatus_t vkdnnBilinearForwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded);
VKDNN_API vkdnnStatus_t vkdnnBilinearForwardBFloat16(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded);
VKDNN_API vkdnnStatus_t vkdnnBilinearBackwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded, float beta);
VKDNN_API vkdnnStatus_t vkdnnBilinearBackwardBFloat16(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded, float beta);
/* FP32 dense [B,C,H,W], boxes [B,1,R,4] (x1,y1,x2,y2), output [B*R,C,K,K].
 * One aligned sample per bin with CCCC CUDA boundary semantics. Backward adds
 * output.gradient into features.gradient; it does not clear it or differentiate boxes. */
VKDNN_API vkdnnStatus_t vkdnnRoiAlignForwardEx(vkdnnHandle_t handle, vkdnnTensorView features, vkdnnTensorView boxes, vkdnnTensorView output, float spatialScale);
VKDNN_API vkdnnStatus_t vkdnnRoiAlignBackwardEx(vkdnnHandle_t handle, vkdnnTensorView features, vkdnnTensorView boxes, vkdnnTensorView output, float spatialScale);
/* FP32 [N,1,T,D]. Prepend broadcasts one shared D-vector. Either gradient
 * output of prepend backward may be null (but not both). */
VKDNN_API vkdnnStatus_t vkdnnPrependTokenForwardEx(vkdnnHandle_t, vkdnnTensorView tokens, const float* cls, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnPrependTokenForwardBFloat16(vkdnnHandle_t, vkdnnTensorView tokens, const float* cls, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnPrependTokenBackwardEx(vkdnnHandle_t, vkdnnTensorView tokens, float* dcls, vkdnnTensorView output, float betaTokens, float betaCls);
VKDNN_API vkdnnStatus_t vkdnnPrependTokenBackwardBFloat16(vkdnnHandle_t, vkdnnTensorView tokens, float* dcls, vkdnnTensorView output, float betaTokens, float betaCls);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenForwardEx(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenForwardBFloat16(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenBackwardEx(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output, float beta);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenBackwardBFloat16(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output, float beta);
/* FP32 pow(input + bias, exponent); exact in-place is supported. */
VKDNN_API vkdnnStatus_t vkdnnElementPowEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias);
VKDNN_API vkdnnStatus_t vkdnnElementPowBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias);
/* Row-major FP32 output[rows,cols] = input[rows,depth] * weight[depth,cols] + bias[cols].
 * All four device ranges must be disjoint. */
/* Row-major BF16 input and weight, FP32 bias, accumulation and output. */
VKDNN_API vkdnnStatus_t vkdnnLinearForwardBFloat16(vkdnnHandle_t handle, uint32_t rows, uint32_t depth, uint32_t cols, const uint16_t* input, const uint16_t* weight, const float* bias, float* output);
VKDNN_API vkdnnStatus_t vkdnnLinearForwardEx(vkdnnHandle_t handle, uint32_t rows, uint32_t depth, uint32_t cols, const float* input, const float* weight, const float* bias, float* output);
/* Dense device arrays. All active ranges must be disjoint. L1 writes one mean.
 * Indexed cross entropy reads FP32 NCHW logits and N*H*W signed 32-bit labels.
 * Forward writes two floats (mean loss, number of nonignored positions). Use
 * the same pair for backward, which writes scale*dLoss + beta*old gradient.
 * All ignored returns NaN loss and zero contribution. Out-of-range nonignored
 * labels give NaN loss and NaN gradients at those positions. */
VKDNN_API vkdnnStatus_t vkdnnL1LossMeanForwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target, float* loss);
VKDNN_API vkdnnStatus_t vkdnnL1LossMeanForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, float* loss);
VKDNN_API vkdnnStatus_t vkdnnIndexedCrossEntropyForwardEx(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, float* lossAndCount);
VKDNN_API vkdnnStatus_t vkdnnIndexedCrossEntropyForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, float* lossAndCount);
VKDNN_API vkdnnStatus_t vkdnnIndexedCrossEntropyBackwardEx(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, const float* lossAndCount, float scale, float beta);
VKDNN_API vkdnnStatus_t vkdnnIndexedCrossEntropyBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, const float* lossAndCount, float scale, float beta);
/* Symmetric reflection padding without repeating edge pixels.
 * Each padding width is half the difference in the corresponding view extent,
 * and must be smaller than that input extent. Active FP32 ranges must be disjoint.
 * Backward gathers output.gradient and adds beta times the old input.gradient. */
VKDNN_API vkdnnStatus_t vkdnnReflectPadForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnReflectPadForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnReflectPadBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta);
VKDNN_API vkdnnStatus_t vkdnnReflectPadBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta);
/* Concatenate 2 to 32 disjoint dense FP32 NCHW views on the channel axis.
 * Forward uses data pointers. Backward splits output.gradient and adds beta
 * times the previous input gradients. All active ranges must be disjoint. */
/* BF16 input, output and gradients. Nonzero beta uses FP32 accumulation. */
VKDNN_API vkdnnStatus_t vkdnnConcatChannelsForwardBFloat16(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnConcatChannelsBackwardBFloat16(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output, float beta);
VKDNN_API vkdnnStatus_t vkdnnConcatChannelsForwardEx(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnConcatChannelsBackwardEx(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output, float beta);
/* Dense, disjoint FP32 views. Blocks must tile the image. Patch output is
 * [N,1,tokens,C*block*block]; space-to-depth is [N,C*block*block,H/block,W/block]. */
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutForwardEx(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout);
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout);
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutBackwardEx(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta);
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta);
/* Output W,H,C,N axes taken from input W,H,C,N numbered 0..3. Use the
 * inverse permutation and swapped views to transform gradients. */
VKDNN_API vkdnnStatus_t vkdnnPermute4dEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int wAxis, int hAxis, int cAxis, int nAxis, float beta);

/* Dense row-major FP32, rank 1..6. Host dimensions and output-to-input
 * axes are outermost first, with zero-based axes. Buffers cannot overlap.
 * y = permute(x) + beta * y. Use inverse axes and output dimensions for dx. */
VKDNN_API vkdnnStatus_t vkdnnPermuteNdBFloat16(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const uint16_t* x, uint16_t* y, float beta);
VKDNN_API vkdnnStatus_t vkdnnPermuteNdEx(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const float* x, float* y, float beta);

/* Dense FP32/FP16/BF16 conversion, rounding to nearest even when narrowing.
 * Conversion is device-to-device. Differently typed views may not share a storage word. */
VKDNN_API vkdnnStatus_t vkdnnConvertDataEx(vkdnnHandle_t handle, size_t count, const void* source, vkdnnDataType_t sourceType, void* destination, vkdnnDataType_t destinationType);
/* Dense FP32 probability loss (no reduction), using the CCCC CUDA formulas:
 * binary=0: (-scale * target) * log(prediction+bias);
 * binary=1: -scale * (target*log(prediction+bias) + (1-target)*log(1-prediction+bias)).
 * No clipping or zero-target masking. Output may exactly alias either input. */
VKDNN_API vkdnnStatus_t vkdnnCrossEntropyForwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target, float* output, float bias, float scale, int binary);
VKDNN_API vkdnnStatus_t vkdnnCrossEntropyForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, uint16_t* output, float bias, float scale, int binary);

/* CCCC indexing extensions. All views are dense FP32; written ranges must not overlap any input. */
/* In-place [N,1,Q,K] replacement where k - q > positionOffset. */
VKDNN_API vkdnnStatus_t vkdnnCausalMaskEx(vkdnnHandle_t handle, vkdnnTensorView scores, int positionOffset, float maskedValue);
VKDNN_API vkdnnStatus_t vkdnnCausalMaskBFloat16(vkdnnHandle_t handle, vkdnnTensorView scores, int positionOffset, float maskedValue);
/* IDs [N,1,1,T], weights [V,1,1,D], output [N,1,T,D]. IDs truncate toward zero;
 * invalid indices yield zero output and contribute no gradient. Duplicate IDs add to the same
 * row in unspecified order. Backward clears all weight gradients unless accumulate is nonzero. */
VKDNN_API vkdnnStatus_t vkdnnEmbeddingForwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnEmbeddingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, int accumulate);
/* Tile repeats every NCHW axis by the indicated integer ratio of the view sizes.
 * Backward sums copies, adding to the existing gradient only if accumulate is nonzero. */
VKDNN_API vkdnnStatus_t vkdnnTileForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnTileForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnTileBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int accumulate);
VKDNN_API vkdnnStatus_t vkdnnTileBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int accumulate);
/* One dispatch per branch. The device IDs are integral FP32 values, one per batch sample.
 * Forward leaves unmatched samples untouched. Backward scales all prior branch gradients by beta
 * and adds the output gradient to matched samples. beta=0 ignores prior gradients. */
VKDNN_API vkdnnStatus_t vkdnnRouteSelectEx(vkdnnHandle_t handle, vkdnnTensorView branch, const float* ids, vkdnnTensorView output, int branchIndex, int backward, float beta);
typedef struct vkdnnRouteSelectBranch
{
    vkdnnTensorView tensor;
    int index;
    float beta;
} vkdnnRouteSelectBranch;

/* Execute a host array of RouteSelect branches in order. Indices are nonnegative;
 * omitted branches are not processed. Each entry has the same beta semantics as
 * vkdnnRouteSelectEx, including when gradients alias. The library may fuse equivalent
 * calls. Backward only uses the gradient pointers. The caller still validates IDs.
 * Stops on error without rolling back completed dispatches. An empty list is a no-op. */
VKDNN_API vkdnnStatus_t vkdnnRouteSelectBatchEx(vkdnnHandle_t handle, size_t branchCount, const vkdnnRouteSelectBranch* branches,
    const float* ids, vkdnnTensorView output, int backward);
/* Ordered fusion of two distinct nonnegative RouteSelect branch indices.
 * Forward is equivalent to the first and second branch calls in order. Backward requires
 * identical first/second gradient views, with beta for the first and 1 for the second.
 * The written range must not overlap any input; unmatched or invalid IDs keep their
 * single-branch behavior. This does not replace caller validation of routing IDs. */
VKDNN_API vkdnnStatus_t vkdnnRouteSelectPairEx(vkdnnHandle_t handle, vkdnnTensorView first, vkdnnTensorView second,
    const float* ids, vkdnnTensorView output, int firstIndex, int secondIndex, int backward, float beta);
/* Nearest upsampling repeats each element over a rectangular spatial block; N and C are unchanged.
 * Backward sums each block and adds beta times the prior input gradient (ignored for beta=0). */
VKDNN_API vkdnnStatus_t vkdnnNearestUpsampleForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnNearestUpsampleForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnNearestUpsampleBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta);
VKDNN_API vkdnnStatus_t vkdnnNearestUpsampleBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta);

VKDNN_API vkdnnStatus_t vkdnnActivationForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnActivationBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
/* Explicit descriptor coefficient. Without WithCoef, the defaults for clipped ReLU,
 * ELU and leaky ReLU are 6, 1.6732632423543772 and 0.02, respectively. */
VKDNN_API vkdnnStatus_t vkdnnActivationForwardExWithCoef(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, double coef, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnActivationBackwardExWithCoef(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, double coef, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);

/* FP32 training helpers. Reverse pooling uses exclude-padding averages; Adam writes both moments and the update direction. */
/* Dense [rows,width] FP32. Forward saves one inverse RMS per row. Backward
 * overwrites dx and dscale. All participating storage ranges must be disjoint. */
/* Compact LayerNorm training. stats[2*rows] stores inverse standard deviations
 * followed by means. Preserve x, scale and stats until backward. All ranges
 * must be disjoint. Returns NOT_SUPPORTED if the row kernel cannot run. */
VKDNN_API vkdnnStatus_t vkdnnLayerNormForwardStatsEx(vkdnnHandle_t, int rows, int width, const float* x, const float* scale, const float* bias, float epsilon, float* y, float* stats);
VKDNN_API vkdnnStatus_t vkdnnLayerNormBackwardStatsEx(vkdnnHandle_t, int rows, int width, const float* x, const float* scale, const float* stats, const float* dy, float* dx, float* dscale, float* dbias);
VKDNN_API vkdnnStatus_t vkdnnRmsNormForwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, float epsilon, float* y, float* inverse);
VKDNN_API vkdnnStatus_t vkdnnRmsNormBackwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, const float* inverse, const float* dy, float* dx, float* dscale);
VKDNN_API vkdnnStatus_t vkdnnReversePoolingForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnReversePoolingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
/* Dense FP32 extensions. All ranges in a call must be disjoint. Lengths are
 * positive. Reduce one arbitrary axis of [outer, width, inner] into [outer, inner].
 * NaNs propagate. Norm2 uses scaled squares. */
typedef enum vkdnnReduceTensorOp_t
{
    VKDNN_REDUCE_TENSOR_ADD = 0,
    VKDNN_REDUCE_TENSOR_MAX = 1,
    VKDNN_REDUCE_TENSOR_AVG = 2,
    VKDNN_REDUCE_TENSOR_NORM2 = 3
} vkdnnReduceTensorOp_t;
/* Backward of [batch,channels,width,inner] + [1,channels,1,inner].
 * Overwrites dx with dy and db with the sum over batch and width.
 * All three contiguous FP32 buffers must be disjoint. */
VKDNN_API vkdnnStatus_t vkdnnAddBroadcastBackwardEx(vkdnnHandle_t h, int batch, int channels, int width, int inner, const float* dy, float* dx, float* db);
VKDNN_API vkdnnStatus_t vkdnnReduceAxisEx(vkdnnHandle_t handle, vkdnnReduceTensorOp_t op, int outer, int width, int inner, const float* x, float* y);
/* In-place gradient clipping using one device scalar shared across tensors.
 * Factor min(1,maxNorm/(globalNorm+1e-6)). Invalid norms leave gradients intact. */
VKDNN_API vkdnnStatus_t vkdnnClipGradNormEx(vkdnnHandle_t handle, size_t count, float* gradient, const float* globalNorm, float maxNorm);
/* Bias-corrected AdamW. Step starts at 1. Parameters and both moments updated in place. */
VKDNN_API vkdnnStatus_t vkdnnAdamWUpdateEx(vkdnnHandle_t handle, size_t count, const float* gradient, float* parameter, float* firstMoment, float* secondMoment, float learningRate, float beta1, float beta2, float epsilon, float weightDecay, uint64_t step);
/* Dense scaled dot-product attention. Q, output and dOutput [B,H,Q,D],
 * K,V [B,G,K,D], H divisible by G. Upper-left causal mask if causal=1.
 * Save probabilities [B,H,Q,K] for backward. Scratch has the same shape.
 * Gradients overwrite outputs. No dropout or external mask. */
typedef struct vkdnnSdpaShape
{
    int batch, heads, kvHeads, queries, keys, depth, causal;
    float scale;
} vkdnnSdpaShape;
VKDNN_API vkdnnStatus_t vkdnnSdpaForwardEx(vkdnnHandle_t handle, vkdnnSdpaShape shape, const float* q, const float* k, const float* v, float* probabilities, float* output);
VKDNN_API vkdnnStatus_t vkdnnSdpaBackwardEx(vkdnnHandle_t handle, vkdnnSdpaShape shape, const float* q, const float* k, const float* v, const float* probabilities, const float* dOutput, float* scratch, float* dq, float* dk, float* dv);

/* Sparse FP32 execution. All buffers are disjoint device ranges. Build stable
 * expert-major order from int32 indices [tokens,k]. Offsets [experts+1]
 * delimit packed expert ranges. Both maps have tokens*k entries. Invalid
 * experts are dropped. Unused entries in either map are -1. */
VKDNN_API vkdnnStatus_t vkdnnMoePlanEx(vkdnnHandle_t handle, int tokens, int experts, int k, const int32_t* indices, int32_t* offsets, int32_t* packedToSlot, int32_t* slotToPacked);
/* Gather from [tokens*k/divisor,width] to [tokens*k,width] using map[i]/divisor.
 * divisor=k dispatches token features; divisor=1 reorders per-slot data in
 * either direction. Invalid entries contribute zero. All outputs add beta*old.
 * DispatchBackward sums expert input gradients for each original token. */
VKDNN_API vkdnnStatus_t vkdnnMoeReorderEx(vkdnnHandle_t handle, int tokens, int k, int width, int divisor, const int32_t* map, const float* input, float* output, float beta);
VKDNN_API vkdnnStatus_t vkdnnMoeDispatchBackwardEx(vkdnnHandle_t handle, int tokens, int k, int width, const int32_t* slotToPacked, const float* packedGradient, float* tokenGradient, float beta);
/* Loss = coefficient * experts * sum_e(f_e * mean_t softmax(logits)[t,e]).
 * f_e is the count in plan offsets divided by tokens*k. Fixed hard routing.
 * Finite logits [tokens,experts], scratch [tokens], loss [1]. dLogits
 * [tokens,experts] includes coefficient and adds beta * old. */
VKDNN_API vkdnnStatus_t vkdnnMoeBalanceLossEx(vkdnnHandle_t handle, int tokens, int experts, int k, const float* logits, const int32_t* offsets, float coefficient, float* scratch, float* loss, float* dLogits, float beta);
/* FP32 gradient utilities. Unscale in place, atomically set the device int32
 * flag to 1 for any nonfinite result. Reset flag once before a group of calls.
 * Accumulate computes dst = alpha*src + beta*dst. */
VKDNN_API vkdnnStatus_t vkdnnUnscaleCheckEx(vkdnnHandle_t handle, size_t count, float* gradient, float inverseScale, int32_t* foundNonfinite);
VKDNN_API vkdnnStatus_t vkdnnAccumulateGradEx(vkdnnHandle_t handle, size_t count, const float* src, float* dst, float alpha, float beta);

typedef enum vkdnnSdpaMask
{
    VKDNN_SDPA_MASK_NONE = 0,
    VKDNN_SDPA_MASK_K = 1,
    VKDNN_SDPA_MASK_QK = 2,
    VKDNN_SDPA_MASK_BQK = 3,
    VKDNN_SDPA_MASK_BHQK = 4,
    VKDNN_SDPA_MASK_BK = 5
} vkdnnSdpaMask;
typedef struct vkdnnSdpaOptions
{
    vkdnnSdpaShape shape;
    vkdnnSdpaMask mask;
    float dropout;
    uint64_t seed;
} vkdnnSdpaOptions;
/* Dense FP32 tensors, disjoint device ranges. SwiGLU consumes pairs
 * [count,2] in gate,up order and produces [count]. Gradients overwrite. */
VKDNN_API vkdnnStatus_t vkdnnSwiGLUForwardEx(vkdnnHandle_t h, int count, const float* pairs, float* output);
VKDNN_API vkdnnStatus_t vkdnnSwiGLUBackwardEx(vkdnnHandle_t h, int count, const float* pairs, const float* dy, float* dPairs);
/* Packed expert linear layer. Positive rows, experts, inputs, outputs.
 * offsets is the device int32 prefix sum [experts+1] from MoePlanEx,
 * starting at zero, nondecreasing and ending at most at rows.
 * Null offsets are allowed for a single dense expert. x [rows,inputs],
 * y [rows,outputs]. Unassigned trailing rows produce zero, including dx.
 * gated=0 uses weights [experts,outputs,inputs], saved and scratch null.
 * gated=1 fuses gate/up projections and SwiGLU. Weights are contiguous
 * [experts,outputs,2,inputs]. Forward writes saved [rows,outputs,2].
 * Backward reads saved and needs scratch of the same size for dPairs.
 * All FP32 buffers must be disjoint. Gradients overwrite, including empty experts. */
VKDNN_API vkdnnStatus_t vkdnnExpertLinearForwardEx(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const float* x, const float* weights, float* saved, float* y);
VKDNN_API vkdnnStatus_t vkdnnExpertLinearBackwardEx(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const float* x, const float* weights, const float* saved, const float* dy, float* scratch, float* dx, float* dw);
/* Streaming SDPA with int32 device bounds [B,Q,2] shared by heads.
 * Each query sees [first,end), clipped to [0,K) and intersected with the
 * causal restriction. Empty intervals give zero. Set mask to NONE.
 * Forward windowHint is an estimated number of visible keys per query.
 * Pass 0 when unknown. It affects scheduling only and never clips bounds.
 * Stats, seed, dropout, layout and disjointness follow streaming SDPA.
 * Supply the same bounds in backward. There is no gradient for bounds. */
VKDNN_API vkdnnStatus_t vkdnnSdpaRangeForwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const int32_t* bounds, uint32_t windowHint, float* stats, float* y);
VKDNN_API vkdnnStatus_t vkdnnSdpaRangeBackwardEx(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const float* q, const float* k, const float* v, const int32_t* bounds, float* stats, const float* y, const float* dy, float* dq, float* dk, float* dv);
/* BF16 tensor data and activation gradients. Embedding IDs, accumulated
 * weight gradients, normalization parameters/statistics and AdamW master
 * parameters and moments stay FP32. AdamW takes a BF16 gradient. */
/* Direct BF16 training operations. Tensor storage is BF16, reductions use FP32.
 * Norm and nonfinite flag are device scalars. Buffers must be disjoint. */
VKDNN_API vkdnnStatus_t vkdnnAddBroadcastBackwardBFloat16(vkdnnHandle_t h, int batch, int channels, int width, int inner, const uint16_t* dy, uint16_t* dx, uint16_t* db);
VKDNN_API vkdnnStatus_t vkdnnReduceAxisBFloat16(vkdnnHandle_t h, vkdnnReduceTensorOp_t op, int outer, int width, int inner, const uint16_t* x, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnClipGradNormBFloat16(vkdnnHandle_t h, size_t count, uint16_t* g, const float* norm, float limit);
VKDNN_API vkdnnStatus_t vkdnnUnscaleCheckBFloat16(vkdnnHandle_t h, size_t count, uint16_t* g, float inverse, int32_t* flag);
VKDNN_API vkdnnStatus_t vkdnnAccumulateGradBFloat16(vkdnnHandle_t h, size_t count, const uint16_t* x, uint16_t* y, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnSwiGLUForwardBFloat16(vkdnnHandle_t h, int count, const uint16_t* pairs, uint16_t* output);
VKDNN_API vkdnnStatus_t vkdnnSwiGLUBackwardBFloat16(vkdnnHandle_t h, int count, const uint16_t* pairs, const uint16_t* dy, uint16_t* dPairs);

/* The gradient and update contain BF16 elements. Both Adam moments remain FP32. */
VKDNN_API vkdnnStatus_t vkdnnAdamUpdateBFloat16(vkdnnHandle_t h, vkdnnTensorView gradient, vkdnnTensorView firstMoment,
    vkdnnTensorView secondMoment, vkdnnTensorView update, float b1, float b2, float eps, float step);
/* BF16 expert activations, gate weights and gradients. Maps are int32.
 * Balance loss and its scratch space remain FP32. Use MoePlanEx for integer routing. */
VKDNN_API vkdnnStatus_t vkdnnMoeReorderBFloat16(vkdnnHandle_t h, int t, int k, int width, int divisor, const int32_t* map, const uint16_t* x, uint16_t* y, float beta);
VKDNN_API vkdnnStatus_t vkdnnMoeDispatchBackwardBFloat16(vkdnnHandle_t h, int t, int k, int width, const int32_t* map, const uint16_t* x, uint16_t* y, float beta);
VKDNN_API vkdnnStatus_t vkdnnMoeGateForwardBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* x, const int32_t* ids, uint16_t* weights);
VKDNN_API vkdnnStatus_t vkdnnMoeGateBackwardBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* weights, const int32_t* ids, const uint16_t* dy, uint16_t* dx, float beta);
VKDNN_API vkdnnStatus_t vkdnnMoeCombineForwardBFloat16(vkdnnHandle_t h, int tokens, int k, int width, const uint16_t* x, const uint16_t* weights, const uint16_t* shared, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnMoeCombineBackwardBFloat16(vkdnnHandle_t h, int tokens, int k, int width, const uint16_t* x, const uint16_t* weights, const uint16_t* dy, uint16_t* dx, uint16_t* dw, uint16_t* ds, float beta);
VKDNN_API vkdnnStatus_t vkdnnMoeBalanceLossBFloat16(vkdnnHandle_t h, int tokens, int experts, int k, const uint16_t* logits, const int32_t* offsets, float coefficient, float* scratch, float* loss, uint16_t* dx, float beta);
VKDNN_API vkdnnStatus_t vkdnnSelectBlocksBFloat16(vkdnnHandle_t h, int rows, int blocks, int k, const uint16_t* scores, int32_t* indices);

VKDNN_API vkdnnStatus_t vkdnnAdamWUpdateBFloat16(vkdnnHandle_t h, size_t count, const uint16_t* g, float* w, float* m, float* v, float lr, float b1, float b2, float eps, float decay, uint64_t step);
VKDNN_API vkdnnStatus_t vkdnnEmbeddingForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnEmbeddingBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, int accumulate);
VKDNN_API vkdnnStatus_t vkdnnLayerNormForwardStatsBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* bias, float epsilon, uint16_t* y, float* stats);
VKDNN_API vkdnnStatus_t vkdnnLayerNormBackwardStatsBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* stats, const uint16_t* dy, uint16_t* dx, float* dscale, float* dbias);
VKDNN_API vkdnnStatus_t vkdnnRmsNormForwardBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, float epsilon, uint16_t* y, float* inverse);
VKDNN_API vkdnnStatus_t vkdnnRmsNormBackwardBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* inverse, const uint16_t* dy, uint16_t* dx, float* dscale);
/* BF16 activations and input weights, FP32 accumulation. Scratch, saved
 * probabilities, expert weight gradients and statistics are FP32. */
VKDNN_API vkdnnStatus_t vkdnnSdpaForwardBFloat16(vkdnnHandle_t h, vkdnnSdpaShape s, const uint16_t* q, const uint16_t* k, const uint16_t* v, float* probs, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnSdpaBackwardBFloat16(vkdnnHandle_t h, vkdnnSdpaShape s, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* probs, const uint16_t* dy, float* scratch, uint16_t* dq, uint16_t* dk, uint16_t* dv);
VKDNN_API vkdnnStatus_t vkdnnSdpaStreamingForwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* mask, float* stats, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnSdpaStreamingBackwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* mask, float* stats, const uint16_t* y, const uint16_t* dy, uint16_t* dq, uint16_t* dk, uint16_t* dv);
VKDNN_API vkdnnStatus_t vkdnnExpertLinearForwardBFloat16(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const uint16_t* x, const uint16_t* weights, float* saved, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnExpertLinearBackwardBFloat16(vkdnnHandle_t h, int rows, int experts, int inputs, int outputs, int gated, const int32_t* offsets, const uint16_t* x, const uint16_t* weights, const float* saved, const uint16_t* dy, float* scratch, uint16_t* dx, float* dw);
VKDNN_API vkdnnStatus_t vkdnnSdpaRangeForwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* bounds, uint32_t windowHint, float* stats, uint16_t* y);
VKDNN_API vkdnnStatus_t vkdnnSdpaRangeBackwardBFloat16(vkdnnHandle_t h, const vkdnnSdpaOptions* o, const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* bounds, float* stats, const uint16_t* y, const uint16_t* dy, uint16_t* dq, uint16_t* dk, uint16_t* dv);

/* Same dense FP32 Q/K/V layout and causal convention as SdpaForwardEx.
 * Optional additive FP32 mask (finite or -inf) in the specified layout.
 * Fully masked rows give zero. Dropout in [0,1) after softmax. Supply a fresh
 * seed per training step. Reuse identical inputs/options, output and stats
 * in backward. Stats [B,H,Q,3] includes scratch overwritten by backward.
 * No mask gradient. Device ranges must be disjoint. Outputs overwrite. */
VKDNN_API vkdnnStatus_t vkdnnSdpaStreamingForwardEx(vkdnnHandle_t handle, const vkdnnSdpaOptions* options, const float* q, const float* k, const float* v, const float* mask, float* stats, float* output);
VKDNN_API vkdnnStatus_t vkdnnSdpaStreamingBackwardEx(vkdnnHandle_t handle, const vkdnnSdpaOptions* options, const float* q, const float* k, const float* v, const float* mask, float* stats, const float* output, const float* dOutput, float* dq, float* dk, float* dv);

/* Stable row-wise sparse block selection. Signed FP32 scores [rows,blocks].
 * Select largest k, ties favor lower indices, NaNs rank last. Write int32
 * [rows,k] in ascending block order, not descending score order. */
VKDNN_API vkdnnStatus_t vkdnnSelectBlocksEx(vkdnnHandle_t handle, int rows, int blocks, int k, const float* scores, int32_t* indices);
VKDNN_API vkdnnStatus_t vkdnnAdamUpdateEx(vkdnnHandle_t handle, vkdnnTensorView gradient, vkdnnTensorView firstMoment,
    vkdnnTensorView secondMoment, vkdnnTensorView updateDirection, float beta1, float beta2, float epsilon, float step);

/* Flat FP32 device buffers. count is in elements; zero count is a no-op.
 * Partial overlap involving writable buffers is unsupported. Exact input/output aliasing is supported for
 * elementwise operations and for optimizer gradient/update, but optimizer state must be disjoint.
 * L1 and KL gradients read the old gradient even when beta is zero, matching the CUDA formulas. */
VKDNN_API vkdnnStatus_t vkdnnSignEx(vkdnnHandle_t handle, size_t count, const float* a, float* output, float magnitude, float threshold);
VKDNN_API vkdnnStatus_t vkdnnElementDivEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output,
    float biasA, float biasB, float scale);
VKDNN_API vkdnnStatus_t vkdnnAddNumberEx(vkdnnHandle_t handle, size_t count, const float* a, float* output, float number, float scale);
/* Forward selects a only when a > b (ties select b). Backward uses a == output (ties route to a).
 * da and db may share the same range; their updates then apply in operand order. Neither may overlap the inputs. */
VKDNN_API vkdnnStatus_t vkdnnMatrixMaxEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output);
VKDNN_API vkdnnStatus_t vkdnnMatrixMaxBackwardEx(vkdnnHandle_t handle, size_t count, const float* a, const float* output, const float* dy,
    float* da, float* db, float betaA, float betaB, float alpha);
/* output = b > threshold ? 0 : a - b. */
VKDNN_API vkdnnStatus_t vkdnnZeroLimitEx(vkdnnHandle_t handle, size_t count, const float* a, const float* b, float* output, float threshold);
VKDNN_API vkdnnStatus_t vkdnnL1LossBackwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target,
    float* gradient, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnKlLvBackwardEx(vkdnnHandle_t handle, size_t count, const float* logVariance, float* gradient, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnAdaDeltaUpdateEx(vkdnnHandle_t handle, size_t count, const float* gradient, float* meanGradientSquared,
    float* meanUpdateSquared, float* update, float rho, float epsilon);
VKDNN_API vkdnnStatus_t vkdnnRmsPropUpdateEx(vkdnnHandle_t handle, size_t count, const float* gradient, float* meanGradientSquared,
    float* update, float rho, float epsilon);
/* The caller supplies and retains the same standard-normal sample for backward. Gradients accumulate;
 * a zero coefficient disables that destination, which may be null. Enabled gradients may share the same
 * destination range, but neither may overlap an input. */
VKDNN_API vkdnnStatus_t vkdnnReparamForwardEx(vkdnnHandle_t handle, size_t count, const float* mean, const float* logVariance,
    const float* noise, float* output);
VKDNN_API vkdnnStatus_t vkdnnReparamBackwardEx(vkdnnHandle_t handle, size_t count, const float* logVariance, const float* noise, const float* dy,
    float* dMean, float* dLogVariance, float alphaMean, float alphaLogVariance);

/* Same formulas, overlap rules and element counts as the flat Ex operations above.
 * BF16 storage with FP32 arithmetic and FP32 running squares. Requires 16-bit storage enabled on the device. */
VKDNN_API vkdnnStatus_t vkdnnSignBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, uint16_t* output, float magnitude, float threshold);
VKDNN_API vkdnnStatus_t vkdnnElementDivBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output, float biasA, float biasB, float scale);
VKDNN_API vkdnnStatus_t vkdnnAddNumberBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, uint16_t* output, float number, float scale);
VKDNN_API vkdnnStatus_t vkdnnMatrixMaxBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output);
VKDNN_API vkdnnStatus_t vkdnnMatrixMaxBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* output, const uint16_t* dy,
    uint16_t* da, uint16_t* db, float betaA, float betaB, float alpha);
VKDNN_API vkdnnStatus_t vkdnnZeroLimitBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* a, const uint16_t* b, uint16_t* output, float threshold);
VKDNN_API vkdnnStatus_t vkdnnL1LossBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, uint16_t* gradient, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnKlLvBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* logVariance, uint16_t* gradient, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnAdaDeltaUpdateBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* gradient, float* meanGradientSquared, float* meanUpdateSquared,
    uint16_t* update, float rho, float epsilon);
VKDNN_API vkdnnStatus_t vkdnnRmsPropUpdateBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* gradient, float* meanGradientSquared, uint16_t* update, float rho, float epsilon);
VKDNN_API vkdnnStatus_t vkdnnReparamForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* mean, const uint16_t* logVariance, const uint16_t* noise, uint16_t* output);
VKDNN_API vkdnnStatus_t vkdnnReparamBackwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* logVariance, const uint16_t* noise, const uint16_t* dy,
    uint16_t* dMean, uint16_t* dLogVariance, float alphaMean, float alphaLogVariance);

VKDNN_API vkdnnStatus_t vkdnnConvolutionForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, float alpha, float beta, vkdnnConvolutionFwdAlgo_t algorithm);
VKDNN_API vkdnnStatus_t vkdnnConvolutionBackwardDataEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, float alpha, float beta, vkdnnConvolutionBwdDataAlgo_t algorithm);
VKDNN_API vkdnnStatus_t vkdnnConvolutionBackwardFilterEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, float alpha, float beta, vkdnnConvolutionBwdFilterAlgo_t algorithm);

VKDNN_API vkdnnStatus_t vkdnnFindConvolutionForwardAlgorithmViewEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, int requested, int* returned, vkdnnConvolutionFwdAlgoPerf_t* results);
VKDNN_API vkdnnStatus_t vkdnnFindConvolutionBackwardDataAlgorithmViewEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, int requested, int* returned, vkdnnConvolutionBwdDataAlgoPerf_t* results);
VKDNN_API vkdnnStatus_t vkdnnFindConvolutionBackwardFilterAlgorithmViewEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView weights,
    vkdnnTensorView output, int strideH, int strideW, int padH, int padW, int requested, int* returned, vkdnnConvolutionBwdFilterAlgoPerf_t* results);

typedef enum vkdnnMoeKind
{
    VKDNN_MOE_GLOBAL = 0,
    VKDNN_MOE_TOKEN = 1,
    VKDNN_MOE_FC = 2
} vkdnnMoeKind;
typedef struct vkdnnMoeShape
{
    int w, h, c, n, groups, experts, grid, outputs;
} vkdnnMoeShape;
typedef struct vkdnnMoeParams
{
    float ema, identity, residual, balance, smooth, contextScale, betaX, betaContext, betaRouterW, betaRouterB, betaExpertW, betaExpertB;
    int initialize, update;
} vkdnnMoeParams;
typedef enum vkdnnMoeSlot
{
    MOE_X = 0,
    MOE_Y = 1,
    MOE_GROUP = 2,
    MOE_FEATURE = 3,
    MOE_CENTER = 4,
    MOE_SUM = 5,
    MOE_COUNT = 6,
    MOE_CONTEXT = 7,
    MOE_ROUTER_W = 8,
    MOE_ROUTER_B = 9,
    MOE_EXPERT_W = 10,
    MOE_EXPERT_B = 11,
    MOE_ROUTE = 12,
    MOE_PROB = 13,
    MOE_PROB_SUM = 14,
    MOE_HARD_COUNT = 15,
    MOE_CROP = 16,
    MOE_DY = 17,
    MOE_DX = 18,
    MOE_DCONTEXT = 19,
    MOE_DRW = 20,
    MOE_DRB = 21,
    MOE_DEW = 22,
    MOE_DEB = 23,
    MOE_DELTA = 24,
    MOE_LOGIT_GRAD = 25,
    MOE_SLOTS = 26
} vkdnnMoeSlot;
typedef struct vkdnnMoeLayout
{
    size_t offset[MOE_SLOTS], elements[MOE_SLOTS], bytes;
} vkdnnMoeLayout;
/* Sparse MoE training, disjoint dense device buffers, positive dimensions.
 * logits [tokens,experts] are finite FP32. indices [tokens,k] are int32
 * (e.g. from SelectBlocksEx). Softmax is over selected slots only. Invalid
 * ids are masked, empty rows yield zeros, repeated ids sum in dLogits.
 * Selection is discrete. Backward uses saved weights [tokens,k].
 * Each backward output is newGradient + beta * oldGradient. */
VKDNN_API vkdnnStatus_t vkdnnMoeGateForwardEx(vkdnnHandle_t handle, int tokens, int experts, int k, const float* logits, const int32_t* indices, float* weights);
VKDNN_API vkdnnStatus_t vkdnnMoeGateBackwardEx(vkdnnHandle_t handle, int tokens, int experts, int k, const float* weights, const int32_t* indices, const float* dWeights, float* dLogits, float beta);
/* Packed FP32 expert outputs [tokens,k,width] in the same slot order as weights.
 * Sum weighted slots, then optionally add sharedExpert [tokens,width] once.
 * Output and dOutput are [tokens,width]. dSharedExpert may be NULL. */
VKDNN_API vkdnnStatus_t vkdnnMoeCombineForwardEx(vkdnnHandle_t handle, int tokens, int k, int width, const float* expertOutputs, const float* weights, const float* sharedExpert, float* output);
VKDNN_API vkdnnStatus_t vkdnnMoeCombineBackwardEx(vkdnnHandle_t handle, int tokens, int k, int width, const float* expertOutputs, const float* weights, const float* dOutput, float* dExpertOutputs, float* dWeights, float* dSharedExpert, float beta);
VKDNN_API vkdnnStatus_t vkdnnGetMoeLayout(vkdnnMoeKind kind, const vkdnnMoeShape* shape, vkdnnMoeLayout* layout);
VKDNN_API vkdnnStatus_t vkdnnMoeForward(vkdnnHandle_t handle, vkdnnMoeKind kind, const vkdnnMoeShape* shape, const vkdnnMoeParams* params, void* arena);
VKDNN_API vkdnnStatus_t vkdnnMoeBackward(vkdnnHandle_t handle, vkdnnMoeKind kind, const vkdnnMoeShape* shape, const vkdnnMoeParams* params, void* arena);

/* Dense FP32 Q/K/V/Y (N,1,T,D), indices (N,1,T,S), bias (N,T,S,heads).
 * Indices are global token IDs (or -1); duplicates are distinct softmax slots.
 * Provide disjoint device scratch of (2*biasElements+1) floats for either call.
 * Invalid indices are ignored on the device and nonfinite scores follow the
 * floating-point propagation rules. A fully masked row yields zero. No device
 * data is read back for validation. Null gradient outputs skip that role.
 * Equal gradient destinations of equal size and beta merge contributions with
 * beta applied once; partial overlaps and output/input overlap are unsupported.
 * Keep device storage live until completion. No index derivative. */
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionForward(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, void* workspace, size_t bytes);
/* BF16 Q/K/V, output and their gradients. FP32 indices, bias and bias gradient.
 * Backward additionally needs tokens * width FP32 scratch elements for scatter. */
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, void* workspace, size_t bytes);
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionBackward(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, float betaQ, float betaK, float betaV, float betaBias, void* workspace, size_t bytes);
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, float betaQ, float betaK, float betaV, float betaBias, void* workspace, size_t bytes);

/* Synchronous FP32 index of maximum magnitude. x is an aligned runtime view;
 * result is a HOST pointer and receives a one-based logical index (not a byte
 * offset), or zero for n <= 0 or incx <= 0. See AbsMax below for ties and NaNs. */
VKDNN_API vkblasStatus_t vkblasIsamax(vkblasHandle_t handle, int n, const float* x, int incx, int* result);

/* Inference-only CCCC AbsMax: each of `columns` contiguous FP32 columns has
 * `rows` elements. Write every entry of y, with a 1 at the first maximum
 * magnitude and 0 elsewhere. Ignore NaNs for magnitude comparisons; if no
 * magnitude exceeds zero, select the first row (including all-NaN columns).
 * x and y are aligned runtime views on the handle device. Exact in-place is
 * supported; partial overlap is not. Completion follows vkSetExecutionMode. */
VKDNN_API vkdnnStatus_t vkdnnAbsMaxForwardEx(vkdnnHandle_t handle, int rows, int columns, const float* x, float* y);
VKDNN_API vkdnnStatus_t vkdnnAbsMaxForwardBFloat16(vkdnnHandle_t handle, int rows, int columns, const uint16_t* x, uint16_t* y);

/* All training primitives here use dense FP32 NCHW. Device ranges must be
 * disjoint except for exact in-place Dropout. SPATIAL_PERSISTENT has the same
 * semantics as SPATIAL. */
typedef enum vkdnnBatchNormMode_t
{
    VKDNN_BATCHNORM_PER_ACTIVATION = 0,
    VKDNN_BATCHNORM_SPATIAL = 1,
    VKDNN_BATCHNORM_SPATIAL_PERSISTENT = 2
} vkdnnBatchNormMode_t;
#define VKDNN_BN_MIN_EPSILON 0.0

VKDNN_API vkdnnStatus_t vkdnnDeriveBNTensorDescriptor(vkdnnTensorDescriptor_t derivedBnDesc, const vkdnnTensorDescriptor_t xDesc, vkdnnBatchNormMode_t mode);
/* Running mean/variance and saved mean/inverse std may each be omitted as a pair.
 * The running update uses sample variance and requires at least two samples
 * per statistic when exponentialAverageFactor is nonzero. */
VKDNN_API vkdnnStatus_t vkdnnBatchNormalizationForwardTraining(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    const vkdnnTensorDescriptor_t xDesc, const void* x, const vkdnnTensorDescriptor_t yDesc, void* y,
    const vkdnnTensorDescriptor_t bnDesc, const void* scale, const void* bias, double exponentialAverageFactor,
    void* runningMean, void* runningVariance, double epsilon, void* saveMean, void* saveInvVariance);
VKDNN_API vkdnnStatus_t vkdnnBatchNormalizationForwardInference(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode, const void* alpha, const void* beta,
    const vkdnnTensorDescriptor_t xDesc, const void* x, const vkdnnTensorDescriptor_t yDesc, void* y,
    const vkdnnTensorDescriptor_t bnDesc, const void* scale, const void* bias,
    const void* estimatedMean, const void* estimatedVariance, double epsilon);
/* Both saved statistics must be provided, or both null to recompute them. */
VKDNN_API vkdnnStatus_t vkdnnBatchNormalizationBackward(vkdnnHandle_t handle, vkdnnBatchNormMode_t mode,
    const void* alphaDataDiff, const void* betaDataDiff, const void* alphaParamDiff, const void* betaParamDiff,
    const vkdnnTensorDescriptor_t xDesc, const void* x, const vkdnnTensorDescriptor_t dyDesc, const void* dy,
    const vkdnnTensorDescriptor_t dxDesc, void* dx, const vkdnnTensorDescriptor_t bnDesc, const void* scale,
    void* dscale, void* dbias, double epsilon, const void* savedMean, const void* savedInvVariance);

/* GroupNorm normalizes each of N*groups groups, with FP32 per-channel scale
 * and bias. Forward writes N*groups saved means and inverse standard deviations.
 * Backward reads input.data, output.gradient and the saved stats, and overwrites
 * input.gradient and the C-element dscale/dbias. Preserve input for backward. */
VKDNN_API vkdnnStatus_t vkdnnGroupNormForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int groups, float epsilon, const float* scale, const float* bias, float* saveMean, float* saveInvStd);
VKDNN_API vkdnnStatus_t vkdnnGroupNormForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int groups, float epsilon, const float* scale, const float* bias, float* saveMean, float* saveInvStd);
VKDNN_API vkdnnStatus_t vkdnnGroupNormBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int groups, const float* scale, const float* saveMean, const float* saveInvStd, float* dscale, float* dbias);
VKDNN_API vkdnnStatus_t vkdnnGroupNormBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int groups, const float* scale, const float* saveMean, const float* saveInvStd, float* dscale, float* dbias);

typedef struct vkdnnLRNStruct* vkdnnLRNDescriptor_t;
typedef enum vkdnnLRNMode_t
{
    VKDNN_LRN_CROSS_CHANNEL_DIM1 = 0
} vkdnnLRNMode_t;
#define VKDNN_LRN_MIN_N 1
#define VKDNN_LRN_MAX_N 16
#define VKDNN_LRN_MIN_K 1e-5
#define VKDNN_LRN_MIN_BETA 0.01

VKDNN_API vkdnnStatus_t vkdnnCreateLRNDescriptor(vkdnnLRNDescriptor_t* normDesc);
VKDNN_API vkdnnStatus_t vkdnnSetLRNDescriptor(vkdnnLRNDescriptor_t normDesc, unsigned lrnN, double lrnAlpha, double lrnBeta, double lrnK);
VKDNN_API vkdnnStatus_t vkdnnGetLRNDescriptor(vkdnnLRNDescriptor_t normDesc, unsigned* lrnN, double* lrnAlpha, double* lrnBeta, double* lrnK);
VKDNN_API vkdnnStatus_t vkdnnDestroyLRNDescriptor(vkdnnLRNDescriptor_t normDesc);
VKDNN_API vkdnnStatus_t vkdnnLRNCrossChannelForward(vkdnnHandle_t handle, vkdnnLRNDescriptor_t normDesc, vkdnnLRNMode_t mode,
    const void* alpha, const vkdnnTensorDescriptor_t xDesc, const void* x, const void* beta, const vkdnnTensorDescriptor_t yDesc, void* y);
/* y is the unblended LRN forward result (forward alpha=1, beta=0). */
VKDNN_API vkdnnStatus_t vkdnnLRNCrossChannelBackward(vkdnnHandle_t handle, vkdnnLRNDescriptor_t normDesc, vkdnnLRNMode_t mode,
    const void* alpha, const vkdnnTensorDescriptor_t yDesc, const void* y, const vkdnnTensorDescriptor_t dyDesc, const void* dy,
    const vkdnnTensorDescriptor_t xDesc, const void* x, const void* beta, const vkdnnTensorDescriptor_t dxDesc, void* dx);

typedef struct vkdnnDropoutStruct* vkdnnDropoutDescriptor_t;
VKDNN_API vkdnnStatus_t vkdnnCreateDropoutDescriptor(vkdnnDropoutDescriptor_t* dropoutDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyDropoutDescriptor(vkdnnDropoutDescriptor_t dropoutDesc);
/* RNG state is descriptor-owned: the required external state size is zero.
 * Set once to advance a sequence across forwards, or set again with the same
 * seed to replay it within this version. The sequence may change across versions. */
VKDNN_API vkdnnStatus_t vkdnnDropoutGetStatesSize(vkdnnHandle_t handle, size_t* sizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnDropoutGetReserveSpaceSize(vkdnnTensorDescriptor_t xDesc, size_t* sizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnSetDropoutDescriptor(vkdnnDropoutDescriptor_t dropoutDesc, vkdnnHandle_t handle,
    float dropout, void* states, size_t stateSizeInBytes, unsigned long long seed);
VKDNN_API vkdnnStatus_t vkdnnGetDropoutDescriptor(vkdnnDropoutDescriptor_t dropoutDesc, vkdnnHandle_t handle,
    float* dropout, void** states, unsigned long long* seed);
/* Both directions require 4-byte-aligned device reserve space, including
 * dropout=0. Query its size for the matching tensor descriptor. Backward reads
 * the mask and scale from the matching forward without modifying them. Keep
 * reserve unchanged until its last backward has finished; use separate reserve
 * regions for overlapping forward/backward pairs. The contents are opaque and
 * are not interchangeable with cuDNN or with other vkdnn versions. */
VKDNN_API vkdnnStatus_t vkdnnDropoutForward(vkdnnHandle_t handle, const vkdnnDropoutDescriptor_t dropoutDesc,
    const vkdnnTensorDescriptor_t xDesc, const void* x, const vkdnnTensorDescriptor_t yDesc, void* y,
    void* reserveSpace, size_t reserveSpaceSizeInBytes);
VKDNN_API vkdnnStatus_t vkdnnDropoutBackward(vkdnnHandle_t handle, const vkdnnDropoutDescriptor_t dropoutDesc,
    const vkdnnTensorDescriptor_t dyDesc, const void* dy, const vkdnnTensorDescriptor_t dxDesc, void* dx,
    void* reserveSpace, size_t reserveSpaceSizeInBytes);

#ifdef __cplusplus
}
#endif

#endif
