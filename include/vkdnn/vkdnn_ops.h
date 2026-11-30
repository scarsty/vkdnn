#ifndef VKDNN_OPS_H
#define VKDNN_OPS_H
#include "vkdnn.h"
#ifdef __cplusplus
extern "C"
{
#endif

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
    VKDNN_STATUS_EXECUTION_FAILED = 8,
    VKDNN_STATUS_NOT_SUPPORTED = 9
} vkdnnStatus_t;
typedef enum vkdnnDataType_t
{
    VKDNN_DATA_FLOAT = 0,
    VKDNN_DATA_DOUBLE = 1,
    VKDNN_DATA_HALF = 2
} vkdnnDataType_t;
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
    VKDNN_ACTIVATION_GELU_TANH = 6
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
    VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED = 7
} vkdnnConvolutionFwdAlgo_t;
typedef enum vkdnnConvolutionBwdDataAlgo_t
{
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_0 = 0,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_1 = 1,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT = 2,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING = 3,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER = 100,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3 = 102,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3 = 103,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD = 4,
    VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED = 5
} vkdnnConvolutionBwdDataAlgo_t;
typedef enum vkdnnConvolutionBwdFilterAlgo_t
{
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0 = 0,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1 = 1,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT = 2,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING = 6,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3 = 3,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED = 5,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD = 4,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER = 100,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8 = 8,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32 = 32,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64 = 64,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3 = 128,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32 = 129,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32 = 131,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64 = 132,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32 = 256,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8 = 257,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64 = 258,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32 = 259,
    VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64 = 260
} vkdnnConvolutionBwdFilterAlgo_t;

/* Implemented: handle/tensor/filter/convolution/ReLU/sigmoid/tanh/pooling descriptors and their forward calls,
 * AddTensor broadcasting, ACCURATE/LOG softmax, activation/pooling and convolution dx/dw/db backward.
 * FP32 contiguous NCHW only; see CNN_OPERATORS.md.
 * SetTensor, OpTensor ADD/MUL and FAST/ACCURATE/LOG softmax backward are implemented. */
VKDNN_API vkdnnStatus_t vkdnnCreate(vkdnnHandle_t* handle);
VKDNN_API vkdnnStatus_t vkdnnDestroy(vkdnnHandle_t handle);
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
/* Backward: FP32 contiguous NCHW, host float alpha/beta; out=alpha*gradient+beta*out.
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
 * Registered, float-aligned device ranges only; errors leave C unchanged. */
VKDNN_API vkdnnStatus_t vkdnnAddTensor(vkdnnHandle_t handle, const void* alpha,
    vkdnnTensorDescriptor_t aDesc, const void* A, const void* beta, vkdnnTensorDescriptor_t cDesc, void* C);
VKDNN_API vkdnnStatus_t vkdnnSetTensor(vkdnnHandle_t handle, vkdnnTensorDescriptor_t yDesc, void* y, const void* valuePtr);
VKDNN_API vkdnnStatus_t vkdnnCreateOpTensorDescriptor(vkdnnOpTensorDescriptor_t* opTensorDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc);
VKDNN_API vkdnnStatus_t vkdnnSetOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc,
    vkdnnOpTensorOp_t opTensorOp, vkdnnDataType_t opTensorCompType, vkdnnNanPropagation_t opTensorNanOpt);
VKDNN_API vkdnnStatus_t vkdnnGetOpTensorDescriptor(vkdnnOpTensorDescriptor_t opTensorDesc,
    vkdnnOpTensorOp_t* opTensorOp, vkdnnDataType_t* opTensorCompType, vkdnnNanPropagation_t* opTensorNanOpt);
/* FP32 NCHW; A matches C, B broadcasts per axis. Accessed inputs must not overlap C.
 * C=op(alpha1*A,alpha2*B)+beta*C. Host scalars; zero scales skip input access. */
VKDNN_API vkdnnStatus_t vkdnnOpTensor(vkdnnHandle_t handle, vkdnnOpTensorDescriptor_t opTensorDesc,
    const void* alpha1, vkdnnTensorDescriptor_t aDesc, const void* A,
    const void* alpha2, vkdnnTensorDescriptor_t bDesc, const void* B,
    const void* beta, vkdnnTensorDescriptor_t cDesc, void* C);
VKDNN_API vkdnnStatus_t vkdnnCreateActivationDescriptor(vkdnnActivationDescriptor_t* activationDesc);
VKDNN_API vkdnnStatus_t vkdnnDestroyActivationDescriptor(vkdnnActivationDescriptor_t activationDesc);
VKDNN_API vkdnnStatus_t vkdnnSetActivationDescriptor(vkdnnActivationDescriptor_t activationDesc,
    vkdnnActivationMode_t mode, vkdnnNanPropagation_t reluNanOpt, double coef);
VKDNN_API vkdnnStatus_t vkdnnActivationForward(vkdnnHandle_t handle, vkdnnActivationDescriptor_t activationDesc,
    const void* alpha, vkdnnTensorDescriptor_t xDesc, const void* x,
    const void* beta, vkdnnTensorDescriptor_t yDesc, void* y);
/* FP32 contiguous NCHW, equal shapes. y is the unscaled activation output.
 * ReLU uses x > 0 (zero derivative at +/-0); sigmoid/tanh use y.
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

#ifdef __cplusplus
}
#endif
#include "vkdnn_conv_query.h"
#endif
