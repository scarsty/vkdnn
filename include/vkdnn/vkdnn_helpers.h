#ifndef VKDNN_HELPERS_H
#define VKDNN_HELPERS_H
#include "vkdnn_ops.h"
#ifdef __cplusplus
extern "C"
{
#endif

typedef struct vkdnnTensorView
{
    int n, c, h, w;
    void* data;
    void* gradient;
} vkdnnTensorView;

typedef enum vkdnnActivationKind
{
    VKDNN_HELPER_RELU,
    VKDNN_HELPER_SIGMOID,
    VKDNN_HELPER_TANH,
    VKDNN_HELPER_SOFTMAX,
    VKDNN_HELPER_SOFTMAX_FAST,
    VKDNN_HELPER_SOFTMAX_LOG,
    VKDNN_HELPER_SOFTMAX_CHANNEL,
    VKDNN_HELPER_GELU_TANH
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
typedef enum vkdnnBlockLayout
{
    VKDNN_SPACE_TO_DEPTH,
    VKDNN_PATCH_TOKENS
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
    VKDNN_MASKED_BCE_WITH_LOGITS,
    VKDNN_MASKED_DICE
} vkdnnMaskedLoss;
/* Device scalar output. Weights are nonnegative and zero masks out even NaNs.
 * Active labels are in [0,1]. Invalid active data yields NaN. */
VKDNN_API vkdnnStatus_t vkdnnMaskedLossForwardEx(vkdnnHandle_t, vkdnnTensorView logits, const float* labels, const float* weights, vkdnnMaskedLoss loss, float epsilon, float* result);
VKDNN_API vkdnnStatus_t vkdnnMaskedLossBackwardEx(vkdnnHandle_t, vkdnnTensorView logits, const float* labels, const float* weights, vkdnnMaskedLoss loss, float epsilon, float alpha, float beta);
/* Edges [N,1,T,K] store global token indices, -1 for padding. XY has width 2;
 * features are [N,T,K,2+4*bands]. All storage is dense FP32 and disjoint. */
VKDNN_API vkdnnStatus_t vkdnnRelativeFourierForwardEx(vkdnnHandle_t, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float referenceSize);
VKDNN_API vkdnnStatus_t vkdnnRelativeFourierBackwardEx(vkdnnHandle_t, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float referenceSize, float beta);
VKDNN_API vkdnnStatus_t vkdnnBilinearForwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded);
VKDNN_API vkdnnStatus_t vkdnnBilinearBackwardEx(vkdnnHandle_t, vkdnnTensorView image, vkdnnTensorView expanded, float beta);
/* FP32 [N,1,T,D]. Prepend broadcasts one shared D-vector. Either gradient
 * output of prepend backward may be null (but not both). */
VKDNN_API vkdnnStatus_t vkdnnPrependTokenForwardEx(vkdnnHandle_t, vkdnnTensorView tokens, const float* cls, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnPrependTokenBackwardEx(vkdnnHandle_t, vkdnnTensorView tokens, float* dcls, vkdnnTensorView output, float betaTokens, float betaCls);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenForwardEx(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output);
VKDNN_API vkdnnStatus_t vkdnnFirstTokenBackwardEx(vkdnnHandle_t, vkdnnTensorView tokens, vkdnnTensorView output, float beta);
/* FP32 pow(input + bias, exponent); exact in-place is supported. */
VKDNN_API vkdnnStatus_t vkdnnElementPowEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias);
/* Dense, disjoint FP32 views. Blocks must tile the image. Patch output is
 * [N,1,tokens,C*block*block]; space-to-depth is [N,C*block*block,H/block,W/block]. */
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutForwardEx(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout);
VKDNN_API vkdnnStatus_t vkdnnBlockLayoutBackwardEx(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta);
/* Output W,H,C,N axes taken from input W,H,C,N numbered 0..3. Use the
 * inverse permutation and swapped views to transform gradients. */
VKDNN_API vkdnnStatus_t vkdnnPermute4dEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int wAxis, int hAxis, int cAxis, int nAxis, float beta);

VKDNN_API vkdnnStatus_t vkdnnActivationForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnActivationBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);

/* FP32 training helpers. Reverse pooling uses exclude-padding averages; Adam writes both moments and the update direction. */
/* Dense [rows,width] FP32. Forward saves one inverse RMS per row. Backward
 * overwrites dx and dscale. All participating storage ranges must be disjoint. */
/* LayerNorm saves normalized values [rows,width] and population inverse std
 * [rows]. Gradients overwrite dx, dscale and dbias. Buffers must be disjoint. */
VKDNN_API vkdnnStatus_t vkdnnLayerNormForwardEx(vkdnnHandle_t, int rows, int width, const float* x, const float* scale, const float* bias, float epsilon, float* y, float* normalized, float* inverse);
VKDNN_API vkdnnStatus_t vkdnnLayerNormBackwardEx(vkdnnHandle_t, int rows, int width, const float* normalized, const float* scale, const float* inverse, const float* dy, float* dx, float* dscale, float* dbias);
VKDNN_API vkdnnStatus_t vkdnnRmsNormForwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, float epsilon, float* y, float* inverse);
VKDNN_API vkdnnStatus_t vkdnnRmsNormBackwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, const float* inverse, const float* dy, float* dx, float* dscale);
VKDNN_API vkdnnStatus_t vkdnnReversePoolingForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnReversePoolingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnAdamUpdateEx(vkdnnHandle_t handle, vkdnnTensorView gradient, vkdnnTensorView firstMoment,
    vkdnnTensorView secondMoment, vkdnnTensorView updateDirection, float beta1, float beta2, float epsilon, float step);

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

#ifdef __cplusplus
}
#endif
#endif