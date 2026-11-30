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

VKDNN_API vkdnnStatus_t vkdnnActivationForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnActivationBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnActivationKind activation, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);
VKDNN_API vkdnnStatus_t vkdnnPoolingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    vkdnnPoolingMode_t mode, int windowH, int windowW, int strideH, int strideW, int padH, int padW, float alpha, float beta);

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