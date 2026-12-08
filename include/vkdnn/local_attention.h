#pragma once
#include "vkdnn_helpers.h"
#ifdef __cplusplus
extern "C"
{
#endif
/* Dense FP32 Q/K/V/Y (N,1,T,D), indices (N,1,T,S), bias (N,T,S,heads).
 * Indices are global token IDs (or -1); duplicates are distinct softmax slots.
 * Provide disjoint device scratch of (2*biasElements+1) floats for either call.
 * Invalid index or nonfinite score returns BAD_PARAM before modifying outputs;
 * checking this condition synchronizes. Null gradient outputs skip that role.
 * Equal gradient destinations of equal size and beta merge contributions with
 * beta applied once; partial overlaps and output/input overlap are unsupported.
 * Keep device storage live until completion. No index derivative. */
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionForward(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, void* workspace, size_t bytes);
VKDNN_API vkdnnStatus_t vkdnnLocalAttentionBackward(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView indices, vkdnnTensorView bias, vkdnnTensorView y, int heads, float betaQ, float betaK, float betaV, float betaBias, void* workspace, size_t bytes);
#ifdef __cplusplus
}
#endif
