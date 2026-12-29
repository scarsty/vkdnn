#pragma once

#include "compute_internal.h"
#include "vkdnn/vkdnn.h"

namespace vkdnn
{
using ContextHandle = struct vkdnnContext*;
using vkdnnMemory_t = struct vkdnnMemory*;

vkdnnError_t createContext(ContextHandle*, int);
vkdnnError_t destroyContext(ContextHandle);
vkdnnError_t createStreamContext(ContextHandle primary, ContextHandle* out);
vkdnnError_t destroyStreamContext(ContextHandle);
vkdnnError_t synchronizeContext(ContextHandle);
vkdnnError_t queryContext(ContextHandle);
vkdnnError_t setExecutionMode(ContextHandle, vkdnnExecutionMode);
#ifdef VKDNN_WINDOW_TIMING
vkdnnError_t windowBegin(ContextHandle);
vkdnnError_t windowEnd(ContextHandle, double*);
#endif
vkdnnError_t allocateMemory(ContextHandle, vkdnnMemory_t*, size_t);
vkdnnError_t freeMemory(ContextHandle, vkdnnMemory_t);
vkdnnError_t copyHtoD(ContextHandle, vkdnnMemory_t, size_t, const void*, size_t, bool);
vkdnnError_t copyDtoH(ContextHandle, void*, vkdnnMemory_t, size_t, size_t);
vkdnnError_t copyDtoD(ContextHandle, vkdnnMemory_t, size_t, vkdnnMemory_t, size_t, size_t);
vkdnnError_t copyDtoD2D(ContextHandle, vkdnnMemory_t, size_t, size_t, vkdnnMemory_t, size_t, size_t, size_t, size_t);
vkdnnError_t setMemory(ContextHandle, vkdnnMemory_t, size_t, int, size_t);
vkdnnError_t computeBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, const ComputeParams&, bool bf16Storage = false);
vkdnnError_t ctcBuffers(ContextHandle, vkdnnMemory_t*, const CtcParams&);
vkdnnError_t spatialBuffers(ContextHandle, vkdnnMemory_t*, const SpatialParams&, bool bf16 = false);
vkdnnError_t rmsBuffers(ContextHandle, vkdnnMemory_t*, const RmsParams&, uint32_t);
struct LayerRowsParams
{
    uint32_t rows, width, backward, offset[7];
    float epsilon;
    uint32_t stats;
};
vkdnnError_t layerRows(ContextHandle, vkdnnMemory_t*, const LayerRowsParams&, bool bf16);
bool useRmsBackwardDx(ContextHandle, uint32_t rows, uint32_t width);
vkdnnError_t rmsBackwardDxBuffers(ContextHandle, vkdnnMemory_t*, const RmsBackwardDxParams&, uint32_t rows);
vkdnnError_t activationBackwardBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ActivationBackwardParams&, bool packed);
bool useThinBatchedGemm(ContextHandle, const GemmParams&);
vkdnnError_t gemmBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&);
vkdnnError_t tensorConvBf16Buffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ConvolutionParams&);
vkdnnError_t bf16ReductionBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ConvolutionParams&, bool backward);
vkdnnError_t bf16SpatialMeanBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ConvolutionParams&, bool backward);
vkdnnError_t bf16SoftmaxGradientBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ConvolutionParams&);
vkdnnError_t bf16LinearBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&, uint32_t);
vkdnnError_t bf16GemmBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&);
vkdnnError_t bf16GemmNarrowBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const GemmParams&);
vkdnnError_t reduceBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, float*, const GemmParams&);
vkdnnError_t checkPointPanel(ContextHandle, const ConvolutionParams&);
vkdnnError_t convolutionBuffers(ContextHandle, vkdnnMemory_t, vkdnnMemory_t, vkdnnMemory_t, const ConvolutionParams&,
    std::vector<std::pair<uint32_t, double>>* timings = nullptr, bool fastFind = false, bool bestOnly = false, bool forwardTuning = true);
}    //namespace vkdnn
