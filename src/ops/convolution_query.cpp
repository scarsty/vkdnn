#include "../core/compute_internal.h"
#include <limits>

namespace
{
template <class Perf, class Algo, class Query>
vkdnnStatus_t queryAlgorithm(int requested, int* returned, Perf* results, Algo algo, Query query)
{
    if (requested <= 0 || !returned || !results) { return VKDNN_STATUS_BAD_PARAM; }
    size_t bytes = 0;
    const auto status = query(&bytes);
    if (status != VKDNN_STATUS_SUCCESS) { return status; }
    Perf result{};
    result.algo = algo;
    result.status = VKDNN_STATUS_SUCCESS;
    result.time = std::numeric_limits<float>::quiet_NaN();
    result.memory = bytes;
    result.determinism = VKDNN_DETERMINISTIC;
    result.mathType = VKDNN_DEFAULT_MATH;
    results[0] = result;
    *returned = 1;
    return VKDNN_STATUS_SUCCESS;
}
}    //namespace

vkdnnStatus_t vkdnnGetConvolutionForwardAlgorithm(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t w, vkdnnConvolutionDescriptor_t conv,
    vkdnnTensorDescriptor_t y, int requested, int* returned, vkdnnConvolutionFwdAlgoPerf_t* results)
{
    const auto algo = vkdnn::convolutionDefaults(handle, x, w, conv, y).forward;
    return queryAlgorithm(requested, returned, results, algo, [&](size_t* bytes)
        {
            return vkdnnGetConvolutionForwardWorkspaceSize(handle, x, w, conv, y, algo, bytes);
        });
}
vkdnnStatus_t vkdnnGetConvolutionBackwardDataAlgorithm(vkdnnHandle_t handle,
    vkdnnFilterDescriptor_t w, vkdnnTensorDescriptor_t dy, vkdnnConvolutionDescriptor_t conv,
    vkdnnTensorDescriptor_t dx, int requested, int* returned, vkdnnConvolutionBwdDataAlgoPerf_t* results)
{
    const auto algo = vkdnn::convolutionDefaults(handle, dx, w, conv, dy).data;
    return queryAlgorithm(requested, returned, results, algo, [&](size_t* bytes)
        {
            return vkdnnGetConvolutionBackwardDataWorkspaceSize(handle, w, dy, conv, dx, algo, bytes);
        });
}
vkdnnStatus_t vkdnnGetConvolutionBackwardFilterAlgorithm(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t x, vkdnnTensorDescriptor_t dy, vkdnnConvolutionDescriptor_t conv,
    vkdnnFilterDescriptor_t dw, int requested, int* returned, vkdnnConvolutionBwdFilterAlgoPerf_t* results)
{
    auto algo = vkdnn::convolutionDefaults(handle, x, dw, conv, dy).filter;
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH)
    {
        size_t workspace = 0;
        if (vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, x, dy, conv, dw, algo, &workspace) == VKDNN_STATUS_NOT_SUPPORTED)
        {
            algo = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER;
        }
    }
    return queryAlgorithm(requested, returned, results, algo, [&](size_t* bytes)
        {
            return vkdnnGetConvolutionBackwardFilterWorkspaceSize(handle, x, dy, conv, dw, algo, bytes);
        });
}
