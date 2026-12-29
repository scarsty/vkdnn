#pragma once

#include "runtime_internal.h"

struct ConvertDataParams
{
    uint32_t count, srcOffset, dstOffset, srcType, dstType;
};

struct CrossEntropyParams
{
    uint32_t count, predictionOffset, targetOffset, outputOffset, binary;
    float bias, scale;
};

vkdnnError_t runtimeConvertData(int device, size_t count, const void* src, vkdnnDataType_t srcType, void* dst, vkdnnDataType_t dstType);
vkdnnError_t runtimeCrossEntropy(int device, size_t count, const void* prediction, const void* target, void* output, CrossEntropyParams p, bool bf16 = false);

namespace vkdnn
{
vkdnnError_t convertDataBuffers(ContextHandle context, vkdnnMemory_t* memory, const ConvertDataParams& p);
vkdnnError_t crossEntropyBuffers(ContextHandle context, vkdnnMemory_t* memory, const CrossEntropyParams& p, bool bf16 = false);
}    //namespace vkdnn
