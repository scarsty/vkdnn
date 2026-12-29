#pragma once

#include "runtime_internal.h"

struct AbsMaxParams
{
    uint32_t rows, columns, stride, xOffset, yOffset, writeIndex;
};

namespace vkdnn
{
vkdnnError_t absMaxDispatch(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y, const AbsMaxParams& params, bool bf16 = false);
vkdnnError_t absMaxIndex(ContextHandle context, vkdnnMemory_t x, const AbsMaxParams& params, int* result);
}    //namespace vkdnn

vkdnnError_t runtimeAbsMax(int device, int rows, int columns, const void* x, void* y, bool bf16 = false);
vkdnnError_t runtimeIsamax(int device, int n, const float* x, int incx, int* result);
