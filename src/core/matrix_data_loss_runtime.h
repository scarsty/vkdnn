#pragma once

#include "matrix_data_loss_internal.h"

namespace
{
size_t conversionTypeSize(vkdnnDataType_t type)
{
    switch (type)
    {
    case VKDNN_DATA_FLOAT: return 4;
    case VKDNN_DATA_HALF:
    case VKDNN_DATA_BFLOAT16: return 2;
    default: return 0;
    }
}
}    //namespace

vkdnnError_t runtimeConvertData(int device, size_t count, const void* src, vkdnnDataType_t srcType, void* dst, vkdnnDataType_t dstType)
{
    const size_t srcSize = conversionTypeSize(srcType), dstSize = conversionTypeSize(dstType);
    if (!srcSize || !dstSize) { return vkdnnErrorNotSupported; }
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            if (!count) { return vkdnnSuccess; }
            if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
            auto source = locate(state, src), destination = locate(state, dst);
            const size_t srcBytes = count * srcSize, dstBytes = count * dstSize;
            if (!fits(source, srcBytes) || !fits(destination, dstBytes) || source.offset % srcSize || destination.offset % dstSize) { return vkdnnErrorInvalidValue; }
            if (source.allocation->device != device || destination.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            if (srcType == dstType)
            {
                if (source.allocation == destination.allocation && source.offset == destination.offset) { return vkdnnSuccess; }
                return copyDtoD(source.allocation->context, destination.allocation->memory, destination.offset, source.allocation->memory, source.offset, srcBytes);
            }
            if (source.allocation == destination.allocation)
            {
                // Packed 16-bit conversions read/write the word containing each endpoint.
                const size_t srcEnd = (source.offset + srcBytes + 3) & ~size_t(3);
                const size_t dstEnd = (destination.offset + dstBytes + 3) & ~size_t(3);
                if ((source.offset & ~size_t(3)) < dstEnd && (destination.offset & ~size_t(3)) < srcEnd) { return vkdnnErrorNotSupported; }
            }
            if (source.offset / srcSize > uint64_t(UINT32_MAX) + 1 - count || destination.offset / dstSize > uint64_t(UINT32_MAX) + 1 - count) { return vkdnnErrorNotSupported; }
            ConvertDataParams p{ uint32_t(count), uint32_t(source.offset / srcSize), uint32_t(destination.offset / dstSize), uint32_t(srcType), uint32_t(dstType) };
            vkdnnMemory_t buffers[]{ source.allocation->memory, destination.allocation->memory };
            return convertDataBuffers(source.allocation->context, buffers, p);
        });
}

vkdnnError_t runtimeCrossEntropy(int device, size_t count, const float* prediction, const float* target, float* output, CrossEntropyParams p)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            if (!count) { return vkdnnSuccess; }
            if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
            const size_t bytes = count * sizeof(float);
            Pointer pointers[]{ locate(state, prediction), locate(state, target), locate(state, output) };
            for (const auto& view : pointers)
            {
                if (!fits(view, bytes) || view.offset % sizeof(float)) { return vkdnnErrorInvalidValue; }
                if (view.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (view.offset / sizeof(float) > uint64_t(UINT32_MAX) + 1 - count) { return vkdnnErrorNotSupported; }
            }
            const auto& to = pointers[2];
            for (int i = 0; i < 2; ++i)
            {
                const auto& from = pointers[i];
                if (to.allocation == from.allocation && to.offset != from.offset && to.offset < from.offset + bytes && from.offset < to.offset + bytes) { return vkdnnErrorNotSupported; }
            }
            p.count = uint32_t(count);
            p.predictionOffset = uint32_t(pointers[0].offset / sizeof(float));
            p.targetOffset = uint32_t(pointers[1].offset / sizeof(float));
            p.outputOffset = uint32_t(to.offset / sizeof(float));
            vkdnnMemory_t buffers[]{ pointers[0].allocation->memory, pointers[1].allocation->memory, to.allocation->memory };
            return crossEntropyBuffers(to.allocation->context, buffers, p);
        });
}
