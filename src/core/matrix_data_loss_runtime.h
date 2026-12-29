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
    if (!count)
    {
        return guarded([&](Runtime&)
            {
                return device != currentDevice ? vkdnnErrorInvalidDevice : vkdnnSuccess;
            });
    }
    if (count > UINT32_MAX || count > SIZE_MAX / sizeof(float)) { return vkdnnErrorNotSupported; }
    bool sameNoOp = false;
    bool copyOnly = false;
    vkdnnMemory_t buffers[2]{};
    size_t srcOffset = 0, dstOffset = 0, srcBytes = 0;
    ConvertDataParams p{};
    auto status = runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            auto source = locate(state, src), destination = locate(state, dst);
            srcBytes = count * srcSize;
            const size_t dstBytes = count * dstSize;
            if (!fits(source, srcBytes) || !fits(destination, dstBytes) || source.offset % srcSize || destination.offset % dstSize) { return vkdnnErrorInvalidValue; }
            if (source.allocation->device != device || destination.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            buffers[0] = source.allocation->memory;
            buffers[1] = destination.allocation->memory;
            srcOffset = source.offset;
            dstOffset = destination.offset;
            if (srcType == dstType)
            {
                if (source.allocation == destination.allocation && source.offset == destination.offset)
                {
                    sameNoOp = true;
                    return vkdnnErrorNotSupported;
                }
                copyOnly = true;
                exec = resolveStream(state, device, source.allocation->context);
                return vkdnnSuccess;
            }
            if (source.allocation == destination.allocation)
            {
                // Packed 16-bit conversions read/write the word containing each endpoint.
                const size_t srcEnd = (source.offset + srcBytes + 3) & ~size_t(3);
                const size_t dstEnd = (destination.offset + dstBytes + 3) & ~size_t(3);
                if ((source.offset & ~size_t(3)) < dstEnd && (destination.offset & ~size_t(3)) < srcEnd) { return vkdnnErrorNotSupported; }
            }
            if (source.offset / srcSize > uint64_t(UINT32_MAX) + 1 - count || destination.offset / dstSize > uint64_t(UINT32_MAX) + 1 - count) { return vkdnnErrorNotSupported; }
            p = { uint32_t(count), uint32_t(source.offset / srcSize), uint32_t(destination.offset / dstSize), uint32_t(srcType), uint32_t(dstType) };
            exec = resolveStream(state, device, source.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            if (copyOnly) { return copyDtoD(ctx, buffers[1], dstOffset, buffers[0], srcOffset, srcBytes); }
            return convertDataBuffers(ctx, buffers, p);
        });
    return sameNoOp ? vkdnnSuccess : status;
}

vkdnnError_t runtimeCrossEntropy(int device, size_t count, const void* prediction, const void* target, void* output, CrossEntropyParams p, bool bf16)
{
    const size_t width = bf16 ? sizeof(uint16_t) : sizeof(float);
    if (!count)
    {
        return guarded([&](Runtime&)
            {
                return device != currentDevice ? vkdnnErrorInvalidDevice : vkdnnSuccess;
            });
    }
    if (count > UINT32_MAX || count > SIZE_MAX / width) { return vkdnnErrorNotSupported; }
    vkdnnMemory_t buffers[3]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            const size_t bytes = count * width;
            Pointer pointers[]{ locate(state, prediction), locate(state, target), locate(state, output) };
            for (const auto& view : pointers)
            {
                if (!fits(view, bytes) || view.offset % width) { return vkdnnErrorInvalidValue; }
                if (view.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if (view.offset / width > uint64_t(UINT32_MAX) + 1 - count) { return vkdnnErrorNotSupported; }
            }
            const auto& to = pointers[2];
            for (int i = 0; i < 2; ++i)
            {
                const auto& from = pointers[i];
                if (to.allocation == from.allocation && to.offset != from.offset && to.offset < from.offset + bytes && from.offset < to.offset + bytes) { return vkdnnErrorNotSupported; }
            }
            p.count = uint32_t(count);
            p.predictionOffset = uint32_t(pointers[0].offset / width);
            p.targetOffset = uint32_t(pointers[1].offset / width);
            p.outputOffset = uint32_t(to.offset / width);
            buffers[0] = pointers[0].allocation->memory;
            buffers[1] = pointers[1].allocation->memory;
            buffers[2] = to.allocation->memory;
            exec = resolveStream(state, device, to.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return crossEntropyBuffers(ctx, buffers, p, bf16);
        });
}
