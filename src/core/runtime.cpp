#include "context_internal.h"
#include "profile_internal.h"

#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#endif

using namespace vkdnn;

struct vkdnnStream
{
    ContextHandle context = nullptr;
    int device = 0;
    std::mutex mutex;
};

namespace
{
struct Allocation
{
    ContextHandle context;
    vkdnnMemory_t memory;
    size_t size;
    size_t reserved;
    int device;
};

struct StreamExec
{
    ContextHandle context = nullptr;
    std::mutex* mutex = nullptr;
};

struct Runtime
{
    std::mutex mutex;
    std::map<int, ContextHandle> contexts;
    std::map<int, std::unique_ptr<std::mutex>> defaultStreamMutexes;
    std::unordered_set<vkdnnStream_t> streams;
    std::map<uintptr_t, Allocation> allocations;
};

Runtime& runtime()
{
    static Runtime state;
    return state;
}

thread_local int currentDevice = 0;
thread_local vkdnnStream_t currentStream = nullptr;

template <typename Function>
vkdnnError_t guarded(Function function)
{
    try
    {
        auto& state = runtime();
        std::lock_guard<std::mutex> lock(state.mutex);
        return function(state);
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; } catch (const std::length_error&)
    {
        return vkdnnErrorMemoryAllocation;
    } catch (const std::system_error&) { return vkdnnErrorUnknown; }
}

StreamExec resolveStream(Runtime& state, int device, ContextHandle fallback)
{
    if (currentStream && state.streams.count(currentStream) && currentStream->device == device)
    {
        return { currentStream->context, &currentStream->mutex };
    }
    auto& mtx = state.defaultStreamMutexes[device];
    if (!mtx) { mtx = std::make_unique<std::mutex>(); }
    return { fallback, mtx.get() };
}

template <typename Prepare, typename Execute>
vkdnnError_t runOnStream(Prepare&& prepare, Execute&& execute, RouteAttempt* attempt = nullptr)
{
    if (attempt) { attempt->recorded = false; }
    try
    {
        StreamExec exec{};
        {
            auto& state = runtime();
            std::lock_guard<std::mutex> lock(state.mutex);
            auto status = prepare(state, exec);
            if (status != vkdnnSuccess) { return status; }
        }
        std::lock_guard<std::mutex> streamLock(*exec.mutex);
        if (attempt)
        {
            return attempt->run(exec.context->recordedWork, [&]
                {
                    return execute(exec.context);
                });
        }
        return execute(exec.context);
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; } catch (const std::length_error&)
    {
        return vkdnnErrorMemoryAllocation;
    } catch (const std::system_error&) { return vkdnnErrorUnknown; }
}

vkdnnError_t validateDevice(int device)
{
    if (device < 0) { return vkdnnErrorInvalidDevice; }
    int count = 0;
    auto status = vkGetDeviceCount(&count);
    if (status != vkdnnSuccess) { return status; }
    if (!count) { return vkdnnErrorNoDevice; }
    if (device >= count) { return vkdnnErrorInvalidDevice; }
    return vkdnnSuccess;
}

vkdnnError_t contextFor(Runtime& state, ContextHandle& context)
{
    auto found = state.contexts.find(currentDevice);
    if (found != state.contexts.end())
    {
        context = found->second;
        return vkdnnSuccess;
    }
    auto status = validateDevice(currentDevice);
    if (status != vkdnnSuccess) { return status; }
    // Insert before allocating Vulkan resources so map allocation failure cannot leak them.
    auto entry = state.contexts.emplace(currentDevice, nullptr).first;
    status = createContext(&entry->second, currentDevice);
    if (status != vkdnnSuccess)
    {
        state.contexts.erase(entry);
        return status;
    }
    context = entry->second;
    return vkdnnSuccess;
}

void* reserveAddress(size_t size)
{
#ifdef _WIN32
    return VirtualAlloc(nullptr, size, MEM_RESERVE, PAGE_NOACCESS);
#else
    void* address = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (address == MAP_FAILED) { return nullptr; }
    return address;
#endif
}

bool releaseAddress(void* address, size_t size)
{
#ifdef _WIN32
    (void)size;
    return VirtualFree(address, 0, MEM_RELEASE) != 0;
#else
    return munmap(address, size) == 0;
#endif
}

struct Pointer
{
    Allocation* allocation = nullptr;
    size_t offset = 0;
};

Pointer locate(Runtime& state, const void* pointer)
{
    uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    auto entry = state.allocations.upper_bound(address);
    if (entry == state.allocations.begin()) { return {}; }
    --entry;
    size_t offset = address - entry->first;
    // Include the guard area so out-of-range device pointers are not treated as host pointers.
    if (offset < entry->second.reserved) { return { &entry->second, offset }; }
    return {};
}

bool fits(Pointer pointer, size_t bytes)
{
    return pointer.allocation && pointer.offset <= pointer.allocation->size
        && bytes <= pointer.allocation->size - pointer.offset;
}
}    //namespace

vkdnnError_t vkSetDevice(int device)
{
    return guarded([&](Runtime&)
        {
            auto status = validateDevice(device);
            if (status == vkdnnSuccess) { currentDevice = device; }
            return status;
        });
}

vkdnnError_t validateTensorBuffer(int device, const void* ptr, size_t bytes, size_t alignment)
{
    return guarded([&](Runtime& state)
        {
            const auto location = locate(state, ptr);
            if (!fits(location, bytes) || location.offset % alignment) { return vkdnnErrorInvalidValue; }
            if (location.allocation->device != device || device != currentDevice) { return vkdnnErrorInvalidDevice; }
            return vkdnnSuccess;
        });
}

vkdnnError_t runtimeCompute(int device, const void* x, size_t xBytes, void* y, size_t yBytes, ComputeParams params, bool allowExactInPlace, bool bf16Storage)
{
    VKDNN_PROFILE_SCOPE("api.compute." + std::to_string(params.op));
    // Packed activation addresses words, while general BF16 layouts address individual elements.
    const size_t width = bf16Storage && params.op != COMPUTE_ACTIVATION_FORWARD ? sizeof(uint16_t) : sizeof(float);
    vkdnnMemory_t srcMem = nullptr, dstMem = nullptr;
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            auto source = locate(state, x);
            auto destination = locate(state, y);
            if (!xBytes) { source = destination; }
            if (!fits(source, xBytes) || !fits(destination, yBytes)) { return vkdnnErrorInvalidValue; }
            if (source.allocation->device != device || destination.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            if (source.offset % width || destination.offset % width) { return vkdnnErrorInvalidValue; }
            if ((source.offset + xBytes) / width > UINT32_MAX || (destination.offset + yBytes) / width > UINT32_MAX) { return vkdnnErrorNotSupported; }
            bool exactInPlace = (allowExactInPlace || params.op == COMPUTE_SOFTMAX_FORWARD || params.op == COMPUTE_SOFTMAX_LOG_FORWARD || params.op == COMPUTE_POWER) && source.offset == destination.offset && xBytes == yBytes;
            if (xBytes && source.allocation == destination.allocation && !exactInPlace)
            {
                if (source.offset < destination.offset + yBytes && destination.offset < source.offset + xBytes)
                {
                    return vkdnnErrorNotSupported;
                }
            }
            params.xOffset = static_cast<uint32_t>(source.offset / width);
            params.yOffset = static_cast<uint32_t>(destination.offset / width);
            srcMem = source.allocation->memory;
            dstMem = destination.allocation->memory;
            exec = resolveStream(state, device, source.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return computeBuffers(ctx, srcMem, dstMem, params, bf16Storage);
        });
}

vkdnnError_t runtimeActivationBackward(int device, const void* x, const void* y, const void* dy,
    void* dx, size_t bytes, ActivationBackwardParams params, bool packed)
{
    VKDNN_PROFILE_SCOPE("api.activation_backward");
    const size_t width = packed ? sizeof(uint16_t) : sizeof(float);
    vkdnnMemory_t mems[4]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer output = locate(state, dx);
            if (!fits(output, bytes) || output.offset % 4) { return vkdnnErrorInvalidValue; }
            if (output.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            if ((output.offset + bytes) / width > UINT32_MAX) { return vkdnnErrorNotSupported; }
            const void* addresses[] = { x, y, dy };
            Pointer inputs[] = { output, output, output };
            const bool adam = params.mode == ACT_BACKWARD_ADAM;
            if (params.alpha != 0 || adam)
            {
                for (int i = 0; i < 3; ++i)
                {
                    inputs[i] = locate(state, addresses[i]);
                    if (!fits(inputs[i], bytes) || inputs[i].offset % 4) { return vkdnnErrorInvalidValue; }
                    if (inputs[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                    if ((inputs[i].offset + bytes) / width > UINT32_MAX) { return vkdnnErrorNotSupported; }
                    if (inputs[i].allocation == output.allocation && inputs[i].offset < output.offset + bytes
                        && output.offset < inputs[i].offset + bytes) { return vkdnnErrorNotSupported; }
                    if (adam)
                    {
                        for (int j = 0; j < i; ++j)
                        {
                            if (inputs[i].allocation == inputs[j].allocation && inputs[i].offset < inputs[j].offset + bytes && inputs[j].offset < inputs[i].offset + bytes) { return vkdnnErrorNotSupported; }
                        }
                    }
                }
            }
            params.xOffset = static_cast<uint32_t>(inputs[0].offset / width);
            params.yOffset = static_cast<uint32_t>(inputs[1].offset / width);
            params.dyOffset = static_cast<uint32_t>(inputs[2].offset / width);
            params.dxOffset = static_cast<uint32_t>(output.offset / width);
            mems[0] = inputs[0].allocation->memory;
            mems[1] = inputs[1].allocation->memory;
            mems[2] = inputs[2].allocation->memory;
            mems[3] = output.allocation->memory;
            exec = resolveStream(state, device, output.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return activationBackwardBuffers(ctx, mems[0], mems[1], mems[2], mems[3], params, packed);
        });
}

vkdnnError_t runtimeRms(int device, RmsParams p, const void* x, const void* scale, const void* inverse, const void* dy, void* output, void* auxiliary, bool backward, bool layer, const void* extra, bool stats, bool bf16, vkdnn::RouteAttempt* attempt)
{
    const auto width = [&](int slot) -> size_t
    {
        return bf16 && (slot == 0 || slot == 2 || slot == 5) ? sizeof(uint16_t) : sizeof(float);
    };
    vkdnnMemory_t mems[7]{};
    size_t offsets[7]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            const void* addresses[] = { x, scale, output, auxiliary, inverse, dy, extra };
            size_t total = size_t(p.rows) * p.width;
            size_t sizes[] = { total, p.width, total, backward ? p.width : p.rows, p.rows, total, p.width };
            int slots = backward ? 6 : 4;
            if (layer)
            {
                slots = 7;
                if (stats) { sizes[4] = 2 * size_t(p.rows); }
                if (!backward)
                {
                    sizes[3] = stats ? 0 : total;
                    sizes[5] = 0;
                }
            }
            Pointer ptr[7]{};
            for (int i = 0; i < slots; ++i)
            {
                if (!sizes[i]) { continue; }
                ptr[i] = locate(state, addresses[i]);
                size_t bytes = sizes[i] * width(i);
                if (!fits(ptr[i], bytes) || ptr[i].offset % width(i)) { return vkdnnErrorInvalidValue; }
                if (ptr[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if ((ptr[i].offset + bytes) / width(i) > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (int j = 0; j < i; ++j)
                {
                    if (ptr[i].allocation == ptr[j].allocation && ptr[i].offset < ptr[j].offset + sizes[j] * width(j) && ptr[j].offset < ptr[i].offset + bytes) { return vkdnnErrorNotSupported; }
                }
                mems[i] = ptr[i].allocation->memory;
                offsets[i] = ptr[i].offset;
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            auto dispatch = [&](uint32_t mode, uint32_t count, int a, int b, int c, int d)
            {
                int indices[] = { a, b, c, d };
                vkdnnMemory_t buffers[4];
                for (int i = 0; i < 4; ++i)
                {
                    p.offset[i] = uint32_t(offsets[indices[i]] / 4);
                    buffers[i] = mems[indices[i]];
                }
                p.mode = mode;
                return rmsBuffers(ctx, buffers, p, count);
            };
            if (layer)
            {
                if (stats || (p.width >= 96u && (!backward || p.width >= 128u || p.rows >= 32768u) && p.width <= 2048 && p.width % 32 == 0 && (!backward || p.rows >= 32)))
                {
                    LayerRowsParams lp{ p.rows, p.width, uint32_t(backward), {}, p.epsilon, uint32_t(stats) };
                    vkdnnMemory_t buffers[7];
                    for (int i = 0; i < 7; i++)
                    {
                        const int srcIdx = !backward && (i == 5 || (stats && i == 3)) ? 0 : i;
                        buffers[i] = mems[srcIdx];
                        lp.offset[i] = uint32_t(offsets[srcIdx] / width(srcIdx));
                    }
                    RouteAttempt rows;
                    auto status = rows.run(ctx->recordedWork, [&]
                        {
                            return layerRows(ctx, buffers, lp, bf16);
                        });
                    if (stats || !rows.canFallback(status))
                    {
                        return status;
                    }
                }
                if (!backward)
                {
                    auto result = dispatch(RMS_MODE_LAYER_NORMALIZE, p.rows, 0, 0, 3, 4);
                    if (result != vkdnnSuccess) { return result; }
                    return dispatch(RMS_MODE_LAYER_AFFINE, p.rows, 3, 1, 2, 6);
                }
                auto result = dispatch(RMS_MODE_LAYER_PARAMETER_GRADIENTS, p.width, 0, 5, 3, 6);
                if (result != vkdnnSuccess) { return result; }
                result = dispatch(RMS_MODE_SCALE_UPSTREAM, p.rows, 5, 1, 2, 4);
                if (result != vkdnnSuccess) { return result; }
                return dispatch(RMS_MODE_LAYER_INPUT_GRADIENT, p.rows, 0, 4, 2, 2);
            }
            if (!backward) { return dispatch(RMS_MODE_STANDARD_FORWARD, p.rows, 0, 1, 2, 3); }
            auto result = dispatch(RMS_MODE_SCALE_GRADIENT, p.width, 0, 5, 3, 4);
            if (result != vkdnnSuccess) { return result; }
            if (useRmsBackwardDx(ctx, p.rows, p.width))
            {
                RmsBackwardDxParams params{ p.width, {} };
                constexpr int indices[] = { 0, 1, 4, 5, 2 };
                vkdnnMemory_t buffers[5];
                for (int i = 0; i < 5; ++i)
                {
                    params.offset[i] = uint32_t(offsets[indices[i]] / 4);
                    buffers[i] = mems[indices[i]];
                }
                return rmsBackwardDxBuffers(ctx, buffers, params, p.rows);
            }
            result = dispatch(RMS_MODE_SCALE_UPSTREAM, p.rows, 5, 1, 2, 4);
            if (result != vkdnnSuccess) { return result; }
            return dispatch(RMS_MODE_INPUT_GRADIENT, p.rows, 0, 4, 2, 2);
        },
        attempt);
}

vkdnnError_t vkdnn::runtimeCtc(int device, const void* const* addresses, const size_t* elements, CtcParams p)
{
    vkdnnMemory_t buffers[6]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer ptr[6]{};
            for (int i = 0; i < 6; ++i)
            {
                if (!elements[i])
                {
                    buffers[i] = buffers[0];
                    continue;
                }
                ptr[i] = locate(state, addresses[i]);
                const size_t bytes = elements[i] * sizeof(float);
                if (!fits(ptr[i], bytes) || ptr[i].offset % 4) { return vkdnnErrorInvalidValue; }
                if (ptr[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if ((ptr[i].offset + bytes) / 4 > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (int j = 0; j < i; ++j)
                {
                    if (elements[j] && ptr[i].allocation == ptr[j].allocation && ptr[i].offset < ptr[j].offset + elements[j] * 4 && ptr[j].offset < ptr[i].offset + bytes) { return vkdnnErrorNotSupported; }
                }
                buffers[i] = ptr[i].allocation->memory;
                p.offsets[i] = uint32_t(ptr[i].offset / 4);
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return ctcBuffers(ctx, buffers, p);
        });
}

vkdnnError_t runtimeSpatial(int device, const void* const* addresses, const size_t* elements, SpatialParams p, bool bf16)
{
    const size_t elementBytes = bf16 ? sizeof(uint16_t) : sizeof(float);
    const bool multiJoin = (p.op == spatialValue(SpatialOperation::ConcatForward) || p.op == spatialValue(SpatialOperation::ConcatBackward)) && p.interleaved > 3;
    vkdnnMemory_t joinMems[maxConcatInputs + 1]{};
    size_t joinOffsets[maxConcatInputs + 1]{};
    vkdnnMemory_t buffers[5]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            // Validate all ranges before dispatching any part of a multi-input join.
            if (multiJoin)
            {
                const uint32_t count = p.interleaved;
                if (count > maxConcatInputs) { return vkdnnErrorInvalidValue; }
                Pointer views[maxConcatInputs + 1]{};
                for (uint32_t i = 0; i <= count; ++i)
                {
                    auto& v = views[i];
                    v = locate(state, addresses[i]);
                    size_t bytes = elements[i] * elementBytes;
                    if (!fits(v, bytes) || v.offset % elementBytes) { return vkdnnErrorInvalidValue; }
                    if (v.allocation->device != device) { return vkdnnErrorInvalidDevice; }
                    if ((v.offset + bytes) / elementBytes > UINT32_MAX) { return vkdnnErrorNotSupported; }
                    for (uint32_t k = 0; k < i; ++k)
                    {
                        const auto& prev = views[k];
                        if (prev.allocation == v.allocation && v.offset < prev.offset + elements[k] * elementBytes && prev.offset < v.offset + bytes) { return vkdnnErrorNotSupported; }
                    }
                    joinMems[i] = v.allocation->memory;
                    joinOffsets[i] = v.offset;
                }
                exec = resolveStream(state, device, views[0].allocation->context);
                return vkdnnSuccess;
            }
            if (p.op == spatialValue(SpatialOperation::ConcatForward) || p.op == spatialValue(SpatialOperation::ConcatBackward)) { p.interleaved = p.position; }
            const auto width = [&](int slot) -> size_t
            {
                if (p.op == SPATIAL_L1_LOSS_MEAN && slot == 2) { return sizeof(float); }
                if (p.op == SPATIAL_INDEXED_CROSS_ENTROPY_FORWARD && slot != 0) { return sizeof(float); }
                if (p.op == SPATIAL_INDEXED_CROSS_ENTROPY_BACKWARD && (slot == 1 || slot == 3)) { return sizeof(float); }
                if (slot >= 2 && (p.op == SPATIAL_ROPE_FORWARD || p.op == SPATIAL_ROPE_BACKWARD || p.op == SPATIAL_PREPEND_TOKEN_FORWARD || p.op == SPATIAL_PREPEND_TOKEN_BACKWARD)) { return sizeof(float); }
                const bool parameter = (slot == 2 && (p.op == spatialValue(SpatialOperation::PReluForward) || p.op == spatialValue(SpatialOperation::PReluBackwardData))) || (slot == 1 && p.op == spatialValue(SpatialOperation::PReluBackwardSlope));
                return bf16 && !parameter ? sizeof(uint16_t) : sizeof(float);
            };
            const int bindings = p.op == spatialValue(SpatialOperation::WarpBackward) ? 5 : 4;
            Pointer ptr[5]{};
            for (int i = 0; i < bindings; ++i)
            {
                if (!elements[i])
                {
                    buffers[i] = buffers[0];
                    continue;
                }
                ptr[i] = locate(state, addresses[i]);
                size_t bytes = elements[i] * width(i);
                if (!fits(ptr[i], bytes) || ptr[i].offset % width(i)) { return vkdnnErrorInvalidValue; }
                if (ptr[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if ((ptr[i].offset + bytes) / width(i) > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (int j = 0; j < i; ++j)
                {
                    if (elements[j] && ptr[i].allocation == ptr[j].allocation && ptr[i].offset < ptr[j].offset + elements[j] * width(j) && ptr[j].offset < ptr[i].offset + bytes) { return vkdnnErrorNotSupported; }
                }
                buffers[i] = ptr[i].allocation->memory;
                if (i == 4) { p.position = uint32_t(ptr[i].offset / width(i)); }
                else
                {
                    p.offset[i] = uint32_t(ptr[i].offset / width(i));
                }
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            if (multiJoin)
            {
                const uint32_t count = p.interleaved;
                // A wider initial tensor followed by equal-width features can be
                // addressed directly with one workgroup per contiguous tile.
                bool dense = count <= 31 && (!p.beta || p.op == spatialValue(SpatialOperation::ConcatForward));
                for (uint32_t i = 0; i <= count; ++i)
                {
                    if (joinOffsets[i] || elements[i] / p.n % (16 / elementBytes) || (i > 2 && elements[i] != elements[2])) { dense = false; }
                }
                if (dense)
                {
                    vkdnnMemory_t all[32];
                    for (uint32_t i = 0; i < 32; ++i) { all[i] = joinMems[i <= count ? i : 0]; }
                    auto fast = p;
                    fast.op = spatialValue(SpatialOperation::ConcatMany);
                    fast.c = p.op == spatialValue(SpatialOperation::ConcatBackward) ? 1 : 0;
                    // The multi-input copy kernel addresses 16-byte blocks. Two BF16 elements occupy each word.
                    if (bf16)
                    {
                        fast.w /= 2;
                        fast.h /= 2;
                        fast.position /= 2;
                        fast.count /= 2;
                    }
                    auto result = spatialBuffers(ctx, all, fast);
                    if (result != vkdnnErrorNotSupported) { return result; }
                }
                uint32_t start = uint32_t(joinOffsets[0] / elementBytes);
                for (uint32_t i = 1; i <= count; i += 3)
                {
                    auto chunk = p;
                    chunk.interleaved = p.position;
                    chunk.offset[0] = start;
                    uint32_t widths[3] = {};
                    vkdnnMemory_t chunkBuffers[4] = { joinMems[0] };
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        if (i + k <= count)
                        {
                            widths[k] = uint32_t(elements[i + k] / p.n);
                            chunk.offset[k + 1] = uint32_t(joinOffsets[i + k] / elementBytes);
                            chunkBuffers[k + 1] = joinMems[i + k];
                        }
                        else
                        {
                            chunkBuffers[k + 1] = chunkBuffers[0];
                        }
                    }
                    chunk.w = widths[0];
                    chunk.h = widths[1];
                    chunk.c = widths[2];
                    chunk.position = chunk.w + chunk.h + chunk.c;
                    chunk.count = chunk.position * p.n;
                    auto status = spatialBuffers(ctx, chunkBuffers, chunk, bf16);
                    if (status != vkdnnSuccess) { return status; }
                    start += chunk.position;
                }
                return vkdnnSuccess;
            }
            if (p.op == spatialValue(SpatialOperation::ApsForward))
            {
                auto phase = p;
                phase.op = spatialValue(SpatialOperation::SpatialNormalize);
                phase.count = p.n;
                auto s = spatialBuffers(ctx, buffers, phase);
                if (s != vkdnnSuccess) { return s; }
            }
            return spatialBuffers(ctx, buffers, p, bf16);
        });
}

#include "basic_training_runtime.h"
#include "matrix_data_loss_runtime.h"

vkdnnError_t runtimeHostScalar(const float* pointer, float& value)
{
    return guarded([&](Runtime& state)
        {
            if (!pointer || locate(state, pointer).allocation) { return vkdnnErrorInvalidValue; }
            value = *pointer;
            return vkdnnSuccess;
        });
}

struct ProductExtra
{
    vkdnnMemory_t memory = nullptr;
    uint32_t offset = 0;
};

template <class Params, class Dispatch>
vkdnnError_t runtimeProduct(int device, const void* a, size_t aBytes, const void* b, size_t bBytes,
    void* c, size_t cBytes, Params params, Dispatch dispatch, const void* extra = nullptr, size_t extraBytes = 0, bool exactAlias = false, size_t inputElementBytes = 4, size_t outputElementBytes = 4, size_t extraElementBytes = 4, ProductExtra* binding = nullptr, RouteAttempt* attempt = nullptr)
{
    vkdnnMemory_t mems[3]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer output = locate(state, c);
            if (!fits(output, cBytes) || output.offset % outputElementBytes) { return vkdnnErrorInvalidValue; }
            if (output.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            Pointer inputs[3] = { output, output, output };
            const void* addresses[3] = { a, b, extra };
            size_t sizes[3] = { aBytes, bBytes, extraBytes };
            for (int i = 0; i < 3; ++i)
            {
                if (!sizes[i]) { continue; }
                inputs[i] = locate(state, addresses[i]);
                const size_t elementBytes = i < 2 ? inputElementBytes : extraElementBytes;
                if (!fits(inputs[i], sizes[i]) || inputs[i].offset % elementBytes) { return vkdnnErrorInvalidValue; }
                if (inputs[i].allocation->device != device) { return vkdnnErrorInvalidDevice; }
                if ((inputs[i].offset + sizes[i]) / elementBytes > UINT32_MAX) { return vkdnnErrorNotSupported; }
                if (exactAlias && i < 2 && inputs[i].allocation == output.allocation
                    && inputs[i].offset == output.offset && sizes[i] == cBytes) { continue; }
                if (inputs[i].allocation == output.allocation && inputs[i].offset < output.offset + cBytes
                    && output.offset < inputs[i].offset + sizes[i]) { return vkdnnErrorNotSupported; }
            }
            if ((output.offset + cBytes) / outputElementBytes > UINT32_MAX
                || (inputs[0].offset + aBytes) / inputElementBytes > UINT32_MAX
                || (inputs[1].offset + bBytes) / inputElementBytes > UINT32_MAX) { return vkdnnErrorNotSupported; }
            params.aOffset = static_cast<uint32_t>(inputs[0].offset / inputElementBytes);
            params.bOffset = static_cast<uint32_t>(inputs[1].offset / inputElementBytes);
            params.cOffset = static_cast<uint32_t>(output.offset / outputElementBytes);
            if (binding && extraBytes)
            {
                binding->memory = inputs[2].allocation->memory;
                binding->offset = uint32_t(inputs[2].offset / extraElementBytes);
            }
            mems[0] = inputs[0].allocation->memory;
            mems[1] = inputs[1].allocation->memory;
            mems[2] = output.allocation->memory;
            exec = resolveStream(state, device, output.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return dispatch(ctx, mems[0], mems[1], mems[2], params);
        },
        attempt);
}

vkdnnError_t runtimeGemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes,
    void* c, size_t cBytes, GemmParams params)
{
    VKDNN_PROFILE_SCOPE("api.gemm.transa." + std::to_string(params.transa));
    return runtimeProduct(device, a, aBytes, b, bBytes, c, cBytes, params, gemmBuffers);
}

vkdnnError_t runtimeBf16Linear(int device, const uint16_t* weight, const uint16_t* input, float* output, const float* bias, GemmParams params, vkdnn::RouteAttempt& attempt)
{
    ProductExtra binding;
    return runtimeProduct(device, weight, size_t(params.m) * params.k * 2, input, size_t(params.n) * params.k * 2, output, size_t(params.m) * params.n * 4, params, [&](auto ctx, auto a, auto b, auto c, const GemmParams& p)
        {
            return bf16LinearBuffers(ctx, a, b, c, binding.memory, p, binding.offset);
        },
        bias, size_t(params.m) * 4, false, 2, 4, 4, &binding, &attempt);
}
vkdnnError_t runtimeBf16Gemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes,
    void* c, size_t cBytes, GemmParams params, bool narrow)
{
    return runtimeProduct(device, a, aBytes, b, bBytes, c, cBytes, params, narrow ? bf16GemmNarrowBuffers : bf16GemmBuffers, nullptr, 0, false, 2, narrow ? 2 : 4);
}

vkdnnError_t runtimeBatchedGemm(int device, const void* a, size_t aBytes, const void* b, size_t bBytes, void* c, size_t cBytes, GemmParams params, uint32_t strideA, uint32_t strideB, uint32_t strideC, int batches)
{
    return runtimeProduct(device, a, aBytes, b, bBytes, c, cBytes, params, [&](auto context, auto first, auto second, auto output, GemmParams slice)
        {
            // Scalar batched products use the general offset loop so zero and
            // nonzero operand strides follow the same address semantics.
            const bool attention = slice.m >= 32 && slice.n >= 32 && slice.k >= 32
                && std::max({ slice.m, slice.n, slice.k }) <= 4096 && std::min({ slice.m, slice.n, slice.k }) <= 160
                && slice.transa + slice.transb <= 1 && slice.alpha != 0 && slice.beta == 0;
            if (attention || useThinBatchedGemm(context, slice) || (slice.m <= 256 && slice.n <= 256 && slice.k <= 256))
            {
                slice.strideA = strideA;
                slice.strideB = strideB;
                slice.strideC = strideC;
                slice.batches = batches;
                return gemmBuffers(context, first, second, output, slice);
            }
            for (int i = 0; i < batches; ++i)
            {
                auto result = gemmBuffers(context, first, second, output, slice);
                if (result != vkdnnSuccess) { return result; }
                slice.aOffset += strideA;
                slice.bOffset += strideB;
                slice.cOffset += strideC;
            }
            return vkdnnSuccess;
        });
}

vkdnnError_t runtimeReduce(int device, const void* x, size_t xBytes, const void* y, size_t yBytes,
    float* result, GemmParams params)
{
    VKDNN_PROFILE_SCOPE("api.reduce");
    vkdnnMemory_t firstMem = nullptr, secondMem = nullptr;
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            if (!result || locate(state, result).allocation) { return vkdnnErrorInvalidValue; }
            auto first = locate(state, x);
            auto second = first;
            if (yBytes) { second = locate(state, y); }
            if (!fits(first, xBytes) || !fits(second, yBytes) || first.offset % 4 || second.offset % 4)
            {
                return vkdnnErrorInvalidValue;
            }
            if (first.allocation->device != device || second.allocation->device != device) { return vkdnnErrorInvalidDevice; }
            if ((first.offset + xBytes) / 4 > UINT32_MAX || (second.offset + yBytes) / 4 > UINT32_MAX)
            {
                return vkdnnErrorNotSupported;
            }
            params.aOffset = static_cast<uint32_t>(first.offset / 4);
            params.bOffset = static_cast<uint32_t>(second.offset / 4);
            firstMem = first.allocation->memory;
            secondMem = second.allocation->memory;
            exec = resolveStream(state, device, first.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return reduceBuffers(ctx, firstMem, secondMem, result, params);
        });
}

vkdnnError_t runtimeCheckPointPanel(int device, const ConvolutionParams& params)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            ContextHandle context;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            return checkPointPanel(context, params);
        });
}

vkdnnError_t runtimeTensorConvBf16(int device, const void* a, size_t aBytes, const void* b, size_t bBytes, void* out, size_t outBytes, ConvolutionParams p, vkdnn::RouteAttempt& attempt)
{
    return runtimeProduct(device, a, aBytes, b, bBytes, out, outBytes, p, tensorConvBf16Buffers, nullptr, 0, false, sizeof(uint16_t), sizeof(uint16_t), 4, nullptr, &attempt);
}
vkdnnError_t runtimeBf16Reduction(int device, const void* x, const void* dy, void* out, const void* saved, ConvolutionParams params, bool backward, vkdnn::RouteAttempt& attempt)
{
    const bool pooling = params.op == CONV_OP_POOL;
    const size_t full = size_t(params.count) * sizeof(uint16_t) * (params.op == CONV_OP_BIAS ? params.n : 1);
    size_t reduced = size_t(params.count) * sizeof(uint16_t);
    if (pooling) { reduced = full / (params.h * params.w) * params.oh * params.ow; }
    return runtimeProduct(device, x, full, dy, backward ? reduced : 0, out, backward ? full : reduced, params, [backward](auto ctx, auto input, auto grad, auto output, const auto& p)
        {
            return bf16ReductionBuffers(ctx, input, grad, output, p, backward);
        },
        saved, backward && pooling ? reduced : 0, params.op == CONV_OP_SOFTMAX_BACKWARD && !backward, 2, 2, 2, nullptr, &attempt);
}
vkdnnError_t runtimeBf16SpatialMean(int device, const void* x, const void* dy, void* out, const void* saved, uint32_t count, uint32_t plane, bool backward, vkdnn::RouteAttempt& attempt)
{
    ConvolutionParams params{};
    params.count = count;
    params.w = plane;
    const size_t full = size_t(count) * sizeof(uint16_t);
    const size_t reduced = full / plane;
    return runtimeProduct(device, x, full, dy, backward ? reduced : 0, out, backward ? full : reduced, params, [backward](auto ctx, auto input, auto grad, auto output, const auto& p)
        {
            return bf16SpatialMeanBuffers(ctx, input, grad, output, p, backward);
        },
        saved, backward ? reduced : 0, false, 2, 2, 2, nullptr, &attempt);
}

vkdnnError_t runtimeBf16SoftmaxGradient(int device, const void* y, const void* dy, void* dx, ConvolutionParams params, vkdnn::RouteAttempt& attempt)
{
    // Adjacent BF16 pairs occupy one word. runtimeProduct supplies word offsets.
    const size_t bytes = size_t(params.count) * sizeof(uint16_t);
    return runtimeProduct(device, y, bytes, dy, bytes, dx, bytes, params, bf16SoftmaxGradientBuffers, nullptr, 0, false, 4, 4, 4, nullptr, &attempt);
}

vkdnnError_t runtimeConvolution(int device, const void* x, size_t xBytes, const void* w, size_t wBytes,
    void* y, size_t yBytes, ConvolutionParams params, const void* extra, size_t extraBytes,
    std::vector<std::pair<uint32_t, double>>* timings, bool fastFind, bool bestOnly, bool forwardTuning)
{
    VKDNN_PROFILE_SCOPE("api.convolution." + std::to_string(params.op));
    bool exactAlias = params.op == CONV_OP_ELEMENTWISE && params.w == params.ow && params.h == params.oh
        && params.c == params.k;
    auto execute = [&](auto context, auto input, auto weights, auto output, const ConvolutionParams& parameters)
    {
        return convolutionBuffers(context, input, weights, output, parameters, timings, fastFind, bestOnly, forwardTuning);
    };
    return runtimeProduct(device, x, xBytes, w, wBytes, y, yBytes, params, execute, extra, extraBytes, exactAlias);
}

vkdnnError_t vkGetDevice(int* device)
{
    if (!device) { return vkdnnErrorInvalidValue; }
    return guarded([&](Runtime&)
        {
            auto status = validateDevice(currentDevice);
            if (status == vkdnnSuccess) { *device = currentDevice; }
            return status;
        });
}

vkdnnError_t vkSetExecutionMode(vkdnnExecutionMode mode)
{
    if (mode != vkdnnExecutionSynchronous && mode != vkdnnExecutionAsynchronous) { return vkdnnErrorInvalidValue; }
    return guarded([&](Runtime& state)
        {
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            return setExecutionMode(context, mode);
        });
}

#ifdef VKDNN_WINDOW_TIMING
vkdnnError_t vkDiagnosticWindowBegin(void)
{
    return guarded([](Runtime& state)
        {
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            return windowBegin(context);
        });
}

vkdnnError_t vkDiagnosticWindowEnd(double* microseconds)
{
    if (!microseconds) { return vkdnnErrorInvalidValue; }
    return guarded([&](Runtime& state)
        {
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            return windowEnd(context, microseconds);
        });
}
#endif

vkdnnError_t vkStreamCreate(vkdnnStream_t* stream)
{
    if (!stream) { return vkdnnErrorInvalidValue; }
    return guarded([&](Runtime& state)
        {
            ContextHandle primary = nullptr;
            auto status = contextFor(state, primary);
            if (status != vkdnnSuccess) { return status; }
            ContextHandle child = nullptr;
            status = createStreamContext(primary, &child);
            if (status != vkdnnSuccess) { return status; }
            auto st = std::make_unique<vkdnnStream>();
            st->context = child;
            st->device = currentDevice;
            auto raw = st.get();
            state.streams.insert(raw);
            *stream = st.release();
            return vkdnnSuccess;
        });
}

vkdnnError_t vkStreamDestroy(vkdnnStream_t stream)
{
    if (!stream) { return vkdnnSuccess; }
    ContextHandle child = nullptr;
    auto status = guarded([&](Runtime& state)
        {
            if (!state.streams.erase(stream)) { return vkdnnErrorInvalidValue; }
            if (currentStream == stream) { currentStream = nullptr; }
            child = stream->context;
            return vkdnnSuccess;
        });
    if (status != vkdnnSuccess) { return status; }
    {
        std::lock_guard<std::mutex> lock(stream->mutex);
        status = destroyStreamContext(child);
    }
    delete stream;
    return status;
}

vkdnnError_t vkSetCurrentStream(vkdnnStream_t stream)
{
    if (!stream)
    {
        currentStream = nullptr;
        return vkdnnSuccess;
    }
    return guarded([&](Runtime& state)
        {
            if (!state.streams.count(stream)) { return vkdnnErrorInvalidValue; }
            currentStream = stream;
            return vkdnnSuccess;
        });
}

vkdnnError_t vkStreamSynchronize(vkdnnStream_t stream)
{
    VKDNN_PROFILE_SCOPE("api.stream_synchronize");
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (stream)
            {
                if (!state.streams.count(stream)) { return vkdnnErrorInvalidValue; }
                exec = { stream->context, &stream->mutex };
                return vkdnnSuccess;
            }
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            exec = resolveStream(state, currentDevice, context);
            return vkdnnSuccess;
        },
        [](ContextHandle ctx)
        {
            return synchronizeContext(ctx);
        });
}

vkdnnError_t vkStreamQuery(vkdnnStream_t stream)
{
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (stream)
            {
                if (!state.streams.count(stream)) { return vkdnnErrorInvalidValue; }
                exec = { stream->context, &stream->mutex };
                return vkdnnSuccess;
            }
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            exec = resolveStream(state, currentDevice, context);
            return vkdnnSuccess;
        },
        [](ContextHandle ctx)
        {
            return queryContext(ctx);
        });
}

vkdnnError_t vkDeviceSynchronize(void)
{
    VKDNN_PROFILE_SCOPE("api.synchronize");
    try
    {
        std::vector<StreamExec> targets;
        {
            auto& state = runtime();
            std::lock_guard<std::mutex> lock(state.mutex);
            ContextHandle primary = nullptr;
            auto status = contextFor(state, primary);
            if (status != vkdnnSuccess) { return status; }
            auto& defMtx = state.defaultStreamMutexes[currentDevice];
            if (!defMtx) { defMtx = std::make_unique<std::mutex>(); }
            targets.push_back({ primary, defMtx.get() });
            for (auto st : state.streams)
            {
                if (st->device == currentDevice)
                {
                    targets.push_back({ st->context, &st->mutex });
                }
            }
        }
        vkdnnError_t finalStatus = vkdnnSuccess;
        for (auto& t : targets)
        {
            std::lock_guard<std::mutex> slock(*t.mutex);
            auto status = synchronizeContext(t.context);
            if (finalStatus == vkdnnSuccess && status != vkdnnSuccess) { finalStatus = status; }
        }
        return finalStatus;
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

vkdnnError_t vkDeviceReset(void)
{
    return guarded([](Runtime& state)
        {
            auto status = validateDevice(currentDevice);
            if (status != vkdnnSuccess) { return status; }
            auto context = state.contexts.find(currentDevice);
            if (context == state.contexts.end()) { return vkdnnSuccess; }
            for (auto it = state.streams.begin(); it != state.streams.end();)
            {
                if ((*it)->device == currentDevice)
                {
                    auto st = *it;
                    if (currentStream == st) { currentStream = nullptr; }
                    destroyStreamContext(st->context);
                    delete st;
                    it = state.streams.erase(it);
                }
                else
                {
                    ++it;
                }
            }
            status = synchronizeContext(context->second);
            if (status != vkdnnSuccess && status != vkdnnErrorDeviceLost) { return status; }
            for (auto entry = state.allocations.begin(); entry != state.allocations.end();)
            {
                if (entry->second.device != currentDevice)
                {
                    ++entry;
                    continue;
                }
                if (!releaseAddress(reinterpret_cast<void*>(entry->first), entry->second.reserved))
                {
                    return vkdnnErrorUnknown;
                }
                auto freed = freeMemory(context->second, entry->second.memory);
                if (freed != vkdnnSuccess) { return freed; }
                entry = state.allocations.erase(entry);
            }
            auto destroyed = destroyContext(context->second);
            if (destroyed == vkdnnSuccess || destroyed == vkdnnErrorDeviceLost) { state.contexts.erase(context); }
            if (destroyed != vkdnnSuccess) { return destroyed; }
            return status;
        });
}

vkdnnError_t vkMalloc(void** devPtr, size_t size)
{
    VKDNN_PROFILE_SCOPE("api.malloc");
    if (!devPtr || size > std::numeric_limits<size_t>::max() - 65536) { return vkdnnErrorInvalidValue; }
    if (!size)
    {
        *devPtr = nullptr;
        return vkdnnSuccess;
    }
    return guarded([&](Runtime& state)
        {
            ContextHandle context = nullptr;
            auto status = contextFor(state, context);
            if (status != vkdnnSuccess) { return status; }
            size_t reserved = size + 65536;
            void* address = reserveAddress(reserved);
            if (!address) { return vkdnnErrorMemoryAllocation; }
            // Allocate the registry node before allocating GPU memory.
            decltype(state.allocations)::iterator entry;
            try
            {
                entry = state.allocations.emplace(reinterpret_cast<uintptr_t>(address),
                                             Allocation{ context, nullptr, size, reserved, currentDevice })
                            .first;
            } catch (const std::bad_alloc&)
            {
                if (!releaseAddress(address, reserved)) { return vkdnnErrorUnknown; }
                return vkdnnErrorMemoryAllocation;
            }
            status = allocateMemory(context, &entry->second.memory, size);
            if (status != vkdnnSuccess)
            {
                state.allocations.erase(entry);
                if (!releaseAddress(address, reserved)) { return vkdnnErrorUnknown; }
                return status;
            }
            *devPtr = address;
            return vkdnnSuccess;
        });
}

vkdnnError_t vkFree(void* devPtr)
{
    VKDNN_PROFILE_SCOPE("api.free");
    if (!devPtr) { return vkdnnSuccess; }
    std::vector<StreamExec> targets;
    auto checkStatus = guarded([&](Runtime& state)
        {
            auto entry = state.allocations.find(reinterpret_cast<uintptr_t>(devPtr));
            if (entry == state.allocations.end()) { return vkdnnErrorInvalidValue; }
            const int targetDevice = entry->second.device;
            for (auto* st : state.streams)
            {
                if (st && st->device == targetDevice)
                {
                    targets.push_back({ st->context, &st->mutex });
                }
            }
            return vkdnnSuccess;
        });
    if (checkStatus != vkdnnSuccess) { return checkStatus; }
    for (auto& target : targets)
    {
        std::lock_guard<std::mutex> streamLock(*target.mutex);
        auto syncStatus = synchronizeContext(target.context);
        if (syncStatus != vkdnnSuccess) { return syncStatus; }
    }
    return guarded([&](Runtime& state)
        {
            auto entry = state.allocations.find(reinterpret_cast<uintptr_t>(devPtr));
            if (entry == state.allocations.end()) { return vkdnnErrorInvalidValue; }
            if (!releaseAddress(devPtr, entry->second.reserved)) { return vkdnnErrorUnknown; }
            auto status = freeMemory(entry->second.context, entry->second.memory);
            if (status == vkdnnSuccess) { state.allocations.erase(entry); }
            return status;
        });
}

static vkdnnError_t copy1D(void* dst, const void* src, size_t count, enum vkdnnMemcpyKind kind, bool asynchronous, vkdnnStream_t stream)
{
    VKDNN_PROFILE_SCOPE("api.memcpy." + std::to_string(kind));
    if (kind < vkdnnMemcpyHostToHost || kind > vkdnnMemcpyDefault) { return vkdnnErrorInvalidMemcpyDirection; }
    if (!count) { return vkdnnSuccess; }
    if (!dst || !src) { return vkdnnErrorInvalidValue; }
    vkdnnMemcpyKind inferred = vkdnnMemcpyHostToHost;
    vkdnnMemory_t dstMem = nullptr, srcMem = nullptr;
    size_t dstOff = 0, srcOff = 0;
    bool h2hDone = false;
    auto status = runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            auto destination = locate(state, dst);
            auto source = locate(state, src);
            if (stream && !state.streams.count(stream)) { return vkdnnErrorInvalidValue; }
            bool dstDevice = destination.allocation != nullptr;
            bool srcDevice = source.allocation != nullptr;
            if ((dstDevice && !fits(destination, count)) || (srcDevice && !fits(source, count)))
            {
                return vkdnnErrorInvalidValue;
            }
            if (dstDevice && srcDevice) { inferred = vkdnnMemcpyDeviceToDevice; }
            else if (dstDevice) { inferred = vkdnnMemcpyHostToDevice; }
            else if (srcDevice) { inferred = vkdnnMemcpyDeviceToHost; }
            if (kind != vkdnnMemcpyDefault && kind != inferred) { return vkdnnErrorInvalidMemcpyDirection; }
            if (inferred == vkdnnMemcpyHostToHost)
            {
                uintptr_t d = reinterpret_cast<uintptr_t>(dst);
                uintptr_t s = reinterpret_cast<uintptr_t>(src);
                if (count > std::numeric_limits<uintptr_t>::max() - d || count > std::numeric_limits<uintptr_t>::max() - s)
                {
                    return vkdnnErrorInvalidValue;
                }
                if (d < s + count && s < d + count) { return vkdnnErrorInvalidValue; }
                std::memcpy(dst, src, count);
                h2hDone = true;
                return vkdnnErrorNotSupported;
            }
            if (inferred == vkdnnMemcpyDeviceToDevice && destination.allocation->device != source.allocation->device)
            {
                return vkdnnErrorNotSupported;
            }
            const auto* owner = dstDevice ? destination.allocation : source.allocation;
            if (dstDevice)
            {
                dstMem = destination.allocation->memory;
                dstOff = destination.offset;
            }
            if (srcDevice)
            {
                srcMem = source.allocation->memory;
                srcOff = source.offset;
            }
            if (stream)
            {
                if (stream->device != owner->device) { return vkdnnErrorInvalidValue; }
                exec = { stream->context, &stream->mutex };
            }
            else
            {
                exec = resolveStream(state, owner->device, owner->context);
            }
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            if (inferred == vkdnnMemcpyHostToDevice) { return copyHtoD(ctx, dstMem, dstOff, src, count, asynchronous); }
            if (inferred == vkdnnMemcpyDeviceToHost) { return copyDtoH(ctx, dst, srcMem, srcOff, count); }
            return copyDtoD(ctx, dstMem, dstOff, srcMem, srcOff, count);
        });
    return h2hDone ? vkdnnSuccess : status;
}

vkdnnError_t vkMemcpy(void* dst, const void* src, size_t count, enum vkdnnMemcpyKind kind)
{
    return copy1D(dst, src, count, kind, false, nullptr);
}

vkdnnError_t vkMemcpyAsync(void* dst, const void* src, size_t count, enum vkdnnMemcpyKind kind, vkdnnStream_t stream)
{
    return copy1D(dst, src, count, kind, true, stream);
}

static vkdnnError_t copy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum vkdnnMemcpyKind kind, bool asynchronous, vkdnnStream_t explicitStream = nullptr)
{
    if (kind != vkdnnMemcpyDeviceToDevice && kind != vkdnnMemcpyDefault) { return vkdnnErrorInvalidMemcpyDirection; }
    if (!width || !height) { return vkdnnSuccess; }
    if (!dst || !src || width > dpitch || width > spitch || height > UINT32_MAX) { return vkdnnErrorInvalidValue; }
    size_t limit = std::numeric_limits<size_t>::max();
    if (height - 1 > (limit - width) / dpitch || height - 1 > (limit - width) / spitch) { return vkdnnErrorInvalidValue; }
    size_t dstBytes = (height - 1) * dpitch + width;
    size_t srcBytes = (height - 1) * spitch + width;
    vkdnnMemory_t dstMem = nullptr, srcMem = nullptr;
    size_t dstOff = 0, srcOff = 0;
    GemmParams params{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            auto destination = locate(state, dst);
            auto source = locate(state, src);
            if (!fits(destination, dstBytes) || !fits(source, srcBytes)) { return vkdnnErrorInvalidValue; }
            if (destination.allocation->device != source.allocation->device) { return vkdnnErrorNotSupported; }
            if (destination.allocation == source.allocation && destination.offset < source.offset + srcBytes && source.offset < destination.offset + dstBytes) { return vkdnnErrorInvalidValue; }
            if ((destination.offset | source.offset | dpitch | spitch | width) % 4) { return vkdnnErrorNotSupported; }
            if (asynchronous)
            {
                if ((destination.offset + dstBytes) / 4 > UINT32_MAX || (source.offset + srcBytes) / 4 > UINT32_MAX
                    || dpitch / 4 > UINT32_MAX || spitch / 4 > UINT32_MAX) { return vkdnnErrorNotSupported; }
                params.transa = GEMM_OP_COPY;
                params.m = static_cast<uint32_t>(width / 4);
                params.n = static_cast<uint32_t>(height);
                params.lda = static_cast<uint32_t>(spitch / 4);
                params.ldc = static_cast<uint32_t>(dpitch / 4);
                params.aOffset = static_cast<uint32_t>(source.offset / 4);
                params.cOffset = static_cast<uint32_t>(destination.offset / 4);
            }
            dstMem = destination.allocation->memory;
            srcMem = source.allocation->memory;
            dstOff = destination.offset;
            srcOff = source.offset;
            if (explicitStream)
            {
                if (!state.streams.count(explicitStream) || explicitStream->device != destination.allocation->device)
                {
                    return vkdnnErrorInvalidValue;
                }
                exec = { explicitStream->context, &explicitStream->mutex };
            }
            else
            {
                exec = resolveStream(state, destination.allocation->device, destination.allocation->context);
            }
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            if (asynchronous)
            {
                return gemmBuffers(ctx, srcMem, srcMem, dstMem, params);
            }
            return copyDtoD2D(ctx, dstMem, dstOff, dpitch, srcMem, srcOff, spitch, width, height);
        });
}

vkdnnError_t vkMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum vkdnnMemcpyKind kind)
{
    return copy2D(dst, dpitch, src, spitch, width, height, kind, false);
}

vkdnnError_t vkMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum vkdnnMemcpyKind kind, vkdnnStream_t stream)
{
    return copy2D(dst, dpitch, src, spitch, width, height, kind, true, stream);
}

ScopedExecutionContext::ScopedExecutionContext(int device, vkdnnStream_t stream) : previousDevice(currentDevice), previousStream(currentStream), active(stream != nullptr)
{
    if (active)
    {
        currentDevice = device;
        currentStream = stream;
    }
}

ScopedExecutionContext::~ScopedExecutionContext()
{
    if (active)
    {
        currentDevice = previousDevice;
        currentStream = previousStream;
    }
}

vkdnnStream_t currentExecutionStream()
{
    return currentStream;
}

vkdnnError_t validateStreamForDevice(vkdnnStream_t stream, int device)
{
    if (!stream) { return vkdnnSuccess; }
    return guarded([&](Runtime& state)
        {
            if (!state.streams.count(stream)) { return vkdnnErrorInvalidValue; }
            if (stream->device != device) { return vkdnnErrorInvalidDevice; }
            return vkdnnSuccess;
        });
}

vkdnnError_t vkMemset(void* devPtr, int value, size_t count)
{
    VKDNN_PROFILE_SCOPE("api.memset");
    if (!count) { return vkdnnSuccess; }
    if (!devPtr) { return vkdnnErrorInvalidValue; }
    vkdnnMemory_t mem = nullptr;
    size_t off = 0;
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            auto pointer = locate(state, devPtr);
            if (!fits(pointer, count)) { return vkdnnErrorInvalidValue; }
            mem = pointer.allocation->memory;
            off = pointer.offset;
            exec = resolveStream(state, pointer.allocation->device, pointer.allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            return setMemory(ctx, mem, off, value, count);
        });
}

#include "absmax_runtime.h"
#include "training_steps_runtime.h"

#include "indexing_runtime.h"
#include "local_attention_runtime.h"
#include "moe_runtime.h"
#include "roi_align_runtime.h"
#include "routing_embedding_runtime.h"
#include "training_runtime.h"
