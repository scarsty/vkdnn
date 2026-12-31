#include "../core/convolution_routes.h"
#include "../core/matrix_data_loss_internal.h"
#include "../core/training_steps_internal.h"
#include "vkdnn/vkdnn.h"
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <unordered_set>

struct vkdnnDnnContext
{
    int device = 0;
    uint32_t vendorId = 0;
    bool fastFind = false;
    bool forwardTuning = true;
    vkdnnStream_t stream = nullptr;
    std::mutex workspaceMutex;
    vkdnn::DeviceScratch buffers[8];
};
struct vkdnnTensorStruct
{
    uint32_t n = 0, c = 0, h = 0, w = 0, count = 0;
    vkdnnDataType_t type = VKDNN_DATA_FLOAT;
};
struct vkdnnActivationStruct
{
    bool initialized = false;
    vkdnnNanPropagation_t nan = VKDNN_NOT_PROPAGATE_NAN;
    vkdnnActivationMode_t mode = VKDNN_ACTIVATION_RELU;
    float coef = 0;
};
struct vkdnnFilterStruct
{
    uint32_t k = 0, c = 0, h = 0, w = 0, count = 0;
    vkdnnDataType_t type = VKDNN_DATA_FLOAT;
};
struct vkdnnConvolutionStruct
{
    bool initialized = false;
    uint32_t ph = 0, pw = 0, sh = 1, sw = 1, dh = 1, dw = 1, groups = 1;
    vkdnnConvolutionMode_t mode = VKDNN_CROSS_CORRELATION;
};
struct vkdnnPoolingStruct
{
    bool initialized = false;
    vkdnnPoolingMode_t mode = VKDNN_POOLING_MAX;
    vkdnnNanPropagation_t nan = VKDNN_NOT_PROPAGATE_NAN;
    uint32_t kh = 0, kw = 0, ph = 0, pw = 0, sh = 0, sw = 0;
};
struct vkdnnOpTensorStruct
{
    bool initialized = false;
    vkdnnOpTensorOp_t op = VKDNN_OP_TENSOR_ADD;
    vkdnnNanPropagation_t nan = VKDNN_NOT_PROPAGATE_NAN;
};

namespace
{
std::shared_mutex mutex;
std::unordered_set<vkdnnHandle_t> handles;
std::unordered_set<vkdnnTensorDescriptor_t> tensors;
std::unordered_set<vkdnnActivationDescriptor_t> activations;
std::unordered_set<vkdnnPoolingDescriptor_t> pools;
std::unordered_set<vkdnnFilterDescriptor_t> filters;
std::unordered_set<vkdnnConvolutionDescriptor_t> convolutions;
std::unordered_set<vkdnnOpTensorDescriptor_t> tensorOps;

template <class F>
vkdnnStatus_t guarded(F function)
{
    try
    {
        std::shared_lock<std::shared_mutex> lock(mutex);
        return function();
    } catch (const std::bad_alloc&) { return VKDNN_STATUS_ALLOC_FAILED; } catch (...)
    {
        return VKDNN_STATUS_INTERNAL_ERROR;
    }
}
template <class F>
vkdnnStatus_t guarded(vkdnnHandle_t handle, F function)
{
    try
    {
        std::shared_lock<std::shared_mutex> lock(mutex);
        if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
        ScopedExecutionContext scope(handle->device, handle->stream);
        return function();
    } catch (const std::bad_alloc&) { return VKDNN_STATUS_ALLOC_FAILED; } catch (...)
    {
        return VKDNN_STATUS_INTERNAL_ERROR;
    }
}
template <class F>
vkdnnStatus_t guardedExclusive(F function)
{
    try
    {
        std::unique_lock<std::shared_mutex> lock(mutex);
        return function();
    } catch (const std::bad_alloc&) { return VKDNN_STATUS_ALLOC_FAILED; } catch (...)
    {
        return VKDNN_STATUS_INTERNAL_ERROR;
    }
}
template <class T>
vkdnnStatus_t create(T** output, std::unordered_set<T*>& registry)
{
    if (!output)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    auto object = new T{};
    try
    {
        registry.insert(object);
    } catch (...)
    {
        delete object;
        throw;
    }
    *output = object;
    return VKDNN_STATUS_SUCCESS;
}
template <class T>
vkdnnStatus_t destroy(T* object, std::unordered_set<T*>& registry)
{
    if (!registry.erase(object))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    delete object;
    return VKDNN_STATUS_SUCCESS;
}
bool tensor(vkdnnTensorDescriptor_t t) { return tensors.count(t) && t->count; }
bool nanOption(vkdnnNanPropagation_t n) { return n == VKDNN_NOT_PROPAGATE_NAN || n == VKDNN_PROPAGATE_NAN; }
bool equal(vkdnnTensorDescriptor_t x, vkdnnTensorDescriptor_t y)
{
    return x->type == y->type && x->n == y->n && x->c == y->c && x->h == y->h && x->w == y->w;
}
vkdnnStatus_t mapStatus(vkdnnError_t status)
{
    switch (status)
    {
    case vkdnnSuccess: return VKDNN_STATUS_SUCCESS;
    case vkdnnErrorMemoryAllocation: return VKDNN_STATUS_ALLOC_FAILED;
    case vkdnnErrorInvalidValue:
    case vkdnnErrorInvalidDevice: return VKDNN_STATUS_BAD_PARAM;
    case vkdnnErrorNoDevice: return VKDNN_STATUS_NOT_INITIALIZED;
    case vkdnnErrorNotSupported: return VKDNN_STATUS_NOT_SUPPORTED;
    default: return VKDNN_STATUS_EXECUTION_FAILED;
    }
}
// The descriptor API stores activations in BF16. Existing FP32 kernels operate on
// stream-ordered temporary views. Only the final write rounds the accumulated result.
struct TensorInput
{
    const void* data;
    size_t count;
};

template <class F>
vkdnnError_t tensorCompute(vkdnnHandle_t handle, vkdnnDataType_t type, TensorInput a, TensorInput b, TensorInput extra,
    void* output, size_t count, float beta, bool allowAlias, F compute, bool wideOutput = false)
{
    if (type == VKDNN_DATA_FLOAT) { return compute(a.data, b.data, extra.data, output); }
    auto valid = validateTensorBuffer(handle->device, output, count * (wideOutput ? sizeof(float) : sizeof(uint16_t)), wideOutput ? sizeof(float) : sizeof(uint16_t));
    if (valid != vkdnnSuccess) { return valid; }
    std::lock_guard<std::mutex> lock(handle->workspaceMutex);
    const TensorInput views[] = { a, b, extra, { output, count } };
    const uintptr_t destination = reinterpret_cast<uintptr_t>(output);
    const size_t outputBytes = count * (wideOutput ? sizeof(float) : sizeof(uint16_t));
    for (size_t i = 0; i < (wideOutput ? 3 : 4); ++i)
    {
        const auto& view = views[i];
        if (!view.count) { continue; }
        const uintptr_t start = reinterpret_cast<uintptr_t>(view.data);
        if (!start || start % sizeof(uint16_t)) { return vkdnnErrorInvalidValue; }
        if (i < 3 && start < destination + outputBytes && destination < start + view.count * sizeof(uint16_t)
            && !(allowAlias && start == destination && view.count == count)) { return vkdnnErrorNotSupported; }
        auto& buffer = handle->buffers[i];
        auto allocation = buffer.reserve(view.count * sizeof(float));
        if (allocation != vkdnnSuccess) { return allocation; }
        if (i == 3 && beta == 0) { continue; }
        auto status = runtimeConvertData(handle->device, view.count, view.data, type, buffer.data, VKDNN_DATA_FLOAT);
        if (status != vkdnnSuccess) { return status; }
    }
    auto* buffers = handle->buffers;
    if (wideOutput) { return compute(buffers[0].data, buffers[1].data, buffers[2].data, output); }
    auto status = compute(buffers[0].data, buffers[1].data, buffers[2].data, buffers[3].data);
    if (status != vkdnnSuccess) { return status; }
    return runtimeConvertData(handle->device, count, buffers[3].data, VKDNN_DATA_FLOAT, output, type);
}

template <class Params>
bool isSpatialMean(const Params& p)
{
    return p.mode != VKDNN_POOLING_MAX && p.nan == VKDNN_NOT_PROPAGATE_NAN && !p.ph && !p.pw
        && p.kh == p.h && p.kw == p.w && p.alpha == 1 && p.beta == 0;
}

vkdnnStatus_t execute(vkdnnHandle_t handle, const void* alpha, vkdnnTensorDescriptor_t xd, const void* x,
    const void* beta, vkdnnTensorDescriptor_t yd, void* y, ComputeParams p, bool allowExactInPlace = false)
{
    if (!handles.count(handle))
    {
        return VKDNN_STATUS_NOT_INITIALIZED;
    }
    ScopedExecutionContext scope(handle->device, handle->stream);
    if (!tensor(xd) || !tensor(yd) || xd->type != yd->type)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    auto scalar = runtimeHostScalar(static_cast<const float*>(alpha), p.alpha);
    if (scalar != vkdnnSuccess) { return mapStatus(scalar); }
    scalar = runtimeHostScalar(static_cast<const float*>(beta), p.beta);
    if (scalar != vkdnnSuccess) { return mapStatus(scalar); }
    p.n = xd->n;
    p.c = xd->c;
    p.h = xd->h;
    p.w = xd->w;
    p.oh = yd->h;
    p.ow = yd->w;
    p.outputC = yd->c;
    if (p.op < COMPUTE_SOFTMAX_FORWARD || p.op == COMPUTE_ELEMENTWISE || p.op == COMPUTE_SET_TENSOR)
    {
        p.count = yd->count;
    }
    else if (p.mode == VKDNN_SOFTMAX_MODE_INSTANCE)
    {
        // Softmax count denotes independent reductions, not scalar output elements.
        p.count = xd->n;
    }
    else
    {
        p.count = xd->n * xd->h * xd->w;
    }
    size_t xBytes = size_t(xd->count) * 4;
    if (p.op == COMPUTE_SET_TENSOR) { xBytes = 0; }
    if ((p.op == COMPUTE_ACTIVATION_FORWARD || p.op == COMPUTE_ELEMENTWISE) && p.alpha == 0) { xBytes = 0; }
    if (xd->type == VKDNN_DATA_BFLOAT16 && p.op == COMPUTE_POOLING_FORWARD && isSpatialMean(p))
    {
        const auto result = runtimeBf16SpatialMean(handle->device, x, nullptr, y, nullptr, xd->count, p.h * p.w, false);
        if (result != vkdnnErrorNotSupported) { return mapStatus(result); }
    }
    if (xd->type == VKDNN_DATA_BFLOAT16 && p.alpha == 1 && p.beta == 0 && vkdnn::isNvidiaVendor(handle->vendorId)
        && ((p.op == COMPUTE_POOLING_FORWARD && p.nan == VKDNN_NOT_PROPAGATE_NAN) || p.op == COMPUTE_SOFTMAX_FORWARD || p.op == COMPUTE_SOFTMAX_LOG_FORWARD))
    {
        ConvolutionParams q{};
        q.op = p.op == COMPUTE_POOLING_FORWARD ? CONV_OP_POOL : CONV_OP_SOFTMAX_BACKWARD;
        q.count = xd->count;
        q.n = xd->n;
        q.c = xd->c;
        q.h = p.h;
        q.w = p.w;
        q.oh = p.oh;
        q.ow = p.ow;
        q.kh = p.kh;
        q.kw = p.kw;
        q.sh = p.sh;
        q.sw = p.sw;
        q.ph = p.ph;
        q.pw = p.pw;
        q.mode = p.mode;
        q.nan = p.nan;
        const auto result = runtimeBf16Reduction(handle->device, x, nullptr, y, nullptr, q, false);
        if (result != vkdnnErrorNotSupported) { return mapStatus(result); }
    }
    if (p.op == COMPUTE_ACTIVATION_FORWARD && xd->type == VKDNN_DATA_BFLOAT16
        && p.mode != VKDNN_ACTIVATION_SIN_STEP && p.alpha == 1 && p.beta == 0 && p.count % 4 == 0
        && vkdnn::isNvidiaVendor(handle->vendorId)
        && (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) % 8 == 0)
    {
        return mapStatus(runtimeCompute(handle->device, x, xBytes / 2, y, xBytes / 2, p, allowExactInPlace, true));
    }
    const bool alias = allowExactInPlace || p.op == COMPUTE_SOFTMAX_FORWARD || p.op == COMPUTE_SOFTMAX_LOG_FORWARD || p.op == COMPUTE_POWER;
    return mapStatus(tensorCompute(handle, xd->type, { x, xBytes / sizeof(float) }, {}, {}, y, yd->count, p.beta, alias,
        [&](const void* src, const void*, const void*, void* dst)
        {
            return runtimeCompute(handle->device, src, xBytes, dst, size_t(yd->count) * 4, p, allowExactInPlace);
        }));
}
vkdnnStatus_t convolutionShape(vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t x,
    vkdnnFilterDescriptor_t f, int& h, int& w)
{
    if (!convolutions.count(p) || !p->initialized || !tensor(x) || !filters.count(f) || !f->count)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    if (x->count > INT_MAX / 4) { return VKDNN_STATUS_NOT_SUPPORTED; }
    if (x->c % p->groups || f->k % p->groups || x->c / p->groups != f->c)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    int64_t eh = int64_t(p->dh) * (f->h - 1) + 1;
    int64_t ew = int64_t(p->dw) * (f->w - 1) + 1;
    int64_t hh = int64_t(x->h) + 2 * int64_t(p->ph);
    int64_t ww = int64_t(x->w) + 2 * int64_t(p->pw);
    if (eh > hh || ew > ww) { return VKDNN_STATUS_BAD_PARAM; }
    // Coordinates are signed 32-bit in the shader, including the last dilated tap.
    if (hh > INT_MAX || ww > INT_MAX || eh > INT_MAX || ew > INT_MAX)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    hh = (hh - eh) / p->sh + 1;
    ww = (ww - ew) / p->sw + 1;
    uint64_t count = uint64_t(x->n) * f->k;
    if (count > INT_MAX / 4 || count * hh > INT_MAX / 4 || count * hh * ww > INT_MAX / 4)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    h = int(hh);
    w = int(ww);
    return VKDNN_STATUS_SUCCESS;
}
vkdnnStatus_t convolutionOutput(vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t x,
    vkdnnFilterDescriptor_t f, vkdnnTensorDescriptor_t y)
{
    int h, w;
    auto s = convolutionShape(p, x, f, h, w);
    if (s != VKDNN_STATUS_SUCCESS) { return s; }
    if (!tensor(y) || x->type != f->type || x->type != y->type || y->n != x->n || y->c != f->k || y->h != uint32_t(h) || y->w != uint32_t(w))
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    return VKDNN_STATUS_SUCCESS;
}
bool outputDim(vkdnnPoolingDescriptor_t p, vkdnnTensorDescriptor_t x, int& h, int& w)
{
    int64_t hh = int64_t(x->h) + 2 * int64_t(p->ph) - p->kh;
    int64_t ww = int64_t(x->w) + 2 * int64_t(p->pw) - p->kw;
    if (int64_t(x->h) + 2 * int64_t(p->ph) > INT_MAX || int64_t(x->w) + 2 * int64_t(p->pw) > INT_MAX)
    {
        return false;
    }
    if (hh < 0 || ww < 0)
    {
        return false;
    }
    hh = hh / p->sh + 1;
    ww = ww / p->sw + 1;
    if (hh > INT_MAX || ww > INT_MAX)
    {
        return false;
    }
    h = int(hh);
    w = int(ww);
    return true;
}
ConvolutionParams backwardParams(vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f,
    vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t y, uint32_t op)
{
    ConvolutionParams q{};
    q.op = op;
    q.n = x->n;
    q.c = x->c;
    q.h = x->h;
    q.w = x->w;
    q.k = f->k;
    q.fc = f->c;
    q.kh = f->h;
    q.kw = f->w;
    q.oh = y->h;
    q.ow = y->w;
    q.ph = p->ph;
    q.pw = p->pw;
    q.sh = p->sh;
    q.sw = p->sw;
    q.dh = p->dh;
    q.dw = p->dw;
    q.groups = p->groups;
    q.mode = p->mode;
    return q;
}
vkdnnStatus_t executeConvolutionParams(vkdnnHandle_t handle, vkdnnDataType_t type, const void* alpha, const void* beta,
    const void* a, size_t ab, const void* b, size_t bb, void* out, size_t bytes, ConvolutionParams q,
    const void* extra = nullptr, size_t extraBytes = 0, std::vector<std::pair<uint32_t, double>>* timings = nullptr, bool bestOnly = false)
{
    auto s = runtimeHostScalar(static_cast<const float*>(alpha), q.alpha);
    if (s != vkdnnSuccess) { return mapStatus(s); }
    s = runtimeHostScalar(static_cast<const float*>(beta), q.beta);
    if (s != vkdnnSuccess) { return mapStatus(s); }
    if (q.alpha == 0)
    {
        ab = 0;
        bb = 0;
        extraBytes = 0;
    }
    if (q.alpha == 0 && q.op == CONV_OP_DIRECT && q.kh == 5 && q.nan == CONV_ALGO_FORWARD_WINOGRAD) { q.nan = CONV_ALGO_DIRECT; }
    if (type == VKDNN_DATA_BFLOAT16 && q.op == CONV_OP_BIAS && q.oh == 1 && q.ow == 1 && q.alpha == 1 && q.beta == 0 && vkdnn::isNvidiaVendor(handle->vendorId))
    {
        const auto status = runtimeBf16Reduction(handle->device, a, nullptr, out, nullptr, q, false);
        if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
    }
    if (type == VKDNN_DATA_BFLOAT16 && q.op == CONV_OP_POOL && isSpatialMean(q))
    {
        const auto result = runtimeBf16SpatialMean(handle->device, a, b, out, extra, q.count, q.h * q.w, true);
        if (result != vkdnnErrorNotSupported) { return mapStatus(result); }
    }
    if (type == VKDNN_DATA_BFLOAT16 && q.op == CONV_OP_SOFTMAX_BACKWARD && q.mode == VKDNN_SOFTMAX_MODE_INSTANCE
        && q.nan == VKDNN_SOFTMAX_ACCURATE && q.alpha == 1 && q.beta == 0 && q.n % 2 == 0 && q.count / q.n <= 64
        && vkdnn::isNvidiaVendor(handle->vendorId)
        && (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) % 4 == 0)
    {
        const auto result = runtimeBf16SoftmaxGradient(handle->device, a, b, out, q);
        if (result != vkdnnErrorNotSupported) { return mapStatus(result); }
    }
    if (type == VKDNN_DATA_BFLOAT16 && q.alpha == 1 && q.beta == 0 && vkdnn::isNvidiaVendor(handle->vendorId)
        && ((q.op == CONV_OP_POOL && q.nan == VKDNN_NOT_PROPAGATE_NAN) || q.op == CONV_OP_SOFTMAX_BACKWARD))
    {
        const auto result = runtimeBf16Reduction(handle->device, a, b, out, extra, q, true);
        if (result != vkdnnErrorNotSupported) { return mapStatus(result); }
    }
    // Build patches in shared memory for dense contractions. Small groups use direct gathers.
    const bool implicitForward = q.op == CONV_OP_DIRECT && (q.nan == CONV_ALGO_DIRECT || q.nan == CONV_ALGO_FORWARD_LOCAL);
    const bool implicitFilter = q.op == CONV_OP_FILTER && q.nan == CONV_ALGO_GATHER;
    const bool implicitData = q.op == CONV_OP_DX && q.nan == CONV_ALGO_GATHER;
    if (type == VKDNN_DATA_BFLOAT16 && !timings && q.alpha != 0 && q.groups && q.fc
        && (implicitFilter || implicitForward || implicitData) && q.mode == VKDNN_CROSS_CORRELATION
        && (q.kh > 1 || q.kw > 1) && q.kh <= 11 && q.kw <= 11
        && vkdnn::isNvidiaVendor(handle->vendorId))
    {
        auto status = runtimeTensorConvBf16(handle->device, a, ab / 2, b, bb / 2, out, bytes / 2, q);
        if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
    }
    if (type == VKDNN_DATA_BFLOAT16 && !timings && q.alpha != 0 && q.kh == 1 && q.kw == 1 && q.groups && !q.ph && !q.pw && q.sh == q.sw && (q.sh == 1 || q.sh == 2)
        && vkdnn::isNvidiaVendor(handle->vendorId))
    {
        const bool forward = q.op == CONV_OP_DIRECT && (q.nan == CONV_ALGO_DIRECT || q.nan == CONV_ALGO_FORWARD_LOCAL);
        const bool dx = q.op == CONV_OP_DX && (q.nan == CONV_ALGO_DX_GATHER || q.nan == CONV_ALGO_GATHER);
        const bool dw = q.op == CONV_OP_FILTER && (q.nan == CONV_ALGO_GATHER || q.nan == CONV_ALGO_POINT_DW_SUBGROUP || q.nan == CONV_ALGO_POINT_BATCH_FILTER);
        if (forward || dx || dw)
        {
            auto status = runtimeTensorConvBf16(handle->device, a, ab / 2, b, bb / 2, out, bytes / 2, q);
            if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
        }
    }
    if (type == VKDNN_DATA_BFLOAT16 && q.alpha != 0 && q.groups == 1 && q.kh == 1 && q.kw == 1
        && q.sh == 1 && q.sw == 1 && !q.ph && !q.pw
        && ((q.op == CONV_OP_DIRECT && q.nan == CONV_ALGO_DIRECT) || (q.op == CONV_OP_DX && (timings || q.nan == CONV_ALGO_DX_GATHER))))
    {
        const bool dx = q.op == CONV_OP_DX;
        GemmParams product{};
        product.m = q.h * q.w;
        product.n = dx ? q.c : q.k;
        product.k = dx ? q.k : q.c;
        product.lda = product.ldc = product.m;
        product.ldb = q.c;
        product.transb = dx;
        product.batches = q.n;
        product.strideA = product.m * product.k;
        product.strideC = product.m * product.n;
        product.alpha = q.alpha;
        product.beta = q.beta;
        if (dx)
        {
            std::swap(a, b);
            std::swap(ab, bb);
        }
        auto run = [&]
        {
            return runtimeBf16Gemm(handle->device, a, ab / 2, b, bb / 2, out, bytes / 2, product, true);
        };
        if (!timings) { return mapStatus(run()); }
        // Find uses beta=0. Warm up the same route returned to the caller.
        auto status = run();
        if (status == vkdnnSuccess) { status = vkStreamSynchronize(handle->stream); }
        if (status != vkdnnSuccess) { return mapStatus(status); }
        auto start = std::chrono::steady_clock::now();
        status = run();
        if (status == vkdnnSuccess) { status = vkStreamSynchronize(handle->stream); }
        if (status != vkdnnSuccess) { return mapStatus(status); }
        std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        timings->emplace_back(dx ? CONV_ALGO_DX_GATHER : CONV_ALGO_DIRECT, elapsed.count());
        return VKDNN_STATUS_SUCCESS;
    }
    return mapStatus(tensorCompute(handle, type, { a, ab / sizeof(float) }, { b, bb / sizeof(float) }, { extra, extraBytes / sizeof(float) }, out, q.count, q.beta, false, [&](const void* first, const void* second, const void* aux, void* result)
        {
            return runtimeConvolution(handle->device, first, ab, second, bb, result, bytes, q, aux, extraBytes, timings, handle->fastFind, bestOnly, timings != nullptr || handle->forwardTuning);
        }));
}
bool groupedImage(vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p)
{
    return p->mode == VKDNN_CROSS_CORRELATION && f->h == 3 && f->w == 3 && p->dh == 1 && p->dw == 1 && p->ph == 1 && p->pw == 1 && p->sh == 1 && p->sw == 1 && vkdnn::groupImageGeometry(x->n, x->c, f->k, x->h, x->w, p->groups);
}
bool specializedConvolution(vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p, int maxPadding = 1)
{
    return f->h == 3 && f->w == 3 && p->sh == 1 && p->sw == 1 && p->dh == 1 && p->dw == 1
        && p->ph <= maxPadding && p->pw <= maxPadding && p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION && x->h >= 3 && x->w >= 3;
}
bool pointPanelGeometry(vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p)
{
    return f->h == 1 && f->w == 1 && p->groups == 1 && p->sh == 1 && p->sw == 1 && p->ph == 0 && p->pw == 0;
}
bool dataAlgorithm(vkdnnConvolutionBwdDataAlgo_t algo, vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p)
{
    if (algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING) { return p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION && p->sh == 1 && p->sw == 1 && p->dh == 1 && p->dw == 1 && f->h <= 5 && f->w <= 5; }
    if (algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT)
    {
        uint64_t width = 1, height = 1;
        uint64_t outputWidth = (x->w + 2 * p->pw - f->w) + 1, outputHeight = (x->h + 2 * p->ph - f->h) + 1;
        while (width < outputWidth + f->w - 1) { width *= 2; }
        while (height < outputHeight + f->h - 1) { height *= 2; }
        return p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION && p->sh == 1 && p->sw == 1 && p->dh == 1 && p->dw == 1 && width * height <= 1024 && uint64_t(x->h) * x->w <= 1024;
    }
    if (algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH) { return pointPanelGeometry(f, p); }
    if (algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED && groupedImage(x, f, p)) { return true; }
    bool specialized = specializedConvolution(x, f, p, algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED ? 2 : 1);
    return algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER || ((algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_0 || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_1) && p->groups == 1) || ((algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3 || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3 || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED) && specialized);
}
bool filterAlgorithm(vkdnnConvolutionBwdFilterAlgo_t algo, vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p)
{
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER) { return true; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH)
    {
        return f->h == 1 && f->w == 1 && p->sh == 1 && p->sw == 1 && p->ph == 0 && p->pw == 0
            && (uint64_t(x->h) * x->w % 32 == 0
                || (p->groups > 1 && algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH));
    }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING) { return p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION && p->sh == 1 && p->sw == 1 && p->dh == 1 && p->dw == 1 && f->h <= 5 && f->w <= 5; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT)
    {
        uint64_t width = 1, height = 1;
        uint64_t outputWidth = (x->w + 2 * p->pw - f->w) + 1, outputHeight = (x->h + 2 * p->ph - f->h) + 1;
        while (width < uint64_t(x->w) + outputWidth - 1) { width *= 2; }
        while (height < uint64_t(x->h) + outputHeight - 1) { height *= 2; }
        return p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION && p->sh == 1 && p->sw == 1 && p->dh == 1 && p->dw == 1 && width * height <= 1024 && uint64_t(f->h) * f->w <= 1024;
    }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED && p->groups > 1)
    {
        return p->mode == VKDNN_CROSS_CORRELATION && f->h == 3 && f->w == 3 && p->dh == 1 && p->dw == 1 && p->ph == 1 && p->pw == 1 && p->sh == 1 && p->sw == 1 && vkdnn::groupTransform(x->n, x->c, f->k, x->h, x->w, p->groups);
    }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD) { return specializedConvolution(x, f, p, algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED ? 2 : 1); }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0 || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1 || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3) { return p->groups == 1; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8
        || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32
        || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64)
    {
        uint32_t partitions = 8;
        if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32) { partitions = 32; }
        if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64) { partitions = 64; }
        return uint64_t(f->count) * partitions <= 65535;
    }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32 || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32 || algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64)
    {
        uint64_t dispatchGroups = uint64_t(f->count) / 5 * 32;
        if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32) { dispatchGroups = uint64_t((f->k + 1) / 2) * f->c * 5 * 32; }
        if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64) { dispatchGroups = uint64_t((f->k + 1) / 2) * f->c * 5 * 64; }
        return f->h == 5 && f->w == 5 && p->sh == 2 && p->sw == 2 && p->dh == 1 && p->dw == 1
            && p->ph == 2 && p->pw == 2 && p->groups == 1 && p->mode == VKDNN_CROSS_CORRELATION
            && dispatchGroups <= 65535;
    }
    if (!specializedConvolution(x, f, p)) { return false; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32) { return uint64_t((f->k + 15) / 16) * ((f->c * 9 + 31) / 32) * 32 <= 65535; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64) { return uint64_t((f->k + 15) / 16) * ((f->c * 9 + 31) / 32) * 64 <= 65535; }
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3) { return uint64_t(f->count) / 3 * 8 <= 65535; }
    uint32_t splits = 32;
    if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8) { splits = 8; }
    else if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64) { splits = 64; }
    else if (algo != VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32) { return false; }
    return uint64_t((f->k + 3) / 4) * f->c * 3 * splits <= 65535;
}
}    //namespace

vkdnn::ConvolutionDefaults vkdnn::convolutionDefaults(vkdnnHandle_t handle, vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t filter,
    vkdnnConvolutionDescriptor_t convolution, vkdnnTensorDescriptor_t y)
{
    ConvolutionDefaults result;
    // Workspace queries below validate the selected public algorithm. Never dereference unregistered descriptors.
    guarded(handle, [&]
        {
            if (!isNvidiaVendor(handle->vendorId) || convolutionOutput(convolution, x, filter, y) != VKDNN_STATUS_SUCCESS
                || x->type != VKDNN_DATA_BFLOAT16 || convolution->mode != VKDNN_CROSS_CORRELATION || convolution->dh != 1 || convolution->dw != 1)
            {
                return VKDNN_STATUS_SUCCESS;
            }
            if (specializedConvolution(x, filter, convolution))
            {
                // Transform setup dominates short channel reductions and small images.
                const uint64_t sites = uint64_t(y->n) * y->h * y->w;
                const bool smallChannels = x->c <= 4 || filter->k <= 32;
                const bool vectorPatches = sites % 4 == 0 && sites >= 4096 && x->c >= 32 && filter->k >= 32
                    && sites * (9ull * x->c + filter->k) <= 28ull * 1024 * 1024;
                if (!vectorPatches && !smallChannels && !(sites <= 2048 && x->c <= 128))
                {
                    result.forward = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
                }
                const bool packedFilter = sites >= 768 && x->c >= 64 && filter->k >= 128
                    && ((sites <= 2048 && (x->c <= 320 || filter->k >= 384)) || (sites <= 4096 && filter->k >= 192 && x->c <= 128));
                if (!(vectorPatches || smallChannels || packedFilter || (sites <= 2048 && x->c <= 64 && filter->k <= 64)))
                {
                    result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
                }
                const bool shortGradient = sites <= 2048 && x->c >= 16 && x->c <= 128 && filter->k >= 16 && filter->k <= 128;
                const bool foldGradient = x->c >= 8 && filter->k >= 16 && y->h * y->w >= 32 && sites * x->c <= (16u * 1024 * 1024) / 9;
                if (!shortGradient && !foldGradient) { result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED; }
            }
            else if (pointPanelGeometry(filter, convolution))
            {
                result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_0;
                if (filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP, x, filter, convolution))
                {
                    result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP;
                }
            }
            // Short grouped filters have few independent weights. Split long spatial reductions
            // across workgroups when the filter has too little parallelism for gather.
            else if (convolution->groups > 1 && uint64_t(y->n) * y->h * y->w >= 8192
                && ((filter->h == 1 && filter->w == 1 && filter->count <= 512)
                    || (uint64_t(filter->h) * filter->w == 3 && filter->count <= 288))
                && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64, x, filter, convolution))
            {
                result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64;
            }
            else if (convolution->groups > 1 && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH, x, filter, convolution))
            {
                result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH;
            }
            else if (convolution->groups == 1 && convolution->sh == 2 && convolution->sw == 2
                && filter->h == filter->w && (filter->h == 1 || filter->h == 3))
            {
                result.forward = VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
            }
            return VKDNN_STATUS_SUCCESS;
        });
    return result;
}

vkdnnStatus_t vkdnnGetConvolutionBackwardDataWorkspaceSize(vkdnnHandle_t handle, vkdnnFilterDescriptor_t f,
    vkdnnTensorDescriptor_t y, vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t x, vkdnnConvolutionBwdDataAlgo_t algo, size_t* bytes)
{
    return guarded(handle, [&]
        {
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (!bytes) { return VKDNN_STATUS_BAD_PARAM; }
            if (!dataAlgorithm(algo, x, f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL || algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH)
            {
                auto q = backwardParams(x, f, p, y, CONV_OP_DX);
                q.nan = algo == VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL ? CONV_ALGO_POINT_PANEL : CONV_ALGO_POINT_BATCH;
                s = mapStatus(runtimeCheckPointPanel(handle->device, q));
                if (s != VKDNN_STATUS_SUCCESS) { return s; }
            }
            *bytes = 0;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnGetConvolutionBackwardFilterWorkspaceSize(vkdnnHandle_t handle, vkdnnTensorDescriptor_t x,
    vkdnnTensorDescriptor_t y, vkdnnConvolutionDescriptor_t p, vkdnnFilterDescriptor_t f, vkdnnConvolutionBwdFilterAlgo_t algo, size_t* bytes)
{
    return guarded(handle, [&]
        {
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (!bytes) { return VKDNN_STATUS_BAD_PARAM; }
            if (!filterAlgorithm(algo, x, f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH)
            {
                auto q = backwardParams(x, f, p, y, CONV_OP_FILTER);
                q.count = f->count;
                q.nan = CONV_ALGO_POINT_BATCH_FILTER;
                s = mapStatus(runtimeCheckPointPanel(handle->device, q));
                if (s != VKDNN_STATUS_SUCCESS) { return s; }
            }
            *bytes = 0;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnConvolutionBackwardData(vkdnnHandle_t handle, const void* alpha, vkdnnFilterDescriptor_t f, const void* weights,
    vkdnnTensorDescriptor_t y, const void* dy, vkdnnConvolutionDescriptor_t p, vkdnnConvolutionBwdDataAlgo_t algo,
    void* workspace, size_t workspaceBytes, const void* beta, vkdnnTensorDescriptor_t x, void* dx)
{
    return guarded(handle, [&]
        {
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (!dataAlgorithm(algo, x, f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            (void)workspace;
            (void)workspaceBytes;
            auto q = backwardParams(x, f, p, y, CONV_OP_DX);
            switch (algo)
            {
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_0: q.nan = CONV_ALGO_DX_GATHER; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_1: q.nan = CONV_ALGO_DX_PACKED; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT: q.nan = CONV_ALGO_FFT; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING: q.nan = CONV_ALGO_FUSED_TRANSFORM; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER: q.nan = CONV_ALGO_GATHER; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3: q.nan = CONV_ALGO_DX_SPLIT2; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3: q.nan = CONV_ALGO_DX_SPLIT3; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD: q.nan = CONV_ALGO_FORWARD_PANEL_WIDE; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED: q.nan = CONV_ALGO_FORWARD_PANEL; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL: q.nan = CONV_ALGO_POINT_PANEL; break;
            case VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH: q.nan = CONV_ALGO_POINT_BATCH; break;
            default: return VKDNN_STATUS_NOT_SUPPORTED;
            }
            q.count = x->count;
            return executeConvolutionParams(handle, x->type, alpha, beta, weights, size_t(f->count) * 4, dy, size_t(y->count) * 4, dx, size_t(x->count) * 4, q);
        });
}
vkdnnStatus_t vkdnnConvolutionBackwardFilter(vkdnnHandle_t handle, const void* alpha, vkdnnTensorDescriptor_t x, const void* input,
    vkdnnTensorDescriptor_t y, const void* dy, vkdnnConvolutionDescriptor_t p, vkdnnConvolutionBwdFilterAlgo_t algo,
    void* workspace, size_t workspaceBytes, const void* beta, vkdnnFilterDescriptor_t f, void* dw)
{
    return guarded(handle, [&]
        {
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (!filterAlgorithm(algo, x, f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            (void)workspace;
            (void)workspaceBytes;
            auto q = backwardParams(x, f, p, y, CONV_OP_FILTER);
            switch (algo)
            {
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0: q.nan = CONV_ALGO_DW_DIRECT; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1: q.nan = CONV_ALGO_DW_WIDE; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT: q.nan = CONV_ALGO_FFT; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING: q.nan = CONV_ALGO_FUSED_TRANSFORM; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3: q.nan = CONV_ALGO_DW_SLIM; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED: q.nan = CONV_ALGO_WINOGRAD; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD: q.nan = CONV_ALGO_DIRECT_FALLBACK; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER: q.nan = CONV_ALGO_GATHER; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8: q.nan = CONV_ALGO_DW_SPLIT8; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32: q.nan = CONV_ALGO_DW_SPLIT32; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64: q.nan = CONV_ALGO_DW_SPLIT64; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3: q.nan = CONV_ALGO_DW_TILED; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32: q.nan = CONV_ALGO_DW_FIVE_TAP; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32: q.nan = CONV_ALGO_DW_FIVE_CHANNEL32; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64: q.nan = CONV_ALGO_DW_FIVE_CHANNEL64; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32: q.nan = CONV_ALGO_DW_THREE_TAP32; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8: q.nan = CONV_ALGO_DW_THREE_TAP8; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64: q.nan = CONV_ALGO_DW_THREE_TAP64; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32: q.nan = CONV_ALGO_DW_MATRIX_TILE32; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64: q.nan = CONV_ALGO_DW_MATRIX_TILE64; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP: q.nan = CONV_ALGO_POINT_DW_SUBGROUP; break;
            case VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH: q.nan = CONV_ALGO_POINT_BATCH_FILTER; break;
            default: return VKDNN_STATUS_NOT_SUPPORTED;
            }
            q.count = f->count;
            return executeConvolutionParams(handle, x->type, alpha, beta, input, size_t(x->count) * 4, dy, size_t(y->count) * 4, dw, size_t(f->count) * 4, q);
        });
}
namespace
{
template <class Perf>
vkdnnStatus_t findConvolution(vkdnnHandle_t handle, vkdnnTensorDescriptor_t x, vkdnnFilterDescriptor_t f,
    vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t y, const void* first, const void* second,
    void* destination, ConvolutionOperation operation, int requested, int* returned, Perf* results)
{
    return guarded(handle, [&]
        {
            if (requested <= 0 || !returned || !results) { return VKDNN_STATUS_BAD_PARAM; }
            auto status = convolutionOutput(p, x, f, y);
            if (status != VKDNN_STATUS_SUCCESS) { return status; }
            auto parameters = backwardParams(x, f, p, y, uint32_t(operation));
            parameters.count = f->count;
            size_t firstBytes = size_t(x->count) * sizeof(float);
            size_t secondBytes = size_t(y->count) * sizeof(float);
            if (operation == ConvolutionOperation::Forward)
            {
                parameters.count = y->count;
                secondBytes = size_t(f->count) * sizeof(float);
            }
            if (operation == ConvolutionOperation::BackwardData)
            {
                parameters.count = x->count;
                firstBytes = size_t(f->count) * sizeof(float);
            }
            const float alpha = 1, beta = 0;
            std::vector<std::pair<uint32_t, double>> timings;
            status = executeConvolutionParams(handle, x->type, &alpha, &beta, first, firstBytes, second, secondBytes,
                destination, size_t(parameters.count) * sizeof(float), parameters, nullptr, 0, &timings,
                operation == ConvolutionOperation::Forward && requested == 1);
            if (status != VKDNN_STATUS_SUCCESS) { return status; }
            if (timings.empty()) { return VKDNN_STATUS_NOT_SUPPORTED; }
            // AMD's stride-two 3x3 panel is correct for the tested dense
            // channel range when both channel tiles are at least 16. Keep
            // the precomputed route for smaller tiles because the panel has
            // a known tail error there.
            if (isAmdVendor(handle->vendorId) && operation == ConvolutionOperation::Forward && parameters.kh == 3 && parameters.kw == 3
                && parameters.sh == 2 && parameters.sw == 2)
            {
                const uint32_t preferred = parameters.k >= 16 ? CONV_ALGO_FORWARD_LOCAL : CONV_ALGO_FORWARD_PANEL_BATCH;
                auto safe = std::find_if(timings.begin(), timings.end(), [preferred](const auto& item)
                    {
                        return item.first == preferred;
                    });
                if (safe != timings.end()) { std::rotate(timings.begin(), safe, safe + 1); }
            }
            // On AMD, dense padded 3x3 dX is particularly sensitive to the
            // first Find result. The pair kernel is numerically identical to
            // the direct path for this geometry and avoids the scalar packed
            // route on large planes. Keep the preference narrow so unrelated
            // dX shapes retain the measured order.
            if (isAmdVendor(handle->vendorId) && operation == ConvolutionOperation::BackwardData
                && parameters.groups == 1 && parameters.kh == 3 && parameters.kw == 3
                && parameters.sh == 1 && parameters.sw == 1 && parameters.ph == 1 && parameters.pw == 1
                && parameters.dh == 1 && parameters.dw == 1 && parameters.c >= 32 && parameters.c <= 512
                && parameters.k >= 32 && parameters.k <= 256 && uint64_t(parameters.n) * parameters.h * parameters.w >= 16384)
            {
                const uint32_t preferred = CONV_ALGO_FORWARD_PANEL;
                auto safe = std::find_if(timings.begin(), timings.end(), [preferred](const auto& item)
                    {
                        return item.first == preferred;
                    });
                if (safe != timings.end()) { std::rotate(timings.begin(), safe, safe + 1); }
            }
            int count = 0;
            for (const auto& timing : timings)
            {
                if (count == requested) { break; }
                Perf result{};
                uint32_t algorithm = timing.first;
                if (operation == ConvolutionOperation::Forward)
                {
                    switch (algorithm)
                    {
                    case CONV_ALGO_DIRECT: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_DIRECT; break;
                    case CONV_ALGO_FORWARD_LOCAL: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM; break;
                    case CONV_ALGO_FORWARD_STRIDE2: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_GEMM; break;
                    case CONV_ALGO_FORWARD_PANEL_BATCH: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM; break;
                    case CONV_ALGO_FFT: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_FFT; break;
                    case CONV_ALGO_FUSED_TRANSFORM: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING; break;
                    case CONV_ALGO_FORWARD_WINOGRAD: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD; break;
                    case CONV_ALGO_FORWARD_PANEL_WIDE: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED; break;
                    case CONV_ALGO_POINT_PANEL: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL; break;
                    case CONV_ALGO_POINT_BATCH: algorithm = VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH; break;
                    default: continue;
                    }
                }
                else if (operation == ConvolutionOperation::BackwardData)
                {
                    switch (algorithm)
                    {
                    case CONV_ALGO_DIRECT:
                    case CONV_ALGO_GATHER: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER; break;
                    case CONV_ALGO_DX_GATHER: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_0; break;
                    case CONV_ALGO_DX_PACKED: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_1; break;
                    case CONV_ALGO_FFT: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT; break;
                    case CONV_ALGO_FUSED_TRANSFORM: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING; break;
                    case CONV_ALGO_DX_SPLIT2: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_DIRECT_3X3; break;
                    case CONV_ALGO_DX_SPLIT3: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_PAIR_3X3; break;
                    case CONV_ALGO_FORWARD_PANEL_WIDE: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD; break;
                    case CONV_ALGO_FORWARD_PANEL: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED; break;
                    case CONV_ALGO_POINT_PANEL: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_PANEL; break;
                    case CONV_ALGO_POINT_BATCH: algorithm = VKDNN_CONVOLUTION_BWD_DATA_ALGO_POINT_BATCH; break;
                    default: continue;
                    }
                    if (!dataAlgorithm(static_cast<vkdnnConvolutionBwdDataAlgo_t>(algorithm), x, f, p)) { continue; }
                }
                else
                {
                    switch (algorithm)
                    {
                    case CONV_ALGO_DIRECT:
                    case CONV_ALGO_GATHER: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER; break;
                    case CONV_ALGO_DW_DIRECT: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0; break;
                    case CONV_ALGO_DW_WIDE: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_1; break;
                    case CONV_ALGO_FFT: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT; break;
                    case CONV_ALGO_FUSED_TRANSFORM: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING; break;
                    case CONV_ALGO_DW_SLIM: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3; break;
                    case CONV_ALGO_WINOGRAD: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED; break;
                    case CONV_ALGO_DIRECT_FALLBACK: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD; break;
                    case CONV_ALGO_DW_SPLIT8: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_8; break;
                    case CONV_ALGO_DW_SPLIT32: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_32; break;
                    case CONV_ALGO_DW_SPLIT64: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64; break;
                    case CONV_ALGO_DW_TILED: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_3X3; break;
                    case CONV_ALGO_DW_FIVE_TAP: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TAPS_5X5_32; break;
                    case CONV_ALGO_DW_FIVE_CHANNEL32: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_32; break;
                    case CONV_ALGO_DW_FIVE_CHANNEL64: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_5X5_64; break;
                    case CONV_ALGO_DW_THREE_TAP32: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_32; break;
                    case CONV_ALGO_DW_THREE_TAP8: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_8; break;
                    case CONV_ALGO_DW_THREE_TAP64: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_TILE_3X3_64; break;
                    case CONV_ALGO_DW_MATRIX_TILE32: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_32; break;
                    case CONV_ALGO_DW_MATRIX_TILE64: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_MATRIX_3X3_64; break;
                    case CONV_ALGO_POINT_DW_SUBGROUP: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP; break;
                    case CONV_ALGO_POINT_BATCH_FILTER: algorithm = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH; break;
                    default: continue;
                    }
                    if (!filterAlgorithm(static_cast<vkdnnConvolutionBwdFilterAlgo_t>(algorithm), x, f, p)) { continue; }
                }
                result.algo = static_cast<decltype(result.algo)>(algorithm);
                result.status = VKDNN_STATUS_SUCCESS;
                result.time = float(timing.second / 1000);
                result.determinism = VKDNN_DETERMINISTIC;
                if (operation != ConvolutionOperation::Forward && (algorithm == (operation == ConvolutionOperation::BackwardData ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_0 : VKDNN_CONVOLUTION_BWD_FILTER_ALGO_0) || (operation == ConvolutionOperation::BackwardFilter && algorithm == VKDNN_CONVOLUTION_BWD_FILTER_ALGO_3))) { result.determinism = VKDNN_NON_DETERMINISTIC; }
                result.mathType = VKDNN_DEFAULT_MATH;
                results[count++] = result;
            }
            *returned = count;
            return VKDNN_STATUS_SUCCESS;
        });
}
}    //namespace
vkdnnStatus_t vkdnnFindConvolutionForwardAlgorithmEx(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t x, const void* input, vkdnnFilterDescriptor_t f, const void* weights,
    vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t y, void* output,
    int requested, int* returned, vkdnnConvolutionFwdAlgoPerf_t* results, void* workspace, size_t workspaceBytes)
{
    (void)workspace;
    (void)workspaceBytes;
    return findConvolution(handle, x, f, p, y, input, weights, output, ConvolutionOperation::Forward, requested, returned, results);
}
vkdnnStatus_t vkdnnFindConvolutionBackwardDataAlgorithmEx(vkdnnHandle_t handle,
    vkdnnFilterDescriptor_t f, const void* weights, vkdnnTensorDescriptor_t y, const void* dy,
    vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t x, void* dx,
    int requested, int* returned, vkdnnConvolutionBwdDataAlgoPerf_t* results, void* workspace, size_t workspaceBytes)
{
    (void)workspace;
    (void)workspaceBytes;
    return findConvolution(handle, x, f, p, y, weights, dy, dx, ConvolutionOperation::BackwardData, requested, returned, results);
}
vkdnnStatus_t vkdnnFindConvolutionBackwardFilterAlgorithmEx(vkdnnHandle_t handle,
    vkdnnTensorDescriptor_t x, const void* input, vkdnnTensorDescriptor_t y, const void* dy,
    vkdnnConvolutionDescriptor_t p, vkdnnFilterDescriptor_t f, void* dw,
    int requested, int* returned, vkdnnConvolutionBwdFilterAlgoPerf_t* results, void* workspace, size_t workspaceBytes)
{
    (void)workspace;
    (void)workspaceBytes;
    return findConvolution(handle, x, f, p, y, input, dy, dw, ConvolutionOperation::BackwardFilter, requested, returned, results);
}
vkdnnStatus_t vkdnnConvolutionBackwardBias(vkdnnHandle_t handle, const void* alpha, vkdnnTensorDescriptor_t y,
    const void* dy, const void* beta, vkdnnTensorDescriptor_t b, void* db)
{
    return guarded(handle, [&]
        {
            if (!tensor(y) || !tensor(b) || b->type != y->type || b->n != 1 || b->h != 1 || b->w != 1 || b->c != y->c) { return VKDNN_STATUS_BAD_PARAM; }
            ConvolutionParams q{};
            q.op = uint32_t(ConvolutionOperation::Bias);
            q.count = b->count;
            q.n = y->n;
            q.k = y->c;
            q.oh = y->h;
            q.ow = y->w;
            return executeConvolutionParams(handle, y->type, alpha, beta, dy, size_t(y->count) * 4, nullptr, 0, db, size_t(b->count) * 4, q);
        });
}
vkdnnStatus_t vkdnnPoolingBackward(vkdnnHandle_t handle, vkdnnPoolingDescriptor_t p, const void* alpha,
    vkdnnTensorDescriptor_t y, const void* output, vkdnnTensorDescriptor_t dyd, const void* dy,
    vkdnnTensorDescriptor_t x, const void* input, const void* beta, vkdnnTensorDescriptor_t dxd, void* dx)
{
    return guarded(handle, [&]
        {
            if (!pools.count(p) || !p->initialized || !tensor(x) || !tensor(y) || !tensor(dyd) || !tensor(dxd)
                || x->type != y->type || !equal(y, dyd) || !equal(x, dxd)) { return VKDNN_STATUS_BAD_PARAM; }
            int h, w;
            if (!outputDim(p, x, h, w) || y->n != x->n || y->c != x->c || y->h != uint32_t(h) || y->w != uint32_t(w)) { return VKDNN_STATUS_BAD_PARAM; }
            ConvolutionParams q{};
            q.op = CONV_OP_POOL;
            q.count = x->count;
            q.h = x->h;
            q.w = x->w;
            q.oh = y->h;
            q.ow = y->w;
            q.kh = p->kh;
            q.kw = p->kw;
            q.ph = p->ph;
            q.pw = p->pw;
            q.sh = p->sh;
            q.sw = p->sw;
            q.mode = p->mode;
            q.nan = p->nan;
            // Recompute the winner from x; y still participates in ownership/range/alias validation.
            return executeConvolutionParams(handle, x->type, alpha, beta, input, size_t(x->count) * 4, dy, size_t(y->count) * 4, dx, size_t(x->count) * 4, q, output, size_t(y->count) * 4);
        });
}

vkdnnStatus_t vkdnnCreate(vkdnnHandle_t* h)
{
    return guardedExclusive([&]
        {
            if (!h)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            int device = 0;
            auto s = mapStatus(vkGetDevice(&device));
            if (s != VKDNN_STATUS_SUCCESS)
            {
                return s;
            }
            s = create(h, handles);
            if (s == VKDNN_STATUS_SUCCESS)
            {
                (*h)->device = device;
                vkdnnDeviceProp properties{};
                if (vkGetDeviceProperties(&properties, device) == vkdnnSuccess) { (*h)->vendorId = properties.vendorId; }
                auto inherited = currentExecutionStream();
                if (inherited && validateStreamForDevice(inherited, device) == vkdnnSuccess)
                {
                    (*h)->stream = inherited;
                }
            }
            return s;
        });
}
vkdnnStatus_t vkdnnSetStream(vkdnnHandle_t handle, vkdnnStream_t stream)
{
    return guardedExclusive([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            auto s = mapStatus(validateStreamForDevice(stream, handle->device));
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (handle->stream != stream)
            {
                for (auto& buffer : handle->buffers)
                {
                    auto release = buffer.release();
                    if (release != vkdnnSuccess) { return mapStatus(release); }
                }
            }
            handle->stream = stream;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnSetConvolutionFindFast(vkdnnHandle_t handle, int enabled)
{
    return guardedExclusive([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            if (enabled != 0 && enabled != 1) { return VKDNN_STATUS_BAD_PARAM; }
            handle->fastFind = enabled != 0;
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnSetConvolutionForwardTuning(vkdnnHandle_t handle, int enabled)
{
    return guardedExclusive([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            if (enabled != 0 && enabled != 1) { return VKDNN_STATUS_BAD_PARAM; }
            handle->forwardTuning = enabled != 0;
            return VKDNN_STATUS_SUCCESS;
        });
}

vkdnnStatus_t vkdnnDestroy(vkdnnHandle_t h)
{
    return guardedExclusive([&]
        {
            return destroy(h, handles);
        });
}
vkdnnStatus_t vkdnnCreateTensorDescriptor(vkdnnTensorDescriptor_t* t)
{
    return guardedExclusive([&]
        {
            return create(t, tensors);
        });
}
vkdnnStatus_t vkdnnDestroyTensorDescriptor(vkdnnTensorDescriptor_t t)
{
    return guardedExclusive([&]
        {
            return destroy(t, tensors);
        });
}
vkdnnStatus_t vkdnnSetTensor4dDescriptor(vkdnnTensorDescriptor_t t, vkdnnTensorFormat_t format, vkdnnDataType_t type, int n, int c, int h, int w)
{
    return guardedExclusive([&]
        {
            if (!tensors.count(t) || n <= 0 || c <= 0 || h <= 0 || w <= 0)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (format != VKDNN_TENSOR_NCHW || (type != VKDNN_DATA_FLOAT && type != VKDNN_DATA_BFLOAT16))
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            uint64_t count = 1;
            for (int d : { n, c, h, w })
            {
                count *= uint32_t(d);
                if (count > INT_MAX)
                {
                    return VKDNN_STATUS_NOT_SUPPORTED;
                }
            }
            *t = { uint32_t(n), uint32_t(c), uint32_t(h), uint32_t(w), uint32_t(count), type };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnCreateActivationDescriptor(vkdnnActivationDescriptor_t* t)
{
    return guardedExclusive([&]
        {
            return create(t, activations);
        });
}
vkdnnStatus_t vkdnnDestroyActivationDescriptor(vkdnnActivationDescriptor_t t)
{
    return guardedExclusive([&]
        {
            return destroy(t, activations);
        });
}
vkdnnStatus_t vkdnnSetActivationDescriptor(vkdnnActivationDescriptor_t t, vkdnnActivationMode_t mode, vkdnnNanPropagation_t nan, double coef)
{
    return guardedExclusive([&]
        {
            if (!activations.count(t) || !nanOption(nan) || !std::isfinite(coef))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (mode < VKDNN_ACTIVATION_SIGMOID || mode > VKDNN_ACTIVATION_GELU_ERF || mode == VKDNN_ACTIVATION_IDENTITY)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            const bool parameterized = mode == VKDNN_ACTIVATION_CLIPPED_RELU || mode == VKDNN_ACTIVATION_ELU || mode == VKDNN_ACTIVATION_LEAKY_RELU;
            if (!parameterized && coef != 0) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (std::abs(coef) > FLT_MAX || (mode == VKDNN_ACTIVATION_CLIPPED_RELU && coef < 0)) { return VKDNN_STATUS_BAD_PARAM; }
            *t = { true, nan, mode, static_cast<float>(coef) };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnActivationForward(vkdnnHandle_t handle, vkdnnActivationDescriptor_t a, const void* alpha,
    vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t yd, void* y)
{
    return guarded([&]
        {
            if (!activations.count(a) || !a->initialized || !tensor(xd) || !tensor(yd) || !equal(xd, yd))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ComputeParams p{};
            p.nan = a->nan;
            p.mode = a->mode;
            p.activationCoef = a->coef;
            return execute(handle, alpha, xd, x, beta, yd, y, p);
        });
}

vkdnnStatus_t vkdnnActivationForwardInPlace(vkdnnHandle_t handle, vkdnnActivationDescriptor_t a, const void* alpha,
    vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t yd, void* y)
{
    return guarded([&]
        {
            if (!activations.count(a) || !a->initialized || !tensor(xd) || !tensor(yd) || !equal(xd, yd))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ComputeParams p{};
            p.nan = a->nan;
            p.mode = a->mode;
            p.activationCoef = a->coef;
            return execute(handle, alpha, xd, x, beta, yd, y, p, true);
        });
}

vkdnnStatus_t vkdnnActivationBackward(vkdnnHandle_t handle, vkdnnActivationDescriptor_t a, const void* alpha,
    vkdnnTensorDescriptor_t yd, const void* y, vkdnnTensorDescriptor_t dyd, const void* dy,
    vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t dxd, void* dx)
{
    return guarded(handle, [&]
        {
            if (!activations.count(a) || !a->initialized || !tensor(xd) || !tensor(yd) || !tensor(dyd)
                || !tensor(dxd) || !equal(xd, yd) || !equal(xd, dyd) || !equal(xd, dxd))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ActivationBackwardParams p{};
            auto s = runtimeHostScalar(static_cast<const float*>(alpha), p.alpha);
            if (s != vkdnnSuccess) { return mapStatus(s); }
            s = runtimeHostScalar(static_cast<const float*>(beta), p.beta);
            if (s != vkdnnSuccess) { return mapStatus(s); }
            p.count = xd->count;
            p.mode = a->mode;
            p.nan = a->nan;
            p.activationCoef = a->coef;
            const auto count = p.alpha == 0 ? 0 : xd->count;
            if (xd->type == VKDNN_DATA_BFLOAT16 && vkdnn::isNvidiaVendor(handle->vendorId)
                && p.alpha == 1 && p.beta == 0 && count % 4 == 0
                && (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(dy) | reinterpret_cast<uintptr_t>(dx)) % 8 == 0)
            {
                return mapStatus(runtimeActivationBackward(handle->device, x, y, dy, dx, size_t(count) * sizeof(uint16_t), p, true));
            }
            return mapStatus(tensorCompute(handle, xd->type, { x, count }, { y, count }, { dy, count }, dx, xd->count, p.beta, false,
                [&](const void* src, const void* out, const void* grad, void* dst)
                {
                    return runtimeActivationBackward(handle->device, src, out, grad, dst, size_t(xd->count) * 4, p);
                }));
        });
}

vkdnnStatus_t vkdnnAddTensor(vkdnnHandle_t handle, const void* alpha, vkdnnTensorDescriptor_t a,
    const void* x, const void* beta, vkdnnTensorDescriptor_t c, void* y)
{
    return guarded([&]
        {
            if (!tensor(a) || !tensor(c)) { return VKDNN_STATUS_BAD_PARAM; }
            if ((a->n != 1 && a->n != c->n) || (a->c != 1 && a->c != c->c)
                || (a->h != 1 && a->h != c->h) || (a->w != 1 && a->w != c->w))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ComputeParams p{};
            p.op = COMPUTE_ELEMENTWISE;
            return execute(handle, alpha, a, x, beta, c, y, p);
        });
}

vkdnnStatus_t vkdnnCreateFilterDescriptor(vkdnnFilterDescriptor_t* f)
{
    return guardedExclusive([&]
        {
            return create(f, filters);
        });
}
vkdnnStatus_t vkdnnDestroyFilterDescriptor(vkdnnFilterDescriptor_t f)
{
    return guardedExclusive([&]
        {
            return destroy(f, filters);
        });
}
vkdnnStatus_t vkdnnSetFilter4dDescriptor(vkdnnFilterDescriptor_t f, vkdnnDataType_t type,
    vkdnnTensorFormat_t format, int k, int c, int h, int w)
{
    return guardedExclusive([&]
        {
            if (!filters.count(f) || k <= 0 || c <= 0 || h <= 0 || w <= 0) { return VKDNN_STATUS_BAD_PARAM; }
            if ((type != VKDNN_DATA_FLOAT && type != VKDNN_DATA_BFLOAT16) || format != VKDNN_TENSOR_NCHW) { return VKDNN_STATUS_NOT_SUPPORTED; }
            uint64_t count = 1;
            for (int d : { k, c, h, w })
            {
                count *= uint32_t(d);
                if (count > INT_MAX / 4) { return VKDNN_STATUS_NOT_SUPPORTED; }
            }
            *f = { uint32_t(k), uint32_t(c), uint32_t(h), uint32_t(w), uint32_t(count), type };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnCreateConvolutionDescriptor(vkdnnConvolutionDescriptor_t* p)
{
    return guardedExclusive([&]
        {
            return create(p, convolutions);
        });
}
vkdnnStatus_t vkdnnDestroyConvolutionDescriptor(vkdnnConvolutionDescriptor_t p)
{
    return guardedExclusive([&]
        {
            return destroy(p, convolutions);
        });
}
vkdnnStatus_t vkdnnSetConvolution2dDescriptor(vkdnnConvolutionDescriptor_t p, int ph, int pw,
    int sh, int sw, int dh, int dw, vkdnnConvolutionMode_t mode, vkdnnDataType_t type)
{
    return guardedExclusive([&]
        {
            if (!convolutions.count(p) || ph < 0 || pw < 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0
                || (mode != VKDNN_CONVOLUTION && mode != VKDNN_CROSS_CORRELATION)) { return VKDNN_STATUS_BAD_PARAM; }
            if (type != VKDNN_DATA_FLOAT) { return VKDNN_STATUS_NOT_SUPPORTED; }
            *p = { true, uint32_t(ph), uint32_t(pw), uint32_t(sh), uint32_t(sw), uint32_t(dh), uint32_t(dw), p->groups, mode };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnSetConvolutionGroupCount(vkdnnConvolutionDescriptor_t p, int groups)
{
    return guardedExclusive([&]
        {
            if (!convolutions.count(p) || groups <= 0) { return VKDNN_STATUS_BAD_PARAM; }
            p->groups = uint32_t(groups);
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnSetConvolutionMathType(vkdnnConvolutionDescriptor_t p, vkdnnMathType_t type)
{
    return guardedExclusive([&]
        {
            if (!convolutions.count(p)) { return VKDNN_STATUS_BAD_PARAM; }
            if (type != VKDNN_DEFAULT_MATH) { return VKDNN_STATUS_NOT_SUPPORTED; }
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnGetConvolution2dForwardOutputDim(vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t x,
    vkdnnFilterDescriptor_t f, int* n, int* c, int* h, int* w)
{
    return guarded([&]
        {
            if (!n || !c || !h || !w) { return VKDNN_STATUS_BAD_PARAM; }
            int hh, ww;
            auto s = convolutionShape(p, x, f, hh, ww);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            *n = int(x->n);
            *c = int(f->k);
            *h = hh;
            *w = ww;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnGetConvolutionForwardWorkspaceSize(vkdnnHandle_t handle, vkdnnTensorDescriptor_t x,
    vkdnnFilterDescriptor_t f, vkdnnConvolutionDescriptor_t p, vkdnnTensorDescriptor_t y,
    vkdnnConvolutionFwdAlgo_t algo, size_t* bytes)
{
    return guarded(handle, [&]
        {
            if (!bytes) { return VKDNN_STATUS_BAD_PARAM; }
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (algo != VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING && algo != VKDNN_CONVOLUTION_FWD_ALGO_FFT && algo != VKDNN_CONVOLUTION_FWD_ALGO_DIRECT && algo != VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && algo != VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED && algo != VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL && algo != VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if ((algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL || algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH) && !pointPanelGeometry(f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING && (p->sh != 1 || p->sw != 1 || f->h > 5 || f->w > 5)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT)
            {
                uint64_t width = 1, height = 1;
                while (width < uint64_t(x->w) + f->w - 1) { width *= 2; }
                while (height < uint64_t(x->h) + f->h - 1) { height *= 2; }
                if (p->sh != 1 || p->sw != 1 || width * height > 1024 || y->count / y->n / y->c > 1024) { return VKDNN_STATUS_NOT_SUPPORTED; }
            }
            if (algo != VKDNN_CONVOLUTION_FWD_ALGO_DIRECT && !(algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED && groupedImage(x, f, p)) && (p->groups != 1 || p->mode != VKDNN_CROSS_CORRELATION || p->dh != 1 || p->dw != 1)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if ((algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD || algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED) && (f->h != 3 || f->w != 3 || p->sh != 1 || p->sw != 1)
                && !(algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && vkdnn::phaseWinogradGeometry(backwardParams(x, f, p, y, CONV_OP_DIRECT)))) { return VKDNN_STATUS_NOT_SUPPORTED; }
            int device;
            s = mapStatus(vkGetDevice(&device));
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (device != handle->device) { return VKDNN_STATUS_BAD_PARAM; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL || algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH)
            {
                auto q = backwardParams(x, f, p, y, CONV_OP_DIRECT);
                q.nan = algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL ? CONV_ALGO_POINT_PANEL : CONV_ALGO_POINT_BATCH;
                s = mapStatus(runtimeCheckPointPanel(handle->device, q));
                if (s != VKDNN_STATUS_SUCCESS) { return s; }
            }
            *bytes = 0;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnConvolutionForward(vkdnnHandle_t handle, const void* alpha, vkdnnTensorDescriptor_t x,
    const void* xp, vkdnnFilterDescriptor_t f, const void* fp, vkdnnConvolutionDescriptor_t p,
    vkdnnConvolutionFwdAlgo_t algo, void* workspace, size_t workspaceBytes, const void* beta,
    vkdnnTensorDescriptor_t y, void* yp)
{
    return guarded(handle, [&]
        {
            auto s = convolutionOutput(p, x, f, y);
            if (s != VKDNN_STATUS_SUCCESS) { return s; }
            if (algo != VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING && algo != VKDNN_CONVOLUTION_FWD_ALGO_FFT && algo != VKDNN_CONVOLUTION_FWD_ALGO_DIRECT && algo != VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_GEMM && algo != VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && algo != VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED && algo != VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL && algo != VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if ((algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL || algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH) && !pointPanelGeometry(f, p)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING && (p->sh != 1 || p->sw != 1 || f->h > 5 || f->w > 5)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT)
            {
                uint64_t width = 1, height = 1;
                while (width < uint64_t(x->w) + f->w - 1) { width *= 2; }
                while (height < uint64_t(x->h) + f->h - 1) { height *= 2; }
                if (p->sh != 1 || p->sw != 1 || width * height > 1024 || y->count / y->n / y->c > 1024) { return VKDNN_STATUS_NOT_SUPPORTED; }
            }
            if (algo != VKDNN_CONVOLUTION_FWD_ALGO_DIRECT && !(algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED && groupedImage(x, f, p)) && (p->groups != 1 || p->mode != VKDNN_CROSS_CORRELATION || p->dh != 1 || p->dw != 1)) { return VKDNN_STATUS_NOT_SUPPORTED; }
            if ((algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD || algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED) && (f->h != 3 || f->w != 3 || p->sh != 1 || p->sw != 1)
                && !(algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD && vkdnn::phaseWinogradGeometry(backwardParams(x, f, p, y, CONV_OP_DIRECT)))) { return VKDNN_STATUS_NOT_SUPPORTED; }
            // DIRECT requires no workspace; the optional pointer/size are intentionally unused.
            (void)workspace;
            (void)workspaceBytes;
            ConvolutionParams q{};
            q.count = y->count;
            q.n = x->n;
            q.c = x->c;
            q.h = x->h;
            q.w = x->w;
            q.k = f->k;
            q.fc = f->c;
            q.kh = f->h;
            q.kw = f->w;
            q.oh = y->h;
            q.ow = y->w;
            q.ph = p->ph;
            q.pw = p->pw;
            q.sh = p->sh;
            q.sw = p->sw;
            q.dh = p->dh;
            q.dw = p->dw;
            q.groups = p->groups;
            q.mode = p->mode;
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_PANEL) { q.nan = CONV_ALGO_POINT_PANEL; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_POINT_BATCH) { q.nan = CONV_ALGO_POINT_BATCH; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM) { q.nan = CONV_ALGO_FORWARD_LOCAL; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_GEMM) { q.nan = CONV_ALGO_FORWARD_STRIDE2; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT) { q.nan = CONV_ALGO_FFT; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_FFT_TILING) { q.nan = CONV_ALGO_FUSED_TRANSFORM; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM) { q.nan = CONV_ALGO_FORWARD_PANEL_BATCH; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD) { q.nan = CONV_ALGO_FORWARD_WINOGRAD; }
            if (algo == VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED) { q.nan = CONV_ALGO_FORWARD_PANEL_WIDE; }
            return executeConvolutionParams(handle, x->type, alpha, beta, xp, size_t(x->count) * sizeof(float), fp, size_t(f->count) * sizeof(float), yp, size_t(y->count) * sizeof(float), q);
        });
}
vkdnnStatus_t vkdnnCreatePoolingDescriptor(vkdnnPoolingDescriptor_t* t)
{
    return guardedExclusive([&]
        {
            return create(t, pools);
        });
}
vkdnnStatus_t vkdnnDestroyPoolingDescriptor(vkdnnPoolingDescriptor_t t)
{
    return guardedExclusive([&]
        {
            return destroy(t, pools);
        });
}
vkdnnStatus_t vkdnnSetPooling2dDescriptor(vkdnnPoolingDescriptor_t t, vkdnnPoolingMode_t mode, vkdnnNanPropagation_t nan,
    int kh, int kw, int ph, int pw, int sh, int sw)
{
    return guardedExclusive([&]
        {
            if (!pools.count(t) || !nanOption(nan) || kh <= 0 || kw <= 0 || ph < 0 || pw < 0 || sh <= 0 || sw <= 0 || ph >= kh || pw >= kw)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (mode != VKDNN_POOLING_MAX && mode != VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING && mode != VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            if (int64_t(kh) * kw > INT_MAX || int64_t(ph) * 2 > INT_MAX || int64_t(pw) * 2 > INT_MAX)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            *t = { true, mode, nan, uint32_t(kh), uint32_t(kw), uint32_t(ph), uint32_t(pw), uint32_t(sh), uint32_t(sw) };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnGetPooling2dForwardOutputDim(vkdnnPoolingDescriptor_t p, vkdnnTensorDescriptor_t x, int* n, int* c, int* h, int* w)
{
    return guarded([&]
        {
            if (!pools.count(p) || !p->initialized || !tensor(x) || !n || !c || !h || !w)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            int hh, ww;
            if (!outputDim(p, x, hh, ww))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            *n = int(x->n);
            *c = int(x->c);
            *h = hh;
            *w = ww;
            return VKDNN_STATUS_SUCCESS;
        });
}
static uint32_t viewCount(vkdnnTensorView v, uint32_t limit = INT_MAX)
{
    uint32_t n = 1;
    for (int d : { v.n, v.c, v.h, v.w })
    {
        if (d <= 0 || n > limit / uint32_t(d)) { return 0; }
        n *= d;
    }
    return n;
}

static vkdnnStatus_t concatChannels(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output, float beta, bool back, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            if (!inputs || count < 2 || count > vkdnn::maxConcatInputs || !viewCount(output)) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::ConcatBackward : SpatialOperation::ConcatForward);
            p.beta = beta;
            p.interleaved = uint32_t(count);
            p.count = viewCount(output);
            p.n = output.n;
            p.position = p.count / p.n;
            const void* addr[vkdnn::maxConcatInputs + 1] = { back ? output.gradient : output.data };
            size_t sizes[vkdnn::maxConcatInputs + 1] = { p.count };
            int64_t channels = 0;
            for (int i = 0; i < count; ++i)
            {
                const auto& v = inputs[i];
                if (!viewCount(v) || v.n != output.n || v.w != output.w || v.h != output.h) { return VKDNN_STATUS_BAD_PARAM; }
                channels += v.c;
                addr[i + 1] = back ? v.gradient : v.data;
                sizes[i + 1] = viewCount(v);
            }
            if (channels != output.c) { return VKDNN_STATUS_BAD_PARAM; }
            p.w = uint32_t(sizes[1] / p.n);
            p.h = uint32_t(sizes[2] / p.n);
            p.c = uint32_t(sizes[3] / p.n);
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnConcatChannelsForwardEx(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output) { return concatChannels(handle, count, inputs, output, 0, false); }
vkdnnStatus_t vkdnnConcatChannelsBackwardEx(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output, float beta) { return concatChannels(handle, count, inputs, output, beta, true); }

vkdnnStatus_t vkdnnConcatChannelsForwardBFloat16(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output) { return concatChannels(handle, count, inputs, output, 0, false, true); }
vkdnnStatus_t vkdnnConcatChannelsBackwardBFloat16(vkdnnHandle_t handle, int count, const vkdnnTensorView* inputs, vkdnnTensorView output, float beta) { return concatChannels(handle, count, inputs, output, beta, true, true); }

static vkdnnStatus_t spatialPool(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView pooled, const float* phase, float beta, SpatialOperation op)
{
    return guarded(handle, [&]
        {
            auto full = viewCount(image), small = viewCount(pooled);
            if (!full || !small || pooled.n != image.n || pooled.c != image.c || pooled.h != (image.h + 1) / 2 || pooled.w != (image.w + 1) / 2) { return VKDNN_STATUS_BAD_PARAM; }
            bool back = op == SpatialOperation::BlurPoolBackward || op == SpatialOperation::ApsBackward;
            SpatialParams p{};
            p.op = uint32_t(op);
            p.count = back ? full : small;
            p.n = image.n;
            p.c = image.c;
            p.h = image.h;
            p.w = image.w;
            p.beta = beta;
            const void* addr[] = { back ? pooled.gradient : image.data, back ? image.gradient : pooled.data, phase, nullptr };
            size_t sizes[] = { back ? small : full, back ? full : small, op == SpatialOperation::ApsForward || op == SpatialOperation::ApsBackward ? size_t(image.n) : 0, 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnBlurPoolForwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y) { return spatialPool(h, x, y, nullptr, 0, SpatialOperation::BlurPoolForward); }
vkdnnStatus_t vkdnnBlurPoolBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float beta) { return spatialPool(h, x, y, nullptr, beta, SpatialOperation::BlurPoolBackward); }
vkdnnStatus_t vkdnnApsForwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float* phase) { return spatialPool(h, x, y, phase, 0, SpatialOperation::ApsForward); }
vkdnnStatus_t vkdnnApsBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, const float* phase, float beta) { return spatialPool(h, x, y, phase, beta, SpatialOperation::ApsBackward); }
static vkdnnStatus_t rope(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, const float* cosTable, const float* sinTable, int position, int interleaved, int transpose, bool bf16)
{
    return guarded(handle, [&]
        {
            auto count = viewCount(input);
            if (!count || input.c != 1 || input.w % 2 || position < 0 || (interleaved != 0 && interleaved != 1) || (transpose != 0 && transpose != 1) || output.n != input.n || output.h != input.h || output.w != input.w || output.c != 1) { return VKDNN_STATUS_BAD_PARAM; }
            uint64_t table = (uint64_t(position) + input.h) * (input.w / 2);
            if (table > UINT32_MAX) { return VKDNN_STATUS_NOT_SUPPORTED; }
            SpatialParams p{};
            p.op = uint32_t(transpose ? SpatialOperation::RopeBackward : SpatialOperation::RopeForward);
            p.count = count / 2;
            p.w = input.w;
            p.h = input.h;
            p.position = position;
            p.interleaved = interleaved;
            const void* addr[] = { input.data, output.data, cosTable, sinTable };
            size_t sizes[] = { count, count, size_t(table), size_t(table) };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnRopeEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, const float* cosTable, const float* sinTable, int position, int interleaved, int transpose)
{ return rope(handle, input, output, cosTable, sinTable, position, interleaved, transpose, false); }

vkdnnStatus_t vkdnnRopeBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, const float* cosTable, const float* sinTable, int position, int interleaved, int transpose)
{ return rope(handle, input, output, cosTable, sinTable, position, interleaved, transpose, true); }

static vkdnnStatus_t tokenLayout(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y, const float* cls, float beta, float betaCls, SpatialOperation op, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            auto nx = viewCount(x), ny = viewCount(y);
            if (!nx || !ny || x.c != 1 || y.c != 1 || x.w != y.w || x.n != y.n || y.h != (op == SpatialOperation::PrependTokenForward || op == SpatialOperation::PrependTokenBackward ? x.h + 1 : 1)) { return VKDNN_STATUS_BAD_PARAM; }
            bool back = op == SpatialOperation::PrependTokenBackward || op == SpatialOperation::FirstTokenBackward;
            SpatialParams p{};
            p.op = uint32_t(op);
            p.w = x.w;
            p.h = x.h;
            p.n = x.n;
            p.beta = beta;
            p.betaCls = betaCls;
            p.count = back ? nx : ny;
            p.position = back && x.gradient != nullptr;
            p.interleaved = cls != nullptr;
            if (op == SpatialOperation::PrependTokenBackward && !x.gradient && !cls) { return VKDNN_STATUS_BAD_PARAM; }
            const void* addr[] = { back ? y.gradient : x.data, back ? x.gradient : y.data, cls, nullptr };
            size_t sizes[] = { back ? ny : nx, back ? nx : ny, cls ? size_t(x.w) : 0, 0 };
            if (op == SpatialOperation::PrependTokenForward && !cls) { return VKDNN_STATUS_BAD_PARAM; }
            if (op == SpatialOperation::PrependTokenBackward && !x.gradient)
            {
                sizes[1] = 0;
                p.count = x.w;
            }
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnPrependTokenForwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* cls, vkdnnTensorView y) { return tokenLayout(h, x, y, cls, 0, 0, SpatialOperation::PrependTokenForward); }
vkdnnStatus_t vkdnnPrependTokenForwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, const float* cls, vkdnnTensorView y) { return tokenLayout(h, x, y, cls, 0, 0, SpatialOperation::PrependTokenForward, true); }
vkdnnStatus_t vkdnnPrependTokenBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, float* cls, vkdnnTensorView y, float beta, float betaCls) { return tokenLayout(h, x, y, cls, beta, betaCls, SpatialOperation::PrependTokenBackward); }
vkdnnStatus_t vkdnnPrependTokenBackwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, float* cls, vkdnnTensorView y, float beta, float betaCls) { return tokenLayout(h, x, y, cls, beta, betaCls, SpatialOperation::PrependTokenBackward, true); }
vkdnnStatus_t vkdnnFirstTokenForwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y) { return tokenLayout(h, x, y, nullptr, 0, 0, SpatialOperation::FirstTokenForward); }
vkdnnStatus_t vkdnnFirstTokenForwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y) { return tokenLayout(h, x, y, nullptr, 0, 0, SpatialOperation::FirstTokenForward, true); }
vkdnnStatus_t vkdnnFirstTokenBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float beta) { return tokenLayout(h, x, y, nullptr, beta, 0, SpatialOperation::FirstTokenBackward); }
vkdnnStatus_t vkdnnFirstTokenBackwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float beta) { return tokenLayout(h, x, y, nullptr, beta, 0, SpatialOperation::FirstTokenBackward, true); }

vkdnnStatus_t vkdnnLinearForwardBFloat16(vkdnnHandle_t handle, uint32_t rows, uint32_t depth, uint32_t cols, const uint16_t* input, const uint16_t* weight, const float* bias, float* output)
{
    return guarded(handle, [&]
        {
            if (!rows || !depth || !cols)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (depth > UINT32_MAX - 24 || rows > UINT32_MAX - 64 || cols > UINT32_MAX - 64 || uint64_t(rows) * depth > UINT32_MAX || uint64_t(rows) * cols > UINT32_MAX || uint64_t(cols) * depth > UINT32_MAX)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            const size_t bytes = size_t(rows) * cols * sizeof(float);
            const size_t biasBytes = size_t(cols) * sizeof(float);
            auto status = validateTensorBuffer(handle->device, bias, biasBytes, sizeof(float));
            if (status != vkdnnSuccess) { return mapStatus(status); }
            const auto dst = reinterpret_cast<uintptr_t>(output);
            const auto src = reinterpret_cast<uintptr_t>(bias);
            if (src < dst + bytes && dst < src + biasBytes) { return VKDNN_STATUS_NOT_SUPPORTED; }
            GemmParams product{};
            product.m = product.lda = product.ldc = cols;
            product.n = rows;
            product.k = product.ldb = depth;
            product.alpha = 1;
            product.batches = 1;
            const uint64_t elements = uint64_t(rows) * cols;
            const bool fullTiles = cols % 64 == 0 && elements >= 1024 * 1024 && depth >= 128 && depth <= 4096 && depth % 64 == 0;
            const bool compactTiles = (elements < 1024 * 1024 && (depth <= 1024 || (depth <= 2048 && elements >= 32768)))
                || (rows >= 128 && cols % 64 && depth >= 32 && depth <= 1024 && depth % 8 == 0);
            const bool splitTiles = depth > 2048 && depth <= 32768 && depth % 32 == 0 && cols % 8 == 0 && elements >= 32768 && elements <= 524288;
            if ((fullTiles || compactTiles || splitTiles) && vkdnn::isNvidiaVendor(handle->vendorId))
            {
                status = runtimeBf16Linear(handle->device, weight, input, output, bias, product);
                if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
            }
            status = runtimeBf16Gemm(handle->device, weight, size_t(cols) * depth * sizeof(uint16_t),
                input, size_t(rows) * depth * sizeof(uint16_t), output, bytes, product, false);
            if (status != vkdnnSuccess) { return mapStatus(status); }
            ComputeParams add{};
            add.op = COMPUTE_ELEMENTWISE;
            add.alpha = add.beta = 1;
            add.count = rows * cols;
            add.n = add.h = add.w = add.oh = add.ow = 1;
            add.outputC = add.c = cols;
            return mapStatus(runtimeCompute(handle->device, bias, biasBytes, output, bytes, add));
        });
}
vkdnnStatus_t vkdnnLinearForwardEx(vkdnnHandle_t handle, uint32_t rows, uint32_t depth, uint32_t cols, const float* input, const float* weight, const float* bias, float* output)
{
    return guarded(handle, [&]
        {
            if (!rows || !depth || !cols)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (depth > UINT32_MAX - 24 || rows > UINT32_MAX - 64 || cols > UINT32_MAX - 64 || uint64_t(rows) * depth > UINT32_MAX || uint64_t(rows) * cols > UINT32_MAX || uint64_t(cols) * depth > UINT32_MAX)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            SpatialParams p{};
            p.op = spatialValue(SpatialOperation::LinearForward);
            p.count = rows * cols;
            p.h = rows;
            p.w = cols;
            p.c = depth;
            const void* addr[] = { weight, input, output, bias };
            size_t sizes[] = { cols * depth, rows * depth, rows * cols, cols };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
static vkdnnStatus_t l1LossMeanForward(vkdnnHandle_t handle, size_t count, const void* prediction, const void* target, float* loss, bool bf16)
{
    return guarded(handle, [&]
        {
            if (!count || count > UINT32_MAX)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            SpatialParams p{};
            p.op = spatialValue(SpatialOperation::L1LossMean);
            p.count = uint32_t(count);
            const void* addr[] = { prediction, target, loss, nullptr };
            size_t sizes[] = { count, count, 1, 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnL1LossMeanForwardEx(vkdnnHandle_t handle, size_t count, const float* prediction, const float* target, float* loss)
{
    return l1LossMeanForward(handle, count, prediction, target, loss, false);
}
vkdnnStatus_t vkdnnL1LossMeanForwardBFloat16(vkdnnHandle_t handle, size_t count, const uint16_t* prediction, const uint16_t* target, float* loss)
{
    return l1LossMeanForward(handle, count, prediction, target, loss, true);
}
static vkdnnStatus_t indexedCrossEntropy(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, const float* state, float scale, float beta, bool back, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            const auto size = viewCount(logits);
            if (!size)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::IndexedCrossEntropyBackward : SpatialOperation::IndexedCrossEntropyForward);
            p.count = size / logits.c;
            p.w = uint32_t(logits.h) * logits.w;
            p.c = logits.c;
            p.position = uint32_t(ignoreIndex);
            p.betaCls = scale;
            p.beta = beta;
            const void* addr[] = { logits.data, labels, back ? logits.gradient : state, back ? state : nullptr };
            size_t sizes[] = { size, p.count, back ? size : size_t(2), back ? size_t(2) : size_t(0) };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnIndexedCrossEntropyForwardEx(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, float* lossAndCount)
{
    return indexedCrossEntropy(handle, logits, labels, ignoreIndex, lossAndCount, 1, 0, false);
}
vkdnnStatus_t vkdnnIndexedCrossEntropyForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, float* lossAndCount)
{
    return indexedCrossEntropy(handle, logits, labels, ignoreIndex, lossAndCount, 1, 0, false, true);
}
vkdnnStatus_t vkdnnIndexedCrossEntropyBackwardEx(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, const float* lossAndCount, float scale, float beta)
{
    return indexedCrossEntropy(handle, logits, labels, ignoreIndex, lossAndCount, scale, beta, true);
}
vkdnnStatus_t vkdnnIndexedCrossEntropyBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView logits, const int32_t* labels, int32_t ignoreIndex, const float* lossAndCount, float scale, float beta)
{
    return indexedCrossEntropy(handle, logits, labels, ignoreIndex, lossAndCount, scale, beta, true, true);
}

static vkdnnStatus_t reflectPad(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y, float beta, bool back, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            auto small = viewCount(x), large = viewCount(y);
            if (!small || !large || x.n != y.n || x.c != y.c || x.w > y.w || x.h > y.h || (y.w - x.w) % 2 || (y.h - x.h) % 2 || (y.w - x.w) / 2 >= x.w || (y.h - x.h) / 2 >= x.h)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::ReflectPadBackward : SpatialOperation::ReflectPadForward);
            p.count = back ? small : large;
            p.w = x.w;
            p.h = x.h;
            p.c = y.w;
            p.n = y.h;
            p.beta = beta;
            const void* addr[] = { back ? y.gradient : x.data, back ? x.gradient : y.data, nullptr, nullptr };
            size_t sizes[] = { back ? large : small, back ? small : large, 0, 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnReflectPadForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output) { return reflectPad(handle, input, output, 0, false); }
vkdnnStatus_t vkdnnReflectPadForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output) { return reflectPad(handle, input, output, 0, false, true); }
vkdnnStatus_t vkdnnReflectPadBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta) { return reflectPad(handle, input, output, beta, true); }
vkdnnStatus_t vkdnnReflectPadBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta) { return reflectPad(handle, input, output, beta, true, true); }

vkdnnStatus_t vkdnnCTCLossEx(vkdnnHandle_t handle, int timeSteps, int batch, int classes, const float* logProbabilities,
    const int* labels, int maxLabels, const int* labelLengths, const int* inputLengths, int blank, int zeroInfinity, float* costs, float* gradients)
{
    return guarded(handle, [&]
        {
            if (timeSteps <= 0 || batch <= 0 || classes <= 0 || maxLabels < 0 || blank < 0 || blank >= classes || (zeroInfinity != 0 && zeroInfinity != 1)) { return VKDNN_STATUS_BAD_PARAM; }
            if (uint64_t(timeSteps) * batch > UINT32_MAX / uint32_t(classes) || uint64_t(batch) * maxLabels > UINT32_MAX) { return VKDNN_STATUS_NOT_SUPPORTED; }
            vkdnn::CtcParams p{ uint32_t(timeSteps), uint32_t(batch), uint32_t(classes), uint32_t(maxLabels), uint32_t(blank), uint32_t(zeroInfinity), uint32_t(gradients != nullptr), {} };
            size_t count = size_t(timeSteps) * batch * classes;
            const void* addr[] = { logProbabilities, labels, labelLengths, inputLengths, costs, gradients };
            size_t sizes[] = { count, size_t(maxLabels) * batch, size_t(batch), size_t(batch), size_t(batch), gradients ? count : 0 };
            return mapStatus(vkdnn::runtimeCtc(handle->device, addr, sizes, p));
        });
}

static vkdnnStatus_t sampleGrid(vkdnnHandle_t handle, vkdnnTensorView x, const float* grid, vkdnnTensorView y, float* dGrid, int alignCorners, float betaData, float betaGrid, bool backward)
{
    return guarded(handle, [&]
        {
            const auto input = viewCount(x), output = viewCount(y);
            if (!input || !output || x.n != y.n || x.c != y.c || (alignCorners != 0 && alignCorners != 1)
                || !std::isfinite(betaData) || !std::isfinite(betaGrid)) { return VKDNN_STATUS_BAD_PARAM; }
            if (x.w > 16777216 || x.h > 16777216) { return VKDNN_STATUS_NOT_SUPPORTED; }
            const size_t fields = size_t(output / y.c) * 2;
            SpatialParams p{};
            p.op = spatialValue(backward ? SpatialOperation::WarpBackward : SpatialOperation::WarpForward);
            p.count = backward ? input : output;
            p.w = x.w;
            p.h = x.h;
            p.c = x.c;
            p.n = y.h * y.w;
            p.interleaved = 1 + alignCorners;
            p.beta = betaData;
            p.betaCls = betaGrid;
            const void* addr[] = { x.data, backward ? x.gradient : y.data, grid, y.gradient, dGrid };
            size_t sizes[] = { input, p.count, fields, backward ? output : 0u, fields };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnSpatialTfSamplerForwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* grid, vkdnnTensorView y, int alignCorners)
{
    return sampleGrid(h, x, grid, y, nullptr, alignCorners, 0, 0, false);
}
vkdnnStatus_t vkdnnSpatialTfSamplerBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* grid, vkdnnTensorView y, float* dGrid, int alignCorners, float betaData, float betaGrid)
{
    return sampleGrid(h, x, grid, y, dGrid, alignCorners, betaData, betaGrid, true);
}

static vkdnnStatus_t flowWarp(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float beta, uint32_t op, float betaFlow = 0)
{
    return guarded(handle, [&]
        {
            const auto total = viewCount(x), fields = viewCount(flow);
            if (!total || !fields || x.n != y.n || x.c != y.c || x.h != y.h || x.w != y.w || flow.n != x.n || flow.c != 2 || flow.h != x.h || flow.w != x.w || !std::isfinite(beta) || !std::isfinite(betaFlow)) { return VKDNN_STATUS_BAD_PARAM; }
            if (x.h > 16777216 || x.w > 16777216) { return VKDNN_STATUS_NOT_SUPPORTED; }
            SpatialParams p{};
            p.op = uint32_t(op);
            p.w = x.w;
            p.h = x.h;
            p.c = x.c;
            p.count = op == spatialValue(SpatialOperation::WarpBackwardFlow) ? fields / 2 : total;
            p.beta = beta;
            p.betaCls = betaFlow;
            const void* result = op == spatialValue(SpatialOperation::WarpForward) ? y.data : x.gradient;
            const void* addr[] = { op == spatialValue(SpatialOperation::WarpBackwardData) ? y.gradient : x.data, op == spatialValue(SpatialOperation::WarpBackwardFlow) ? flow.gradient : result, flow.data, y.gradient, flow.gradient };
            size_t sizes[] = { total, op == spatialValue(SpatialOperation::WarpBackwardFlow) ? fields : total, fields, (op == spatialValue(SpatialOperation::WarpBackwardFlow) || op == spatialValue(SpatialOperation::WarpBackward)) ? total : 0u, fields };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnWarpForwardEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y) { return flowWarp(handle, x, flow, y, 0, spatialValue(SpatialOperation::WarpForward)); }
vkdnnStatus_t vkdnnWarpBackwardDataEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float beta) { return flowWarp(handle, x, flow, y, beta, spatialValue(SpatialOperation::WarpBackwardData)); }
vkdnnStatus_t vkdnnWarpBackwardFlowEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float beta) { return flowWarp(handle, x, flow, y, beta, spatialValue(SpatialOperation::WarpBackwardFlow)); }
vkdnnStatus_t vkdnnWarpBackwardEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView flow, vkdnnTensorView y, float betaData, float betaFlow)
{
    return flowWarp(handle, x, flow, y, betaData, spatialValue(SpatialOperation::WarpBackward), betaFlow);
}
vkdnnStatus_t vkdnnWindowMaskEx(vkdnnHandle_t handle, vkdnnTensorView labels, vkdnnTensorView mask, float maskedValue)
{
    return guarded(handle, [&]
        {
            const auto count = viewCount(mask), regions = viewCount(labels);
            if (!count || !regions || labels.n != mask.n || labels.c != mask.c || labels.h != 1 || labels.w != mask.w || mask.w != mask.h || std::isnan(maskedValue)) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = spatialValue(SpatialOperation::WindowMask);
            p.w = labels.w;
            p.count = count;
            p.beta = maskedValue;
            const void* addr[] = { labels.data, mask.data, nullptr, nullptr };
            size_t sizes[] = { regions, count, 0, 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}

static vkdnnStatus_t prelu(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta, SpatialOperation op, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            const auto total = viewCount(x), channels = viewCount(slope);
            if (!total || x.n != y.n || x.c != y.c || x.h != y.h || x.w != y.w || (channels != 1 && channels != uint32_t(x.c)) || !std::isfinite(beta)) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(op);
            p.w = x.w * x.h;
            p.c = channels;
            p.count = total;
            p.beta = beta;
            const bool dw = op == SpatialOperation::PReluBackwardSlope;
            const void* result = op == SpatialOperation::PReluForward ? y.data : x.gradient;
            const void* addr[] = { x.data, dw ? slope.gradient : result, dw ? nullptr : slope.data, y.gradient };
            size_t sizes[] = { total, dw ? channels : total, dw ? 0u : channels, op == SpatialOperation::PReluForward ? 0u : total };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnPReluForwardEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y) { return prelu(handle, x, slope, y, 0, SpatialOperation::PReluForward); }
vkdnnStatus_t vkdnnPReluBackwardDataEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta) { return prelu(handle, x, slope, y, beta, SpatialOperation::PReluBackwardData); }
vkdnnStatus_t vkdnnPReluBackwardSlopeEx(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta) { return prelu(handle, x, slope, y, beta, SpatialOperation::PReluBackwardSlope); }

vkdnnStatus_t vkdnnPReluForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y) { return prelu(handle, x, slope, y, 0, SpatialOperation::PReluForward, true); }
vkdnnStatus_t vkdnnPReluBackwardDataBFloat16(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta) { return prelu(handle, x, slope, y, beta, SpatialOperation::PReluBackwardData, true); }
vkdnnStatus_t vkdnnPReluBackwardSlopeBFloat16(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView slope, vkdnnTensorView y, float beta) { return prelu(handle, x, slope, y, beta, SpatialOperation::PReluBackwardSlope, true); }

static vkdnnStatus_t bilinear(vkdnnHandle_t handle, vkdnnTensorView x, vkdnnTensorView y, float beta, bool back, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            auto small = viewCount(x), large = viewCount(y);
            if (!small || !large || x.n != y.n || x.c != y.c || !std::isfinite(beta)) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::BilinearBackward : SpatialOperation::BilinearForward);
            p.w = x.w;
            p.h = x.h;
            p.c = y.w;
            p.n = y.h;
            p.beta = beta;
            p.count = back ? small : large;
            const void* addr[] = { back ? y.gradient : x.data, back ? x.gradient : y.data, nullptr, nullptr };
            size_t sizes[] = { back ? large : small, back ? small : large, 0, 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p, bf16));
        });
}
vkdnnStatus_t vkdnnBilinearForwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y) { return bilinear(h, x, y, 0, false); }
vkdnnStatus_t vkdnnBilinearForwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y) { return bilinear(h, x, y, 0, false, true); }
vkdnnStatus_t vkdnnBilinearBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float beta) { return bilinear(h, x, y, beta, true); }
vkdnnStatus_t vkdnnBilinearBackwardBFloat16(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, float beta) { return bilinear(h, x, y, beta, true, true); }

static vkdnnStatus_t relativeFourier(vkdnnHandle_t handle, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float reference, float beta, bool back)
{
    return guarded(handle, [&]
        {
            auto coords = viewCount(xy), links = viewCount(edges), values = viewCount(features);
            if (!coords || !links || !values || coords / 2 > 16777216 || xy.w != 2 || xy.c != 1 || edges.n != xy.n || edges.c != 1 || edges.h != xy.h || bands < 0 || bands > 20 || !(reference > 0 && std::isfinite(reference)) || features.n != xy.n || features.c != xy.h || features.h != edges.w || features.w != 2 + 4 * bands) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::RelativeFourierBackward : SpatialOperation::RelativeFourierForward);
            p.w = edges.w;
            p.h = coords / 2;
            p.c = bands;
            p.n = features.w;
            p.betaCls = reference;
            p.beta = beta;
            p.count = back ? coords : links;
            const void* addr[] = { xy.data, back ? xy.gradient : features.data, edges.data, back ? features.gradient : nullptr };
            size_t sizes[] = { coords, back ? coords : values, links, back ? values : 0 };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnRelativeFourierForwardEx(vkdnnHandle_t h, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float reference) { return relativeFourier(h, xy, edges, features, bands, reference, 0, false); }
vkdnnStatus_t vkdnnRelativeFourierBackwardEx(vkdnnHandle_t h, vkdnnTensorView xy, vkdnnTensorView edges, vkdnnTensorView features, int bands, float reference, float beta) { return relativeFourier(h, xy, edges, features, bands, reference, beta, true); }

static vkdnnStatus_t maskedLoss(vkdnnHandle_t handle, vkdnnTensorView x, const float* labels, const float* weights, vkdnnMaskedLoss loss, float epsilon, float alpha, float beta, float* result, bool back)
{
    return guarded(handle, [&]
        {
            auto count = viewCount(x);
            if (!count || (loss != VKDNN_MASKED_BCE_WITH_LOGITS && loss != VKDNN_MASKED_DICE) || !(std::isfinite(epsilon) && epsilon > 0)) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(back ? SpatialOperation::MaskedLossBackward : SpatialOperation::MaskedLossForward);
            p.w = count;
            p.count = 1;
            p.c = loss;
            p.epsilon = epsilon;
            p.betaCls = alpha;
            p.beta = beta;
            const void* addr[] = { x.data, back ? x.gradient : result, labels, weights };
            size_t sizes[] = { count, back ? count : 1, count, count };
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnMaskedLossForwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* labels, const float* weights, vkdnnMaskedLoss loss, float eps, float* result) { return maskedLoss(h, x, labels, weights, loss, eps, 1, 0, result, false); }
vkdnnStatus_t vkdnnMaskedLossBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* labels, const float* weights, vkdnnMaskedLoss loss, float eps, float alpha, float beta) { return maskedLoss(h, x, labels, weights, loss, eps, alpha, beta, nullptr, true); }

static vkdnnStatus_t windowMap(vkdnnHandle_t handle, vkdnnTensorView x, const float* windows, const float* valid, vkdnnTensorView y, float arg, SpatialOperation op)
{
    return guarded(handle, [&]
        {
            auto nx = viewCount(x), ny = viewCount(y);
            if (!nx || !ny || x.n != y.n) { return VKDNN_STATUS_BAD_PARAM; }
            SpatialParams p{};
            p.op = uint32_t(op);
            p.w = x.w;
            p.h = x.h;
            p.c = x.c;
            p.n = x.n;
            p.count = nx;
            p.beta = arg;
            bool back = op == SpatialOperation::OverlapFusionBackward;
            const void* addr[] = { back ? y.gradient : x.data, back ? x.gradient : y.data, valid, windows };
            size_t sizes[] = { nx, ny, size_t(x.w) * x.h * x.n, size_t(x.n) * 5 };
            if (op == SpatialOperation::SpatialNeighborsForward)
            {
                if (x.c != 1 || x.w != 2 || y.c != 1 || y.h != x.h || nx / 2 > 16777216 || !(arg > 0 && std::isfinite(arg))) { return VKDNN_STATUS_BAD_PARAM; }
                p.count = nx / 2;
                p.w = y.w;
                sizes[2] = p.count;
                sizes[3] = x.n;
            }
            else
            {
                if (x.w != y.w || x.h != y.h || x.c != y.c) { return VKDNN_STATUS_BAD_PARAM; }
                if (op == SpatialOperation::ZeroInvalid)
                {
                    if (x.c != 1) { return VKDNN_STATUS_BAD_PARAM; }
                    sizes[2] = size_t(x.n) * x.h;
                    sizes[3] = 0;
                }
            }
            return mapStatus(runtimeSpatial(handle->device, addr, sizes, p));
        });
}
vkdnnStatus_t vkdnnOverlapFusionForwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* windows, const float* valid, vkdnnTensorView y) { return windowMap(h, x, windows, valid, y, 0, SpatialOperation::OverlapFusionForward); }
vkdnnStatus_t vkdnnOverlapFusionBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, const float* windows, const float* valid, vkdnnTensorView y, float beta) { return windowMap(h, x, windows, valid, y, beta, SpatialOperation::OverlapFusionBackward); }
vkdnnStatus_t vkdnnZeroInvalidEx(vkdnnHandle_t h, vkdnnTensorView x, const float* valid, vkdnnTensorView y, float beta) { return windowMap(h, x, nullptr, valid, y, beta, SpatialOperation::ZeroInvalid); }
vkdnnStatus_t vkdnnSpatialNeighborsEx(vkdnnHandle_t h, vkdnnTensorView xy, const float* ids, const float* valid, float radius, vkdnnTensorView edges) { return windowMap(h, xy, ids, valid, edges, radius, SpatialOperation::SpatialNeighborsForward); }

static vkdnnStatus_t elementPow(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias, bool bf16)
{
    return guarded(handle, [&]
        {
            auto count = viewCount(input);
            if (!count || input.n != output.n || input.c != output.c || input.h != output.h || input.w != output.w) { return VKDNN_STATUS_BAD_PARAM; }
            ComputeParams p{};
            p.op = COMPUTE_POWER;
            p.count = count;
            p.alpha = exponent;
            p.beta = bias;
            const size_t width = bf16 ? sizeof(uint16_t) : sizeof(float);
            return mapStatus(runtimeCompute(handle->device, input.data, size_t(count) * width, output.data, size_t(count) * width, p, false, bf16));
        });
}
vkdnnStatus_t vkdnnElementPowEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias)
{
    return elementPow(handle, input, output, exponent, bias, false);
}
vkdnnStatus_t vkdnnElementPowBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float exponent, float bias)
{
    return elementPow(handle, input, output, exponent, bias, true);
}

static vkdnnStatus_t permuteDevice(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const void* x, void* y, float beta, bool bf16);
static vkdnnStatus_t blockLayout(vkdnnHandle_t handle, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta, bool backward, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            auto count = viewCount(image);
            if (!count || viewCount(packed) != count || packed.n != image.n || block <= 0 || image.w % block || image.h % block) { return VKDNN_STATUS_BAD_PARAM; }
            int w = image.w / block, h = image.h / block, features = image.c * block * block;
            if (layout == VKDNN_SPACE_TO_DEPTH)
            {
                if (packed.w != w || packed.h != h || packed.c != features) { return VKDNN_STATUS_BAD_PARAM; }
            }
            else if (layout == VKDNN_PATCH_TOKENS)
            {
                if (packed.w != features || packed.h != w * h || packed.c != 1) { return VKDNN_STATUS_BAD_PARAM; }
            }
            else
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            if (bf16)
            {
                const int axesDepth[] = { 0, 1, 3, 5, 2, 4 };
                const int axesTokens[] = { 0, 2, 4, 1, 3, 5 };
                const auto* order = layout == VKDNN_SPACE_TO_DEPTH ? axesDepth : axesTokens;
                const int shape[] = { image.n, image.c, h, block, w, block };
                int inverse[6], reordered[6];
                for (int i = 0; i < 6; ++i)
                {
                    inverse[order[i]] = i;
                    reordered[i] = shape[order[i]];
                }
                const int* dims = backward ? reordered : shape;
                const int* axes = backward ? inverse : order;
                return permuteDevice(handle, 6, dims, axes, backward ? packed.gradient : image.data, backward ? image.gradient : packed.data, beta, true);
            }
            ComputeParams p{};
            p.op = COMPUTE_BLOCK_LAYOUT;
            p.mode = layout;
            p.sh = backward;
            p.w = image.w;
            p.h = image.h;
            p.c = image.c;
            p.ow = w;
            p.oh = h;
            p.kw = block;
            p.alpha = 1;
            p.beta = beta;
            p.count = count;
            return mapStatus(runtimeCompute(handle->device, backward ? packed.gradient : image.data, size_t(count) * 4, backward ? image.gradient : packed.data, size_t(count) * 4, p));
        });
}
vkdnnStatus_t vkdnnBlockLayoutForwardEx(vkdnnHandle_t h, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout) { return blockLayout(h, image, packed, block, layout, 0, false); }
vkdnnStatus_t vkdnnBlockLayoutForwardBFloat16(vkdnnHandle_t h, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout) { return blockLayout(h, image, packed, block, layout, 0, false, true); }
vkdnnStatus_t vkdnnBlockLayoutBackwardEx(vkdnnHandle_t h, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta) { return blockLayout(h, image, packed, block, layout, beta, true); }
vkdnnStatus_t vkdnnBlockLayoutBackwardBFloat16(vkdnnHandle_t h, vkdnnTensorView image, vkdnnTensorView packed, int block, vkdnnBlockLayout layout, float beta) { return blockLayout(h, image, packed, block, layout, beta, true, true); }
static vkdnnStatus_t permuteDevice(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const void* x, void* y, float beta, bool bf16)
{
    if (rank < 1 || rank > 6 || !dimensions || !axes || !x || !y) { return VKDNN_STATUS_BAD_PARAM; }
    uint32_t strides[6]{}, count = 1, used = 0;
    for (int i = rank - 1; i >= 0; --i)
    {
        if (dimensions[i] <= 0 || axes[i] < 0 || axes[i] >= rank || (used & (1u << axes[i]))) { return VKDNN_STATUS_BAD_PARAM; }
        used |= 1u << axes[i];
        if (count > INT_MAX / uint32_t(dimensions[i])) { return VKDNN_STATUS_NOT_SUPPORTED; }
        strides[i] = count;
        count *= uint32_t(dimensions[i]);
    }
    ComputeParams p{};
    p.op = COMPUTE_PERMUTE_GENERAL;
    p.count = count;
    p.beta = beta;
    // Pack the six output extents and corresponding input strides, innermost first.
    uint32_t* sizes[] = { &p.w, &p.h, &p.c, &p.n, &p.ow, &p.oh };
    uint32_t* steps[] = { &p.kw, &p.kh, &p.sw, &p.sh, &p.pw, &p.ph };
    for (int i = 0; i < 6; i++)
    {
        *sizes[i] = 1;
        if (i < rank)
        {
            int a = axes[rank - 1 - i];
            *sizes[i] = uint32_t(dimensions[a]);
            *steps[i] = strides[a];
        }
    }
    p.mode = uint32_t(axes[rank - 1] == rank - 1);
    const size_t bytes = size_t(count) * (bf16 ? sizeof(uint16_t) : sizeof(float));
    return mapStatus(runtimeCompute(handle->device, x, bytes, y, bytes, p, false, bf16));
}
static vkdnnStatus_t permuteNd(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const void* x, void* y, float beta, bool bf16)
{
    return guarded(handle, [&]
        {
            return permuteDevice(handle, rank, dimensions, axes, x, y, beta, bf16);
        });
}

vkdnnStatus_t vkdnnPermuteNdEx(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const float* x, float* y, float beta)
{
    return permuteNd(handle, rank, dimensions, axes, x, y, beta, false);
}
vkdnnStatus_t vkdnnPermuteNdBFloat16(vkdnnHandle_t handle, int rank, const int* dimensions, const int* axes, const uint16_t* x, uint16_t* y, float beta)
{
    return permuteNd(handle, rank, dimensions, axes, x, y, beta, true);
}
vkdnnStatus_t vkdnnPermute4dEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int wa, int ha, int ca, int na, float beta)
{
    return guarded(handle, [&]
        {
            auto count = viewCount(input);
            if (!count || viewCount(output) != count) { return VKDNN_STATUS_BAD_PARAM; }
            int dim[] = { input.w, input.h, input.c, input.n }, out[] = { output.w, output.h, output.c, output.n }, axes[] = { wa, ha, ca, na };
            int used = 0;
            uint32_t strides[] = { 1, uint32_t(input.w), uint32_t(input.w * input.h), uint32_t(input.w * input.h * input.c) };
            for (int i = 0; i < 4; ++i)
            {
                int ax = axes[i];
                if (ax < 0 || ax > 3 || (used & (1 << ax)) || out[i] != dim[ax]) { return VKDNN_STATUS_BAD_PARAM; }
                used |= 1 << ax;
            }
            ComputeParams p{};
            p.op = COMPUTE_PERMUTE_4D;
            p.count = count;
            p.w = output.w;
            p.h = output.h;
            p.c = output.c;
            p.kw = strides[wa];
            p.kh = strides[ha];
            p.sw = strides[ca];
            p.sh = strides[na];
            p.alpha = 1;
            p.beta = beta;
            return mapStatus(runtimeCompute(handle->device, input.data, size_t(count) * 4, output.data, size_t(count) * 4, p));
        });
}

static vkdnnStatus_t reversePool(vkdnnHandle_t handle, vkdnnTensorView low, vkdnnTensorView high, int kh, int kw, int sh, int sw, int ph, int pw, float a, float b, bool backward)
{
    return guarded(handle, [&]
        {
            auto l = viewCount(low), h = viewCount(high);
            if (!l || !h || low.n != high.n || low.c != high.c || kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || ph >= kh || pw >= kw || int64_t(kh) * kw > INT_MAX || int64_t(high.h) + 2LL * ph > INT_MAX || int64_t(high.w) + 2LL * pw > INT_MAX) { return VKDNN_STATUS_BAD_PARAM; }
            auto shape = [](int d, int pad, int window, int stride, int target)
            {
                int64_t available = int64_t(d) + 2LL * pad - window;
                return available >= 0 && available / stride + 1 == target && int64_t(target - 1) * stride - pad < d;
            };
            if (!shape(high.h, ph, kh, sh, low.h) || !shape(high.w, pw, kw, sw, low.w)) { return VKDNN_STATUS_BAD_PARAM; }
            ComputeParams p{};
            p.op = backward ? COMPUTE_REVERSE_POOLING_BACKWARD : COMPUTE_REVERSE_POOLING_FORWARD;
            if (!backward && kh == 2 && kw == 2 && sh == 2 && sw == 2 && !ph && !pw && high.h == 2 * low.h && high.w == 2 * low.w) { p.op = COMPUTE_REVERSE_POOLING_UPSAMPLE; }
            p.count = backward ? l : h;
            p.h = low.h;
            p.w = low.w;
            p.oh = high.h;
            p.ow = high.w;
            p.kh = kh;
            p.kw = kw;
            p.sh = sh;
            p.sw = sw;
            p.ph = ph;
            p.pw = pw;
            p.alpha = a;
            p.beta = b;
            const size_t xElems = backward ? h : l;
            const size_t xBytes = a != 0 ? xElems * 4 : 0;
            return mapStatus(runtimeCompute(handle->device, backward ? high.gradient : low.data, xBytes, backward ? low.gradient : high.data, size_t(p.count) * 4, p));
        });
}
vkdnnStatus_t vkdnnReversePoolingForwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, int kh, int kw, int sh, int sw, int ph, int pw, float a, float b) { return reversePool(h, x, y, kh, kw, sh, sw, ph, pw, a, b, false); }
vkdnnStatus_t vkdnnReversePoolingBackwardEx(vkdnnHandle_t h, vkdnnTensorView x, vkdnnTensorView y, int kh, int kw, int sh, int sw, int ph, int pw, float a, float b) { return reversePool(h, x, y, kh, kw, sh, sw, ph, pw, a, b, true); }
vkdnnStatus_t vkdnnLayerNormForwardStatsEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, const float* bias, float epsilon, float* y, float* stats)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX || !(epsilon > 0 && std::isfinite(epsilon))) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            p.epsilon = epsilon;
            return mapStatus(runtimeRms(handle->device, p, x, scale, stats, nullptr, y, nullptr, false, true, bias, true));
        });
}
vkdnnStatus_t vkdnnLayerNormForwardStatsBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* bias, float epsilon, uint16_t* y, float* stats)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX || !(epsilon > 0 && std::isfinite(epsilon))) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            p.epsilon = epsilon;
            if (width % 32 == 0 && width <= 2048 && vkdnn::isNvidiaVendor(handle->vendorId))
            {
                auto status = runtimeRms(handle->device, p, x, scale, stats, nullptr, y, nullptr, false, true, bias, true, true);
                if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
            }
            const size_t count = size_t(rows) * width;
            return mapStatus(tensorCompute(handle, VKDNN_DATA_BFLOAT16, { x, count }, {}, {}, y, count, 0, false,
                [&](const void* input, const void*, const void*, void* result)
                {
                    return runtimeRms(handle->device, p, input, scale, stats, nullptr, result, nullptr, false, true, bias, true);
                }));
        });
}
vkdnnStatus_t vkdnnLayerNormBackwardStatsEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, const float* stats, const float* dy, float* dx, float* dscale, float* dbias)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            return mapStatus(runtimeRms(handle->device, p, x, scale, stats, dy, dx, dscale, true, true, dbias, true));
        });
}
vkdnnStatus_t vkdnnLayerNormBackwardStatsBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* stats, const uint16_t* dy, uint16_t* dx, float* dscale, float* dbias)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            if (width % 32 == 0 && width <= 2048 && vkdnn::isNvidiaVendor(handle->vendorId))
            {
                auto status = runtimeRms(handle->device, p, x, scale, stats, dy, dx, dscale, true, true, dbias, true, true);
                if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
            }
            const size_t count = size_t(rows) * width;
            return mapStatus(tensorCompute(handle, VKDNN_DATA_BFLOAT16, { x, count }, { dy, count }, {}, dx, count, 0, false,
                [&](const void* input, const void* gradient, const void*, void* result)
                {
                    return runtimeRms(handle->device, p, input, scale, stats, gradient, result, dscale, true, true, dbias, true);
                }));
        });
}
vkdnnStatus_t vkdnnRmsNormForwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, float epsilon, float* y, float* inverse)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX || !(epsilon > 0 && std::isfinite(epsilon))) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            p.epsilon = epsilon;
            return mapStatus(runtimeRms(handle->device, p, x, scale, nullptr, nullptr, y, inverse, false));
        });
}
vkdnnStatus_t vkdnnRmsNormForwardBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, float epsilon, uint16_t* y, float* inverse)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX || !(epsilon > 0 && std::isfinite(epsilon))) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            p.epsilon = epsilon;
            const size_t count = size_t(rows) * width;
            return mapStatus(tensorCompute(handle, VKDNN_DATA_BFLOAT16, { x, count }, {}, {}, y, count, 0, false,
                [&](const void* input, const void*, const void*, void* result)
                {
                    return runtimeRms(handle->device, p, input, scale, nullptr, nullptr, result, inverse, false);
                }));
        });
}
vkdnnStatus_t vkdnnRmsNormBackwardEx(vkdnnHandle_t handle, int rows, int width, const float* x, const float* scale, const float* inverse, const float* dy, float* dx, float* dscale)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            return mapStatus(runtimeRms(handle->device, p, x, scale, inverse, dy, dx, dscale, true));
        });
}
vkdnnStatus_t vkdnnRmsNormBackwardBFloat16(vkdnnHandle_t handle, int rows, int width, const uint16_t* x, const float* scale, const float* inverse, const uint16_t* dy, uint16_t* dx, float* dscale)
{
    return guarded(handle, [&]
        {
            if (rows <= 0 || width <= 0 || uint64_t(rows) * width > UINT32_MAX) { return VKDNN_STATUS_BAD_PARAM; }
            RmsParams p{};
            p.rows = rows;
            p.width = width;
            const size_t count = size_t(rows) * width;
            return mapStatus(tensorCompute(handle, VKDNN_DATA_BFLOAT16, { x, count }, { dy, count }, {}, dx, count, 0, false,
                [&](const void* input, const void* gradient, const void*, void* result)
                {
                    return runtimeRms(handle->device, p, input, scale, inverse, gradient, result, dscale, true);
                }));
        });
}

vkdnnStatus_t vkdnnAdamUpdateEx(vkdnnHandle_t handle, vkdnnTensorView g, vkdnnTensorView m, vkdnnTensorView v, vkdnnTensorView d, float b1, float b2, float eps, float step)
{
    return guarded(handle, [&]
        {
            auto n = viewCount(g);
            auto same = [&](vkdnnTensorView t)
            {
                return g.n == t.n && g.c == t.c && g.h == t.h && g.w == t.w;
            };
            if (!n || !same(m) || !same(v) || !same(d) || !(b1 >= 0 && b1 < 1 && b2 >= 0 && b2 < 1 && eps > 0 && step >= 1 && std::isfinite(eps) && std::isfinite(step))) { return VKDNN_STATUS_BAD_PARAM; }
            ActivationBackwardParams p{};
            p.count = n;
            p.mode = ACT_BACKWARD_ADAM;
            p.alpha = b1;
            p.beta = b2;
            p.epsilon = eps;
            p.correction1 = 1 - std::pow(b1, step);
            p.correction2 = 1 - std::pow(b2, step);
            return mapStatus(runtimeActivationBackward(handle->device, g.data, m.data, v.data, d.data, size_t(n) * 4, p));
        });
}

#include "basic_training_public.h"
#include "matrix_data_loss_public.h"

vkdnnStatus_t vkdnnPoolingForward(vkdnnHandle_t handle, vkdnnPoolingDescriptor_t pool, const void* alpha,
    vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t yd, void* y)
{
    return guarded([&]
        {
            if (!pools.count(pool) || !pool->initialized || !tensor(xd) || !tensor(yd))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            int h, w;
            if (!outputDim(pool, xd, h, w) || yd->n != xd->n || yd->c != xd->c || yd->h != uint32_t(h) || yd->w != uint32_t(w))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ComputeParams p{};
            p.op = COMPUTE_POOLING_FORWARD;
            p.mode = pool->mode;
            p.nan = pool->nan;
            p.kh = pool->kh;
            p.kw = pool->kw;
            p.ph = pool->ph;
            p.pw = pool->pw;
            p.sh = pool->sh;
            p.sw = pool->sw;
            return execute(handle, alpha, xd, x, beta, yd, y, p);
        });
}
vkdnnStatus_t vkdnnSoftmaxForward(vkdnnHandle_t handle, vkdnnSoftmaxAlgorithm_t algo, vkdnnSoftmaxMode_t mode,
    const void* alpha, vkdnnTensorDescriptor_t xd, const void* x, const void* beta, vkdnnTensorDescriptor_t yd, void* y)
{
    return guarded([&]
        {
            if (algo != VKDNN_SOFTMAX_FAST && algo != VKDNN_SOFTMAX_ACCURATE && algo != VKDNN_SOFTMAX_LOG)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            if (mode != VKDNN_SOFTMAX_MODE_INSTANCE && mode != VKDNN_SOFTMAX_MODE_CHANNEL)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            if (!tensor(xd) || !tensor(yd) || !equal(xd, yd))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ComputeParams p{};
            p.op = COMPUTE_SOFTMAX_FORWARD;
            if (algo == VKDNN_SOFTMAX_LOG) { p.op = COMPUTE_SOFTMAX_LOG_FORWARD; }
            p.mode = mode;
            p.nan = algo;
            return execute(handle, alpha, xd, x, beta, yd, y, p);
        });
}
vkdnnStatus_t vkdnnSetTensor(vkdnnHandle_t handle, vkdnnTensorDescriptor_t yd, void* y, const void* value)
{
    return guarded(handle, [&]
        {
            if (!tensor(yd)) { return VKDNN_STATUS_BAD_PARAM; }
            ComputeParams p{};
            p.op = COMPUTE_SET_TENSOR;
            float zero = 0;
            return execute(handle, value, yd, nullptr, &zero, yd, y, p);
        });
}
vkdnnStatus_t vkdnnCreateOpTensorDescriptor(vkdnnOpTensorDescriptor_t* d)
{
    return guardedExclusive([&]
        {
            return create(d, tensorOps);
        });
}
vkdnnStatus_t vkdnnDestroyOpTensorDescriptor(vkdnnOpTensorDescriptor_t d)
{
    return guardedExclusive([&]
        {
            return destroy(d, tensorOps);
        });
}
vkdnnStatus_t vkdnnSetOpTensorDescriptor(vkdnnOpTensorDescriptor_t d, vkdnnOpTensorOp_t op,
    vkdnnDataType_t type, vkdnnNanPropagation_t nan)
{
    return guardedExclusive([&]
        {
            if (!tensorOps.count(d) || !nanOption(nan)) { return VKDNN_STATUS_BAD_PARAM; }
            if (type != VKDNN_DATA_FLOAT || (op != VKDNN_OP_TENSOR_ADD && op != VKDNN_OP_TENSOR_MUL))
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            *d = { true, op, nan };
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnGetOpTensorDescriptor(vkdnnOpTensorDescriptor_t d, vkdnnOpTensorOp_t* op,
    vkdnnDataType_t* type, vkdnnNanPropagation_t* nan)
{
    return guarded([&]
        {
            if (!tensorOps.count(d) || !d->initialized || !op || !type || !nan) { return VKDNN_STATUS_BAD_PARAM; }
            *op = d->op;
            *type = VKDNN_DATA_FLOAT;
            *nan = d->nan;
            return VKDNN_STATUS_SUCCESS;
        });
}
vkdnnStatus_t vkdnnOpTensor(vkdnnHandle_t handle, vkdnnOpTensorDescriptor_t d,
    const void* alpha1, vkdnnTensorDescriptor_t a, const void* ap,
    const void* alpha2, vkdnnTensorDescriptor_t b, const void* bp,
    const void* beta, vkdnnTensorDescriptor_t c, void* cp)
{
    return guarded(handle, [&]
        {
            if (!tensorOps.count(d) || !d->initialized || !tensor(a) || !tensor(b) || !tensor(c)
                || !equal(a, c) || b->type != c->type || (b->n != 1 && b->n != c->n) || (b->c != 1 && b->c != c->c)
                || (b->h != 1 && b->h != c->h) || (b->w != 1 && b->w != c->w))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ConvolutionParams p{};
            auto s = runtimeHostScalar(static_cast<const float*>(alpha1), p.gamma);
            if (s != vkdnnSuccess) { return mapStatus(s); }
            s = runtimeHostScalar(static_cast<const float*>(alpha2), p.delta);
            if (s != vkdnnSuccess) { return mapStatus(s); }
            s = runtimeHostScalar(static_cast<const float*>(beta), p.beta);
            if (s != vkdnnSuccess) { return mapStatus(s); }
            p.alpha = 1;
            p.op = CONV_OP_ELEMENTWISE;
            p.mode = d->op;
            p.nan = d->nan;
            p.count = c->count;
            p.n = b->n;
            p.c = b->c;
            p.h = b->h;
            p.w = b->w;
            p.k = c->c;
            p.oh = c->h;
            p.ow = c->w;
            if (a->type == VKDNN_DATA_BFLOAT16 && p.mode == VKDNN_OP_TENSOR_ADD && p.nan == VKDNN_NOT_PROPAGATE_NAN
                && p.gamma == 1 && p.delta == 1 && p.beta == 0 && b->n == 1 && b->c == c->c && b->h == 1 && b->w == c->w
                && !equal(b, c) && ap != bp)
            {
                const vkdnn::StepParams step{ vkdnn::TrainingStep::addBroadcast, c->count, c->h, c->w, c->c };
                const auto result = vkdnn::runSteps(handle->device, step, { { ap, bp, cp }, { a->count, b->count, c->count } }, true);
                if (result != vkdnnErrorNotSupported && result != vkdnnErrorInvalidValue) { return mapStatus(result); }
            }
            const size_t ac = p.gamma == 0 ? 0 : a->count;
            const size_t bc = p.delta == 0 ? 0 : b->count;
            return mapStatus(tensorCompute(handle, a->type, { ap, ac }, { bp, bc }, {}, cp, c->count, p.beta, equal(b, c),
                [&](const void* first, const void* second, const void*, void* result)
                {
                    return runtimeConvolution(handle->device, first, ac * sizeof(float), second, bc * sizeof(float), result, size_t(c->count) * sizeof(float), p);
                }));
        });
}
vkdnnStatus_t vkdnnSoftmaxBackward(vkdnnHandle_t handle, vkdnnSoftmaxAlgorithm_t algo, vkdnnSoftmaxMode_t mode,
    const void* alpha, vkdnnTensorDescriptor_t yd, const void* y, vkdnnTensorDescriptor_t dyDesc, const void* dy,
    const void* beta, vkdnnTensorDescriptor_t dxDesc, void* dx)
{
    return guarded(handle, [&]
        {
            if (algo != VKDNN_SOFTMAX_FAST && algo != VKDNN_SOFTMAX_ACCURATE && algo != VKDNN_SOFTMAX_LOG)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            if (mode != VKDNN_SOFTMAX_MODE_INSTANCE && mode != VKDNN_SOFTMAX_MODE_CHANNEL)
            {
                return VKDNN_STATUS_NOT_SUPPORTED;
            }
            if (!tensor(yd) || !tensor(dyDesc) || !tensor(dxDesc) || !equal(yd, dyDesc) || !equal(yd, dxDesc))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            ConvolutionParams p{};
            p.op = CONV_OP_SOFTMAX_BACKWARD;
            p.n = yd->n;
            p.mode = mode;
            p.nan = algo;
            p.count = yd->count;
            p.c = yd->c;
            p.h = yd->h;
            p.w = yd->w;
            const size_t bytes = size_t(yd->count) * sizeof(float);
            return executeConvolutionParams(handle, yd->type, alpha, beta, y, bytes, dy, bytes, dx, size_t(dxDesc->count) * 4, p);
        });
}

#include "absmax_public.h"
#include "training_steps_public.h"

#include "indexing_public.h"
#include "local_attention_public.h"
#include "moe_forward.h"
#include "roi_align_public.h"
#include "routing_embedding_public.h"
#include "training_public.h"
