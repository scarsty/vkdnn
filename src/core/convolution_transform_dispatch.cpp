#include "convolution_execution.h"
#include "convolution_transform_routes.h"
using namespace vkdnn;
vkdnnError_t narrowConvolution(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query)
{
    const auto plan = planNarrowTransform(context, x, w, y, params);
    if (!plan) { return vkdnnErrorNotSupported; }
    if (query) { return vkdnnSuccess; }
    vkdnnMemory_t buffers[] = { x, w, y };
    if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { std::swap(buffers[0], buffers[1]); }

    auto [t, size, blocks, parts, tiles, weightGroups, slices, dw, slim, fused] = *plan;
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, size); error != vkdnnSuccess) { return error; }

    if (dw)
    {
        static constexpr uint32_t product32[] =
#include "narrow_filter_spv.inc"
            ;
        static constexpr uint32_t product64[] =
#include "narrow_filter_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
        t.mode = parts;
        vkdnnMemory_t io[] = { x, w, scratch, scratch };
        auto status = dispatchBuffers(context, io, 4, product, &t, sizeof(t), (t.c * 3 + 31) / 32, blocks * parts, NARROW_PATH_FILTER);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        io[2] = y;
        return dispatchBuffers(context, io, 4, product, &t, sizeof(t), (t.count + 127) / 128, 1, NARROW_PATH_MERGE);
    }
    static constexpr uint32_t code32[] =
#include "narrow_image_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "narrow_image_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    static constexpr uint32_t flat32[] =
#include "narrow_flat_spv.inc"
        ;
    static constexpr uint32_t flat64[] =
#include "narrow_flat_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary flat[] = { flat32, flat64 };
    static constexpr uint32_t fused32[] =
#include "narrow_fused_spv.inc"
        ;
    static constexpr uint32_t fused64[] =
#include "narrow_fused_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transformed[] = { fused32, fused64 };
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
    const auto* kernelCode = fused ? transformed : code;
    if (slim) { kernelCode = flat; }
    const uint32_t filterRoute = slim ? NARROW_PATH_FILTER_SLIM : NARROW_PATH_FILTER;
    auto status = dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), weightGroups, 1, filterRoute);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    if (slices > 1)
    {
        status = dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), tiles, blocks * t.n * slices, NARROW_PATH_SLICED);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), (t.count + 255) / 256, 1, NARROW_PATH_MERGE);
    }
    const uint32_t forwardRoute = slim ? NARROW_PATH_FORWARD_SLIM : NARROW_PATH_FORWARD;
    return dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), tiles, blocks * params.n, forwardRoute);
}
vkdnnError_t wideFilter(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query)
{
    const auto& limits = context->properties.limits;
    const auto plan = planFilterTransform(context, x, w, y, params);
    if (!plan) { return vkdnnErrorNotSupported; }
    if (query) { return vkdnnSuccess; }

    const auto& [wideElements, wideGrid, wideTransforms, wideParts, widePasses, components, rows, cols, shortTransform] = *plan;
    const uint32_t inputs = params.fc, outputs = params.k / params.groups;
    static constexpr uint32_t transformShort32[] =
#include "winograd_filter_transform_f23_spv.inc"
        ;
    static constexpr uint32_t transformShort64[] =
#include "winograd_filter_transform_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transformShort[] = { transformShort32, transformShort64 };
    static constexpr uint32_t transform32[] =
#include "winograd_filter_transform_spv.inc"
        ;
    static constexpr uint32_t transform64[] =
#include "winograd_filter_transform_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transform[] = { transform32, transform64 };
    static constexpr uint32_t productShort32[] =
#include "winograd_filter_product_f23_spv.inc"
        ;
    static constexpr uint32_t productShort64[] =
#include "winograd_filter_product_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary productShort[] = { productShort32, productShort64 };
    static constexpr uint32_t product32[] =
#include "winograd_filter_product_spv.inc"
        ;
    static constexpr uint32_t product64[] =
#include "winograd_filter_product_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
    static constexpr uint32_t foldShort32[] =
#include "winograd_filter_fold_f23_spv.inc"
        ;
    static constexpr uint32_t foldShort64[] =
#include "winograd_filter_fold_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary foldShort[] = { foldShort32, foldShort64 };
    static constexpr uint32_t fold32[] =
#include "winograd_filter_fold_spv.inc"
        ;
    static constexpr uint32_t fold64[] =
#include "winograd_filter_fold_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary fold[] = { fold32, fold64 };
    auto& scratch = context->convolutionPartial;
    const size_t bytes = size_t(wideElements) * sizeof(float);
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    vkdnnMemory_t io[] = { x, w, scratch, scratch };
    auto stage = params;
    auto runStage = [&](const vkdnn::ShaderBinary* code, uint64_t groups, uint32_t variant)
    {
        const uint32_t width = uint32_t(std::min<uint64_t>(groups, limits.maxComputeWorkGroupCount[0]));
        return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), width, uint32_t((groups - 1) / width + 1), variant);
    };
    stage.fc = wideParts * widePasses * 32;
    const uint32_t transformSpec = (params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1) ? (params.ow | (params.oh << 12)) : 0u;
    auto status = runStage(shortTransform ? transformShort : transform, (wideTransforms + 63) / 64, shortTransform ? 0 : transformSpec);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    // The transform reads all channels. The product and inverse transform
    // use mode for convolution groups and groups for reduction partitions.
    stage.mode = params.groups;
    stage.groups = wideParts;
    stage.cOffset = uint32_t(wideTransforms * components);
    // The short transform also fills all 128 lanes in a 64x32 or 32x64 product.
    const bool fullPanel = (rows == 64 && cols == 64) || (shortTransform && rows * cols == 2048);
    const uint32_t completeFlag = (inputs % rows == 0 && outputs % cols == 0 && fullPanel) ? (1u << 24) : 0u;
    status = runStage(shortTransform ? productShort : product, wideGrid, widePasses | (rows << 8) | (cols << 16) | completeFlag);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    io[2] = y;
    stage.fc = stage.cOffset;
    stage.cOffset = params.cOffset;
    return runStage(shortTransform ? foldShort : fold, (params.count / 9 + 63) / 64, 0);
}
vkdnnError_t wideImage(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query, bool packImages)
{
    const auto& limits = context->properties.limits;
    const uint32_t groups = params.groups;
    const bool grouped = groups > 1;
    const auto plan = planImageTransform(context, x, w, y, params, packImages);
    if (!plan) { return vkdnnErrorNotSupported; }
    if (query) { return vkdnnSuccess; }
    vkdnnMemory_t buffers[] = { x, w, y };
    if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { std::swap(buffers[0], buffers[1]); }

    auto t = plan->stage;
    if (auto error = reservePartial(context, plan->bytes); error != vkdnnSuccess) { return error; }
    if (plan->kernel != ImageTransformKernel::Matrix)
    {
        static constexpr uint32_t f32[] =
#include "narrow_fused_spv.inc"
            ;
        static constexpr uint32_t f64[] =
#include "narrow_fused_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary fused[] = { f32, f64 };
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], context->convolutionPartial };
        static constexpr uint32_t stream32[] =
#include "narrow_stream_filter_spv.inc"
            ;
        static constexpr uint32_t stream64[] =
#include "narrow_stream_filter_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary streamed[] = { stream32, stream64 };
        static constexpr uint32_t extended32[] =
#include "narrow_extended_spv.inc"
            ;
        static constexpr uint32_t extended64[] =
#include "narrow_extended_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary wider[] = { extended32, extended64 };
        const vkdnn::ShaderBinary* shader = fused;
        if (plan->kernel == ImageTransformKernel::Extended) { shader = wider; }
        else if (plan->kernel == ImageTransformKernel::Streamed) { shader = streamed; }
        auto status = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), plan->filterGroups, 1, NARROW_PATH_GROUP_FILTER);
        if (status != vkdnnSuccess)
        {
            return status;
        }

        return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), plan->tiles, plan->imageGroups, NARROW_PATH_GROUP_FORWARD, nullptr, plan->specialization, 0, plan->specialize);
    }
    const uint32_t m = plan->m, n = plan->n, k = plan->k;
    auto& scratch = context->convolutionPartial;
    // Three non-overlapping matrices share the partial buffer. The 36 components
    // are independent batches with an individual transformed kernel matrix.
    static constexpr uint32_t code32[] =
#include "winograd_image_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "winograd_image_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    t.n = params.n;
    t.groups = m;
    t.fc = k;
    t.mode = n;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
    auto stage = [&](uint32_t count, uint32_t route)
    {
        uint32_t blocks = (count + 63) / 64 * groups;
        auto width = std::min(blocks, limits.maxComputeWorkGroupCount[0]);

        return dispatchBuffers(context, io, 4, code, &t, sizeof(t), width, (blocks - 1) / width + 1, route);
    };
    auto status = stage(m * k, grouped ? WINOGRAD_IMAGE_GROUP_INPUT : WINOGRAD_IMAGE_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    status = stage(n * k, grouped ? WINOGRAD_IMAGE_GROUP_FILTER : WINOGRAD_IMAGE_FILTER);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    GemmParams p{};
    p.m = m;
    p.n = n;
    p.k = k;
    p.lda = m;
    p.ldb = n;
    p.ldc = m;
    p.alpha = 1;
    p.bOffset = m * k * 36 * groups;
    p.cOffset = p.bOffset + n * k * 36 * groups;
    vkdnnMemory_t mat[] = { scratch, scratch, scratch };
    status = dispatchBuffers(context, mat, 3, gemmNtRegisterTileSpirv, &p, sizeof(p), m / 64, n / 64 * 36 * groups, GEMM_NT_REGISTER_SAMPLED_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    return stage(m * t.k, grouped ? WINOGRAD_IMAGE_GROUP_OUTPUT : WINOGRAD_IMAGE_OUTPUT);
}
