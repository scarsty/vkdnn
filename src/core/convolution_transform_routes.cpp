#include "convolution_transform_routes.h"
#include "convolution_execution.h"
using namespace vkdnn;
// Consecutive tile indices cycle through dilation residues before moving four samples.
static uint32_t winogradExtent(uint32_t length, uint32_t spacing)
{
    return length / (4 * spacing) * spacing + std::min(length % (4 * spacing), spacing);
}
// Use direct vector tiles or fused Winograd transforms for small channel counts.
bool flatSpatialTile(const ConvolutionParams& p)
{
    if (p.op > uint32_t(ConvolutionOperation::BackwardData) || p.c < 16 || p.c > 128 || p.k < 16)
    {
        return false;
    }
    if (p.dh >= 2 && p.dh <= 8 && p.dw >= 2 && p.dw <= 8)
    {
        return p.k <= 128;
    }
    return p.op == uint32_t(ConvolutionOperation::Forward) && p.dh == 1 && p.dw == 1 && p.k >= 64 && p.k <= 256 && p.c <= 32;
}
bool splitSpatialTile(const ConvolutionParams& p)
{
    if (p.op != uint32_t(ConvolutionOperation::BackwardData) || p.c <= 16 || p.c > 64 || p.k < 64 || p.k > 512 || p.h < 3 || p.w < 3 || !p.n)
    {
        return false;
    }
    const uint64_t tiles = ((uint64_t(p.w) + 1) / 2 * ((uint64_t(p.h) + 1) / 2) + 31) / 32;
    return tiles * ((p.c + 15) / 16) * p.n < 170;
}
// Enough spatial tiles amortize the filter transform without a padded border.
bool amdValidWinograd(const ConvolutionParams& p)
{
    // Full channel panels amortize the input transform across more filters on shorter images.
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    const bool wide = p.c % 32 == 0 && p.k > 128 && p.k <= 256 && p.k % 32 == 0 && sites >= 2048;
    // The same F(2,3) transform is valid for dense unit-stride dX.  Keeping
    // this in the direct execution path lets the existing Find result reuse
    // the transform without inventing a second public algorithm id.  AMD's
    // padded dX cases were previously left on the scalar direct kernel,
    // which is especially costly for large channel panels.
    const bool supportedOperation = p.op == uint32_t(ConvolutionOperation::Forward)
        || p.op == uint32_t(ConvolutionOperation::BackwardData);
    const bool paddedDx = p.op == uint32_t(ConvolutionOperation::BackwardData)
        && p.ph == 1 && p.pw == 1 && p.oh == p.h && p.ow == p.w;
    const bool channelPanel = (p.c >= 32 && p.c <= 96 && p.k >= 48)
        || (p.c >= 16 && p.c < 32 && p.c % 8 == 0 && p.k == 32)
        || (paddedDx && p.c >= 32 && p.c <= 512 && p.k >= 32 && p.k <= 256);
    return supportedOperation && p.mode == VKDNN_CROSS_CORRELATION && p.groups == 1
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && ((!p.ph && !p.pw) || paddedDx)
        && p.oh >= 8 && p.ow >= 8
        && channelPanel
        && ((p.k <= 128 && sites >= 8192) || wide) && p.alpha == 1 && p.beta == 0;
}
namespace vkdnn
{
// dX is a forward transform with exchanged axes and complementary padding.
ConvolutionParams winogradImageParams(const ConvolutionParams& params, vkdnnMemory_t* buffers, uint32_t dilationH, uint32_t dilationW)
{
    auto transformed = params;
    transformed.op = CONV_OP_WINOGRAD;
    transformed.nan = WINOGRAD_WEIGHTS_FORWARD;
    if (params.op == uint32_t(ConvolutionOperation::BackwardData))
    {
        transformed.nan = WINOGRAD_WEIGHTS_DX;
        transformed.c = transformed.fc = params.k;
        transformed.k = params.c;
        transformed.h = params.oh;
        transformed.w = params.ow;
        transformed.oh = params.h;
        transformed.ow = params.w;
        transformed.ph = 2 * dilationH - params.ph;
        transformed.pw = 2 * dilationW - params.pw;
        std::swap(transformed.aOffset, transformed.bOffset);
        if (buffers) { std::swap(buffers[0], buffers[1]); }
    }

    return transformed;
}
// Image and filter transforms share geometry and device requirements.
// Channel thresholds, alias rules, and temporary sizes remain direction-specific.
static bool supportsWinogradTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, bool grouped = false, bool packImages = false)
{
    const auto& limits = context->properties.limits;
    // Forward and filter transforms mask partial 4x4 tiles. A long axis can supply enough
    // work even when the other axis spans only one complete tile.
    // For dX the transform also masks partial tiles along a short spatial axis.
    const bool thinTransform = p.op != uint32_t(ConvolutionOperation::BackwardData) && (!grouped || packImages) && p.dh == 1 && p.dw == 1 && p.oh >= 4 && p.ow >= 4;
    // Fused tiles mask the short axis, but small reductions favor the existing direct path.
    const bool strip = context->isAmdVendor() && p.op == uint32_t(ConvolutionOperation::Forward) && !grouped && p.c >= 96 && p.c <= 256 && p.k >= 64 && p.k <= 256
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && std::min(p.oh, p.ow) == 3 && std::max(p.oh, p.ow) >= 96;
    return p.mode == VKDNN_CROSS_CORRELATION && (grouped || (p.groups == 1 && p.fc == p.c)) && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh >= 1 && p.dw >= 1 && p.dh <= 16 && p.dw <= 16 && p.ph <= p.dh && p.pw <= p.dw
        && p.c <= 2048 && p.k <= 2048 && p.n <= (p.op == uint32_t(ConvolutionOperation::Forward) ? 256u : 64u) && p.h <= 2048 && p.w <= 2048 && p.oh <= 2048 && p.ow <= 2048 && (strip || thinTransform || (p.oh >= 16 && p.ow >= 16) || (p.op == uint32_t(ConvolutionOperation::BackwardData) && p.dh == 1 && p.dw == 1 && p.oh >= 3 && p.ow >= 3 && p.oh * p.ow >= 96))
        && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
        && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange;
}
std::optional<NarrowTransformPlan> planNarrowTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    const bool dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const bool capable = limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 32768;
    const bool narrowOutput = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.c >= 4 && params.c <= 16 && params.k >= 64 && params.k <= 512 && params.h >= 16 && params.w >= 16;
    const bool splitOutput = splitSpatialTile(params);
    const bool spatialFlat = capable && context->isNvidiaVendor() && flatSpatialTile(params);
    const bool slim = spatialFlat || (capable && context->isNvidiaVendor() && (narrowOutput || splitOutput));
    if (!context->preserveFloat32 || params.mode != VKDNN_CROSS_CORRELATION || params.groups != 1 || params.fc != params.c || params.kh != 3 || params.kw != 3 || params.sh != 1 || params.sw != 1 || params.ph != params.dh || params.pw != params.dw || (!spatialFlat && (params.dh != 1 || params.dw != 1)) || params.alpha == 0
        || (!slim && (params.c < 16 || params.k < 16 || std::min(params.c, params.k) > 64 || params.c > 256 || params.k > 256 || params.h < 16 || params.w < 16 || params.w % 4)) || params.h > 1024 || params.w > 1024 || params.n > 256 || params.h != params.oh || params.w != params.ow
        || (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.bOffset : params.aOffset) % 4 || (dw ? params.bOffset : params.cOffset) % 4 || x == y || w == y
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 10240
        || x->size > limits.maxStorageBufferRange || w->size > limits.maxStorageBufferRange || y->size > limits.maxStorageBufferRange || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return std::nullopt;
    }
    auto t = params;
    t.nan = WINOGRAD_WEIGHTS_FORWARD;
    if (params.op == uint32_t(ConvolutionOperation::BackwardData))
    {
        t.nan = WINOGRAD_WEIGHTS_DX;
        std::swap(t.c, t.k);
        std::swap(t.aOffset, t.bOffset);
    }
    const uint32_t blocks = slim ? (t.k + 15) / 16 : (t.k + 31) / 32;
    // F(2,3) uses 32 spatial tiles per group and pads the reduction to eight channels.
    const bool fused = slim || (!dw && capable && t.h % 8 == 0 && ((context->isAmdVendor() && t.w % 16 == 0) || (context->isNvidiaVendor() && t.w == 16)));
    const uint32_t filterStride = slim ? 64 : 128;
    const uint32_t vectors = fused ? blocks * ((t.c + 7) / 8) * 8 * filterStride : blocks * ((t.c + 3) / 4) * 288;
    uint32_t tiles = ((t.w + 31) / 32) * ((t.h + 3) / 4);
    if (slim) { tiles = (((t.w + 2 * t.dw - 1) / (2 * t.dw) * t.dw) * ((t.h + 2 * t.dh - 1) / (2 * t.dh) * t.dh) + 31) / 32; }
    else if (fused) { tiles = (t.w / 16) * (t.h / 8); }
    const uint32_t weightGroups = fused ? (vectors + 1023) / 1024 : (vectors + 127) / 128;
    const uint32_t samples = t.h * t.w * t.n;
    const uint32_t parts = std::min(512u, samples / 256);
    if (dw && (t.k % 4 || samples % 16 || samples < 8192 || blocks * parts > limits.maxComputeWorkGroupCount[1] || (t.count + 127) / 128 > limits.maxComputeWorkGroupCount[0]))
    {
        return std::nullopt;
    }
    if (!dw && (tiles > limits.maxComputeWorkGroupCount[0] || weightGroups > limits.maxComputeWorkGroupCount[0] || blocks * t.n > limits.maxComputeWorkGroupCount[1]))
    {
        return std::nullopt;
    }
    uint32_t slices = 1;
    // Interleave eight-channel slabs across up to two waves. Unit strides
    // are implicit here, so sh and sw carry the slice count and scratch offset.
    if (slim && (splitOutput || spatialFlat) && blocks * t.n * tiles < 170)
    {
        slices = std::min(8u, 340u / (blocks * t.n * tiles));
        if (slices > 1)
        {
            t.sh = slices;
            t.sw = vectors * 4;
            t.count = t.n * t.k * t.h * t.w;
        }
    }
    uint64_t size = dw ? uint64_t(t.count) * parts * 4 : uint64_t(vectors) * 16;
    if (slices > 1)
    {
        size += uint64_t(slices) * t.count * 4;
    }
    if (size > limits.maxStorageBufferRange)
    {
        return std::nullopt;
    }

    return NarrowTransformPlan{ t, size, blocks, parts, tiles, weightGroups, slices, dw, slim, fused };
}
std::optional<FilterTransformPlan> planFilterTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    const uint64_t capacity = limits.maxStorageBufferRange / 4, gridLimit = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
    const bool grouped = params.groups > 1;
    if (grouped && (params.op != uint32_t(ConvolutionOperation::BackwardFilter) || params.nan != uint32_t(CONV_ALGO_WINOGRAD) || !vkdnn::groupTransform(params.n, params.c, params.k, params.h, params.w, params.groups) || params.fc != params.c / params.groups || params.dh != 1 || params.dw != 1 || params.ph != 1 || params.pw != 1)) { return std::nullopt; }
    // F(2,3) keeps both transforms dyadic on the stride-one reduction.
    const bool shortTransform = context->isAmdVendor() && params.dh == 1 && params.dw == 1
        && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow;
    const uint32_t components = shortTransform ? 16 : 36;
    const bool wideGeometry = params.c >= 32 && params.k >= (shortTransform ? 16u : 32u) && (grouped || uint64_t(params.oh) * params.ow * params.n >= 256) && supportsWinogradTransform(context, x, w, y, params, grouped);
    if (!wideGeometry) { return std::nullopt; }
    const uint64_t wideTiles = shortTransform ? uint64_t((params.oh + 1) / 2) * ((params.ow + 1) / 2) * params.n : uint64_t(winogradExtent(params.oh, params.dh)) * winogradExtent(params.ow, params.dw) * params.n;
    const uint32_t wideBlocks = uint32_t((wideTiles + 31) / 32);
    const uint32_t wideParts = std::max(1u, (wideBlocks + 23) / 24);
    const uint32_t widePasses = (wideBlocks + wideParts - 1) / wideParts;
    const uint64_t wideTransforms = uint64_t(wideParts) * widePasses * 32 * (params.c + params.k);
    // A partial 64-channel panel can cost more than several compact panels.
    // Keep the full tile when neither axis saves any work.
    const uint32_t inputs = params.fc, outputs = params.k / params.groups;
    const auto blocks = [&](uint32_t rows, uint32_t cols)
    {
        return uint64_t((inputs + rows - 1) / rows) * ((outputs + cols - 1) / cols);
    };
    uint32_t rows = 64, cols = 64;
    if (shortTransform || (grouped && context->isNvidiaVendor()))
    {
        const auto full = blocks(rows, cols);
        // Compact 40-channel tiles must not add workgroups. The 32-channel tiles halve
        // the products per group, so permit up to 50% more groups.
        if (blocks(40, 40) <= full)
        {
            rows = 40;
            cols = 40;
        }
        else if (blocks(40, 48) <= full)
        {
            rows = 40;
            cols = 48;
        }
        else if (blocks(48, 40) <= full)
        {
            rows = 48;
            cols = 40;
        }
        else if (blocks(64, 32) * 2 <= full * 3) { cols = 32; }
        else if (blocks(32, 64) * 2 <= full * 3) { rows = 32; }
    }
    const uint64_t wideGrid = uint64_t(wideParts) * components * params.groups * blocks(rows, cols);
    const uint64_t wideElements = wideTransforms * components + uint64_t(params.fc) * params.k * components * wideParts;
    const bool wideEligible = wideElements <= capacity && wideGrid <= gridLimit && (wideTransforms + 63) / 64 <= gridLimit && (params.count / 9 + 63) / 64 <= gridLimit && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
    if (!wideEligible)
    {
        return std::nullopt;
    }

    return FilterTransformPlan{ wideElements, wideGrid, wideTransforms, wideParts, widePasses, components, rows, cols, shortTransform };
}
std::optional<ImageTransformPlan> planImageTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool packImages)
{
    const auto& limits = context->properties.limits;
    const uint32_t groups = params.groups;
    const bool grouped = groups > 1;
    if (!groups || (grouped && !packImages && (!vkdnn::groupImageGeometry(params.n, params.c, params.k, params.h, params.w, groups) || params.fc != params.c / groups || params.dh != 1 || params.dw != 1 || params.ph != 1 || params.pw != 1))) { return std::nullopt; }
    if (params.op > uint32_t(ConvolutionOperation::BackwardData) || params.alpha == 0 || params.c < (params.dh == 1 && params.dw == 1 ? 8u : 64u) || params.k < (params.dh == 1 && params.dw == 1 ? 16u : 64u) || params.n < 1 || x == y || w == y || !supportsWinogradTransform(context, x, w, y, params, grouped, packImages)
        || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return std::nullopt;
    }
    auto t = winogradImageParams(params, nullptr, params.dh, params.dw);
    // Each group owns an independent matrix in every transform component.
    t.c /= groups;
    t.k /= groups;
    // Flatten groups and batches for F(2,3). Path 6 masks partial tiles
    // and needs only the transformed filters in scratch. Keep the existing
    // NVIDIA eligibility independent from the AMD stride-one geometry.
    const bool nvidiaGrouped = grouped && t.c <= 128 && t.k <= 128 && context->isNvidiaVendor();
    const bool nvidiaValid = !grouped && params.op == uint32_t(ConvolutionOperation::Forward) && context->isNvidiaVendor()
        && t.dh == 1 && t.dw == 1 && t.ph == 0 && t.pw == 0 && t.c <= 128 && t.k <= 128 && t.oh >= 32 && t.ow >= 32;
    const bool denseValid = context->isAmdVendor() && amdValidWinograd(params);
    const bool shortPlane = context->isAmdVendor() && t.dh == 1 && t.dw == 1 && t.ph == 1 && t.pw == 1 && t.h == t.oh && t.w == t.ow && uint64_t(t.h) * t.w <= 256 && std::max(t.c, t.k) > 256 && t.c <= 512 && t.k <= 512 && !grouped;
    packImages = packImages || shortPlane;
    const bool amdFused = context->isAmdVendor() && t.dh == 1 && t.dw == 1
        && t.ph == 1 && t.pw == 1 && t.h == t.oh && t.w == t.ow && t.c <= 512 && t.k <= 256;
    if ((nvidiaGrouped || nvidiaValid || amdFused || denseValid || packImages) && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
    {
        // Four extra output channels can eliminate an entire pass over the input tiles.
        const bool extended = amdFused && params.op == uint32_t(ConvolutionOperation::BackwardData) && t.h * t.w >= 2048 && t.k <= 5 * 36 && (t.k + 35) / 36 < (t.k + 31) / 32;
        const uint32_t panel = extended ? 36 : 32;
        const uint32_t blocks = (t.k + panel - 1) / panel;
        uint64_t count = uint64_t(groups) * blocks * ((t.c + 7) / 8) * 8 * panel;
        const uint32_t imagesPerGrid = packImages ? params.n : 1;
        uint64_t tiles = (uint64_t((t.ow + 1) / 2) * ((t.oh + 1) / 2) * imagesPerGrid + 31) / 32;
        if (count * 64 <= limits.maxStorageBufferRange && (count + 255) / 256 <= limits.maxComputeWorkGroupCount[0] && tiles <= limits.maxComputeWorkGroupCount[0] && uint64_t(blocks) * params.n * groups <= limits.maxComputeWorkGroupCount[1])
        {
            // Paths 5 and 6 must agree on the transformed filter layout.
            // Narrow output panels benefit from streaming when enough independent tiles hide load latency.
            const bool streamForward = params.op == uint32_t(ConvolutionOperation::Forward) && (t.k >= 48 || (t.k >= 20 && t.c <= 80 && tiles * blocks * params.n * groups >= 192));
            const bool streamGradient = params.op == uint32_t(ConvolutionOperation::BackwardData) && (t.k > 40 || t.c <= 64);
            const bool streamFilter = packImages || ((denseValid || amdFused) && (streamForward || streamGradient));
            const bool specializeTransform = context->isAmdVendor()
                && t.c >= 8 && (t.c >= 48 || t.k <= 32 || grouped)
                && (params.n > 1 || t.k > 32);

            const auto kernel = extended ? ImageTransformKernel::Extended : streamFilter ? ImageTransformKernel::Streamed :
                                                                                           ImageTransformKernel::Fused;
            return ImageTransformPlan{ t, kernel, count * 64, uint32_t((count + 255) / 256), uint32_t(tiles), blocks * (params.n / imagesPerGrid) * groups, packImages ? imagesPerGrid : uint32_t(specializeTransform), specializeTransform };
        }
    }
    if (packImages) { return std::nullopt; }
    if (grouped && !vkdnn::groupImageGeometry(params.n, params.c, params.k, params.h, params.w, groups, false))
    {
        return std::nullopt;
    }
    // Unit stride is implicit in the transform. Pass the group count in sh.
    t.sh = groups;
    const uint32_t m = (winogradExtent(t.oh, t.dh) * winogradExtent(t.ow, t.dw) * params.n + 63) / 64 * 64;
    const uint32_t n = (t.k + 63) / 64 * 64, k = (t.c + 31) / 32 * 32;
    const uint64_t size = (uint64_t(m) * k + uint64_t(n) * k + uint64_t(m) * n) * 36 * 4 * groups;
    const uint64_t grid = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
    if (size > limits.maxStorageBufferRange || (uint64_t(m) + n) * k * 36 * groups > UINT32_MAX || m / 64 > limits.maxComputeWorkGroupCount[0] || n / 64 * 36 * groups > limits.maxComputeWorkGroupCount[1] || std::max({ uint64_t(m) * k, uint64_t(n) * k, uint64_t(m) * n }) * groups / 64 > grid)
    {
        return std::nullopt;
    }

    ImageTransformPlan result{ t, ImageTransformKernel::Matrix, size };
    result.m = m;
    result.n = n;
    result.k = k;
    return result;
}
}    //namespace vkdnn
