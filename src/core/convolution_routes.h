#pragma once
#include "compute_internal.h"
#include "device_vendor.h"
#include <algorithm>
#include <vulkan/vulkan.h>

namespace vkdnn
{
// These conditions only admit candidates. Allocation, tuning, and dispatch
// remain in the caller so an unsupported candidate can fall through.
struct ConvolutionRouteFlags
{
    bool amd = false;
    bool nvidia = false;
    bool forward = false;
    bool backwardData = false;
    bool backwardFilter = false;
    bool unitStride = false;
    bool strideTwo = false;
    bool pointwise = false;
    bool squareThree = false;
    bool dense = false;
    bool grouped = false;
    bool depthwise = false;
    bool channelsAligned32 = false;
    bool panelEligible = false;
};

struct ConvolutionFindPreference
{
    bool enabled = false;
    uint32_t algorithm = 0;
};

ConvolutionFindPreference amdConvolutionFindPreference(const ConvolutionParams& params, ConvolutionOperation operation, DeviceVendor vendor);

struct ConvolutionRoutes
{
    const ConvolutionParams& p;
    const VkPhysicalDeviceLimits& limits;
    bool preserveFloat32;
    DeviceVendor vendor = DeviceVendor::Unknown;

    static constexpr uint32_t amdLargeStrideKernel = 11;
    static constexpr uint32_t amdLargeStridePadding = 5;
    static constexpr uint32_t amdPairedColumnChannels = 16;
    static constexpr uint32_t amdPairedColumnMinFilters = 24;
    static constexpr uint32_t amdPairedColumnMaxFilters = 48;
    static constexpr uint64_t amdPairedColumnMinArea = 2048;

    // nan carries the internal algorithm selector for convolution.
    bool panel() const
    {
        if (!preserveFloat32 || p.alpha == 0 || p.mode != VKDNN_CROSS_CORRELATION) { return false; }
        if (p.op == uint32_t(ConvolutionOperation::Forward)) { return p.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL); }
        return (p.op == uint32_t(ConvolutionOperation::BackwardData) || p.op == uint32_t(ConvolutionOperation::BackwardFilter))
            && (p.nan == uint32_t(CONV_ALGO_DIRECT) || p.nan == uint32_t(CONV_ALGO_GATHER));
    }
    bool dense() const { return panel() && p.groups == 1 && p.fc == p.c && p.dh == 1 && p.dw == 1; }
    constexpr bool matchesSquare(uint32_t kernel, uint32_t stride, uint32_t padding) const
    {
        return p.kh == kernel && p.kw == kernel && p.sh == stride && p.sw == stride
            && p.ph == padding && p.pw == padding;
    }
    ConvolutionRouteFlags classify() const
    {
        ConvolutionRouteFlags flags;
        flags.amd = vendor == DeviceVendor::Amd;
        flags.nvidia = vendor == DeviceVendor::Nvidia;
        flags.forward = p.op == uint32_t(ConvolutionOperation::Forward);
        flags.backwardData = p.op == uint32_t(ConvolutionOperation::BackwardData);
        flags.backwardFilter = p.op == uint32_t(ConvolutionOperation::BackwardFilter);
        flags.unitStride = p.sh == 1 && p.sw == 1;
        flags.strideTwo = p.sh == 2 && p.sw == 2;
        flags.pointwise = p.kh == 1 && p.kw == 1;
        flags.squareThree = p.kh == 3 && p.kw == 3;
        flags.grouped = p.groups > 1;
        flags.depthwise = p.groups == p.c && p.c == p.k && p.fc == 1;
        flags.channelsAligned32 = p.c % 32 == 0 && p.k % 32 == 0;
        flags.panelEligible = panel();
        flags.dense = flags.panelEligible && !flags.grouped && p.fc == p.c && p.dh == 1 && p.dw == 1;
        return flags;
    }
    bool unitStride() const { return p.sh == 1 && p.sw == 1; }
    bool amdDirectPatchTransform() const
    {
        return vendor == DeviceVendor::Amd && p.op != uint32_t(ConvolutionOperation::BackwardData)
            && p.groups == 1 && p.c >= 32 && p.k >= 32 && matchesSquare(3, 1, 0) && p.dh == 1 && p.dw == 1;
    }
    bool nvidiaRectGradient() const
    {
        return vendor == DeviceVendor::Nvidia && p.kh != p.kw
            && p.op == uint32_t(ConvolutionOperation::BackwardData)
            && p.ph < p.kh && p.pw < p.kw && p.sh <= 2 && p.sw <= 2
            && p.dh == 1 && p.dw == 1 && p.kh <= 16 && p.kw <= 16
            && p.fc >= 4 && p.k / p.groups >= 4 && p.n <= 256 && p.c <= 1024 && p.k <= 1024
            && uint64_t(p.n) * p.groups * ((p.fc + 63) / 64) <= limits.maxComputeWorkGroupCount[1];
    }
    bool nvidiaCompactGroupInput() const
    {
        return vendor == DeviceVendor::Nvidia && p.op == uint32_t(ConvolutionOperation::BackwardData)
            && p.w <= 16 && p.fc > 8 && p.fc <= 16 && p.groups > 1
            && p.k / p.groups >= 20 && p.k / p.groups < 64;
    }
    bool amdPairedColumns() const
    {
        return vendor == DeviceVendor::Amd
            && p.op == uint32_t(ConvolutionOperation::BackwardData)
            && p.groups == 1
            && p.c == amdPairedColumnChannels
            && p.k >= amdPairedColumnMinFilters
            && p.k <= amdPairedColumnMaxFilters
            && p.n >= 32
            && p.kh == amdLargeStrideKernel
            && p.kw == amdLargeStrideKernel
            && p.sh == 2
            && p.sw == 2
            && p.ph == amdLargeStridePadding
            && p.pw == amdLargeStridePadding
            && p.w % 2 == 0
            && p.h % 2 == 0
            && p.dh == 1
            && p.dw == 1
            && uint64_t(p.h) * p.w >= amdPairedColumnMinArea
            && p.mode == VKDNN_CROSS_CORRELATION
            && panel();
    }
    // A zero slice count leaves the existing candidates in place. One slice
    // writes the inverse transform directly, larger counts need a merge.
    uint32_t amdForwardTransformSlices() const
    {
        if (vendor != DeviceVendor::Amd || p.op != uint32_t(ConvolutionOperation::Forward) || !dense()
            || p.alpha != 1 || p.beta != 0 || p.k < 12 || p.k > 512 || p.c < 3 || p.c > 512) { return 0; }
        const auto small = std::min(p.kh, p.kw);
        const auto large = std::max(p.kh, p.kw);
        if (small < 3 || large > 11) { return 0; }
        const uint64_t area = uint64_t(p.h) * p.w;
        if (p.sh == 2 && p.sw == 2)
        {
            // Four stride phases share the output grid. Split short channel
            // panels only when the batch can amortize the filter transform.
            const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
            const bool shallow = p.c <= 6 && p.k >= 48 && p.k <= 64 && small >= 5 && sites >= 4096;
            const bool contracting = p.n >= 32 && p.c >= 24 && p.c <= 48 && p.k <= 32 && p.k < p.c && area <= 1024 && sites >= 4096;
            const bool wide = small >= 7 && p.n >= 64 && area <= 512 && p.c <= 96 && (p.k >= 64 || p.c <= 32);
            if (shallow || contracting || wide) { return 6; }
            if (small >= 4 && p.c <= 16 && p.k >= 128 && p.n >= 16) { return 1; }
            if (small >= 4 && p.kh != p.kw && p.c >= 32 && p.k >= 80 && area <= 16384)
            {
                return p.kh == 4 ? 2 : 6;
            }
            return 0;
        }
        if (!unitStride()) { return 0; }
        if (large == 3 && p.ph == 1 && p.pw == 1)
        {
            if (area <= 256 && p.c >= 96 && p.k <= 256 && p.n >= 8) { return 6; }
            if (p.n <= 2 && p.c >= 48 && (p.k <= 32 || (area <= 1024 && p.k >= 128))) { return 1; }
        }
        // Short planes leave too few independent output tiles for long reductions.
        if (p.n >= 16 && area <= 512)
        {
            if (large >= 4 && large <= 5 && p.c >= 16 && p.c <= 128 && p.k >= 24 && p.k <= 64) { return 6; }
            if (small == 7 && large == 7 && p.c >= 64 && p.k >= 64) { return 6; }
        }
        if (p.n <= 2 && area >= 2048 && small >= 5 && large <= 6)
        {
            if (p.c <= 16 && p.k >= 128) { return 1; }
            if (p.c >= 48 && p.c <= 112 && p.k >= 40 && p.k <= 96) { return 4; }
        }
        return 0;
    }
    bool workgroup(uint32_t sharedBytes) const
    {
        return limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeSharedMemorySize >= sharedBytes;
    }
    // With at most two taps per stride phase, adjacent output gradients suffice.
    bool lineGradient() const
    {
        if (!dense() || p.op == uint32_t(ConvolutionOperation::Forward) || p.h != 1 || p.oh != 1 || p.kh != 1 || p.ph || p.sh != 1 || p.sw < 3 || p.sw > 8 || !p.kw || p.kw > 2 * p.sw || p.pw > p.kw / 2) { return false; }
        if (!p.n || !p.c || p.c > 4 || p.k < 32 || p.ow < 128 || !workgroup((1296 + 32 * 37) * sizeof(float))) { return false; }
        const uint32_t room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        if (room / p.n / p.c < p.w || room / p.n / p.k < p.ow || room / p.k / p.c < p.kw) { return false; }
        if (p.op == uint32_t(ConvolutionOperation::BackwardFilter)) { return p.k * p.c * ((p.kw + 3) / 4) <= limits.maxComputeWorkGroupCount[0]; }
        return p.n * p.c <= limits.maxComputeWorkGroupCount[1] && (uint64_t(p.w) + p.pw + 8 * p.sw - 1) / (8 * p.sw) <= limits.maxComputeWorkGroupCount[0];
    }
    bool strideMatrix() const
    {
        if (!dense() || p.sh != 2 || p.sw != 2 || p.kh != p.kw || p.ph != p.pw || p.c > 4096 || p.k > 4096) { return false; }
        const uint64_t area = uint64_t(p.oh) * p.ow;
        if (!p.n || !area || !p.h || !p.w || p.oh != (uint64_t(p.h) + 1) / 2 || p.ow != (uint64_t(p.w) + 1) / 2) { return false; }
        const auto channels = std::min(p.c, p.k);
        // The scalar and padded 3x3 panels mask incomplete channel blocks.
        if (channels < 16)
        {
            return p.kh == 3 && p.ph == 1 && channels >= 4 && std::max(p.c, p.k) >= 32 && area >= 128;
        }
        if (p.kh == 1 && !p.ph)
        {
            // Packing two nearly empty channel tiles costs more than the reduction.
            if (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && std::min(p.c, p.k) < 64 && area < 128) { return false; }
            if (p.op != uint32_t(ConvolutionOperation::Forward) && p.c < 96 && p.k < 96 && area * p.n <= 256) { return false; }
            return true;
        }
        // Even spatial dimensions can still leave channel tails outside the direct stride-two panel.
        const bool channelTail = p.op != uint32_t(ConvolutionOperation::BackwardData) && p.c >= 64 && p.k >= 32 && (p.c % 16 || p.k % 32);
        return p.kh == 3 && p.ph == 1 && (channelTail || area % 64 != 0 || p.h % 2 || p.w % 2);
    }
    // The fused GEMM accesses complete channel tiles and expands each
    // gradient into a complete 2x2 cell unless only accumulating at samples.
    bool sampledPoint() const
    {
        if (!strideMatrix() || p.kh != 1 || p.op > uint32_t(ConvolutionOperation::BackwardData) || ((p.h % 2 || p.w % 2) && (p.op != uint32_t(ConvolutionOperation::BackwardData) || p.beta != 1 || uint64_t(p.oh) * p.ow < 256)) || p.c % 64 || p.k % 64 || (p.aOffset | p.bOffset | p.cOffset) % 4 || !workgroup(16896)) { return false; }
        // Many short images can share a spatial tile in the packed forward path.
        if (p.op == uint32_t(ConvolutionOperation::Forward) && p.n > 1 && p.oh * p.ow <= 256 && p.c >= 512) { return false; }
        const uint32_t room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return room / p.n / std::max(p.c, p.k) / p.h >= p.w && room / p.c >= p.k;
    }
    // Split stride-two dX into four parity classes. The ordered kernel masks
    // spatial and channel tails. Keep the existing aligned tuning path.
    bool strideTail() const
    {
        if (!dense() || p.op != uint32_t(ConvolutionOperation::BackwardData) || p.sh != 2 || p.sw != 2 || !p.n || p.c < 64 || p.k < 64 || p.kh != p.kw || p.ph != p.pw || !workgroup(12288)) { return false; }
        const uint64_t area = uint64_t(p.oh) * p.ow;
        const bool point = p.kh == 1 && p.ph == 0;
        const bool aligned = p.h == 2ull * p.oh && p.w == 2ull * p.ow && p.c % 32 == 0 && p.k % 16 == 0 && area % 64 == 0 && p.ow % 2 == 0;
        const bool spatial = p.kh == 3 && p.ph == 1 && !aligned && (p.k >= 96 || area >= 128);
        return (point || spatial) && p.oh == (uint64_t(p.h) + 1) / 2 && p.ow == (uint64_t(p.w) + 1) / 2 && area >= 4 && p.h && p.w
            && (uint64_t(UINT32_MAX) + 1 - p.aOffset) / p.c / p.kh / p.kw >= p.k
            && (uint64_t(UINT32_MAX) + 1 - p.bOffset) / p.n / p.k >= area
            && (uint64_t(UINT32_MAX) + 1 - p.cOffset) / p.n / p.c / p.h >= p.w;
    }
    // Use independent GEMM panels for each group. Depthwise and the small
    // symmetric groups have their own kernels.
    bool groupPanel() const
    {
        return panel() && p.groups > 1 && p.groups <= 16 && p.c <= 4096 && p.k <= 4096
            && p.fc >= 2 && p.fc == p.c / p.groups && p.c % p.groups == 0 && p.k % p.groups == 0
            && p.kh == 3 && p.kw == 3 && p.sh == p.sw && (p.sh == 1 || p.sh == 2)
            && p.ph == 1 && p.pw == 1 && p.dh == 1 && p.dw == 1 && p.n && p.h && p.w
            && p.h <= 2048 && p.w <= 2048 && p.n <= 256 && p.oh == (p.h - 1) / p.sh + 1 && p.ow == (p.w - 1) / p.sw + 1;
    }
    // A virtual patch matrix avoids the scratch traffic of materializing
    // every receptive field. Limit both the flattened index and external strides.
    bool phaseGradient() const
    {
        if (!panel() || p.op != uint32_t(ConvolutionOperation::BackwardData) || (p.sh <= 2 && p.sw <= 2) || p.sh > 16 || p.sw > 16 || p.kh > 16 || p.kw > 16 || p.ph >= p.kh || p.pw >= p.kw || p.dh != 1 || p.dw != 1 || !p.fc || !p.groups || p.k / p.groups > 256 || !workgroup((1296 + 32 * 37) * sizeof(float))) { return false; }
        const uint32_t room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return p.h <= 65535 && p.w <= 65535 && p.n && room / p.n / p.c / p.h >= p.w && room / p.n / p.k / p.oh >= p.ow && room / p.k / p.fc / p.kh >= p.kw
            && (p.h * p.w - 1) / 128 < limits.maxComputeWorkGroupCount[0] && uint64_t(p.n) * p.c / (p.fc % 4 ? 1 : 4) <= limits.maxComputeWorkGroupCount[1];
    }
    bool generalPatch() const
    {
        if (!panel() || !workgroup(16896) || !p.c || !p.k || !p.n || !p.groups || !p.sh || !p.sw) { return false; }
        // The input-gradient panel reverses taps and padding, including a zero padding origin.
        const bool amdInputPanel = vendor == DeviceVendor::Amd && p.groups == 1 && unitStride() && p.n <= 16
            && p.kh >= 2 && p.kw >= 2 && p.kh * p.kw <= 36 && uint64_t(p.h) * p.w <= 1024
            && ((p.kh != p.kw && p.fc >= 64) || (p.k <= 8 && p.kh >= 5));
        const bool rectGradient = (nvidiaRectGradient() || amdInputPanel)
            && p.op == uint32_t(ConvolutionOperation::BackwardData) && p.ph < p.kh && p.pw < p.kw
            && p.sh <= 2 && p.sw <= 2 && p.dh == 1 && p.dw == 1 && p.kh <= 16 && p.kw <= 16
            && p.fc >= 4 && p.k / p.groups >= 4 && p.n <= 256 && p.c <= 1024 && p.k <= 1024
            && uint64_t(p.n) * p.groups * ((p.fc + 63) / 64) <= limits.maxComputeWorkGroupCount[1];
        if (!rectGradient && (p.n > 16 || p.c > 256 || p.k > 256)) { return false; }
        if (p.sh > 2 || p.sw > 2)
        {
            // Small filters with a short reduction cost less without packing and merging partials.
            if (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && p.groups == 1 && p.k <= 16 && p.count <= 3072 && uint64_t(p.n) * p.oh * p.ow <= 512 && uint64_t(p.count) * p.n * p.oh * p.ow <= 1048576) { return false; }
            // Group-local patches carry the physical padding and may have even extents.
            if (p.op == uint32_t(ConvolutionOperation::BackwardData) && (p.groups != 1 || p.sh > 4 || p.sw > 4 || p.sh * p.sw > 4 || p.c < 16 || p.k < 16 || p.kh > 5 || p.kw > 5 || p.nan != uint32_t(CONV_ALGO_GATHER))) { return false; }
            if (p.h == 1 || p.sh > 16 || p.sw > 16 || p.kh > 16 || p.kw > 16 || p.dh != 1 || p.dw != 1 || p.ph >= p.kh || p.pw >= p.kw || p.groups > 16 || p.fc < 2) { return false; }
        }
        else if (!rectGradient)
        {
            if (p.groups != 1 || p.fc != p.c || (p.kh == p.kw && !(p.kh == 3 && (p.dh > 1 || p.dw > 1)))) { return false; }
            if (p.kh > 7 || p.kw > 7 || !(p.kh & 1) || !(p.kw & 1) || p.kh * p.kw > 15 || !p.dh || !p.dw || p.dh > 8 || p.dw > 8 || p.ph != p.kh / 2 * p.dh || p.pw != p.kw / 2 * p.dw) { return false; }
        }
        const auto area = uint64_t(p.oh) * p.ow;
        const auto input = uint64_t(p.h) * p.w;
        if (rectGradient ? !area || !input || input > 262144 || area > 262144 : area < 4 || area > 16384 || input < 4 || input > 65536)
        {
            return false;
        }
        const uint64_t room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return std::max({ input * p.n * p.c, area * p.n * p.k, uint64_t(p.c) * p.k * p.kh * p.kw }) <= room;
    }
    bool implicitPanel() const
    {
        if (p.op == uint32_t(ConvolutionOperation::BackwardData) || p.n > 16 || (p.groups == 1 && (p.c > 1024 || p.k > 1024)) || !workgroup(16896)) { return false; }
        const bool compactFilter = dense() && unitStride() && p.op == uint32_t(ConvolutionOperation::BackwardFilter) && p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.c >= 16 && p.k >= 16 && p.h == p.oh && p.w == p.ow && uint64_t(p.h) * p.w <= 2048;
        if (!compactFilter && !groupPanel() && !strideMatrix()) { return false; }
        const uint64_t area = uint64_t(p.oh) * p.ow;
        // Grouped forward writes directly for long spatial planes.
        // The flattened address checks below still cover the entire tensor.
        const uint64_t maxArea = p.groups > 1 && p.op == uint32_t(ConvolutionOperation::Forward) ? 65536 : 8192;
        if (area > maxArea || area < 64) { return false; }
        if (p.kh == 1)
        {
            if (area < 128 || (p.c >= 224 && p.k >= 224 && area <= 1024)) { return false; }
            if (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && ((p.k < 32 && p.c < 128) || (p.c % 64 == 0 && p.k % 64 == 0 && p.c >= 64))) { return false; }
        }
        else
        {
            // Grouped forward and filter tiles use local channels. Aggregate channel
            // counts are already bounded by the index and grid checks.
            const bool groupedPanel = p.groups > 1 && p.k / p.groups <= 256;
            // A dense stride-two filter gradient masks both channel tails without packing.
            const bool wideFilter = p.groups == 1 && p.op == uint32_t(ConvolutionOperation::BackwardFilter) && p.sh == 2;
            if ((!wideFilter && p.fc > 256) || (!groupedPanel && (p.c > 512 || p.k > 512))) { return false; }
            // Fully aligned wide kernels reuse the packed matrix across output tiles.
            if (p.groups == 1 && !compactFilter && p.c % 32 == 0 && p.k % 64 == 0 && p.c >= 64 && p.op == uint32_t(ConvolutionOperation::BackwardFilter) && area <= 128) { return false; }
        }
        const uint64_t room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        const uint64_t features = uint64_t(p.fc) * p.kh * p.kw;
        return std::max({ features * p.k, features * p.groups * p.n * area, uint64_t(p.c) * p.n * p.h * p.w, area * p.n * p.k }) <= room;
    }
    bool groupFilterPair() const
    {
        if (!groupPanel() || p.op != uint32_t(ConvolutionOperation::BackwardFilter) || !unitStride() || p.fc % 2 || p.k / p.groups % 2 || p.k / p.groups > 16 || p.fc > 64 || !workgroup(16384)) { return false; }
        const auto room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return room / std::max(p.c, p.k) / p.n / p.h >= p.w && room / p.fc / 9 >= p.k && uint64_t(p.n) * p.h * p.w <= (p.k / p.groups <= 4 ? 65536u : 32768u);
    }
    bool groupTile() const
    {
        if (!groupPanel() || !workgroup(16384)) { return false; }
        const auto filters = p.k / p.groups;
        if (p.op == uint32_t(ConvolutionOperation::Forward))
        {
            // Small grids need the additional parallelism from splitting the patch reduction.
            const uint64_t tiles = uint64_t(p.n) * p.groups * ((uint64_t(p.h) * p.w + 63) / 64);
            if (unitStride() && filters <= 32 && ((p.fc >= 32 && tiles < 320) || (filters > 24 && (p.fc <= 16 || p.fc >= 64))) && implicitPanel()) { return false; }
            return unitStride() && filters <= 32;
        }
        // A partially occupied second tile can reuse the forward sampler.
        if ((p.fc >= 32 || compactGroupInput()) && groupInputPanel()) { return false; }
        const bool amdWidePartial = vendor == DeviceVendor::Amd && p.op == uint32_t(ConvolutionOperation::BackwardData) && p.sh == 2 && p.sw == 2
            && p.fc > 64 && p.fc <= 80 && filters <= 16;
        return p.op == uint32_t(ConvolutionOperation::BackwardData) && (p.fc <= 64 || amdWidePartial) && filters < 64
            && (unitStride() || amdWidePartial || (p.fc <= 16 && filters <= 16));
    }
    // A narrow image wastes lanes in the 16-wide halo tile. Flatten the
    // spatial positions instead when each group has a small output panel.
    bool compactGroupInput() const
    {
        return nvidiaCompactGroupInput();
    }
    bool groupInputPanel() const
    {
        // Preserve the tiled fallback outside the sampler's spatial limits.
        const uint64_t area = uint64_t(p.oh) * p.ow;
        if (area < 64 || area > 65536 || !groupPanel() || p.op != uint32_t(ConvolutionOperation::BackwardData) || !unitStride() || p.n > 16 || !workgroup(16896)) { return false; }
        const auto filters = p.k / p.groups;
        const bool wideReduction = filters >= 64 && uint64_t(p.n) * p.groups * ((area + 63) / 64) >= 320;
        const auto room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return (compactGroupInput() || p.fc >= (wideReduction ? 24u : 32u)) && p.fc <= 256 && filters >= 16 && filters <= 256
            && std::max({ area * p.n * std::max(p.c, p.k), uint64_t(p.fc) * p.k * 9 }) <= room;
    }
    bool depthwiseStride() const
    {
        if (!panel() || p.kh != 3 || p.kw != 3 || p.sh != 2 || p.sw != 2 || p.ph != 1 || p.pw != 1 || p.dh != 1 || p.dw != 1) { return false; }
        if (!p.n || !p.c || !p.h || !p.w || p.c != p.k || p.c != p.groups || p.fc != 1 || p.c > limits.maxComputeWorkGroupCount[1] || !workgroup(8192)) { return false; }
        const auto room = UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset });
        return p.oh == (p.h - 1) / 2 + 1 && p.ow == (p.w - 1) / 2 + 1 && room / p.n / p.c / p.h >= p.w && room / 9 >= p.c && uint64_t(p.n) * p.c <= limits.maxComputeWorkGroupCount[1] && uint64_t(p.n) * p.oh * p.ow <= 32768;
    }
    bool groupPlane() const
    {
        return panel()
            && p.h >= 8
            && p.w >= 8
            && p.h <= 256
            && p.w <= 256
            && p.ph == 1
            && p.pw == 1
            && uint64_t(p.n) * p.h * p.w <= 65536
            && uint64_t(p.c) * p.n <= limits.maxComputeWorkGroupCount[1]
            && uint64_t(p.c) * std::max(144u, p.n * p.h * p.w) <= UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset })
            && workgroup((1296 + 144 + 128 * 4 + 2) * sizeof(float))
            && p.groups > 1
            && p.k == p.c
            && (p.fc == 4 || p.fc == 8 || p.fc == 16)
            && p.kh == 3
            && p.kw == 3
            && unitStride()
            && p.dh == 1
            && p.dw == 1
            && p.h == p.oh
            && p.w == p.ow;
    }
    bool strideRows() const
    {
        return dense()
            && p.c <= 64
            && p.k <= 128
            && p.n <= 16
            && p.ow <= 512
            && p.oh <= 512
            && p.oh >= 32
            && p.oh % 2 == 0
            && (p.c == 3 || (p.c >= 16 && p.c % 16 == 0 && p.k % 64 == 0))
            && uint64_t(p.n) * p.oh * p.ow * std::max(4 * p.c, p.k) <= UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset })
            && workgroup((2880 + 64 * 37) * sizeof(float))
            && (p.c == 3 || p.c % 4 == 0)
            && p.k % 16 == 0
            && matchesSquare(3, 2, 1)
            && p.h == 2 * p.oh
            && p.w == 2 * p.ow
            && p.ow % 16 == 0;
    }
    bool pointScalar() const
    {
        const bool amdForward = vendor == DeviceVendor::Amd && p.op == uint32_t(ConvolutionOperation::Forward)
            && p.n <= 128 && p.c >= 64 && p.k >= 64 && uint64_t(p.h) * p.w <= 4096
            && uint64_t(p.n) * ((uint64_t(p.k) + 63) / 64) <= limits.maxComputeWorkGroupCount[1];
        return dense()
            && (p.n <= 16 || amdForward)
            && p.c <= 2048
            && p.k <= 2048
            && p.h == p.oh
            && p.w == p.ow
            && uint64_t(p.h) * p.w >= (amdForward ? 32u : 64u)
            && uint64_t(p.h) * p.w <= 16384
            && uint64_t(std::max(p.c, p.k)) * std::max(p.n * p.h * p.w, std::min(p.c, p.k)) <= UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset })
            && workgroup(32 * 33 * 16)
            && limits.maxComputeWorkGroupCount[0] >= 256
            && limits.maxComputeWorkGroupCount[1] >= 2048
            && p.kh == 1
            && p.kw == 1
            && unitStride()
            && p.ph == 0
            && p.pw == 0
            && p.c >= 4 && p.k >= 4
            && (std::min(p.c, p.k) < 16 || (p.h * p.w | p.c | p.k) % 4 != 0 || (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && uint64_t(p.h) * p.w > 8192));
    }
    bool depthwisePlane() const
    {
        return panel()
            && p.c >= 8
            && p.n <= 64
            && p.h >= 8
            && p.w >= 8
            && p.h <= 2048
            && p.w <= 2048
            && p.ph == (p.kh / 2) * p.dh
            && p.pw == (p.kw / 2) * p.dw
            && (p.op != uint32_t(ConvolutionOperation::BackwardFilter) || uint64_t(p.n) * p.h * p.w <= 131072)
            && uint64_t(p.c) * p.n <= limits.maxComputeWorkGroupCount[1]
            && ((p.h + 15) / 16) * ((p.w + 15) / 16) <= limits.maxComputeWorkGroupCount[0]
            && uint64_t(p.n) * p.c * p.h * p.w <= UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset })
            && workgroup((28 * 28 + 7 * 128) * sizeof(float))
            && p.groups == p.c
            && p.k == p.c
            && p.fc == 1
            && p.kh == p.kw
            && (p.kw == 3 || p.kw == 5 || p.kw == 7)
            && unitStride()
            && p.dh == p.dw
            && p.dw <= 2
            && p.h == p.oh
            && p.w == p.ow;
    }
    bool pointMatrix() const
    {
        return dense()
            && p.kw == 1
            && p.kh == 1
            && unitStride()
            && p.pw == 0
            && p.ph == 0
            && p.c >= 16
            && p.c <= 1024
            && p.k >= 16
            && p.k <= 1024
            && (p.c | p.k) % 4 == 0
            && p.n <= 16
            && uint64_t(std::max(p.c, p.k)) * std::max(p.n * p.h * p.w, std::min(p.c, p.k)) <= UINT32_MAX - std::max({ p.aOffset, p.bOffset, p.cOffset })
            && uint64_t(p.h) * p.w >= 128
            && uint64_t(p.h) * p.w <= 8192
            && (p.h * p.w | p.aOffset | p.bOffset | p.cOffset) % 4 == 0;
    }
    bool linePanel() const
    {
        return dense()
            && p.kw == 3
            && p.kh == 1
            && unitStride()
            && p.pw == 1
            && p.ph == 0
            && p.c >= 256
            && p.c <= 2048
            && p.k >= 32
            && p.k <= 64
            && uint64_t(p.n) * p.oh * p.ow <= 1024;
    }
    bool rgbStride() const
    {
        return panel()
            && p.fc == 3
            && p.k <= 256
            && p.n <= 32
            && p.oh >= 16
            && p.ow >= 16
            && p.oh <= 1024
            && p.ow <= 1024
            && p.h == 2 * p.oh
            && p.w == 2 * p.ow
            && p.groups == 1
            && p.c == 3
            && p.k % 64 == 0
            && matchesSquare(7, 2, 3) && p.dh == 1 && p.dw == 1;
    }
    bool rgbCrop() const
    {
        return panel()
            && p.op == uint32_t(ConvolutionOperation::Forward)
            && p.h >= 4
            && p.w >= 4
            && p.bOffset % 4 == 0
            && p.groups == 1 && matchesSquare(4, 2, 3) && p.dh == 1 && p.dw == 1
            && p.c == 3
            && p.fc == 3
            && p.k % 16 == 0;
    }
    bool patchThree() const
    {
        return dense()
            && p.c >= 128
            && p.c <= 256
            && p.k >= 128
            && p.k <= 512
            && uint64_t(p.h) * p.w <= 512
            && uint64_t(p.h) * p.w * p.n <= 4096
            && p.kw == 3
            && p.kh == 3
            && unitStride()
            && p.ph == 1
            && p.pw == 1;
    }
    bool patchFive() const
    {
        return dense()
            && p.c >= 64
            && p.c <= 256
            && p.k >= 64
            && p.k <= 512
            && uint64_t(p.h) * p.w <= 4096
            && uint64_t(p.h) * p.w * p.n <= 16384
            && p.kw == 5
            && p.kh == 5
            && unitStride()
            && p.ph == 2
            && p.pw == 2;
    }
    bool patchDisjoint() const
    {
        return dense()
            && p.kw == p.kh
            && ((p.kw == 2
                    && p.c >= 64
                    && p.c <= 512
                    && p.k >= 128
                    && p.k <= 1024
                    && ((p.c <= 128 && p.k <= 256) || (p.c % 64 == 0 && p.k % 64 == 0 && p.k >= p.c))
                    && uint64_t(p.n) * p.oh * p.ow <= 8192
                    && uint64_t(p.oh) * p.ow <= 1024)
                || (p.kw >= 8
                    && p.kw <= 16))
            && p.sh == p.kh
            && p.sw == p.kw
            && p.ph == 0
            && p.pw == 0
            && p.h == uint64_t(p.oh) * p.kh
            && p.w == uint64_t(p.ow) * p.kw;
    }
    bool patchVector() const
    {
        return dense()
            && p.op != uint32_t(ConvolutionOperation::BackwardFilter)
            && p.c <= 8
            && matchesSquare(4, 4, 0)
            && p.h == uint64_t(p.oh) * 4
            && p.w == uint64_t(p.ow) * 4
            && (p.aOffset | p.bOffset | p.cOffset) % 4 == 0
            && p.k % 32 == 0;
    }
};
}    //namespace vkdnn
