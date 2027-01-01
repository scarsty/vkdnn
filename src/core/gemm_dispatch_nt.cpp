#include "convolution_dispatch.h"
#include "gemm_dispatch.h"
#include "route_measurement.h"
using namespace vkdnn;
#include "gemm_default.h"
namespace vkdnn::gemm
{
Result DefaultExecution::tryNtPanels(bool preferColumn)
{
    if (params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.n && params.ldc == params.m && params.m >= 512 && params.n >= 512 && (params.k >= 17 || (vendor == DeviceVendor::Nvidia && params.k >= 9)) && params.k <= 128 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32 && (params.m - 1) / 64 < limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 64 < limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (vendor == DeviceVendor::Amd)
        {
            if (auto result = tryAmdNtSquare(context, io, params)) { return *result; }
        }
        // For complete depth slabs and column tiles, only the row tail needs masking.
        const bool amdHalfPanel = vendor == DeviceVendor::Amd && params.m % 128 == 0 && params.n % 128 == 64;
        const bool amdRowTail = vendor == DeviceVendor::Amd && params.m % 64 != 0 && params.k >= 96;
        const bool fullColumns = (vendor == DeviceVendor::Nvidia || amdHalfPanel || amdRowTail) && params.n % 64 == 0 && params.k % 32 == 0 && uint64_t(params.m) * params.n <= 2097152;
        uint32_t variant = GEMM_NT_REGISTER_TAIL_NARROW;
        if (amdHalfPanel && fullColumns && params.k > 32 && params.k <= 80)
        {
            return dispatchBuffers(context, io, 3, gemmNtShallowPanelSpirv, &params, sizeof(params), params.m / 64, params.n / 64);
        }
        if (fullColumns) { variant = params.m % 64 == 0 ? GEMM_NT_REGISTER_FIXED_PANEL : GEMM_NT_REGISTER_SPLIT_PANEL; }
        return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), (params.m + 63) / 64, (params.n + 63) / 64, variant);
    }
    if (!preferColumn && params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.n && params.ldc == params.m && params.m >= 64 && params.n >= 64 && params.k >= 256 && params.k <= 1048576 && uint64_t(params.m) * params.n <= 2621440 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && context->preserveFloat32)
    {
        uint32_t elements = params.m * params.n;
        static constexpr uint32_t panel32[] =
#include "gemm_nt_prefetch_spv.inc"
            ;
        static constexpr uint32_t panel64[] =
#include "gemm_nt_prefetch_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary panel[] = { panel32, panel64 };
        const bool alignedPanel = params.m % 128 == 0 && params.n % 128 == 0 && limits.maxComputeSharedMemorySize >= 32768;
        const bool singlePanel = alignedPanel && elements >= 1048576 && params.k <= 8192 && params.k > 512;
        const uint32_t panels = elements / (128 * 128);

        const auto nv = vendor == DeviceVendor::Nvidia ? classifyNvidiaNtPanels(limits, params, alignedPanel, panels, elements) : NvidiaNtPanels{};
        const auto amd = vendor == DeviceVendor::Amd ? classifyAmdNtPanels(limits, params, alignedPanel, panels) : AmdNtPanels{};
        if (amd.row)
        {
            static constexpr uint32_t nt32[] =
#include "gemm_nt_row_panel_spv.inc"
                ;
            static constexpr uint32_t nt64[] =
#include "gemm_nt_row_panel_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary rowPanel[] = { nt32, nt64 };
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, rowPanel, &params, sizeof(params), params.m / 128, params.n / 64);
        }
        const uint32_t mediumSlices = nv.mediumSlices;
        bool mediumWide = false;
        if (mediumSlices)
        {
            const size_t bytes = size_t(elements) * mediumSlices * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && params.n / 64 * mediumSlices <= limits.maxComputeWorkGroupCount[1])
            {
                const auto status = reservePartial(context, bytes, PartialPolicy::KeepExisting);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                mediumWide = status == vkdnnSuccess;
            }
        }
        if (singlePanel && !nv.splitWave && !amd.split && !mediumWide)
        {
            vkdnnMemory_t io[] = { a, b, c };
            // A compact panel increases parallelism below 128 full workgroups.
            const uint32_t columns = params.n % 96 == 0 && elements <= 128 * 128 * 128 ? 96 : 128;
            if (vendor == DeviceVendor::Amd)
            {
                if (auto result = tryAmdNtColumnPanels(context, io, params, columns)) { return *result; }
            }
            return dispatchBuffers(context, io, 3, panel, &params, sizeof(params), params.m / 128, params.n / columns, columns);
        }
        if (elements >= 1048576 && params.k <= 512)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), (params.m + 63) / 64, (params.n + 63) / 64, GEMM_NT_REGISTER_TAIL_NARROW);
        }
        // Split the reduction when output tiles alone cannot occupy the device.
        // Prefer whole depth slabs to avoid padding each partial independently.
        uint32_t parts = elements <= 196608 ? 32 : 4;
        const bool narrow = elements < 16384 && params.k >= 8192 && params.m % 32 == 0;
        if (narrow) { parts = 64; }
        if (elements >= 131072 && params.k < 2048 && elements <= 196608) { parts = 8; }
        if (amd.squareSplit)
        {
            // Prefer two even slices on large grids. Four absorb an uneven slab or a long reduction.
            if (panels >= 128) { parts = params.k <= 8192 && params.k % 32 == 0 ? 2 : 4; }
            else
            {
                parts = panels <= 48 || panels >= 96 ? 8 : 4;
            }
        }
        else if (!amd.split && params.k % 32 == 0 && params.k >= 4096)
        {
            uint32_t slabs = params.k / 32;
            for (uint32_t n = parts; n >= parts / 2; --n)
            {
                if (slabs % n == 0)
                {
                    parts = n;
                    break;
                }
            }
        }
        if (nv.splitWave) { parts = std::min(8u, ((nv.twoWaves || nv.middleWave) ? 340u : 170u) / panels); }
        if (!amd.squareSplit && elements > 1048576 && params.k < 2048) { parts = 2; }
        if (!amd.squareSplit && params.k > 8192)
        {
            // Preserve enough independent reductions to limit rounding near cancellation.
            const uint32_t depth = elements <= 65536 && params.k <= 32768 ? 128 : 512;
            parts = std::min({ (params.k + depth - 1) / depth, 1024u, 33554432u / elements });
            parts = std::min(parts, limits.maxComputeWorkGroupCount[1] / ((params.n + 63) / 64));
            if (parts < 2) { parts = 2; }
        }
        const auto nvidiaExecution = vendor == DeviceVendor::Nvidia ? planNvidiaNtSplit(limits, params, nv, parts, mediumWide) : NvidiaNtExecution{ parts };
        parts = nvidiaExecution.parts;
        const auto longGrid = nvidiaExecution.longGrid;
        const auto fullStrip = nvidiaExecution.fullStrip;
        const auto swapWide = nvidiaExecution.swapWide;
        bool wideNt = nvidiaExecution.wideNt, fold = nvidiaExecution.fold;
        if (wideNt && fold)
        {
            const size_t wideBytes = size_t(elements) * parts * sizeof(float);
            wideNt = wideBytes <= limits.maxStorageBufferRange;
            if (wideNt)
            {
                const auto status = reservePartial(context, wideBytes, PartialPolicy::KeepExisting);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                wideNt = status == vkdnnSuccess;
                if (wideNt) { fold = false; }
            }
        }
        const uint32_t physical = fold ? 4 + parts % 4 : parts;
        size_t bytes = size_t(elements) * physical * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && uint64_t((params.n + 63) / 64) * parts <= limits.maxComputeWorkGroupCount[1])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                auto g = params;
                g.strideA = params.k;
                if (fold) { g.strideB = parts; }
                g.k = (g.k + parts - 1) / parts;
                if (longGrid || mediumWide) { g.k = (g.k + 3) / 4 * 4; }
                g.cOffset = 0;
                vkdnnMemory_t io[] = { a, b, scratch };
                uint32_t mode = (g.n % 64 == 0 && g.k % 32 == 0 && g.k * parts == params.k) ? GEMM_NT_REGISTER_SAMPLED_INPUT : GEMM_NT_REGISTER_MASKED_PANEL;
                if (narrow) { mode = fullStrip ? GEMM_NT_REGISTER_SMALL_GRADIENT_WIDE : GEMM_NT_REGISTER_SMALL_GRADIENT; }
                // Full 128x128 panels can prefetch the next slab without changing the reduction boundaries.
                const bool usePanel = amd.split || nv.splitWave || (((alignedPanel && params.k > 8192) || nv.tail) && elements >= 24 * 128 * 128);
                const bool shortSlab = nvidiaExecution.shortSlab;
                const uint32_t panelMode = 128 | 256 | (fold ? 1024u : 0u) | (shortSlab ? 512u : 0u) | (nv.tail ? 2048u : 0u);
                vkdnnError_t status;
                // Exchange operands for full 128 by 96 tiles, keeping split-K boundaries unchanged.
                const bool exchange = nvidiaExecution.exchange;
                // When only the second dimension fits the wide tile, restore
                // the original order in the partial-sum merge.
                if (swapWide || exchange)
                {
                    std::swap(g.m, g.n);
                    g.ldc = g.m;
                    std::swap(g.lda, g.ldb);
                    std::swap(g.aOffset, g.bOffset);
                    std::swap(io[0], io[1]);
                }
                if (wideNt)
                {
                    status = dispatchBuffers(context, io, 3, ntDoubleBuffer, &g, sizeof(g), g.m / 256, g.n / 128 * parts, GEMM_PANEL_TRANSPOSE_B);
                }
                else if (amd.squareSplit)
                {
                    // strideA holds the original K. The kernel distributes leftover slabs across the first slices.
                    g.k = params.k / (16 * parts) * 16;
                    g.strideB = parts;
                    const uint32_t writeMode = g.k * parts == params.k ? GEMM_NT_SQUARE_BETA_WRITE : GEMM_NT_SQUARE_BETA_WRITE_WIDE;
                    status = dispatchBuffers(context, io, 3, gemmNtSquarePanelSpirv, &g, sizeof(g), g.m / 128, g.n / 128 * parts, writeMode);
                }
                else if (exchange)
                {
                    status = dispatchBuffers(context, io, 3, panel, &g, sizeof(g), g.m / 128, g.n / 96 * parts, 96 | 256);
                }
                else
                {
                    const uint32_t columnTiles = fullStrip ? g.n / 96 : (g.n + 63) / 64;
                    status = usePanel ? dispatchBuffers(context, io, 3, panel, &g, sizeof(g), (g.m + 127) / 128, (g.n / 128) * physical, panelMode) : dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), narrow ? g.m / 32 : (g.m + 63) / 64, columnTiles * parts, mode);
                }
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                if (nvidiaExecution.parallelMerge)
                {
                    merge.transa = GEMM_MERGE_PARALLEL_SUM;
                }
                if (exchange || swapWide)
                {
                    merge.transa = GEMM_MERGE_PARALLEL_TRANSPOSE;
                }
                merge.transb = physical;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (merge.transa == GEMM_MERGE_PARALLEL_SUM || merge.transa == GEMM_MERGE_PARALLEL_TRANSPOSE) ? (elements + 63) / 64 : (elements + 255) / 256, 1);
            }
        }
    }
    return std::nullopt;
}
}    //namespace vkdnn::gemm
