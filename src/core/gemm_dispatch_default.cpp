#include "convolution_dispatch.h"
#include "gemm_dispatch.h"
#include "route_measurement.h"
using namespace vkdnn;
#include "gemm_default.h"
namespace vkdnn::gemm
{
vkdnnError_t DefaultExecution::execute()
{
    if (properties.limits.maxComputeWorkGroupInvocations < 256
        || properties.limits.maxComputeWorkGroupSize[0] < 16 || properties.limits.maxComputeWorkGroupSize[1] < 16
        || properties.limits.maxComputeSharedMemorySize < 7168)
    {
        return vkdnnErrorNotSupported;
    }
    if (params.m == 1 && params.n == 1 && params.batches > 1 && params.transa == 0 && params.transb == 0 && params.lda == 1 && params.ldb == params.k && params.strideA == params.k && params.strideB == params.k && params.strideC == 1 && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && properties.limits.maxComputeWorkGroupSize[0] >= 128)
    {
        vkdnnMemory_t io[] = { a, b, c };
        uint32_t push[] = { params.batches, params.k, 0, params.aOffset, params.bOffset, params.cOffset, 0, 0 };
        uint32_t dots = 1;
        if (params.batches >= 1024 && params.k <= 128) { dots = params.k <= 64 ? 8 : 4; }
        const uint32_t groups = (params.batches - 1) / dots + 1;
        const uint32_t x = std::min(groups, properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t mode = CHANNEL_DOT_REDUCE;
        if (dots > 1) { mode = dots == 8 ? CHANNEL_DOT_REDUCE_16 : CHANNEL_DOT_REDUCE_32; }
        return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), x, (groups - 1) / x + 1, mode);
    }
    // The generic batched kernel flattens column tiles and batches into Y.
    if (params.batches > 1)
    {
        const uint32_t capacity = properties.limits.maxComputeWorkGroupCount[1] / ((params.n - 1) / 16 + 1);
        if (!capacity) { return vkdnnErrorNotSupported; }
        if (params.batches > capacity)
        {
            auto part = params;
            for (uint32_t remaining = params.batches; remaining;)
            {
                part.batches = std::min(remaining, capacity);
                auto status = gemmBuffers(context, a, b, c, part);
                if (status != vkdnnSuccess) { return status; }
                remaining -= part.batches;
                if (!remaining) { break; }
                part.aOffset += part.batches * params.strideA;
                part.bOffset += part.batches * params.strideB;
                part.cOffset += part.batches * params.strideC;
            }
            return vkdnnSuccess;
        }
    }
    // Vector tiles require all three views to remain 16-byte aligned. For large
    // scalar views retain register blocking without copying the operands.
    if (params.batches <= 1 && params.transa == 0 && params.transb <= 1 && params.alpha != 0.0f
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3u) != 0
        && (params.m | params.n) % 128 == 0 && params.k % 8 == 0 && params.k >= 256 && uint64_t(groupsM) * groupsN >= 256
        && groupsM / 2 <= limits.maxComputeWorkGroupCount[0] && groupsN / 2 <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeSharedMemorySize >= sharedBytes && limits.maxComputeWorkGroupSize[0] >= 256 && context->preserveFloat32)
    {
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, scalarPanel, &params, sizeof(params), groupsM / 2, groupsN / 2, params.transb);
    }
    // Keep full panels on the regular GEMM path when they fill the measured grid.
    // The earlier linear-layer paths are still useful for tails and small grids.

    const auto flags = vendor == DeviceVendor::Nvidia ? classifyNvidiaDefaultPanels(limits, params, groupsM, groupsN) : NvidiaDefaultPanels{};
    if (vendor == DeviceVendor::Nvidia)
    {
        if (auto result = tryNvidiaDefaultPanels(context, a, b, c, params, groupsM, groupsN, flags.preferColumn))
        {
            return *result;
        }
    }
    if (auto result = tryLinearAndTn(flags))
    {
        return *result;
    }
    if (auto result = tryNtPanels(flags.preferColumn))
    {
        return *result;
    }
    if (auto result = tryReduction())
    {
        return *result;
    }
    if (auto result = tryRegisterTiles(flags.preferColumn))
    {
        return *result;
    }
    if (auto result = tryShortProducts())
    {
        return *result;
    }
    if (params.batches > 1)
    {
        return dispatchBatch();
    }
    return fallback();
}
Result DefaultExecution::tryLinearAndTn(const NvidiaDefaultPanels& flags)
{
    if (!flags.splitLinear && !flags.preferVector && params.batches <= 1 && !params.transa && !params.transb && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.k && params.ldc == params.m && (flags.narrowNnLinear ? params.m % 4 == 0 : params.m >= 128 && params.m % 64 == 0) && params.m <= 4096 && params.k >= 256 && params.k <= 8192 && params.k % 32 == 0 && params.n >= 16 && params.n <= 8192 && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32)
    {
        ConvolutionParams p{};
        p.w = params.m;
        p.c = params.k;
        p.k = params.n;
        p.aOffset = params.aOffset;
        p.bOffset = params.bOffset;
        p.cOffset = params.cOffset;
        vkdnnMemory_t io[] = { a, b, c, c };
        auto status = shortLinearGrid(context, io, p, false);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (vendor == DeviceVendor::Amd)
    {
        if (auto result = tryAmdTnPanels(context, a, b, c, params)) { return *result; }
    }
    if (vendor == DeviceVendor::Nvidia)
    {
        if (auto result = tryNvidiaTnStrips(context, a, b, c, params)) { return *result; }
    }
    // A transposed weight matrix may have an incomplete final row tile.
    if (!flags.preferSquare && params.batches <= 1 && params.transa == 1 && params.transb == 0 && params.alpha == 1 && params.beta == 0 && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 32 && params.m <= 2048 && params.n >= 256 && params.n <= 1048576 && (params.n + 63) / 64 <= limits.maxComputeWorkGroupCount[1] && params.k >= 64 && params.k <= 4096 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n | params.k) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32)
    {
        auto g = params;
        g.batches = 1;
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, (g.n + 63) / 64, GEMM_TN_REGISTER_MASKED_IMAGE);
    }
    // A tall TN product with few columns benefits from independent depth slices.
    if (params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0
        && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 512 && params.m <= 65536 && params.m % 4 == 0 && params.n <= 128 && ((params.m % 64 == 0 && params.n >= 16 && params.n % 4 == 0) || (vendor == DeviceVendor::Nvidia && params.n >= 9 && params.n <= 32)) && params.k >= 768 && params.k <= 16384 && params.k % 4 == 0
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16896 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && context->preserveFloat32)
    {
        const uint32_t elements = params.m * params.n;
        // Five slices fill three waves of 170 workgroups on the RTX 5090.
        // A fourth wave or a short reduction makes the wider tile less effective.
        constexpr uint32_t slices = 5;
        const uint32_t wideGroups = elements / (256 * 128) * slices;
        if (vendor == DeviceVendor::Nvidia && params.m % 256 == 0 && params.n % 128 == 0
            && params.k % 16 == 0 && params.k >= 3968 && params.k <= 4608 && wideGroups >= 480 && wideGroups <= 510
            && limits.maxComputeSharedMemorySize >= 49152 && params.m / 256 <= limits.maxComputeWorkGroupCount[0] && slices <= limits.maxComputeWorkGroupCount[1])
        {
            bool dispatched = false;
            const auto status = splitTn(context, a, b, c, params, params.n / 128, slices, dispatched, true);
            if (dispatched || status != vkdnnSuccess) { return status; }
        }
        const uint32_t parts = elements <= 524288 ? 8 : 4;
        const size_t bytes = size_t(elements) * parts * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024 && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess)
            {
                if (error != vkdnnErrorNotSupported) { return error; }
            }
            else
            {
                auto g = params;
                // Mode 11 masks the padded last slice and incomplete columns.
                g.k = ((params.k + parts * 32 - 1) / (parts * 32)) * 32;
                g.cOffset = 0;
                g.batches = 1;
                g.strideA = parts;
                auto scratch = context->convolutionPartial;
                vkdnnMemory_t io[] = { a, b, scratch };
                auto status = dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, (g.n + 63) / 64 * parts, g.m % 64 || g.n % 64 || g.k * parts != params.k ? GEMM_TN_REGISTER_PARTITION_IMAGE : GEMM_TN_REGISTER_SPLIT);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 255) / 256, 1);
            }
        }
    }
    return std::nullopt;
}
Result DefaultExecution::tryRegisterTiles(bool preferColumn)
{
    // Complete output tiles with a final half slab of K. TN mode 5 masks the last vector loads.
    if (params.batches <= 1 && params.transb == 0 && params.transa <= 1 && params.alpha != 0 && params.beta == 0
        && (params.m | params.n) % 64 == 0 && params.k % 32 == 16 && params.k >= 128 && params.k <= 2048
        && groupsM >= 4 && groupsN >= 4 && tiles >= 256 && params.lda == (params.transa ? params.k : params.m)
        && params.ldb == params.k && params.ldc == params.m && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0
        && groupsM <= limits.maxComputeWorkGroupCount[0] && groupsN <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= lanes && limits.maxComputeSharedMemorySize >= nnSharedBytes && context->preserveFloat32)
    {
        auto g = params;
        g.batches = 1;
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, params.transa ? gemmTnRegisterTileSpirv : gemmNnTailSpirv, &g, sizeof(g), groupsM, groupsN, params.transa ? GEMM_TN_REGISTER_MASKED_IMAGE : GEMM_BETA_FIXED);
    }
    // A wide NN grid can saturate the device even when it spans only two or three row tiles.
    const uint32_t minRowTiles = params.transa == 0 && params.transb == 0 ? 2 : 4;
    if (params.batches <= 1 && params.alpha != 0.0f
        && (params.m | params.n) % outputTile == 0 && params.k % reductionTile == 0 && params.k >= 4 * reductionTile
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3u) == 0
        && uint64_t(groupsM) * groupsN >= 256 && groupsM >= minRowTiles && groupsN >= 4
        && groupsM <= limits.maxComputeWorkGroupCount[0] && groupsN <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= lanes && context->preserveFloat32)
    {
        vkdnnMemory_t buffers[] = { a, b, c };
        if (params.transa == 0 && params.transb == 0 && limits.maxComputeSharedMemorySize >= nnSharedBytes)
        {
            // The square panel trades registers for reuse on well occupied grids.
            const uint64_t squareGroups = uint64_t(groupsM / 2) * (groupsN / 2);
            if (groupsM >= 4 && (groupsM | groupsN) % 2 == 0 && params.k >= 512 && ((squareGroups >= 256 && squareGroups <= 336) || squareGroups >= 832)
                && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
            {
                // Medium grids share the TN panel's K16 reduction with contiguous A loads.
                if (squareGroups <= 336)
                {
                    // More column panels improve occupancy until the grid spills into another wave.
                    constexpr uint32_t panelColumns = 104;
                    const uint32_t columnGroups = (params.n + panelColumns - 1) / panelColumns;
                    if (params.k <= 4096 && uint64_t(groupsM / 2) * columnGroups <= 330 && columnGroups <= limits.maxComputeWorkGroupCount[1])
                    {
                        // A 256-row tile reuses the same B panel for both halves.
                        constexpr uint32_t tallPanelBytes = 2 * 16 * (256 + panelColumns) * sizeof(float);
                        if (groupsM % 4 == 0 && limits.maxComputeSharedMemorySize >= tallPanelBytes)
                        {
                            return dispatchBuffers(context, buffers, 3, gemmNnTallColumnPanelSpirv, &params, sizeof(params), groupsM / 4, columnGroups, uint32_t(params.beta == 0.0f));
                        }
                        return dispatchBuffers(context, buffers, 3, gemmNnColumnPanelSpirv, &params, sizeof(params), groupsM / 2, columnGroups, uint32_t(params.beta == 0.0f));
                    }
                    return dispatchBuffers(context, buffers, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
                }
                // Two K16 buffers store 136 rows of A and 128 columns of B.
                constexpr uint32_t panelRows = 136;
                constexpr uint32_t rowPanelBytes = 2 * 16 * (panelRows + 128) * sizeof(float);
                const uint32_t tallGroups = (params.m + panelRows - 1) / panelRows;
                // Prefer 136 rows only when they save a wave. Otherwise the 128-thread
                // address kernel can process complete 128-row tiles without extra strips.
                constexpr uint64_t gridLimit = 1020;
                const bool useTallRows = squareGroups > gridLimit && uint64_t(tallGroups) * (groupsN / 2) <= gridLimit;
                const bool useAddressPanels = vendor == DeviceVendor::Nvidia && params.beta == 0.0f && a->address && b->address;
                if (limits.maxComputeSharedMemorySize >= rowPanelBytes && (useTallRows || useAddressPanels))
                {
                    const uint32_t rowGroups = useTallRows ? tallGroups : groupsM / 2;
                    const uint32_t tailRows = params.m % panelRows;
                    // Address panels distribute the remainder across complete 128- and 136-row tiles.
                    // A longer last tile also benefits when the compressed grid saves a wave.
                    if (!useTallRows || (params.k >= 3072 && (useAddressPanels || (tailRows != 0 && tailRows <= 16))))
                    {
                        // Use a single K step when at least one eighth of the panels have 128 rows.
                        // Keep two steps on grids dominated by 136-row panels and when C is read.
                        const uint32_t extendedPanels = (params.m - rowGroups * 128) / 8;
                        uint32_t panelMode = GEMM_SHORT_PANEL_BETA;
                        if (params.beta == 0.0f)
                        {
                            panelMode = (rowGroups - extendedPanels) * 8 >= rowGroups ? GEMM_SHORT_PANEL_FULL : GEMM_SHORT_PANEL_TAIL;
                        }
                        if (a->address && b->address)
                        {
                            struct PanelParams
                            {
                                GemmParams gemm;
                                alignas(8) VkDeviceAddress inputA, inputB;
                            };
                            static_assert(sizeof(PanelParams) == 88);
                            const PanelParams panel{ params, a->address, b->address };
                            // Carry both input fragments across iterations on full panels with a 16 KiB B column stride multiple.
                            constexpr uint32_t strideAlignment = 16 * 1024 / sizeof(float);
                            if (!useTallRows && params.ldb % strideAlignment == 0) { panelMode = GEMM_SHORT_PANEL_PREFETCH; }
                            return dispatchBuffers(context, buffers, 3, gemmNnShortRowAddressSpirv, &panel, sizeof(panel), rowGroups, groupsN / 2, panelMode);
                        }
                        return dispatchBuffers(context, buffers, 3, gemmNnShortRowPanelSpirv, &params, sizeof(params), rowGroups, groupsN / 2, panelMode);
                    }
                    return dispatchBuffers(context, buffers, 3, gemmNnRowPanelSpirv, &params, sizeof(params), rowGroups, groupsN / 2, uint32_t(params.beta == 0.0f));
                }
                return dispatchBuffers(context, buffers, 3, gemmNnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            // Packing four B columns pays off on smaller grids.
            constexpr uint32_t vectorPanelMaxGroups = 448;
            if (groupsM >= 4 && uint64_t(groupsM) * groupsN <= vectorPanelMaxGroups)
            {
                return dispatchBuffers(context, buffers, 3, gemmNnVectorPanelSpirv,
                    &params, sizeof(params), groupsM, groupsN, params.beta == 0.0f ? GEMM_BETA_FIXED : GEMM_BETA_DEFAULT);
            }
            const auto* tile = gemmNnRegisterTileSpirv;
            // On AMD wide grids the K16 loads lose throughput at 2 KiB column strides.
            if (vendor == DeviceVendor::Amd && groupsM <= 6 && groupsN >= 96 && params.k >= 256 && params.k <= 768 && params.ldb == params.k)
            {
                tile = params.ldb % 512 == 0 ? gemmNnPlainSpirv : gemmNnK16Spirv;
            }
            return dispatchBuffers(context, buffers, 3, tile,
                &params, sizeof(params), groupsM, groupsN, uint32_t(params.beta == 0.0f));
        }
        if (params.transa == 1 && params.transb == 0 && limits.maxComputeSharedMemorySize >= sharedBytes)
        {
            // The larger register tile needs complete panels and enough work to fill the grid.
            // Keep the smaller TN tile for short reductions and grids with a costly partial wave.
            const uint64_t squareGroups = uint64_t(groupsM / 2) * (groupsN / 2);
            if ((groupsM | groupsN) % 2 == 0 && params.k >= 512 && ((squareGroups >= 256 && squareGroups <= 336) || (squareGroups >= 496 && squareGroups <= 672))
                && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
            {
                return dispatchBuffers(context, buffers, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            uint32_t tnMode = params.beta == 0 ? GEMM_TN_REGISTER_OVERWRITE : GEMM_TN_REGISTER_DEFAULT;
            if (params.m % 64 || params.n % 64) { tnMode = GEMM_TN_REGISTER_DIRECT; }
            return dispatchBuffers(context, buffers, 3, gemmTnRegisterTileSpirv,
                &params, sizeof(params), groupsM, groupsN, tnMode);
        }
        if (params.transa == 0 && params.transb == 1 && limits.maxComputeSharedMemorySize >= sharedBytes)
        {
            // Wider column panels reuse A while preserving the original K order.
            const uint64_t wideGroups = uint64_t(groupsM) * (groupsN / 2);
            if (groupsN % 2 == 0 && params.k >= 1024 && wideGroups >= 256 && wideGroups <= 336 && limits.maxComputeSharedMemorySize >= sharedBytes + sharedBytes / 2)
            {
                // The K8 prefetch path loses throughput on larger input working sets.
                if (groupsM % 2 == 0 && limits.maxComputeWorkGroupSize[0] >= 256 && (preferColumn || uint64_t(params.m) + params.n <= ntInputLimit / params.k))
                {
                    // Keep the smaller K8 panels for longer reductions and grids requiring another wave.
                    const uint32_t columnGroups = (params.n + ntPanelColumns - 1) / ntPanelColumns;
                    if ((preferColumn || (params.k <= 4608 && uint64_t(groupsM / 2) * columnGroups <= 170)) && columnGroups <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
                    {
                        return dispatchBuffers(context, buffers, 3, gemmNtColumnPanelSpirv, &params, sizeof(params), groupsM / 2, columnGroups, uint32_t(params.beta == 0.0f));
                    }
                    return dispatchBuffers(context, buffers, 3, gemmNtSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, params.beta == 0.0f ? GEMM_NT_SQUARE_BETA_WRITE : GEMM_NT_SQUARE_DIRECT_WRITE);
                }
                return dispatchBuffers(context, buffers, 3, gemmNtWidePanelSpirv, &params, sizeof(params), groupsM, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            return dispatchBuffers(context, buffers, 3, gemmNtRegisterTileSpirv,
                &params, sizeof(params), groupsM, groupsN, uint32_t(params.beta == 0.0f));
        }
    }
    return std::nullopt;
}
Result DefaultExecution::tryShortProducts()
{
    // Divide contiguous NT reductions into independent batches, then merge each output once.
    if (params.batches > 1 && params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.beta == 0
        && params.k >= 256 && params.k <= 4096 && params.k % 4 == 0 && params.m >= 32 && params.n >= 32
        && params.m <= 256 && params.n <= 256 && params.ldc == params.m && params.lda == params.m && params.ldb == params.n
        && params.strideA == params.m * params.k && params.strideB == params.n * params.k && params.strideC == params.m * params.n
        && limits.maxComputeWorkGroupSize[0] >= 256 && context->preserveFloat32)
    {
        const uint64_t elements = uint64_t(params.strideC) * params.batches;
        uint32_t parts = 2;
        while (parts < 32 && params.k % (parts * 2) == 0 && params.k / parts >= 128 && elements * parts < 2097152) { parts *= 2; }
        // A chunk below the split threshold cannot recursively allocate the same scratch buffer.
        const uint64_t bytes = elements * parts * sizeof(float);
        if (elements <= 262144 && bytes <= limits.maxStorageBufferRange && params.k / parts < 256)
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                auto chunk = params;
                chunk.k /= parts;
                chunk.strideA /= parts;
                chunk.strideB /= parts;
                chunk.batches *= parts;
                chunk.alpha = 1;
                chunk.cOffset = 0;
                auto error = gemmBuffers(context, a, b, scratch, chunk);
                if (error != vkdnnSuccess) { return error; }
                auto merge = params;
                merge.transa = GEMM_MERGE_COLUMN_SUM;
                merge.transb = parts;
                merge.m = params.strideC;
                merge.n = params.batches;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
            }
        }
    }
    const uint32_t skinnyColumns = params.k % 32 == 0 && params.k >= 128 && params.batches > 1 ? 8 : 32;
    const uint64_t wideTileGroups = uint64_t((params.m + 31u) / 32u) * (params.n / 32u) * params.batches;
    // The 32x32 tile reuses inputs across more columns, but needs enough workgroups to fill the device.
    const bool preferWideBatchTile = skinnyColumns == 8 && wideTileGroups >= 512
        && properties.limits.maxComputeSharedMemorySize >= 8320;
    if (!(params.batches > 1 && params.n > 256) && !preferWideBatchTile && params.alpha != 0 && params.transa == 0 && params.transb <= 1 && params.m >= 32 && params.m <= 64 && params.n >= 128 && params.n % 32 == 0 && params.k >= 32 && ((params.m | params.aOffset | params.cOffset | params.lda | params.ldc | params.strideA | params.strideC) & 1) == 0 && uint64_t(params.n / skinnyColumns) * std::max(1u, params.batches) <= properties.limits.maxComputeWorkGroupCount[1])
    {
        static constexpr uint32_t code32[] =
#include "gemm_skinny_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_skinny_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.m + 15) / 16, params.n / skinnyColumns * std::max(1u, params.batches));
    }
    constexpr uint32_t narrowSplits = 32, narrowColumns = 16;
    const uint64_t outputElements = uint64_t(params.m) * params.n;
    const uint32_t columnTiles = params.n / 4 + uint32_t(params.n % 4 != 0);
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 0 && params.transb == 0 && params.n <= narrowColumns && params.k >= 512 && params.m % 32 == 0 && ((params.aOffset | params.lda) & 3) == 0
        && outputElements <= partialCapacity / (narrowSplits * sizeof(float)) && partialCapacity <= properties.limits.maxStorageBufferRange
        && params.m / 32 <= properties.limits.maxComputeWorkGroupCount[0] && columnTiles * narrowSplits <= properties.limits.maxComputeWorkGroupCount[1]
        && (outputElements + 255) / 256 <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_narrow_output_nn_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_narrow_output_nn_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        if (!context->gemmPartial)
        {
            auto status = allocateMemory(context, &context->gemmPartial, partialCapacity);
            if (status != vkdnnSuccess) { return status; }
        }
        vkdnnMemory_t buffers[] = { a, b, context->gemmPartial };
        auto status = dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), params.m / 32, columnTiles * narrowSplits, params.n);
        if (status != vkdnnSuccess) { return status; }
        auto merge = params;
        merge.transa = GEMM_MERGE_THIRTY_TWO_PLANES;
        vkdnnMemory_t out[] = { context->gemmPartial, c };
        return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((outputElements + 255) / 256), 1);
    }
    const uint32_t tnGroups = params.k / 4 <= 32 ? params.m / 2 + params.m % 2 : params.m;
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 1 && params.transb == 0 && params.n <= 8 && params.k >= 64 && ((params.aOffset | params.bOffset | params.k | params.lda | params.ldb) & 3) == 0 && tnGroups <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_narrow_output_tn_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_narrow_output_tn_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), tnGroups, 1, params.n);
    }
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 0 && params.transb == 1 && params.k > 0 && params.k <= 16 && params.m >= 64 && params.n >= 64 && ((params.aOffset | params.cOffset | params.m | params.n | params.lda | params.ldc) & 3) == 0 && params.n / 4 <= properties.limits.maxComputeWorkGroupCount[1] && (params.m / 4 + 63) / 64 <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_short_reduction_nt_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_short_reduction_nt_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.m / 4 + 63) / 64, params.n / 4, params.k);
    }
    return std::nullopt;
}
vkdnnError_t DefaultExecution::fallback()
{
    const auto& original = params;
    auto run = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
    {
        const bool split = plan.algorithm == GemmAlgorithm::SplitFour;
        auto params = original;
        params.cOffset = uint32_t(offset);
        vkdnnMemory_t c = out;
        vkdnnMemory_t buffers[] = { a, b, c };
        const bool splitNn = params.transa == 0;
        if (split)
        {
            // Bounded shape gate permits one fixed-capacity allocation, never resize/free in flight.
            if (partialCapacity > properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (!context->gemmPartial)
            {
                auto status = allocateMemory(context, &context->gemmPartial, partialCapacity);
                if (status != vkdnnSuccess) { return status; }
            }
            // The existing dispatch barriers serialize partial writes, merge reads and the next reuse.
            vkdnnMemory_t partialBuffers[] = { a, b, context->gemmPartial };
            const auto* splitShader = splitNn ? gemmSplitNnSpirv : gemmSplitSpirv;
            auto status = dispatchBuffers(context, partialBuffers, 3, splitShader,
                &params, sizeof(params), (params.m + 31u) / 32u, 4 * ((params.n + 31u) / 32u));
            if (status != vkdnnSuccess) { return status; }
            vkdnnMemory_t finalBuffers[] = { context->gemmPartial, c };
            auto merge = params;
            merge.transa = GEMM_MERGE_FOUR_PLANES;
            return dispatchBuffers(context, finalBuffers, 2, gemmMergeSpirv,
                &merge, sizeof(merge), (params.m * params.n + 255u) / 256u, 1);
        }
        if (params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.k > 0 && params.k <= 8 && params.m >= 64 && params.n >= 64)
        {
            params.transa = GEMM_OP_SHORT_DEPTH;
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 63u) / 64u, (params.n + 15u) / 16u);
        }
        if (params.transa <= 1 && params.transb <= 1 && params.m <= 16 && params.k >= 128)
        {
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 3u) / 4u, params.n);
        }
        if (params.transa <= 1 && params.transb <= 1 && params.m >= 128 && params.n >= 32 && params.k >= 32)
        {
            if (params.transa == 1 && params.transb == 0 && properties.limits.maxComputeSharedMemorySize >= 8320)
            {
                return dispatchBuffers(context, buffers, 3, gemmTnSpirv, &params, sizeof(params), (params.m + 31u) / 32u, (params.n + 31u) / 32u);
            }
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 31u) / 32u, (params.n + 31u) / 32u);
        }
        return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 15u) / 16u, (params.n + 15u) / 16u);
    };
    // Four partial planes must fit the bounded scratch allocation. Both kernels mask tile tails.
    if (params.alpha != 0 && params.m && params.n && params.transa <= 1 && params.transb == 0 && params.k >= 4 && params.k <= UINT32_MAX / 4 && uint64_t(params.m) * params.n <= 1024 * 64 && properties.limits.maxComputeSharedMemorySize >= 8320 && properties.limits.maxStorageBufferRange >= 1024 * 1024 && 4 * ((params.n + 31) / 32) <= properties.limits.maxComputeWorkGroupCount[1])
    {
        size_t bytes = (size_t(params.n - 1) * params.ldc + params.m) * sizeof(float);
        GemmCandidates routes;
        routes.add(GemmAlgorithm::Direct);
        routes.add(GemmAlgorithm::SplitFour, 4);
        return measuredGemm(context, { MEASURED_GEMM_GENERAL, params.m, params.n, params.k, params.transa, params.lda, params.ldb, params.ldc, uint32_t(params.beta != 0), uint32_t(context->asynchronous) }, c, params.cOffset, bytes, params.beta != 0, routes, run, 32, 2);
    }
    return run({ GemmAlgorithm::Direct }, c, params.cOffset);
}
}    //namespace vkdnn::gemm
vkdnnError_t vkdnn::gemmDefault(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    return vkdnn::gemm::DefaultExecution{ context, a, b, c, params }.execute();
}
