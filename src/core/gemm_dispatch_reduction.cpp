#include "convolution_dispatch.h"
#include "gemm_dispatch.h"
#include "route_measurement.h"
using namespace vkdnn;
#include "gemm_default.h"
namespace vkdnn::gemm
{
Result DefaultExecution::tryReduction()
{
    // Long narrow products need independent reduction ranges, including scalar output tails.
    const uint32_t thinAxis = std::min(params.m, params.n);
    const uint64_t outputCount = uint64_t(params.m) * params.n;
    const uint32_t splitBatches = std::max(params.batches, 1u);
    const bool narrowTail = thinAxis <= 128 && ((params.m | params.n) & 3u) != 0;
    const bool singleReduction = splitBatches == 1 && (narrowTail || (params.transa && thinAxis <= 128)) && params.k >= 2048;
    const bool batchedReduction = splitBatches > 1 && compactSplitReduction(params) && params.strideC == outputCount;
    const bool vectorReduction = params.m == 4 && !params.transa && params.transb && params.lda == 4 && ((params.aOffset | params.strideA) & 3u) == 0
        && params.k >= 512 && params.n >= 64 && (splitBatches == 1 || params.strideC == outputCount);
    // Keep compact batched reductions parallel when the output has too few tiles.
    const auto reductionVendor = vendor;
    const bool amdBatchReduction = reductionVendor == DeviceVendor::Amd && splitBatches > 1 && (batchedReduction || vectorReduction);
    if ((reductionVendor == DeviceVendor::Nvidia || amdBatchReduction) && context->preserveFloat32 && params.alpha == 1 && params.beta == 0
        && params.transa + params.transb <= 1 && params.ldc == params.m && params.k <= 16384
        && outputCount <= 131072 && (vectorReduction || (thinAxis >= 16 && (singleReduction || batchedReduction)))
        && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float)
        && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
    {
        const auto status = splitNarrowGemm(context, a, b, c, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (vendor == DeviceVendor::Nvidia)
    {
        if (auto result = tryNvidiaThinReduction(context, a, b, c, params, thinAxis, outputCount)) { return *result; }
    }
    // Small weight gradients leave too few output tiles for long reductions.
    // Split K into independent partial matrices before applying alpha and beta.
    if (params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.k >= 4096 && params.k <= 65536 && params.lda == params.m && params.ldb == params.n
        && params.m >= 32 && params.n >= 32 && (params.m | params.n) % 32 == 0 && uint64_t(params.m) * params.n <= 163840
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 8320 && context->preserveFloat32)
    {
        const size_t elements = size_t(params.m) * params.n;
        const size_t bytes = elements * 32 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                vkdnnMemory_t inputs[] = { a, b, scratch };
                auto status = dispatchBuffers(context, inputs, 3, gemmSplitNnSpirv, &params, sizeof(params), params.m / 32, params.n, GEMM_SPLIT_NN_WIDE);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_THIRTY_TWO_PLANES;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t(elements / 256), 1);
            }
        }
    }
    // Small output grids need independent K ranges to occupy the device.
    const bool smallOutput = params.batches <= 1 && params.transa <= 1 && params.transb == 0 && params.alpha != 0
        && params.m >= 4 && params.n >= 4 && params.m <= 256 && params.n <= 256 && uint64_t(params.m) * params.n <= 16384
        && params.k >= 2048 && params.k <= 131072 && limits.maxComputeWorkGroupInvocations >= 256
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupSize[1] >= 8
        && limits.maxComputeSharedMemorySize >= (32 * 17 + 16 * 32) * sizeof(float) && context->preserveFloat32;
    const uint32_t minDepth = !params.transa && uint64_t(params.m) * params.n >= 4096 ? 6144 : 12288;
    // A K32 panel amortizes the merge on wider outputs even at medium reduction depths.
    const bool vectorA = !params.transa && ((params.m | params.lda | params.aOffset) & 3u) == 0;
    const auto reduction = smallOutput && vendor == DeviceVendor::Nvidia ? classifyNvidiaReduction(limits, params, vectorA) : NvidiaReductionPlan{};
    const bool panel = reduction.panel;
    const bool rectangular = panel || (smallOutput && params.k >= minDepth && params.m >= 32 && params.n >= (params.transa ? 24u : 16u) && limits.maxComputeSharedMemorySize >= 16 * (17 + 9) * 4 * sizeof(float));
    // Dense row-major linear layers with an unaligned leading dimension.
    if (params.batches <= 1 && params.alpha == 1 && params.beta == 0 && params.ldc == params.m && params.lda == (params.transa ? params.k : params.m) && params.ldb == (params.transb ? params.n : params.k) && context->preserveFloat32 && limits.maxComputeWorkGroupSize[0] >= 128 && params.n >= 32 && params.n <= 512 && std::max({ params.aOffset, params.bOffset, params.cOffset }) <= UINT32_MAX - 65536 * 512 && a->size <= limits.maxStorageBufferRange && b->size <= limits.maxStorageBufferRange && c->size <= limits.maxStorageBufferRange)
    {
        ConvolutionParams p{};
        p.n = 1;
        p.alpha = 1;
        p.h = 1;
        p.cOffset = params.cOffset;
        if (!params.transa && params.transb && params.m >= 4096 && params.m <= 65536 && params.m % 4 != 0 && params.k >= 64 && params.k <= 512 && params.k % 32 == 0 && params.n % 4 == 0 && params.bOffset % 4 == 0 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 32 * 49 * 16)
        {
            static constexpr uint32_t weights32[] =
#include "linear_weight_spv.inc"
                ;
            static constexpr uint32_t weights64[] =
#include "linear_weight_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary weights[] = { weights32, weights64 };
            p.w = params.m;
            p.c = params.n;
            p.k = params.k;
            p.aOffset = params.bOffset;
            p.bOffset = params.aOffset;
            vkdnnMemory_t io[] = { b, a, c };
            return dispatchBuffers(context, io, 3, weights, &p, sizeof(p), (params.m + 63) / 64, (params.n + 127) / 128);
        }
        // A third row tile often adds more padding than reuse for dense TN.
        if ((!rectangular || params.m > 128) && params.transa && !params.transb && (params.k % 4 != 0 || uint64_t(params.m) * params.n <= 16384) && params.k >= 4096 && params.k <= 65536 && params.m >= 64 && params.m <= 512 && limits.maxComputeSharedMemorySize >= 16896)
        {
            const auto& code = convolutionScalarSpirv;
            p.w = params.k;
            p.c = params.m;
            p.k = params.n;
            p.groups = 48;
            p.count = params.m * params.n;
            p.aOffset = params.aOffset;
            p.bOffset = params.bOffset;
            const size_t bytes = size_t(p.count) * p.groups * sizeof(float);
            auto& scratch = context->convolutionPartial;
            if (bytes <= limits.maxStorageBufferRange)
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { a, b, scratch };
                    auto status = dispatchBuffers(context, io, 3, code, &p, sizeof(p), (params.m + 63) / 64, ((params.n + 63) / 64) * p.groups, POINT_VARIANT_SPLIT_DW);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    p.mode = p.groups;
                    vkdnnMemory_t merged[] = { scratch, scratch, c };
                    return dispatchBuffers(context, merged, 3, convolutionPatchPanelSpirv, &p, sizeof(p), (p.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
                }
            }
        }
    }
    if (smallOutput)
    {
        const bool compact = panel && (params.m - 1) % 64 < 32;
        const uint32_t rowTile = compact ? 32 : 64;
        const uint32_t rows = rectangular ? (params.m + rowTile - 1) / rowTile : (params.m + 15) / 16;
        const uint32_t cols = rectangular ? (params.n + 31) / 32 : (params.n + 15) / 16;
        // Keep enough independent tiles for long reductions without excessive scratch traffic.
        // Base the default split count on the original 64-row grid.
        const uint32_t blocks = (compact ? (params.m + 63) / 64 : rows) * cols;
        const uint32_t depth = rectangular || blocks >= 16 ? 128 : 96;
        // Bound the length of each partial sum even when many output tiles share the grid.
        const uint32_t maxDepth = panel && !compact ? 1024 : 896;
        const uint32_t budget = rectangular ? std::max(656u / blocks, (params.k + maxDepth - 1) / maxDepth) : std::max(16u, 2048u / blocks);
        uint32_t parts = std::min({ 256u, (params.k + depth - 1) / depth, budget });
        if (panel && params.k < 12288)
        {
            // Use whole K32 steps to avoid a padded half step in every other partition.
            const uint32_t slabs = (params.k + 31) / 32;
            uint32_t perPart = 4;
            // Keep a single row of wide panels within two waves of workgroups.
            if (rows == 1 && cols >= 5 && slabs >= 272 && cols * ((slabs + 4) / 5) <= 336) { perPart = 5; }
            else if (rows == 1 && cols >= 4 && !compact && slabs >= 192 && slabs < 208) { perPart = 5; }
            else if (rows == 1 && cols == 3 && slabs >= 272) { perPart = 6; }
            else if ((params.m * params.n < 4096 && slabs < 160) || slabs <= 96 || (cols <= 2 && params.k % 64 != 0 && (!params.transa || slabs >= 160))) { perPart = 3; }
            else if (slabs < 192 && cols > 2 && params.m <= 128) { perPart = 5; }
            else if ((slabs >= 272 && rows > 1) || (compact && cols >= 4 && (slabs >= 224 || rows == 1))) { perPart = 6; }
            parts = (slabs + perPart - 1) / perPart;
        }
        else if (panel && cols >= 4 && ((compact && rows >= 3 && (params.transa == 0 || params.k <= 65536)) || (params.transa == 0 && params.k > 65536 && rows >= 2)))
        {
            // Compact panels have half as many lanes, so allow more independent groups.
            parts = std::min({ 256u, (params.k + 95) / 96, std::max(1312u / (rows * cols), (params.k + 895) / 896) });
        }
        // Reuse A across the full output width when a 32-row grid avoids a mostly empty tile.
        // The wide panel keeps the same 4 by 4 register tile and K16 split boundaries.
        const bool wide = reduction.wide;
        // A tall panel reuses B across both halves of a dense row tile.
        // Three 48- or 56-column tiles avoid a nearly empty third 64-column tile.
        const bool narrowColumns = vectorA && params.n > 128 && params.n <= 168;
        uint32_t tileColumns = 64;
        if (narrowColumns) { tileColumns = params.n <= 144 ? 48 : 56; }
        // With a single column tile, amortize twice as many merge inputs over a longer K.
        const bool singleColumnTile = !params.transa && params.n > 48 && params.n <= 64;
        const bool tall = panel && params.m > 96 && params.m <= 128 && (singleColumnTile || (params.n > 96 && params.n <= 128) || narrowColumns)
            && params.k >= (singleColumnTile ? 49152u : 20480u)
            && limits.maxComputeSharedMemorySize >= 32 * (33 + tileColumns / 4 + 1) * 4 * sizeof(float);
        uint32_t gridX = rows, gridY = cols;
        if (tall)
        {
            gridX = 1;
            gridY = (params.n + tileColumns - 1) / tileColumns;
        }
        else if (wide)
        {
            gridX = (params.m + 31) / 32;
            gridY = 1;
        }
        if (wide || tall) { parts = std::min((params.k + 95) / 96, 336u / (gridX * gridY)); }
        // Panel producers write four consecutive rows at once, including a padded tail.
        // Only the scratch leading dimension changes. The final merge uses the caller's ldc.
        const uint32_t pitch = (panel || wide) ? (params.m + 3) / 4 * 4 : params.m;
        const uint32_t elements = pitch * params.n;
        const size_t bytes = size_t(elements) * parts * sizeof(float);
        if ((elements + 31) / 32 <= limits.maxComputeWorkGroupCount[0] && gridX <= limits.maxComputeWorkGroupCount[0] && gridY * parts <= limits.maxComputeWorkGroupCount[1] && bytes <= limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                vkdnnMemory_t inputs[] = { a, b, scratch };
                const auto* code = rectangular ? gemmSplitRectSpirv : gemmSplitSmallSpirv;
                if (tall)
                {
                    if (narrowColumns) { code = tileColumns == 48 ? gemmSplitTallVectorSpirv : gemmSplitTallTailSpirv; }
                    else
                    {
                        code = params.transa ? gemmSplitTallTnSpirv : gemmSplitTallSpirv;
                    }
                }
                else if (wide) { code = gemmSplitWideSpirv; }
                else if (panel && vectorA) { code = compact ? gemmVectorCompactSpirv : gemmVectorPanelSpirv; }
                else if (panel) { code = compact ? gemmSplitCompactSpirv : gemmSplitPanelSpirv; }
                auto split = params;
                split.ldc = pitch;
                auto status = dispatchBuffers(context, inputs, 3, code, &split, sizeof(split), gridX, gridY * parts, params.transa);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.lda = pitch;
                merge.transa = GEMM_MERGE_PITCHED_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 31) / 32, 1);
            }
        }
    }
    if (params.batches <= 1 && params.beta == 0 && params.alpha != 0 && params.m % 64 == 0 && params.m >= 512 && params.n >= 128 && params.k >= 512 && params.transa == 1 && params.transb == 0 && params.k % 32 == 0 && params.n % 64 != 0 && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3) == 0 && limits.maxComputeSharedMemorySize >= 16896 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32 && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 64 < limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &params, sizeof(params), params.m / 64, (params.n - 1) / 64 + 1, GEMM_TN_REGISTER_DIRECT);
    }
    if (params.batches <= 1 && params.k <= UINT32_MAX - 32 && params.beta == 0 && params.m % 64 == 0 && params.m >= 512 && params.n % 64 == 0 && params.n >= 512 && params.k >= 512 && params.transa == 0 && params.transb == 1 && params.k % 32 != 0 && params.alpha != 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1] && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3) == 0 && context->preserveFloat32)
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (params.m % 128 == 0 && params.ldc == params.m && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
        {
            const bool full = params.n % 128 == 0;
            const bool compact = params.n % 96 == 0;
            if (full || compact)
            {
                static constexpr uint32_t prefetch32[] =
#include "gemm_nt_prefetch_spv.inc"
                    ;
                static constexpr uint32_t prefetch64[] =
#include "gemm_nt_prefetch_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary prefetch[] = { prefetch32, prefetch64 };
                GemmCandidates routes;
                routes.add(GemmAlgorithm::RegisterTile);
                if (full) { routes.add(GemmAlgorithm::Prefetch, 0, 128); }
                if (compact) { routes.add(GemmAlgorithm::Prefetch, 0, 96); }
                auto runPanel = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
                {
                    auto p = params;
                    p.cOffset = uint32_t(offset);
                    vkdnnMemory_t dst[] = { a, b, out };
                    if (plan.algorithm == GemmAlgorithm::RegisterTile)
                    {
                        return dispatchBuffers(context, dst, 3, gemmNtRegisterTileSpirv, &p, sizeof(p), p.m / 64, p.n / 64, GEMM_NT_REGISTER_DEPTH_TAIL);
                    }
                    const uint32_t columns = plan.columns;
                    return dispatchBuffers(context, dst, 3, prefetch, &p, sizeof(p), p.m / 128, p.n / columns, columns);
                };
                const uint32_t variantMask = uint32_t(full) | (uint32_t(compact) << 1);
                return measuredGemm(context, { MEASURED_GEMM_BATCH_PANEL, params.m, params.n, params.k, params.lda, params.ldb, uint32_t(context->asynchronous), variantMask }, c, params.cOffset, size_t(params.m) * params.n * sizeof(float), false, routes, runPanel, 16, 2);
            }
        }
        return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), params.m / 64, params.n / 64, GEMM_NT_REGISTER_DEPTH_TAIL);
    }
    return std::nullopt;
}
}    //namespace vkdnn::gemm
