#include "gemm_dispatch.h"
using namespace vkdnn;
vkdnnError_t tryNvidiaSpecialGemmRoutes(
    ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c,
    const GemmParams& params, const GemmRoutePolicy& policy)
{
    const auto& limits = context->properties.limits;
    if (context->preserveFloat32 && a != c && b != c)
    {
        const auto plan = selectNvidiaPanel(limits, params);
        if (plan.panel == NvidiaPanel::Tall)
        {
            auto direct = params;
            direct.strideA = params.k;
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, ntDoubleBuffer, &direct, sizeof(direct), params.m / 256, params.n / 128, params.transb ? GEMM_PANEL_TRANSPOSE_B : GEMM_PANEL_NORMAL);
        }
        if (plan.panel == NvidiaPanel::TnSquare)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, params.n / 128, GEMM_TN_SQUARE_OVERWRITE);
        }
        if (plan.panel == NvidiaPanel::NtSquare)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmNtSquarePanelSpirv, &params, sizeof(params), params.m / 128, params.n / 128, GEMM_NT_SQUARE_WIDE_WRITE);
        }
        const auto slices = plan.slices;
        const bool wideNT = plan.panel == NvidiaPanel::WideSplit;
        if (slices && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            const uint32_t count = params.m * params.n;
            const size_t bytes = size_t(count) * slices * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && (count + 255) / 256 <= limits.maxComputeWorkGroupCount[0] && reservePartial(context, bytes, PartialPolicy::KeepExisting) == vkdnnSuccess)
            {
                ConvolutionParams stage{};
                stage.w = params.m;
                stage.k = params.n;
                stage.c = params.k;
                stage.groups = slices;
                stage.aOffset = params.aOffset;
                stage.bOffset = params.bOffset;
                uint32_t depth = ((params.k - 1) / (32 * slices) + 1) * 32;
                constexpr uint32_t disableBias = 1u << 31, splitDepth = 1u << 29;
                uint32_t mode = disableBias | splitDepth | (depth << 8) | 128u;
                vkdnnMemory_t io[] = { a, b, context->convolutionPartial, a };
                vkdnnError_t status;
                if (wideNT)
                {
                    auto g = params;
                    g.strideA = g.k;
                    g.k = depth;
                    status = dispatchBuffers(context, io, 3, ntDoubleBuffer, &g, sizeof(g), params.m / 256, params.n / 128 * slices, params.transb ? GEMM_PANEL_TRANSPOSE_B : GEMM_PANEL_NORMAL);
                }
                else
                {
                    status = dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), params.m / 128, ((params.n + 127) / 128) * slices, mode, nullptr, params.k == slices * depth ? 0 : params.k, params.transb ? params.n : 0);
                }
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = slices;
                vkdnnMemory_t out[] = { io[2], c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (count + 255) / 256, 1, slices <= 4 ? slices : 0);
            }
        }
    }
    return tryVendorPanelGemmRoutes(context, a, b, c, params, policy);
}

std::optional<vkdnnError_t> tryNvidiaPackedGemm(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    if (context->preserveFloat32 && params.alpha == 1 && params.beta == 0 && !params.transa && params.transb && a != c && b != c
        && params.lda == params.m && params.ldb == params.n && params.ldc == params.m && (params.m | params.n) % 128 == 0
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 32768
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        const uint64_t panels = uint64_t(params.m / 128) * (params.n / 128);
        // Consecutive NT batches have the same layout as disjoint K slices.
        const bool packedBatch = params.m / 128 <= limits.maxComputeWorkGroupCount[0] && params.batches > 1 && params.k >= 256 && params.k <= 1024 && params.k % 32 == 0 && panels * params.batches >= 256 && params.strideA == uint64_t(params.m) * params.k && params.strideB == uint64_t(params.n) * params.k && params.strideC == uint64_t(params.m) * params.n && uint64_t(params.n / 128) * params.batches <= limits.maxComputeWorkGroupCount[1];
        const bool single = params.batches <= 1 && panels >= 144 && panels <= 168 && params.k >= 2048 && params.k < 4096 && params.k % 32 == 0;
        if (packedBatch || single)
        {
            ConvolutionParams stage{};
            stage.w = params.m;
            stage.k = params.n;
            stage.c = params.k;
            stage.aOffset = params.aOffset;
            stage.bOffset = params.bOffset;
            stage.cOffset = params.cOffset;
            vkdnnMemory_t io[] = { a, b, c, a };
            constexpr uint32_t disableBias = 1u << 31;
            stage.groups = std::max(params.batches, 1u);
            constexpr uint32_t splitDepth = 1u << 29;
            const uint32_t mode = disableBias | (params.k << 8) | 128u;
            return dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), params.m / 128, params.n / 128 * stage.groups, packedBatch ? mode | splitDepth : mode, nullptr, 0, params.n);
        }
    }
    return std::nullopt;
}

namespace vkdnn
{
std::optional<vkdnnError_t> tryNvidiaDefaultPanels(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint32_t groupsM, uint32_t groupsN, bool preferColumn)
{
    const auto& limits = context->properties.limits;
    constexpr uint32_t outputTile = 64, reductionTile = 32;
    constexpr uint32_t sharedBytes = 2 * outputTile * reductionTile * sizeof(float);
    constexpr uint32_t nnSharedBytes = sharedBytes + 4 * reductionTile * sizeof(float);
    const uint64_t tiles = uint64_t(groupsM) * groupsN;
    // A four-plane split assigns two whole panels per group in the third
    // plane and eight in the last. Keep it within two waves on this grid.
    const uint64_t splitTiles = tiles / 4;
    const uint64_t splitGroups = 2 * splitTiles + (splitTiles + 1) / 2 + (splitTiles + 7) / 8;
    const uint32_t partitions = splitGroups <= 2 * 170 ? 4 : 5;
    if (preferColumn && splitTiles * 5 <= 4 * 170 && params.k >= 3584 && params.k <= 4608
        && params.batches <= 1 && !params.transa && params.transb == 1 && params.alpha == 1 && params.beta == 0
        && params.lda == params.m && params.ldb == params.n && params.ldc == params.m
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && context->preserveFloat32
        && limits.maxComputeSharedMemorySize >= 48 * 1024 && limits.maxComputeWorkGroupSize[0] >= 256
        && limits.maxComputeWorkGroupInvocations >= 256)
    {
        const uint32_t elements = params.m * params.n;
        const size_t bytes = size_t(elements) * partitions * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && elements / 1024 <= limits.maxComputeWorkGroupCount[0]
            && groupsN / 2 * partitions <= limits.maxComputeWorkGroupCount[1])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                static constexpr uint32_t merge32[] =
#include "gemm_nt_column_merge_spv.inc"
                    ;
                static constexpr uint32_t merge64[] =
#include "gemm_nt_column_merge_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary merge[] = { merge32, merge64 };
                static constexpr uint32_t split32[] =
#include "gemm_nt_split_panel_spv.inc"
                    ;
                static constexpr uint32_t split64[] =
#include "gemm_nt_split_panel_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary split[] = { split32, split64 };
                vkdnnMemory_t io[] = { a, b, scratch };
                static constexpr uint32_t tall32[] =
#include "gemm_nt_split_tall_spv.inc"
                    ;
                static constexpr uint32_t tall64[] =
#include "gemm_nt_split_tall_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary tallSplit[] = { tall32, tall64 };
                // The tall path schedules groups of eight 256x128 tiles.
                // Only the second half of the columns needs a fourth partial plane.
                const bool tall = partitions == 4 && groupsM % 4 == 0 && groupsN % 4 == 0 && splitTiles % 16 == 0;
                auto status = dispatchBuffers(context, io, 3, tall ? tallSplit : split, &params, sizeof(params), groupsM / (tall ? 4 : 2), groupsN / 2 * partitions, partitions);
                if (status != vkdnnSuccess) { return status; }
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, merge, &params, sizeof(params), elements / 1024, 1, tall ? 3u : partitions);
            }
        }
    }
    // For one wave of 128 by 128 panels, skip the bias load and the split reduction.
    // A compact NN matrix can share the bias-free prefetch kernel even when
    // the feature pitch ends between K32 slabs. NT reads adjacent output columns directly from each reduction row.
    const bool alignedPanel = params.k % 32 == 0 && params.k <= 8192 && params.n % 64 == 0
        && params.bOffset % 4 == 0 && tiles >= 512 && tiles <= 672;
    const bool partialPanel = params.k % 32 != 0 && params.k <= 8192 && params.n >= 512
        && uint64_t(params.m / 128) * ((params.n - 1) / 128 + 1) >= 128;
    // Keep the split NT path when full panels cannot fill a wave.
    const bool alignedTranspose = params.n % 128 == 0 && params.bOffset % 4 == 0 && params.k >= 4096
        && uint64_t(params.m / 128) * (params.n / 128) >= 170;
    const bool transposePanel = params.transb && params.ldb == params.n && (params.n % 4 != 0 || alignedTranspose)
        && params.k % 32 == 0 && params.k <= 8192 && params.n >= 512 && uint64_t(params.m) * params.n >= 128 * 128 * 128;
    // TN has a compact K-major left operand and a scalar output pitch.
    const bool transposeLeft = params.transa && !params.transb && params.lda == params.k && params.ldb == params.k
        && params.k % 32 == 0 && params.k <= 8192 && params.m % 4 != 0 && params.m >= 512 && params.n >= 512
        && uint64_t(params.m) * params.n >= 128 * 128 * 128 && ((params.aOffset | params.bOffset) & 3u) == 0;
    const bool packedRows = !params.transa && params.lda == params.m && params.m % 128 == 0
        && ((params.aOffset | params.cOffset) & 3u) == 0
        && (transposePanel || (!params.transb && params.ldb == params.k && (alignedPanel || partialPanel)));
    if (params.batches <= 1
        && params.beta == 0 && params.alpha == 1 && context->preserveFloat32 && params.k >= 512
        && (packedRows || transposeLeft) && params.ldc == params.m
        && params.n >= 256 && (params.m - 1) / 128 < limits.maxComputeWorkGroupCount[0]
        && (params.n - 1) / 128 < limits.maxComputeWorkGroupCount[1] && limits.maxComputeSharedMemorySize >= 32768
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        ConvolutionParams stage{};
        stage.w = params.m;
        stage.k = params.n;
        stage.c = params.k;
        stage.aOffset = params.aOffset;
        stage.bOffset = params.bOffset;
        stage.cOffset = params.cOffset;
        vkdnnMemory_t inputs[] = { a, b, c, a };
        constexpr uint32_t disableBias = 1u << 31;
        uint32_t pitch = transposePanel ? params.n : 0;
        if (transposeLeft) { pitch = 0u - params.m; }
        const uint64_t panelCount = uint64_t(params.m / 128) * (params.n / 128);
        if (transposePanel && alignedTranspose && panelCount >= 192 && panelCount <= 448 && params.k % 64 == 0
            && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            const uint32_t slices = panelCount > 256 ? 2 : 5;
            const uint32_t depth = ((params.k - 1) / (32 * slices) + 1) * 32;
            const size_t bytes = size_t(params.m) * params.n * sizeof(float) * slices;
            if (bytes <= limits.maxStorageBufferRange && params.n / 128 * slices <= limits.maxComputeWorkGroupCount[1]
                && params.m * params.n / 256 <= limits.maxComputeWorkGroupCount[0]
                && reservePartial(context, bytes, PartialPolicy::KeepExisting) == vkdnnSuccess)
            {
                stage.groups = slices;
                stage.cOffset = 0;
                inputs[2] = context->convolutionPartial;
                constexpr uint32_t splitDepth = 1u << 29;
                auto result = dispatchBuffers(context, inputs, 4, linearPanelCode, &stage, sizeof(stage), params.m / 128, params.n / 128 * slices,
                    disableBias | splitDepth | (depth << 8) | 128u, nullptr, params.k, pitch);
                if (result != vkdnnSuccess) { return result; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = slices;
                vkdnnMemory_t outputs[] = { inputs[2], c };
                return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), params.m * params.n / 256, 1);
            }
        }
        return dispatchBuffers(context, inputs, 4, linearPanelCode, &stage, sizeof(stage), (params.m - 1) / 128 + 1, (params.n - 1) / 128 + 1,
            disableBias | (params.k << 8) | 128u, nullptr, partialPanel ? params.k : 0, pitch);
    }
    // Choose the register footprint by grid occupancy for full FP32 NN blocks.
    if (params.batches <= 1 && !params.transa && !params.transb && params.alpha != 0 && params.beta == 0
        && (params.m | params.n) % 64 == 0 && params.k % 16 == 0 && params.k >= 128 && params.k <= 2048 && tiles >= 256 && tiles <= 736
        && groupsM >= 2 && groupsN >= 4 && params.lda == params.m && params.ldb == params.k && params.ldc == params.m
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= nnSharedBytes
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32
        && (params.k % 32 != 0 || groupsM <= 3 || tiles >= 512))
    {
        vkdnnMemory_t io[] = { a, b, c };
        const bool reuse = (tiles >= 512 && tiles <= 672) || (tiles < 336 && params.k >= 1536 && params.alpha == 1);
        const auto* code = reuse ? gemmNnReuseSpirv : gemmNnPackedSpirv;
        // Split enough K ranges to occupy another wave on medium grids.
        uint32_t parts = 1;
        if (params.alpha == 1 && params.k >= 960)
        {
            if ((tiles >= 432 && tiles <= 464) || (tiles >= 512 && tiles <= 672)) { parts = 3; }
            else if ((tiles >= 336 && tiles <= 416) || (reuse && tiles < 336)) { parts = 2; }
        }
        if (parts > 1 && groupsN <= limits.maxComputeWorkGroupCount[1] / parts
            && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            const uint32_t count = params.m * params.n;
            const size_t bytes = size_t(count) * parts * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && count / 512 <= limits.maxComputeWorkGroupCount[0])
            {
                if (auto status = reservePartial(context, bytes, PartialPolicy::AllowEmpty); status != vkdnnSuccess) { return status; }
                if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
                {
                    auto g = params;
                    g.batches = parts;
                    vkdnnMemory_t inputs[] = { a, b, scratch };
                    auto status = dispatchBuffers(context, inputs, 3, code, &g, sizeof(g), groupsM, groupsN * parts, 1);
                    if (status != vkdnnSuccess) { return status; }
                    ConvolutionParams merge{};
                    merge.w = params.m;
                    merge.k = params.n;
                    merge.cOffset = params.cOffset;
                    merge.groups = parts;
                    vkdnnMemory_t out[] = { scratch, scratch, c, c };
                    return dispatchBuffers(context, out, 4, linearVector, &merge, sizeof(merge), count / 512, 1, LINEAR_VECTOR_KIND_REDUCE_WIDE);
                }
            }
        }
        if (reuse) { return dispatchBuffers(context, io, 3, gemmNnDirectSpirv, &params, sizeof(params), groupsM, groupsN, GEMM_NN_BLOCK_SPLIT_ENABLED); }
        if (groupsM <= 3 && params.k % 32 == 0) { return dispatchBuffers(context, io, 3, gemmNnVectorPanelSpirv, &params, sizeof(params), groupsM, groupsN, GEMM_BETA_FIXED); }
        return dispatchBuffers(context, io, 3, code, &params, sizeof(params), groupsM, groupsN, GEMM_NN_BLOCK_SPLIT_DISABLED);
    }
    return std::nullopt;
}
std::optional<vkdnnError_t> tryNvidiaTnStrips(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    // Use complete K16 slabs and mask the final column quartet. Split long
    // reductions on narrow TN grids to keep multiple panels in flight.
    if (params.batches <= 1 && !params.transb && params.transa <= 1
        && params.alpha == 1 && params.beta == 0 && params.lda == (params.transa ? params.k : params.m) && params.ldb == params.k && params.ldc == params.m
        && params.m % 128 == 0 && params.k % 128 == 0 && params.k >= 2048 && params.k <= 16384 && params.n >= 128 && params.n <= 1024
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 32768
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32)
    {
        const uint32_t columns = (params.n + 127) / 128;
        const uint32_t panels = params.m / 128 * columns;
        if (params.transa && panels >= 16 && panels < 48 && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            bool dispatched = false;
            const auto status = splitTn(context, a, b, c, params, columns, 8, dispatched);
            if (dispatched || status != vkdnnSuccess) { return status; }
        }
        if (!params.transa && panels >= 256 && params.n % 4 != 0 && params.m / 128 <= limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { a, b, c };
            // Avoid a full panel of redundant work for a short final column strip.
            const uint32_t tail = params.n % 128;
            if (tail <= 16 && params.m <= (UINT32_MAX - params.cOffset) / params.n && params.k <= (UINT32_MAX - params.bOffset) / params.n)
            {
                auto body = params;
                body.n -= tail;
                auto status = dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &body, sizeof(body), body.m / 128, body.n / 128, GEMM_TN_SQUARE_OVERWRITE);
                if (status != vkdnnSuccess) { return status; }
                auto strip = params;
                strip.n = tail;
                strip.bOffset += body.n * params.ldb;
                strip.cOffset += body.n * params.ldc;
                return gemmDefault(context, a, b, c, strip);
            }
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, columns, GEMM_TN_SQUARE_MASKED_WRITE);
        }
    }
    // A partial final column tile is inexpensive once enough TN panels are available.
    if (params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0 && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 384 && ((params.m <= 4096 && params.n >= 1024) || (params.n >= 112 && params.n <= 128 && params.m >= 8192 && params.m <= 20480)) && params.n <= 1048576 && params.m % 128 == 0 && params.k % 16 == 0 && params.k >= 128 && params.k <= 4096 && ((params.aOffset | params.bOffset | params.cOffset | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32)
    {
        const uint64_t elements = uint64_t(params.m) * params.n;
        const uint32_t tiles = (params.n + 127) / 128;
        const uint32_t blocks = tiles * (params.m / 128);
        // Just above two waves, another split reduces idle workgroups.
        const bool canSplit = params.k >= 1024 && params.k % 64 == 0;
        const bool extra = blocks > 340 && blocks <= 460 && canSplit;
        if (elements >= 256 * 128 * 128 && !extra)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, tiles, params.n % 128 ? 2 : 1);
        }
        // Split K evenly without changing either input's leading dimension.
        if (canSplit && (extra || (elements >= 48 * 128 * 128 && elements <= 160 * 128 * 128)))
        {
            const uint32_t parts = tiles * (params.m / 128) <= 85 ? 4 : 2;
            bool dispatched = false;
            const auto status = splitTn(context, a, b, c, params, tiles, parts, dispatched);
            if (dispatched || status != vkdnnSuccess) { return status; }
        }
    }
    return std::nullopt;
}
std::optional<vkdnnError_t> tryNvidiaThinReduction(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint32_t thinAxis, uint64_t outputCount)
{
    const auto& limits = context->properties.limits;
    const bool thinSplit = params.transb ? (thinAxis <= 32 || ((params.m | params.n) & 3u) != 0) : (params.m % 4 != 0 && params.k >= 4096);
    if (params.batches <= 1 && params.alpha == 1 && params.beta == 0
        && !params.transa && params.transb <= 1 && thinAxis >= 16 && thinAxis <= 128 && thinSplit
        && params.ldc == params.m && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c
        && params.k >= 512 && params.k <= 16384 && params.k % 16 == 0 && outputCount <= 131072 && context->preserveFloat32)
    {
        const uint32_t xTiles = (params.m + 31) / 32, yTiles = (params.n + 31) / 32;
        const uint32_t tileBudget = params.transb && params.k >= 4096 ? 640 : 256;
        uint32_t parts = std::min(32u, std::max(4u, tileBudget / (xTiles * yTiles)));
        while (parts > 1 && params.k % (parts * 16) != 0) { --parts; }
        const size_t bytes = size_t(outputCount) * parts * sizeof(float);
        if (parts > 1 && bytes <= limits.maxStorageBufferRange && xTiles <= limits.maxComputeWorkGroupCount[0]
            && yTiles * parts <= limits.maxComputeWorkGroupCount[1] && (outputCount + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
            {
                auto scratch = context->convolutionPartial;
                auto chunk = params;
                chunk.k /= parts;
                chunk.strideA = chunk.k * params.lda;
                chunk.strideB = params.transb ? chunk.k * params.ldb : chunk.k;
                chunk.strideC = uint32_t(outputCount);
                chunk.ldc = params.m;
                chunk.cOffset = 0;
                chunk.batches = parts;
                vkdnnMemory_t io[] = { a, b, scratch };
                auto result = dispatchBuffers(context, io, 3, gemmBatchTailSpirv, &chunk, sizeof(chunk), xTiles, yTiles * parts, gemmBatchTailRoute(0, params.transb));
                if (result != vkdnnSuccess) { return result; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((outputCount + 255) / 256), 1);
            }
            else if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // Reuse the scalar-masked batch tile for single matrices with an unaligned output axis.
    if (params.batches <= 1 && params.alpha == 1 && params.beta == 0
        && params.transa == 0 && params.transb <= 1 && std::min(params.m, params.n) >= 16
        && thinAxis <= 128 && (params.m % 4 != 0 || (params.transb && (params.n % 4 != 0 || (thinAxis <= 32 && params.k < 512))))
        && (params.transb || (params.n >= 1024 && params.k >= 128))
        && params.k >= 64 && params.k <= 4096 && (params.m + 31) / 32 <= limits.maxComputeWorkGroupCount[0]
        && (params.n + 31) / 32 <= limits.maxComputeWorkGroupCount[1] && context->preserveFloat32)
    {
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmBatchTailSpirv, &params, sizeof(params), (params.m + 31) / 32, (params.n + 31) / 32, gemmBatchTailRoute(0, params.transb));
    }
    return std::nullopt;
}
}    //namespace vkdnn
