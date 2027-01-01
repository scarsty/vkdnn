#include "gemm_routes_bf16.h"
#include "matrix_data_loss_internal.h"
#include <optional>

vkdnnError_t vkdnn::bf16LinearBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, vkdnnMemory_t bias, const GemmParams& params, uint32_t biasOffset)
{
    const auto& limits = context->properties.limits;
    const bool compact = params.m % 64 || params.k % 64 || uint64_t(params.m) * params.n < 1024 * 1024;
    const uint32_t tile = compact ? 32 : 64;
    const uint32_t gx = (params.m - 1) / tile + 1, gy = (params.n - 1) / tile + 1;
    if (context->bf16WorkgroupDepth < 64 || (compact && !context->bf16CompactTile) || (params.aOffset | params.bOffset) % 8 || (params.cOffset | biasOffset) % 4 || gy > limits.maxComputeWorkGroupCount[1] || gx > limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
    const uint64_t outputSize = uint64_t(params.m) * params.n;
    const bool splitBias = context->isNvidiaVendor() && params.m % 64 == 0 && params.n >= 128 && params.n <= 512 && outputSize >= 360448 && outputSize <= 524288 && params.k >= 1024 && params.k <= 2048 && supportsBf16Block(context, params, 64, false, true);
    const bool edgeProjection = params.m % 64 && params.k >= 1280 && params.k <= 2048 && params.n >= 96 && outputSize >= 65536 && outputSize <= 262144;
    if (compact && (params.k > 2048 || edgeProjection || splitBias))
    {
        // Split the long dot products and apply feature bias only after merging FP32 sums.
        const uint32_t elements = params.m * params.n;
        const uint32_t rows = (params.m - 1) / 64 + 1, columns = (params.n - 1) / 64 + 1;
        uint32_t parts = std::max((params.k - 1) / 2048 + 1, std::min((params.k + 511) / 512, 1 + 511 / (rows * columns)));
        // A square projection with few output tiles needs more parallel K slices.
        if (splitBias) { parts = 504 / (rows * columns); }
        else if (edgeProjection) { parts = 8; }
        else if (rows * columns <= 32 && params.m >= 128 && params.n >= 128 && params.k <= 8192) { parts = 16; }
        const size_t bytes = size_t(parts) * elements * sizeof(float);
        if (parts < 2 || bytes > limits.maxStorageBufferRange || columns * parts > limits.maxComputeWorkGroupCount[1]
            || (elements + 255) / 256 > limits.maxComputeWorkGroupCount[0] || limits.maxComputeWorkGroupInvocations < 256 || limits.maxComputeWorkGroupSize[0] < 256)
        {
            return vkdnnErrorNotSupported;
        }
        auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
        if (status != vkdnnSuccess) { return status; }
        static constexpr uint32_t merge32[] =
#include "gemm_merge_bias_spv.inc"
            ;
        static constexpr uint32_t merge64[] =
#include "gemm_merge_bias_index64_spv.inc"
            ;
        static constexpr ShaderBinary mergeCode[] = { merge32, merge64 };
        auto partial = params;
        partial.strideC = elements;
        partial.cOffset = 0;
        vkdnnMemory_t inputs[] = { a, b, context->convolutionPartial };
        const auto* panel = parts == 16 && context->bf16WorkgroupDepth >= 128 && params.k >= 4096 && rows * columns <= 32 ? gemmBf16WorkgroupDeepKSpirv : gemmBf16WorkgroupWideKSpirv;
        if (splitBias)
        {
            partial.batches = parts;
            partial.ldc = params.m;
            status = dispatchBuffers(context, inputs, 3, gemmBf16Block, &partial, sizeof(partial), rows, columns * parts, 64);
        }
        else
        {
            status = dispatchBuffers(context, inputs, 3, panel, &partial, sizeof(partial), rows, columns * parts, 0, nullptr, 0, parts);
        }
        if (status != vkdnnSuccess) { return status; }
        auto merge = params;
        merge.bOffset = biasOffset;
        merge.transa = GEMM_MERGE_PITCHED_SUM;
        merge.transb = parts;
        vkdnnMemory_t outputs[] = { context->convolutionPartial, c, bias };
        return dispatchBuffers(context, outputs, 3, mergeCode, &merge, sizeof(merge), (elements + 255) / 256, 1, 0, nullptr, parts);
    }
    static constexpr uint32_t bf32[] =
#include "gemm_bf16_workgroup_bias_spv.inc"
        ;
    static constexpr uint32_t bf64[] =
#include "gemm_bf16_workgroup_bias_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { bf32, bf64 };
    struct LinearPush
    {
        GemmParams matrix;
        uint32_t biasOffset;
    };
    const LinearPush push{ params, biasOffset };
    vkdnnMemory_t io[] = { a, b, c, bias };
    if (context->isNvidiaVendor() && outputSize >= 24ull * 128 * 128 && outputSize < 156ull * 128 * 128 && params.k >= 1024 && (params.m | params.n) % 128 == 0 && supportsBf16Block(context, params, 64))
    {
        return dispatchBuffers(context, io, 4, gemmBf16BlockBias, &push, sizeof(push), params.m / 64, (params.n - 1) / 64 + 1, 64);
    }
    if (supportsBf16Block(context, params) && outputSize >= 240ull * 128 * 128 && (params.k >= 1024 || context->isNvidiaVendor()))
    {
        return dispatchBuffers(context, io, 4, gemmBf16BlockBias, &push, sizeof(push), params.m / 128, (params.n - 1) / 128 + 1, 128);
    }
    const auto* selected = compact ? gemmBf16LinearCompactCode : code;
    if (!compact && params.k >= 1024 && params.k <= 2048 && uint64_t(gx) * gy <= 640) { selected = gemmBf16LinearWideCode; }
    return dispatchBuffers(context, io, 4, selected, &push, sizeof(push), gx, gy);
}

namespace vkdnn
{
namespace
{
constexpr uint64_t partialBudget = 128ull * 1024 * 1024;
constexpr uint32_t fragment = 16;
std::optional<vkdnnError_t> dispatchBlock(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, const Bf16GemmPlan& plan)
{
    const auto& limits = context->properties.limits;
    const auto elements = plan.elements;
    const auto grid = plan.grid;
    const auto side = plan.side;
    const auto narrowGradient = plan.narrowGradient;
    const uint32_t gx = params.m / side, gy = (params.n - 1) / side + 1;
    const uint64_t tiles = uint64_t(gx) * gy;
    // The three-fragment panel needs a deeper grid to amortize shared-memory staging.
    const bool direct = side == 96 ? tiles >= 512 : tiles >= 240 && (params.transa || params.transb || elements < 16777216);
    if (direct && !(narrowGradient && !params.transa && !params.transb && params.n % 16))
    {
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmBf16Block, &params, sizeof(params), gx, gy, side);
    }
    const bool longGradient = params.transb && params.k >= 16384 && tiles < 24;
    const bool splitProjection = side == 128 && tiles >= 24 && tiles < 240 && params.k >= 1536 && (params.transb || (params.transa && params.m <= 16384 && (params.k >= 2048 || tiles >= 128)) || (!params.transa && ((params.k >= 8192 && tiles >= 96) || (context->isNvidiaVendor() && params.k >= 4096 && params.k <= 6144 && tiles >= 64 && tiles < 96))));
    if (longGradient || splitProjection || (side <= 64 && narrowGradient))
    {
        // Budget more parallel groups for smaller accumulators and long NN reductions.
        uint32_t target = 336;
        if (side == 128 && params.n % 16) { target = 360; }
        else if (params.k % 32 || (!params.transa && !params.transb && params.k <= 768 && params.n % 16 == 0)) { target = 336; }
        else if (side == 64 && params.n % 16)
        {
            // Avoid excessive merge traffic for short reductions with a partial last column tile.
            target = params.k <= 768 ? 384 : 672;
        }
        else if (side != 128) { target = 504; }
        else if (!params.transa && !params.transb) { target = 672; }
        const uint32_t parts = std::max(2u, target / uint32_t(tiles));
        const auto bytes = elements * parts * sizeof(float);
        if (bytes <= partialBudget && bytes <= limits.maxStorageBufferRange && gy * parts <= limits.maxComputeWorkGroupCount[1] && (elements + 31) / 32 <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
        {
            auto status = reservePartial(context, size_t(bytes), PartialPolicy::KeepExisting);
            if (status == vkdnnSuccess)
            {
                auto partial = params;
                partial.ldc = params.m;
                partial.cOffset = 0;
                partial.strideC = uint32_t(elements);
                partial.batches = parts;
                vkdnnMemory_t in[] = { a, b, context->convolutionPartial };
                status = dispatchBuffers(context, in, 3, gemmBf16Block, &partial, sizeof(partial), gx, gy * parts, side);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.lda = params.m;
                merge.transa = GEMM_MERGE_PITCHED_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { context->convolutionPartial, c };
                // Dense FP32 planes can be summed directly without pitched output indexing.
                const bool denseTail = parts == 8 && params.transa && !params.transb && params.n % 16 && params.k <= 768;
                if (context->isNvidiaVendor() && params.ldc == params.m && side == 64 && (denseTail || (parts <= 4 && params.k <= 1024 && tiles >= 128 && tiles <= 160)))
                {
                    // Keep the 256-element grid for short two-plane reductions. On NVIDIA
                    // it benchmarks faster with 384 lanes and the excess groups exit at the bounds check.
                    constexpr uint32_t wideMerge = 384, gridWidth = 256;
                    if (parts == 2 && !params.transa && params.n % 64 == 0 && params.k <= 768 && limits.maxComputeWorkGroupInvocations >= wideMerge && limits.maxComputeWorkGroupSize[0] >= wideMerge)
                    {
                        return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + gridWidth - 1) / gridWidth), 1, parts, nullptr, 0, wideMerge);
                    }
                    return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1, parts);
                }
                if (parts > 16) { return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 31) / 32), 1); }
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1, 0, nullptr, parts);
            }
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    return std::nullopt;
}
std::optional<vkdnnError_t> dispatchSplit(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, const Bf16GemmPlan& plan)
{
    const auto& limits = context->properties.limits;
    const auto elements = plan.elements;
    const auto grid = plan.grid;
    constexpr uint32_t maxPanelDepth = 1024;
    uint32_t depth = elements <= 16384 ? 256 : maxPanelDepth;
    if (elements > 16384 && elements <= 131072) { depth = 512; }
    // Long weight gradients can saturate the device with fewer partial
    // matrices. Keep the panels contiguous for coalesced Tensor Core loads.
    if (params.transb && !params.transa && params.k >= 16384 && elements <= 131072)
    {
        const uint64_t outputTiles = ((params.m + 63) / 64) * ((params.n + 63) / 64);
        const uint32_t candidate = elements >= 32768 ? 2048u : 1024u;
        if (outputTiles * (params.k / candidate) >= 416) { depth = candidate; }
        else if (elements >= 32768 && outputTiles * (params.k / 1024) >= 384) { depth = 1024; }
    }
    if (elements > 131072 && params.k <= 8192) { depth = params.k / 4 / bf16PanelDepth * bf16PanelDepth; }
    if (params.transa && params.n % 64 && params.k <= 4096 && params.k >= 3072 && elements <= 131072) { depth = 256; }
    // Use more independent K slices for small grids, then reduce merge
    // traffic once enough output tiles are available for parallel execution.
    const uint32_t tiles = ((params.m + 63) / 64) * ((params.n + 63) / 64);
    const bool weightGradient = params.transb && !params.transa;
    const bool smallGradient = weightGradient && elements >= 32768 && elements < 131072 && params.k >= 65536
        && (params.m | params.n) % 64 == 0 && context->bf16WorkgroupDepth >= 64;
    const bool shortGradient = smallGradient && tiles >= 16;
    const bool gradient = smallGradient || (weightGradient && elements >= 131072 && params.k >= 3072);
    // Favor complete 64x128 panels with contiguous K slices. A grid just
    // under the target avoids scheduling a nearly empty final wave.
    constexpr uint32_t panelGroups = 512;
    const bool columnLayout = gradient && context->bf16WorkgroupDepth >= 128 && (params.m | params.n) % 64 == 0
        && (params.aOffset | params.bOffset | params.lda | params.ldb) % 8 == 0;
    uint32_t alignedParts = 0;
    if (columnLayout && tiles >= 32 && tiles <= 192 && (params.n % 128 == 0 || params.m % 128 == 0))
    {
        const uint32_t candidate = panelGroups / (tiles / 2);
        if (params.k % (candidate * 64) == 0 && params.k / candidate <= 4096) { alignedParts = candidate; }
    }
    const bool wideColumns = columnLayout && (alignedParts || (params.k >= 8192 && elements >= 1572864 && (elements <= 2097152 || (params.k <= 16384 && elements <= 4194304))));
    const bool wideGradient = gradient && context->bf16WorkgroupDepth >= 128 && params.m % 128 == 0 && params.n % 64 == 0
        && (params.aOffset | params.bOffset | params.lda | params.ldb) % 8 == 0 && params.k % 8 == 0
        && params.k >= 16384 && (tiles <= 80 || tiles >= 256);
    const uint32_t target = params.k <= 8192 && tiles < 256 ? 1024 : 512;
    uint32_t panels = std::max((target - 1) / tiles + 1, (params.k - 1) / 2048 + 1);
    if (alignedParts) { panels = alignedParts; }
    else if (smallGradient)
    {
        // Keep five waves of short K tiles resident on a large GPU.
        const uint32_t groups = shortGradient ? 5 * 170 : panelGroups;
        panels = std::max(groups / tiles, (params.k - 1) / 4096 + 1);
    }
    else if (wideColumns)
    {
        panels = 4;
        while (uint64_t(panels) * 2048 < params.k) { panels *= 2; }
    }
    else if (wideGradient)
    {
        panels = ((params.k - 1) / 16384 + 1) * (tiles >= 256 ? 4 : 8);
    }
    else if (gradient && params.k >= 24576 && elements <= 1048576)
    {
        panels = std::max((768u - 1) / tiles + 1, (params.k - 1) / 4096 + 1);
    }
    else if (gradient && params.k <= 4096 && tiles >= 128 && tiles <= 192)
    {
        for (uint32_t slices = panels; slices >= 4; --slices)
        {
            if (params.k % (64 * slices) == 0)
            {
                panels = slices;
                break;
            }
        }
    }
    const bool shallowSplit = gradient && !wideColumns && !wideGradient && tiles >= 96 && tiles <= 192 && params.k <= 8192 && params.k % (7 * 64) == 0;
    if (shallowSplit) { panels = 7; }
    const bool interleave = gradient && params.k % (panels * 64) != 0 && (!(wideGradient || wideColumns) || params.k % panels != 0);
    if (gradient) { depth = interleave ? 64 : params.k / panels; }
    while (!interleave && params.k % depth != 0) { depth -= bf16PanelDepth; }
    const uint32_t parts = interleave ? panels : params.k / depth;
    const uint64_t columns = (uint64_t(params.n) + 63) / 64;
    const uint64_t bytes = elements * parts * sizeof(float);
    if (columns * parts <= limits.maxComputeWorkGroupCount[1] && (uint64_t(params.m) + 63) / 64 <= limits.maxComputeWorkGroupCount[0]
        && bytes <= partialBudget && bytes <= limits.maxStorageBufferRange)
    {
        const auto reserved = reservePartial(context, size_t(bytes), PartialPolicy::KeepExisting);
        if (reserved == vkdnnSuccess)
        {
            auto partial = params;
            if (!interleave)
            {
                partial.k = depth;
                partial.strideA = params.transa ? depth : depth * params.lda;
                partial.strideB = params.transb ? depth * params.ldb : depth;
                partial.batches = parts;
            }
            partial.cOffset = 0;
            partial.ldc = params.m;
            partial.strideC = uint32_t(elements);
            partial.alpha = 1;
            partial.beta = 0;
            vkdnnMemory_t inputs[] = { a, b, context->convolutionPartial };
            const auto* splitCode = !shallowSplit && !shortGradient && context->bf16WorkgroupDepth >= 64 && depth % 64 == 0 ? gemmBf16WorkgroupWideKSpirv : gemmBf16WorkgroupSpirv;
            vkdnnError_t status;
            if (alignedParts && (params.n % 128 || (params.m % 128 == 0 && params.m > params.n && params.k <= 4096)))
            {
                status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupShallowNtSpirv, &partial, sizeof(partial), params.m / 128, uint32_t(columns * parts));
            }
            else if (wideColumns && !interleave)
            {
                status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupColumnNtSpirv, &partial, sizeof(partial), params.m / 64, ((params.n + 127) / 128) * parts);
            }
            else if (wideGradient && !interleave)
            {
                const auto* nt = params.n > params.m ? gemmBf16WorkgroupShallowNtSpirv : gemmBf16WorkgroupStaticNtSpirv;
                status = dispatchBuffers(context, inputs, 3, nt, &partial, sizeof(partial), params.m / 128, uint32_t(columns * parts));
            }
            else
            {
                status = dispatchBuffers(context, inputs, 3, splitCode, &partial, sizeof(partial), (params.m + 63) / 64, uint32_t(columns * parts), params.transa, nullptr, params.transb, interleave ? parts : 1);
            }
            if (status != vkdnnSuccess) { return status; }
            auto merge = params;
            merge.lda = params.m;
            merge.transa = GEMM_MERGE_PITCHED_SUM;
            merge.transb = parts;
            vkdnnMemory_t outputs[] = { context->convolutionPartial, c };
            if (parts <= 16)
            {
                return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1, 0, nullptr, parts);
            }
            return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 31) / 32), 1);
        }
        if (reserved != vkdnnErrorNotSupported) { return reserved; }
    }
    return std::nullopt;
}
std::optional<vkdnnError_t> dispatchCompact(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, const Bf16GemmPlan& plan)
{
    const auto& limits = context->properties.limits;
    const auto elements = plan.elements;
    const auto squareParts = plan.squareParts;
    const auto splitBatch = plan.splitBatch;
    // TN reads contiguous K segments from both operands. Extend the row tile
    // only for this layout to retain enough parallelism on NN and NT grids.
    const bool rectangular = context->bf16WorkgroupDepth >= 64 && params.transa && !params.transb && params.m >= 64 && params.k >= 96;
    const auto* narrow = rectangular ? gemmBf16Rect : gemmBf16Tail;
    const uint32_t rows = rectangular ? 64 : 32;
    const uint32_t gx = (params.m - 1) / rows + 1, gy = (params.n - 1) / 32 + 1;
    if (squareParts || splitBatch)
    {
        const uint32_t total = uint32_t(elements) * params.batches;
        const uint32_t sx = squareParts ? (params.m - 1) / 64 + 1 : gx;
        const uint32_t sy = squareParts ? (params.n - 1) / 64 + 1 : gy;
        const auto* panel = narrow;
        if (squareParts && params.transa && params.n % 64 && params.k >= 3072 && elements <= 131072 && context->bf16WorkgroupDepth >= 128) { panel = gemmBf16WorkgroupDeepKSpirv; }
        else if (squareParts) { panel = params.transb ? gemmBf16WorkgroupSpirv : gemmBf16WorkgroupWideKSpirv; }
        const uint32_t tiles = sx * sy * params.batches;
        const uint32_t span = tiles <= 2 && !params.transa && !params.transb && params.k >= 3072 ? 128 : 256;
        const uint32_t parts = squareParts ? squareParts : std::min((1024u - 1) / tiles + 1, (params.k + span - 1) / span);
        const uint64_t bytes = uint64_t(total) * parts * sizeof(float);
        if (parts > 1 && bytes <= partialBudget && bytes <= limits.maxStorageBufferRange && sx <= limits.maxComputeWorkGroupCount[0]
            && uint64_t(sy) * params.batches * parts <= limits.maxComputeWorkGroupCount[1])
        {
            auto status = reservePartial(context, size_t(bytes), PartialPolicy::KeepExisting);
            if (status == vkdnnSuccess)
            {
                auto partial = params;
                partial.ldc = params.m;
                partial.strideC = uint32_t(elements);
                partial.cOffset = 0;
                partial.alpha = 1;
                partial.beta = 0;
                vkdnnMemory_t inputs[] = { a, b, context->convolutionPartial };
                if (squareParts && !params.transa && !params.transb && params.k % (parts * 8) == 0 && (params.lda | params.ldb | params.aOffset | params.bOffset) % 8 == 0 && elements % 4 == 0)
                {
                    partial.k = params.k / parts;
                    partial.batches = parts;
                    partial.strideA = partial.k * params.lda;
                    partial.strideB = partial.k;
                    status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupSplitNnSpirv, &partial, sizeof(partial), sx, sy * parts);
                }
                else
                {
                    status = dispatchBuffers(context, inputs, 3, panel, &partial, sizeof(partial), sx, sy * params.batches * parts, params.transa, nullptr, params.transb, parts);
                }
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.n *= params.batches;
                merge.lda = params.m;
                merge.transa = GEMM_MERGE_PITCHED_SUM;
                merge.transb = parts;
                vkdnnMemory_t outputs[] = { context->convolutionPartial, c };
                if (parts <= 16)
                {
                    return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (total + 255) / 256, 1, 0, nullptr, parts);
                }
                return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (total + 31) / 32, 1);
            }
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    if (gx <= limits.maxComputeWorkGroupCount[0] && uint64_t(gy) * params.batches <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, narrow, &params, sizeof(params), gx, gy * params.batches, params.transa, nullptr, params.transb);
    }
    return std::nullopt;
}
vkdnnError_t dispatchGeneral(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint64_t grid)
{
    const auto& limits = context->properties.limits;
    const uint32_t minimumExtent = context->bf16WorkgroupDepth ? 16 : 32;
    const bool cooperative = context->bf16CooperativeSupported && (context->bf16WorkgroupDepth || params.k >= 16) && params.m >= minimumExtent && params.n >= minimumExtent;
    if (!cooperative && (limits.maxComputeWorkGroupInvocations < 256 || limits.maxComputeWorkGroupSize[0] < 16 || limits.maxComputeWorkGroupSize[1] < 16 || limits.maxComputeSharedMemorySize < 2 * 16 * 17 * sizeof(float)))
    {
        return vkdnnErrorNotSupported;
    }
    const uint32_t tile = cooperative ? 64 : 16;
    const uint32_t groupsX = (params.m + tile - 1) / tile, columnTiles = (params.n + tile - 1) / tile;
    if (groupsX > limits.maxComputeWorkGroupCount[0] || columnTiles > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    const uint32_t maxBatches = limits.maxComputeWorkGroupCount[1] / columnTiles;
    vkdnnMemory_t buffers[] = { a, b, c };
    const auto* code = cooperative ? gemmBf16CooperativeSpirv : gemmBf16Spirv;
    if (cooperative && context->bf16WorkgroupDepth)
    {
        code = gemmBf16WorkgroupSpirv;
        const uint64_t groups = uint64_t(groupsX) * columnTiles * params.batches;
        // Larger K tiles reduce staging iterations but hurt short reductions and highly occupied grids.
        if (context->bf16WorkgroupDepth >= 128 && params.k >= 128 && params.k % 128 == 0 && groups <= 256)
        {
            code = gemmBf16WorkgroupDeepKSpirv;
        }
        else if (context->bf16WorkgroupDepth >= 64 && params.k >= 128 && params.k % 64 == 0 && params.m >= 64 && params.n >= 64)
        {
            // Long NT reductions benefit from smaller K panels at intermediate grid sizes.
            const bool narrowNt = params.transa == 0 && params.transb != 0 && params.batches == 1
                && groups >= 512 && groups <= 768 && params.k >= 2048 && params.m % tile == 0 && params.n % tile == 0;
            // Double the row tile while the compact NT grid remains sufficiently occupied.
            constexpr uint32_t ntRows = 128;
            if (narrowNt && (params.aOffset | params.bOffset) % 8 == 0 && params.cOffset % 4 == 0 && context->bf16WorkgroupDepth >= ntRows && params.m % ntRows == 0 && groups <= 672)
            {
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupStaticNtSpirv, &params, sizeof(params), params.m / ntRows, columnTiles);
            }
            if (!narrowNt)
            {
                code = gemmBf16WorkgroupWideKSpirv;
            }
        }
    }
    constexpr uint32_t inputAlign = 16 / sizeof(uint16_t), outputAlign = 16 / sizeof(float);
    // Batched intermediate grids use shallow K tiles to keep more groups resident.
    if (context->bf16WorkgroupDepth && !params.transa && !params.transb && params.k % 32 == 0
        && grid >= 96 && grid <= 320 && uint64_t(columnTiles) * params.batches <= limits.maxComputeWorkGroupCount[1] && params.m >= 512 && params.batches > 1)
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupSpirv, &params, sizeof(params), groupsX, columnTiles * params.batches);
    }
    if (context->bf16WorkgroupDepth >= 64 && params.batches == 1 && !params.transa && !params.transb
        && params.k % 128 == 0 && grid >= 96 && grid <= 256 && params.m >= 512 && params.n % tile && params.n <= 128)
    {
        code = gemmBf16WorkgroupWideKSpirv;
    }
    if (context->bf16CompactTile && context->bf16WorkgroupDepth >= 64 && params.batches == 1 && !params.transa && !params.transb
        && params.k >= 256 && params.k <= 1024 && grid >= 32 && grid <= 640 && params.k % 64
        && (params.aOffset | params.bOffset) % 8 == 0 && params.cOffset % 4 == 0 && (params.m - 1) / 32 < limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 32 < limits.maxComputeWorkGroupCount[1])
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupEdgeNnSpirv, &params, sizeof(params), (params.m - 1) / 32 + 1, (params.n - 1) / 32 + 1);
    }
    // Large full grids amortize a specialized 64x64 panel without tail masking.
    if (context->bf16WorkgroupDepth >= 64 && params.batches == 1 && !params.transa && !params.transb && (params.m | params.n | params.k) % 64 == 0
        && grid >= 512 && grid <= 640 && params.k >= 512 && params.k <= 1536 && (params.aOffset | params.bOffset | params.lda | params.ldb) % 8 == 0 && (params.cOffset | params.ldc) % 4 == 0)
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupSingleWideNnSpirv, &params, sizeof(params), groupsX, columnTiles);
    }
    if (context->bf16CompactTile && context->bf16WorkgroupDepth >= 128 && params.batches == 1 && !params.transa && !params.transb && params.m % 64 == 0 && params.n % 64 && params.k % 64 == 0
        && grid >= 96 && grid <= 192 && params.k >= 512 && params.k <= 1536 && (params.aOffset | params.bOffset) % 8 == 0 && params.cOffset % 4 == 0)
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupRectNnSpirv, &params, sizeof(params), groupsX, (params.n + 31) / 32);
    }
    // Specialize the pitch while retaining constant clamping for partial columns.
    if (context->bf16CompactTile && context->bf16WorkgroupDepth >= 64 && params.batches == 1 && !params.transa && !params.transb
        && params.k >= 256 && params.k <= 1024 && params.k % 64 == 0 && params.m % tile == 0 && params.n % tile && params.n > 32
        && params.m / params.n >= 4 && grid <= 256 && (params.lda | params.ldb | params.aOffset | params.bOffset) % inputAlign == 0 && (params.ldc | params.cOffset) % outputAlign == 0)
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupEdgeNnSpirv, &params, sizeof(params), params.m / 32, (params.n + 31) / 32);
    }
    // Use 32 x 112 panels only when the entire product is aligned and has no edge tiles.
    constexpr uint32_t panelWidth = 112;
    if (context->bf16ColumnPanel && context->bf16CompactTile && params.batches == 1 && !params.transa && !params.transb && params.k >= 1280 && params.k <= 2048
        && params.k % 64 == 0 && params.m % 32 == 0 && params.n % panelWidth == 0 && params.n % 64 && params.n >= 256 && grid >= 96 && grid <= 336
        && (params.aOffset | params.bOffset | params.lda | params.ldb) % inputAlign == 0 && (params.cOffset | params.ldc) % outputAlign == 0)
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupShortPanelSpirv, &params, sizeof(params), params.m / 32, params.n / panelWidth);
    }
    // Long column panels favor more frequent K steps over deep staging.
    if (context->bf16WorkgroupDepth >= 64 && params.batches == 1 && grid >= 512 && params.k >= 256 && params.m >= 128
        && params.n / params.m >= 3 && params.k % 32 == 0 && !params.transb && (!params.transa || (params.m >= 256 && params.m <= 1024)))
    {
        return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupSpirv, &params, sizeof(params), groupsX, columnTiles, params.transa, nullptr, params.transb);
    }
    // Full tiles and 16-byte addresses keep every undefined-clamp access in bounds.
    if ((params.transa | params.transb) == 0 && params.m % tile == 0 && params.n % tile == 0
        && (params.lda | params.ldb | params.aOffset | params.bOffset | params.strideA | params.strideB) % inputAlign == 0
        && (params.ldc | params.cOffset | params.strideC) % outputAlign == 0)
    {
        // Specialize complete single-matrix tiles and leading dimensions on intermediate grids.
        const uint64_t singleGroups = uint64_t(groupsX) * columnTiles;
        if ((code == gemmBf16WorkgroupDeepKSpirv || code == gemmBf16WorkgroupWideKSpirv) && params.batches == 1 && singleGroups <= 336)
        {
            // Small grids expose four times as many independent cooperative tiles at 32x32.
            // Limit full unrolling to short reductions on the new paths.
            if (context->bf16CompactTile && singleGroups <= 64 && params.k <= 1024)
            {
                constexpr uint32_t compactTile = 32;
                const auto* compact = singleGroups <= 40 ? gemmBf16WorkgroupCompactWideNnSpirv : gemmBf16WorkgroupCompactNnSpirv;
                return dispatchBuffers(context, buffers, 3, compact, &params, sizeof(params), params.m / compactTile, params.n / compactTile);
            }
            if (params.k >= 512 && (singleGroups >= 176 || params.k <= 1152))
            {
                const auto* single = singleGroups >= 176 && params.k <= 1152 ? gemmBf16WorkgroupSingleWideNnSpirv : gemmBf16WorkgroupSingleNnSpirv;
                return dispatchBuffers(context, buffers, 3, single, &params, sizeof(params), groupsX, columnTiles);
            }
        }
        if (code == gemmBf16WorkgroupDeepKSpirv)
        {
            code = gemmBf16WorkgroupStaticNnSpirv;
        }
        else if (code == gemmBf16WorkgroupWideKSpirv)
        {
            // A wider column panel reduces the number of groups. The final column tile uses constant clamping.
            constexpr uint32_t panelRows = 128, panelColumns = 144;
            const uint32_t panelCount = (params.n - 1) / panelColumns + 1;
            const uint64_t panelGroups = uint64_t(params.m / panelRows) * panelCount;
            if (context->bf16ColumnPanel && params.batches == 1 && params.m % panelRows == 0 && params.k >= 1024 && panelGroups >= 864 && panelGroups <= 1016 && uint64_t(params.n) * 10 >= uint64_t(panelCount) * panelColumns * 9)
            {
                // Complete square panels can specialize both leading dimensions and omit the tail clamp.
                if (params.n % panelRows == 0)
                {
                    return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupFullPanelSpirv, &params, sizeof(params), params.m / panelRows, params.n / panelRows);
                }
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupColumnPanelSpirv, &params, sizeof(params), params.m / panelRows, panelCount);
            }
            // Larger accumulators improve reuse only when the compact grid is sufficiently occupied.
            constexpr uint32_t largeTile = 128;
            const uint64_t largeGroups = uint64_t(params.m / largeTile) * (params.n / largeTile);
            if (context->bf16WorkgroupDepth >= largeTile && params.batches == 1 && params.m % largeTile == 0 && params.n % largeTile == 0
                && params.k >= 1536 && largeGroups >= 240 && largeGroups <= 336)
            {
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupLargeTileSpirv, &params, sizeof(params), params.m / largeTile, params.n / largeTile);
            }
            code = gemmBf16WorkgroupFullTileSpirv;
        }
    }
    for (uint32_t batch = 0; batch < params.batches;)
    {
        auto slice = params;
        slice.batches = std::min(maxBatches, params.batches - batch);
        slice.aOffset += batch * params.strideA;
        slice.bOffset += batch * params.strideB;
        slice.cOffset += batch * params.strideC;
        const bool dynamicLayout = code == gemmBf16WorkgroupSpirv || code == gemmBf16WorkgroupWideKSpirv || code == gemmBf16WorkgroupDeepKSpirv;
        auto status = dispatchBuffers(context, buffers, 3, code, &slice, sizeof(slice), groupsX, columnTiles * slice.batches, dynamicLayout ? params.transa : 0, nullptr, dynamicLayout ? params.transb : 0);
        if (status != vkdnnSuccess) { return status; }
        batch += slice.batches;
    }
    return vkdnnSuccess;
}

}    // namespace
}    // namespace vkdnn
vkdnnError_t vkdnn::bf16GemmBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto plan = bf16GemmPlan(context, params);
    for (unsigned i = 0; i < plan.count; ++i)
    {
        switch (plan.routes[i])
        {
        case Bf16GemmRoute::DenseBlock:
        {
            // The block shader specializes batches as the number of K partitions.
            // One partition lets each Y slice address an independent matrix.
            auto product = params;
            product.batches = 1;
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmBf16Block, &product, sizeof(product), params.m / plan.side, params.n / plan.side * params.batches, plan.side);
        }
        case Bf16GemmRoute::Block:
        {
            if (auto result = dispatchBlock(context, a, b, c, params, plan)) { return *result; }
            break;
        }
        case Bf16GemmRoute::Warp:
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmBf16Warp, &params, sizeof(params), (params.m + fragment - 1) / fragment, ((params.n + fragment - 1) / fragment) * params.batches);
        }
        case Bf16GemmRoute::WideTn:
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmBf16WorkgroupStaticTnSpirv, &params, sizeof(params), params.m / 64, (params.n + 127) / 128);
        }
        case Bf16GemmRoute::ShallowNt:
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmBf16WorkgroupSpirv, &params, sizeof(params), (params.m + 63) / 64, (params.n + 63) / 64, params.transa, nullptr, params.transb);
        }
        case Bf16GemmRoute::SingleTn:
        {
            vkdnnMemory_t buffers[] = { a, b, c };
            return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupSingleTnSpirv, &params, sizeof(params), params.m / 64, (params.n - 1) / 64 + 1);
        }
        case Bf16GemmRoute::StaticNt:
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmBf16WorkgroupStaticNtSpirv, &params, sizeof(params), params.m / 128, params.n / 64);
        }
        case Bf16GemmRoute::SingleNt:
        {
            vkdnnMemory_t buffers[] = { a, b, c };
            return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupSingleNtSpirv, &params, sizeof(params), params.m / 64, params.n / 64);
        }
        case Bf16GemmRoute::Split:
        {
            if (auto result = dispatchSplit(context, a, b, c, params, plan)) { return *result; }
            break;
        }
        case Bf16GemmRoute::Compact:
        {
            if (auto result = dispatchCompact(context, a, b, c, params, plan)) { return *result; }
            break;
        }

        case Bf16GemmRoute::General: return dispatchGeneral(context, a, b, c, params, plan.grid);
        }
    }
    return vkdnnErrorNotSupported;
}

// The accumulator belongs to the stream. Only logical columns are converted:
// padding and neighbouring halfwords may belong to other tensor views.
vkdnnError_t vkdnn::bf16GemmNarrowBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    auto& acc = context->bf16Accumulator;
    const uint32_t plane = params.m * params.n;
    const uint32_t count = plane * params.batches;
    const size_t bytes = size_t(count) * sizeof(float);
    if (!acc || acc->size < bytes)
    {
        if (acc)
        {
            auto status = freeMemory(context, acc);
            if (status != vkdnnSuccess) { return status; }
            acc = nullptr;
        }
        auto status = allocateMemory(context, &acc, bytes);
        if (status != vkdnnSuccess) { return status; }
    }
    auto convert = [&](bool store)
    {
        vkdnnMemory_t io[] = { store ? acc : c, store ? c : acc };
        auto span = [&](uint32_t wide, uint32_t packed, uint32_t length)
        {
            ConvertDataParams p{ length, wide, packed, VKDNN_DATA_FLOAT, VKDNN_DATA_BFLOAT16 };
            if (!store)
            {
                std::swap(p.srcOffset, p.dstOffset);
                std::swap(p.srcType, p.dstType);
            }
            return convertDataBuffers(context, io, p);
        };
        if (params.ldc == params.m && (params.batches == 1 || params.strideC == plane))
        {
            return span(0, params.cOffset, count);
        }
        const uint32_t length = params.ldc == params.m ? plane : params.m;
        for (uint32_t batch = 0; batch < params.batches; ++batch)
        {
            for (uint32_t col = 0; col < plane / length; ++col)
            {
                auto status = span(batch * plane + col * length, params.cOffset + batch * params.strideC + col * params.ldc, length);
                if (status != vkdnnSuccess) { return status; }
            }
        }
        return vkdnnSuccess;
    };
    if (params.beta != 0)
    {
        auto status = convert(false);
        if (status != vkdnnSuccess) { return status; }
    }
    auto p = params;
    p.ldc = p.m;
    p.strideC = plane;
    p.cOffset = 0;
    auto status = bf16GemmBuffers(context, a, b, acc, p);
    if (status != vkdnnSuccess) { return status; }
    return convert(true);
}
