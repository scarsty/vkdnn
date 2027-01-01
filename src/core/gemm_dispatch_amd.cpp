#include "gemm_dispatch.h"
using namespace vkdnn;

std::optional<vkdnnError_t> tryAmdTnPanels(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const bool squareTn = params.m % 128 == 0;
    const uint32_t tileRows = squareTn ? 128 : 64;
    if (context->preserveFloat32 && params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0
        && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m % 64 == 0 && params.k % 16 == 0
        && params.m >= tileRows * 3 && params.k >= 128 && params.n >= 768 && ((params.aOffset | params.bOffset | params.cOffset | params.n) & 3u) == 0
        && limits.maxComputeSharedMemorySize >= (squareTn ? 32768u : 12288u) && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && params.m / tileRows <= limits.maxComputeWorkGroupCount[0] && (params.n + 127) / 128 <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (squareTn)
        {
            // Four slices fill a small grid. Larger grids already hide the reduction latency.
            const uint32_t tiles = (params.n + 127) / 128;
            const uint64_t blocks = uint64_t(tiles) * (params.m / 128);
            if (blocks >= 48 && blocks <= 85 && params.k >= 1024 && params.k <= 4096 && params.k % 64 == 0 && tiles <= limits.maxComputeWorkGroupCount[1] / 4)
            {
                bool dispatched = false;
                const auto status = splitTn(context, a, b, c, params, tiles, 4, dispatched);
                if (dispatched || status != vkdnnSuccess) { return status; }
            }
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, (params.n + 127) / 128, params.n % 128 ? GEMM_TN_SQUARE_MASKED_WRITE : GEMM_TN_SQUARE_OVERWRITE);
        }
        static constexpr uint32_t tn32[] =
#include "gemm_tn_stripe_spv.inc"
            ;
        static constexpr uint32_t tn64[] =
#include "gemm_tn_stripe_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary stripe[] = { tn32, tn64 };
        return dispatchBuffers(context, io, 3, stripe, &params, sizeof(params), params.m / 64, (params.n + 127) / 128);
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> tryAmdNtSquare(ContextHandle context, vkdnnMemory_t* io, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    if (params.m % 128 == 0 && params.n % 128 == 0 && params.k % 16 == 0 && uint64_t(params.m) * params.n >= 4194304
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
    {
        // Short reductions spend a larger fraction of their time writing the output.
        const uint32_t mode = params.k >= 48 && params.k <= 80 ? GEMM_NT_SQUARE_WIDE_WRITE : GEMM_NT_SQUARE_BETA_WRITE;
        return dispatchBuffers(context, io, 3, gemmNtSquarePanelSpirv, &params, sizeof(params), params.m / 128, params.n / 128, mode);
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> tryAmdNtColumnPanels(ContextHandle context, vkdnnMemory_t* io, const GemmParams& params, uint32_t columns)
{
    const auto& limits = context->properties.limits;
    if (params.k % 32 == 0 && params.k >= 2048)
    {
        // The RX 7900 XTX benefits from 88 columns until the grid
        // exceeds 192 groups. Prefer 104 over 128 just past that
        // boundary, but retain the existing full 96-column tiles.
        constexpr uint32_t compactColumns = 88;
        const uint32_t rows = params.m / 128;
        const uint32_t compact = (params.n + compactColumns - 1) / compactColumns;
        const uint32_t wide = (params.n + ntPanelColumns - 1) / ntPanelColumns;
        const uint64_t groups = uint64_t(rows) * compact;
        if (groups >= 160 && groups <= 192 && compact <= limits.maxComputeWorkGroupCount[1] && rows <= limits.maxComputeWorkGroupCount[0])
        {
            return dispatchBuffers(context, io, 3, gemmNtCompactPanelSpirv, &params, sizeof(params), rows, compact, GEMM_BETA_FIXED);
        }
        if (groups > 192 && columns == 128 && uint64_t(rows) * wide <= 192 && wide <= limits.maxComputeWorkGroupCount[1] && rows <= limits.maxComputeWorkGroupCount[0])
        {
            return dispatchBuffers(context, io, 3, gemmNtColumnPanelSpirv, &params, sizeof(params), rows, wide, GEMM_BETA_FIXED);
        }
    }
    return std::nullopt;
}

std::optional<vkdnnError_t> tryAmdBatchStrip(ContextHandle context, vkdnnMemory_t* buffers, const GemmParams& params)
{
    const auto& cap = context->properties.limits;
    // NN attention panels use 40 columns when they waste less work than 32-column tiles.
    if (context->preserveFloat32 && !params.transa && !params.transb && params.alpha == 1 && params.beta == 0
        && params.m >= 64 && params.m <= 512 && params.n >= 128 && params.n <= 512 && params.k >= 32 && params.k <= 512
        && cap.maxComputeSharedMemorySize >= 8192 && cap.maxComputeWorkGroupInvocations >= 64 && cap.maxComputeWorkGroupSize[0] >= 64
        && (params.n + 39) / 40 * 40 < (params.n + 31) / 32 * 32 && uint64_t((params.n + 39) / 40) * params.batches <= cap.maxComputeWorkGroupCount[1])
    {
        static constexpr uint32_t nn32[] =
#include "gemm_batch_strip_spv.inc"
            ;
        static constexpr uint32_t nn64[] =
#include "gemm_batch_strip_index64_spv.inc"
            ;
        static constexpr ShaderBinary strip[] = { nn32, nn64 };
        const bool aligned = ((params.aOffset | params.cOffset | params.strideA | params.strideC | params.lda | params.ldc) & 3u) == 0 && params.m % 64 == 0;
        const bool wide = aligned && params.m <= 128 && params.k >= 128;
        const bool square = params.m >= 128 && params.k <= 64 && params.k % 8 == 0 && (params.m + 39) / 40 * 40 < (params.m + 31) / 32 * 32;
        const uint32_t rows = wide ? 64 : 40;
        const uint32_t gx = (params.m + rows - 1) / rows;
        if ((wide || square) && gx <= cap.maxComputeWorkGroupCount[0])
        {
            return dispatchBuffers(context, buffers, 3, strip, &params, sizeof(params), gx, (params.n + 39) / 40 * params.batches, wide ? GEMM_BATCH_STRIP_WIDE_TILE : GEMM_BATCH_STRIP_BASE);
        }
    }
    return std::nullopt;
}
