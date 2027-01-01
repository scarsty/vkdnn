#include "convolution_dispatch.h"
#include "gemm_dispatch.h"
#include "route_measurement.h"
using namespace vkdnn;
#include "gemm_default.h"
namespace vkdnn::gemm
{
vkdnnError_t DefaultExecution::dispatchBatch()
{
    vkdnnMemory_t buffers[] = { a, b, c };
    const auto& cap = properties.limits;
    // Keep thin products batched when their output or reduction fits a short tile.
    const auto routes = classifyBatchGemm(vendor, context->preserveFloat32, params);
    if (routes.thin
        && std::min({ params.m, params.n, params.k }) < 32 && cap.maxComputeSharedMemorySize >= 4224
        && (params.m + 31) / 32 <= cap.maxComputeWorkGroupCount[0]
        && uint64_t((params.n + 31) / 32) * params.batches <= cap.maxComputeWorkGroupCount[1])
    {
        return dispatchBuffers(context, buffers, 3, gemmBatchTailSpirv, &params, sizeof(params), (params.m + 31) / 32, ((params.n + 31) / 32) * params.batches, gemmBatchTailRoute(params.transa, params.transb));
    }
    // Each workgroup owns a complete attention tile. Specialize the two operand layouts.
    if (context->preserveFloat32 && params.alpha != 0 && params.beta == 0 && params.transa + params.transb <= 1
        && (params.m | params.k) % 32 == 0 && (params.n % 32 == 0 || routes.columnsTail) && params.k >= 32 && params.k <= 4096
        && (routes.columnsTail || ((routes.compactNt || std::max(params.m, params.n) >= 256) && std::min({ params.m, params.n, params.k }) <= 64))
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc | params.strideA | params.strideB | params.strideC) & 3u) == 0
        && cap.maxComputeSharedMemorySize >= 9216 && cap.maxComputeWorkGroupSize[0] >= 64 && params.m / 32 <= cap.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t panel32[] =
#include "gemm_batch_panel_spv.inc"
            ;
        static constexpr uint32_t panel64[] =
#include "gemm_batch_panel_index64_spv.inc"
            ;
        static constexpr ShaderBinary panel[] = { panel32, panel64 };
        const uint32_t variant = batchPanelRoute(params, routes.columnsTail, false);
        return dispatchBuffers(context, buffers, 3, panel, &params, sizeof(params), params.m / 32, ((params.n + 31) / 32) * params.batches, variant);
    }
    if (vendor == DeviceVendor::Amd)
    {
        if (auto result = tryAmdBatchStrip(context, buffers, params)) { return *result; }
    }
    // Minimize padding on unaligned attention products with short head dimensions.
    if (routes.attentionTail && context->preserveFloat32 && params.alpha != 0 && params.beta == 0 && params.m >= 64 && params.n >= 64 && params.m <= 4096 && params.n <= 4096 && params.k >= 16 && cap.maxComputeSharedMemorySize >= 6720 && cap.maxComputeWorkGroupInvocations >= 64 && cap.maxComputeWorkGroupSize[0] >= 64)
    {
        uint32_t mode = GEMM_NT_TAIL_WIDE_B, gx = 0, gy = 0;
        const bool alignedA = ((params.lda | params.strideA | params.aOffset) & 3u) == 0;
        const bool alignedB = ((params.ldb | params.strideB | params.bOffset) & 3u) == 0;
        const bool alignedC = ((params.ldc | params.strideC | params.cOffset) & 3u) == 0;
        if (params.transa == 1 && !params.transb && params.k % 16 == 0 && params.k <= 128 && params.m >= 128 && params.n >= 96 && alignedA && alignedB
            && (routes.deepTnTail || (params.k <= 64 && params.n >= 128 && uint64_t((params.m + 39) / 40) * ((params.n + 39) / 40) * 1600 < uint64_t((params.m + 31) / 32) * ((params.n + 31) / 32) * 1024)))
        {
            mode = GEMM_NT_TAIL_PACKED_TAIL;
            gx = (params.m + 39) / 40;
            gy = (params.n + 39) / 40;
        }
        if (!params.transa && params.transb <= 1 && params.k >= 128 && params.k <= 512 && cap.maxComputeSharedMemorySize >= 8256)
        {
            bool swap = params.transb && params.n % 64 == 0 && params.n <= 128 && params.m >= 128 && alignedB;
            uint32_t rows = swap ? params.n : params.m, cols = swap ? params.m : params.n;
            if (rows % 64 == 0 && rows <= 128 && cols >= 128 && cols <= 512 && (swap || (alignedA && alignedC)) && (cols + 39) / 40 * 40 < (cols + 31) / 32 * 32 && (params.transb || params.batches >= 256))
            {
                mode = params.transb ? GEMM_NT_TAIL_WIDE_DEPTH : GEMM_NT_TAIL_COLUMN_MAJOR;
                if (swap)
                {
                    mode = GEMM_NT_TAIL_SWAP_INPUTS;
                }
                gx = rows / 64;
                gy = (cols + 39) / 40;
                // Split the row tile to expose more work on small NT batches.
                if (params.transb && uint64_t(gx) * gy * params.batches <= 1360)
                {
                    mode = swap ? GEMM_NT_TAIL_HALF_PANEL_SWAP : GEMM_NT_TAIL_HALF_PANEL;
                    gx *= 2;
                }
            }
        }
        if (gx != 0 && gx <= cap.maxComputeWorkGroupCount[0] && uint64_t(gy) * params.batches <= cap.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t short32[] =
#include "gemm_batch_nt_tail_spv.inc"
                ;
            static constexpr uint32_t short64[] =
#include "gemm_batch_nt_tail_index64_spv.inc"
                ;
            static constexpr ShaderBinary code[] = { short32, short64 };
            vkdnnMemory_t io[] = { a, b, c, c };
            if (mode == GEMM_NT_TAIL_SWAP_INPUTS || mode == GEMM_NT_TAIL_HALF_PANEL_SWAP)
            {
                std::swap(io[0], io[1]);
            }
            return dispatchBuffers(context, io, 4, code, &params, sizeof(params), gx, gy * params.batches, mode);
        }
    }
    // Handle unaligned attention matrices without padding the full batch.
    if (params.alpha != 0 && params.beta == 0 && context->preserveFloat32 && params.transa + params.transb <= 1 && params.m >= 32 && params.n >= 32 && params.k >= 32 && std::max({ params.m, params.n, params.k }) <= 4096 && ((params.m | params.n | params.k) & 31u) != 0 && cap.maxComputeSharedMemorySize >= 6400)
    {
        const bool nt = params.transb != 0;
        const bool wideA = nt && params.m % 64 == 0 && (params.aOffset | params.lda | params.strideA | params.cOffset | params.ldc | params.strideC) % 4 == 0;
        const bool wideB = nt && params.n % 64 == 0 && (params.bOffset | params.ldb | params.strideB) % 4 == 0;
        // Read aligned NN or NT rows in vectors while masking the opposite panel.
        // For longer unaligned NN panels, pack complete 64-row blocks.
        // Smaller batches need enough columns to amortize edge masking.
        const bool longPanel = !nt && params.m % 64 == 0 && params.m <= 128 && params.n >= 128 && params.n <= 512 && params.k >= 128 && params.k <= 512
            && params.batches >= 32 && (params.batches >= 128 || params.n >= 256);
        const bool packedRows = !params.transa && !wideA && !wideB && params.m % 32 == 0 && ((params.n <= 64 && params.k <= 64) || longPanel) && (params.aOffset | params.lda | params.strideA | params.cOffset | params.ldc | params.strideC) % 4 == 0;
        const uint32_t rows = wideA ? 64 : 32;
        const uint32_t cols = (wideB && !wideA) || packedRows ? 64 : 32;
        uint32_t gx = (params.m + rows - 1) / rows;
        uint64_t gy = uint64_t((params.n + cols - 1) / cols) * params.batches;
        if (gx <= cap.maxComputeWorkGroupCount[0] && gy <= cap.maxComputeWorkGroupCount[1])
        {
            if (wideA || wideB || packedRows)
            {
                static constexpr uint32_t packed32[] =
#include "gemm_batch_nt_tail_spv.inc"
                    ;
                static constexpr uint32_t packed64[] =
#include "gemm_batch_nt_tail_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
                const bool first = wideA || packedRows;
                vkdnnMemory_t io[] = { first ? a : b, first ? b : a, c, c };
                uint32_t mode = wideA ? GEMM_NT_TAIL_WIDE_A : GEMM_NT_TAIL_WIDE_B;
                if (packedRows) { mode = params.transb ? GEMM_NT_TAIL_PACKED_NT : GEMM_NT_TAIL_PACKED_NN; }
                return dispatchBuffers(context, io, 4, packed, &params, sizeof(params), gx, uint32_t(gy), mode);
            }
            const bool small = params.m <= 64 && params.n <= 64 && params.k <= 64;
            const bool shortRows = params.m <= 64 && params.n >= 128 && params.k >= 128 && !nt && (params.transa != 0 || gx * gy < 512);
            if (small || shortRows || (nt && params.k >= 64) || std::max({ params.m, params.n, params.k }) > 256)
            {
                return dispatchBuffers(context, buffers, 3, gemmBatchTailSpirv, &params, sizeof(params), gx, uint32_t(gy), gemmBatchTailRoute(params.transa, params.transb));
            }
        }
    }
    if (params.n >= 128 && params.m >= 32 && params.k >= 32 && properties.limits.maxComputeSharedMemorySize >= 8320)
    {
        const uint32_t groupsX = (params.m + 31) / 32, groupsY = ((params.n + 31) / 32) * params.batches;
        const auto& limits = properties.limits;
        if (routes.preferTnTail)
        {
            return dispatchBuffers(context, buffers, 3, gemmBatchTailSpirv, &params, sizeof(params), groupsX, groupsY, gemmBatchTailRoute(params.transa, params.transb));
        }
        // The packed TN kernel targets short reductions with enough output tiles to fill the device.
        if (params.transa == 1 && params.transb == 0 && params.k <= 64 && uint64_t(groupsX) * groupsY >= 2048
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
            && groupsX <= limits.maxComputeWorkGroupCount[0] && groupsY <= limits.maxComputeWorkGroupCount[1])
        {
            if (((params.k | params.lda | params.ldb | params.strideA | params.strideB | params.aOffset | params.bOffset) & 1u) == 0)
            {
                if (((params.m | params.ldc | params.strideC | params.cOffset) & 1u) == 0)
                {
                    static constexpr uint32_t vectorEpilogue32[] =
#include "gemm_batched_tn_vec2_epilogue_spv.inc"
                        ;
                    static constexpr uint32_t vectorEpilogue64[] =
#include "gemm_batched_tn_vec2_epilogue_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary vectorEpilogue[] = { vectorEpilogue32, vectorEpilogue64 };
                    return dispatchBuffers(context, buffers, 3, vectorEpilogue, &params, sizeof(params), groupsX, groupsY);
                }
                static constexpr uint32_t vectorLoad32[] =
#include "gemm_batched_tn_vec2_load_spv.inc"
                    ;
                static constexpr uint32_t vectorLoad64[] =
#include "gemm_batched_tn_vec2_load_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary vectorLoad[] = { vectorLoad32, vectorLoad64 };
                return dispatchBuffers(context, buffers, 3, vectorLoad, &params, sizeof(params), groupsX, groupsY);
            }
            static constexpr uint32_t code32[] =
#include "gemm_batched_tn_row_pair_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "gemm_batched_tn_row_pair_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
        }
        if (params.transa == 0 && params.transb == 0 && uint64_t(groupsX) * groupsY >= 512)
        {
            static constexpr uint32_t code32[] =
#include "gemm_batched_nn_row_pair_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "gemm_batched_nn_row_pair_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
        }
        if (params.transa == 0 && params.transb == 1 && uint64_t(groupsX) * groupsY >= 512)
        {
            static constexpr uint32_t code32[] =
#include "gemm_batched_nt_row_pair_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "gemm_batched_nt_row_pair_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
        }
        return dispatchBuffers(context, buffers, 3, gemmBatchSpirv, &params, sizeof(params), groupsX, groupsY);
    }
    return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 15) / 16, ((params.n + 15) / 16) * params.batches);
}
}    //namespace vkdnn::gemm
