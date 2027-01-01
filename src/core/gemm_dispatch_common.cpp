#include "convolution_dispatch.h"
#include "gemm_dispatch.h"
#include "route_measurement.h"
using namespace vkdnn;
uint32_t vkdnn::batchPanelRoute(const GemmParams& p, bool tail, bool wide)
{
    if (p.transa) { return GEMM_BATCH_PANEL_TRANSPOSE_A; }
    if (p.transb) { return GEMM_BATCH_PANEL_TRANSPOSE_B; }
    if (tail) { return GEMM_BATCH_PANEL_COLUMN_TAIL; }
    return wide ? GEMM_BATCH_PANEL_WIDE : GEMM_BATCH_PANEL_NORMAL;
}

static uint32_t splitNarrowRoute(const GemmParams& p, bool compact)
{
    if (p.transa && p.transb) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_AB : SPLIT_NARROW_TRANSPOSE_AB; }
    if (p.transa) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_A : SPLIT_NARROW_TRANSPOSE_A; }
    if (p.transb) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_B : SPLIT_NARROW_TRANSPOSE_B; }
    return compact ? SPLIT_NARROW_COMPACT : SPLIT_NARROW_NORMAL;
}

static uint32_t directNarrowRoute(const GemmParams& p, bool vectorLoad)
{
    if (p.transa && p.transb) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_AB : SPLIT_NARROW_DIRECT_TRANSPOSE_AB; }
    if (p.transa) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_A : SPLIT_NARROW_DIRECT_TRANSPOSE_A; }
    if (p.transb) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_B : SPLIT_NARROW_DIRECT_TRANSPOSE_B; }
    return vectorLoad ? SPLIT_NARROW_VECTOR : SPLIT_NARROW_DIRECT;
}

uint32_t vkdnn::gemmBatchTailRoute(uint32_t transa, uint32_t transb)
{
    if (transa != 0 && transb != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_AB; }
    if (transa != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_A; }
    if (transb != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_B; }
    return GEMM_BATCH_TAIL_NORMAL;
}

bool vkdnn::useThinBatchedGemm(ContextHandle context, const GemmParams& p)
{
    return classifyBatchGemm(deviceVendorFromId(context->properties.vendorID), context->preserveFloat32, p).thin;
}

static constexpr uint32_t ntDoubleBuffer32[] =
#include "gemm_nt_double_buffer_spv.inc"
    ;
static constexpr uint32_t ntDoubleBuffer64[] =
#include "gemm_nt_double_buffer_index64_spv.inc"
    ;
const vkdnn::ShaderBinary ntDoubleBuffer[] = { ntDoubleBuffer32, ntDoubleBuffer64 };

static constexpr uint32_t scalarPanel32[] =
#include "gemm_scalar_panel_spv.inc"
    ;
static constexpr uint32_t scalarPanel64[] =
#include "gemm_scalar_panel_index64_spv.inc"
    ;
const ShaderBinary vkdnn::scalarPanel[] = { scalarPanel32, scalarPanel64 };

static constexpr uint32_t gemmEdgePanel32[] =
#include "gemm_edge_panel_spv.inc"
    ;
static constexpr uint32_t gemmEdgePanel64[] =
#include "gemm_edge_panel_index64_spv.inc"
    ;
static constexpr ShaderBinary gemmEdgePanel[] = { gemmEdgePanel32, gemmEdgePanel64 };

static vkdnnError_t splitEdgeGemm(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& p, uint32_t slices, uint32_t tileRows)
{
    static constexpr uint32_t code32[] =
#include "gemm_split_edge_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "gemm_split_edge_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    const uint32_t batches = std::max(1u, p.batches);
    const uint32_t elements = p.m * p.n * batches;
    const auto status = reservePartial(context, size_t(elements) * slices * sizeof(float), PartialPolicy::KeepExisting);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->convolutionPartial;
    vkdnnMemory_t inputs[] = { a, b, scratch };
    const uint32_t work[] = { p.m, p.n, p.k, p.lda, p.ldb, p.aOffset, p.bOffset, slices, p.strideA, p.strideB, batches };
    const bool scalarRows = !p.transa && ((p.m | p.lda | p.aOffset | p.strideA) & 3u) != 0;
    uint32_t variant = GEMM_PANEL_NORMAL;
    if (p.transa && p.transb) { variant = GEMM_PANEL_TRANSPOSE_AB; }
    else if (p.transa) { variant = GEMM_PANEL_TRANSPOSE_A; }
    else if (p.transb) { variant = GEMM_PANEL_TRANSPOSE_B; }
    vkdnnError_t result;
    if (tileRows == 64)
    {
        const auto edge = context->isNvidiaVendor() ? classifyNvidiaEdge(p, slices) : NvidiaEdgePlan{};
        if (edge.packed) { variant = GEMM_PANEL_PACKED_TRANSPOSE_B; }
        const bool thin = edge.thin;
        if (thin) { variant = p.transa ? GEMM_PANEL_THIN_TT : GEMM_PANEL_THIN_NT; }
        auto stage = p;
        stage.cOffset = 0;
        stage.strideC = p.m * p.n;
        stage.ldc = p.m;
        const uint32_t fullTiles = (p.m | p.n) % 64 == 0 ? 64 : 0;
        const uint32_t extent = thin ? ((p.k - 1) / (16 * slices) + 1) * 16 : fullTiles;
        result = dispatchBuffers(context, inputs, 3, gemmEdgePanel, &stage, sizeof(stage), thin ? (p.m + 31) / 32 : (p.m + 63) / 64, ((p.n + 63) / 64) * slices * batches, variant, nullptr, slices, p.m > 96 && p.m < 128 && !p.transa && p.lda == p.m && !thin ? p.m : extent, false, thin && p.k % (16 * slices) != 0 ? p.k : 0);
    }
    else
    {
        if (scalarRows) { variant += GEMM_PANEL_SCALAR_ROWS; }
        result = dispatchBuffers(context, inputs, 3, code, work, sizeof(work), (p.m + 127) / 128, ((p.n + 63) / 64) * slices * batches, variant, nullptr,
            scalarRows && p.m > 96 && p.m <= 128 && p.n % 64 == 0 && p.lda == p.m ? p.m : 0);
    }
    if (result != vkdnnSuccess) { return result; }
    auto merge = p;
    merge.n *= batches;
    merge.transa = GEMM_MERGE_VECTOR_SUM;
    merge.transb = slices;
    vkdnnMemory_t outputs[] = { scratch, c };
    if (p.ldc != p.m)
    {
        return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 255) / 256, 1, 0, nullptr, slices);
    }
    // Short splits stream the planes once. Long splits use four independent reductions.
    if (slices >= 32 && (elements + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        merge.transa = GEMM_MERGE_PARALLEL_SUM;
        return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 63) / 64, 1);
    }
    return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 255) / 256, 1, slices >= 2 && slices <= 4 ? slices : 0);
}

vkdnnError_t vkdnn::splitNarrowGemm(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const uint32_t splitBatches = std::max(params.batches, 1u);
    const uint64_t outputCount = uint64_t(params.m) * params.n;
    const bool rowVector = params.m == 4 && !params.transa && params.transb && params.lda == 4 && ((params.aOffset | params.strideA) & 3u) == 0;
    const bool compact = params.m <= 32 && params.n <= 32;
    const uint32_t tileRows = compact ? 32 : 64;
    uint32_t tileCols = compact ? 16 : 32;
    if (rowVector) { tileCols = 128; }
    const uint32_t gx = (params.m - 1) / tileRows + 1, gy = (params.n - 1) / tileCols + 1;
    const uint64_t grid = uint64_t(gx) * gy * splitBatches;
    // Very small grids need more independent reductions to occupy a full wave.
    const uint64_t maxSlices = grid <= 4 && params.k >= 4096 ? 128 : 48;
    const uint32_t target = uint32_t(std::clamp(680 / grid, uint64_t(2), maxSlices));
    const uint32_t depth = (params.k + target * 32 - 1) / (target * 32) * 32;
    const uint32_t slices = (params.k - 1) / depth + 1;
    const uint64_t elements = outputCount * splitBatches;
    const uint64_t bytes = elements * slices * sizeof(float);
    if (slices > 1 && bytes <= std::min<uint64_t>(limits.maxStorageBufferRange, 64ull * 1024 * 1024)
        && gx <= limits.maxComputeWorkGroupCount[0] && uint64_t(gy) * splitBatches * slices <= limits.maxComputeWorkGroupCount[1]
        && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
    {
        if (auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext); status == vkdnnSuccess)
        {
            static constexpr uint32_t narrow32[] =
#include "gemm_split_narrow_spv.inc"
                ;
            static constexpr uint32_t narrow64[] =
#include "gemm_split_narrow_index64_spv.inc"
                ;
            static constexpr ShaderBinary narrow[] = { narrow32, narrow64 };
            auto scratch = context->convolutionPartial;
            vkdnnMemory_t io[] = { a, b, scratch };
            const uint32_t push[] = { params.m, params.n, params.k, params.lda, params.ldb,
                params.aOffset, params.bOffset, params.strideA, params.strideB, depth, 0, 0 };
            const uint32_t variant = splitNarrowRoute(params, compact);
            auto result = dispatchBuffers(context, io, 3, narrow, push, sizeof(push), gx, gy * splitBatches * slices, variant, nullptr, rowVector, splitBatches == 1 && !params.transa && params.transb && params.ldc != params.m && params.m % 64 == 0 && params.k % depth == 0 && params.n <= 32 ? depth : 0);
            if (result != vkdnnSuccess) { return result; }
            auto merge = params;
            if (params.ldc != params.m)
            {
                vkdnnMemory_t output[] = { scratch, c };
                return dispatchBuffers(context, output, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1, 0, nullptr, slices);
            }
            merge.transa = GEMM_MERGE_COLUMN_SUM;
            merge.transb = slices;
            merge.m = uint32_t(outputCount);
            merge.n = splitBatches;
            vkdnnMemory_t out[] = { scratch, c };
            return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
        }
        else if (status != vkdnnErrorNotSupported) { return status; }
    }
    return vkdnnErrorNotSupported;
}

// TN panels share the same split and merge protocol on both vendors.
vkdnnError_t splitTn(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params, uint32_t tiles, uint32_t parts, bool& dispatched, bool wide)
{
    const auto& limits = context->properties.limits;
    const uint64_t elements = uint64_t(params.m) * params.n;
    const size_t bytes = size_t(elements) * parts * sizeof(float);
    if (bytes <= limits.maxStorageBufferRange && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
    {
        if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess)
        {
            return err;
        }
        if (auto scratch = context->convolutionPartial)
        {
            auto g = params;
            g.cOffset = 0;
            vkdnnMemory_t io[] = { a, b, scratch };
            dispatched = true;
            vkdnnError_t status;
            if (wide)
            {
                static constexpr uint32_t wide32[] =
#include "gemm_tn_double_buffer_spv.inc"
                    ;
                static constexpr uint32_t wide64[] =
#include "gemm_tn_double_buffer_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary widePanel[] = { wide32, wide64 };
                g.strideA = params.k;
                g.k = (params.k + 16 * parts - 1) / (16 * parts) * 16;
                status = dispatchBuffers(context, io, 3, widePanel, &g, sizeof(g), params.m / 256, tiles * parts);
            }
            else
            {
                g.k /= parts;
                status = dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &g, sizeof(g), params.m / 128, tiles * parts, GEMM_TN_SQUARE_WIDE_WRITE);
            }
            if (status != vkdnnSuccess)
            {
                return status;
            }
            auto merge = params;
            merge.transa = GEMM_MERGE_VECTOR_SUM;
            merge.transb = parts;
            vkdnnMemory_t out[] = { scratch, c };
            return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
        }
    }
    return vkdnnSuccess;
}

vkdnnError_t tryVendorPanelGemmRoutes(
    ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c,
    const GemmParams& params, const GemmRoutePolicy& policy)
{
    const auto& limits = context->properties.limits;
    // TT and pitched views can use scalar tile loads without packing the inputs.
    const bool tt = params.transa && params.transb;
    const bool compactTN = params.transa && !params.transb && params.batches <= 1 && params.m % 64 == 0 && params.n % 64 == 0 && params.k >= 1024 && params.k <= 2048 && uint64_t(params.m) * params.n >= 131072 && uint64_t(params.m) * params.n <= 196608;
    const bool shortTailNT = (params.batches <= 1 && params.k % 16 && params.transb && !params.transa && params.m % 128 == 0 && params.n % 128 == 0 && params.k >= 160 && params.k <= 256);
    const bool pitched = ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc | params.strideA | params.strideB | params.strideC) & 3u) != 0 || params.ldc != params.m;
    if (context->preserveFloat32 && params.alpha == 1 && params.beta == 0 && a != c && b != c
        && (tt || pitched || (policy.ntPanels && (shortTailNT || compactTN))) && std::min(params.m, params.n) >= 16 && params.k >= 16 && params.k <= 16384
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 8192)
    {
        const uint32_t batchCount = std::max(params.batches, 1u);
        const uint32_t gx = (params.m - 1) / 64 + 1;
        const uint64_t gy = uint64_t((params.n - 1) / 64 + 1) * batchCount;
        if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { a, b, c };
            const uint64_t grid = gx * gy;
            const uint64_t elements = uint64_t(params.m) * params.n * batchCount;
            // Short reductions need more independent groups. Deep reductions can amortize more partial planes.
            uint32_t depth = 64, maxParts = 32;
            if (batchCount == 1 && grid <= 64)
            {
                if (params.k >= 4096 && grid <= 16 && !params.transa)
                {
                    maxParts = 80;
                    depth = 96;
                }
                else if (params.k >= 96 && params.k <= 320 && (tt || (params.transb && params.k >= 160) || grid <= 4)) { depth = grid <= 4 ? 16 : 32; }
                else if (!params.transa && params.transb && params.m < 64) { depth = 32; }
            }
            if (!params.transa && params.transb && params.n <= 64 && params.n % 64 == 0 && params.k >= 96 && params.k <= 160 && grid <= 48) { depth = 16; }
            if (!params.transa && !params.transb && grid <= 32 && params.k >= 256 && params.k <= 512) { depth = 32; }
            if (params.m <= 32 && params.transb && params.n % 64 == 0 && params.k % 32 == 0 && batchCount == 1 && grid <= 48)
            {
                depth = params.k <= 1024 ? 32 : 64;
                maxParts = 32;
            }
            uint32_t budget = 768;
            if (params.m <= 32 && params.transb && params.n % 64 == 0 && params.k % 512 == 0 && batchCount == 1 && grid <= 32) { budget = 1024; }
            // Distribute the final partial slab instead of extending every slice.
            if (tt && params.k >= 256 && params.k <= 288 && grid <= 32) { depth = 28; }
            const uint32_t parts = std::min({ maxParts, uint32_t(budget / grid), params.k / depth });
            if (parts > 1 && gy * parts <= limits.maxComputeWorkGroupCount[1] && elements * parts <= 4194304
                && (batchCount == 1 || params.strideC == uint64_t(params.ldc) * params.n)
                && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
            {
                // Narrow partials are batch-major. Pitched merges consume a single batch.
                if (batchCount == 1 && params.n <= 32 && params.m >= 64 && !params.transa && params.transb && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float))
                {
                    const auto narrow = splitNarrowGemm(context, a, b, c, params);
                    if (narrow != vkdnnErrorNotSupported) { return narrow; }
                }
                const auto status = splitEdgeGemm(context, a, b, c, params, parts, 64);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            uint32_t mode = GEMM_PANEL_NORMAL;
            if (tt) { mode = GEMM_PANEL_TRANSPOSE_AB; }
            else if (params.transa) { mode = GEMM_PANEL_TRANSPOSE_A; }
            else if (params.transb) { mode = GEMM_PANEL_TRANSPOSE_B; }
            return dispatchBuffers(context, io, 3, gemmEdgePanel, &params, sizeof(params), gx, uint32_t(gy), mode, nullptr, 1, (params.m | params.n) % 64 == 0 ? 64 : 0);
        }
    }
    return vkdnnErrorNotSupported;
}

vkdnnError_t vkdnn::gemmBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    if (vendor != DeviceVendor::Amd && vendor != DeviceVendor::Nvidia) { return gemmDefault(context, a, b, c, params); }
    const auto policy = gemmRoutePolicy(vendor);
    const auto special = policy.ntPanels ? tryNvidiaSpecialGemmRoutes(context, a, b, c, params, policy) : tryVendorPanelGemmRoutes(context, a, b, c, params, policy);
    if (special != vkdnnErrorNotSupported) { return special; }

    if (policy.ntPanels)
    {
        if (auto packed = tryNvidiaPackedGemm(context, a, b, c, params)) { return *packed; }
    }
    if (!context->preserveFloat32 || params.alpha != 1 || params.beta != 0
        || params.transa + params.transb > 1 || params.m < policy.minOutput || params.n < policy.minOutput || params.k < policy.minDepth || a == c || b == c)
    {
        return gemmDefault(context, a, b, c, params);
    }

    const auto flags = classifyCommonGemmRoutes(limits, context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c, params, policy);
    const uint32_t batches = flags.batches;
    const auto routes = makeMainGemmCandidates(flags);
    if (routes.count == 1 || flags.elements > std::min<uint64_t>(limits.maxStorageBufferRange / sizeof(float), 16 * 1024 * 1024u))
    {
        return gemmDefault(context, a, b, c, params);
    }

    return measuredGemm(context, { MEASURED_GEMM_BATCHED, params.m, params.n, params.k, params.lda, params.ldb, params.ldc, params.transa, params.transb, params.strideA, params.strideB, params.strideC, batches, params.aOffset & 3u, params.bOffset & 3u, params.cOffset & 3u, uint32_t(context->asynchronous), uint32_t(flags.splitEdge), uint32_t(flags.narrowSplit) }, c, params.cOffset, size_t(flags.elements) * sizeof(float), false, routes, [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
        {
            auto p = params;
            p.cOffset = uint32_t(offset);
            vkdnnMemory_t io[] = { a, b, out };
            const auto choice = plan.algorithm;
            if (choice == GemmAlgorithm::Default) { return gemmDefault(context, a, b, out, p); }
            if (choice == GemmAlgorithm::ScalarPanel)
            {
                uint32_t route = GEMM_PANEL_SCALAR_ROWS;
                if (p.transa && p.transb) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_AB; }
                else if (p.transa) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_A; }
                else if (p.transb) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_B; }
                return dispatchBuffers(context, io, 3, scalarPanel, &p, sizeof(p), flags.scalarX, flags.scalarY * flags.batches, route);
            }
            if (choice == GemmAlgorithm::VectorPanel)
            {
                static constexpr uint32_t code32[] =
#include "gemm_batch_panel_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_batch_panel_index64_spv.inc"
                    ;
                static constexpr ShaderBinary code[] = { code32, code64 };
                const uint32_t variant = batchPanelRoute(p, (p.n & 31u) != 0, true);
                return dispatchBuffers(context, io, 3, code, &p, sizeof(p), flags.panelX, flags.panelY * flags.batches, variant);
            }
            if (choice == GemmAlgorithm::EdgePanel)
            {
                uint32_t route = GEMM_PANEL_NORMAL;
                if (p.transa && p.transb) { route = GEMM_PANEL_TRANSPOSE_AB; }
                else if (p.transa) { route = GEMM_PANEL_TRANSPOSE_A; }
                else if (p.transb) { route = GEMM_PANEL_TRANSPOSE_B; }
                // A full K slab permits vector loads even when the transposed input ends on a partial row tile.
                if (policy.packedEdge && supportsAmdPackedEdge(p))
                {
                    if (p.transa) { route = GEMM_PANEL_PACKED_TRANSPOSE_A; }
                    else if (p.m % 64 == 0 && ((p.cOffset | p.ldc | p.strideC) & 3u) == 0) { route = GEMM_PANEL_PACKED; }
                }
                return dispatchBuffers(context, io, 3, gemmEdgePanel, &p, sizeof(p), flags.edgeX, flags.edgeY * flags.batches, route, nullptr, 1, (p.m | p.n) % 64 == 0 ? 64 : 0);
            }
            if (choice == GemmAlgorithm::SplitEdge)
            {
                const auto status = splitEdgeGemm(context, a, b, out, p, plan.slices, plan.columns);
                if (status == vkdnnErrorNotSupported && out == c) { return gemmDefault(context, a, b, out, p); }
                return status;
            }
            if (choice == GemmAlgorithm::MaskedBatch || choice == GemmAlgorithm::MaskedVector)
            {
                static constexpr uint32_t tile32[] =
#include "gemm_split_narrow_spv.inc"
                    ;
                static constexpr uint32_t tile64[] =
#include "gemm_split_narrow_index64_spv.inc"
                    ;
                static constexpr ShaderBinary tile[] = { tile32, tile64 };
                const uint32_t work[] = { p.m, p.n, p.k, p.lda, p.ldb,
                    p.aOffset, p.bOffset, p.strideA, p.strideB, p.k, p.cOffset, p.strideC };
                return dispatchBuffers(context, io, 3, tile, work, sizeof(work), (p.m - 1) / 64 + 1,
                    ((p.n - 1) / 32 + 1) * flags.batches, directNarrowRoute(p, choice == GemmAlgorithm::MaskedVector));
            }
            if (choice == GemmAlgorithm::SplitNarrow)
            {
                return splitNarrowGemm(context, a, b, out, p);
            }
            if (choice != GemmAlgorithm::PerBatch) { return vkdnnErrorNotSupported; }
            p.batches = 1;
            for (uint32_t batch = 0; batch < flags.batches; ++batch)
            {
                const auto status = gemmDefault(context, a, b, out, p);
                if (status != vkdnnSuccess) { return status; }
                p.aOffset += params.strideA;
                p.bOffset += params.strideB;
                p.cOffset += params.strideC;
            }
            return vkdnnSuccess;
        },
        16, -1, true);
}
