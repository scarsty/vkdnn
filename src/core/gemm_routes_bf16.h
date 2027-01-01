#pragma once
#include "context_internal.h"
#include <cstdint>

namespace vkdnn
{
inline bool supportsBf16Block(vkdnn::ContextHandle context, const GemmParams& params, uint32_t side = 128, bool allowBatch = false, bool tailColumns = false, bool maskedDepth = false)
{
    const auto& limits = context->properties.limits;
    constexpr uint32_t depth = 32, padding = 8;
    const uint32_t panelBytes = 2 * side * (depth + padding) * sizeof(uint16_t);
    if (params.batches > 1 && (!allowBatch || (params.strideA | params.strideB) % 8 || params.strideC % 4 || uint64_t(params.batches) * ((params.n - 1) / side + 1) > limits.maxComputeWorkGroupCount[1])) { return false; }
    return limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128 && context->bf16CompactTile && context->pointDwSubgroupSupported && limits.maxComputeSharedMemorySize >= panelBytes && params.alpha == 1 && params.beta == 0 && params.m % side == 0 && (params.n % 16 == 0 || tailColumns) && (!params.transb || params.n % side == 0) && ((params.k % depth == 0 && params.k >= 384) || maskedDepth) && (params.aOffset | params.bOffset | params.lda | params.ldb) % 8 == 0 && (params.cOffset | params.ldc) % 4 == 0 && params.m / side <= limits.maxComputeWorkGroupCount[0] && (params.n - 1) / side < limits.maxComputeWorkGroupCount[1];
}

inline constexpr uint32_t bf16PanelDepth = 32;
inline Bf16GemmPlan makeBf16GemmPlan(ContextHandle context, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const uint64_t elements = uint64_t(params.m) * params.n;
    uint32_t side = params.m % 128 == 0 ? 128 : 96;
    // Smaller panels expose more parallel blocks for short reductions. They also
    // reduce cache contention when all three strides align on page boundaries.
    const bool compactGrid = elements >= 2097152 && params.k <= 1568 && ((!params.transa && !params.transb && params.m <= 768) || (params.transa && elements <= 3145728) || (params.transb && params.m >= 2048));
    const bool alignedGrid = elements >= 4194304 && params.k >= 2048 && params.k <= 4096 && (params.m | params.n | params.k) % 1024 == 0;
    const bool narrowGradient = params.transb && params.k >= 3072 && params.k < 8192 && elements >= 262144 && elements <= 327680;
    if (params.m % 64 == 0 && (compactGrid || alignedGrid || narrowGradient)) { side = 64; }
    // Additional K partitions let intermediate grids reuse 64x64 tiles
    // without leaving most SMs idle. The merge reads dense FP32 planes.
    uint32_t squareParts = 0;
    if (context->bf16CompactTile && context->bf16WorkgroupDepth >= 64 && params.k <= 4096
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        if (params.transa && !params.transb)
        {
            if (params.batches == 1 && params.n >= 64 && params.n <= 128 && params.k >= 768 && elements > 131072 && elements <= 524288)
            {
                squareParts = 6;
            }
            else if (params.batches > 1 && params.k >= 384 && params.k <= 768 && params.m >= 256 && params.n >= 256 && elements * params.batches >= 262144
                && elements <= 786432 / params.batches && params.strideC == uint64_t(params.ldc) * params.n) { squareParts = 3; }
        }
        if (!params.transa && !params.transb && params.batches == 1 && params.n % 64 && params.k >= 1280 && params.k <= 2048 && elements >= 524288 && elements <= 1048576) { squareParts = 3; }
        if (params.transa && !params.transb && params.batches == 1 && params.n % 64 && params.n >= 64 && params.k >= 3072 && elements <= 131072 && context->bf16WorkgroupDepth >= 128) { squareParts = 16; }
        if (!params.transa && params.transb && params.batches == 1 && elements >= 1048576 && elements < 1572864 && params.k >= 3072)
        {
            squareParts = 4;
        }
    }
    if (context->isNvidiaVendor() && context->bf16WorkgroupDepth >= 64 && context->bf16CompactTile && params.batches == 1 && !params.transa && params.transb && params.k >= 1536 && params.k <= 2048 && elements > 131072 && elements <= 196608 && params.m % 64 == 0 && params.n % 64 == 0 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256) { squareParts = 12; }
    // Keep each compact accumulator short. Long reductions need the bounded-depth panels below.
    const bool splitBatch = context->bf16CompactTile && params.batches >= 1 && params.k >= 480 && params.k <= 8192
        && (params.batches > 1 || params.k <= 2048 || elements <= 16384) && (params.k >= 1024 || params.transa || (context->isNvidiaVendor() && params.batches == 1 && params.transb && params.m <= 32 && params.k >= 768) || (params.k % 64 != 0 && params.k < 768))
        && (params.batches == 1 || uint64_t(params.ldc) * params.n == params.strideC) && elements <= 131072 / params.batches
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256;
    // Use a smaller output tile when a 64-wide panel would leave most of the
    // workgroup idle or the grid cannot fill the device.
    const uint64_t grid = uint64_t((params.m - 1) / 64 + 1) * ((params.n - 1) / 64 + 1) * params.batches;
    const bool shortBatch = params.batches > 1 && grid <= 64 && params.k <= 512;

    // Use the entire batch to size NN panels. Smaller grids need more independent tiles.
    const uint64_t outputTiles = elements / (128 * 128) * params.batches;
    const bool denseNn = context->isNvidiaVendor() && !params.transa && !params.transb
        && (params.m | params.n) % 128 == 0 && params.k >= 512
        && (params.batches > 1 ? outputTiles >= 24 : (outputTiles >= 96 && outputTiles < 240) || elements >= 16777216);
    if (denseNn) { side = outputTiles < 224 ? 64 : 128; }
    // Split aligned gradients when 64x64 output tiles alone underfill the GPU.
    const bool compactProduct = context->isNvidiaVendor() && params.batches == 1 && params.transa != params.transb
        && elements >= 36ull * 64 * 64 && elements <= 144ull * 64 * 64 && params.k >= 768
        && (params.transa || elements >= 64ull * 64 * 64) && params.k <= 2560
        && (params.m | params.n) % 64 == 0 && params.k % 32 == 0;
    const bool tailColumns = context->isNvidiaVendor() && params.batches == 1 && !params.transb && params.m % 64 == 0
        && params.n % 16 && params.n >= 128 && params.n <= 768 && params.k >= 512 && params.k <= 8192
        && elements >= 131072 && (params.transa || elements <= 327680 || (params.n >= 512 && elements <= 1048576)) && (grid < 320 || params.k >= 4096);
    const bool shortNt = context->isNvidiaVendor() && !params.transa && params.transb && params.batches == 1
        && (params.m | params.n) % 64 == 0 && params.k % 32 && params.k >= 192 && params.k < 768 && grid >= 64 && grid <= 160;
    const bool smallTt = context->isNvidiaVendor() && params.transa && params.transb && params.batches == 1
        && (params.m | params.n) % 32 == 0 && params.n <= 128 && grid >= 24 && grid <= 64 && params.k >= 1024 && params.k <= 4096;
    if (smallTt) { side = 32; }
    if (shortNt) { side = params.k < 256 ? 32 : 64; }
    const bool largeTn = context->isNvidiaVendor() && params.batches == 1 && params.transa && !params.transb && params.k > 4096 && params.k <= 6144 && (params.m | params.n) % 256 == 0 && params.n >= params.m && grid >= 768 && grid <= 1024;
    const bool shortNn = context->isNvidiaVendor() && params.batches == 1 && !params.transa && !params.transb
        && (params.m | params.n) % 128 == 0 && grid >= 128 && grid <= 160 && params.k >= 384 && params.k <= 768;
    if (shortNn || largeTn || compactProduct || tailColumns) { side = 64; }
    if (tailColumns && params.transa && params.n >= 512 && params.m % 128 == 0 && grid >= 256 && grid <= 320 && params.k >= 4096) { side = 128; }
    Bf16GemmPlan plan{ elements, grid, side, squareParts, narrowGradient || shortNn || compactProduct || tailColumns || shortNt || smallTt, splitBatch };
    if (supportsBf16Block(context, params, side, denseNn, tailColumns, shortNt))
    {
        plan.routes[plan.count++] = denseNn ? Bf16GemmRoute::DenseBlock : Bf16GemmRoute::Block;
    }
    // Eight subgroups share one 16x16 tile. Larger output grids favor the
    // workgroup kernels, which reuse more inputs across output elements.
    constexpr uint32_t fragment = 16;
    const uint32_t warpBudget = ((params.k <= 96 && !params.transb) || (params.transa && !params.transb && params.n <= 64 && params.k <= 256)) ? 65536 : 32768;
    const bool fullFragments = (params.m | params.n | params.k) % fragment == 0 && (params.lda | params.ldb) % 8 == 0;
    const uint32_t maxReduction = fullFragments ? 2048 : 1024;
    if (context->bf16CompactTile && elements <= warpBudget / params.batches && params.k <= maxReduction
        && (params.m - 1) / fragment < limits.maxComputeWorkGroupCount[0] && uint64_t((params.n - 1) / fragment + 1) * params.batches <= limits.maxComputeWorkGroupCount[1]
        && (params.aOffset | params.bOffset) % 8 == 0 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256
        && (params.batches == 1 || ((params.strideA | params.strideB) % 8 == 0 && params.strideC % 4 == 0)))
    {
        plan.routes[plan.count++] = Bf16GemmRoute::Warp;
        return plan;
    }
    // Reuse A across a wide TN panel only if the smaller grid can still
    // occupy the device without another partial matrix and reduction pass.
    if (context->bf16WorkgroupDepth >= 128 && params.transa && !params.transb && params.batches == 1
        && params.n >= 128 && (params.n <= 256 || (params.n >= 8192 && params.k >= 2048)) && params.m % 64 == 0 && params.k >= 1024 && params.k <= 4096
        && elements >= 384ull * 64 * 128 && (params.aOffset | params.bOffset) % 8 == 0 && params.cOffset % 4 == 0
        && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 128 < limits.maxComputeWorkGroupCount[1])
    {
        plan.routes[plan.count++] = Bf16GemmRoute::WideTn;
        return plan;
    }
    if (context->bf16WorkgroupDepth >= 32 && !params.transa && params.transb && params.batches == 1 && params.k <= 160 && params.m % 64 == 0 && params.m >= 512 && params.n >= 256 && elements >= 524288 && elements <= 786432)
    {
        plan.routes[plan.count++] = Bf16GemmRoute::ShallowNt;
        return plan;
    }
    // Specialize the TN layout for projections with enough independent output
    // tiles. Avoid fully unrolling large reductions on narrow or very tall grids.
    if (context->bf16WorkgroupDepth >= 64 && params.batches == 1 && params.transa && !params.transb
        && elements >= 262144 && params.k >= 512 && params.k <= 4096 && params.k % 64 == 0 && params.m % 64 == 0 && params.n >= 128
        && ((params.m <= 1536 && params.n >= 512 && params.k <= 3072 && (params.m <= 1024 || params.n <= 4096)) || (params.n <= 256 && elements >= 1048576 && elements <= 2097152))
        && (params.lda | params.ldb | params.aOffset | params.bOffset) % 8 == 0 && (params.ldc | params.cOffset) % 4 == 0
        && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 64 < limits.maxComputeWorkGroupCount[1])
    {
        plan.routes[plan.count++] = Bf16GemmRoute::SingleTn;
        return plan;
    }
    if (context->bf16WorkgroupDepth >= 128 && params.batches == 1 && !params.transa && params.transb && elements >= 1572864 && elements <= 2097152 && params.k >= 2048 && params.k <= 4096 && (params.m | params.n) % 128 == 0 && (params.aOffset | params.bOffset) % 8 == 0 && params.cOffset % 4 == 0)
    {
        plan.routes[plan.count++] = Bf16GemmRoute::StaticNt;
        return plan;
    }
    if (!squareParts && context->bf16WorkgroupDepth >= 64 && params.batches == 1 && !params.transa && params.transb
        && elements >= 524288 && elements <= 2097152 && params.k >= 512 && params.k <= 4096 && (params.m | params.n) % 64 == 0
        && (params.k <= 2048 || elements >= 1048576)
        && (params.lda | params.ldb | params.aOffset | params.bOffset) % 8 == 0 && (params.ldc | params.cOffset) % 4 == 0
        && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1])
    {
        plan.routes[plan.count++] = Bf16GemmRoute::SingleNt;
        return plan;
    }
    if (context->bf16WorkgroupDepth >= 128 && params.batches == 1 && !params.transa && params.transb
        && elements >= 2097152 && params.k >= 1024 && params.k <= 8192 && params.m % 128 == 0 && params.n % 64 == 0
        && (params.aOffset | params.bOffset | params.lda | params.ldb) % 8 == 0 && (params.cOffset | params.ldc) % 4 == 0
        && params.m / 128 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1])
    {
        plan.routes[plan.count++] = Bf16GemmRoute::StaticNt;
        return plan;
    }
    if (!squareParts && !splitBatch && context->bf16WorkgroupDepth && params.batches == 1 && params.k >= 1024 && params.k % bf16PanelDepth == 0
        && (params.k >= 8192 || (params.k >= 3072 && (elements <= 655360 || (params.k >= 4096 && params.transb && !params.transa))) || (params.k >= 1536 && elements <= 131072) || elements <= 16384) && elements <= uint64_t(limits.maxComputeWorkGroupCount[0]) * 32
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        plan.routes[plan.count++] = Bf16GemmRoute::Split;
    }
    if (context->bf16CompactTile && (squareParts || splitBatch || shortBatch || std::min(params.m, params.n) <= 32 || (grid <= 64 && (params.transa || params.transb || params.m % 64 || params.n % 64))))
    {
        plan.routes[plan.count++] = Bf16GemmRoute::Compact;
    }
    plan.routes[plan.count++] = Bf16GemmRoute::General;
    return plan;
}

inline Bf16GemmPlan bf16GemmPlan(ContextHandle context, const GemmParams& p)
{
    const auto& limits = context->properties.limits;
    // Block eligibility tests only these two scalar predicates. Dispatch still gets the actual values.
    return context->bf16GemmRoutes.lookup({ p.m, p.n, p.k, p.lda, p.ldb, p.ldc, p.transa, p.transb,
                                              p.aOffset, p.bOffset, p.cOffset, uint32_t(p.alpha == 1), uint32_t(p.beta == 0),
                                              p.strideA, p.strideB, p.strideC, p.batches,
                                              context->bf16WorkgroupDepth, uint32_t(context->bf16CompactTile), uint32_t(context->pointDwSubgroupSupported),
                                              limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0], limits.maxComputeSharedMemorySize,
                                              limits.maxComputeWorkGroupCount[0], limits.maxComputeWorkGroupCount[1] },
        [&]
        {
            return makeBf16GemmPlan(context, p);
        });
}
}    // namespace vkdnn
