#include "convolution_routes_bf16.h"
#include "gemm_routes_bf16.h"
#include <cstdio>
#include <memory>

using namespace vkdnn;

int main()
{
    auto a = std::make_unique<vkdnnContext>();
    auto b = std::make_unique<vkdnnContext>();
    for (unsigned completed : { 0u, 1u, 2u })
    {
        for (auto error : { vkdnnSuccess, vkdnnErrorNotSupported, vkdnnErrorMemoryAllocation, vkdnnErrorInvalidValue, vkdnnErrorDeviceLost })
        {
            a->recordedWork = 17;
            RouteAttempt attempt;
            auto status = attempt.run(a->recordedWork, [&]
                {
                    for (unsigned stage = 0; stage < completed; ++stage) { ++a->recordedWork; }
                    return error;
                });
            if (status != error || attempt.canFallback(status) != (completed == 0 && error == vkdnnErrorNotSupported)) { return 20; }
        }
    }
    unsigned builds = 0;
    Bf16RouteCache<unsigned, 1> cache;
    auto build = [&]
    {
        return ++builds;
    };
    if (cache.lookup({ 0 }, build) != 1 || cache.lookup({ 0 }, build) != 1 || cache.lookup({ 1 }, build) != 2 || cache.lookup({ 0 }, build) != 3) { return 1; }

    auto& limits = a->properties.limits;
    limits.maxComputeWorkGroupCount[0] = limits.maxComputeWorkGroupCount[1] = 65535;
    limits.maxComputeWorkGroupInvocations = limits.maxComputeWorkGroupSize[0] = 256;
    limits.maxComputeSharedMemorySize = 65536;
    a->bf16CompactTile = a->pointDwSubgroupSupported = true;
    a->bf16WorkgroupDepth = 128;
    GemmParams g{};
    g.m = g.n = g.ldc = 128;
    g.k = g.lda = g.ldb = 1024;
    g.batches = 1;
    g.alpha = 1;
    if (bf16GemmPlan(a.get(), g).routes[0] != Bf16GemmRoute::Block || b->bf16GemmRoutes.valid) { return 2; }
    if (bf16GemmPlan(b.get(), g).routes[0] != Bf16GemmRoute::General) { return 3; }
    for (unsigned width : { 256u, 64u, 128u, 256u })
    {
        limits.maxComputeWorkGroupSize[0] = width;
        for (unsigned offset : { 0u, 1u, 8u })
        {
            g.aOffset = offset;
            for (float beta : { 0.f, 1.f, 0.f })
            {
                g.beta = beta;
                const auto fresh = makeBf16GemmPlan(a.get(), g);
                for (int repeat = 0; repeat < 2; ++repeat)
                {
                    const auto plan = bf16GemmPlan(a.get(), g);
                    if (plan.count != fresh.count || plan.routes != fresh.routes || plan.side != fresh.side || plan.squareParts != fresh.squareParts || plan.splitBatch != fresh.splitBatch) { return 4; }
                }
            }
        }
    }
    ConvolutionParams p{};
    p.n = p.groups = p.sh = p.sw = p.dh = p.dw = 1;
    p.c = p.fc = p.k = 64;
    p.kh = p.kw = 3;
    p.h = p.oh = 32;
    for (unsigned op : { unsigned(CONV_OP_DIRECT), unsigned(CONV_OP_DX), unsigned(CONV_OP_FILTER) })
    {
        p.op = op;
        for (unsigned w : { 31u, 32u, 33u, 32u })
        {
            p.w = p.ow = w;
            p.count = op == CONV_OP_FILTER ? p.fc * p.k * p.kh * p.kw : p.k * p.h * w;
            const auto fresh = makeBf16ConvPlan(p, a->bf16WorkgroupDepth, a->pointDwSubgroupSupported);
            for (int repeat = 0; repeat < 2; ++repeat)
            {
                auto plan = bf16ConvPlan(a.get(), p);
                if (plan.count != fresh.count || plan.routes != fresh.routes || plan.flags.plane != fresh.flags.plane || plan.flags.sites != fresh.flags.sites || plan.flags.rowWidth != fresh.flags.rowWidth) { return 5; }
            }
        }
    }
    if (b->bf16ConvRoutes.valid || !a->gemmRoutes.empty() || !a->convolutionRoutes.empty()) { return 6; }
    std::puts("PASS BF16 context isolation, hits, replacement and capability changes");
}
