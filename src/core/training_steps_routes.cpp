#include "training_steps_routes.h"
#include "context_internal.h"
namespace vkdnn
{
bool supportsNarrowExpertPanels(ContextHandle context)
{
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    return vendor == DeviceVendor::Nvidia || vendor == DeviceVendor::Amd;
}
Bf16StepPlan planBf16Step(ContextHandle context, const StepParams& p)
{
    const uint32_t count = p.op == TrainingStep::addBroadcastGrad ? p.groupSize * p.inner : p.rows;
    uint32_t perGroup = 128;
    // The four-row reduction requires 32 lanes. Other widths use one full row per invocation.
    if (p.op <= TrainingStep::norm && p.inner == 1 && context->softmaxSubgroupSupported) { perGroup = 4; }
    if (p.op == TrainingStep::addBroadcastGrad && p.rows * p.width >= 32)
    {
        perGroup = count >= 8192 ? 16 : 4;
    }
    if (p.op == TrainingStep::addBroadcast && ((p.rows | p.offset[0] | p.offset[2]) % 4 == 0)) { perGroup *= 4; }
    if (p.op == TrainingStep::accumulate && ((p.rows | p.offset[0] | p.offset[1]) % 4 == 0)) { perGroup *= 4; }
    if (p.op == TrainingStep::swiglu && p.offset[0] % 8 == 0 && (p.rows | p.offset[1]) % 4 == 0) { perGroup *= 4; }
    const uint32_t groups = (count - 1) / perGroup + 1;
    return { groups, perGroup, p.op == TrainingStep::addBroadcast ? p.inner : p.width };
}

Bf16StepDispatch planBf16Dispatch(ContextHandle context, const StepParams& p, Bf16StepKernel kernel, uint32_t groups)
{
    const auto& limits = context->properties.limits;
    const uint32_t maxX = limits.maxComputeWorkGroupCount[0];
    if (!maxX) { return {}; }
    if (kernel == Bf16StepKernel::Expert)
    {
        if (!context->bf16WorkgroupDepth || limits.maxComputeSharedMemorySize < 64 * 64 * sizeof(float)) { return {}; }
        const uint32_t columns = p.op == TrainingStep::expertLinear ? p.width : p.inner;
        groups = p.op == TrainingStep::expertDW ? p.groupSize * (p.width / 64) : p.rows / 64 + p.groupSize;
        if (groups > maxX || columns / 64 > limits.maxComputeWorkGroupCount[1]) { return {}; }
        return { groups, columns / 64, uint32_t(p.op), p.inner, p.width };
    }
    if (!context->storageBuffer16BitAccess) { return {}; }
    Bf16StepDispatch plan{};
    if (kernel == Bf16StepKernel::ShortAttention)
    {
        if (!context->softmaxSubgroupSupported || !context->isNvidiaVendor()) { return {}; }
        groups = p.rows;
        plan.first = p.width;
        plan.second = p.inner;
    }
    else
    {
        if (!context->arithmeticSubgroupSupported) { return {}; }
        plan.first = uint32_t(p.op);
        if (kernel == Bf16StepKernel::Moe)
        {
            const bool reduction = p.op == TrainingStep::gate || p.op == TrainingStep::gateGrad || p.op == TrainingStep::balance || p.op == TrainingStep::weightGrad;
            plan.second = p.width;
            plan.third = reduction && context->softmaxSubgroupSupported ? 4u : 1u;
            if (!groups) { return {}; }
            groups = (groups - 1) / plan.third + 1;
        }
        else
        {
            const auto step = planBf16Step(context, p);
            groups = step.groups;
            plan.second = step.perGroup;
            plan.third = step.extent;
        }
    }
    if (!groups) { return {}; }
    plan.x = std::min(groups, maxX);
    plan.y = (groups - 1) / plan.x + 1;
    return plan;
}

TrainingStepRoutes classifyTrainingStep(ContextHandle context, const StepParams& p, uint32_t groups)
{
    using S = TrainingStep;
    TrainingStepRoutes r{};
    const bool amd = context->isAmdVendor();
    const bool nvidia = context->isNvidiaVendor();
    const bool panels = amd || nvidia;
    const bool subgroup = nvidia && context->biasChunkSupported;
    const auto& limits = context->properties.limits;
    r.jointSupported = subgroup && limits.maxPerStageDescriptorStorageBuffers >= 6 && limits.maxDescriptorSetStorageBuffers >= 6 && limits.maxPerStageResources >= 6;
    r.narrowProjection = r.jointSupported && p.op == S::expertPanelShort && p.inner >= 128 && p.width < 64 && !p.queries && groups <= UINT32_MAX / 4;
    r.subgroupExpert = subgroup && (p.op == S::weightGrad || p.op == S::expertGrad) && p.inner >= 32 && p.inner <= 128;
    r.subgroupMerge = subgroup && p.width <= 512;

    if (amd && p.op == S::add && p.width <= 4 && p.inner >= 64)
    {
        r.reductionTiles = (p.rows - 1) / 64 + 1;
        r.reductionMode = TRAIN_ROUTE_WIDE_ADD;
    }
    else if (p.op <= S::norm && p.inner >= 32 && p.rows >= 4096 && p.width <= 128)
    {
        const bool splitNorm = p.op == S::norm && p.width <= 64 && p.width >= 32 && p.inner % 16 == 0;
        if (nvidia || (amd && (splitNorm || p.rows >= 32768)))
        {
            r.reductionTiles = splitNorm ? p.rows / 16 : (p.rows - 1) / 64 + 1;
            r.reductionMode = TRAIN_ROUTE_REDUCTION_WIDE;
            if (p.op == S::average) { r.reductionMode = TRAIN_ROUTE_REDUCTION_AVERAGE; }
            if (p.op == S::norm) { r.reductionMode = splitNorm ? TRAIN_ROUTE_REDUCTION_STATS : TRAIN_ROUTE_REDUCTION_NORM; }
        }
    }
    r.vectorAdam = p.op == S::adamW && amd && p.rows >= 262144 && ((p.rows | p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3u) == 0;
    const bool backward = amd && p.op >= S::scoreGrad && p.op <= S::valueGrad;
    r.specialized = nvidia || backward || (amd && (p.op == S::scores || p.op == S::output || p.op == S::sharedScores || p.op == S::sharedOutput));
    r.extendedGradient = backward && p.inner >= 16 && p.width >= 16 && p.rows >= 128;
    if (p.op == S::keyGrad || p.op == S::valueGrad)
    {
        const uint32_t count = groups / 32 * (p.inner / 32);
        const uint32_t depth = p.queries * p.groupSize;
        const bool shortDepth = backward && depth >= 256 && depth < 512 && depth % 128 == 0;
        if (count < (nvidia ? 768u : 256u) && ((depth >= 512 && depth % 256 == 0) || shortDepth))
        {
            uint32_t parts = shortDepth ? depth / 32 : 2;
            while (parts < (nvidia ? 32u : 16u) && count * parts < (nvidia ? 1536u : 512u) && depth % (128 * parts) == 0) { parts *= 2; }
            r.attentionParts = parts;
        }
    }
    const bool projection = p.op == S::expertPanel || p.op == S::expertLinear;
    const bool dx = p.op == S::expertPanelWideDX || p.op == S::expertDX;
    const bool dw = p.op == S::expertPanelDW || p.op == S::expertDW;
    uint64_t minimumRows = 64;
    if (nvidia && (!projection || p.width >= 64)) { minimumRows = 16; }
    else if (amd && projection && p.width >= 256) { minimumRows = 32; }
    if (panels && (projection || dx || dw) && !p.queries && p.rows >= minimumRows * p.groupSize && ((p.width | p.inner) & 31u) == 0 && ((p.offset[0] | p.offset[1] | p.offset[3]) & 3u) == 0)
    {
        r.expertTiles = (p.rows / 32 + p.groupSize) * ((dx ? p.inner : p.width) / 32);
        r.expertMode = dx ? MOE_EXPERT_PRODUCT_DX : MOE_EXPERT_PRODUCT;
        if (dw)
        {
            r.expertTiles = p.groupSize * (p.width / 32) * (p.inner / 32);
            r.expertMode = MOE_EXPERT_PRODUCT_DW;
        }
    }
    r.vectorGate = p.op == S::swiglu && nvidia && ((p.rows | p.offset[0] | p.offset[3]) & 3u) == 0;
    r.scoreBytes = nvidia ? 32u << 20 : 8u << 20;
    r.partialBytes = nvidia ? 16u << 20 : 4u << 20;
    const bool grad = p.op == S::streamTiledGrad;
    r.skipTiled = (amd && !grad && p.inner % 32 && p.inner <= 64 && p.queries > 64)
        || (!panels && (p.width < 64 || (p.inner % 32 && (!grad || p.inner <= 64))));
    r.vectorGradient = panels && grad && p.inner % 4 == 0;
    const bool wide = amd && context->layerStripSupported;
    r.parallelPlan = (context->biasChunkSupported || wide) && p.rows >= 32 && p.op >= S::planCount && p.op <= S::planFill;
    r.wideSelection = amd && (context->biasChunkSupported || context->layerStripSupported) && p.op == S::blocks && p.width <= 32 && p.inner <= 4;
    r.chunkedPlan = (nvidia || wide) && r.parallelPlan && p.rows >= 2048 && p.width <= 128;
    return r;
}

TrainingLayout trainingLayout(TrainingStep op, bool directBf16)
{
    using Step = TrainingStep;
    const bool attention = directBf16 && op == Step::scores;
    const bool expert = directBf16 && (op == Step::expertLinear || op == Step::expertDX);
    const bool moe = directBf16 && (op == Step::gate || op == Step::gateGrad || op == Step::reorder || op == Step::dispatchGrad || op == Step::combine || op == Step::expertGrad || op == Step::balance);
    const auto width = [&](unsigned i) -> size_t
    {
        if (attention) { return i == 3 ? sizeof(float) : sizeof(uint16_t); }
        if (expert) { return i == 2 || i == 7 ? sizeof(float) : sizeof(uint16_t); }
        if (moe)
        {
            const bool map = i == 1 && op != Step::combine && op != Step::expertGrad;
            const bool loss = op == Step::balance && (i == 2 || i == 4);
            return map || loss ? sizeof(uint32_t) : sizeof(uint16_t);
        }
        const bool scalar = i == 1 && (op == TrainingStep::clip || op == TrainingStep::unscale);
        const bool moment = op == TrainingStep::adam && (i == 1 || i == 2);
        return directBf16 && !scalar && !moment ? sizeof(uint16_t) : sizeof(float);
    };

    TrainingLayout result{ attention, expert, moe, directBf16, {} };
    for (unsigned i = 0; i < 10; ++i)
    {
        result.bytes[i] = width(i);
    }
    return result;
}
ExpertRoutes planExpertRoutes(ContextHandle ctx, const StepParams& p, const size_t* offsets)
{
    using S = TrainingStep;
    // Packed rows remain on device. Use aligned vector panels only when
    // both reduction dimensions fit complete tiles and the row count
    // leaves enough parallelism for the per-weight reduction.
    const bool panel = p.rows <= uint64_t(p.groupSize) * 128 && p.inner % 32 == 0 && p.width % 64 == 0 && p.inner >= 64 && p.width >= 64 && p.groupSize >= 2 && ((offsets[0] | offsets[1] | offsets[3] | offsets[5] | offsets[6] | offsets[7]) & 15) == 0;

    const bool forwardPanel = p.op == S::expertLinear && (panel || (supportsNarrowExpertPanels(ctx) && p.width % 8 == 0 && p.width >= 32 && p.inner % 32 == 0 && p.inner >= 64 && p.rows <= uint64_t(p.groupSize) * 128 && ((offsets[0] | offsets[1] | offsets[3] | offsets[4]) & 15) == 0));
    const bool joint = !p.queries && p.rows >= 16ull * p.groupSize && ((p.width | p.inner) & 31u) == 0 && ((offsets[0] | offsets[1] | offsets[3] | offsets[6] | offsets[7]) & 15u) == 0;
    const uint64_t blocks = p.rows / 16 + p.groupSize;
    const uint64_t columns = (p.inner + 15) / 16;
    const uint64_t channels = p.width * (1 + p.queries);
    bool shortRows = p.rows <= uint64_t(p.groupSize) * 4;
    bool thin = shortRows && channels >= 64;
    // A few input gradients need more lanes along the reduction axis.
    S dx = S::expertDX;
    uint64_t dxGroups = blocks * columns;
    if (thin)
    {
        const bool wide = uint64_t(p.rows) * p.inner >= 2048 && channels <= 1024 && p.groupSize > 1;
        const unsigned span = wide ? 8 : 2;
        dx = wide ? S::expertWideDX : S::expertNarrowDX;
        dxGroups = uint64_t(p.rows) * ((p.inner + span - 1) / span);
    }

    return { panel, forwardPanel, p.rows <= uint64_t(p.groupSize) * 6 || (p.width < 64 && p.inner >= 128), shortRows && p.inner >= 64, joint, p.rows > uint64_t(p.groupSize) * 24, shortRows, dx, dxGroups };
}
AttentionRoutes planAttentionRoutes(const StepParams& p, const StepBuffers& data, const size_t* offsets)
{
    using S = TrainingStep;
    if (p.op == S::scores)
    {
        const bool share = p.groupSize % 4 == 0 && p.width >= 64 && (p.rows >= 128 || p.width >= 512);
        return { false, false, false, share, share && p.rows >= 1024, (p.width - 1) / 64 + 1 };
    }
    // Forward normalization keeps up to 2048 logits per row in registers.
    // Backward can reuse statistics from an online forward pass.
    const bool grad = p.op == S::streamDelta;
    const bool vectorDepth = p.inner % 32 == 0;
    // Few rows and long keys favor split online softmax in forward.
    // The row bounds stay on the device. An optional width estimate can
    // favor direct online reduction without changing the actual key limits.
    const bool localWindow = !grad && p.mask == intervalMask && data.windowHint > 0 && data.windowHint <= 64 && data.windowHint <= p.width / 2;
    bool tiled = !localWindow && p.width >= 32 && p.rows >= 64 && (grad || p.rows > 128 || p.width < 512) && p.inner <= 128 && ((vectorDepth && p.width <= (grad ? 4096u : 2048u)) || (p.inner >= 32 && p.inner % 4 == 0 && p.width <= 1024) || (grad && p.inner > 64 && p.width <= 1024));
    for (unsigned j = 0; j < 9; ++j)
    {
        if (data.count[j] && offsets[j] % 16)
        {
            tiled = false;
        }
    }
    const uint32_t tiles = (p.inner - 1) / 64 + 1;

    return { tiled, p.inner <= 64 || (p.inner <= 128 && p.rows > 128), tiles == 2 && p.rows > 128, false, false, tiles };
}
}    //namespace vkdnn
