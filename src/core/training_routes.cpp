#include "training_routes.h"
#include "context_internal.h"
namespace vkdnn
{
BatchPlaneStages planBatchPlane(const Params& p, uint32_t partial)
{
    // Select the affine stage before substituting the register reduction.
    const bool aligned = ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0;
    uint32_t planeStats = TRAIN_STAGE_SMALL_ALIGNED;
    uint32_t mergeApply = TRAIN_STAGE_SMALL_ALIGNED_TAIL;
    if (p.spatial > 12288 && aligned)
    {
        planeStats = TRAIN_STAGE_LARGE_ALIGNED;
        mergeApply = TRAIN_STAGE_LARGE_ALIGNED_TAIL;
    }
    else if (p.spatial > 4096)
    {
        planeStats = TRAIN_STAGE_LARGE;
        mergeApply = TRAIN_STAGE_LARGE_TAIL;
    }
    else if (p.spatial > 256 && !aligned)
    {
        planeStats = p.spatial <= 512 ? TRAIN_STAGE_SHORT_AFFINE : TRAIN_STAGE_SHORT_SCALAR;
        mergeApply = p.spatial <= 512 ? TRAIN_STAGE_SHORT_AFFINE_GRADIENT : TRAIN_STAGE_SHORT_SCALAR_TAIL;
    }
    else if (p.spatial > 256)
    {
        planeStats = TRAIN_STAGE_REGISTER_REDUCE;
        mergeApply = TRAIN_STAGE_MEDIUM_TAIL;
        if (p.spatial > 1024)
        {
            planeStats = p.spatial <= 2048 ? TRAIN_STAGE_MEDIUM_REGISTER : TRAIN_STAGE_LARGE_REGISTER;
            partial = p.count / p.spatial;
        }
    }
    return { planeStats, mergeApply, partial };
}

TrainingRoutes classifyTrainingRoutes(ContextHandle context, const Params& p)
{
    TrainingRoutes r{};
    const auto& limits = context->properties.limits;
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const bool wide = vendor == DeviceVendor::Nvidia && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128;
    if (p.op == DropoutBackward)
    {
        r.wideDropout = wide && p.count >= 512;
        return r;
    }
    if (p.op == BatchTrain || p.op == BatchBackward)
    {
        const bool backward = p.op == BatchBackward;
        const bool unitScale = p.alpha == 1 && p.beta == 0 && p.activation == 0;
        const bool aligned = ((p.spatial | p.offset[0] | p.offset[1] | (backward ? p.offset[2] : 0u)) & 3u) == 0;
        r.channelStrips = (vendor == DeviceVendor::Amd || (vendor == DeviceVendor::Nvidia && backward)) && context->arithmeticSubgroupSupported
            && (!backward || ((p.flags & 2u) && p.alphaParam == 1 && p.betaParam == 0)) && unitScale
            && p.spatial >= 128 && p.spatial <= 1024 && p.inner >= 1024 && p.inner <= 16384 && aligned
            && p.channels <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 512
            && limits.maxComputeWorkGroupInvocations >= 512 && limits.maxComputeSharedMemorySize >= 4104;
        if (backward && wide && aligned && context->preserveFloat32 && context->properties.apiVersion >= VK_API_VERSION_1_2
            && p.spatial >= 128 && p.spatial <= 256)
        {
            const uint32_t groups = (p.count / p.spatial - 1) / 4 + 1;
            if ((groups - 1) / limits.maxComputeWorkGroupCount[0] < limits.maxComputeWorkGroupCount[1]) { r.gradientPlanes = groups; }
        }
    }
    else if (p.op == BatchInference && p.activation == 0 && p.spatial >= 128 && ((p.spatial | p.offset[0] | p.offset[1]) & 3u) == 0)
    {
        r.wideInference = wide && p.spatial >= 512;
        const uint32_t span = r.wideInference ? 512 : 256;
        const uint32_t tiles = (p.spatial - 1) / span + 1;
        r.inferenceTiles = tiles;
        constexpr uint32_t gridElementLimit = 96u * 1024 * 1024 / (2 * sizeof(float));
        r.gridInference = vendor == DeviceVendor::Nvidia && p.spatial % span == 0 && (tiles & (tiles - 1)) == 0
            && tiles <= limits.maxComputeWorkGroupCount[0] / p.channels && p.count / p.spatial / p.channels <= limits.maxComputeWorkGroupCount[1]
            && p.beta == 0 && p.count <= gridElementLimit;
    }
    else if (p.op == GroupBackward && p.spatial >= 128)
    {
        const uint32_t samples = p.count / p.spatial;
        r.vectorGradient = (p.spatial >= 512 || (vendor == DeviceVendor::Amd && p.spatial >= 256 && p.inner >= 8192) || samples / p.channels >= 16 || vendor == DeviceVendor::Nvidia)
            && ((p.spatial | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0 && context->preserveFloat32
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeSharedMemorySize >= 2 * 256 * sizeof(float);
        r.splitGradient = r.vectorGradient && ((vendor == DeviceVendor::Nvidia && p.inner >= 16384) || (vendor == DeviceVendor::Amd && p.inner >= 8192)) && p.inner / p.spatial <= 256
            && p.count / p.inner < 64 && samples <= limits.maxComputeWorkGroupCount[0] && samples * 2ull * sizeof(float) <= limits.maxStorageBufferRange;
    }
    return r;
}

BasicTrainingPlan planBasicTrainingBf16(ContextHandle context, const BasicTrainingParams& p)
{
    const auto& limits = context->properties.limits;
    if (!context->storageBuffer16BitAccess || limits.maxPerStageDescriptorStorageBuffers < 5 || limits.maxDescriptorSetStorageBuffers < 5 || limits.maxPerStageResources < 5) { return {}; }
    const bool packedNvidia = context->isNvidiaVendor() && (p.op == BasicTrainingOp::l1Backward || p.op == BasicTrainingOp::klBackward || (p.op == BasicTrainingOp::reparamForward && p.offset[3] % 4 == 0));
    const bool vector = (packedNvidia || p.op == BasicTrainingOp::maximum || p.op == BasicTrainingOp::addNumber)
        && ((p.count | p.offset[0] | p.offset[1] | p.offset[2]) % 4 == 0);
    const uint32_t elements = vector ? 4 : 1;
    const uint32_t groups = (p.count / elements - 1) / 128 + 1;
    const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    return { BasicKernel::Bf16, 5, x, (groups - 1) / x + 1, static_cast<uint32_t>(p.op), elements };
}

BasicTrainingPlan planBasicTraining(ContextHandle context, const BasicTrainingParams& p)
{
    const auto& limits = context->properties.limits;
    const auto capacity = std::min({ limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers, limits.maxPerStageResources });
    auto plan = [&](BasicKernel kernel, uint32_t bindings, uint32_t count, uint32_t mode = 0u)
    {
        const uint32_t groups = (count - 1) / 128 + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return BasicTrainingPlan{ kernel, bindings, x, (groups - 1) / x + 1, mode };
    };
    if (context->preserveFloat32 && p.count % 4 == 0 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128)
    {
        BasicTrainingPlan candidate{};
        switch (p.op)
        {
        case BasicTrainingOp::l1Backward: candidate = plan(BasicKernel::L1, 3, p.count / 4); break;
        case BasicTrainingOp::klBackward: candidate = plan(BasicKernel::Kl, 2, p.count / 4); break;
        case BasicTrainingOp::reparamForward: candidate = plan(BasicKernel::Reparam, 4, p.count / 4); break;
        case BasicTrainingOp::rmsProp: candidate = plan(BasicKernel::RmsProp, 3, p.count / 4); break;
        default: break;
        }
        if (candidate.bindings && candidate.bindings <= capacity && candidate.y <= limits.maxComputeWorkGroupCount[1])
        {
            bool aligned = true;
            for (uint32_t i = 0; i < candidate.bindings; ++i) { aligned = aligned && p.offset[i] % 4 == 0; }
            if (aligned) { return candidate; }
        }
    }
    if (context->isNvidiaVendor() && (p.op == BasicTrainingOp::addNumber || p.op == BasicTrainingOp::maximum)
        && ((p.count | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0)
    {
        return plan(BasicKernel::Vector, 4, p.count / 4, p.op == BasicTrainingOp::addNumber ? BASIC_TRAINING_VECTOR_ADD_NUMBER : BASIC_TRAINING_VECTOR_MAXIMUM);
    }
    const bool pair = p.op == BasicTrainingOp::maximumBackward || p.op == BasicTrainingOp::reparamBackward;
    const uint32_t bindings = pair ? 5 : 4;
    if (capacity < bindings) { return {}; }
    return plan(pair ? BasicKernel::Pair : BasicKernel::Scalar, bindings, p.count);
}
}    //namespace vkdnn
