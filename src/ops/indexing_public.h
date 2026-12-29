#pragma once

#include "../core/indexing_internal.h"

namespace
{
vkdnnStatus_t embedding(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, bool backward, int accumulate, vkdnnDataType_t type = VKDNN_DATA_FLOAT)
{
    return guarded(handle, [&]
        {
            const auto ni = viewCount(ids), nw = viewCount(weights), no = viewCount(output);
            if (!ni || !nw || !no || ids.h != 1 || ids.c != 1 || weights.h != 1 || weights.c != 1
                || output.c != 1 || output.n != ids.n || output.h != ids.w || output.w != weights.w)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            IndexingParams p{};
            p.op = backward ? IndexingParams::EmbedBackward : IndexingParams::EmbedForward;
            p.count = no;
            p.input[0] = weights.w;
            p.input[3] = weights.n;
            const void* addresses[] = { backward ? output.gradient : weights.data, ids.data, backward ? weights.gradient : output.data };
            const uint32_t sizes[] = { backward ? no : nw, ni, backward ? nw : no };
            if (!backward && type == VKDNN_DATA_BFLOAT16)
            {
                const auto status = runtimeIndexing(handle->device, p, addresses, sizes, false, true);
                if (status != vkdnnErrorNotSupported) { return mapStatus(status); }
            }
            return mapStatus(tensorCompute(handle, type, { addresses[0], sizes[0] }, {}, {}, const_cast<void*>(addresses[2]), sizes[2], 0, false, [&](const void* src, const void*, const void*, void* dst)
                {
                    const void* args[] = { src, ids.data, dst };
                    return runtimeIndexing(handle->device, p, args, sizes, backward && !accumulate);
                },
                backward));
        });
}

vkdnnStatus_t repeatTensor(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, bool backward, bool nearest, float value, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            const auto ni = viewCount(input, UINT32_MAX), no = viewCount(output, UINT32_MAX);
            if (!ni || !no || output.w % input.w || output.h % input.h || output.c % input.c || output.n % input.n
                || (nearest && (output.c != input.c || output.n != input.n)))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            IndexingParams p{};
            if (nearest) { p.op = backward ? IndexingParams::NearestBackward : IndexingParams::NearestForward; }
            else
            {
                p.op = backward ? IndexingParams::TileBackward : IndexingParams::TileForward;
            }
            p.count = backward ? ni : no;
            p.input[0] = input.w;
            p.input[1] = input.h;
            p.input[2] = input.c;
            p.input[3] = input.n;
            p.output[0] = output.w;
            p.output[1] = output.h;
            p.output[2] = output.c;
            p.output[3] = output.n;
            p.value = value;
            const void* addresses[] = { backward ? output.gradient : input.data, nullptr, backward ? input.gradient : output.data };
            const uint32_t sizes[] = { backward ? no : ni, 0, p.count };
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes, false, bf16));
        });
}
}    //namespace

vkdnnStatus_t vkdnnCausalMaskEx(vkdnnHandle_t handle, vkdnnTensorView scores, int positionOffset, float maskedValue)
{
    return guarded(handle, [&]
        {
            const auto count = viewCount(scores);
            if (!count || scores.c != 1) { return VKDNN_STATUS_BAD_PARAM; }
            IndexingParams p{};
            p.op = IndexingParams::Mask;
            p.count = count;
            p.input[0] = scores.w;
            p.input[1] = scores.h;
            p.argument = positionOffset;
            p.value = maskedValue;
            const void* addresses[] = { nullptr, nullptr, scores.data };
            const uint32_t sizes[] = { 0, 0, count };
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes));
        });
}
vkdnnStatus_t vkdnnCausalMaskBFloat16(vkdnnHandle_t handle, vkdnnTensorView scores, int positionOffset, float maskedValue)
{
    return guarded(handle, [&]
        {
            const auto count = viewCount(scores);
            if (!count || scores.c != 1) { return VKDNN_STATUS_BAD_PARAM; }
            IndexingParams p{};
            p.op = IndexingParams::Mask;
            p.count = count;
            p.input[0] = scores.w;
            p.input[1] = scores.h;
            p.argument = positionOffset;
            p.value = maskedValue;
            const void* addresses[] = { nullptr, nullptr, scores.data };
            const uint32_t sizes[] = { 0, 0, count };
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes, false, true));
        });
}

vkdnnStatus_t vkdnnEmbeddingForwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output)
{
    return embedding(handle, ids, weights, output, false, 0);
}
vkdnnStatus_t vkdnnEmbeddingForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output)
{
    return embedding(handle, ids, weights, output, false, 0, VKDNN_DATA_BFLOAT16);
}

vkdnnStatus_t vkdnnEmbeddingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, int accumulate)
{
    return embedding(handle, ids, weights, output, true, accumulate);
}
vkdnnStatus_t vkdnnEmbeddingBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, int accumulate)
{
    return embedding(handle, ids, weights, output, true, accumulate, VKDNN_DATA_BFLOAT16);
}

vkdnnStatus_t vkdnnTileForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, false, 0);
}
vkdnnStatus_t vkdnnTileForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, false, 0, true);
}

vkdnnStatus_t vkdnnTileBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int accumulate)
{
    return repeatTensor(handle, input, output, true, false, accumulate != 0 ? 1.0f : 0.0f);
}
vkdnnStatus_t vkdnnTileBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int accumulate)
{
    return repeatTensor(handle, input, output, true, false, accumulate != 0 ? 1.0f : 0.0f, true);
}

vkdnnStatus_t vkdnnNearestUpsampleForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, true, 0);
}
vkdnnStatus_t vkdnnNearestUpsampleForwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, true, 0, true);
}

vkdnnStatus_t vkdnnNearestUpsampleBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta)
{
    return repeatTensor(handle, input, output, true, true, beta);
}
vkdnnStatus_t vkdnnNearestUpsampleBackwardBFloat16(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta)
{
    return repeatTensor(handle, input, output, true, true, beta, true);
}

namespace
{
bool routeSelectSameShape(const vkdnnTensorView& a, const vkdnnTensorView& b)
{
    return a.n == b.n && a.c == b.c && a.h == b.h && a.w == b.w;
}

vkdnnStatus_t routeSelectDispatch(int device, uint32_t count, const vkdnnRouteSelectBranch& first,
    const vkdnnRouteSelectBranch* second, const float* ids, const vkdnnTensorView& output, bool backward)
{
    IndexingParams p{};
    p.op = backward ? IndexingParams::RouteBackward : IndexingParams::RouteForward;
    if (second)
    {
        p.op = backward ? IndexingParams::RoutePairBackward : IndexingParams::RoutePairForward;
        p.input[1] = uint32_t(second->index);
    }
    p.count = count;
    p.input[0] = count / output.n;
    p.argument = first.index;
    p.value = first.beta;
    const void* addresses[] = { backward ? output.gradient : first.tensor.data, ids,
        backward ? first.tensor.gradient : output.data, second ? second->tensor.data : nullptr };
    const uint32_t sizes[] = { count, uint32_t(output.n), count, second && !backward ? count : 0u };
    return mapStatus(runtimeIndexing(device, p, addresses, sizes));
}

bool routeSelectDisjoint(const void* first, size_t firstBytes, const void* second, size_t secondBytes)
{
    const auto a = reinterpret_cast<uintptr_t>(first), b = reinterpret_cast<uintptr_t>(second);
    if (!a || !b) { return false; }
    return a >= b ? a - b >= secondBytes : b - a >= firstBytes;
}

bool canFuseRouteSelect(uint32_t count, const vkdnnRouteSelectBranch& first, const vkdnnRouteSelectBranch& second,
    const float* ids, const vkdnnTensorView& output, bool backward)
{
    if (first.index == second.index) { return false; }
    const size_t bytes = size_t(count) * sizeof(float), idBytes = size_t(output.n) * sizeof(float);
    if (backward)
    {
        return second.beta == 1 && first.tensor.gradient == second.tensor.gradient
            && routeSelectDisjoint(first.tensor.gradient, bytes, output.gradient, bytes)
            && routeSelectDisjoint(first.tensor.gradient, bytes, ids, idBytes);
    }
    return routeSelectDisjoint(output.data, bytes, first.tensor.data, bytes)
        && routeSelectDisjoint(output.data, bytes, second.tensor.data, bytes)
        && routeSelectDisjoint(output.data, bytes, ids, idBytes);
}
}    //namespace

vkdnnStatus_t vkdnnRouteSelectEx(vkdnnHandle_t handle, vkdnnTensorView branch, const float* ids, vkdnnTensorView output, int branchIndex, int backward, float beta)
{
    return guarded(handle, [&]
        {
            const auto count = viewCount(branch);
            if (!count || branchIndex < 0 || !routeSelectSameShape(branch, output)) { return VKDNN_STATUS_BAD_PARAM; }
            return routeSelectDispatch(handle->device, count, { branch, branchIndex, beta }, nullptr, ids, output, backward != 0);
        });
}

vkdnnStatus_t vkdnnRouteSelectPairEx(vkdnnHandle_t handle, vkdnnTensorView first, vkdnnTensorView second,
    const float* ids, vkdnnTensorView output, int firstIndex, int secondIndex, int backward, float beta)
{
    return guarded(handle, [&]
        {
            const auto count = viewCount(first);
            if (!count || firstIndex < 0 || secondIndex < 0 || firstIndex == secondIndex
                || !routeSelectSameShape(first, second) || !routeSelectSameShape(first, output)
                || (backward && first.gradient != second.gradient))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            const vkdnnRouteSelectBranch other{ second, secondIndex, 1.0f };
            return routeSelectDispatch(handle->device, count, { first, firstIndex, beta }, &other, ids, output, backward != 0);
        });
}

vkdnnStatus_t vkdnnRouteSelectBatchEx(vkdnnHandle_t handle, size_t branchCount, const vkdnnRouteSelectBranch* branches,
    const float* ids, vkdnnTensorView output, int backward)
{
    return guarded(handle, [&]
        {
            if (branchCount == 0) { return VKDNN_STATUS_SUCCESS; }
            const auto count = viewCount(output);
            if (!count || !branches) { return VKDNN_STATUS_BAD_PARAM; }
            for (size_t i = 0; i < branchCount; ++i)
            {
                if (branches[i].index < 0 || !routeSelectSameShape(branches[i].tensor, output)) { return VKDNN_STATUS_BAD_PARAM; }
            }
            for (size_t i = 0; i < branchCount;)
            {
                const auto& branch = branches[i];
                const vkdnnRouteSelectBranch* second = nullptr;
                if (i + 1 < branchCount && canFuseRouteSelect(count, branch, branches[i + 1], ids, output, backward != 0))
                {
                    second = &branches[i + 1];
                }
                const auto status = routeSelectDispatch(handle->device, count, branch, second, ids, output, backward != 0);
                if (status != VKDNN_STATUS_SUCCESS) { return status; }
                i += second ? 2 : 1;
            }
            return VKDNN_STATUS_SUCCESS;
        });
}
