#include "../core/indexing_internal.h"

namespace
{
vkdnnStatus_t embedding(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, bool backward, int accumulate)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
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
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes, backward && !accumulate));
        });
}

vkdnnStatus_t repeatTensor(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, bool backward, bool nearest, float value)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto ni = viewCount(input), no = viewCount(output);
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
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes));
        });
}
}    //namespace

vkdnnStatus_t vkdnnCausalMaskEx(vkdnnHandle_t handle, vkdnnTensorView scores, int positionOffset, float maskedValue)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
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

vkdnnStatus_t vkdnnEmbeddingForwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output)
{
    return embedding(handle, ids, weights, output, false, 0);
}

vkdnnStatus_t vkdnnEmbeddingBackwardEx(vkdnnHandle_t handle, vkdnnTensorView ids, vkdnnTensorView weights, vkdnnTensorView output, int accumulate)
{
    return embedding(handle, ids, weights, output, true, accumulate);
}

vkdnnStatus_t vkdnnTileForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, false, 0);
}

vkdnnStatus_t vkdnnTileBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, int accumulate)
{
    return repeatTensor(handle, input, output, true, false, accumulate != 0 ? 1.0f : 0.0f);
}

vkdnnStatus_t vkdnnNearestUpsampleForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output)
{
    return repeatTensor(handle, input, output, false, true, 0);
}

vkdnnStatus_t vkdnnNearestUpsampleBackwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float beta)
{
    return repeatTensor(handle, input, output, true, true, beta);
}

vkdnnStatus_t vkdnnRouteSelectEx(vkdnnHandle_t handle, vkdnnTensorView branch, const float* ids, vkdnnTensorView output, int branchIndex, int backward, float beta)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto count = viewCount(branch);
            if (!count || branchIndex < 0 || output.n != branch.n || output.c != branch.c || output.h != branch.h || output.w != branch.w)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            IndexingParams p{};
            p.op = backward ? IndexingParams::RouteBackward : IndexingParams::RouteForward;
            p.count = count;
            p.input[0] = count / branch.n;
            p.argument = branchIndex;
            p.value = beta;
            const void* addresses[] = { backward ? output.gradient : branch.data, ids, backward ? branch.gradient : output.data };
            const uint32_t sizes[] = { count, uint32_t(branch.n), count };
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes));
        });
}

vkdnnStatus_t vkdnnRouteSelectPairEx(vkdnnHandle_t handle, vkdnnTensorView first, vkdnnTensorView second,
    const float* ids, vkdnnTensorView output, int firstIndex, int secondIndex, int backward, float beta)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto count = viewCount(first);
            const auto sameShape = [&](const vkdnnTensorView& view)
            {
                return view.n == first.n && view.c == first.c && view.h == first.h && view.w == first.w;
            };
            if (!count || firstIndex < 0 || secondIndex < 0 || firstIndex == secondIndex || !sameShape(second) || !sameShape(output)
                || (backward && first.gradient != second.gradient))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            IndexingParams p{};
            p.op = backward ? IndexingParams::RoutePairBackward : IndexingParams::RoutePairForward;
            p.count = count;
            p.input[0] = count / first.n;
            p.input[1] = uint32_t(secondIndex);
            p.argument = firstIndex;
            p.value = beta;
            const void* addresses[] = { backward ? output.gradient : first.data, ids, backward ? first.gradient : output.data, second.data };
            const uint32_t sizes[] = { count, uint32_t(first.n), count, backward ? 0u : count };
            return mapStatus(runtimeIndexing(handle->device, p, addresses, sizes));
        });
}
