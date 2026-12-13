#pragma once

#include "../core/routing_embedding_internal.h"

vkdnnStatus_t vkdnnMoeGlobalGroupForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output,
    float* routeIds, float* features, float* centroids, float* batchCounts, float* nextCentroids,
    int groupCount, int pyramidGrid, float ema, int initialize, int updateCentroids)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto count = viewCount(input);
            if (!count || input.n != output.n || input.c != output.c || input.h != output.h || input.w != output.w
                || groupCount < 1 || groupCount > (1 << 24) || input.n > (1 << 24)
                || (pyramidGrid != 1 && pyramidGrid != 2 && pyramidGrid != 4) || !(ema >= 0 && ema <= 1))
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            int blocks = 1;
            if (pyramidGrid >= 2) { blocks += 4; }
            if (pyramidGrid >= 4) { blocks += 16; }
            const auto featureDim = viewCount({ 1, input.c, 1, blocks, nullptr, nullptr });
            const auto featureCount = viewCount({ input.n, input.c, 1, blocks, nullptr, nullptr });
            const auto centerCount = viewCount({ groupCount, input.c, 1, blocks, nullptr, nullptr });
            if (!featureCount || !centerCount) { return VKDNN_STATUS_BAD_PARAM; }
            MoeGlobalGroupParams p{};
            p.w = input.w;
            p.h = input.h;
            p.c = input.c;
            p.n = input.n;
            p.g = groupCount;
            p.featureDim = featureDim;
            p.ema = ema;
            p.update = updateCentroids != 0;
            const void* addresses[] = { input.data, output.data, routeIds, features, centroids, batchCounts, nextCentroids };
            const uint32_t sizes[] = { count, count, p.n, featureCount, centerCount, p.g, centerCount };
            return mapStatus(runtimeMoeGlobalGroup(handle->device, p, addresses, sizes, initialize != 0));
        });
}

vkdnnStatus_t vkdnnSinTimeEmbedForwardEx(vkdnnHandle_t handle, vkdnnTensorView input, vkdnnTensorView output, float base)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto count = viewCount(output);
            if (!count || input.n != output.n || input.c != 1 || input.h != 1 || input.w != 1
                || output.c != 1 || output.h != 1 || !std::isfinite(base) || base <= 0)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            const double logBase = std::log(double(base));
            const float high = float(logBase), tail = float(logBase - high);
            SinTimeEmbedParams p{ count, uint32_t(output.w), {}, high, tail };
            const void* addresses[] = { input.data, output.data };
            const uint32_t sizes[] = { uint32_t(input.n), count };
            return mapStatus(runtimeSinTimeEmbed(handle->device, p, addresses, sizes));
        });
}
