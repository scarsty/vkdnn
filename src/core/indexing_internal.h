#pragma once

#include "compute_internal.h"

struct IndexingParams
{
    enum Operation : uint32_t
    {
        Mask = INDEX_MASK,
        EmbedForward = INDEX_EMBED_FORWARD,
        EmbedBackward = INDEX_EMBED_BACKWARD,
        TileForward = INDEX_TILE_FORWARD,
        TileBackward = INDEX_TILE_BACKWARD,
        RouteForward = INDEX_ROUTE_FORWARD,
        RouteBackward = INDEX_ROUTE_BACKWARD,
        NearestForward = INDEX_NEAREST_FORWARD,
        NearestBackward = INDEX_NEAREST_BACKWARD,
        RoutePairForward = INDEX_ROUTE_PAIR_FORWARD,
        RoutePairBackward = INDEX_ROUTE_PAIR_BACKWARD
    };
    uint32_t op, count, offset[3];
    uint32_t input[4], output[4];
    int32_t argument;
    float value;
};

vkdnnError_t runtimeIndexing(int device, IndexingParams p, const void* const* address, const uint32_t* sizes, bool clear = false, bool bf16 = false);
