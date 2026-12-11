#pragma once

#include "compute_internal.h"

struct IndexingParams
{
    enum Operation : uint32_t
    {
        Mask,
        EmbedForward,
        EmbedBackward,
        TileForward = 4,
        TileBackward,
        RouteForward,
        RouteBackward,
        NearestForward,
        NearestBackward,
        RoutePairForward,
        RoutePairBackward
    };
    uint32_t op, count, offset[3];
    uint32_t input[4], output[4];
    int32_t argument;
    float value;
};

vkdnnError_t runtimeIndexing(int device, IndexingParams p, const void* const* address, const uint32_t* sizes, bool clear = false);
