#pragma once

#include "compute_internal.h"

struct MoeGlobalGroupParams
{
    enum Operation : uint32_t
    {
        Pool,
        Seed,
        Route,
        Update,
        Commit
    };
    uint32_t op, count, w, h, c, n, g, featureDim;
    uint32_t offset[7];
    float ema;
    uint32_t update, copyOutput;
};

struct SinTimeEmbedParams
{
    uint32_t count, width, offset[2];
    float logBase, logBaseTail;
};

vkdnnError_t runtimeMoeGlobalGroup(int device, MoeGlobalGroupParams p, const void* const* addresses, const uint32_t* sizes, bool initialize);
vkdnnError_t runtimeSinTimeEmbed(int device, SinTimeEmbedParams p, const void* const* addresses, const uint32_t* sizes);
