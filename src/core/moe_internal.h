#pragma once
#include "vkdnn/vkdnn.h"
#include <cstdint>
struct MoePush
{
    uint32_t base, stage, kind, w, h, c, n, g, e, grid, o, count;
    float ema, identity, residual, balance, smooth, ctxScale, bx, bc, brw, brb, bew, beb;
};
static_assert(sizeof(MoePush) == 96);
vkdnnError_t moeRun(int device, void* arena, size_t bytes, MoePush params, const uint32_t* stages, const uint32_t* counts, unsigned length);
