#pragma once

#include "../core/moe_internal.h"
#include "vkdnn/vkdnn.h"
vkdnnStatus_t vkdnnGetMoeLayout(vkdnnMoeKind kind, const vkdnnMoeShape* d, vkdnnMoeLayout* out)
{
    if (!out || !d || kind < VKDNN_MOE_GLOBAL || kind > VKDNN_MOE_FC || d->n <= 0 || d->c <= 0 || d->groups <= 0)
    {
        return VKDNN_STATUS_BAD_PARAM;
    }
    uint64_t n = d->n, c = d->c, g = d->groups, e = 1, o = c, s = 1, f = c;
    if (kind != VKDNN_MOE_FC)
    {
        if (d->w <= 0 || d->h <= 0)
        {
            return VKDNN_STATUS_BAD_PARAM;
        }
        s = uint64_t(d->w) * d->h;
    }
    else
    {
        if (d->outputs <= 0)
        {
            return VKDNN_STATUS_BAD_PARAM;
        }
        o = d->outputs;
    }
    if (kind == VKDNN_MOE_GLOBAL)
    {
        if ((d->grid != 1 && d->grid != 2 && d->grid != 4) || d->w < d->grid || d->h < d->grid)
        {
            return VKDNN_STATUS_BAD_PARAM;
        }
        if (d->grid == 2)
        {
            f *= 5;
        }
        if (d->grid == 4)
        {
            f *= 21;
        }
    }
    if (kind == VKDNN_MOE_TOKEN)
    {
        if (d->experts <= 0)
        {
            return VKDNN_STATUS_BAD_PARAM;
        }
        e = d->experts;
    }
    constexpr uint64_t limit = UINT32_MAX / 4;
    if (s > limit || n * c > limit / s || g * e > 16777216 || (kind != VKDNN_MOE_GLOBAL && (g * e > limit / o || g * e * o > limit / c)) || n > limit / f || g > limit / f || n * s > limit / e || n * o > limit / s)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    vkdnnMoeLayout l{};
    uint64_t cursor = 0;
#define L(name, len) \
    l.offset[MOE_##name] = size_t(cursor) * 4; \
    l.elements[MOE_##name] = size_t(len); \
    cursor += (len);
#include "moe_layout.inc"
#undef L
    if (cursor > limit)
    {
        return VKDNN_STATUS_NOT_SUPPORTED;
    }
    l.bytes = size_t(cursor) * 4;
    *out = l;
    return VKDNN_STATUS_SUCCESS;
}
static vkdnnStatus_t moeExecute(vkdnnHandle_t handle, vkdnnMoeKind kind, const vkdnnMoeShape* d, const vkdnnMoeParams* v, void* arena, bool backward)
{
    return guarded([&]()
        {
            if (!handles.count(handle))
            {
                return VKDNN_STATUS_NOT_INITIALIZED;
            }
            if (!v || !arena)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            vkdnnMoeLayout l{};
            auto status = vkdnnGetMoeLayout(kind, d, &l);
            if (status != VKDNN_STATUS_SUCCESS)
            {
                return status;
            }
            MoePush p{};
            p.kind = kind;
            p.w = kind == VKDNN_MOE_FC ? 1 : d->w;
            p.h = kind == VKDNN_MOE_FC ? 1 : d->h;
            p.n = d->n;
            p.c = d->c;
            p.g = d->groups;
            p.e = kind == VKDNN_MOE_TOKEN ? d->experts : 1;
            p.grid = kind == VKDNN_MOE_GLOBAL ? d->grid : 1;
            p.o = kind == VKDNN_MOE_FC ? d->outputs : d->c;
            p.ema = v->ema;
            p.identity = v->identity;
            p.residual = v->residual;
            p.balance = v->balance;
            p.smooth = v->smooth;
            p.ctxScale = v->contextScale;
            p.bx = v->betaX;
            p.bc = v->betaContext;
            p.brw = v->betaRouterW;
            p.brb = v->betaRouterB;
            p.bew = v->betaExpertW;
            p.beb = v->betaExpertB;
            uint32_t stages[8], counts[8], len = 0;
            auto add = [&](uint32_t stage, size_t count)
            {
                stages[len] = stage;
                counts[len++] = uint32_t(count);
            };
            auto slot = [&](uint32_t stage, vkdnnMoeSlot name)
            {
                add(stage, l.elements[name]);
            };
            if (kind == VKDNN_MOE_GLOBAL)
            {
                if (backward)
                {
                    slot(6, MOE_DX);
                }
                else
                {
                    slot(0, MOE_X);
                    if (p.grid == 1 && p.c <= 64 && p.n <= UINT32_MAX / 64) { add(20, p.n * 64); }
                    else
                    {
                        add(1, p.n);
                    }
                    if (v->initialize)
                    {
                        slot(2, MOE_CENTER);
                    }
                    add(3, p.n);
                    add(4, p.g);
                    if (v->update)
                    {
                        add(5, 1);
                    }
                }
            }
            else if (kind == VKDNN_MOE_TOKEN)
            {
                if (backward)
                {
                    slot(11, MOE_X);
                    if (p.c >= 16 && p.c <= 64 && l.elements[MOE_PROB] <= UINT32_MAX / 64)
                    {
                        add(22, l.elements[MOE_PROB] * 64);
                        slot(23, MOE_ROUTE);
                    }
                    else
                    {
                        slot(12, MOE_ROUTE);
                    }
                    slot(13, MOE_X);
                    if (l.elements[MOE_ROUTE] >= 512 && l.elements[MOE_DRW] <= UINT32_MAX / 64)
                    {
                        add(26, l.elements[MOE_DRW] * 64);
                        add(27, l.elements[MOE_DRB] * 64);
                    }
                    else
                    {
                        slot(14, MOE_DRW);
                        slot(15, MOE_DRB);
                    }
                    if (l.elements[MOE_ROUTE] >= 512 && l.elements[MOE_DEW] <= UINT32_MAX / 64)
                    {
                        add(24, l.elements[MOE_DEW] * 64);
                        add(25, l.elements[MOE_DEB] * 64);
                    }
                    else
                    {
                        slot(16, MOE_DEW);
                        slot(17, MOE_DEB);
                    }
                }
                else
                {
                    slot(7, MOE_ROUTE);
                    if (l.elements[MOE_ROUTE] >= 64 && l.elements[MOE_HARD_COUNT] <= UINT32_MAX / 64) { add(21, l.elements[MOE_HARD_COUNT] * 64); }
                    else
                    {
                        slot(8, MOE_HARD_COUNT);
                    }
                    add(9, p.n);
                    slot(10, MOE_Y);
                }
            }
            else if (backward)
            {
                slot(19, MOE_DX);
                slot(16, MOE_DEW);
                slot(17, MOE_DEB);
            }
            else
            {
                slot(18, MOE_Y);
            }
            return mapStatus(moeRun(handle->device, arena, l.bytes, p, stages, counts, len));
        });
}
vkdnnStatus_t vkdnnMoeForward(vkdnnHandle_t h, vkdnnMoeKind k, const vkdnnMoeShape* d, const vkdnnMoeParams* p, void* a) { return moeExecute(h, k, d, p, a, false); }
vkdnnStatus_t vkdnnMoeBackward(vkdnnHandle_t h, vkdnnMoeKind k, const vkdnnMoeShape* d, const vkdnnMoeParams* p, void* a) { return moeExecute(h, k, d, p, a, true); }
