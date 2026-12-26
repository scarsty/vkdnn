#pragma once
#include "shader_constants.h"
#include "vkdnn/vkdnn.h"
static_assert(VKDNN_MOE_TOKEN == MOE_KIND_TOKEN && VKDNN_MOE_GLOBAL == MOE_KIND_GLOBAL && VKDNN_MOE_FC == MOE_KIND_FC);

#include "../core/moe_internal.h"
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
    return guarded(handle, [&]
        {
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
                    slot(MOE_STAGE_GLOBAL_GRADIENT, MOE_DX);
                }
                else
                {
                    slot(MOE_STAGE_GLOBAL_INPUT, MOE_X);
                    if (p.grid == 1 && p.c <= 64 && p.n <= UINT32_MAX / 64) { add(MOE_STAGE_GLOBAL_FEATURE_REDUCE, p.n * 64); }
                    else
                    {
                        add(MOE_STAGE_GLOBAL_FEATURE, p.n);
                    }
                    if (v->initialize)
                    {
                        slot(MOE_STAGE_GLOBAL_CENTER, MOE_CENTER);
                    }
                    add(MOE_STAGE_GLOBAL_COUNT, p.n);
                    add(MOE_STAGE_GLOBAL_GROUP, p.g);
                    if (v->update)
                    {
                        add(MOE_STAGE_GLOBAL_UPDATE, 1);
                    }
                }
            }
            else if (kind == VKDNN_MOE_TOKEN)
            {
                if (backward)
                {
                    slot(MOE_STAGE_TOKEN_ACTIVATION_GRADIENT, MOE_X);
                    if (p.c >= 16 && p.c <= 64 && l.elements[MOE_PROB] <= UINT32_MAX / 64)
                    {
                        add(MOE_STAGE_TOKEN_PROBABILITY_GRADIENT, l.elements[MOE_PROB] * 64);
                        slot(MOE_STAGE_TOKEN_ROUTE_GRADIENT_WIDE, MOE_ROUTE);
                    }
                    else
                    {
                        slot(MOE_STAGE_TOKEN_ROUTE_GRADIENT, MOE_ROUTE);
                    }
                    slot(MOE_STAGE_TOKEN_FEATURE_GRADIENT, MOE_X);
                    if (l.elements[MOE_ROUTE] >= 512 && l.elements[MOE_DRW] <= UINT32_MAX / 64)
                    {
                        add(MOE_STAGE_TOKEN_WEIGHT_GRADIENT_WIDE, l.elements[MOE_DRW] * 64);
                        add(MOE_STAGE_TOKEN_BIAS_GRADIENT_WIDE, l.elements[MOE_DRB] * 64);
                    }
                    else
                    {
                        slot(MOE_STAGE_TOKEN_WEIGHT_GRADIENT, MOE_DRW);
                        slot(MOE_STAGE_TOKEN_BIAS_GRADIENT, MOE_DRB);
                    }
                    if (l.elements[MOE_ROUTE] >= 512 && l.elements[MOE_DEW] <= UINT32_MAX / 64)
                    {
                        add(MOE_STAGE_EXPERT_WEIGHT_GRADIENT_WIDE, l.elements[MOE_DEW] * 64);
                        add(MOE_STAGE_EXPERT_BIAS_GRADIENT_WIDE, l.elements[MOE_DEB] * 64);
                    }
                    else
                    {
                        slot(MOE_STAGE_EXPERT_WEIGHT_GRADIENT, MOE_DEW);
                        slot(MOE_STAGE_EXPERT_BIAS_GRADIENT, MOE_DEB);
                    }
                }
                else
                {
                    slot(MOE_STAGE_TOKEN_ROUTE, MOE_ROUTE);
                    if (l.elements[MOE_ROUTE] >= 64 && l.elements[MOE_HARD_COUNT] <= UINT32_MAX / 64) { add(MOE_STAGE_TOKEN_COUNT_REDUCED, l.elements[MOE_HARD_COUNT] * 64); }
                    else
                    {
                        slot(MOE_STAGE_TOKEN_COUNT, MOE_HARD_COUNT);
                    }
                    add(MOE_STAGE_TOKEN_ROWS, p.n);
                    slot(MOE_STAGE_TOKEN_OUTPUT, MOE_Y);
                }
            }
            else if (backward)
            {
                slot(MOE_STAGE_FC_INPUT_GRADIENT, MOE_DX);
                slot(MOE_STAGE_EXPERT_WEIGHT_GRADIENT, MOE_DEW);
                slot(MOE_STAGE_EXPERT_BIAS_GRADIENT, MOE_DEB);
            }
            else
            {
                slot(MOE_STAGE_FC_OUTPUT, MOE_Y);
            }
            return mapStatus(moeRun(handle->device, arena, l.bytes, p, stages, counts, len));
        });
}
vkdnnStatus_t vkdnnMoeForward(vkdnnHandle_t h, vkdnnMoeKind k, const vkdnnMoeShape* d, const vkdnnMoeParams* p, void* a) { return moeExecute(h, k, d, p, a, false); }
vkdnnStatus_t vkdnnMoeBackward(vkdnnHandle_t h, vkdnnMoeKind k, const vkdnnMoeShape* d, const vkdnnMoeParams* p, void* a) { return moeExecute(h, k, d, p, a, true); }
