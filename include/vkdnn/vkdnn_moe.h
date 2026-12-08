#pragma once
#include "vkdnn_ops.h"
#ifdef __cplusplus
extern "C"
{
#endif
typedef enum vkdnnMoeKind
{
    VKDNN_MOE_GLOBAL,
    VKDNN_MOE_TOKEN,
    VKDNN_MOE_FC
} vkdnnMoeKind;
typedef struct vkdnnMoeShape
{
    int w, h, c, n, groups, experts, grid, outputs;
} vkdnnMoeShape;
typedef struct vkdnnMoeParams
{
    float ema, identity, residual, balance, smooth, contextScale, betaX, betaContext, betaRouterW, betaRouterB, betaExpertW, betaExpertB;
    int initialize, update;
} vkdnnMoeParams;
typedef enum vkdnnMoeSlot
{
    MOE_X,
    MOE_Y,
    MOE_GROUP,
    MOE_FEATURE,
    MOE_CENTER,
    MOE_SUM,
    MOE_COUNT,
    MOE_CONTEXT,
    MOE_ROUTER_W,
    MOE_ROUTER_B,
    MOE_EXPERT_W,
    MOE_EXPERT_B,
    MOE_ROUTE,
    MOE_PROB,
    MOE_PROB_SUM,
    MOE_HARD_COUNT,
    MOE_CROP,
    MOE_DY,
    MOE_DX,
    MOE_DCONTEXT,
    MOE_DRW,
    MOE_DRB,
    MOE_DEW,
    MOE_DEB,
    MOE_DELTA,
    MOE_LOGIT_GRAD,
    MOE_SLOTS
} vkdnnMoeSlot;
typedef struct vkdnnMoeLayout
{
    size_t offset[MOE_SLOTS], elements[MOE_SLOTS], bytes;
} vkdnnMoeLayout;
VKDNN_API vkdnnStatus_t vkdnnGetMoeLayout(vkdnnMoeKind kind, const vkdnnMoeShape* shape, vkdnnMoeLayout* layout);
VKDNN_API vkdnnStatus_t vkdnnMoeForward(vkdnnHandle_t handle, vkdnnMoeKind kind, const vkdnnMoeShape* shape, const vkdnnMoeParams* params, void* arena);
VKDNN_API vkdnnStatus_t vkdnnMoeBackward(vkdnnHandle_t handle, vkdnnMoeKind kind, const vkdnnMoeShape* shape, const vkdnnMoeParams* params, void* arena);
#ifdef __cplusplus
}
#endif
