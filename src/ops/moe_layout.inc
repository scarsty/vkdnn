// Shared by the host and GLSL. L(slot, count) appends a contiguous FP32 slice.
L(X, n * c * s)
L(Y, n * o * s)
L(GROUP, n)
if (kind == 0)
{
    L(FEATURE, n * f)
    L(CENTER, g * f)
    L(SUM, g * f)
    L(COUNT, g)
}
else
{
    if (kind == 1)
    {
        L(COUNT, g)
        L(CONTEXT, n * c * s)
        L(ROUTER_W, g * e * c)
        L(ROUTER_B, g * e)
        L(ROUTE, n * s)
        L(PROB, n * s * e)
        L(PROB_SUM, g * e)
        L(HARD_COUNT, g * e)
        L(CROP, n)
        L(DCONTEXT, n * c * s)
        L(DRW, g * e * c)
        L(DRB, g * e)
        L(DELTA, n * c * s)
        L(LOGIT_GRAD, n * s * e)
    }
    L(EXPERT_W, g * e * o * c)
    L(EXPERT_B, g * e * o)
    L(DEW, g * e * o * c)
    L(DEB, g * e * o)
}
L(DY, n * o * s)
L(DX, n * c * s)
