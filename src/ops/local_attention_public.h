#pragma once

#include "../core/local_attention_internal.h"
#include "vkdnn/vkdnn.h"
static vkdnnStatus_t localAttention(vkdnnHandle_t handle, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView idx, vkdnnTensorView b, vkdnnTensorView y, int heads, void* ws, size_t bytes, const float* beta, bool bf16 = false)
{
    return guarded(handle, [&]
        {
            auto same = [&](vkdnnTensorView x)
            {
                return x.n == q.n && x.c == 1 && x.h == q.h && x.w == q.w;
            };
            auto edges = viewCount(b);
            if (!viewCount(q) || !same(q) || !same(k) || !same(v) || !same(y) || heads <= 0 || q.w % heads || !edges || b.w != heads || b.n != q.n || b.c != q.h || b.h != idx.w || idx.n != q.n || idx.h != q.h || idx.c != 1 || bytes < (2ull * edges + 1) * 4) { return VKDNN_STATUS_BAD_PARAM; }
            if (bf16 && beta && bytes < (2ull * edges + 1 + viewCount(q)) * sizeof(float)) { return VKDNN_STATUS_BAD_PARAM; }
            LocalAttentionParams p{};
            p.tokens = q.h * q.n;
            p.width = q.w;
            p.slots = idx.w;
            p.heads = heads;
            p.edges = edges;
            const void* a[] = { q.data, k.data, v.data, idx.data, b.data, beta ? y.gradient : y.data, ws, q.gradient, k.gradient, v.gradient, b.gradient };
            return mapStatus(runtimeLocalAttention(handle->device, p, a, beta, beta != nullptr, bf16));
        });
}
vkdnnStatus_t vkdnnLocalAttentionForward(vkdnnHandle_t h, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView i, vkdnnTensorView b, vkdnnTensorView y, int heads, void* w, size_t bytes)
{ return localAttention(h, q, k, v, i, b, y, heads, w, bytes, nullptr); }
vkdnnStatus_t vkdnnLocalAttentionBackward(vkdnnHandle_t h, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView i, vkdnnTensorView b, vkdnnTensorView y, int heads, float bq, float bk, float bv, float bb, void* w, size_t bytes)
{
    const float beta[] = { bq, bk, bv, bb };
    return localAttention(h, q, k, v, i, b, y, heads, w, bytes, beta);
}

vkdnnStatus_t vkdnnLocalAttentionForwardBFloat16(vkdnnHandle_t h, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView i, vkdnnTensorView b, vkdnnTensorView y, int heads, void* w, size_t bytes)
{ return localAttention(h, q, k, v, i, b, y, heads, w, bytes, nullptr, true); }
vkdnnStatus_t vkdnnLocalAttentionBackwardBFloat16(vkdnnHandle_t h, vkdnnTensorView q, vkdnnTensorView k, vkdnnTensorView v, vkdnnTensorView i, vkdnnTensorView b, vkdnnTensorView y, int heads, float bq, float bk, float bv, float bb, void* w, size_t bytes)
{
    const float beta[] = { bq, bk, bv, bb };
    return localAttention(h, q, k, v, i, b, y, heads, w, bytes, beta, true);
}
