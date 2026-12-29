#pragma once

#include "local_attention_internal.h"
namespace vkdnn
{
vkdnnError_t localAttentionDispatch(ContextHandle, vkdnnMemory_t*, const LocalAttentionParams&, bool bf16);
}
vkdnnError_t runtimeLocalAttention(int device, LocalAttentionParams p, const void* const* addr, const float* beta, bool back, bool bf16)
{
    const uint32_t n = p.width * p.tokens, e = p.edges;
    const size_t sizes[] = { n, n, n, e / p.heads, e, n, 2ull * e + 1 + (bf16 && back ? n : 0), n, n, n, e };
    const auto width = [&](int i) -> size_t
    {
        return bf16 && (i < 3 || i == 5 || (i >= 7 && i <= 9)) ? sizeof(uint16_t) : sizeof(float);
    };
    vkdnnMemory_t mems[11]{};
    size_t offsets[11]{};
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            Pointer ptr[11]{};
            for (int i = 0; i < (back ? 11 : 7); ++i)
            {
                if (i >= 7 && !addr[i]) { continue; }
                ptr[i] = locate(state, addr[i]);
                if (!fits(ptr[i], width(i) * sizes[i]) || ptr[i].offset % width(i) || ptr[i].allocation->device != device) { return vkdnnErrorInvalidValue; }
                if (ptr[i].offset / width(i) + sizes[i] > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (int j = 0; j < i; ++j)
                {
                    if (i < 6 && (back || i != 5)) { continue; }
                    if (ptr[j].allocation != ptr[i].allocation || ptr[j].offset >= ptr[i].offset + sizes[i] * width(i) || ptr[i].offset >= ptr[j].offset + sizes[j] * width(j)) { continue; }
                    if (j >= 7 && width(i) == width(j) && addr[i] == addr[j] && sizes[i] == sizes[j] && beta[i - 7] == beta[j - 7]) { continue; }
                    return vkdnnErrorNotSupported;
                }
                mems[i] = ptr[i].allocation->memory;
                offsets[i] = ptr[i].offset;
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            auto run = [&](uint32_t op, uint32_t count, int a, int b, int c, int d)
            {
                p.op = op;
                p.count = count;
                int roles[] = { a, b, c, d };
                vkdnnMemory_t mem[4];
                for (int z = 0; z < 4; ++z)
                {
                    mem[z] = mems[roles[z]];
                    p.offset[z] = uint32_t(offsets[roles[z]] / width(roles[z]));
                }
                return localAttentionDispatch(ctx, mem, p, bf16);
            };
            // All passes mask invalid neighbors on the device.
            auto status = run(LOCAL_ATTENTION_SCORES, e, 0, 1, 3, 6);
            if (status == vkdnnSuccess) { status = run(LOCAL_ATTENTION_NORMALIZE, p.tokens * p.heads, 4, 3, 6, 6); }
            if (status != vkdnnSuccess) { return status; }
            if (!back) { return run(LOCAL_ATTENTION_OUTPUT, n, 2, 3, 6, 5); }
            status = run(LOCAL_ATTENTION_VALUE_DOT_GRADIENT, e, 5, 2, 3, 6);
            if (status == vkdnnSuccess) { status = run(LOCAL_ATTENTION_SOFTMAX_BACKWARD, p.tokens * p.heads, 6, 3, 6, 6); }
            for (int i = 7; i < 11 && status == vkdnnSuccess; ++i)
            {
                if (!addr[i]) { continue; }
                bool first = true;
                for (int j = 7; j < i; ++j)
                {
                    if (addr[i] == addr[j]) { first = false; }
                }
                if (bf16 && i < 10)
                {
                    p.beta = first ? beta[i - 7] : 1.0f;
                    if (i == 7)
                    {
                        status = run(LOCAL_ATTENTION_QUERY_GRADIENT, n, 1, 3, 6, i);
                        continue;
                    }
                    // Key and value gradients share one FP32 scatter buffer, rounded only after all contributions.
                    status = run(LOCAL_ATTENTION_CLEAR_SCATTER, n, 6, 6, 6, 6);
                    if (status == vkdnnSuccess)
                    {
                        if (i == 8) { status = run(LOCAL_ATTENTION_KEY_GRADIENT, n, 0, 3, 6, 6); }
                        else
                        {
                            status = run(LOCAL_ATTENTION_VALUE_GRADIENT, n, 5, 3, 6, 6);
                        }
                    }
                    if (status == vkdnnSuccess) { status = run(LOCAL_ATTENTION_STORE_SCATTER, n, 6, 6, 6, i); }
                    continue;
                }
                if (first)
                {
                    p.beta = beta[i - 7];
                    status = run(LOCAL_ATTENTION_SCALE_GRADIENT, uint32_t(sizes[i]), i, i, i, i);
                }
                if (status != vkdnnSuccess) { break; }
                if (i == 7) { status = run(LOCAL_ATTENTION_QUERY_GRADIENT, n, 1, 3, 6, i); }
                else if (i == 8) { status = run(LOCAL_ATTENTION_KEY_GRADIENT, n, 0, 3, 6, i); }
                else if (i == 9) { status = run(LOCAL_ATTENTION_VALUE_GRADIENT, n, 5, 3, 6, i); }
                else
                {
                    status = run(LOCAL_ATTENTION_BIAS_GRADIENT, e, 6, 3, 6, i);
                }
            }
            return status;
        });
}
