#pragma once

#include "local_attention_internal.h"
namespace vkdnn
{
vkdnnError_t localAttentionDispatch(ContextHandle, vkdnnMemory_t*, const LocalAttentionParams&);
}
vkdnnError_t runtimeLocalAttention(int device, LocalAttentionParams p, const void* const* addr, const float* beta, bool back)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice) { return vkdnnErrorInvalidDevice; }
            const uint32_t n = p.width * p.tokens, e = p.edges;
            const size_t sizes[] = { n, n, n, e / p.heads, e, n, 2ull * e + 1, n, n, n, e };
            Pointer ptr[11]{};
            for (int i = 0; i < (back ? 11 : 7); ++i)
            {
                if (i >= 7 && !addr[i]) { continue; }
                ptr[i] = locate(state, addr[i]);
                if (!fits(ptr[i], 4 * sizes[i]) || ptr[i].offset % 4 || ptr[i].allocation->device != device) { return vkdnnErrorInvalidValue; }
                if (ptr[i].offset / 4 + sizes[i] > UINT32_MAX) { return vkdnnErrorNotSupported; }
                for (int j = 0; j < i; ++j)
                {
                    if (i < 6 && (back || i != 5)) { continue; }
                    if (ptr[j].allocation != ptr[i].allocation || ptr[j].offset >= ptr[i].offset + sizes[i] * 4 || ptr[i].offset >= ptr[j].offset + sizes[j] * 4) { continue; }
                    if (j >= 7 && addr[i] == addr[j] && sizes[i] == sizes[j] && beta[i - 7] == beta[j - 7]) { continue; }
                    return vkdnnErrorNotSupported;
                }
            }
            auto ctx = ptr[0].allocation->context;
            auto run = [&](uint32_t op, uint32_t count, int a, int b, int c, int d)
            {
                p.op = op;
                p.count = count;
                int roles[] = { a, b, c, d };
                vkdnnMemory_t mem[4];
                for (int z = 0; z < 4; ++z)
                {
                    const auto& x = ptr[roles[z]];
                    mem[z] = x.allocation->memory;
                    p.offset[z] = uint32_t(x.offset / 4);
                }
                return localAttentionDispatch(ctx, mem, p);
            };
            const auto flag = ptr[6].offset + size_t(e) * 8;
            auto status = setMemory(ctx, ptr[6].allocation->memory, flag, 0, 4);
            if (status == vkdnnSuccess) { status = run(0, e, 0, 1, 3, 6); }
            if (status == vkdnnSuccess) { status = run(1, p.tokens * p.heads, 4, 3, 6, 6); }
            uint32_t invalid = 0;
            if (status == vkdnnSuccess) { status = copyDtoH(ctx, &invalid, ptr[6].allocation->memory, flag, 4); }
            if (status != vkdnnSuccess) { return status; }
            if (invalid) { return vkdnnErrorInvalidValue; }
            if (!back) { return run(2, n, 2, 3, 6, 5); }
            status = run(3, e, 5, 2, 3, 6);
            if (status == vkdnnSuccess) { status = run(4, p.tokens * p.heads, 6, 3, 6, 6); }
            for (int i = 7; i < 11 && status == vkdnnSuccess; ++i)
            {
                if (!addr[i]) { continue; }
                bool first = true;
                for (int j = 7; j < i; ++j)
                {
                    if (addr[i] == addr[j]) { first = false; }
                }
                if (first)
                {
                    p.beta = beta[i - 7];
                    status = run(5, uint32_t(sizes[i]), i, i, i, i);
                }
                if (status != vkdnnSuccess) { break; }
                if (i == 7) { status = run(6, n, 1, 3, 6, i); }
                else if (i == 8) { status = run(7, n, 0, 3, 6, i); }
                else if (i == 9) { status = run(8, n, 5, 3, 6, i); }
                else
                {
                    status = run(9, e, 6, 3, 6, i);
                }
            }
            return status;
        });
}
