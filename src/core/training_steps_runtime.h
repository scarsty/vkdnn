#pragma once
#include "training_steps_internal.h"
namespace vkdnn
{
vkdnnError_t runSteps(int device, StepParams p, const StepBuffers& data)
{
    return guarded([&](Runtime& state)
        {
            if (device != currentDevice)
            {
                return vkdnnErrorInvalidDevice;
            }
            Pointer ptr[10]{};
            for (unsigned i = 0; i < 10; ++i)
            {
                if (!data.count[i])
                {
                    continue;
                }
                auto& a = ptr[i];
                a = locate(state, data.address[i]);
                if (data.count[i] > SIZE_MAX / 4)
                {
                    return vkdnnErrorNotSupported;
                }
                if (!fits(a, size_t(data.count[i]) * 4) || a.offset % 4)
                {
                    return vkdnnErrorInvalidValue;
                }
                if (a.allocation->device != device)
                {
                    return vkdnnErrorInvalidDevice;
                }
                if (a.offset / 4 > UINT32_MAX - data.count[i])
                {
                    return vkdnnErrorNotSupported;
                }
                for (unsigned j = 0; j < i; ++j)
                {
                    if (!data.count[j])
                    {
                        continue;
                    }
                    auto& b = ptr[j];
                    if (a.allocation == b.allocation && a.offset / 4 < b.offset / 4 + data.count[j] && b.offset / 4 < a.offset / 4 + data.count[i])
                    {
                        return vkdnnErrorInvalidValue;
                    }
                }
            }
            auto send = [&](TrainingStep op, uint32_t groups, unsigned a, unsigned b, unsigned c, unsigned d)
            {
                unsigned slot[] = { a, b, c, d };
                vkdnnMemory_t buffers[4];
                for (unsigned i = 0; i < 4; ++i)
                {
                    const auto& t = ptr[slot[i]];
                    buffers[i] = t.allocation->memory;
                    p.offset[i] = uint32_t(t.offset / 4);
                }
                StepParams params = p;
                params.op = op;
                return dispatchStep(ptr[0].allocation->context, buffers, params, groups);
            };
            using S = TrainingStep;
            if (p.op == S::planCount)
            {
                uint32_t n = p.rows > p.width ? p.rows : p.width;
                auto status = send(S::planCount, (n - 1) / 64 + 1, 0, 1, 2, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                status = send(S::planPrefix, 1, 0, 1, 2, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                return send(S::planFill, (p.width - 1) / 64 + 1, 0, 1, 2, 3);
            }
            if (p.op == S::reorder || p.op == S::dispatchGrad)
            {
                return send(p.op, p.op == S::reorder ? p.rows : p.rows / p.width, 0, 1, 0, 2);
            }
            if (p.op == S::balance)
            {
                auto status = send(p.op, p.rows, 0, 1, 2, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                p.width = p.rows;
                p.rows = 1;
                p.inner = 1;
                return send(S::add, 1, 2, 4, 2, 2);
            }
            if (p.op == S::unscale || p.op == S::accumulate)
            {
                return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 0, 1);
            }
            if (p.op == S::streamStats || p.op == S::streamDelta)
            {
                auto stream = [&](S op, uint32_t groups, unsigned dst)
                {
                    unsigned slot[] = { 0, 1, 2, p.mask ? 9u : 0u, 3, 4, data.count[5] ? 5u : 0u, dst };
                    vkdnnMemory_t buffers[8];
                    for (unsigned i = 0; i < 8; ++i)
                    {
                        const auto& t = ptr[slot[i]];
                        buffers[i] = t.allocation->memory;
                        if (i < 4)
                        {
                            p.offset[i] = uint32_t(t.offset / 4);
                        }
                        else
                        {
                            p.extra[i - 4] = uint32_t(t.offset / 4);
                        }
                    }
                    p.op = op;
                    return dispatchStep(ptr[0].allocation->context, buffers, p, groups);
                };
                const uint32_t tiles = (p.inner - 1) / 64 + 1;
                if (p.op == S::streamStats)
                {
                    auto status = stream(S::streamStats, p.rows, 4);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    return stream(S::streamOutput, p.rows * tiles, 4);
                }
                auto status = stream(S::streamDelta, p.rows, 6);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                status = stream(S::streamDQ, p.rows * tiles, 6);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                uint32_t keyTiles = data.count[1] / p.inner * tiles;
                status = stream(S::streamDK, keyTiles, 7);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                return stream(S::streamDV, keyTiles, 8);
            }

            if (p.op == S::gate)
            {
                return send(p.op, p.rows, 0, 1, 0, 2);
            }
            if (p.op == S::gateGrad)
            {
                return send(p.op, p.rows, 0, 1, 2, 3);
            }
            if (p.op == S::combine)
            {
                return send(p.op, p.rows, 0, 1, data.count[3] ? 3 : 0, 2);
            }
            if (p.op == S::expertGrad)
            {
                auto status = send(S::expertGrad, p.rows, 2, 1, 0, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                status = send(S::weightGrad, p.rows * p.width, 0, 1, 2, 4);
                if (status != vkdnnSuccess || !data.count[5])
                {
                    return status;
                }
                return send(S::sharedGrad, p.rows, 2, 1, 0, 5);
            }
            if (p.op == S::adamW)
            {
                return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 2, 3);
            }
            if (p.op == S::clip)
            {
                return send(p.op, (p.rows - 1) / 64 + 1, 0, 1, 0, 0);
            }
            if (p.op == S::scores)
            {
                // Partition the key axis. Four adjacent query heads can reuse the same K/V loads.
                const bool share = p.groupSize % 4 == 0 && p.width >= 64 && (p.rows >= 128 || p.width >= 512);
                const uint32_t rows = share ? p.rows / 4 : p.rows;
                const uint32_t tiles = (p.width - 1) / 64 + 1;
                auto status = send(share ? S::sharedScores : S::scores, rows * tiles, 0, 1, 2, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                status = send(S::normalize, p.rows, 3, 1, 2, 3);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                const bool shareValues = share && p.rows >= 1024;
                return send(shareValues ? S::sharedOutput : S::output, shareValues ? rows : p.rows, 3, 2, 0, 4);
            }
            if (p.op == S::scoreGrad)
            {
                auto status = send(S::scoreGrad, p.rows, 4, 2, 3, 5);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                status = send(S::queryGrad, p.rows, 5, 1, 0, 6);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                const auto keys = data.count[1] / p.inner;
                status = send(S::keyGrad, keys, 5, 0, 1, 7);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                return send(S::valueGrad, keys, 3, 4, 1, 8);
            }
            return send(p.op, p.rows, 0, 1, 0, 0);
        });
}
}    //namespace vkdnn
