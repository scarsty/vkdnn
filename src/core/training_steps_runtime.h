#pragma once
#include "training_steps_internal.h"
namespace vkdnn
{
vkdnnError_t runSteps(int device, StepParams p, const StepBuffers& data, bool directBf16)
{
    vkdnnMemory_t mems[10]{};
    size_t offsets[10]{};
    using Step = TrainingStep;
    const bool attention = directBf16 && p.op == Step::scores;
    const bool expert = directBf16 && (p.op == Step::expertLinear || p.op == Step::expertDX);
    const bool moe = directBf16 && (p.op == Step::gate || p.op == Step::gateGrad || p.op == Step::reorder || p.op == Step::dispatchGrad || p.op == Step::combine || p.op == Step::expertGrad || p.op == Step::balance);
    const auto width = [&](unsigned i) -> size_t
    {
        if (attention) { return i == 3 ? sizeof(float) : sizeof(uint16_t); }
        if (expert) { return i == 2 || i == 7 ? sizeof(float) : sizeof(uint16_t); }
        if (moe)

        {
            const bool map = i == 1 && p.op != Step::combine && p.op != Step::expertGrad;
            const bool loss = p.op == Step::balance && (i == 2 || i == 4);
            return map || loss ? sizeof(uint32_t) : sizeof(uint16_t);
        }
        const bool scalar = i == 1 && (p.op == TrainingStep::clip || p.op == TrainingStep::unscale);
        const bool moment = p.op == TrainingStep::adam && (i == 1 || i == 2);
        return directBf16 && !scalar && !moment ? sizeof(uint16_t) : sizeof(float);
    };
    return runOnStream(
        [&](Runtime& state, StreamExec& exec)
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
                if (!fits(a, size_t(data.count[i]) * width(i)) || a.offset % width(i))
                {
                    return vkdnnErrorInvalidValue;
                }
                if (a.allocation->device != device)
                {
                    return vkdnnErrorInvalidDevice;
                }
                if (a.offset / width(i) > UINT32_MAX - data.count[i])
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
                    if (a.allocation == b.allocation && a.offset < b.offset + data.count[j] * width(j) && b.offset < a.offset + data.count[i] * width(i))
                    {
                        return vkdnnErrorInvalidValue;
                    }
                }
                mems[i] = a.allocation->memory;
                offsets[i] = a.offset;
            }
            exec = resolveStream(state, device, ptr[0].allocation->context);
            return vkdnnSuccess;
        },
        [&](ContextHandle ctx)
        {
            if (attention)
            {
                for (unsigned i = 0; i < 4; i++) { p.offset[i] = uint32_t(offsets[i] / width(i)); }
                if ((offsets[0] | offsets[1]) % 8) { return vkdnnErrorNotSupported; }
                p.extra[0] = uint32_t(offsets[4] / width(4));
                return dispatchShortAttentionBf16(ctx, mems, p);
            }
            if (expert)
            {
                auto project = [&](Step op, int a, int b, int out)
                {
                    StepParams stage = p;
                    stage.op = op;
                    int slots[] = { a, b, 2, out };
                    vkdnnMemory_t buffers[4];
                    for (unsigned i = 0; i < 4; i++)
                    {
                        buffers[i] = mems[slots[i]];
                        stage.offset[i] = uint32_t(offsets[slots[i]] / width(slots[i]));
                    }
                    return dispatchExpertBf16(ctx, buffers, stage);
                };
                for (int i : { 0, 1, 3, 6, 7 })
                {
                    if (offsets[i] % 16) { return vkdnnErrorNotSupported; }
                }
                if (p.op == Step::expertLinear) { return project(p.op, 0, 1, 3); }
                auto status = project(Step::expertDX, 3, 1, 6);
                if (status != vkdnnSuccess) { return status; }
                return project(Step::expertDW, 3, 0, 7);
            }
            if (directBf16 && !moe)
            {
                for (unsigned i = 0; i < 4; ++i)
                {
                    if (!mems[i]) { mems[i] = mems[0]; }
                    p.offset[i] = uint32_t(offsets[i] / width(i));
                }
                return dispatchBf16Step(ctx, mems, p);
            }
            auto send = [&](TrainingStep op, uint32_t groups, unsigned a, unsigned b, unsigned c, unsigned d)
            {
                unsigned slot[] = { a, b, c, d };
                vkdnnMemory_t buffers[4];
                for (unsigned i = 0; i < 4; ++i)
                {
                    buffers[i] = mems[slot[i]];
                    p.offset[i] = uint32_t(offsets[slot[i]] / width(slot[i]));
                }
                StepParams params = p;
                params.op = op;
                if (moe && op != Step::add) { return dispatchMoeBf16(ctx, buffers, params, groups); }
                return dispatchStep(ctx, buffers, params, groups);
            };
            using S = TrainingStep;
            if (p.op == S::addBroadcastGrad)
            {
                return send(p.op, (data.count[2] + 63) / 64, 0, 1, 2, 0);
            }
            if (p.op >= S::swiglu)
            {
                auto launch = [&](S op, uint32_t rows, uint64_t groups, unsigned a, unsigned b, unsigned c, unsigned out, unsigned saved)
                {
                    if (!groups || groups > UINT32_MAX)
                    {
                        return vkdnnErrorNotSupported;
                    }
                    unsigned slots[] = { a, b, c, out, saved };
                    StepParams stage = p;
                    stage.op = op;
                    stage.rows = rows;
                    vkdnnMemory_t buffers[5];
                    for (unsigned i = 0; i < 5; ++i)
                    {
                        buffers[i] = mems[slots[i]];
                        if (i < 4)
                        {
                            stage.offset[i] = uint32_t(offsets[slots[i]] / 4);
                        }
                        else
                        {
                            stage.extra[0] = uint32_t(offsets[slots[i]] / 4);
                        }
                    }
                    return dispatchStep(ctx, buffers, stage, uint32_t(groups));
                };
                if (p.op == S::swiglu || p.op == S::swigluGrad)
                {
                    return launch(p.op, p.rows, (p.rows + 63) / 64, 0, 1, 0, p.op == S::swiglu ? 1 : 2, 0);
                }
                const unsigned offsetsIdx = data.count[2] ? 2 : 0;
                const uint64_t blocks = p.rows / 16 + p.groupSize;
                // Packed rows remain on device. Use aligned vector panels only when
                // both reduction dimensions fit complete tiles and the row count
                // leaves enough parallelism for the per-weight reduction.
                const bool panel = p.rows <= uint64_t(p.groupSize) * 128 && p.inner % 32 == 0 && p.width % 64 == 0 && p.inner >= 64 && p.width >= 64 && p.groupSize >= 2 && ((offsets[0] | offsets[1] | offsets[3] | offsets[5] | offsets[6] | offsets[7]) & 15) == 0;
                const uint64_t panels = p.rows / 4 + p.groupSize;
                if (p.op == S::expertLinear)
                {
                    if (panel || (supportsNarrowExpertPanels(ctx) && p.width % 8 == 0 && p.width >= 32 && p.inner % 32 == 0 && p.inner >= 64 && p.rows <= uint64_t(p.groupSize) * 128 && ((offsets[0] | offsets[1] | offsets[3] | offsets[4]) & 15) == 0))
                    {
                        const bool smallPanel = p.rows <= uint64_t(p.groupSize) * 6 || (p.width < 64 && p.inner >= 128);
                        const unsigned height = smallPanel ? 4 : 8;
                        return launch(smallPanel ? S::expertPanelShort : S::expertPanel, p.rows, (p.rows / height + uint64_t(p.groupSize)) * (p.width / 8), 0, 1, offsetsIdx, 3, p.queries ? 4 : 0);
                    }
                    bool small = p.rows <= uint64_t(p.groupSize) * 4 && p.inner >= 64;
                    return launch(small ? S::expertNarrow : S::expertLinear, p.rows, small ? uint64_t(p.rows) * p.width : blocks * ((p.width + 15) / 16), 0, 1, offsetsIdx, 3, p.queries ? 4 : 0);
                }
                // Ungated dX and dW read the same upstream gradient and write disjoint outputs.
                if (!p.queries && p.rows >= 16ull * p.groupSize && ((p.width | p.inner) & 31u) == 0 && ((offsets[0] | offsets[1] | offsets[3] | offsets[6] | offsets[7]) & 15u) == 0)
                {
                    auto stage = p;
                    unsigned slots[] = { 3, 1, offsetsIdx, 6, 7, 0 };
                    vkdnnMemory_t io[6];
                    for (unsigned i = 0; i < 6; ++i)
                    {
                        io[i] = mems[slots[i]];
                        if (i < 4)
                        {
                            stage.offset[i] = uint32_t(offsets[slots[i]] / 4);
                        }
                        else
                        {
                            stage.extra[i - 4] = uint32_t(offsets[slots[i]] / 4);
                        }
                    }
                    bool launched = false;
                    auto result = dispatchStep(ctx, io, stage, 0, &launched);
                    if (launched || result != vkdnnSuccess)
                    {
                        return result;
                    }
                }
                unsigned delta = 3;
                if (p.queries)
                {
                    const uint32_t count = p.rows * p.width;
                    auto status = launch(S::swigluGrad, count, (count + 63) / 64, 4, 3, 0, 5, 0);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    delta = 5;
                }
                const uint64_t columns = (p.inner + 15) / 16;
                const uint64_t channels = p.width * (1 + p.queries);
                if (panel)
                {
                    const bool widePanel = p.rows > uint64_t(p.groupSize) * 24;
                    const unsigned width = widePanel ? 32 : 16;
                    auto result = launch(widePanel ? S::expertPanelWideDX : S::expertPanelDX, p.rows, panels * (p.inner / width), delta, 1, offsetsIdx, 6, 0);
                    if (result != vkdnnSuccess)
                    {
                        return result;
                    }
                    return launch(S::expertPanelDW, p.rows, channels / 32 * (p.inner / 32) * p.groupSize, 0, delta, offsetsIdx, 7, 0);
                }
                bool shortRows = p.rows <= uint64_t(p.groupSize) * 4;
                bool thin = shortRows && channels >= 64;
                // A few input gradients need more lanes along the reduction axis.
                S dx = S::expertDX;
                uint64_t dxGroups = blocks * columns;
                if (thin)
                {
                    const bool wide = uint64_t(p.rows) * p.inner >= 2048 && channels <= 1024 && p.groupSize > 1;
                    const unsigned span = wide ? 8 : 2;
                    dx = wide ? S::expertWideDX : S::expertNarrowDX;
                    dxGroups = uint64_t(p.rows) * ((p.inner + span - 1) / span);
                }
                auto status = launch(dx, p.rows, dxGroups, delta, 1, offsetsIdx, 6, 0);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                if (shortRows)
                {
                    return launch(S::expertNarrowDW, p.rows, (channels * p.inner * p.groupSize + 63) / 64, 0, delta, offsetsIdx, 7, 0);
                }
                return launch(S::expertDW, p.rows, columns * ((p.width * (1 + p.queries) + 15) / 16) * p.groupSize, 0, delta, offsetsIdx, 7, 0);
            }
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
                bool usedTiles = false;
                auto stream = [&](S op, uint32_t groups, unsigned dst)
                {
                    unsigned slot[] = { 0, 1, 2, p.mask ? 9u : 0u, 3, (op == S::streamDKV || op == S::streamDKVPair || op == S::streamTiledGrad) ? 8u : 4u, data.count[5] ? 5u : 0u, dst };
                    vkdnnMemory_t buffers[9];
                    for (unsigned i = 0; i < 8; ++i)
                    {
                        buffers[i] = mems[slot[i]];
                        if (i < 4)
                        {
                            p.offset[i] = uint32_t(offsets[slot[i]] / 4);
                        }
                        else
                        {
                            p.extra[i - 4] = uint32_t(offsets[slot[i]] / 4);
                        }
                    }
                    if (op == S::streamTiledGrad)
                    {
                        buffers[8] = mems[7];
                        // Pass dK separately so offset[3] remains the mask offset.
                        p.first = uint32_t(offsets[7] / 4);
                    }
                    p.op = op;
                    return dispatchStep(ctx, buffers, p, groups, &usedTiles);
                };

                // Forward normalization keeps up to 2048 logits per row in registers.
                // Backward can reuse statistics from an online forward pass.
                const bool grad = p.op == S::streamDelta;
                const bool vectorDepth = p.inner % 32 == 0;
                // Few rows and long keys favor split online softmax in forward.
                // The row bounds stay on the device. An optional width estimate can
                // favor direct online reduction without changing the actual key limits.
                const bool localWindow = !grad && p.mask == intervalMask && data.windowHint > 0 && data.windowHint <= 64 && data.windowHint <= p.width / 2;
                bool tiled = !localWindow && p.width >= 32 && p.rows >= 64 && (grad || p.rows > 128 || p.width < 512) && p.inner <= 128 && ((vectorDepth && p.width <= (grad ? 4096u : 2048u)) || (p.inner >= 32 && p.inner % 4 == 0 && p.width <= 1024) || (grad && p.inner > 64 && p.width <= 1024));
                for (unsigned j = 0; j < 9; ++j)
                {
                    if (data.count[j] && offsets[j] % 16)
                    {
                        tiled = false;
                    }
                }
                const uint32_t tiles = (p.inner - 1) / 64 + 1;
                if (p.op == S::streamStats)
                {
                    if (tiled)
                    {
                        auto status = stream(S::streamTiled, 1, 4);
                        if (status != vkdnnSuccess || usedTiles)
                        {
                            return status;
                        }
                    }
                    if (p.inner <= 64 || (p.inner <= 128 && p.rows > 128))
                    {
                        return stream(p.inner <= 64 ? S::streamOnline : S::streamOnlinePair, p.rows, 4);
                    }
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
                if (tiled)
                {
                    status = stream(S::streamTiledGrad, 1, 6);
                    if (status != vkdnnSuccess || usedTiles)
                    {
                        return status;
                    }
                }
                if (tiles == 2 && p.rows > 128)
                {
                    status = stream(S::streamDQPair, p.rows, 6);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    return stream(S::streamDKVPair, data.count[1] / p.inner, 7);
                }
                status = stream(S::streamDQ, p.rows * tiles, 6);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                uint32_t keyTiles = data.count[1] / p.inner * tiles;
                // dK and dV reuse one probability tile. Binding 5 now holds dV.
                return stream(S::streamDKV, keyTiles, 7);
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
                if (!moe && p.scale == 0 && p.inner >= 32 && p.inner <= 128)
                {
                    auto stage = p;
                    for (unsigned i = 0; i < 4; ++i) { stage.offset[i] = uint32_t(offsets[i] / sizeof(float)); }
                    stage.extra[0] = uint32_t(offsets[4] / sizeof(float));
                    vkdnnMemory_t io[] = { mems[0], mems[1], mems[2], mems[3], mems[4], mems[0] };
                    bool fused = false;
                    auto result = dispatchStep(ctx, io, stage, p.rows * p.width, &fused);
                    if (result != vkdnnSuccess) { return result; }
                    if (fused)
                    {
                        if (!data.count[5]) { return vkdnnSuccess; }
                        return send(S::sharedGrad, p.rows, 2, 1, 0, 5);
                    }
                }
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
