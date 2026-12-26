"""Three-round FP32 comparison of VKDNN training helpers with PyTorch CUDA."""
import argparse
import csv
import ctypes as C
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch as t

P, F, Z = C.c_void_p, C.c_float, C.c_size_t
REPEATS = 16


class View(C.Structure):
    _fields_ = [(k, C.c_int) for k in "nchw"] + [("data", P), ("gradient", P)]


def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with status {status}")


def prepare(row, buffer):
    """Each buffer has a Vulkan pointer and a CUDA tensor. Return all written buffers."""
    shape = tuple(int(row[k]) for k in ("outer", "width", "inner"))
    outer, width, inner = shape
    n = outer * width * inner
    op = row["api"][5:-2]
    count = Z(n)
    a = buffer(t.empty(n).uniform_(-1, 1))
    if op == "ReduceAxis":
        y = buffer(t.zeros(outer, inner))
        mode = row["mode"]
        code, func = {"sum": (0, t.sum), "max": (1, t.amax), "mean": (2, t.mean),
                      "norm2": (3, t.linalg.vector_norm)}[mode]
        return (code, *shape, a.ptr, y.ptr), [y], lambda: func(a.x.view(shape), dim=1, out=y.x)
    if op == "ClipGradNorm":
        norm = buffer(t.tensor([2.0]))
        return (count, a.ptr, norm.ptr, F(1.5)), [a], lambda: a.x.mul_((1.5 / (norm.x + 1e-6)).clamp_max_(1))

    y = buffer(t.zeros(n))
    x, out = a.x, y.x
    if op == "Sign":
        def sign():
            t.sign(x, out=out).masked_fill_(x.abs() <= .2, 0).mul_(.75)
        return (count, a.ptr, y.ptr, F(.75), F(.2)), [y], sign
    if op == "AddNumber":
        bias = t.tensor(.25, device='cuda')
        return (count, a.ptr, y.ptr, F(.25), F(.75)), [y], lambda: t.add(bias, x, alpha=.75, out=out)
    if op in ("AdaDeltaUpdate", "RmsPropUpdate", "AdamUpdate", "AdamWUpdate"):
        v = buffer(t.rand(n).add_(.1))
        if op == "RmsPropUpdate":
            def rms():
                v.x.mul_(.95).addcmul_(x, x, value=.05)
                t.div(x, (v.x + 1e-6).sqrt_(), out=out)
            return (count, a.ptr, v.ptr, y.ptr, F(.95), F(1e-6)), [v, y], rms
        m = buffer(t.rand(n).add_(.1))
        if op == "AdaDeltaUpdate":
            def delta():
                v.x.mul_(.95).addcmul_(x, x, value=.05)
                t.mul(x, ((m.x + 1e-6) / (v.x + 1e-6)).sqrt_(), out=out)
                m.x.mul_(.95).addcmul_(out, out, value=.05)
            return (count, a.ptr, v.ptr, m.ptr, y.ptr, F(.95), F(1e-6)), [v, m, y], delta
        if op == "AdamUpdate":
            def adam():
                m.x.lerp_(x, .1)
                v.x.mul_(.999).addcmul_(x, x, value=.001)
                t.div(m.x / (1-.9**10), (v.x / (1-.999**10)).sqrt_().add_(1e-8), out=out)
            views = tuple(View(1, 1, 1, n, b.ptr, None) for b in (a, m, v, y))
            return (*views, F(.9), F(.999), F(1e-8), F(10)), [m, v, y], adam
        p = buffer(t.rand(n))
        step = t.tensor(10., device="cuda")
        def adamw():
            t._fused_adamw_([p.x], [x], [m.x], [v.x], [], [step], lr=.001, beta1=.9, beta2=.999,
                            weight_decay=.01, eps=1e-8, amsgrad=False, maximize=False)
        args = (count, a.ptr, p.ptr, m.ptr, v.ptr, F(.001), F(.9), F(.999), F(1e-8), F(.01), C.c_uint64(10))
        return args, [p, m, v], adamw

    grad = buffer(t.rand(n))
    if op == "KlLvBackward":
        return (count, a.ptr, grad.ptr, F(.75), F(.5)), [grad], lambda: grad.x.mul_(.5).add_(x.expm1(), alpha=.375)
    b = buffer(t.empty(n).uniform_(-1, 1))
    args = (count, a.ptr, b.ptr, y.ptr)
    if op == "ElementDiv":
        return (*args, F(.1), F(2), F(.75)), [y], lambda: t.div((x + .1).mul_(.75), b.x + 2, out=out)
    if op == "MatrixMax":
        return args, [y], lambda: t.maximum(x, b.x, out=out)
    if op == "ZeroLimit":
        return (*args, F(.2)), [y], lambda: t.sub(x, b.x, out=out).masked_fill_(b.x > .2, 0)
    if op == "L1LossBackward":
        args = (count, a.ptr, b.ptr, grad.ptr, F(.75), F(.5))
        return args, [grad], lambda: grad.x.mul_(.5).add_((x - b.x).sign_(), alpha=.75)
    noise = buffer(t.randn(n))
    if op == "ReparamForward":
        args = (count, a.ptr, b.ptr, noise.ptr, y.ptr)
        return args, [y], lambda: t.addcmul(x, (b.x * .5).exp_(), noise.x, out=out)
    other = buffer(t.rand(n))
    if op == "ReparamBackward":
        def backward():
            grad.x.add_(b.x, alpha=.75)
            other.x.addcmul_(b.x, (x * .5).exp_().mul_(noise.x), value=.25)
        return (count, a.ptr, noise.ptr, b.ptr, grad.ptr, other.ptr, F(.75), F(.5)), [grad, other], backward
    if op == "MatrixMaxBackward":
        saved = buffer(t.maximum(a.host, b.host))
        def maximum():
            mask = x == saved.x
            grad.x.mul_(.5).addcmul_(noise.x, mask, value=.75)
            other.x.mul_(.25).addcmul_(noise.x, ~mask, value=.75)
        args = (count, a.ptr, saved.ptr, noise.ptr, grad.ptr, other.ptr, F(.5), F(.25), F(.75))
        return args, [grad, other], maximum
    raise ValueError(op)


def measure(lib, handle, row, stack):
    def allocate(host):
        ptr = P()
        checked(lib.vkMalloc, C.byref(ptr), Z(host.nbytes))
        stack.callback(checked, lib.vkFree, ptr)
        checked(lib.vkMemcpy, ptr, P(host.data_ptr()), Z(host.nbytes), 1)
        return ptr

    class Buffer:
        def __init__(self, host):
            self.host = host
            self.ptr = allocate(host)
            self.x = host.cuda()

    t.manual_seed(int(row["seed"]))
    args, outputs, reference = prepare(row, Buffer)
    fn = getattr(lib, row["api"])
    initial = [(b, allocate(b.host), b.x.clone()) for b in outputs]
    checked(lib.vkDeviceSynchronize)
    checked(fn, handle, *args)
    reference()
    checked(lib.vkDeviceSynchronize)
    bad = 0
    for b in outputs:
        result = t.empty_like(b.host)
        checked(lib.vkMemcpy, P(result.data_ptr()), b.ptr, Z(result.nbytes), 2)
        ref = b.x.cpu()
        diff = (result - ref).abs()
        bad += int((~diff.isfinite() | (diff > .0002 + .003 * ref.abs())).sum())

    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph, stream=t.cuda.current_stream()):
        for _ in range(REPEATS):
            reference()
    graph.replay()
    t.cuda.synchronize()
    start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    vk, cu = [], []
    for target in (vk, cu, cu, vk):
        for _ in range(5):
            if target is vk:
                for b, ptr, _ in initial:
                    checked(lib.vkMemcpy, b.ptr, ptr, Z(b.host.nbytes), 3)
                checked(lib.vkDeviceSynchronize)
                us = C.c_double()
                checked(lib.vkDiagnosticWindowBegin)
                try:
                    for _ in range(REPEATS):
                        checked(fn, handle, *args)
                finally:
                    checked(lib.vkDiagnosticWindowEnd, C.byref(us))
                vk.append(us.value / REPEATS)
            else:
                for b, _, x in initial:
                    b.x.copy_(x)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                cu.append(start.elapsed_time(end) * 1000 / REPEATS)
    if min(vk + cu) <= 0:
        raise RuntimeError("Invalid GPU timestamp")
    return bad, median(vk), median(cu), median(vk) / median(cu)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("other.csv"))
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if row.get("suite", "training_helpers") == "training_helpers"]
    if not rows:
        parser.error("Manifest contains no training helper cases")
    t.set_num_threads(4)
    print(t.cuda.get_device_name(), t.__version__)
    lib = C.CDLL(str(args.dll.resolve()))
    checked(lib.vkSetDevice, 0)
    checked(lib.vkSetExecutionMode, 1)
    handle = P()
    checked(lib.vkdnnCreate, C.byref(handle))
    shuffled = rows.copy()
    random.Random(42).shuffle(shuffled)
    results = {r["id"]: [] for r in rows}
    try:
        with args.output.open("x", newline="") as f, t.cuda.stream(t.cuda.Stream()):
            writer = csv.writer(f)
            writer.writerow([*rows[0], "round", "bad", "vk_us", "cuda_us", "ratio"])
            for i, order in enumerate((rows, rows[::-1], shuffled), 1):
                for row in order:
                    with ExitStack() as stack:
                        values = measure(lib, handle, row, stack)
                    writer.writerow([*row.values(), i, *values])
                    f.flush()
                    results[row["id"]].append(values)
                    print(i, row["id"], row["api"], *values, flush=True)
    finally:
        checked(lib.vkdnnDestroy, handle)
    ratios = [[v[3] for v in group] for group in results.values() if not any(v[0] for v in group)]
    print("cases, correct, passed, faster, worst", len(rows), len(ratios),
          sum(median(r) <= 1.1 for r in ratios), sum(max(r) < 1 for r in ratios),
          max(map(median, ratios), default=None))


if __name__ == "__main__":
    main()
