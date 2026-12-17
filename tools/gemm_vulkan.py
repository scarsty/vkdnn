"""Check FP32 GEMM and time Vulkan submissions using a VKDNN_WINDOW_TIMING build.

Requires Python 3 and NumPy. Pass the shared library and optionally NN/NT, M, N, K.
Use the Vulkan SPIR-V build for these measurements.
"""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path
import statistics

import numpy as np


def bind(lib, name, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = ct.c_int

    def checked(*values):
        status = fn(*values)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    return checked


def run(path, cases, seed, windows):
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
    scalar = ct.POINTER(ct.c_float)
    lib = ct.CDLL(str(path))
    device = bind(lib, "vkSetDevice", integer)
    mode = bind(lib, "vkSetExecutionMode", integer)
    reset = bind(lib, "vkDeviceReset")
    create = bind(lib, "vkblasCreate", ct.POINTER(ptr))
    destroy = bind(lib, "vkblasDestroy", ptr)
    alloc = bind(lib, "vkMalloc", ct.POINTER(ptr), size)
    free = bind(lib, "vkFree", ptr)
    copy = bind(lib, "vkMemcpy", ptr, ptr, size, integer)
    gemm = bind(lib, "vkblasSgemm", ptr, integer, integer, integer, integer,
                integer, scalar, ptr, integer, ptr, integer, scalar, ptr, integer)
    begin = bind(lib, "vkDiagnosticWindowBegin")
    end = bind(lib, "vkDiagnosticWindowEnd", ct.POINTER(ct.c_double))
    print(path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    handle = ptr()
    device(0)
    try:
        mode(1)
        create(ct.byref(handle))
        for op, m, n, k in cases:
            # Products and every partial sum are exact in FP32. Odd magnitudes
            # above 2048 also expose input rounding to a ten-bit fraction.
            rng = np.random.default_rng(seed)
            a = rng.integers(-1, 2, (k, m), dtype=np.int8).astype("f")
            b = rng.integers(2048, 2304, (n, k), dtype=np.int16).astype("f")
            b *= 2 * rng.integers(0, 2, b.shape, dtype=np.int8) - 1
            expected = b @ a
            nt = int(op == "NT")
            if nt:
                b = b.T.copy()
            out = np.full_like(expected, np.nan)
            buffers = []
            try:
                for host in (a, b, out):
                    buf = ptr()
                    alloc(ct.byref(buf), host.nbytes)
                    buffers.append(buf)
                    copy(buf, host.ctypes.data, host.nbytes, 1)
                left, right, result = buffers
                alpha, beta = ct.c_float(1), ct.c_float(0)

                def submit():
                    gemm(handle, 0, nt, m, n, k, ct.byref(alpha), left, m,
                         right, n if nt else k, ct.byref(beta), result, m)

                def verify(exact):
                    copy(out.ctypes.data, result, out.nbytes, 2)
                    if exact:
                        np.testing.assert_array_equal(out, expected)
                    else:
                        np.testing.assert_allclose(out, expected, atol=0.0003,
                                                   rtol=0.00004, equal_nan=False)

                submit()
                verify(True)

                # Time dense inputs separately. Small integers can change GPU
                # power and clock behavior even for identical SPIR-V.
                a = rng.uniform(-1, 1, (k, m)).astype("f")
                b = rng.uniform(-1, 1, (n, k)).astype("f")
                expected = b.astype("d") @ a.astype("d")
                if nt:
                    b = b.T.copy()
                for buf, host in zip(buffers, (a, b)):
                    copy(buf, host.ctypes.data, host.nbytes, 1)
                submit()
                verify(False)
                calls = min(128, max(1, 1374389534720 // (m * n * k)))
                elapsed = ct.c_double()
                samples = []
                for _ in range(4 + windows):
                    begin()
                    for _ in range(calls):
                        submit()
                    end(ct.byref(elapsed))
                    samples.append(elapsed.value / calls)
                verify(False)
                us = statistics.median(samples[4:])
                print(f"{op} {m}x{n}x{k} PASS seed={seed} windows={windows} "
                      f"calls={calls} median={us:.3f} us "
                      f"{2*m*n*k/us/1e6:.3f} TFLOP/s", flush=True)
            finally:
                for buf in buffers:
                    free(buf)
    finally:
        if handle:
            destroy(handle)
        reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--case", nargs=4, action="append", metavar=("OP", "M", "N", "K"))
    parser.add_argument("--seed", type=int, default=238)
    parser.add_argument("--windows", type=int, default=21)
    args = parser.parse_args()
    cases = []
    for name, *dims in args.case or [("NN", 4096, 4096, 4096), ("NT", 2048, 1024, 4096)]:
        m, n, k = map(int, dims)
        if name not in ("NN", "NT") or min(m, n, k) <= 0 or k * 2303 > 2**24:
            parser.error("Use NN or NT, positive dimensions and K * 2303 <= 2^24")
        cases.append((name, m, n, k))
    if args.windows <= 0:
        parser.error("Expected a positive window count")
    run(args.library.resolve(strict=True), cases, args.seed, args.windows)
