"""Expand the matrix suite with stratified shapes and preserve the baseline cases."""
import collections
import csv
import json
import math
import random
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "tests" / "matrix.csv"
START_IDS = {"mm": 910000, "bmm": 920000, "addmm": 930000}
STAGES = {"mm": ("fwd", "dx", "dw"), "bmm": ("fwd", "dx", "dw"), "addmm": ("fwd", "dx", "dw", "db")}
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)
TAILS = (15, 17, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513)
ALIGNED = (32, 64, 96, 128, 160, 192, 256, 384, 512, 768, 1024)
SMALL = (1, 2, 4, 8, 16, 24, 32)
ATTENTION = ((64, 64, 64), (128, 64, 128), (128, 128, 64), (256, 64, 256),
             (256, 256, 64), (49, 32, 49), (197, 64, 197), (49, 49, 32))
LARGE = {
    "mm": [(1, 4096, 4096, 4096), (1, 8192, 4096, 1024), (1, 2048, 8192, 1024)],
    "bmm": [(2, 512, 512, 512), (8, 256, 512, 256), (32, 128, 256, 128), (128, 64, 128, 64)],
    "addmm": [(1, 2048, 2048, 4096), (1, 8192, 1024, 4096), (1, 1024, 8192, 2048)],
}


def shape(op, category, index, attempt, rng):
    batch = BATCHES[(index + attempt) % len(BATCHES)] if op == "bmm" else 1
    if category == 0:
        m, k, n = (rng.choice(SMALL) for _ in range(3))
    elif category == 1:
        size = rng.choice(ALIGNED[:10] if op == "bmm" else (*ALIGNED, 2048, 4096))
        m, k, n = size, max(1, size + rng.choice((-1, 0, 1))), size
    elif category == 2:
        m, k, n = rng.choice((32, 64, 128, 256)), rng.choice((512, 1024, 2048, 4096, 8192)), rng.choice((16, 31, 64, 127, 256))
    elif category == 3:
        values = [rng.choice(ALIGNED[:8]) for _ in range(3)]
        values[(index // 6) % 3] = rng.choice(TAILS)
        m, k, n = values
    elif category == 4:
        large = rng.choice((256, 512, 1024, 2048, 4096, 8192))
        short = rng.choice((4, 16, 32, 64, 127))
        m, n = (large, short) if index // 6 % 2 else (short, large)
        k = rng.choice((32, 128, 257, 512, 1024))
    else:
        m, k, n = ATTENTION[(index // 6 + attempt) % len(ATTENTION)]
        m += attempt // len(ATTENTION)
    return batch, m, k, n


def tensor_signature(row):
    lhs, rhs = json.loads(row["buffers"])[:2]
    return lhs[0], lhs[-2], lhs[-1], rhs[-1]


def encode(op, batch, m, k, n, preferred_outer):
    left, right, out = [batch, m, k], [batch, k, n], [batch, m, n]
    buffers = [left, right, out, out, left, right]
    if op == "bmm":
        return 1, [left, right], buffers
    if op == "addmm":
        outer = math.gcd(m, preferred_outer)
        return outer, [n, [m // outer, k], [k, n]], [*buffers, [n], [n]]
    return 1, [[m, k], [k, n]], buffers


def main():
    with PATH.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        baseline = [row for row in reader if not any(start <= int(row["id"]) < start + 100 for start in START_IDS.values())]
    geometries = set()
    redundant = set()
    for row in baseline:
        if row["stage"] != "fwd":
            continue
        signature = row["op"], tensor_signature(row)
        if signature in geometries:
            redundant.add((row["op"], row["id"], row["n"]))
        geometries.add(signature)
    rows = [row for row in baseline if (row["op"], row["id"], row["n"]) not in redundant]
    for op, first_id in START_IDS.items():
        rng = random.Random(first_id)
        baseline = [row for row in rows if row["op"] == op and row["stage"] == "fwd"]
        seen = {tensor_signature(row) for row in baseline}
        for index in range(100 - len(baseline)):
            if index < len(LARGE[op]):
                dims = LARGE[op][index]
            else:
                for attempt in range(1000):
                    dims = shape(op, index % 6, index, attempt, rng)
                    b, m, k, n = dims
                    if dims not in seen and math.prod(dims) <= 2**36 and b * (m*k + k*n + m*n) <= 2**24:
                        break
                else:
                    raise RuntimeError(f"Could not generate {op} case {index}")
            assert dims not in seen
            seen.add(dims)
            outer, args, buffers = encode(op, *dims, BATCHES[index % len(BATCHES)])
            for stage in STAGES[op]:
                rows.append(dict(suite="base", group="matrix", id=first_id + index, n=outer, op=op, stage=stage,
                                 args=json.dumps(args, separators=(",", ":")), axis=0,
                                 buffers=json.dumps(buffers, separators=(",", ":")), seed=990000000 + first_id + index))
    assert collections.Counter(row["op"] for row in rows) == {"mm": 300, "bmm": 300, "addmm": 400}
    with PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
