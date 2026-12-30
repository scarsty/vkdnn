"""Validate the three committed performance-test lists.

This checks list structure and coverage only. Performance measurements are
performed by the corresponding C++ tests and the external CUDA comparison
harness.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{name}: empty list")
    return rows


def validate_conv(rows):
    required = {"id", "n", "c", "k", "h", "w", "kh", "kw", "sh", "sw", "ph", "pw"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"conv.csv: missing columns {sorted(missing)}")
    fields = "n h w c k kh kw sh sw ph pw dilation groups".split()
    geometry = {tuple(int(row[name]) for name in fields) for row in rows}
    if len(geometry) != len(rows) or len(rows) != 1500:
        raise ValueError("conv.csv: expected 1500 distinct convolution shapes")
    for row in rows:
        g = int(row["groups"])
        if g <= 0 or int(row["c"]) % g or int(row["k"]) % g:
            raise ValueError(f"conv.csv: invalid groups for {row['id']}")
        for axis in ("h", "w"):
            span = int(row[axis]) + 2 * int(row["p" + axis]) - 1
            span -= int(row["dilation"]) * (int(row["k" + axis]) - 1)
            if span < 0 or span // int(row["s" + axis]) + 1 != int(row["o" + axis]):
                raise ValueError(f"conv.csv: invalid output for {row['id']}")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("conv.csv: duplicate shape id")


def validate_matrix(rows):
    required = {"suite", "group", "id", "op", "stage", "args", "buffers"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"matrix.csv: missing columns {sorted(missing)}")
    if any(row.get("group") != "matrix" for row in rows):
        raise ValueError("matrix.csv: every row must belong to group matrix")
    directions = {
        "mm": {"fwd", "dx", "dw"},
        "bmm": {"fwd", "dx", "dw"},
        "addmm": {"fwd", "dx", "dw", "db"},
    }
    layouts = set()
    by_case = defaultdict(dict)
    for row in rows:
        key = row["op"], row["id"], row["n"]
        stage = row["stage"]
        if row["op"] not in directions or stage in by_case[key]:
            raise ValueError(f"matrix.csv: unknown operation or duplicate stage for {key}")
        if any(row.get(field) for field in ("transpose", "ld_padding", "offset")):
            if (row["op"] == "addmm" or row["transpose"] not in {"NN", "NT", "TN", "TT"}
                    or min(int(row["ld_padding"]), int(row["offset"])) < 0):
                raise ValueError(f"matrix.csv: invalid storage layout for {key}")
            layouts.add((row["op"], row["transpose"]))
        by_case[key][stage] = row
    if len(layouts) != 8:
        raise ValueError("matrix.csv: MM and BMM require all four transpose combinations")
    shapes = defaultdict(set)
    for (op, identifier, outer), stages in by_case.items():
        if set(stages) != directions[op]:
            raise ValueError(f"matrix.csv: stages for {op} {identifier} N={outer} are incomplete")
        forward = stages["fwd"]
        for row in stages.values():
            if any(row[field] != forward[field] for field in ("args", "buffers", "seed")):
                raise ValueError(f"matrix.csv: inconsistent geometry or seed for {op} {identifier} N={outer}")
        left, right = json.loads(forward["buffers"])[:2]
        geometry = tuple(left), tuple(right)
        if geometry in shapes[op]:
            raise ValueError(f"matrix.csv: duplicate input shapes for {op} {identifier} N={outer}")
        shapes[op].add(geometry)
    if {key: len(shapes[key]) for key in directions} != {"mm": 175, "bmm": 175, "addmm": 150}:
        raise ValueError("matrix.csv: expected 175 MM, 175 BMM and 150 AddMM input shapes")


def validate_other(rows):
    required = {"suite", "group", "id", "op", "stage", "args", "buffers"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"other.csv: missing columns {sorted(missing)}")
    network = [row for row in rows if row["suite"] == "network"]
    if len(rows) != 1528 or len({row["id"] for row in network}) != 545:
        raise ValueError("other.csv: expected 1528 cases including 545 network APIs and shapes")
    groups = {row["group"] for row in rows}
    if "pooling" not in groups or "softmax" not in groups:
        raise ValueError("other.csv: pooling and softmax groups are required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    conv, matrix, other = (read_csv(name) for name in ("conv.csv", "matrix.csv", "other.csv"))
    validate_conv(conv)
    validate_matrix(matrix)
    validate_other(other)
    print(f"conv.csv: {len(conv)} shapes")
    print(f"matrix.csv: {len(matrix)} cases")
    print(f"other.csv: {len(other)} cases")


if __name__ == "__main__":
    main()
