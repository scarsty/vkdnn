"""Validate the three committed performance-test lists.

This checks list structure and coverage only. Performance measurements are
performed by the corresponding C++ tests and the external CUDA comparison
harness.
"""

import argparse
import csv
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
        raise ValueError(f"conv1000.csv: missing columns {sorted(missing)}")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("conv1000.csv: duplicate shape id")


def validate_matrix(rows):
    required = {"suite", "group", "id", "op", "stage", "args", "buffers"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"matrix.csv: missing columns {sorted(missing)}")
    if any(row.get("group") != "matrix" for row in rows):
        raise ValueError("matrix.csv: every row must belong to group matrix")


def validate_other(rows):
    required = {"suite", "group", "id", "op", "stage", "args", "buffers"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"other.csv: missing columns {sorted(missing)}")
    groups = {row["group"] for row in rows}
    if "pooling" not in groups or "softmax" not in groups:
        raise ValueError("other.csv: pooling and softmax groups are required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    conv, matrix, other = (read_csv(name) for name in ("conv1000.csv", "matrix.csv", "other.csv"))
    validate_conv(conv)
    validate_matrix(matrix)
    validate_other(other)
    print(f"conv1000.csv: {len(conv)} shapes")
    print(f"matrix.csv: {len(matrix)} cases")
    print(f"other.csv: {len(other)} cases")


if __name__ == "__main__":
    main()
