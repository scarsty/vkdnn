"""Expand the shared convolution shapes into platform-specific benchmark cases."""

import argparse
import csv
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("nvidia", "amd"))
    args = parser.parse_args()
    betas = ("0", "1") if args.platform == "nvidia" else ("0",)
    with Path(__file__).with_name("conv1000.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        writer = csv.DictWriter(sys.stdout, reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        for shape in reader:
            for stage in ("fwd", "dx", "dw"):
                for beta in betas:
                    writer.writerow(dict(shape, stage=stage, beta=beta))


if __name__ == "__main__":
    main()
