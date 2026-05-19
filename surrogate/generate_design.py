#!/usr/bin/env python3
"""Generate a simple design-of-experiments table for nozzle CFD runs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPACE = ROOT / "surrogate" / "design_space.json"
DEFAULT_OUTPUT = ROOT / "Results" / "design_points.csv"


def latin_hypercube(n: int, names: list[str], bounds: dict[str, tuple[float, float]], seed: int):
    rng = random.Random(seed)
    columns: dict[str, list[float]] = {}
    for name in names:
        low, high = bounds[name]
        values = []
        for i in range(n):
            fraction = (i + rng.random()) / n
            values.append(low + fraction * (high - low))
        rng.shuffle(values)
        columns[name] = values

    for i in range(n):
        row = {"case_id": f"case_{i + 1:04d}"}
        for name in names:
            row[name] = columns[name][i]
        yield row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=12, help="Number of design points.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--space", type=Path, default=DEFAULT_SPACE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config = json.loads(args.space.read_text())
    names = list(config["inputs"].keys())
    bounds = {
        name: (float(values["min"]), float(values["max"]))
        for name, values in config["inputs"].items()
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", *names])
        writer.writeheader()
        writer.writerows(latin_hypercube(args.n, names, bounds, args.seed))

    print(f"Wrote {args.n} design points to {args.output}")


if __name__ == "__main__":
    main()
