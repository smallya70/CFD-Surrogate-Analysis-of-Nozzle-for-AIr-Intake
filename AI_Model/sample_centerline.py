#!/usr/bin/env python3
"""Sample OpenFOAM U, p, and T along the nozzle centerline."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = ROOT / "Results" / "cases_unseen" / "case_unseen_001"


def numeric_times(case_dir: Path) -> list[str]:
    times = []
    for path in case_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            times.append((float(path.name), path.name))
        except ValueError:
            pass
    return [name for _, name in sorted(times)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--times", default="available", help="Comma-separated times, latest, or available.")
    parser.add_argument("--n-points", type=int, default=121)
    parser.add_argument("--start", default="(-0.07 0 0)")
    parser.add_argument("--end", default="(0.13 0 0)")
    args = parser.parse_args()

    if args.times == "available":
        times = numeric_times(args.case_dir)
    elif args.times == "latest":
        times = numeric_times(args.case_dir)[-1:]
    else:
        times = [item.strip() for item in args.times.split(",") if item.strip()]

    if not times:
        raise RuntimeError(f"No numeric result times found in {args.case_dir}")

    func = (
        f"graphUniform(name=centerline,start={args.start},end={args.end},"
        f"nPoints={args.n_points},fields=(U p T),axis=x)"
    )
    subprocess.run(
        ["foamPostProcess", "-case", str(args.case_dir), "-func", func, "-time", ",".join(times)],
        check=True,
    )
    print(f"Sampled centerline for {args.case_dir} at times: {', '.join(times)}")


if __name__ == "__main__":
    main()
