#!/usr/bin/env python3
"""Extract scalar outputs from completed OpenFOAM cases."""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESIGN = ROOT / "Results" / "design_points.csv"
DEFAULT_CASES = ROOT / "Results" / "cases"
DEFAULT_OUTPUT = ROOT / "Results" / "surrogate_dataset.csv"

VECTOR_RE = re.compile(r"areaAverage\(outlet\) of U = \(([^)]+)\)")
SCALAR_RE = re.compile(r"areaAverage\(outlet\) of (?P<field>\w+) = (?P<value>[-+0-9.eE]+)")


def latest_time(case_dir: Path) -> str | None:
    if not case_dir.exists():
        return None

    times = []
    for path in case_dir.iterdir():
        if path.is_dir():
            try:
                times.append((float(path.name), path.name))
            except ValueError:
                pass
    if not times:
        return None
    return max(times)[1]


def foam_post(case_dir: Path, func: str, time_name: str) -> str:
    result = subprocess.run(
        ["foamPostProcess", "-func", func, "-time", time_name],
        cwd=case_dir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    return result.stdout


def outlet_average_scalar(case_dir: Path, field: str, time_name: str) -> float:
    output = foam_post(case_dir, f"patchAverage({field},name=outlet{field},patch=outlet)", time_name)
    match = SCALAR_RE.search(output)
    if not match:
        raise RuntimeError(f"Could not parse outlet average for {field} in {case_dir}")
    return float(match.group("value"))


def outlet_average_u_mag(case_dir: Path, time_name: str) -> float:
    output = foam_post(case_dir, "patchAverage(U,name=outletU,patch=outlet)", time_name)
    match = VECTOR_RE.search(output)
    if not match:
        raise RuntimeError(f"Could not parse outlet average U in {case_dir}")
    ux, uy, uz = (float(item) for item in match.group(1).split())
    return math.sqrt(ux * ux + uy * uy + uz * uz)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    with args.design.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    output_rows = []
    for row in rows:
        case_dir = args.cases_dir / row["case_id"]
        time_name = latest_time(case_dir)
        if time_name is None:
            print(f"Skipping {row['case_id']}: no completed result folder")
            continue

        result = dict(row)
        result["result_time"] = time_name
        result["outlet_U_mag_m_s"] = outlet_average_u_mag(case_dir, time_name)
        result["outlet_T_K"] = outlet_average_scalar(case_dir, "T", time_name)
        result["outlet_p_Pa"] = outlet_average_scalar(case_dir, "p", time_name)
        result["outlet_rho_kg_m3"] = outlet_average_scalar(case_dir, "rho", time_name)
        output_rows.append(result)
        print(f"Extracted {row['case_id']} at time {time_name}")

    if not output_rows:
        raise RuntimeError("No completed cases were found to extract.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote dataset to {args.output}")


if __name__ == "__main__":
    main()
