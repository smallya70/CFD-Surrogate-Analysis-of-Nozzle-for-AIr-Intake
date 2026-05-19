#!/usr/bin/env python3
"""Build a centerline field dataset from sampled OpenFOAM graphUniform output."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "surrogate_dataset_50_filtered.csv"
DEFAULT_CASES = ROOT / "Results" / "cases_50"
DEFAULT_OUTPUT = ROOT / "Results" / "centerline_fields_38_good_multitime.csv"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]


def sample_case(case_dir: Path, time_name: str, n_points: int) -> None:
    func = (
        "graphUniform("
        "name=centerline,"
        "start=(-0.07 0 0),"
        "end=(0.13 0 0),"
        f"nPoints={n_points},"
        "fields=(U p T),"
        "axis=x)"
    )
    subprocess.run(
        ["foamPostProcess", "-case", str(case_dir), "-func", func, "-time", time_name],
        check=True,
    )


def read_line(path: Path) -> pd.DataFrame:
    data = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        names=["x_m", "U_x_m_s", "U_y_m_s", "U_z_m_s", "p_Pa", "T_K"],
        engine="python",
    )
    data["U_mag_m_s"] = (
        data["U_x_m_s"] ** 2 + data["U_y_m_s"] ** 2 + data["U_z_m_s"] ** 2
    ).map(math.sqrt)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quality", default="good", help="Quality label to include, or 'all'.")
    parser.add_argument("--times", default="200,250,300",
                        help="Comma-separated list of time steps to extract (e.g. 200,250,300).")
    parser.add_argument("--n-points", type=int, default=121)
    parser.add_argument("--sample-missing", action="store_true")
    args = parser.parse_args()

    time_steps = [t.strip() for t in args.times.split(",")]

    design = pd.read_csv(args.data)
    if args.quality != "all":
        if "quality" not in design.columns:
            raise RuntimeError("Dataset has no quality column.")
        design = design[design["quality"] == args.quality].copy()

    rows = []
    for _, design_row in design.iterrows():
        case_id = design_row["case_id"]
        case_dir = args.cases_dir / case_id
        for time_name in time_steps:
            line_path = case_dir / "postProcessing" / "centerline" / time_name / "line.xy"
            if not line_path.exists():
                if not args.sample_missing:
                    raise RuntimeError(f"Missing {line_path}; rerun with --sample-missing.")
                sample_case(case_dir, time_name, args.n_points)

            line = read_line(line_path)
            for _, line_row in line.iterrows():
                row = {
                    "case_id": case_id,
                    "result_time": float(time_name),
                    **{column: float(design_row[column]) for column in INPUT_COLUMNS},
                    "x_m": float(line_row["x_m"]),
                    "U_mag_m_s": float(line_row["U_mag_m_s"]),
                    "p_Pa": float(line_row["p_Pa"]),
                    "T_K": float(line_row["T_K"]),
                }
                rows.append(row)
        print(f"Loaded centerline {case_id} at times {time_steps}")

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output)} centerline samples to {args.output}")


if __name__ == "__main__":
    main()
