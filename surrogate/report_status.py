#!/usr/bin/env python3
"""Report planned, completed, missing, and failed CFD cases."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESIGN = ROOT / "Results" / "design_points.csv"
DEFAULT_STATUS = ROOT / "Results" / "case_status.csv"
DEFAULT_CASES = ROOT / "Results" / "cases"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def latest_status(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["case_id"]].append(row)
    return {case_id: case_rows[-1] for case_id, case_rows in grouped.items()}


def latest_time(case_dir: Path) -> str:
    times = []
    if not case_dir.exists():
        return "-"
    for path in case_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            times.append((float(path.name), path.name))
        except ValueError:
            pass
    return max(times)[1] if times else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args()

    design_rows = read_csv(args.design)
    status_by_case = latest_status(read_csv(args.status))

    counts = defaultdict(int)
    report_rows = []
    for row in design_rows:
        case_id = row["case_id"]
        status_row = status_by_case.get(case_id)
        status = status_row["status"] if status_row else "not_run"
        if status == "skipped_completed":
            status = "completed"
        counts[status] += 1
        report_rows.append(
            {
                "case_id": case_id,
                "status": status,
                "latest_time": latest_time(args.cases_dir / case_id),
                "mass_flow_kg_s": row["mass_flow_kg_s"],
                "inlet_temperature_K": row["inlet_temperature_K"],
                "outlet_pressure_Pa": row["outlet_pressure_Pa"],
                "message": status_row.get("message", "") if status_row else "",
            }
        )

    print(f"planned: {len(design_rows)}")
    for status in sorted(counts):
        print(f"{status}: {counts[status]}")

    print()
    print("case_id,status,latest_time,mass_flow_kg_s,inlet_temperature_K,outlet_pressure_Pa,message")
    for row in report_rows:
        print(
            ",".join(
                [
                    row["case_id"],
                    row["status"],
                    row["latest_time"],
                    row["mass_flow_kg_s"],
                    row["inlet_temperature_K"],
                    row["outlet_pressure_Pa"],
                    row["message"].replace(",", ";"),
                ]
            )
        )


if __name__ == "__main__":
    main()
