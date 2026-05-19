#!/usr/bin/env python3
"""Create and run OpenFOAM cases for surrogate data generation."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_CASE = ROOT / "OpenFOAM" / "NozzleCase"
DEFAULT_DESIGN = ROOT / "Results" / "design_points.csv"
DEFAULT_CASES = ROOT / "Results" / "cases"
DEFAULT_STATUS = ROOT / "Results" / "case_status.csv"


NUMERIC_TIME = re.compile(r"^\d+(\.\d+)?$")


def ignore_case_items(_dir: str, names: list[str]) -> set[str]:
    ignored = {"postProcessing", "processor0"}
    ignored.update(name for name in names if name.startswith("log."))
    ignored.update(name for name in names if name != "0" and NUMERIC_TIME.match(name))
    return ignored


def replace_assignment(path: Path, keyword: str, value: str) -> None:
    text = path.read_text()
    pattern = re.compile(rf"^({re.escape(keyword)}\s+).+?;", re.MULTILINE)
    text, count = pattern.subn(rf"\g<1>{value};", text, count=1)
    if count != 1:
        raise RuntimeError(f"Could not replace {keyword} in {path}")
    path.write_text(text)


def prepare_case(row: dict[str, str], cases_dir: Path) -> Path:
    case_id = row["case_id"]
    case_dir = cases_dir / case_id
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(TEMPLATE_CASE, case_dir, ignore=ignore_case_items)

    mass_flow = float(row["mass_flow_kg_s"])
    inlet_temperature = float(row["inlet_temperature_K"])
    outlet_pressure = float(row["outlet_pressure_Pa"])

    replace_assignment(case_dir / "0" / "U", "massFlowInlet", f"{mass_flow:.8g}")
    replace_assignment(case_dir / "0" / "T", "Tinlet", f"{inlet_temperature:.8g}")
    replace_assignment(case_dir / "0" / "p", "pOut", f"{outlet_pressure:.8g}")

    return case_dir


def latest_time(case_dir: Path) -> float | None:
    times = []
    for path in case_dir.iterdir():
        if not path.is_dir():
            continue
        try:
            times.append(float(path.name))
        except ValueError:
            pass
    return max(times) if times else None


def case_completed(case_dir: Path, target_time: float) -> bool:
    latest = latest_time(case_dir)
    return latest is not None and latest >= target_time


def run_case(case_dir: Path) -> None:
    with (case_dir / "log.checkMesh").open("w") as check_log:
        subprocess.run(["checkMesh"], cwd=case_dir, stdout=check_log, stderr=subprocess.STDOUT, check=True)
    with (case_dir / "log.foamRun").open("w") as run_log:
        subprocess.run(["foamRun", "-solver", "fluid"], cwd=case_dir, stdout=run_log, stderr=subprocess.STDOUT, check=True)


def read_end_time(template_case: Path) -> float:
    text = (template_case / "system" / "controlDict").read_text()
    match = re.search(r"^endTime\s+([-+0-9.eE]+)\s*;", text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"Could not read endTime from {template_case / 'system' / 'controlDict'}")
    return float(match.group(1))


def append_status(status_path: Path, row: dict[str, str], status: str, seconds: float, message: str = "") -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    exists = status_path.exists()
    fields = [
        "case_id",
        "mass_flow_kg_s",
        "inlet_temperature_K",
        "outlet_pressure_Pa",
        "status",
        "seconds",
        "message",
    ]
    with status_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "case_id": row["case_id"],
                "mass_flow_kg_s": row["mass_flow_kg_s"],
                "inlet_temperature_K": row["inlet_temperature_K"],
                "outlet_pressure_Pa": row["outlet_pressure_Pa"],
                "status": status,
                "seconds": f"{seconds:.2f}",
                "message": message[:300],
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N rows.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite and rerun existing cases.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue batch if a case fails.")
    args = parser.parse_args()

    args.cases_dir.mkdir(parents=True, exist_ok=True)
    target_time = read_end_time(TEMPLATE_CASE)
    with args.design.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]

    for row in rows:
        case_dir = args.cases_dir / row["case_id"]
        if args.force or not case_dir.exists():
            case_dir = prepare_case(row, args.cases_dir)
            print(f"Prepared {case_dir}")
        else:
            print(f"Using existing {case_dir}")

        if not args.prepare_only:
            if not args.force and case_completed(case_dir, target_time):
                print(f"Skipping completed {row['case_id']}")
                append_status(args.status, row, "skipped_completed", 0)
                continue

            print(f"Running {row['case_id']}")
            started = time.monotonic()
            try:
                run_case(case_dir)
            except subprocess.CalledProcessError as exc:
                seconds = time.monotonic() - started
                append_status(args.status, row, "failed", seconds, str(exc))
                print(f"Failed {row['case_id']}: {exc}")
                if not args.continue_on_error:
                    raise
            else:
                seconds = time.monotonic() - started
                append_status(args.status, row, "completed", seconds)
                print(f"Completed {row['case_id']} in {seconds:.1f}s")


if __name__ == "__main__":
    main()
