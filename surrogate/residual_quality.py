#!/usr/bin/env python3
"""Create residual quality labels for completed OpenFOAM surrogate cases."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "Results" / "cases"
DEFAULT_DATASET = ROOT / "Results" / "surrogate_dataset.csv"
DEFAULT_REPORT = ROOT / "Results" / "residual_quality.csv"
DEFAULT_FILTERED = ROOT / "Results" / "surrogate_dataset_filtered.csv"

RESIDUAL_RE = re.compile(r"Solving for ([^,]+), Initial residual = ([^,]+), Final residual = ([^,]+)")
CONTINUITY_RE = re.compile(
    r"time step continuity errors : sum local = ([^,]+), global = ([^,]+), cumulative = ([^\n]+)"
)

FIELDS = ["Ux", "Uy", "Uz", "e", "p", "epsilon", "k"]


def parse_log(log_path: Path) -> tuple[dict[str, tuple[float, float]], tuple[float, float, float] | None]:
    latest: dict[str, tuple[float, float]] = {}
    latest_continuity = None
    for line in log_path.read_text(errors="ignore").splitlines():
        residual = RESIDUAL_RE.search(line)
        if residual:
            latest[residual.group(1)] = (float(residual.group(2)), float(residual.group(3)))
        continuity = CONTINUITY_RE.search(line)
        if continuity:
            latest_continuity = tuple(float(value) for value in continuity.groups())
    return latest, latest_continuity


def classify(latest: dict[str, tuple[float, float]], continuity: tuple[float, float, float] | None) -> tuple[str, str]:
    final_residuals = [latest[field][1] for field in FIELDS if field in latest]
    max_final = max(final_residuals) if final_residuals else float("inf")
    local_continuity = abs(continuity[0]) if continuity else float("inf")
    cumulative_continuity = abs(continuity[2]) if continuity else float("inf")

    reasons = []
    if max_final <= 1e-3 and local_continuity <= 0.1 and cumulative_continuity <= 5:
        return "good", "residuals and continuity are within first-pass limits"

    if max_final <= 1e-2 and local_continuity <= 1.0 and cumulative_continuity <= 10:
        if max_final > 1e-3:
            reasons.append(f"max final residual {max_final:.3e} > 1e-3")
        if local_continuity > 0.1:
            reasons.append(f"local continuity {local_continuity:.3e} > 0.1")
        if cumulative_continuity > 5:
            reasons.append(f"cumulative continuity {cumulative_continuity:.3e} > 5")
        return "warning", "; ".join(reasons)

    if max_final > 1e-2:
        reasons.append(f"max final residual {max_final:.3e} > 1e-2")
    if local_continuity > 1.0:
        reasons.append(f"local continuity {local_continuity:.3e} > 1")
    if cumulative_continuity > 10:
        reasons.append(f"cumulative continuity {cumulative_continuity:.3e} > 10")
    return "poor", "; ".join(reasons) or "missing residual or continuity data"


def build_report(cases_dir: Path) -> list[dict[str, str]]:
    rows = []
    for case_dir in sorted(cases_dir.glob("case_*")):
        log_path = case_dir / "log.foamRun"
        if not log_path.exists():
            rows.append({"case_id": case_dir.name, "quality": "missing", "reason": "log.foamRun not found"})
            continue

        latest, continuity = parse_log(log_path)
        quality, reason = classify(latest, continuity)
        row = {
            "case_id": case_dir.name,
            "quality": quality,
            "reason": reason,
            "continuity_local": "" if continuity is None else f"{continuity[0]:.8g}",
            "continuity_global": "" if continuity is None else f"{continuity[1]:.8g}",
            "continuity_cumulative": "" if continuity is None else f"{continuity[2]:.8g}",
        }
        for field in FIELDS:
            initial, final = latest.get(field, ("", ""))
            row[f"{field}_initial_residual"] = "" if initial == "" else f"{initial:.8g}"
            row[f"{field}_final_residual"] = "" if final == "" else f"{final:.8g}"
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise RuntimeError("No rows to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_filtered_dataset(dataset_path: Path, report_rows: list[dict[str, str]], filtered_path: Path) -> None:
    quality_by_case = {row["case_id"]: row["quality"] for row in report_rows}
    reason_by_case = {row["case_id"]: row["reason"] for row in report_rows}
    with dataset_path.open(newline="") as handle:
        dataset_rows = list(csv.DictReader(handle))

    filtered_rows = []
    for row in dataset_rows:
        quality = quality_by_case.get(row["case_id"], "missing")
        if quality == "poor":
            continue
        row["quality"] = quality
        row["quality_reason"] = reason_by_case.get(row["case_id"], "")
        filtered_rows.append(row)

    write_csv(filtered_path, filtered_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--filtered", type=Path, default=DEFAULT_FILTERED)
    args = parser.parse_args()

    report_rows = build_report(args.cases_dir)
    write_csv(args.report, report_rows)
    write_filtered_dataset(args.dataset, report_rows, args.filtered)

    counts: dict[str, int] = {}
    for row in report_rows:
        counts[row["quality"]] = counts.get(row["quality"], 0) + 1
    for quality in sorted(counts):
        print(f"{quality}: {counts[quality]}")
    print(f"Wrote residual report to {args.report}")
    print(f"Wrote filtered dataset to {args.filtered}")


if __name__ == "__main__":
    main()
