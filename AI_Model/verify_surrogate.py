#!/usr/bin/env python3
"""Verify a trained nozzle surrogate against CFD dataset rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "surrogate_dataset_50_filtered.csv"
DEFAULT_MODEL = ROOT / "AI_Model" / "nozzle_surrogate_38_good.joblib"
DEFAULT_OUTPUT = ROOT / "Results" / "surrogate_verification_38_good.csv"
DEFAULT_SUMMARY = ROOT / "Results" / "surrogate_verification_38_good_summary.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]
OUTPUT_COLUMNS = ["outlet_U_mag_m_s", "outlet_T_K", "outlet_p_Pa", "outlet_rho_kg_m3"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--quality", default="good", help="Quality label to verify, or 'all'.")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    missing = [column for column in ["case_id", *INPUT_COLUMNS, *OUTPUT_COLUMNS] if column not in data.columns]
    if missing:
        raise RuntimeError(f"Dataset is missing columns: {missing}")

    source_rows = len(data)
    if args.quality != "all":
        if "quality" not in data.columns:
            raise RuntimeError("--quality was requested, but the dataset has no quality column.")
        data = data[data["quality"] == args.quality].copy()

    if data.empty:
        raise RuntimeError("No rows were selected for verification.")

    model = joblib.load(args.model)
    predictions = model.predict(data[INPUT_COLUMNS])

    verification = data[["case_id", *INPUT_COLUMNS]].copy()
    summary_outputs = {}
    for index, output in enumerate(OUTPUT_COLUMNS):
        actual = data[output].to_numpy(dtype=float)
        predicted = predictions[:, index]
        error = predicted - actual
        abs_error = np.abs(error)
        denominator = np.where(np.abs(actual) > 1e-12, np.abs(actual), np.nan)
        pct_error = 100.0 * abs_error / denominator

        verification[f"actual_{output}"] = actual
        verification[f"predicted_{output}"] = predicted
        verification[f"error_{output}"] = error
        verification[f"abs_error_{output}"] = abs_error
        verification[f"pct_error_{output}"] = pct_error

        worst_position = int(np.nanargmax(abs_error))
        summary_outputs[output] = {
            "mae": float(np.nanmean(abs_error)),
            "max_abs_error": float(abs_error[worst_position]),
            "mean_pct_error": float(np.nanmean(pct_error)),
            "max_pct_error": float(pct_error[worst_position]),
            "worst_case_id": str(data.iloc[worst_position]["case_id"]),
            "worst_actual": float(actual[worst_position]),
            "worst_predicted": float(predicted[worst_position]),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    verification.to_csv(args.output, index=False)

    summary = {
        "model": str(args.model),
        "data": str(args.data),
        "source_rows": int(source_rows),
        "verified_rows": int(len(data)),
        "quality_filter": args.quality,
        "outputs": summary_outputs,
        "note": (
            "This verifies the saved model against selected CFD rows. "
            "For generalization, use the cross-validation metrics file."
        ),
    }
    args.summary.write_text(json.dumps(summary, indent=2))

    print(f"Verified rows: {len(data)} of {source_rows}")
    print(f"Wrote row-by-row verification to {args.output}")
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
