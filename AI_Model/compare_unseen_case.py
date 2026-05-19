#!/usr/bin/env python3
"""Compare one unseen CFD result row with the trained surrogate prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFD = ROOT / "Results" / "surrogate_unseen_001_cfd.csv"
DEFAULT_MODEL = ROOT / "AI_Model" / "nozzle_surrogate_38_good.joblib"
DEFAULT_OUTPUT = ROOT / "Results" / "surrogate_unseen_001_comparison.csv"
DEFAULT_SUMMARY = ROOT / "Results" / "surrogate_unseen_001_comparison.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]
OUTPUT_COLUMNS = ["outlet_U_mag_m_s", "outlet_T_K", "outlet_p_Pa", "outlet_rho_kg_m3"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfd", type=Path, default=DEFAULT_CFD)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    cfd = pd.read_csv(args.cfd)
    if len(cfd) != 1:
        raise RuntimeError(f"Expected exactly one CFD row, found {len(cfd)} in {args.cfd}")

    row = cfd.iloc[0]
    model = joblib.load(args.model)
    prediction = model.predict(cfd[INPUT_COLUMNS])[0]

    comparison = {
        "case_id": row["case_id"],
        "mass_flow_kg_s": float(row["mass_flow_kg_s"]),
        "inlet_temperature_K": float(row["inlet_temperature_K"]),
        "outlet_pressure_Pa": float(row["outlet_pressure_Pa"]),
        "result_time": float(row["result_time"]),
    }
    summary_outputs = {}
    for index, output in enumerate(OUTPUT_COLUMNS):
        actual = float(row[output])
        predicted = float(prediction[index])
        error = predicted - actual
        abs_error = abs(error)
        pct_error = 100.0 * abs_error / abs(actual) if abs(actual) > 1e-12 else None
        comparison[f"cfd_{output}"] = actual
        comparison[f"surrogate_{output}"] = predicted
        comparison[f"error_{output}"] = error
        comparison[f"abs_error_{output}"] = abs_error
        comparison[f"pct_error_{output}"] = pct_error
        summary_outputs[output] = {
            "cfd": actual,
            "surrogate": predicted,
            "error": error,
            "abs_error": abs_error,
            "pct_error": pct_error,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([comparison]).to_csv(args.output, index=False)

    summary = {
        "case_id": row["case_id"],
        "model": str(args.model),
        "cfd": str(args.cfd),
        "comparison_csv": str(args.output),
        "inputs": {column: float(row[column]) for column in INPUT_COLUMNS},
        "outputs": summary_outputs,
    }
    args.summary.write_text(json.dumps(summary, indent=2))

    print(f"Wrote comparison CSV to {args.output}")
    print(f"Wrote comparison summary to {args.summary}")
    for output, values in summary_outputs.items():
        print(
            f"{output}: CFD={values['cfd']:.8g}, surrogate={values['surrogate']:.8g}, "
            f"abs_error={values['abs_error']:.8g}, pct_error={values['pct_error']:.6g}%"
        )


if __name__ == "__main__":
    main()
