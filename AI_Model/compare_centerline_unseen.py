#!/usr/bin/env python3
"""Compare centerline U/p/T surrogate against an unseen CFD centerline sample."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESIGN = ROOT / "Results" / "design_point_unseen_001.csv"
DEFAULT_LINE = ROOT / "Results" / "cases_unseen" / "case_unseen_001" / "postProcessing" / "centerline" / "300" / "line.xy"
DEFAULT_MODEL = ROOT / "AI_Model" / "centerline_UPT_surrogate_38_good.joblib"
DEFAULT_OUTPUT = ROOT / "Results" / "centerline_unseen_001_UPT_comparison.csv"
DEFAULT_SUMMARY = ROOT / "Results" / "centerline_unseen_001_UPT_comparison.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa", "x_m"]
OUTPUT_COLUMNS = ["U_mag_m_s", "p_Pa", "T_K"]


def read_line(path: Path) -> pd.DataFrame:
    data = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        names=["x_m", "U_x_m_s", "U_y_m_s", "U_z_m_s", "cfd_p_Pa", "cfd_T_K"],
        engine="python",
    )
    data["cfd_U_mag_m_s"] = (
        data["U_x_m_s"] ** 2 + data["U_y_m_s"] ** 2 + data["U_z_m_s"] ** 2
    ).map(math.sqrt)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--line", type=Path, default=DEFAULT_LINE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    design = pd.read_csv(args.design).iloc[0]
    line = read_line(args.line)
    for column in ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]:
        line[column] = float(design[column])

    model = joblib.load(args.model)
    prediction = model.predict(line[INPUT_COLUMNS])
    line["surrogate_U_mag_m_s"] = prediction[:, 0]
    line["surrogate_p_Pa"] = prediction[:, 1]
    line["surrogate_T_K"] = prediction[:, 2]

    summary_outputs = {}
    for output in OUTPUT_COLUMNS:
        cfd = line[f"cfd_{output}"]
        surrogate = line[f"surrogate_{output}"]
        error = surrogate - cfd
        abs_error = error.abs()
        pct_error = 100.0 * abs_error / cfd.abs()
        line[f"error_{output}"] = error
        line[f"abs_error_{output}"] = abs_error
        line[f"pct_error_{output}"] = pct_error

        worst_index = int(abs_error.idxmax())
        summary_outputs[output] = {
            "mae": float(abs_error.mean()),
            "max_abs_error": float(abs_error.max()),
            "mean_pct_error": float(pct_error.mean()),
            "max_pct_error": float(pct_error.max()),
            "worst_x_m": float(line.loc[worst_index, "x_m"]),
            "worst_cfd": float(cfd.loc[worst_index]),
            "worst_surrogate": float(surrogate.loc[worst_index]),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    line.to_csv(args.output, index=False)

    summary = {
        "case_id": design["case_id"],
        "model": str(args.model),
        "line": str(args.line),
        "comparison_csv": str(args.output),
        "sample_points": int(len(line)),
        "inputs": {
            "mass_flow_kg_s": float(design["mass_flow_kg_s"]),
            "inlet_temperature_K": float(design["inlet_temperature_K"]),
            "outlet_pressure_Pa": float(design["outlet_pressure_Pa"]),
        },
        "outputs": summary_outputs,
    }
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"Wrote comparison CSV to {args.output}")
    print(f"Wrote summary to {args.summary}")
    for output, values in summary_outputs.items():
        print(
            f"{output}: MAE={values['mae']:.6g}, max_abs={values['max_abs_error']:.6g}, "
            f"mean_pct={values['mean_pct_error']:.6g}%"
        )


if __name__ == "__main__":
    main()
