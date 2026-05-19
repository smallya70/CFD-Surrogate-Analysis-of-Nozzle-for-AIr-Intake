#!/usr/bin/env python3
"""Predict nozzle CFD scalar outputs with the trained surrogate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "surrogate_dataset_50_filtered.csv"
DEFAULT_MODEL = ROOT / "AI_Model" / "nozzle_surrogate_38_good.joblib"
DEFAULT_BOUNDS = ROOT / "AI_Model" / "input_bounds_38_good.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]
OUTPUT_COLUMNS = ["outlet_U_mag_m_s", "outlet_T_K", "outlet_p_Pa", "outlet_rho_kg_m3"]


def build_bounds(data_path: Path, bounds_path: Path, quality: str) -> dict[str, dict[str, float]]:
    data = pd.read_csv(data_path)
    if quality != "all":
        if "quality" not in data.columns:
            raise RuntimeError("Dataset has no quality column for bounds filtering.")
        data = data[data["quality"] == quality].copy()

    if data.empty:
        raise RuntimeError("No rows available to build input bounds.")

    bounds = {
        column: {
            "min": float(data[column].min()),
            "max": float(data[column].max()),
        }
        for column in INPUT_COLUMNS
    }
    payload = {
        "data": str(data_path),
        "quality_filter": quality,
        "rows": int(len(data)),
        "bounds": bounds,
    }
    bounds_path.parent.mkdir(parents=True, exist_ok=True)
    bounds_path.write_text(json.dumps(payload, indent=2))
    return bounds


def load_bounds(bounds_path: Path, data_path: Path, quality: str) -> dict[str, dict[str, float]]:
    if bounds_path.exists():
        return json.loads(bounds_path.read_text())["bounds"]
    return build_bounds(data_path, bounds_path, quality)


def check_bounds(values: dict[str, float], bounds: dict[str, dict[str, float]]) -> list[str]:
    warnings = []
    for column, value in values.items():
        lower = bounds[column]["min"]
        upper = bounds[column]["max"]
        if value < lower or value > upper:
            warnings.append(f"{column}={value:g} is outside trained range [{lower:g}, {upper:g}]")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mass-flow", type=float, required=True, help="Inlet mass flow in kg/s.")
    parser.add_argument("--inlet-temperature", type=float, required=True, help="Inlet temperature in K.")
    parser.add_argument("--outlet-pressure", type=float, required=True, help="Outlet pressure in Pa.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--bounds", type=Path, default=DEFAULT_BOUNDS)
    parser.add_argument("--quality", default="good", help="Quality label used to build bounds, or 'all'.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--allow-out-of-range", action="store_true", help="Predict even if inputs are outside bounds.")
    args = parser.parse_args()

    inputs = {
        "mass_flow_kg_s": args.mass_flow,
        "inlet_temperature_K": args.inlet_temperature,
        "outlet_pressure_Pa": args.outlet_pressure,
    }
    bounds = load_bounds(args.bounds, args.data, args.quality)
    warnings = check_bounds(inputs, bounds)
    if warnings and not args.allow_out_of_range:
        raise RuntimeError("Input is outside the surrogate training range: " + "; ".join(warnings))

    model = joblib.load(args.model)
    frame = pd.DataFrame([inputs], columns=INPUT_COLUMNS)
    prediction = model.predict(frame)[0]
    outputs = {column: float(prediction[index]) for index, column in enumerate(OUTPUT_COLUMNS)}

    payload = {
        "inputs": inputs,
        "outputs": outputs,
        "bounds_warnings": warnings,
        "model": str(args.model),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print("Inputs")
    for key, value in inputs.items():
        print(f"  {key}: {value:g}")
    if warnings:
        print("Bounds warnings")
        for warning in warnings:
            print(f"  {warning}")
    print("Predicted outputs")
    for key, value in outputs.items():
        print(f"  {key}: {value:.8g}")


if __name__ == "__main__":
    main()
