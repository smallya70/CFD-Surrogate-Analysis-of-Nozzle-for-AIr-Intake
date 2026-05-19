#!/usr/bin/env python3
"""Train a centerline velocity/pressure/temperature distribution surrogate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "centerline_fields_38_good_multitime.csv"
DEFAULT_MODEL = ROOT / "AI_Model" / "centerline_UPT_surrogate_multitime.joblib"
DEFAULT_METRICS = ROOT / "AI_Model" / "centerline_UPT_metrics_multitime.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa", "result_time", "x_m"]
OUTPUT_COLUMNS = ["U_mag_m_s", "p_Pa", "T_K"]


def build_models() -> dict[str, object]:
    return {
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=11,
            n_jobs=-1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=11,
            n_jobs=-1,
        ),
        "mlp": Pipeline(
            steps=[
                ("scale_x", StandardScaler()),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=MLPRegressor(
                            hidden_layer_sizes=(64, 64),
                            activation="relu",
                            max_iter=5000,
                            random_state=11,
                            early_stopping=True,
                        ),
                        transformer=StandardScaler(),
                    ),
                ),
            ]
        ),
    }


def evaluate(name: str, model: object, x: pd.DataFrame, y: pd.DataFrame, groups: pd.Series, cv: GroupKFold) -> dict:
    prediction = cross_val_predict(model, x, y, cv=cv, groups=groups)
    ranges = y.max(axis=0) - y.min(axis=0)
    mae = {
        output: float(mean_absolute_error(y[output], prediction[:, index]))
        for index, output in enumerate(OUTPUT_COLUMNS)
    }
    normalized_mae = {
        output: float(mae[output] / ranges[output])
        for output in OUTPUT_COLUMNS
    }
    r2 = {
        output: float(r2_score(y[output], prediction[:, index]))
        for index, output in enumerate(OUTPUT_COLUMNS)
    }
    return {
        "name": name,
        "selection_score_normalized_mae": float(np.mean(list(normalized_mae.values()))),
        "mae": mae,
        "normalized_mae": normalized_mae,
        "r2": r2,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    missing = [column for column in ["case_id", *INPUT_COLUMNS, *OUTPUT_COLUMNS] if column not in data.columns]
    if missing:
        raise RuntimeError(f"Dataset is missing columns: {missing}")

    case_count = data["case_id"].nunique()
    if case_count < 5:
        raise RuntimeError("Use at least five CFD cases for grouped validation.")

    x = data[INPUT_COLUMNS]
    y = data[OUTPUT_COLUMNS]
    groups = data["case_id"]
    cv_splits = min(args.cv, case_count)
    cv = GroupKFold(n_splits=cv_splits)

    candidates = build_models()
    comparisons = [evaluate(name, model, x, y, groups, cv) for name, model in candidates.items()]
    comparisons.sort(key=lambda row: row["selection_score_normalized_mae"])

    selected_name = comparisons[0]["name"]
    selected_model = candidates[selected_name]
    selected_model.fit(x, y)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, args.model)

    metrics = {
        "rows": int(len(data)),
        "cases": int(case_count),
        "cv_splits": int(cv_splits),
        "validation": "GroupKFold by case_id",
        "selected_model": selected_name,
        "inputs": INPUT_COLUMNS,
        "outputs": OUTPUT_COLUMNS,
        "model_comparison": comparisons,
        "note": "Centerline-only U/p/T distribution surrogate at final CFD frame. Not a full 2D/3D field model.",
    }
    args.metrics.write_text(json.dumps(metrics, indent=2))
    print(f"Selected model: {selected_name}")
    print(f"Wrote model to {args.model}")
    print(f"Wrote metrics to {args.metrics}")


if __name__ == "__main__":
    main()
