#!/usr/bin/env python3
"""Train and compare small-data surrogate models from CFD scalar outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "surrogate_dataset_50_filtered.csv"
DEFAULT_MODEL = ROOT / "AI_Model" / "nozzle_surrogate_38_good.joblib"
DEFAULT_METRICS = ROOT / "AI_Model" / "metrics_38_good.json"

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]
OUTPUT_COLUMNS = ["outlet_U_mag_m_s", "outlet_T_K", "outlet_p_Pa", "outlet_rho_kg_m3"]


def build_models() -> dict[str, object]:
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            random_state=11,
        ),
        "hist_gradient_boosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.04,
                l2_regularization=0.01,
                random_state=11,
            )
        ),
        "gaussian_process": Pipeline(
            steps=[
                ("scale_x", StandardScaler()),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=GaussianProcessRegressor(
                            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-4),
                            alpha=1e-8,
                            normalize_y=False,
                            n_restarts_optimizer=2,
                            random_state=11,
                        ),
                        transformer=StandardScaler(),
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            steps=[
                ("scale_x", StandardScaler()),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=MLPRegressor(
                            hidden_layer_sizes=(32, 32),
                            activation="relu",
                            solver="adam",
                            max_iter=6000,
                            random_state=11,
                            early_stopping=False,
                        ),
                        transformer=StandardScaler(),
                    ),
                ),
            ]
        ),
    }


def evaluate_model(name: str, model: object, x: pd.DataFrame, y: pd.DataFrame, cv: KFold) -> dict[str, object]:
    prediction = cross_val_predict(model, x, y, cv=cv)
    output_ranges = y.max(axis=0) - y.min(axis=0)
    output_ranges = output_ranges.replace(0, np.nan)

    mae = {
        output: float(mean_absolute_error(y[output], prediction[:, index]))
        for index, output in enumerate(OUTPUT_COLUMNS)
    }
    normalized_mae = {
        output: None if pd.isna(output_ranges[output]) else float(mae[output] / output_ranges[output])
        for output in OUTPUT_COLUMNS
    }
    r2 = {
        output: float(r2_score(y[output], prediction[:, index]))
        for index, output in enumerate(OUTPUT_COLUMNS)
    }
    score = float(np.nanmean([value for value in normalized_mae.values() if value is not None]))

    return {
        "name": name,
        "selection_score_normalized_mae": score,
        "mae": mae,
        "normalized_mae": normalized_mae,
        "r2": r2,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--quality", default="good", help="Quality label to train on, or 'all'.")
    parser.add_argument("--cv", type=int, default=5, help="Number of K-fold splits.")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    missing = [column for column in [*INPUT_COLUMNS, *OUTPUT_COLUMNS] if column not in data.columns]
    if missing:
        raise RuntimeError(f"Dataset is missing columns: {missing}")

    source_rows = len(data)
    if args.quality != "all":
        if "quality" not in data.columns:
            raise RuntimeError("--quality was requested, but the dataset has no quality column.")
        data = data[data["quality"] == args.quality].copy()

    if len(data) < 10:
        raise RuntimeError("Use at least 10 CFD cases before training this surrogate.")

    if args.cv < 2:
        raise RuntimeError("--cv must be at least 2.")
    cv_splits = min(args.cv, len(data))

    x = data[INPUT_COLUMNS]
    y = data[OUTPUT_COLUMNS]
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=11)
    candidates = build_models()
    comparisons = [evaluate_model(name, model, x, y, cv) for name, model in candidates.items()]
    comparisons.sort(key=lambda item: item["selection_score_normalized_mae"])

    best_name = comparisons[0]["name"]
    model = candidates[best_name]
    model.fit(x, y)

    metrics = {
        "source_rows": int(source_rows),
        "rows": int(len(data)),
        "quality_filter": args.quality,
        "cv_splits": int(cv_splits),
        "selected_model": best_name,
        "inputs": INPUT_COLUMNS,
        "outputs": OUTPUT_COLUMNS,
        "model_comparison": comparisons,
        "note": (
            "Small-data surrogate selected by lowest mean normalized MAE across outputs. "
            "Use as an interpolation aid only until more CFD cases are available."
        ),
    }

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    args.metrics.write_text(json.dumps(metrics, indent=2))

    print(f"Rows used: {len(data)} of {source_rows} from {args.data}")
    print(f"Selected model: {best_name}")
    print(f"Wrote model to {args.model}")
    print(f"Wrote metrics to {args.metrics}")


if __name__ == "__main__":
    main()
