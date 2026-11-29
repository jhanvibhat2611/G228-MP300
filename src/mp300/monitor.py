"""Reproducible MP300 monitoring using the registered Hardik model artifacts.

Run python -m src.mp300.monitor from the repository root. This command only
reads the MLflow SQLite registry and model files; it does not retrain or alter
them. It writes the required holdout prediction CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .clean import FEATURE_COLUMNS, TARGET_COLUMN, clean_train


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MODEL_NAME = "mp300_gb_per_day"
NUMERIC_INPUT_COLUMNS = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
]


def _numeric_values(values: pd.Series, label: str) -> np.ndarray:
    result = values.to_numpy(dtype=float)
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain finite numeric values")
    return result


def psi_by_decile(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Calculate PSI using reference-population quantile bins."""
    ref = _numeric_values(reference, "reference")
    cur = _numeric_values(current, "current")
    quantiles = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1))
    if np.unique(quantiles).size != bins + 1:
        raise ValueError(f"Cannot make {bins} distinct reference deciles")

    edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
    ref_binned = pd.cut(ref, bins=edges, include_lowest=True)
    cur_binned = pd.cut(cur, bins=edges, include_lowest=True)
    categories = ref_binned.categories
    ref_counts = (
        pd.Series(ref_binned).value_counts(sort=False)
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )
    cur_counts = (
        pd.Series(cur_binned).value_counts(sort=False)
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )

    smoothing = 0.5
    expected = (ref_counts + smoothing) / (ref_counts.sum() + smoothing * bins)
    observed = (cur_counts + smoothing) / (cur_counts.sum() + smoothing * bins)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def date_split(later: pd.DataFrame, fraction: float = 0.70) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a stable chronological split with record ID as the tie-breaker."""
    required = {"date", "record_id"}
    missing = sorted(required - set(later.columns))
    if missing:
        raise ValueError(f"later.csv is missing split columns: {missing}")

    ordered = later.assign(_source_order=np.arange(len(later))).sort_values(
        ["date", "record_id", "_source_order"], kind="mergesort"
    ).drop(columns="_source_order").reset_index(drop=True)
    boundary = int(len(ordered) * fraction)
    if not 0 < boundary < len(ordered):
        raise ValueError("The chronological split needs rows on both sides")
    return ordered.iloc[:boundary].copy(), ordered.iloc[boundary:].copy()


def registered_model_path(name: str, version: int) -> Path:
    """Resolve a versioned MLflow artifact through the local registry, read-only."""
    if not MLFLOW_DB.is_file():
        raise FileNotFoundError(f"MLflow registry not found: {MLFLOW_DB}")

    database_uri = f"file:{MLFLOW_DB.resolve()}?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as database:
        row = database.execute(
            "SELECT storage_location FROM model_versions WHERE name = ? AND version = ?",
            (name, version),
        ).fetchone()
    if row is None:
        raise ValueError(f"No registered model {name!r} version {version}")

    location = Path(row[0])
    artifact = location if location.is_absolute() else PROJECT_ROOT / location
    model_path = artifact / "model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(f"Registered model artifact is missing: {model_path}")
    return model_path


def champion_version() -> int:
    """Read the registered champion without changing the MLflow database."""
    if not MLFLOW_DB.is_file():
        raise FileNotFoundError(f"MLflow registry not found: {MLFLOW_DB}")
    with sqlite3.connect(f"file:{MLFLOW_DB.resolve()}?mode=ro", uri=True) as database:
        row = database.execute(
            "SELECT version FROM registered_model_aliases WHERE name = ? AND alias = ?",
            (MODEL_NAME, "champion"),
        ).fetchone()
    if row is None:
        raise ValueError("The registered model has no champion alias")
    return int(row[0])


def _load_model(reference: str) -> Any:
    if reference.startswith("models:/"):
        try:
            name, version = reference.removeprefix("models:/").rsplit("/", 1)
            path = registered_model_path(name, int(version))
        except ValueError as error:
            raise ValueError(
                "MLflow references must have the form models:/name/version"
            ) from error
    else:
        supplied = Path(reference)
        path = supplied if supplied.is_absolute() else PROJECT_ROOT / supplied

    if not path.is_file():
        raise FileNotFoundError(f"Model artifact is unavailable: {path}")
    return joblib.load(path)


def _predict(model: Any, rows: pd.DataFrame) -> np.ndarray:
    missing = sorted(set(FEATURE_COLUMNS) - set(rows.columns))
    if missing:
        raise ValueError(f"Prediction data is missing model features: {missing}")
    predictions = np.asarray(model.predict(rows[FEATURE_COLUMNS]), dtype=float).reshape(-1)
    if len(predictions) != len(rows) or not np.isfinite(predictions).all():
        raise ValueError("Model returned invalid predictions")
    return predictions


def _mae(actual: pd.Series, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(_numeric_values(actual, TARGET_COLUMN) - predicted)))


def save_holdout_predictions(model: Any, holdout_path: Path, output_path: Path) -> None:
    holdout = pd.read_csv(holdout_path)
    if len(holdout) != 250:
        raise ValueError(f"Expected 250 holdout rows, found {len(holdout)}")
    if "record_id" not in holdout:
        raise ValueError("holdout_features.csv is missing record_id")

    output = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": _predict(model, holdout),
    })
    if list(output.columns) != ["record_id", "prediction"]:
        raise AssertionError("Prediction columns are in the wrong order")
    if not output["record_id"].reset_index(drop=True).equals(
        holdout["record_id"].reset_index(drop=True)
    ):
        raise AssertionError("Holdout record order changed")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    saved = pd.read_csv(output_path)
    if len(saved) != 250 or list(saved.columns) != ["record_id", "prediction"]:
        raise AssertionError("Saved prediction file failed its shape/header check")
    if not saved["record_id"].equals(holdout["record_id"]):
        raise AssertionError("Saved predictions do not preserve holdout ID order")
    if not np.isfinite(saved["prediction"].to_numpy(dtype=float)).all():
        raise AssertionError("Saved predictions contain a missing or non-finite value")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-model", default=f"models:/{MODEL_NAME}/1")
    parser.add_argument("--v2-model", default=f"models:/{MODEL_NAME}/2")
    parser.add_argument("--champion-model", default="models/model.joblib")
    parser.add_argument(
        "--prediction-output",
        type=Path,
        default=Path("predictions/holdout_predictions.csv"),
    )
    args = parser.parse_args()

    train = clean_train(pd.read_csv(PROJECT_ROOT / "data/raw/train.csv"))
    later = pd.read_csv(PROJECT_ROOT / "data/raw/later.csv")
    psi = {
        feature: psi_by_decile(train[feature], later[feature])
        for feature in NUMERIC_INPUT_COLUMNS
    }
    print("PSI (cleaned train vs later, 10 training deciles):")
    for feature, value in psi.items():
        print(f"  {feature}: {value:.10f}")
    print("Most drifted feature:", max(psi, key=psi.get))

    _, check_rows = date_split(later)
    v1 = _load_model(args.v1_model)
    v2 = _load_model(args.v2_model)
    print("v1 MAE by circle on all later.csv rows:")
    group_scores = {}
    for circle, rows in later.groupby("circle", sort=True):
        group_scores[circle] = _mae(rows[TARGET_COLUMN], _predict(v1, rows))
        print(f"  {circle}: {group_scores[circle]:.6f}")
    mae_v1 = _mae(check_rows[TARGET_COLUMN], _predict(v1, check_rows))
    mae_v2 = _mae(check_rows[TARGET_COLUMN], _predict(v2, check_rows))
    decision = "promote" if mae_v2 <= 0.88 * mae_v1 else "keep"
    print(f"v1 MAE on shared last 30%: {mae_v1:.6f}")
    print(f"v2 MAE on shared last 30%: {mae_v2:.6f}")
    print(f"Promotion decision: {decision}")

    holdout_path = PROJECT_ROOT / "data/raw/holdout_features.csv"
    output_path = args.prediction_output
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    version = champion_version()
    expected_version = 2 if decision == "promote" else 1
    if version != expected_version:
        raise ValueError(f"Champion version {version} disagrees with decision {decision}")
    champion = _load_model(f"models:/{MODEL_NAME}/{version}")
    deployed = _load_model(args.champion_model)
    holdout = pd.read_csv(holdout_path)
    if not np.allclose(_predict(champion, holdout), _predict(deployed, holdout),
                       rtol=1e-10, atol=1e-10):
        raise ValueError("Deployed model predictions disagree with the registered champion")
    print(f"Verified registered champion version {version} and deployed predictions")
    save_holdout_predictions(champion, holdout_path, output_path)
    print(f"Saved 250 holdout predictions to {output_path}")


if __name__ == "__main__":
    main()
