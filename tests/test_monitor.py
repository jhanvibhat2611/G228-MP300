import pandas as pd
import pytest

from src.mp300.monitor import MODEL_NAME, date_split, psi_by_decile, registered_model_path


def test_psi_is_zero_for_matching_populations() -> None:
    values = pd.Series(range(20), dtype=float)
    assert psi_by_decile(values, values) == pytest.approx(0.0)


def test_date_split_uses_record_id_after_date() -> None:
    rows = pd.DataFrame({
        "date": ["2026-08-02"] * 4 + ["2026-08-01"] * 6,
        "record_id": ["R10", "R09", "R08", "R07", "R06", "R05", "R04", "R03", "R02", "R01"],
    })
    first, last = date_split(rows)

    assert len(first) == 7
    assert len(last) == 3
    assert first["record_id"].tolist() == ["R01", "R02", "R03", "R04", "R05", "R06", "R07"]
    assert last["record_id"].tolist() == ["R08", "R09", "R10"]


def test_registered_model_version_one_resolves_without_mlflow() -> None:
    path = registered_model_path(MODEL_NAME, 1)
    assert path.name == "model.pkl"
    assert path.is_file()


def test_psi_captures_values_outside_training_range() -> None:
    reference = pd.Series(range(100), dtype=float)
    shifted = pd.Series(range(1000, 1100), dtype=float)
    assert psi_by_decile(reference, shifted) > 1


def test_champion_alias_is_read_from_registry(tmp_path, monkeypatch) -> None:
    import sqlite3
    from src.mp300 import monitor
    db = tmp_path / "registry.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE registered_model_aliases (name TEXT, alias TEXT, version INTEGER)")
        connection.execute("INSERT INTO registered_model_aliases VALUES (?, ?, ?)",
                           (MODEL_NAME, "champion", 2))
    monkeypatch.setattr(monitor, "MLFLOW_DB", db)
    before = db.read_bytes()
    assert monitor.champion_version() == 2
    assert db.read_bytes() == before


def test_holdout_output_preserves_ids_and_order(tmp_path) -> None:
    import numpy as np
    from src.mp300.clean import FEATURE_COLUMNS
    from src.mp300.monitor import save_holdout_predictions

    class Predictor:
        def predict(self, rows):
            assert rows.columns.tolist() == FEATURE_COLUMNS
            return np.arange(len(rows), dtype=float) / 10

    rows = pd.DataFrame({column: [1] * 250 for column in FEATURE_COLUMNS})
    rows["record_id"] = [f"R{i:05}" for i in range(250, 0, -1)]
    source = tmp_path / "holdout.csv"
    output = tmp_path / "predictions.csv"
    rows.to_csv(source, index=False)
    before = source.read_bytes()
    save_holdout_predictions(Predictor(), source, output)
    result = pd.read_csv(output)
    assert result.columns.tolist() == ["record_id", "prediction"]
    assert result.record_id.tolist() == rows.record_id.tolist()
    assert result.prediction.tolist() == pytest.approx(np.arange(250) / 10)
    assert source.read_bytes() == before
