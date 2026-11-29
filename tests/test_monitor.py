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
