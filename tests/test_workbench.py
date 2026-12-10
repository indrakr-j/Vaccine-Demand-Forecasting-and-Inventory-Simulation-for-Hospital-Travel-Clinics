"""Tests for the workbench store and the ML pipeline engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from app.services.workbench.auth import hash_password, verify_password
from app.services.workbench.pipeline import (
    preprocess_fit,
    preprocess_transform,
    predict_from_dataframe,
    run_test_split,
    save_dataset_csv,
    train_model,
    user_performances,
)
from app.utils.errors import DomainError, ValidationError


def _sample_frame(rows: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=rows).astype(float),
            "visits": rng.integers(0, 8, size=rows).astype(float),
            "region": np.random.choice(["north", "south"], size=rows),
            "target": rng.integers(0, 2, size=rows).astype(int),
        }
    )


# ---------------------------------------------------------------------- store


def test_store_user_roundtrip(workbench_store, wb_user_id):
    user = workbench_store.get_user(wb_user_id)
    assert user is not None
    assert user["role"] == "admin"
    assert user["is_active"] == 1
    assert verify_password("Test123456!", user["password_hash"])


def test_store_user_duplicate_email_raises(workbench_store):
    import uuid

    email = f"dup-wb-user-{uuid.uuid4().hex[:8]}@example.com"
    workbench_store.create_user(email, hash_password("Secret123!"))
    with pytest.raises(ValidationError):
        workbench_store.create_user(email, hash_password("Secret123!"))


def test_store_all_users_and_stats(workbench_store):
    stats = workbench_store.stats()
    assert stats["users"] >= 1
    users = workbench_store.all_users()
    assert any("dup-wb-user-" in u["email"] for u in users)


# ------------------------------------------------------------------ pipeline


def test_save_dataset_csv_roundtrip(workbench_store, wb_user_id, sample_csv, tmp_path):
    ds = save_dataset_csv(workbench_store, tmp_path / "uploads", wb_user_id, "demo", sample_csv)
    assert ds["rows_count"] == 120
    assert ds["filename"]
    assert ds["target"] == "target"
    assert Path(ds["path"]).exists()
    assert workbench_store.get_dataset(ds["id"])["name"] == "demo"


def test_save_dataset_csv_validations(workbench_store, wb_user_id, tmp_path):
    with pytest.raises(ValidationError):
        save_dataset_csv(workbench_store, tmp_path / "u", wb_user_id, "x", b"")
    with pytest.raises(ValidationError):
        save_dataset_csv(workbench_store, tmp_path / "u", wb_user_id, "x", b"age,visits\n1,2\n")


def test_preprocess_fit_transform_roundtrip():
    frame = _sample_frame()
    steps = [
        {"type": "impute", "strategy": "mean"},
        {"type": "standardize"},
        {"type": "one_hot", "columns": ["region"]},
    ]
    X, y, artifact = preprocess_fit(frame, "target", steps)
    assert X.shape[0] == len(y)
    assert np.isfinite(X.to_numpy(dtype=float)).all()
    assert "target" not in X.columns
    assert any("region_" in name for name in artifact["feature_names"])
    out = preprocess_transform(frame, steps, artifact)
    assert out.shape == X.shape
    np.testing.assert_allclose(out.to_numpy(dtype=float), X.to_numpy(dtype=float))


def test_preprocess_drop_duplicates_and_drop_columns():
    frame = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [1, 1, 1], "target": [0, 0, 1]})
    X, y, _ = preprocess_fit(frame, "target", [{"type": "drop_duplicates"}])
    assert len(y) == 2
    X2, _, _ = preprocess_fit(frame, "target", [{"type": "drop_columns", "columns": ["b"]}])
    assert "b" not in X2.columns


def test_preprocess_rejects_unknown_step():
    with pytest.raises(DomainError):
        preprocess_fit(_sample_frame(), "target", [{"type": "frobnicate"}])


def test_train_model_completes_and_stores(workbench_store, wb_user_id, sample_csv, tmp_path):
    ds = save_dataset_csv(workbench_store, tmp_path / "uploads", wb_user_id, "train-ds", sample_csv)
    workbench_store.update_dataset(ds["id"], preprocess_json=[{"type": "one_hot"}])
    training = train_model(
        workbench_store, tmp_path / "artifacts", ds["id"], user_id=wb_user_id,
        model_key="random_forest", test_size=0.2, seed=7,
    )
    assert training["status"] == "completed"
    assert 0.0 <= training["accuracy"] <= 1.0
    assert training["total_count"] > 0
    assert len(workbench_store.as_list(training["cm_json"])) > 0
    assert Path(training["artifact_path"]).exists()
    assert training["model_key"] in ("xgboost", "lightgbm", "random_forest")


def test_train_model_requires_two_classes(workbench_store, wb_user_id, tmp_path):
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "target": [0, 0, 0, 0]})
    path = tmp_path / "one-class.csv"
    frame.to_csv(path, index=False)
    ds = workbench_store.create_dataset(
        user_id=wb_user_id, name="one-class", filename=path.name, path=str(path),
        rows_count=4, cols_json=["a", "target"],
    )
    with pytest.raises(DomainError):
        train_model(workbench_store, tmp_path / "artifacts", ds["id"], user_id=wb_user_id)


def test_predict_from_dataframe_records_and_scores(workbench_store, wb_user_id, tmp_path):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.integers(0, 50, 60).astype(float),
                          "target": rng.integers(0, 2, 60).astype(int)})
    path = tmp_path / "pred-ds.csv"
    frame.to_csv(path, index=False)
    ds = workbench_store.create_dataset(
        user_id=wb_user_id, name="pred-ds", filename="pred-ds.csv", path=str(path),
        rows_count=50, cols_json=["a", "target"],
    )
    training = train_model(workbench_store, tmp_path / "artifacts", ds["id"], user_id=wb_user_id, model_key="decision_tree")

    new_frame = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0]})
    record = predict_from_dataframe(workbench_store, training["id"], new_frame)
    assert record["user_id"] == wb_user_id
    predicted = workbench_store.as_list(record["predicted_labels_json"])
    assert len(predicted) == 4
    assert set(predicted) <= {"0", "1"}
    assert any(row["id"] == record["id"] for row in workbench_store.user_predictions(wb_user_id))

    truthy = predict_from_dataframe(workbench_store, training["id"], new_frame, truth=[0, 1, 0, 1])
    assert 0 <= truthy["accuracy"] <= 1.0
    assert truthy["cm_json"] is not None


def test_predict_from_dataframe_rejects_bad_truth(workbench_store, wb_user_id, tmp_path):
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"a": rng.integers(0, 100, 30).astype(float),
                          "target": rng.integers(0, 2, 30).astype(int)})
    path = tmp_path / "pred-ds2.csv"
    frame.to_csv(path, index=False)
    ds = workbench_store.create_dataset(
        user_id=wb_user_id, name="pred-ds2", filename="pred-ds2.csv", path=str(path),
        rows_count=30, cols_json=["a", "target"],
    )
    training = train_model(workbench_store, tmp_path / "artifacts", ds["id"], user_id=wb_user_id, model_key="decision_tree")
    with pytest.raises(ValidationError):
        predict_from_dataframe(workbench_store, training["id"], pd.DataFrame({"a": [1.0, 2.0]}), truth=[0])


def test_run_test_split_updates_metrics(workbench_store, wb_user_id, tmp_path):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"a": rng.integers(0, 100, 80).astype(float),
                          "target": rng.integers(0, 2, 80).astype(int)})
    path = tmp_path / "test-ds.csv"
    frame.to_csv(path, index=False)
    ds = workbench_store.create_dataset(
        user_id=wb_user_id, name="test-ds", filename="test-ds.csv", path=str(path),
        rows_count=80, cols_json=["a", "target"],
    )
    training = train_model(workbench_store, tmp_path / "artifacts", ds["id"], user_id=wb_user_id, model_key="decision_tree")
    result = run_test_split(workbench_store, training["id"], seed=99)
    assert result["seed"] == 99
    assert result["accuracy"] >= 0.0
    updated = workbench_store.get_training(training["id"])
    assert updated["accuracy"] is not None
    assert updated["total_count"] > 0


def test_user_performances_shape(workbench_store, wb_user_id):
    stats = user_performances(workbench_store, wb_user_id)
    assert set(stats) >= {"predictions", "runs", "aggregates"}
    assert "prediction_count" in stats["aggregates"]


def test_multi_algorithm_training_evaluation(workbench_store, wb_user_id, tmp_path):
    """Verify that multiple algorithms can be trained and evaluated."""
    from app.services.workbench.pipeline import MODELS
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "f1": rng.normal(0, 1, 100),
        "f2": rng.normal(1, 2, 100),
        "target": rng.integers(0, 2, 100)
    })
    path = tmp_path / "multi_ds.csv"
    frame.to_csv(path, index=False)
    ds = workbench_store.create_dataset(
        user_id=wb_user_id, name="multi_ds", filename="multi_ds.csv", path=str(path),
        rows_count=100, cols_json=["f1", "f2", "target"],
    )
    for model_key in ("random_forest", "logistic", "decision_tree"):
        t = train_model(workbench_store, tmp_path / "art", ds["id"], wb_user_id, model_key=model_key)
        assert t["accuracy"] >= 0.0
        assert t["cm_json"] is not None
        assert t["report_json"] is not None
        assert t["model_key"] == model_key
