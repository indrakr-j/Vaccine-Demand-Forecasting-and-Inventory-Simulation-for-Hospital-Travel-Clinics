"""Core ML workflow engine: datasets, preprocessing, train, test, predict, evaluate.

The engine is layered on scikit-learn + pandas + joblib artifacts and is fully
covered by the test-suite.  Every fitted object is stored as a joblib artifact
in ``data/workbench/artifacts`` and every record in the PostgreSQL workbench store.
"""

from __future__ import annotations

from pathlib import Path
import os
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.services.data_service import parse_csv_bytes
from app.services.workbench.store import WorkbenchStore, jsonable, now_iso
from app.utils.errors import DomainError, ValidationError

TARGET_COLUMN = "target"

MODELS: dict[str, tuple[str, Any, dict[str, Any]]] = {
    "logistic": ("Logistic Regression", LogisticRegression, {"random_state": 42, "max_iter": 500}),
    "random_forest": ("Random Forest", RandomForestClassifier, {"n_estimators": 200, "random_state": 42}),
    "gradient_boosting": ("Gradient Boosting", GradientBoostingClassifier, {"random_state": 42, "n_estimators": 100}),
    "decision_tree": ("Decision Tree", DecisionTreeClassifier, {"random_state": 42, "max_depth": 10}),
    "svm": ("Support Vector Machine", SVC, {"random_state": 42, "probability": True}),
}

DEFAULT_MODEL = "random_forest"
DEFAULT_TEST_SIZE = 0.25
DEFAULT_SEED = 42


def get_model_factory(model_key: str) -> tuple[str, Any, dict[str, Any]]:
    """Return ``(label, factory, default_params)`` for a registered model key."""
    try:
        return MODELS[model_key]
    except KeyError:
        raise DomainError(f"Unsupported model '{model_key}'.") from None


def numeric_columns(frame: pd.DataFrame, exclude: Sequence[str] = ()) -> list[str]:
    """Numeric feature columns, excluding the target."""
    skip = set(exclude)
    return [
        column
        for column in frame.columns
        if column != TARGET_COLUMN
        and column not in skip
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def categorical_columns(frame: pd.DataFrame, exclude: Sequence[str] = ()) -> list[str]:
    """Categorical feature columns, excluding the target."""
    skip = set(exclude)
    return [
        column
        for column in frame.columns
        if column != TARGET_COLUMN
        and column not in skip
        and not pd.api.types.is_numeric_dtype(frame[column])
    ]


# ------------------------------------------------------------------ datasets


def read_frame(path: str | Path) -> pd.DataFrame:
    """Read a canonical dataset CSV."""
    if not path or not os.path.exists(path):
        raise DomainError(f"Dataset file is missing from disk: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise DomainError(f"Failed to read dataset file '{path}': {exc}") from exc
    if TARGET_COLUMN not in frame.columns:
        raise DomainError(f"Uploaded CSV must include a '{TARGET_COLUMN}' column.")
    if frame.shape[0] < 15:
        raise DomainError("Datasets must contain at least 15 rows.")
    return frame


def parse_prediction_frame(csv_bytes: bytes) -> pd.DataFrame:
    """Parse user-pasted CSV for the predict screen; target column is optional."""
    if not csv_bytes:
        raise ValidationError("Uploaded file is empty.")
    try:
        frame = pd.read_csv(pd.io.common.BytesIO(csv_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise ValidationError("Uploaded CSV could not be parsed.") from exc
    if frame.shape[0] < 1:
        raise ValidationError("Uploaded CSV contains no data rows.")
    return frame


def save_dataset_csv(
    store: WorkbenchStore,
    upload_dir: Path,
    user_id: int,
    name: str,
    csv_bytes: bytes,
) -> dict[str, Any]:
    """Persist an uploaded CSV and register it in the workbench store."""
    if not csv_bytes or len(csv_bytes) > 10 * 1024 * 1024:
        raise ValidationError("Uploaded file must be between 1 and 10 MB.")
    frame = parse_csv_bytes(csv_bytes)
    if TARGET_COLUMN not in frame.columns:
        raise ValidationError(f"Uploaded CSV must contain a '{TARGET_COLUMN}' column.")
    if len(frame) < 15:
        raise ValidationError("Datasets must contain at least 15 rows.")
    if frame[TARGET_COLUMN].isna().all():
        raise ValidationError("The target column contains no values.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    stamp = Path(now_iso()).name.replace(":", "-")
    safe_name = f"{stamp}_{abs(hash((user_id, name.strip()[:40]))) % 10**6}.csv"
    path = upload_dir / safe_name
    frame.to_csv(path, index=False)

    return store.create_dataset(
        user_id=user_id,
        name=name or safe_name,
        filename=safe_name,
        path=str(path),
        rows_count=len(frame),
        cols_json=[str(col) for col in frame.columns],
        target=TARGET_COLUMN,
    )


def generate_synthetic_dataset(
    store: WorkbenchStore,
    upload_dir: Path,
    user_id: int,
    name: str = "Synthetic Classification Dataset",
    n_rows: int = 400,
    n_classes: int = 3,
) -> dict[str, Any]:
    """Generate a seeded synthetic classification dataset and store it."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_rows,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=n_classes,
        class_sep=2.0,
        random_state=42,
    )
    frame = pd.DataFrame(X, columns=[f"feature_{index}" for index in range(X.shape[1])])
    frame[TARGET_COLUMN] = y
    upload_dir.mkdir(parents=True, exist_ok=True)
    stamp = Path(now_iso()).name.replace(":", "-")
    safe_name = f"{stamp}_{abs(hash((user_id, 'synthetic'))) % 10**6}.csv"
    path = upload_dir / safe_name
    frame.to_csv(path, index=False)
    return store.create_dataset(
        user_id=user_id,
        name=name,
        filename=safe_name,
        path=str(path),
        rows_count=len(frame),
        cols_json=[str(col) for col in frame.columns],
        target=TARGET_COLUMN,
    )


def dataset_preview(dataset: dict[str, Any]) -> dict[str, Any] | None:
    """Return the preview payload for the View Dataset screen."""
    if not dataset or not dataset.get("path"):
        return None
    try:
        frame = read_frame(dataset["path"])
    except Exception:
        return None
    frame = frame.astype(object).where(pd.notna(frame), None)
    return {
        "id": dataset["id"],
        "name": dataset["name"],
        "filename": dataset["filename"],
        "rows": int(dataset["rows_count"]),
        "columns": [str(col) for col in frame.columns],
        "target": TARGET_COLUMN,
        "target_values": sorted(
            str(value) for value in frame[TARGET_COLUMN].dropna().unique()[:50].tolist()
        ),
        "numeric_columns": numeric_columns(frame),
        "categorical_columns": categorical_columns(frame),
        "missing": {
            str(col): int(frame[col].isna().sum()) for col in frame.columns if frame[col].isna().any()
        },
        "sample": jsonable(frame.head(10).to_dict(orient="records")),
        "preprocess_steps": store_preprocess(dataset),
    }


def store_preprocess(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the stored preprocessing step definitions for a dataset."""
    return WorkbenchStore.as_list(dataset["preprocess_json"])


# ----------------------------------------------------------- preprocessing


def _step_map(steps: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for step in steps or []:
        if not isinstance(step, dict) or not step.get("type"):
            raise DomainError("Each preprocessing step needs a 'type' field.")
        normalized.append(step)
    return normalized


def preprocess_fit(
    frame: pd.DataFrame, target: str, steps: Iterable[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Fit every preprocessing step in order; returns processed frames + meta."""
    steps = _step_map(steps)
    data = frame.copy()
    artifact: dict[str, Any] = {"steps": steps, "imputer": None, "scaler": None, "encoder": None}
    numeric_cols = numeric_columns(data)
    categorical_cols = categorical_columns(data)

    for step in steps:
        kind = step["type"]
        if kind == "impute":
            strategy = step.get("strategy", "mean")
            strategy = strategy if strategy in {"mean", "median", "most_frequent", "constant"} else "mean"
            if not numeric_cols:
                raise DomainError("Impute step requires numeric columns.")
            imputer = SimpleImputer(strategy=strategy, fill_value=step.get("fill_value", 0))
            data[numeric_cols] = imputer.fit_transform(data[numeric_cols])
            artifact["imputer"] = imputer
        elif kind == "standardize":
            if numeric_cols:
                scaler = StandardScaler()
                data[numeric_cols] = scaler.fit_transform(data[numeric_cols])
                artifact["scaler"] = scaler
        elif kind == "one_hot":
            encoded_columns = step.get("columns") or categorical_cols
            encoded_columns = [c for c in encoded_columns if c in data.columns and c != target]
            if encoded_columns:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                encoded = encoder.fit_transform(data[encoded_columns])
                encoded_names = list(encoder.get_feature_names_out(encoded_columns))
                data = pd.concat(
                    [
                        data.drop(columns=encoded_columns),
                        pd.DataFrame(encoded, index=data.index, columns=encoded_names),
                    ],
                    axis=1,
                )
                artifact["encoder"] = encoder
                categorical_cols = [c for c in categorical_cols if c not in encoded_columns]
        elif kind == "drop_duplicates":
            data = data.drop_duplicates(subset=data.columns, keep="first")
        elif kind == "drop_columns":
            drop_cols = [c for c in step.get("columns", []) if c in data.columns and c != target]
            if drop_cols:
                data = data.drop(columns=drop_cols)
        else:
            raise DomainError(f"Unsupported preprocessing step '{kind}'.")

    y = data[target]
    X = data.drop(columns=[target])
    if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
        raise DomainError("Add a one-hot (or drop_columns) step to encode non-numeric columns.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise DomainError("Preprocessing left non-finite feature values.")
    if y.isna().any():
        raise DomainError("Target column contains missing values.")
    artifact["numeric_cols"] = numeric_cols
    artifact["categorical_cols"] = categorical_cols
    artifact["feature_names"] = [str(col) for col in X.columns]
    artifact["classes"] = [str(value) for value in sorted(np.unique(y.to_numpy()))]
    return X, y, artifact


def preprocess_transform(
    frame: pd.DataFrame, steps: Iterable[dict[str, Any]], artifact: dict[str, Any]
) -> pd.DataFrame:
    """Apply preprocessing using the fitted state stored in ``artifact``."""
    data = frame.copy()
    target = str(artifact.get("target", TARGET_COLUMN))

    for step in steps:
        kind = step["type"]
        if kind == "impute":
            imputer = artifact.get("imputer")
            cols = [c for c in artifact.get("numeric_cols", []) if c in data.columns]
            if imputer is not None and cols:
                data[cols] = imputer.transform(data[cols])
        elif kind == "standardize":
            scaler = artifact.get("scaler")
            cols = [c for c in artifact.get("numeric_cols", []) if c in data.columns]
            if scaler is not None and cols:
                data[cols] = scaler.transform(data[cols])
        elif kind == "one_hot":
            encoder = artifact.get("encoder")
            encoded_columns = [c for c in step.get("columns") or artifact.get("categorical_cols", [])
                               if c in data.columns and c != target]
            if encoder is not None and encoded_columns:
                encoded = encoder.transform(data[encoded_columns])
                names = list(encoder.get_feature_names_out(encoded_columns))
                data = pd.concat(
                    [
                        data.drop(columns=encoded_columns),
                        pd.DataFrame(encoded, index=data.index, columns=names),
                    ],
                    axis=1,
                )
        elif kind == "drop_duplicates":
            data = data.drop_duplicates(subset=data.columns, keep="first")
        elif kind == "drop_columns":
            drop_cols = [c for c in step.get("columns", []) if c in data.columns and c != target]
            if drop_cols:
                data = data.drop(columns=drop_cols)

    feature_names = artifact.get("feature_names", [])
    matrix = pd.DataFrame(index=data.index, columns=[], dtype=float)
    for name in feature_names:
        if name in data.columns:
            matrix[name] = pd.to_numeric(data[name], errors="coerce")
        else:
            matrix[name] = 0.0
    return matrix.fillna(0.0)


# ------------------------------------------------------------------ training


def train_model(
    store: WorkbenchStore,
    upload_dir: Path,
    dataset_id: int,
    user_id: int,
    model_key: str = DEFAULT_MODEL,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train a model on the dataset and store the training record + artifact."""
    if not 0 < test_size < 1:
        raise ValidationError("'test_size' must be between 0 and 1.", details={"field": "test_size"})
    dataset = store.get_dataset(int(dataset_id))
    if dataset is None:
        raise ValidationError(f"Dataset {dataset_id} was not found.")
    target = str(dataset["target"] or TARGET_COLUMN)

    frame = read_frame(dataset["path"])
    steps = store_preprocess(dataset)
    X, y, artifact = preprocess_fit(frame, target, steps)
    artifact["target"] = target
    if len(np.unique(y.to_numpy())) < 2:
        raise DomainError("Target must contain at least two classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    if len(X_train) == 0 or len(X_test) == 0:
        raise DomainError("Train/test split left an empty side.")

    label, factory, params = get_model_factory(model_key)
    estimator = factory(**params)
    estimator.fit(X_train.to_numpy(), y_train.to_numpy())
    predictions = estimator.predict(X_test.to_numpy())
    accuracy = float(accuracy_score(y_test.to_numpy(), predictions))
    report = classification_report(y_test.to_numpy(), predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test.to_numpy(), predictions).tolist()

    artifact["model"] = estimator
    upload_dir.mkdir(parents=True, exist_ok=True)
    stamp = Path(now_iso()).name.replace(":", "-")
    final_path = upload_dir / f"artifact_{stamp}_{abs(hash((user_id, dataset_id))) % 10**6}.joblib"
    joblib.dump(artifact, final_path)

    training = store.create_training(
        dataset_id=int(dataset_id),
        user_id=int(user_id),
        model_key=model_key,
        model_label=label,
        target=target,
        params_json=jsonable(params),
        status="completed",
        accuracy=accuracy,
        report_json=jsonable(report),
        cm_json=jsonable(cm),
        artifact_path=str(final_path),
        accuracy_count=int((predictions == y_test.to_numpy()).sum()),
        total_count=int(y_test.shape[0]),
        test_size=test_size,
        split_seed=seed,
    )
    training["dataset_name"] = dataset["name"]
    training["user_email"] = (store.get_user(user_id) or {}).get("email", "")
    training["classes"] = artifact["classes"]
    return training


def _load_artifact(training: dict[str, Any]) -> dict[str, Any]:
    path = training.get("artifact_path")
    if not path or not Path(path).exists():
        raise DomainError("The model artifact for this run is missing.")
    return joblib.load(path)


def _enforce_features(artifact: dict[str, Any], matrix: pd.DataFrame) -> pd.DataFrame:
    """Align matrix columns to the training feature order."""
    out = pd.DataFrame(index=matrix.index, columns=[], dtype=float)
    for name in artifact["feature_names"]:
        if name in matrix.columns:
            out[name] = matrix[name]
        else:
            out[name] = 0.0
    return out.fillna(0.0)


def predict_from_dataframe(
    store: WorkbenchStore,
    training_id: int,
    frame: pd.DataFrame,
    truth: Sequence[Any] | None = None,
    user_id: int | None = None,
) -> dict[str, Any]:
    """Predict on ``frame`` and record the prediction in the workbench store."""
    training = store.get_training(int(training_id))
    if training is None:
        raise ValidationError(f"Training run {training_id} was not found.")
    artifact = _load_artifact(training)
    if artifact.get("target") is None:
        artifact["target"] = str(training["target"])

    frame = frame.copy()
    n_rows = len(frame)
    if artifact.get("target") and artifact["target"] in frame.columns:
        frame = frame.drop(columns=[artifact["target"]])
    matrix = preprocess_transform(frame, artifact["steps"], artifact)
    matrix = _enforce_features(artifact, matrix)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise DomainError("Prediction input has non-finite values.")

    estimator: Any = artifact["model"]
    predicted_labels = [str(value) for value in estimator.predict(matrix.to_numpy()).tolist()]
    scores = None
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(matrix.to_numpy())
    confidence = [float(max(row)) for row in scores] if scores is not None else None

    truth_values: list[str] | None = None
    cm_payload: list[list[Any]] | None = None
    accuracy: float | None = None
    if truth is not None:
        truth_values = [str(value) for value in truth]
        if len(truth_values) != n_rows:
            raise ValidationError("Truth labels must match the number of input rows.")
        known_labels = artifact["classes"]
        both_known = [
            (t, p)
            for t, p in zip(truth_values, predicted_labels)
            if str(t) in known_labels
        ]
        if not both_known:
            raise DomainError("Truth labels do not match the model classes.")
        truth_aligned = [t for t, p in both_known]
        pred_aligned = [p for t, p in both_known]
        accuracy = float(accuracy_score(truth_aligned, pred_aligned))
        cm_payload = jsonable(
            confusion_matrix(truth_aligned, pred_aligned, labels=known_labels).tolist()
        )

    target_user_id = int(user_id) if user_id is not None else int(training["user_id"])
    record = store.create_prediction(
        user_id=target_user_id,
        training_id=int(training_id),
        input_json=jsonable(frame.head(50).to_dict(orient="records")),
        truth_json=truth_values,
        predicted_labels_json=predicted_labels,
        confidence_json=confidence,
        scores_json=jsonable(scores.tolist() if scores is not None else None),
        accuracy=accuracy,
        cm_json=cm_payload,
    )
    record["model_key"] = training["model_key"]
    record["model_label"] = training["model_label"]
    record["model_target"] = training["target"]
    record["classes"] = artifact["classes"]
    record["n_rows"] = len(frame)
    return record


def prediction_summary(prediction: dict[str, Any]) -> dict[str, Any]:
    """Enrich a stored prediction row with display-ready fields."""
    row = dict(prediction)
    labels = WorkbenchStore.as_list(prediction["predicted_labels_json"])
    counts: dict[str, int] = {}
    for label in labels:
        key = str(label)
        counts[key] = counts.get(key, 0) + 1
    row["label_counts"] = dict(sorted(counts.items()))
    row["first_labels"] = labels[:10]
    return row


def user_performances(store: WorkbenchStore, user_id: int) -> dict[str, Any]:
    """Aggregate performance data for the user-facing performance view."""
    predictions = store.user_predictions(user_id)
    runs = store.user_trainings(user_id)
    accuracies = [row["accuracy"] for row in predictions if row["accuracy"] is not None]
    run_accuracies = [row["accuracy"] for row in runs if row["accuracy"] is not None]
    return {
        "predictions": [prediction_summary(row) for row in predictions[:50]],
        "runs": [
            {
                "id": row["id"],
                "model_label": row["model_label"],
                "model_key": row["model_key"],
                "target": row["target"],
                "accuracy": row["accuracy"],
                "total_count": row["total_count"],
                "trained_at": row["trained_at"],
            }
            for row in runs[:50]
        ],
        "aggregates": {
            "prediction_accuracy": float(np.mean(accuracies)) if accuracies else None,
            "prediction_count": len(predictions),
            "run_accuracy": float(np.mean(run_accuracies)) if run_accuracies else None,
            "run_count": len(runs),
        },
    }


def run_test_split(
    store: WorkbenchStore,
    training_id: int,
    seed: int = 123,
) -> dict[str, Any]:
    """Evaluate a stored training artifact on a fresh held-out split (Testing view)."""
    training = store.get_training(int(training_id))
    if training is None:
        raise ValidationError(f"Training run {training_id} was not found.")
    artifact = _load_artifact(training)
    dataset = store.get_dataset(training["dataset_id"])
    if dataset is None:
        raise DomainError("The dataset for this training run is missing.")
    frame = read_frame(dataset["path"])
    target = str(training["target"])

    X, y, _ = preprocess_fit(frame, target, artifact["steps"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=training["test_size"], random_state=seed, stratify=y
    )
    predictions = artifact["model"].predict(X_test.to_numpy())
    accuracy = float(accuracy_score(y_test.to_numpy(), predictions))
    report = classification_report(y_test.to_numpy(), predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test.to_numpy(), predictions).tolist()
    store.update_training_metrics(
        training_id=training["id"],
        accuracy=accuracy,
        report_json=report,
        cm_json=cm,
        accuracy_count=int((predictions == y_test.to_numpy()).sum()),
        total_count=int(y_test.shape[0]),
    )
    return {
        "training": store.get_training(training["id"]),
        "seed": seed,
        "accuracy": accuracy,
        "report": jsonable(report),
        "cm": jsonable(cm),
        "true_values": jsonable(y_test.to_numpy().tolist()),
        "predicted_values": jsonable(predictions.tolist()),
    }
