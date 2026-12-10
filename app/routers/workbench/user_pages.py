"""User-facing workbench controllers (FastAPI)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.extensions import rate_limit
from app.routers.workbench import wb_store
from app.routers.workbench.auth_pages import require_role
from app.services.workbench import pipeline
from app.services.workbench.auth import flash, require_csrf
from app.services.workbench.pipeline import (
    parse_prediction_frame,
    predict_from_dataframe,
    user_performances,
)
from app.templating import render_template
from app.utils.errors import ValidationError

router = APIRouter(prefix="/user")


def _opt_int(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _my_trainings(request: Request) -> list[dict[str, Any]]:
    return [t for t in wb_store(request).all_trainings(limit=30)]


def _email_of(request: Request, user_id: int) -> str:
    user = wb_store(request).get_user(user_id)
    return user["email"] if user else ""


# ------------------------------------------------------------------ home


@router.get("/")
async def user_home(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """User HomePage: user's own datasets, models and recent activity."""
    wb = wb_store(request)
    user_id = int(user["id"])
    datasets = wb.user_datasets(user_id, limit=10)
    trainings = wb.user_trainings(user_id, limit=10)
    predictions = wb.user_predictions(user_id, limit=5)
    events = wb.audit_for_user(user_id, limit=15)
    email = _email_of(request, user_id)
    for row in events:
        row["user_email"] = email
    return render_template(
        request,
        "workbench/user/home.html",
        datasets=datasets,
        trainings=trainings,
        predictions=predictions,
        events=events,
        active="home",
    )


# ---------------------------------------------------------------- predict


@router.get("/predict")
async def user_predict(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """Test Or Predict the data: run inference through a trained model."""
    wb = wb_store(request)
    user_id = int(user["id"])
    return render_template(
        request,
        "workbench/user/predict.html",
        trainings=_my_trainings(request),
        datasets=wb.user_datasets(user_id, limit=10),
        active="predict",
    )


@router.post("/predict", dependencies=[Depends(rate_limit("10 per minute"))])
async def user_predict_post(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """Store predicted results for a pasted CSV or uploaded text."""
    form = await request.form()
    wb = wb_store(request)
    user_id = int(user["id"])
    training_id = _opt_int(form.get("training_id"))
    if training_id is None:
        raise ValidationError("Select a trained model.", details={"field": "training_id"})
    training = wb.get_training(training_id)
    if training is None:
        raise HTTPException(status_code=404, detail="Training run not found.")
    require_csrf(request, str(form.get("csrf_token") or ""))

    mode = str(form.get("mode") or "csv")
    if mode == "csv":
        file = form.get("csv") or form.get("file")
        filename = getattr(file, "filename", None) if file is not None else None
        if file is None or not filename:
            flash(request, "Attach the CSV you want to predict on.", "error")
            return RedirectResponse(url="/user/predict", status_code=302)
        csv_bytes = await file.read()
    else:
        pasted = str(form.get("pasted_csv") or "").strip()
        if not pasted:
            flash(request, "Paste the CSV text you want to predict on.", "error")
            return RedirectResponse(url="/user/predict", status_code=302)
        csv_bytes = pasted.encode("utf-8")

    try:
        frame = parse_prediction_frame(csv_bytes)
    except ValidationError as exc:
        flash(request, exc.message, "error")
        return RedirectResponse(url="/user/predict", status_code=302)

    truth_text = str(form.get("truth") or "").strip()
    truth = [v for v in truth_text.splitlines() if v.strip()] if truth_text else None

    try:
        record = predict_from_dataframe(wb, training_id, frame, truth=truth, user_id=user_id)
    except (ValidationError, ValueError) as exc:
        flash(request, getattr(exc, "message", str(exc)), "error")
        return RedirectResponse(url="/user/predict", status_code=302)

    pred_len = len(wb.as_list(record["predicted_labels_json"]))
    wb.audit(
        user_id,
        "predict",
        record["id"],
        f"predict ({pred_len} rows)",
        f"training {training_id}",
    )
    if record["accuracy"] is not None:
        flash(request, f"Predicted {pred_len} rows. Accuracy {record['accuracy'] * 100:.1f}%.", "ok")
    else:
        flash(request, f"Predicted {pred_len} rows on '{training['model_label']}'.", "ok")
    return RedirectResponse(url=f"/user/results?id={record['id']}", status_code=302)


# ------------------------------------------------------------------- results


@router.get("/results")
async def user_results(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """View Results: user's stored prediction records."""
    wb = wb_store(request)
    user_id = int(user["id"])
    raw_predictions = wb.user_predictions(user_id, limit=50)
    trainings = {t["id"]: t for t in wb.all_trainings(limit=20)}
    predictions = []
    for row in raw_predictions:
        p = pipeline.prediction_summary(row)
        training = trainings.get(p["training_id"]) if p["training_id"] else None
        p["model_label"] = training["model_label"] if training else "—"
        p["model_target"] = training["target"] if training else "—"
        p["labels"] = wb.as_list(p.get("predicted_labels_json"))[:8]
        input_data = wb.as_list(p.get("input_json"))
        p["input_json"] = input_data
        p["n_rows"] = len(input_data)
        p["truth_json"] = wb.as_list(p.get("truth_json"))
        predictions.append(p)
    detail_id = _opt_int(request.query_params.get("id"))
    detail = next((r for r in predictions if r["id"] == detail_id), None) if detail_id else None
    return render_template(
        request,
        "workbench/user/results.html",
        predictions=predictions,
        detail=detail,
        trainings=wb.all_trainings(limit=20),
        active="results",
    )


# --------------------------------------------------------- performance results


@router.get("/performances")
@router.get("/performance")
async def user_performances_page(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """View Performances Results: aggregated accuracy + confusion matrices."""
    wb = wb_store(request)
    user_id = int(user["id"])
    data = user_performances(wb, user_id)
    trainings = wb.all_trainings(limit=20)
    cm_map: dict[str, Any] = {}
    for row in data["predictions"]:
        cm = wb.as_list(row.get("cm_json"))
        if cm:
            cm_map[str(row["id"])] = cm
    return render_template(
        request,
        "workbench/user/performances.html",
        data=data,
        trainings=trainings,
        cm_map=cm_map,
        active="performances",
    )


# -------------------------------------------------------------------- graphs


@router.get("/graphs")
async def user_graphs(
    request: Request,
    user: dict[str, Any] = Depends(require_role("user")),
):
    """View Graphs: confusion matrices + accuracy graphs of user activity."""
    wb = wb_store(request)
    user_id = int(user["id"])
    data = user_performances(wb, user_id)
    runs = [row for row in data["runs"] if row["accuracy"] is not None]

    class_labels: set[str] = set()
    per_row_cm: list[dict[str, Any]] = []
    for row in data["predictions"]:
        truth = [str(t) for t in wb.as_list(row.get("truth_json"))]
        predicted = [str(p) for p in row["first_labels"]]
        class_labels.update(truth)
        class_labels.update(predicted)
        cm = wb.as_list(row.get("cm_json"))
        if cm:
            labels = sorted({str(t) for t in wb.as_list(row.get("truth_json"))} or sorted({str(p) for p in row["first_labels"]}))
            class_labels.update(labels)
            per_row_cm.append({"id": row["id"], "labels": labels, "matrix": cm})
    ordered_labels = sorted(class_labels)

    index = {label: i for i, label in enumerate(ordered_labels)}
    agg_matrix = [[0] * len(ordered_labels) for _ in ordered_labels]
    for row in data["predictions"]:
        truth = [str(t) for t in wb.as_list(row.get("truth_json"))]
        predicted = [str(p) for p in row["first_labels"]]
        for true_label, pred_label in zip(truth, predicted):
            i = index.get(true_label)
            j = index.get(pred_label)
            if i is not None and j is not None:
                agg_matrix[i][j] += 1

    label_counts: dict[str, int] = {}
    for row in data["predictions"]:
        for label, count in row["label_counts"].items():
            key = str(label)
            label_counts[key] = label_counts.get(key, 0) + count

    effective_runs = [
        {"run": row["id"], "model": row.get("model_label", f"Run #{row['id']}"), "accuracy": row["accuracy"]}
        for row in runs
    ]
    if not effective_runs:
        effective_runs = [
            {"run": row["id"], "model": row["model_label"], "accuracy": row["accuracy"]}
            for row in wb.all_trainings()[:20]
            if row.get("accuracy") is not None
        ]

    alg_comparison: dict[str, list[float]] = {}
    for t in wb.all_trainings():
        if t.get("accuracy") is not None:
            lbl = t.get("model_label", "Unknown")
            alg_comparison.setdefault(lbl, []).append(float(t["accuracy"]))
    alg_bars = [
        {"model": k, "accuracy": round(sum(v) / len(v), 3)}
        for k, v in alg_comparison.items()
    ]

    return render_template(
        request,
        "workbench/user/graphs.html",
        cm_rows=per_row_cm,
        aggregated_matrix=agg_matrix,
        ordered_labels=ordered_labels,
        label_counts=dict(sorted(label_counts.items())),
        runs=effective_runs,
        alg_bars=alg_bars,
        active="graphs",
    )


# ---------------------------------------------------------------- testing


@router.get("/test")
async def user_test(_user: dict[str, Any] = Depends(require_role("user"))):
    """Alias for the user-facing predict screen."""
    return RedirectResponse(url="/user/predict", status_code=302)
