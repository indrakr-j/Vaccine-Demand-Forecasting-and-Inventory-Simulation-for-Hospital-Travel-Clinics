"""Administrative workbench controllers (FastAPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.extensions import rate_limit
from app.routers.workbench import wb_store
from app.routers.workbench.auth_pages import require_role
from app.services.workbench import pipeline
from app.services.workbench.auth import flash, require_csrf
from app.services.workbench.pipeline import (
    DEFAULT_MODEL,
    generate_synthetic_dataset,
    save_dataset_csv,
    store_preprocess,
    train_model,
)
from app.services.workbench.store import WorkbenchStore
from app.templating import render_template
from app.utils.errors import ValidationError

router = APIRouter(prefix="/admin")

PREPROCESS_TYPES = ("impute", "standardize", "one_hot", "drop_duplicates", "drop_columns")


def _opt_int(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _models() -> list[dict[str, Any]]:
    return [
        {"key": key, "label": label, "params": params}
        for key, (label, _factory, params) in pipeline.MODELS.items()
    ]


def _users_with_meta(store: WorkbenchStore) -> list[dict[str, Any]]:
    users = []
    for user in store.all_users():
        enriched = dict(user)
        enriched["login_count"] = int(user.get("login_count", 0) or 0)
        enriched["last_login"] = user.get("last_login")
        enriched["email_hash"] = None
        users.append(enriched)
    return users


def _upload_dir(request: Request) -> Path:
    return Path(request.app.state.config["DATA_DIR"]) / "workbench" / "uploads"


def _base_context() -> dict[str, Any]:
    return {"title": "Admin dashboard", "active": "home"}


# --------------------------------------------------------------------- home


@router.get("/")
async def admin_home(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """Admin Home page: overview of datasets, models, users and activity."""
    wb = wb_store(request)
    stats = wb.stats()
    recent = wb.all_datasets()[:8]
    return render_template(
        request,
        "workbench/admin/home.html",
        stats=stats,
        recent_datasets=recent,
        users=_users_with_meta(wb),
        **_base_context(),
    )


# ------------------------------------------------------------ upload dataset


@router.get("/upload")
async def admin_upload(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """Upload Dataset screen."""
    wb = wb_store(request)
    return render_template(
        request,
        "workbench/admin/upload.html",
        datasets=wb.all_datasets(),
        synthetic_names=[{"n": 250}, {"n": 500}],
        active="upload",
    )


@router.post("/upload", dependencies=[Depends(rate_limit("10 per minute"))])
async def admin_upload_post(
    request: Request,
    user: dict[str, Any] = Depends(require_role("admin")),
):
    """Save an uploaded CSV or generate a synthetic dataset."""
    form = await request.form()
    require_csrf(request, str(form.get("csrf_token") or ""))
    wb = wb_store(request)
    user_id = int(user["id"])
    mode = str(form.get("mode") or "csv")
    name = str(form.get("name") or "").strip() or "Uploaded dataset"
    if mode == "synthetic":
        n_rows = _opt_int(form.get("n_rows")) or 250
        synth_name = name if name != "Uploaded dataset" else f"Synthetic Clinical Dataset ({n_rows} rows)"
        dataset = generate_synthetic_dataset(wb, _upload_dir(request), user_id, name=synth_name, n_rows=n_rows)
        wb.audit(user_id, "create_dataset", dataset["id"], dataset["name"], f"generated {dataset['rows_count']} rows")
        flash(request, f"Synthetic dataset '{dataset['name']}' generated ({dataset['rows_count']} rows).", "ok")
        return RedirectResponse(url=f"/admin/datasets?id={dataset['id']}", status_code=302)

    file = form.get("csv") or form.get("file")
    filename = getattr(file, "filename", None) if file is not None else None
    if file is None or not filename:
        flash(request, "Attach a CSV file.", "error")
        return RedirectResponse(url="/admin/upload", status_code=302)
    dataset = save_dataset_csv(wb, _upload_dir(request), user_id, name, await file.read())
    wb.audit(user_id, "create_dataset", dataset["id"], dataset["name"], f"uploaded {dataset['filename']}")
    flash(request, f"Dataset '{dataset['name']}' saved ({dataset['rows_count']} rows).", "ok")
    return RedirectResponse(url=f"/admin/datasets?id={dataset['id']}", status_code=302)


# --------------------------------------------------------------- view dataset


@router.get("/datasets")
async def admin_datasets(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View Dataset screen: every uploaded dataset for the instance."""
    wb = wb_store(request)
    datasets = wb.all_datasets()
    detail_id = _opt_int(request.query_params.get("id"))
    preview = None
    dataset = None
    if detail_id:
        dataset = wb.get_dataset(detail_id)
        if dataset:
            preview = pipeline.dataset_preview(dataset)
            if preview is None:
                flash(request, f"Notice: The CSV file for '{dataset['name']}' is not available on disk.", "warn")
        else:
            raise HTTPException(status_code=404, detail="Dataset not found.")
    return render_template(
        request,
        "workbench/admin/datasets.html",
        datasets=datasets,
        dataset=dataset,
        preview=preview,
        active="datasets",
    )


# ----------------------------------------------------------- pre-processing


@router.get("/preprocess")
@router.get("/preprocess/{dataset_id}")
async def admin_preprocess(
    request: Request,
    dataset_id: int | None = None,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """Pre-Processing screen: view/edit the stored preprocessing steps."""
    wb = wb_store(request)
    datasets = wb.all_datasets()
    if dataset_id is None:
        param_id = _opt_int(request.query_params.get("id")) or _opt_int(request.query_params.get("dataset_id"))
        if param_id:
            dataset_id = param_id
        elif datasets:
            dataset_id = datasets[0]["id"]

    dataset = wb.get_dataset(dataset_id) if dataset_id else None
    preview = pipeline.dataset_preview(dataset) if dataset else None
    if dataset and preview is None:
        flash(request, f"Notice: The CSV file for dataset '{dataset['name']}' is not available on disk.", "warn")
    steps = store_preprocess(dataset) if dataset else []
    return render_template(
        request,
        "workbench/admin/preprocess.html",
        datasets=datasets,
        dataset=dataset,
        dataset_id=dataset_id,
        preview=preview,
        steps=steps,
        step_types=PREPROCESS_TYPES,
        strategies=["mean", "median", "most_frequent"],
        active="preprocess",
    )


@router.post("/preprocess/{dataset_id}")
async def admin_preprocess_post(
    dataset_id: int,
    request: Request,
    user: dict[str, Any] = Depends(require_role("admin")),
):
    """Save preprocessing steps for a dataset."""
    wb = wb_store(request)
    dataset = wb.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    form = await request.form()
    require_csrf(request, str(form.get("csrf_token") or ""))
    preview = pipeline.dataset_preview(dataset)
    if preview is None:
        raise HTTPException(status_code=404, detail="Dataset file is missing.")
    steps = _parse_steps(form, preview=preview)
    wb.update_dataset(dataset["id"], preprocess_json=steps)
    user_id = int(user["id"])
    wb.audit(user_id, "update_preprocess", dataset["id"], dataset["name"], f"{len(steps)} steps saved")
    flash(request, f"Pre-processing saved for '{dataset['name']}': {len(steps)} steps.", "ok")
    return RedirectResponse(url=f"/admin/preprocess/{dataset_id}", status_code=302)


def _parse_steps(form, preview: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect the preprocessing steps submitted by the form."""
    steps: list[dict[str, Any]] = []
    numeric_cols = list(preview["numeric_columns"])
    categorical_cols = list(preview["categorical_columns"])

    for index in range(50):
        kind = str(form.get(f"step_{index}_type") or "").strip()
        if not kind:
            continue
        if kind not in PREPROCESS_TYPES:
            raise ValidationError("Unknown preprocessing step type.", details={"field": f"step_{index}_type"})
        step: dict[str, Any] = {"type": kind}
        if kind == "impute":
            strategy = str(form.get(f"step_{index}_strategy") or "mean")
            step["strategy"] = strategy if strategy in {"mean", "median", "most_frequent"} else "mean"
        elif kind == "standardize":
            pass
        elif kind == "one_hot":
            selected = [str(v) for v in form.getlist(f"step_{index}_columns")]
            if selected:
                step["columns"] = [c for c in selected if c in categorical_cols]
            elif categorical_cols:
                step["columns"] = categorical_cols
        elif kind == "drop_columns":
            selected = [str(v) for v in form.getlist(f"step_{index}_columns")]
            if selected:
                step["columns"] = [c for c in selected if c in numeric_cols or c in categorical_cols]
        steps.append(step)
    return steps


# ------------------------------------------------------------------- training


@router.get("/train")
async def admin_train(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """Training Dataset screen: pick a dataset + model and start a run."""
    wb = wb_store(request)
    return render_template(
        request,
        "workbench/admin/train.html",
        datasets=wb.all_datasets(),
        models=_models(),
        default_model=DEFAULT_MODEL,
        active="train",
    )


@router.post("/train", dependencies=[Depends(rate_limit("8 per minute"))])
async def admin_train_post(
    request: Request,
    user: dict[str, Any] = Depends(require_role("admin")),
):
    """Train a new model run and redirect to its result page."""
    form = await request.form()
    wb = wb_store(request)
    user_id = int(user["id"])
    dataset_id = _opt_int(form.get("dataset_id"))
    model_key = str(form.get("model") or DEFAULT_MODEL)
    test_size_raw = form.get("test_size", "0.25")
    try:
        test_size = float(test_size_raw)
    except (TypeError, ValueError):
        raise ValidationError("'test_size' must be a number.", details={"field": "test_size"}) from None
    seed_raw = form.get("seed", "42")
    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        seed = 42

    if dataset_id is None:
        raise ValidationError("Select a dataset.", details={"field": "dataset_id"})
    dataset = wb.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if model_key == "all":
        last_training = None
        count = 0
        for m_key in pipeline.MODELS.keys():
            t = train_model(
                wb,
                _upload_dir(request),
                dataset_id=dataset_id,
                user_id=user_id,
                model_key=m_key,
                test_size=test_size,
                seed=seed,
            )
            wb.audit(
                user_id,
                "train",
                t["id"],
                t["model_label"],
                f"{t['dataset_name']} · acc={t['accuracy']:.3f}",
            )
            last_training = t
            count += 1
        flash(request, f"Benchmark completed! Trained and evaluated all {count} algorithms on '{dataset['name']}'.", "ok")
        target = f"/admin/results?id={last_training['id']}" if last_training else "/admin/results"
        return RedirectResponse(url=target, status_code=302)

    training = train_model(
        wb,
        _upload_dir(request),
        dataset_id=dataset_id,
        user_id=user_id,
        model_key=model_key,
        test_size=test_size,
        seed=seed,
    )
    wb.audit(
        user_id,
        "train",
        training["id"],
        training["model_label"],
        f"{training['dataset_name']} · acc={training['accuracy']:.3f}",
    )
    flash(
        request,
        f"Trained {training['model_label']} on '{training['dataset_name']}' (accuracy {training['accuracy'] * 100:.1f}%).",
        "ok",
    )
    return RedirectResponse(url=f"/admin/results?id={training['id']}", status_code=302)


# --------------------------------------------------------------------- testing


@router.get("/test")
async def admin_test(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """Testing Dataset screen: run a stored model on a fresh split."""
    wb = wb_store(request)
    return render_template(
        request,
        "workbench/admin/test.html",
        trainings=wb.all_trainings(),
        active="test",
    )


@router.post("/test", dependencies=[Depends(rate_limit("8 per minute"))])
async def admin_test_post(
    request: Request,
    user: dict[str, Any] = Depends(require_role("admin")),
):
    """Evaluate a stored run on a fresh held-out split."""
    form = await request.form()
    wb = wb_store(request)
    user_id = int(user["id"])
    training_id = _opt_int(form.get("training_id"))
    if training_id is None:
        raise ValidationError("Select a trained run.", details={"field": "training_id"})
    seed_raw = form.get("seed", "123")
    try:
        seed = int(seed_raw)
    except (TypeError, ValueError):
        seed = 123
    result = pipeline.run_test_split(wb, training_id, seed=seed)
    training = result["training"]
    wb.audit(user_id, "test", training["id"], training["model_label"], f"seed={seed} · acc={result['accuracy']:.3f}")
    flash(request, f"Testing finished: accuracy {result['accuracy'] * 100:.1f}% (seed {seed}).", "ok")
    return RedirectResponse(url=f"/admin/results?id={training_id}", status_code=302)


# --------------------------------------------------------------------- results


def _training_classes(report: dict[str, Any], cm: list[list[Any]]) -> list[str]:
    """Derive ordered class labels from a stored classification report or matrix."""
    if isinstance(report, dict) and report:
        keys = [str(k) for k in report.keys() if k not in {"accuracy", "macro avg", "weighted avg"}]
        if keys:
            return keys
    return [str(i) for i in range(len(cm))]


@router.get("/results")
async def admin_results(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View Results: accuracy, confusion matrix, classification report."""
    wb = wb_store(request)
    trainings = wb.all_trainings()
    datasets_by_id = {d["id"]: d["name"] for d in wb.all_datasets()}
    detail_id = _opt_int(request.query_params.get("id"))
    training = None
    report: dict[str, Any] = {}
    cm: list[list[Any]] = []

    enriched_trainings = []
    for t in trainings:
        row = dict(t)
        row["dataset_name"] = datasets_by_id.get(t["dataset_id"], f"Dataset #{t['dataset_id']}")
        rep = wb.as_dict(t.get("report_json"))
        macro = rep.get("macro avg", {}) if isinstance(rep, dict) else {}
        row["precision"] = macro.get("precision")
        row["recall"] = macro.get("recall")
        row["f1"] = macro.get("f1-score")
        row["support"] = macro.get("support")
        enriched_trainings.append(row)

    if detail_id:
        training = wb.get_training(detail_id)
        if training is None:
            raise HTTPException(status_code=404, detail="Training run not found.")
        report = wb.training_report(detail_id)
        cm = wb.as_list(training.get("cm_json"))
    else:
        trainings_list = wb.all_trainings(limit=1)
        if trainings_list:
            training = trainings_list[0]
            report = wb.training_report(training["id"])
            cm = wb.as_list(training.get("cm_json"))
    if training:
        training = dict(training)
        training["dataset_name"] = datasets_by_id.get(training["dataset_id"], f"Dataset #{training['dataset_id']}")
    classes = _training_classes(report, cm) if training else []
    return render_template(
        request,
        "workbench/admin/results.html",
        trainings=enriched_trainings,
        training=training,
        report=report,
        cm=cm,
        classes=classes,
        active="results",
    )


# -------------------------------------------------------------------- graphs


@router.get("/graphs")
async def admin_graphs(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View Graphs: confusion-matrix heatmap + accuracy graphs."""
    wb = wb_store(request)
    datasets_by_id = {d["id"]: d["name"] for d in wb.all_datasets()}
    trainings = []
    for t in wb.all_trainings():
        item = dict(t)
        item["dataset_name"] = datasets_by_id.get(t["dataset_id"], f"Dataset #{t['dataset_id']}")
        trainings.append(item)
    detail_id = _opt_int(request.query_params.get("id"))
    training = None
    if detail_id:
        training = wb.get_training(detail_id)
        if training is None:
            raise HTTPException(status_code=404, detail="Training run not found.")
    else:
        training = trainings[0] if trainings else None
    cm = wb.as_list(training.get("cm_json")) if training else []
    report = wb.training_report(training["id"]) if training else {}
    classes = _training_classes(report, cm) if training else []
    accuracies = (
        [
            {"run": t["id"], "model": t["model_label"], "accuracy": t["accuracy"]}
            for t in reversed(trainings[:20])
            if t["accuracy"] is not None
        ]
        if trainings
        else []
    )

    alg_comparison: dict[str, list[float]] = {}
    for t in trainings:
        if t.get("accuracy") is not None:
            lbl = t.get("model_label", "Unknown")
            alg_comparison.setdefault(lbl, []).append(float(t["accuracy"]))
    alg_bars = [
        {"model": k, "accuracy": round(sum(v) / len(v), 3)}
        for k, v in alg_comparison.items()
    ]

    return render_template(
        request,
        "workbench/admin/graphs.html",
        trainings=trainings,
        training=training,
        cm=cm,
        accuracies=accuracies,
        alg_bars=alg_bars,
        classes=classes,
        active="graphs",
    )


# --------------------------------------------------------------------- users


@router.get("/users")
async def admin_users(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View User data: every account in the platform."""
    wb = wb_store(request)
    users = wb.all_users()
    events = wb.audit_all(limit=30)
    email_events: dict[int, int] = {}
    for event in events:
        email_events[event["user_id"]] = email_events.get(event["user_id"], 0) + 1
    for u in users:
        u["recent_events"] = email_events.get(u["id"], 0)
        u["login_count"] = int(u.get("login_count") or 0)
        u["last_login"] = u.get("last_login")
        u["created_at"] = u.get("created_at")
    return render_template(
        request,
        "workbench/admin/users.html",
        users=users,
        active="users",
    )


@router.post("/users/{user_id}/toggle", dependencies=[Depends(rate_limit("10 per minute"))])
async def admin_user_toggle(
    user_id: int,
    request: Request,
    current_admin: dict[str, Any] = Depends(require_role("admin")),
):
    """Toggle an account's active flag (used from View User data)."""
    form = await request.form()
    require_csrf(request, str(form.get("csrf_token") or ""))
    wb = wb_store(request)
    user = wb.get_user(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    new_value = 0 if user["is_active"] else 1
    wb.update_user(user_id, is_active=new_value)
    wb.audit(int(current_admin["id"]), "admin_toggle_user", user_id, user["email"])
    flash(request, f"Account for {user['email']} {'deactivated' if new_value == 0 else 're-activated'}.", "ok")
    return RedirectResponse(url="/admin/users", status_code=302)


# ------------------------------------------------------------------- history


@router.get("/history")
async def admin_history(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View User History Data: the audit log for every account."""
    wb = wb_store(request)
    events = wb.audit_all(limit=200)
    users = {user["id"]: user["email"] for user in wb.all_users()}
    for event in events:
        event["user_email"] = users.get(event["user_id"], "?")
    return render_template(
        request,
        "workbench/admin/history.html",
        events=events,
        active="history",
    )


# --------------------------------------------------------------- predicted


@router.get("/predictions")
async def admin_predictions(
    request: Request,
    _user: dict[str, Any] = Depends(require_role("admin")),
):
    """View User Predicted Results: every prediction across users."""
    wb = wb_store(request)
    predictions = wb.admin_predictions(limit=200)
    users = {user["id"]: user["email"] for user in wb.all_users()}
    trainings = {row["id"]: row for row in wb.all_trainings()}
    for row in predictions:
        row["user_email"] = users.get(row["user_id"], "?")
        training = trainings.get(row["training_id"]) if row["training_id"] else None
        row["model_label"] = training["model_label"] if training else "-"
        row["labels"] = wb.as_list(row["predicted_labels_json"])[:8]
        row["n_rows"] = len(wb.as_list(row["input_json"]))
    detail_id = _opt_int(request.query_params.get("id"))
    detail = next((r for r in predictions if r["id"] == detail_id), None) if detail_id else None
    return render_template(
        request,
        "workbench/admin/predictions.html",
        predictions=predictions,
        detail=detail,
        active="predictions",
    )
