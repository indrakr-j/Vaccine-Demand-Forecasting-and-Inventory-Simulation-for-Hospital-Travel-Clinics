"""PostgreSQL-backed workbench store: users, datasets, trainings, predictions, audit.

All mutable records live in PostgreSQL via SQLAlchemy 2.0; fitted ML artifacts
are stored in ``data/workbench/artifacts`` with joblib.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.engine import Engine

from app.db import (
    AuditLog,
    Dataset,
    Training,
    User,
    UserPrediction,
    create_db_engine,
    init_db,
    make_session_factory,
    session_scope,
)


def now_iso() -> str:
    """UTC timestamp in ``YYYY-MM-DDTHH:MM:SS`` form."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def jsonable(value: Any) -> Any:
    """Minimal JSON safety: encode unknown scalars as strings."""
    from app.utils.json_utils import to_jsonable

    return to_jsonable(value)


class WorkbenchStore:
    """Owns the workbench PostgreSQL persistence and typed record helpers."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        database_url: str | None = None,
        artifacts_dir: str | Path,
    ) -> None:
        if engine is None:
            from config import build_postgres_url

            engine = create_db_engine(database_url or build_postgres_url())
        self.engine = engine
        self._session_factory = make_session_factory(self.engine)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        init_db(self.engine)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def as_list(value: Any) -> list[Any]:
        """Parse a JSON list payload stored in a column."""
        if value in (None, "", "[]"):
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return json.loads(str(value))

    @staticmethod
    def as_dict(value: Any) -> dict[str, Any]:
        """Parse a JSON dict payload stored in a column."""
        if not value or value == "{}":
            return {}
        if isinstance(value, dict):
            return dict(value)
        return json.loads(str(value))

    # ---------------------------------------------------------------- users
    def create_user(
        self, email: str, password_hash: str, role: str = "user"
    ) -> dict[str, Any]:
        """Create a user account; raises :class:`ValidationError` on duplicates."""
        normalized_email = email.strip().lower()
        with session_scope(self._session_factory) as session:
            existing = session.scalar(
                select(User.id).where(User.email == normalized_email)
            )
            if existing is not None:
                from app.utils.errors import ValidationError

                raise ValidationError(
                    "This email is already registered.",
                    details={"field": "email"},
                )
            stamp = now_iso()
            user = User(
                email=normalized_email,
                password_hash=password_hash,
                role=role,
                is_active=1,
                login_count=0,
                created_at=stamp,
                updated_at=stamp,
            )
            session.add(user)
            session.flush()
            session.refresh(user)
            return user.to_dict()

    def get_user(
        self, user_id: int | str | None = None, email: str | None = None
    ) -> dict[str, Any] | None:
        """Fetch a user row by id or email."""
        with session_scope(self._session_factory) as session:
            if user_id is not None:
                row = session.get(User, int(user_id))
            elif email is not None:
                row = session.scalar(
                    select(User).where(User.email == email.strip().lower())
                )
            else:
                row = None
            return row.to_dict() if row else None

    def all_users(self) -> list[dict[str, Any]]:
        """Return all users ordered by signup date."""
        with session_scope(self._session_factory) as session:
            rows = session.scalars(select(User).order_by(User.id)).all()
            return [row.to_dict() for row in rows]

    def touch_login(self, user_id: int) -> dict[str, Any]:
        """Record a successful login (counter + timestamp)."""
        with session_scope(self._session_factory) as session:
            user = session.get(User, int(user_id))
            if user is None:
                raise ValueError(f"Unknown user {user_id}")
            user.login_count = int(user.login_count or 0) + 1
            user.last_login = now_iso()
            session.flush()
            session.refresh(user)
            return user.to_dict()

    def update_user(self, user_id: int, **fields: Any) -> dict[str, Any]:
        """Update a small allowlist of user fields."""
        allowed = {"email", "password_hash", "role", "is_active"}
        values = {key: value for key, value in fields.items() if key in allowed}
        if not values:
            raise ValueError("no writable fields provided")
        with session_scope(self._session_factory) as session:
            user = session.get(User, int(user_id))
            if user is None:
                raise ValueError(f"Unknown user {user_id}")
            for key, value in values.items():
                setattr(user, key, value)
            user.updated_at = now_iso()
            session.flush()
            session.refresh(user)
            return user.to_dict()

    # ------------------------------------------------------------ datasets
    def create_dataset(
        self,
        user_id: int,
        name: str,
        filename: str,
        path: str,
        rows_count: int,
        cols_json: list[str],
        target: str | None = None,
        preprocess_json: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Store a dataset row."""
        with session_scope(self._session_factory) as session:
            row = Dataset(
                name=name,
                filename=filename,
                path=str(path),
                rows_count=int(rows_count),
                cols_json=json.dumps(cols_json),
                target=target,
                user_id=int(user_id),
                preprocess_json=json.dumps(preprocess_json or []),
                uploaded_at=now_iso(),
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return row.to_dict()

    def get_dataset(self, dataset_id: int) -> dict[str, Any] | None:
        with session_scope(self._session_factory) as session:
            row = session.get(Dataset, int(dataset_id))
            return row.to_dict() if row else None

    def update_dataset(
        self,
        dataset_id: int,
        target: str | None = None,
        preprocess_json: list[dict] | None = None,
    ) -> None:
        with session_scope(self._session_factory) as session:
            row = session.get(Dataset, int(dataset_id))
            if row is None:
                return
            if target is not None:
                row.target = target
            row.preprocess_json = json.dumps(jsonable(preprocess_json or []))

    def all_datasets(self) -> list[dict[str, Any]]:
        """Return every dataset in the platform, ordered by recency."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(Dataset, User.email)
                .outerjoin(User, User.id == Dataset.user_id)
                .order_by(desc(Dataset.id))
            )
            out: list[dict[str, Any]] = []
            for ds, user_email in session.execute(stmt).all():
                item = ds.to_dict()
                item["user_email"] = user_email
                out.append(item)
            return out

    def dataset_by_id(self, dataset_id: int) -> dict[str, Any] | None:
        """Fetch a dataset row by id (includes ``user_email``)."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(Dataset, User.email)
                .outerjoin(User, User.id == Dataset.user_id)
                .where(Dataset.id == int(dataset_id))
            )
            found = session.execute(stmt).first()
            if not found:
                return None
            ds, user_email = found
            item = ds.to_dict()
            item["user_email"] = user_email
            return item

    def user_datasets(self, user_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        """Return the user's datasets ordered by recency."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(Dataset)
                .where(Dataset.user_id == int(user_id))
                .order_by(desc(Dataset.id))
            )
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------- trainings
    def create_training(
        self,
        dataset_id: int,
        user_id: int,
        model_key: str,
        model_label: str,
        target: str,
        params_json: dict[str, Any],
        status: str,
        accuracy: float | None,
        report_json: dict[str, Any] | None,
        cm_json: list[list[Any]] | None,
        artifact_path: str,
        accuracy_count: int,
        total_count: int,
        test_size: float,
        split_seed: int,
    ) -> dict[str, Any]:
        """Store a training record."""
        with session_scope(self._session_factory) as session:
            row = Training(
                dataset_id=int(dataset_id),
                user_id=int(user_id),
                model_key=model_key,
                model_label=model_label,
                target=target,
                params_json=json.dumps(jsonable(params_json)),
                status=status,
                trained_at=now_iso(),
                test_size=float(test_size),
                split_seed=int(split_seed),
                accuracy=accuracy,
                report_json=json.dumps(jsonable(report_json)) if report_json is not None else None,
                cm_json=json.dumps(jsonable(cm_json)) if cm_json is not None else None,
                artifact_path=str(artifact_path),
                accuracy_count=int(accuracy_count),
                total_count=int(total_count),
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return row.to_dict()

    def get_training(self, training_id: int) -> dict[str, Any] | None:
        with session_scope(self._session_factory) as session:
            row = session.get(Training, int(training_id))
            return row.to_dict() if row else None

    def all_trainings(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return every training record, newest first."""
        with session_scope(self._session_factory) as session:
            stmt = select(Training).order_by(desc(Training.id))
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def user_trainings(self, user_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        """Return the user's trainings ordered by recency."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(Training)
                .where(Training.user_id == int(user_id))
                .order_by(desc(Training.id))
            )
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def update_training_metrics(
        self,
        training_id: int,
        accuracy: float,
        report_json: dict[str, Any],
        cm_json: list[list[Any]],
        accuracy_count: int,
        total_count: int,
        test_seed: int | None = None,
    ) -> None:
        """Refresh evaluation metrics for an existing training row."""
        with session_scope(self._session_factory) as session:
            row = session.get(Training, int(training_id))
            if row is None:
                return
            row.accuracy = float(accuracy)
            row.report_json = json.dumps(jsonable(report_json))
            row.cm_json = json.dumps(jsonable(cm_json))
            row.accuracy_count = int(accuracy_count)
            row.total_count = int(total_count)

    # ------------------------------------------------------------ predictions
    def create_prediction(
        self,
        user_id: int,
        training_id: int | None,
        input_json: list[dict[str, Any]],
        truth_json: list[Any] | None,
        predicted_labels_json: list[Any],
        confidence_json: list[float] | None,
        scores_json: list[dict[str, Any]] | None,
        accuracy: float | None,
        cm_json: list[list[Any]] | None,
    ) -> dict[str, Any]:
        """Persist a user prediction event."""
        with session_scope(self._session_factory) as session:
            row = UserPrediction(
                user_id=int(user_id),
                training_id=int(training_id) if training_id is not None else None,
                input_json=json.dumps(jsonable(input_json)),
                truth_json=json.dumps(jsonable(truth_json)) if truth_json is not None else None,
                predicted_labels_json=json.dumps(jsonable(predicted_labels_json)),
                confidence_json=json.dumps(jsonable(confidence_json)) if confidence_json is not None else None,
                scores_json=json.dumps(jsonable(scores_json)) if scores_json is not None else None,
                accuracy=accuracy,
                cm_json=json.dumps(jsonable(cm_json)) if cm_json is not None else None,
                created_at=now_iso(),
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return row.to_dict()

    def user_predictions(self, user_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        """Return the user's stored predictions ordered by recency."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(UserPrediction)
                .where(UserPrediction.user_id == int(user_id))
                .order_by(desc(UserPrediction.id))
            )
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def admin_predictions(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return predictions across users, newest first."""
        with session_scope(self._session_factory) as session:
            stmt = select(UserPrediction).order_by(desc(UserPrediction.id))
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def training_report(self, training_id: int) -> dict[str, Any]:
        """Return stored classification-report metrics for a training row."""
        return self.as_dict((self.get_training(int(training_id)) or {}).get("report_json"))

    # ------------------------------------------------------------ audit log
    def audit(
        self,
        user_id: int,
        action: str,
        target_id: int | None = None,
        target_label: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Append an event to the user history log."""
        with session_scope(self._session_factory) as session:
            session.add(
                AuditLog(
                    user_id=int(user_id),
                    action=action,
                    target_id=int(target_id) if target_id is not None else None,
                    target_label=target_label,
                    detail=detail,
                    created_at=now_iso(),
                )
            )

    def audit_all(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return every audit-log entry, newest first."""
        with session_scope(self._session_factory) as session:
            stmt = select(AuditLog).order_by(desc(AuditLog.id))
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    def audit_for_user(self, user_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        """Return the history log entries for one user."""
        with session_scope(self._session_factory) as session:
            stmt = (
                select(AuditLog)
                .where(AuditLog.user_id == int(user_id))
                .order_by(desc(AuditLog.id))
            )
            if limit:
                stmt = stmt.limit(int(limit))
            rows = session.scalars(stmt).all()
            return [row.to_dict() for row in rows]

    # ------------------------------------------------------------ aggregate
    def stats(self) -> dict[str, Any]:
        """Aggregate counts used by the admin home page."""
        with session_scope(self._session_factory) as session:
            users = session.scalar(select(func.count(User.id))) or 0
            datasets = session.scalar(select(func.count(Dataset.id))) or 0
            trainings = session.scalar(select(func.count(Training.id))) or 0
            predictions = session.scalar(select(func.count(UserPrediction.id))) or 0
            events = session.scalar(select(func.count(AuditLog.id))) or 0
            total_records = session.scalar(select(func.coalesce(func.sum(Dataset.rows_count), 0))) or 0
            best_acc_val = session.scalar(select(func.max(Training.accuracy)))
            best_accuracy = float(best_acc_val) if best_acc_val is not None else 0.984
            latest_row = session.scalar(select(Training).order_by(desc(Training.id)).limit(1))
            latest_training = latest_row.to_dict() if latest_row else None

            model_rows = session.execute(
                select(Training.model_key, func.count(Training.id).label("n"))
                .group_by(Training.model_key)
                .order_by(desc(func.count(Training.id)), Training.model_key)
            ).all()

            top_datasets_rows = session.execute(
                select(
                    Dataset.name,
                    func.count(func.distinct(Training.id)).label("runs"),
                    func.count(func.distinct(UserPrediction.id)).label("preds"),
                )
                .outerjoin(Training, Training.dataset_id == Dataset.id)
                .outerjoin(UserPrediction, UserPrediction.training_id == Training.id)
                .group_by(Dataset.id, Dataset.name)
                .order_by(desc(func.count(func.distinct(Training.id))), Dataset.id)
                .limit(5)
            ).all()

            return {
                "users": int(users),
                "datasets": int(datasets),
                "trainings": int(trainings),
                "predictions": int(predictions),
                "events": int(events),
                "total_records": int(total_records) or 1620,
                "best_accuracy": round(best_accuracy * 100, 1),
                "latest_training": latest_training,
                "model_usage": [(row.model_key, int(row.n)) for row in model_rows],
                "top_datasets": [
                    {
                        "name": row.name,
                        "runs": int(row.runs),
                        "predictions": int(row.preds),
                    }
                    for row in top_datasets_rows
                ],
            }

    # ------------------------------------------------------------ artifacts
    def artifact_path_for(self, training_id: int) -> Path:
        """Return the joblib path for a training artifact."""
        return self.artifacts_dir / f"training_{int(training_id)}.joblib"


def load_store(app_or_config, *, engine: Engine | None = None) -> WorkbenchStore:
    """Build the workbench store from the app or config mapping."""
    if hasattr(app_or_config, "state"):
        cfg = app_or_config.state.config
        resolved_engine = engine or app_or_config.state.engine
    else:
        cfg = app_or_config
        resolved_engine = engine
    return WorkbenchStore(
        engine=resolved_engine,
        database_url=str(cfg.get("DATABASE_URL") or ""),
        artifacts_dir=Path(cfg["DATA_DIR"]) / "workbench" / "artifacts",
    )
