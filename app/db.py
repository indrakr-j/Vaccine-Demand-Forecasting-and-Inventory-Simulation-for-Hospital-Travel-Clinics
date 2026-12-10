"""PostgreSQL SQLAlchemy engine, session factory, and ORM schema.

All persistent state for both the Vaccine Intelligence Platform (``dataset_events``)
and the Model Workbench (``users``, ``datasets``, ``trainings``, ``user_predictions``,
``audit_log``) lives in PostgreSQL via SQLAlchemy 2.0.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from sqlalchemy import (
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for all application tables."""


class DatasetEvent(Base):
    """Audit trail of vaccine demand CSV uploads and synthetic resets."""

    __tablename__ = "dataset_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vaccine: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    end_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "vaccine": self.vaccine,
            "action": self.action,
            "filename": self.filename,
            "rows": self.rows,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "created_at": self.created_at,
        }


class User(Base):
    """Workbench user account (admin or clinician user)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    is_active: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    login_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_login: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "password_hash": self.password_hash,
            "role": self.role,
            "is_active": self.is_active,
            "login_count": self.login_count,
            "last_login": self.last_login,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class Dataset(Base):
    """Uploaded or generated classification dataset for the workbench."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    rows_count: Mapped[int] = mapped_column(Integer, nullable=False)
    cols_json: Mapped[str] = mapped_column(Text, nullable=False)
    target: Mapped[str | None] = mapped_column(String(128), nullable=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    preprocess_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    uploaded_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "filename": self.filename,
            "path": self.path,
            "rows_count": self.rows_count,
            "cols_json": self.cols_json,
            "target": self.target,
            "user_id": self.user_id,
            "preprocess_json": self.preprocess_json,
            "uploaded_at": self.uploaded_at,
        }


class Training(Base):
    """Trained classification model run and evaluation metrics."""

    __tablename__ = "trainings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    model_key: Mapped[str] = mapped_column(String(64), nullable=False)
    model_label: Mapped[str] = mapped_column(String(128), nullable=False)
    target: Mapped[str] = mapped_column(String(128), nullable=False)
    params_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    trained_at: Mapped[str] = mapped_column(String(64), nullable=False)
    test_size: Mapped[float] = mapped_column(Float, nullable=False)
    split_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    report_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    cm_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    accuracy_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_count: Mapped[int] = mapped_column(Integer, nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "user_id": self.user_id,
            "model_key": self.model_key,
            "model_label": self.model_label,
            "target": self.target,
            "params_json": self.params_json,
            "status": self.status,
            "trained_at": self.trained_at,
            "test_size": self.test_size,
            "split_seed": self.split_seed,
            "accuracy": self.accuracy,
            "report_json": self.report_json,
            "cm_json": self.cm_json,
            "artifact_path": self.artifact_path,
            "accuracy_count": self.accuracy_count,
            "total_count": self.total_count,
        }


class UserPrediction(Base):
    """Prediction execution log for workbench users."""

    __tablename__ = "user_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    training_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    input_json: Mapped[str] = mapped_column(Text, nullable=False)
    truth_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    predicted_labels_json: Mapped[str] = mapped_column(Text, nullable=False)
    confidence_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    scores_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    cm_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "training_id": self.training_id,
            "input_json": self.input_json,
            "truth_json": self.truth_json,
            "predicted_labels_json": self.predicted_labels_json,
            "confidence_json": self.confidence_json,
            "scores_json": self.scores_json,
            "accuracy": self.accuracy,
            "cm_json": self.cm_json,
            "created_at": self.created_at,
        }


class AuditLog(Base):
    """Workbench user & admin activity history."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    target_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "action": self.action,
            "target_id": self.target_id,
            "target_label": self.target_label,
            "detail": self.detail,
            "created_at": self.created_at,
        }


def create_db_engine(
    database_url: str,
    *,
    pool_size: int = 5,
    max_overflow: int = 10,
    echo: bool = False,
) -> Engine:
    """Create a SQLAlchemy engine configured for PostgreSQL (or test harness URL)."""
    kwargs: dict[str, Any] = {
        "echo": echo,
        "future": True,
        "pool_pre_ping": True,
    }
    if database_url.startswith("postgresql"):
        kwargs["pool_size"] = pool_size
        kwargs["max_overflow"] = max_overflow
    elif database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(database_url, **kwargs)


def init_db(engine: Engine) -> None:
    """Create all schema tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a SQLAlchemy sessionmaker bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional session scope with automatic commit and rollback."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_connection(engine: Engine) -> dict[str, Any]:
    """Verify live database connectivity for ``/health``."""
    backend = engine.dialect.name
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"backend": backend, "connected": True}
    except Exception as exc:
        return {"backend": backend, "connected": False, "error": type(exc).__name__}
