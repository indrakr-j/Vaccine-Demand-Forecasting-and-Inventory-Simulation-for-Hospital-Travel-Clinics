"""Application configuration for the Vaccine Intelligence Platform.

The configuration is intentionally explicit: every Monte Carlo, forecasting,
inventory, FastAPI and PostgreSQL default used by the academic framework is
defined in one place so that research runs are reproducible.

Paper mapping: Section IV-A (forecasting experiment setup) and Section IV-B
(inventory simulation parameters).
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe fallback."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable with a safe fallback."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable (1/true/yes/on)."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def build_postgres_url() -> str:
    """Build a PostgreSQL SQLAlchemy URL from environment variables."""
    explicit = os.getenv("DATABASE_URL", "").strip()
    if explicit:
        # Normalize legacy postgres:// scheme if supplied by PaaS providers
        if explicit.startswith("postgres://"):
            return explicit.replace("postgres://", "postgresql+psycopg2://", 1)
        if explicit.startswith("postgresql://"):
            return explicit.replace("postgresql://", "postgresql+psycopg2://", 1)
        return explicit
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = _env_int("POSTGRES_PORT", 5432)
    db = os.getenv("POSTGRES_DB", "vaccine_intelligence")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


class Config:
    """Shared production-safe defaults."""

    # --- FastAPI / HTTP --------------------------------------------------
    ENV = os.getenv("APP_ENV", os.getenv("APP_CONFIG", "development"))
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "lax"

    # --- PostgreSQL + Persistence ---------------------------------------
    DATA_DIR = os.getenv("DATA_DIR", str(DEFAULT_DATA_DIR))
    POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT = _env_int("POSTGRES_PORT", 5432)
    POSTGRES_DB = os.getenv("POSTGRES_DB", "vaccine_intelligence")
    POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
    DATABASE_URL = build_postgres_url()
    DB_POOL_SIZE = _env_int("DB_POOL_SIZE", 5)
    DB_MAX_OVERFLOW = _env_int("DB_MAX_OVERFLOW", 10)
    DB_ECHO = _env_bool("DB_ECHO", False)

    # --- Caching / rate limiting ----------------------------------------
    CACHE_TYPE = os.getenv("CACHE_TYPE", "SimpleCache")
    CACHE_DEFAULT_TIMEOUT = _env_int("CACHE_TTL_SECONDS", 300)
    CACHE_THRESHOLD = 1000
    RATELIMIT_ENABLED = _env_bool("RATELIMIT_ENABLED", True)
    RATELIMIT_DEFAULT = os.getenv("RATELIMIT_DEFAULT", "600 per hour;120 per minute")

    # --- Research defaults (paper Section IV) ---------------------------
    MC_ITERATIONS = _env_int("MC_ITERATIONS", 8000)  # Eq. (9)-(10)
    DEFAULT_HORIZON = _env_int("DEFAULT_HORIZON", 90)
    DEFAULT_TRIALS = _env_int("OPTUNA_TRIALS", 3)
    MAX_TRIALS = _env_int("MAX_OPTUNA_TRIALS", 20)
    LEAD_TIME_DAYS = _env_int("LEAD_TIME_DAYS", 5)
    TARGET_DAYS = _env_int("TARGET_DAYS", 45)  # D_min
    DMAX_DAYS = _env_int("DMAX_DAYS", 60)  # D_max
    THETA = _env_float("STOCKOUT_THETA", 0.05)
    DEFAULT_PERCENTILE = _env_int("DEFAULT_PERCENTILE", 95)
    DATA_DAYS = _env_int("DATA_DAYS", 1461)  # four years, COVID years excluded
    DATA_START = os.getenv("DATA_START", "2022-01-01")
    REPLAY_DAYS = _env_int("REPLAY_DAYS", 180)
    N_JOBS = _env_int("MODEL_N_JOBS", 4)

    # --- Admin -----------------------------------------------------------
    # Empty token = open local development console. Set a strong token in
    # production to protect dataset upload and cache-management endpoints.
    ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")

    # --- Logging ---------------------------------------------------------
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_JSON = _env_bool("LOG_JSON", True)

    # --- Presentation metadata ------------------------------------------
    PLATFORM_NAME = "Vaccine Intelligence Platform"
    PLATFORM_SHORT = "Vaccine Intelligence"
    RESEARCH_TITLE = (
        "A Data-Driven Framework for Vaccine Demand Forecasting and Inventory "
        "Simulation in a Hospital Travel Clinic"
    )
    DOI = "10.1109/ACCESS.2026.3685781"
    RIGHTS_NOTICE = (
        "© 2026 IEEE Occupational Safety & AI Systems. All rights reserved. "
        "Certified site-specific safety review required. SCS104"
    )
    APP_VERSION = "2.0.0"


class DevelopmentConfig(Config):
    """Local development configuration."""

    ENV = "development"
    DEBUG = True
    LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG")


class ProductionConfig(Config):
    """Container / production configuration."""

    ENV = "production"
    DEBUG = False
    TESTING = False
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "lax"


class TestConfig(Config):
    """Fast deterministic configuration used by pytest."""

    ENV = "testing"
    TESTING = True
    DEBUG = False
    SECRET_KEY = "test-secret"
    CACHE_TYPE = "NullCache"
    CACHE_DEFAULT_TIMEOUT = 0
    RATELIMIT_ENABLED = False
    MC_ITERATIONS = 200
    DEFAULT_HORIZON = 30
    DEFAULT_TRIALS = 1
    MAX_TRIALS = 4
    DATA_DAYS = 900
    REPLAY_DAYS = 180
    LOG_LEVEL = "WARNING"
    LOG_JSON = False
    ADMIN_TOKEN = ""


CONFIG_MAP = {
    "dev": DevelopmentConfig,
    "development": DevelopmentConfig,
    "prod": ProductionConfig,
    "production": ProductionConfig,
    "test": TestConfig,
}


def load_config_dict(config_object: str | dict | None = None) -> dict:
    """Resolve configuration class + overrides into a plain mutable dictionary."""
    if isinstance(config_object, dict):
        base = Config
        overrides = dict(config_object)
    else:
        config_name = config_object or os.getenv("APP_CONFIG", "dev")
        base = CONFIG_MAP.get(str(config_name).lower(), Config)
        overrides = {}

    resolved = {
        key: getattr(base, key)
        for key in dir(base)
        if key.isupper() and not key.startswith("_")
    }
    resolved.update(overrides)
    return resolved
