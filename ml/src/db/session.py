"""Production-oriented SQLAlchemy engine, pooling, health checks, and session management.

Reads HUMAN_EXE_DATABASE_URL strictly from environment (loading .env if present via python-dotenv).
NEVER hardcodes or logs credentials, and NEVER silently falls back to in-memory storage.
"""

from __future__ import annotations

import os
import time
from collections.abc import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SATimeoutError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db.models import Base
from src.observability import METRICS, log_audit_event, log_event
from src.utils.config import ML_ROOT


class DatabaseUnavailableError(RuntimeError):
    """Raised when persistent storage is unconfigured or unreachable (maps to HTTP 503)."""


def _load_env_file() -> None:
    env_path = ML_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


def get_database_url(required: bool = True) -> str:
    """Read HUMAN_EXE_DATABASE_URL from environment without ever logging its value."""
    _load_env_file()
    url = os.environ.get("HUMAN_EXE_DATABASE_URL", "").strip()
    if required and not url:
        raise DatabaseUnavailableError(
            "HUMAN_EXE_DATABASE_URL is not configured. Copy ml/.env.example to ml/.env with PostgreSQL settings."
        )
    return url


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def build_engine_and_session(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Create a shared SQLAlchemy engine and session factory tailored to the backend dialect."""
    if not database_url or not database_url.strip():
        raise DatabaseUnavailableError("Empty database URL provided.")

    is_sqlite = database_url.startswith("sqlite")
    kwargs: dict = {"future": True, "pool_pre_ping": True}

    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_size"] = _int_env("HUMAN_EXE_DB_POOL_SIZE", 5)
        kwargs["max_overflow"] = _int_env("HUMAN_EXE_DB_MAX_OVERFLOW", 10)
        kwargs["pool_timeout"] = _int_env("HUMAN_EXE_DB_POOL_TIMEOUT", 30)
        kwargs["pool_recycle"] = _int_env("HUMAN_EXE_DB_POOL_RECYCLE", 1800)
        if database_url.startswith("postgresql"):
            kwargs["connect_args"] = {
                "connect_timeout": _int_env("HUMAN_EXE_DB_CONNECT_TIMEOUT", 10)
            }

    engine = create_engine(database_url, **kwargs)
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    return engine, session_factory


def init_schema(engine: Engine) -> None:
    """Create ML tables if they do not exist (non-destructive)."""
    Base.metadata.create_all(bind=engine)


class DatabaseManager:
    """Owns one shared SQLAlchemy engine and session factory per application process."""

    def __init__(self, database_url: str | None = None):
        self._database_url = (
            database_url
            if database_url is not None
            else get_database_url(required=False)
        )
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None
        self.backend_name: str = "unconfigured"
        self._last_available: bool | None = None
        if self._database_url:
            self.engine, self.session_factory = build_engine_and_session(
                self._database_url
            )
            self.backend_name = self.engine.dialect.name

    @property
    def is_configured(self) -> bool:
        return self.engine is not None and self.session_factory is not None

    def _record_availability(self, available: bool) -> None:
        if self._last_available is not None and self._last_available != available:
            log_audit_event(
                "db_availability_changed",
                outcome="available" if available else "unavailable",
                component="database",
                level="INFO" if available else "ERROR",
            )
        self._last_available = available

    def health_check(self) -> tuple[bool, str]:
        """Execute lightweight `SELECT 1` without leaking connection strings or secrets."""
        if not self.is_configured or self.engine is None:
            return False, "unconfigured"
        t0 = time.monotonic_ns()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            METRICS.record_db_checkout((time.monotonic_ns() - t0) / 1_000_000.0)
            self._record_availability(True)
            return True, f"connected:{self.backend_name}"
        except SATimeoutError:
            METRICS.record_db_checkout(
                (time.monotonic_ns() - t0) / 1_000_000.0, timeout=True, failed=True
            )
            self._record_availability(False)
            log_event(
                "db_pool_timeout",
                level="ERROR",
                component="database",
                error_code="DATABASE_UNAVAILABLE",
            )
            return False, f"unreachable:{self.backend_name}"
        except SQLAlchemyError as exc:
            METRICS.record_db_checkout(
                (time.monotonic_ns() - t0) / 1_000_000.0, failed=True
            )
            self._record_availability(False)
            log_event(
                "db_connectivity_failed",
                level="ERROR",
                component="database",
                error_code="DATABASE_UNAVAILABLE",
                reason=type(exc).__name__,
            )
            return False, f"unreachable:{self.backend_name}"
        except Exception as exc:  # noqa: BLE001  # Health probe must fail closed without crashing callers
            METRICS.record_db_checkout(
                (time.monotonic_ns() - t0) / 1_000_000.0, failed=True
            )
            self._record_availability(False)
            log_event(
                "db_connectivity_failed",
                level="ERROR",
                component="database",
                error_code="DATABASE_UNAVAILABLE",
                reason=type(exc).__name__,
            )
            return False, "connection_error"

    def schema_ready(self) -> bool:
        """Distinguish connectivity from schema readiness (all ORM tables and required columns present, read-only)."""
        if not self.is_configured or self.engine is None:
            return False
        try:
            with self.engine.connect() as conn:
                insp = inspect(conn)
                existing_tables = set(insp.get_table_names())
                for table_name, table in Base.metadata.tables.items():
                    if table_name not in existing_tables:
                        return False
                    existing_cols = {c["name"] for c in insp.get_columns(table_name)}
                    required_cols = {col.name for col in table.columns}
                    if not required_cols.issubset(existing_cols):
                        return False
            return True
        except Exception:  # noqa: BLE001  # Readiness probe must fail closed as not-ready
            return False

    def session_scope(self) -> Generator[Session, None, None]:
        """Yield a request-scoped SQLAlchemy session with automatic rollback on failure."""
        if not self.is_configured or self.session_factory is None:
            raise DatabaseUnavailableError("Persistent database is not configured.")
        t0 = time.monotonic_ns()
        session = self.session_factory()
        METRICS.record_db_checkout((time.monotonic_ns() - t0) / 1_000_000.0)
        op_start = time.monotonic_ns()
        try:
            yield session
        except SATimeoutError:
            session.rollback()
            METRICS.record_db_event("pool_timeout")
            METRICS.record_db_event("rollback")
            raise
        except Exception:
            session.rollback()
            METRICS.record_db_event("rollback")
            raise
        finally:
            METRICS.record_db_operation((time.monotonic_ns() - op_start) / 1_000_000.0)
            session.close()

    def dispose(self) -> None:
        """Gracefully close pooled database connections during shutdown."""
        if self.engine is not None:
            self.engine.dispose()

    def __repr__(self) -> str:
        # Never expose connection URLs or credentials in repr/logs
        return f"DatabaseManager(backend={self.backend_name!r}, configured={self.is_configured})"
