"""Centralized privacy-safe structured logging, request correlation, and bounded metrics (Issue 05).

Design guarantees:
    - Standard library only (zero external monitoring dependencies).
    - Strict allow-list JSON formatter emitting exactly one valid JSON object per line.
    - Defensive regex redaction as a second layer (credentials, DB URLs, tokens, emails, phones, paths).
    - Context propagation via `contextvars.ContextVar` with strict validation and cleanup.
    - Failure-safe stdout emission (broken pipes / unavailable sinks never break request handling).
    - Strictly bounded, low-cardinality, process-local operational metrics (no raw duration lists,
      no user_id/request_id/URL/prediction labels).
    - Diagnostic operational events are explicitly NOT tamper-proof/durable compliance audit storage.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import sys
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TextIO

SERVICE_NAME = "human-exe-ml-api"
APP_VERSION = "2.2.0"

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_VALID_LOG_FORMATS = frozenset({"json", "text"})
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_.]{8,64}$")

# Strict allow-list of structured JSON fields permitted in emitted log records
ALLOWED_LOG_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp",
        "level",
        "service",
        "version",
        "environment",
        "request_id",
        "event_name",
        "method",
        "route",
        "status_code",
        "duration_ms",
        "component",
        "model_id",
        "model_version",
        "error_code",
        "process_id",
        "outcome",
        "reason",
        "slow_request",
        "generation",
        "from_model_id",
        "to_model_id",
        "capability",
        "dropped_events",
        "message",
    }
)

# Defensive redaction patterns (second layer behind the strict allow-list)
_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Database URLs with optional credentials
    (
        re.compile(
            r"(?i)\b(?:postgresql(?:\+\w+)?|postgres|mysql(?:\+\w+)?|mssql(?:\+\w+)?|redis)://[^\s'\"<>]+"
        ),
        "[REDACTED_DB_URL]",
    ),
    # SQLite file paths
    (re.compile(r"(?i)\bsqlite(?:\+\w+)?:///[^\s'\"<>]+"), "[REDACTED_DB_URL]"),
    # Authorization Bearer / Basic headers or raw JWT tokens
    (re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9\-._~+/]+=*"), "[REDACTED_AUTH]"),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    # Common key=value secret assignments
    (
        re.compile(
            r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|cookie|set-cookie|authorization)\s*[:=]\s*['\"]?[^\s,'\";&}]+"
        ),
        r"\1=[REDACTED]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Phone-like sequences (10+ digits with optional separators)
    (re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{8,}\d)(?!\w)"), "[REDACTED_PHONE]"),
    # Private OS filesystem paths (Windows & POSIX)
    (
        re.compile(
            r"(?i)[A-Z]:\\(?:Users|Windows|Program Files|home|root|var|etc)[^\s'\"<>]*"
        ),
        "[REDACTED_PATH]",
    ),
    (
        re.compile(r"(?:/Users/|/home/|/root/|/etc/|/var/)[^\s'\"<>]+"),
        "[REDACTED_PATH]",
    ),
)

# Forbidden keys if accidentally passed inside nested dicts
_SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "database_url",
    "dsn",
    "email",
    "phone",
    "response",
    "answer",
    "decision",
    "feature",
    "vector",
    "prediction",
    "memory",
    "goal",
    "conversation",
    "body",
    "query",
    "sql",
    "param",
    "user_id",
    "ip",
)

# Context variable for thread-safe & async-task-safe request correlation
_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "human_exe_request_id", default=None
)

# Fixed histogram latency buckets (milliseconds) — bounded memory, zero raw duration storage
_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
)


@dataclass(frozen=True)
class ObservabilityConfig:
    """Validated environment-driven observability configuration."""

    log_level: str = "INFO"
    log_format: str = "json"
    enable_metrics: bool = True
    slow_request_ms: float = 1000.0
    environment: str = "development"
    service_name: str = SERVICE_NAME
    app_version: str = APP_VERSION

    def validate(self) -> None:
        if self.log_level.upper() not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid HUMAN_EXE_LOG_LEVEL={self.log_level!r}; expected one of {sorted(_VALID_LOG_LEVELS)}."
            )
        if self.log_format.lower() not in _VALID_LOG_FORMATS:
            raise ValueError(
                f"Invalid HUMAN_EXE_LOG_FORMAT={self.log_format!r}; expected 'json' or 'text'."
            )
        if self.slow_request_ms <= 0:
            raise ValueError("HUMAN_EXE_SLOW_REQUEST_MS must be > 0.")


def load_observability_config_from_env(
    environment: str | None = None,
) -> ObservabilityConfig:
    env = (environment or os.getenv("HUMAN_EXE_ENV", "development")).strip().lower()
    level = os.getenv("HUMAN_EXE_LOG_LEVEL", "INFO").strip().upper()
    fmt = os.getenv("HUMAN_EXE_LOG_FORMAT", "json").strip().lower()
    raw_metrics = os.getenv("HUMAN_EXE_ENABLE_METRICS", "true").strip().lower()
    enable_metrics = raw_metrics in ("1", "true", "yes")
    raw_slow = os.getenv("HUMAN_EXE_SLOW_REQUEST_MS", "1000").strip()
    try:
        slow_ms = float(raw_slow)
    except ValueError as exc:
        raise ValueError(
            f"Invalid HUMAN_EXE_SLOW_REQUEST_MS={raw_slow!r}; must be numeric."
        ) from exc

    cfg = ObservabilityConfig(
        log_level=level,
        log_format=fmt,
        enable_metrics=enable_metrics,
        slow_request_ms=slow_ms,
        environment=env,
    )
    cfg.validate()
    return cfg


def validate_or_generate_request_id(raw_value: str | None) -> str:
    """Validate incoming X-Request-ID strictly or generate a safe server UUID hex."""
    if not raw_value or not isinstance(raw_value, str):
        return uuid.uuid4().hex
    # Reject control characters/newlines immediately without stripping them silently
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_value):
        return uuid.uuid4().hex
    candidate = raw_value.strip()
    if _REQUEST_ID_RE.match(candidate):
        return candidate
    return uuid.uuid4().hex


def set_request_id(request_id: str) -> contextvars.Token[str | None]:
    return _request_id_var.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    _request_id_var.reset(token)


def get_current_request_id() -> str | None:
    return _request_id_var.get()


def redact_text(value: str, *, max_len: int = 512) -> str:
    """Defensive redaction of secrets, credentials, PII, and private paths from strings."""
    cleaned = value.replace("\r", " ").replace("\n", " ")
    for pat, repl in _REDACTION_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "...[TRUNCATED]"
    return cleaned


def _is_sensitive_key(key: str) -> bool:
    lk = key.lower()
    return any(tok in lk for tok in _SENSITIVE_KEY_TOKENS)


def redact_value(val: Any, *, depth: int = 0) -> Any:
    """Recursively redact sensitive keys & values in dicts/lists while bounding depth."""
    if depth > 4:
        return "[TRUNCATED_DEPTH]"
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return redact_text(val)
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in list(val.items())[:32]:
            ks = str(k)
            if _is_sensitive_key(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = redact_value(v, depth=depth + 1)
        return out
    if isinstance(val, (list, tuple)):
        return [redact_value(item, depth=depth + 1) for item in list(val)[:16]]
    return redact_text(type(val).__name__)


def utc_iso_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class _BoundedHistogram:
    """Thread-safe fixed-bucket latency histogram storing NO individual durations."""

    __slots__ = ("_buckets", "_counts", "_max_ms", "_total_count", "_total_sum")

    def __init__(self, buckets: tuple[float, ...] = _LATENCY_BUCKETS_MS) -> None:
        self._buckets = buckets
        self._counts = [0] * (len(buckets) + 1)  # last slot is +Inf
        self._total_count = 0
        self._total_sum = 0.0
        self._max_ms = 0.0

    def observe(self, value_ms: float) -> None:
        v = max(0.0, float(value_ms))
        self._total_count += 1
        self._total_sum += v
        self._max_ms = max(self._max_ms, v)
        placed = False
        for i, upper in enumerate(self._buckets):
            if v <= upper:
                self._counts[i] += 1
                placed = True
                break
        if not placed:
            self._counts[-1] += 1

    def snapshot(self) -> dict[str, Any]:
        bucket_map = {
            f"le_{int(b)}ms": self._counts[i] for i, b in enumerate(self._buckets)
        }
        bucket_map["gt_5000ms"] = self._counts[-1]
        mean_ms = (
            round(self._total_sum / self._total_count, 3) if self._total_count else 0.0
        )
        return {
            "count": self._total_count,
            "sum_ms": round(self._total_sum, 3),
            "mean_ms": mean_ms,
            "max_ms": round(self._max_ms, 3),
            "buckets": bucket_map,
        }


class OperationalMetrics:
    """Thread-safe, bounded, low-cardinality, PROCESS-LOCAL operational metrics."""

    def __init__(self, max_status_keys: int = 32) -> None:
        self._lock = threading.Lock()
        self._max_status_keys = max_status_keys
        # HTTP
        self.http_requests_total = 0
        self.http_active_requests = 0
        self.http_status_counts: dict[str, int] = {}
        self.http_validation_failures = 0
        self.http_rate_limit_rejections = 0
        self.http_server_errors = 0
        self._http_duration = _BoundedHistogram()
        # ML
        self.ml_inference_count = 0
        self._ml_inference_duration = _BoundedHistogram()
        self.ml_model_load_count = 0
        self.ml_model_load_duration_ms = 0.0
        self.ml_model_load_failures = 0
        self.ml_invalid_output_count = 0
        self.ml_clipped_output_count = 0
        self.ml_integrity_failures = 0
        self.ml_schema_mismatches = 0
        # DB
        self.db_connectivity_failures = 0
        self._db_checkout_duration = _BoundedHistogram()
        self.db_pool_timeouts = 0
        self.db_rollbacks = 0
        self.db_concurrency_conflicts = 0
        self._db_operation_duration = _BoundedHistogram()
        # Logging
        self.log_events_emitted = 0
        self.log_events_dropped = 0

    def inc_active_http(self) -> None:
        with self._lock:
            self.http_active_requests += 1

    def dec_active_http(self) -> None:
        with self._lock:
            if self.http_active_requests > 0:
                self.http_active_requests -= 1

    def record_http_request(self, status_code: int, duration_ms: float) -> None:
        code_key = str(int(status_code))
        with self._lock:
            self.http_requests_total += 1
            if code_key in self.http_status_counts:
                self.http_status_counts[code_key] += 1
            elif len(self.http_status_counts) < self._max_status_keys:
                self.http_status_counts[code_key] = 1
            else:
                self.http_status_counts["other"] = (
                    self.http_status_counts.get("other", 0) + 1
                )
            if status_code == 422:
                self.http_validation_failures += 1
            elif status_code == 429:
                self.http_rate_limit_rejections += 1
            elif status_code >= 500:
                self.http_server_errors += 1
            self._http_duration.observe(duration_ms)

    def record_ml_inference(self, duration_ms: float) -> None:
        with self._lock:
            self.ml_inference_count += 1
            self._ml_inference_duration.observe(duration_ms)

    def record_ml_load(self, duration_ms: float, *, success: bool) -> None:
        with self._lock:
            if success:
                self.ml_model_load_count += 1
                self.ml_model_load_duration_ms = round(float(duration_ms), 3)
            else:
                self.ml_model_load_failures += 1

    def record_ml_error(self, kind: str) -> None:
        with self._lock:
            if kind == "invalid_output":
                self.ml_invalid_output_count += 1
            elif kind == "clipped_output":
                self.ml_clipped_output_count += 1
            elif kind == "integrity":
                self.ml_integrity_failures += 1
            elif kind == "schema_mismatch":
                self.ml_schema_mismatches += 1

    def record_db_checkout(
        self, duration_ms: float, *, timeout: bool = False, failed: bool = False
    ) -> None:
        with self._lock:
            self._db_checkout_duration.observe(duration_ms)
            if timeout:
                self.db_pool_timeouts += 1
            if failed:
                self.db_connectivity_failures += 1

    def record_db_operation(self, duration_ms: float) -> None:
        with self._lock:
            self._db_operation_duration.observe(duration_ms)

    def record_db_event(self, kind: str) -> None:
        with self._lock:
            if kind == "connectivity_failure":
                self.db_connectivity_failures += 1
            elif kind == "rollback":
                self.db_rollbacks += 1
            elif kind == "pool_timeout":
                self.db_pool_timeouts += 1
            elif kind == "concurrency_conflict":
                self.db_concurrency_conflicts += 1

    def record_log_emitted(self) -> None:
        with self._lock:
            self.log_events_emitted += 1

    def record_log_dropped(self) -> None:
        with self._lock:
            self.log_events_dropped += 1

    def reset(self) -> None:
        with self._lock:
            self.__init__(max_status_keys=self._max_status_keys)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scope": "process_local",
                "http": {
                    "requests_total": self.http_requests_total,
                    "active_requests": self.http_active_requests,
                    "status_counts": dict(self.http_status_counts),
                    "validation_failures": self.http_validation_failures,
                    "rate_limit_rejections": self.http_rate_limit_rejections,
                    "server_errors": self.http_server_errors,
                    "duration_ms": self._http_duration.snapshot(),
                },
                "ml": {
                    "inference_count": self.ml_inference_count,
                    "inference_duration_ms": self._ml_inference_duration.snapshot(),
                    "model_load_count": self.ml_model_load_count,
                    "last_model_load_duration_ms": self.ml_model_load_duration_ms,
                    "model_load_failures": self.ml_model_load_failures,
                    "invalid_output_count": self.ml_invalid_output_count,
                    "clipped_output_count": self.ml_clipped_output_count,
                    "integrity_failures": self.ml_integrity_failures,
                    "schema_mismatches": self.ml_schema_mismatches,
                },
                "database": {
                    "connectivity_failures": self.db_connectivity_failures,
                    "pool_timeouts": self.db_pool_timeouts,
                    "rollbacks": self.db_rollbacks,
                    "concurrency_conflicts": self.db_concurrency_conflicts,
                    "checkout_duration_ms": self._db_checkout_duration.snapshot(),
                    "operation_duration_ms": self._db_operation_duration.snapshot(),
                },
                "logging": {
                    "events_emitted": self.log_events_emitted,
                    "events_dropped": self.log_events_dropped,
                },
            }


# Process-global bounded metrics singleton (explicitly process-local, never exposed publicly without guard)
METRICS = OperationalMetrics()


class PrivacySafeJSONFormatter(logging.Formatter):
    """Formats log records as single-line UTF-8 JSON using a strict field allow-list + redaction."""

    def __init__(
        self,
        *,
        service: str = SERVICE_NAME,
        version: str = APP_VERSION,
        environment: str = "development",
    ) -> None:
        super().__init__()
        self.service = service
        self.version = version
        self.environment = environment

    def format(self, record: logging.LogRecord) -> str:
        try:
            payload: dict[str, Any] = {
                "timestamp": utc_iso_now(),
                "level": record.levelname,
                "service": self.service,
                "version": self.version,
                "environment": self.environment,
                "process_id": os.getpid(),
            }
            req_id = getattr(record, "request_id", None) or get_current_request_id()
            if req_id:
                payload["request_id"] = str(req_id)[:64]

            # Allow-listed structured fields ONLY (silently drops unknown/private attributes)
            extra_fields = getattr(record, "safe_fields", None)
            if isinstance(extra_fields, Mapping):
                for k, v in extra_fields.items():
                    if k in ALLOWED_LOG_FIELDS and v is not None:
                        if isinstance(v, (int, float, bool)):
                            payload[k] = v
                        elif isinstance(v, str):
                            payload[k] = redact_text(v, max_len=256)
                        else:
                            payload[k] = redact_value(v)

            if "event_name" not in payload:
                payload["event_name"] = "log_message"

            # Emit sanitized message only when meaningful & never include raw traceback in JSON
            msg = record.getMessage()
            if msg and msg != payload.get("event_name"):
                payload["message"] = redact_text(msg, max_len=300)

            return json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), default=str
            )
        except Exception:  # noqa: BLE001  # Logging formatter must never crash application code
            # Logging formatting MUST never crash application code or leak raw objects
            return (
                f'{{"timestamp":"{utc_iso_now()}","level":"ERROR","service":"{self.service}",'
                f'"event_name":"log_format_error","error_code":"LOG_FORMAT_FAILURE"}}'
            )


class PrivacySafeTextFormatter(logging.Formatter):
    """Readable development-only text formatter enforcing identical redaction rules."""

    def format(self, record: logging.LogRecord) -> str:
        try:
            rid = getattr(record, "request_id", None) or get_current_request_id() or "-"
            extra_fields = getattr(record, "safe_fields", None) or {}
            event = (
                extra_fields.get("event_name", "log_message")
                if isinstance(extra_fields, Mapping)
                else "log_message"
            )
            parts = [
                utc_iso_now(),
                record.levelname,
                f"event={event}",
                f"request_id={rid}",
            ]
            if isinstance(extra_fields, Mapping):
                for k, v in extra_fields.items():
                    if (
                        k in ALLOWED_LOG_FIELDS
                        and k not in ("event_name", "request_id")
                        and v is not None
                    ):
                        parts.append(f"{k}={redact_text(str(v), max_len=128)}")
            return " ".join(parts)
        except Exception:  # noqa: BLE001  # Logging formatter must never crash application code
            return f"{utc_iso_now()} ERROR event=log_format_error"


class SafeStreamHandler(logging.StreamHandler):
    """Failure-safe stream handler that tracks dropped events instead of raising on I/O failure."""

    def __init__(
        self, stream: TextIO | None = None, metrics: OperationalMetrics | None = None
    ) -> None:
        super().__init__(stream=stream or sys.stdout)
        self._metrics = metrics or METRICS

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            stream = self.stream
            if stream is None or getattr(stream, "closed", False):
                self._metrics.record_log_dropped()
                return
            stream.write(msg + self.terminator)
            self.flush()
            self._metrics.record_log_emitted()
        except Exception:  # noqa: BLE001  # Stream I/O errors must never crash application code
            self._metrics.record_log_dropped()


class _UvicornAccessPrivacyFilter(logging.Filter):
    """Strips query strings and redacts secrets if Uvicorn access logging is active."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.args, tuple) and len(record.args) >= 3:
                args_list = list(record.args)
                # Strip client IP and query string from standard uvicorn access log args:
                # (client_addr, method, full_path, http_version, status_code)
                args_list[0] = "[REDACTED_CLIENT]"
                if isinstance(args_list[2], str):
                    args_list[2] = redact_text(
                        args_list[2].split("?", 1)[0], max_len=128
                    )
                record.args = tuple(args_list)
            elif isinstance(record.msg, str):
                record.msg = redact_text(record.msg.split("?", 1)[0], max_len=200)
        except Exception:  # noqa: BLE001  # Privacy filter fails closed by dropping malformed log records
            return False
        return True


_LOGGING_LOCK = threading.Lock()
_ROOT_LOGGER_NAME = "human_exe"


def configure_logging(
    config: ObservabilityConfig | None = None,
    *,
    stream: TextIO | None = None,
    metrics: OperationalMetrics | None = None,
) -> logging.Logger:
    """Idempotently configure the `human_exe` logger hierarchy without touching unrelated loggers."""
    cfg = config or load_observability_config_from_env()
    cfg.validate()
    target_logger = logging.getLogger(_ROOT_LOGGER_NAME)
    with _LOGGING_LOCK:
        target_logger.setLevel(getattr(logging, cfg.log_level.upper(), logging.INFO))
        target_logger.propagate = False
        # Prevent duplicate handlers across repeated create_app() / restarts
        for existing in list(target_logger.handlers):
            target_logger.removeHandler(existing)

        handler = SafeStreamHandler(
            stream=stream or sys.stdout, metrics=metrics or METRICS
        )
        handler.set_name("human_exe_safe_handler")
        if cfg.log_format.lower() == "json":
            handler.setFormatter(
                PrivacySafeJSONFormatter(
                    service=cfg.service_name,
                    version=cfg.app_version,
                    environment=cfg.environment,
                )
            )
        else:
            handler.setFormatter(PrivacySafeTextFormatter())
        target_logger.addHandler(handler)

        # Attach idempotent privacy filter to uvicorn.access without replacing its handlers
        uv_access = logging.getLogger("uvicorn.access")
        if not any(
            isinstance(f, _UvicornAccessPrivacyFilter) for f in uv_access.filters
        ):
            uv_access.addFilter(_UvicornAccessPrivacyFilter())

    return target_logger


def get_logger(component: str) -> logging.Logger:
    """Return a child logger under `human_exe.*` inheriting the centralized safe handler."""
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{component}")


def log_event(
    event_name: str,
    *,
    level: str = "INFO",
    component: str = "api",
    request_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a single privacy-safe structured diagnostic event (never raises)."""
    try:
        logger = get_logger(component)
        lvl = getattr(logging, level.upper(), logging.INFO)
        if not logger.isEnabledFor(lvl):
            return
        safe_fields: dict[str, Any] = {"event_name": event_name, "component": component}
        for k, v in fields.items():
            if k in ALLOWED_LOG_FIELDS and v is not None:
                safe_fields[k] = v
        rid = request_id or get_current_request_id()
        logger.log(
            lvl, event_name, extra={"safe_fields": safe_fields, "request_id": rid}
        )
    except Exception:  # noqa: BLE001  # Structured logging helper must never raise into callers
        METRICS.record_log_dropped()


def log_audit_event(
    event_name: str,
    *,
    outcome: str = "success",
    component: str = "audit",
    level: str = "INFO",
    request_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a structured operational audit event (stdout JSON; NOT tamper-proof durable storage)."""
    log_event(
        event_name,
        level=level,
        component=component,
        request_id=request_id,
        outcome=outcome,
        **fields,
    )
