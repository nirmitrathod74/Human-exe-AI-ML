"""Standardized, privacy-safe API error envelope & centralized exception handlers (Issues 03 & 05).

Maps domain exceptions cleanly without exposing stack traces, SQL statements,
database URLs, private paths, tokens, or echoed questionnaire/feature values.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import (
    DisconnectionError,
    IntegrityError,
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.exc import TimeoutError as SATimeoutError

from src.db.repository import ConcurrencyConflictError
from src.db.session import DatabaseUnavailableError
from src.inference.predictor import InferenceOverloadError
from src.models.registry import (
    ArtifactIntegrityError,
    LifecycleTransitionError,
    RegistryError,
    SchemaCompatibilityError,
)
from src.observability import get_current_request_id, log_event, redact_text

_STATUS_TO_CODE: dict[int, str] = {
    400: "INVALID_REQUEST",
    401: "AUTHENTICATION_REQUIRED",
    403: "PERMISSION_DENIED",
    404: "RESOURCE_NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMIT_EXCEEDED",
    500: "INTERNAL_ERROR",
    503: "SERVICE_UNAVAILABLE",
}

SENSITIVE_ROUTE_PREFIXES: tuple[str, ...] = (
    "/v1/predict/personalized-choice",
    "/v1/profile/",
    "/v1/consent",
    "/v1/decisions",
    "/v1/models/personal/",
)


def apply_security_headers(
    headers: dict[str, str],
    request_id: str,
    *,
    path: str = "",
    enable_hsts: bool = False,
) -> dict[str, str]:
    """Attach defensive HTTP security headers consistently on normal AND error responses."""
    headers["X-Request-ID"] = request_id
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "no-referrer"
    headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    if enable_hsts:
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if any(path.startswith(pref) for pref in SENSITIVE_ROUTE_PREFIXES):
        headers["Cache-Control"] = "no-store, private"
        headers["Pragma"] = "no-cache"
    return headers


def get_request_id(request: Request) -> str:
    ctx_rid = get_current_request_id()
    if ctx_rid:
        return ctx_rid
    rid = getattr(request.state, "request_id", None)
    if isinstance(rid, str) and rid:
        return rid
    return uuid.uuid4().hex


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return request.url.path.split("?", 1)[0][:128]


def error_response(
    status_code: int,
    message: str,
    request_id: str,
    code: str | None = None,
    headers: dict[str, str] | None = None,
    *,
    path: str = "",
    enable_hsts: bool = False,
) -> JSONResponse:
    err_code = code or _STATUS_TO_CODE.get(status_code, "API_ERROR")
    safe_msg = redact_text(message, max_len=240)
    hdrs = apply_security_headers(
        dict(headers) if headers else {},
        request_id,
        path=path,
        enable_hsts=enable_hsts,
    )
    payload: dict[str, Any] = {
        "error": {
            "code": err_code,
            "message": safe_msg,
            "request_id": request_id,
        }
    }
    return JSONResponse(status_code=status_code, content=payload, headers=hdrs)


def _hsts_flag(request: Request) -> bool:
    state = getattr(request.app.state, "ml_state", {})
    cfg = state.get("security_config")
    return bool(cfg.enable_hsts) if cfg is not None else False


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def _http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
        rid = get_request_id(request)
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed."
        hdrs = dict(exc.headers) if exc.headers else None
        # Log only 5xx server failures here (4xx already summarized by middleware)
        if exc.status_code >= 500:
            log_event(
                "http_server_error",
                level="ERROR",
                component="api",
                request_id=rid,
                method=request.method,
                route=_route_template(request),
                status_code=exc.status_code,
                error_code=_STATUS_TO_CODE.get(exc.status_code, "API_ERROR"),
            )
        return error_response(
            exc.status_code,
            msg,
            rid,
            headers=hdrs,
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        rid = get_request_id(request)
        # Never echo raw private input values (e.g., questionnaire answers or user vectors)
        sanitized_fields = []
        for err in exc.errors()[:10]:
            loc = ".".join(str(part) for part in err.get("loc", ()))
            etype = str(err.get("type", "invalid"))
            sanitized_fields.append(f"{loc}:{etype}" if loc else etype)
        summary = "Invalid request payload."
        if sanitized_fields:
            summary = f"Invalid request payload ({', '.join(sanitized_fields[:5])})."
        return error_response(
            422,
            summary,
            rid,
            code="VALIDATION_ERROR",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(DatabaseUnavailableError)
    async def _db_unavail_handler(
        request: Request, exc: DatabaseUnavailableError
    ) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "database_unavailable",
            level="ERROR",
            component="database",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="DATABASE_UNAVAILABLE",
        )
        return error_response(
            503,
            "Persistent database is temporarily unavailable.",
            rid,
            code="DATABASE_UNAVAILABLE",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(IntegrityError)
    async def _integrity_db_handler(
        request: Request, exc: IntegrityError
    ) -> JSONResponse:
        rid = get_request_id(request)
        return error_response(
            409,
            "Database integrity conflict; please verify request state and retry.",
            rid,
            code="CONFLICT",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(OperationalError)
    @app.exception_handler(InterfaceError)
    @app.exception_handler(SATimeoutError)
    @app.exception_handler(DisconnectionError)
    async def _db_transient_handler(
        request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "database_unavailable",
            level="ERROR",
            component="database",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="DATABASE_UNAVAILABLE",
            reason=type(exc).__name__,
        )
        return error_response(
            503,
            "Persistent database is temporarily unavailable.",
            rid,
            code="DATABASE_UNAVAILABLE",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(SQLAlchemyError)
    async def _sqlalchemy_handler(
        request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        rid = get_request_id(request)
        # Non-transient SQLAlchemy errors (e.g. ProgrammingError, DataError) are internal defects -> 500
        log_event(
            "database_internal_error",
            level="ERROR",
            component="database",
            request_id=rid,
            route=_route_template(request),
            status_code=500,
            error_code="INTERNAL_ERROR",
            reason=type(exc).__name__,
        )
        return error_response(
            500,
            "An unexpected internal error occurred.",
            rid,
            code="INTERNAL_ERROR",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(InferenceOverloadError)
    async def _overload_handler(
        request: Request, exc: InferenceOverloadError
    ) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "inference_overloaded",
            level="WARNING",
            component="inference",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="SERVICE_UNAVAILABLE",
        )
        return error_response(
            503,
            "Inference service is temporarily overloaded. Please retry shortly.",
            rid,
            code="SERVICE_UNAVAILABLE",
            headers={"Retry-After": "1"},
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(ConcurrencyConflictError)
    async def _concurrency_handler(
        request: Request, exc: ConcurrencyConflictError
    ) -> JSONResponse:
        rid = get_request_id(request)
        return error_response(
            409,
            "Concurrent update conflict; please retry.",
            rid,
            code="CONFLICT",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(ArtifactIntegrityError)
    async def _integrity_handler(
        request: Request, exc: ArtifactIntegrityError
    ) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "model_integrity_failure",
            level="CRITICAL",
            component="registry",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="MODEL_INTEGRITY_ERROR",
        )
        return error_response(
            503,
            "Model artifact integrity verification failed.",
            rid,
            code="MODEL_INTEGRITY_ERROR",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(SchemaCompatibilityError)
    async def _schema_handler(
        request: Request, exc: SchemaCompatibilityError
    ) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "model_schema_mismatch",
            level="ERROR",
            component="registry",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="SCHEMA_MISMATCH",
        )
        return error_response(
            503,
            "Model schema is incompatible with the serving interface.",
            rid,
            code="SCHEMA_MISMATCH",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(LifecycleTransitionError)
    @app.exception_handler(RegistryError)
    async def _registry_handler(request: Request, exc: RegistryError) -> JSONResponse:
        rid = get_request_id(request)
        log_event(
            "model_unavailable",
            level="ERROR",
            component="registry",
            request_id=rid,
            route=_route_template(request),
            status_code=503,
            error_code="MODEL_UNAVAILABLE",
            reason=type(exc).__name__,
        )
        return error_response(
            503,
            "Prediction service is temporarily unavailable.",
            rid,
            code="MODEL_UNAVAILABLE",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )

    @app.exception_handler(Exception)
    async def _unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        rid = get_request_id(request)
        # Log ONLY exception type + request correlation (never raw message, body, or traceback)
        log_event(
            "unhandled_exception",
            level="ERROR",
            component="api",
            request_id=rid,
            method=request.method,
            route=_route_template(request),
            status_code=500,
            error_code="INTERNAL_ERROR",
            reason=type(exc).__name__,
        )
        return error_response(
            500,
            "An unexpected internal error occurred.",
            rid,
            code="INTERNAL_ERROR",
            path=request.url.path,
            enable_hsts=_hsts_flag(request),
        )
