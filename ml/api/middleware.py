"""Defensive FastAPI middleware: request correlation, body limits, security headers, rate limiting, metrics.

NOTE on InMemorySlidingWindowLimiter:
    Suitable for single-worker local development and testing ONLY.
    It does NOT share state across multiple API workers or containers.
    Implement the `RateLimiter` ABC against Redis/shared store for multi-worker production.
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from api.config import APISecurityConfig
from api.error_handlers import apply_security_headers, error_response
from src.observability import (
    METRICS,
    OperationalMetrics,
    log_event,
    reset_request_id,
    set_request_id,
    validate_or_generate_request_id,
)

_EXEMPT_RATE_LIMIT_PATHS = frozenset({"/health", "/live", "/ready"})


class RateLimiter(ABC):
    """Shared interface for single-worker or distributed backend rate limiters."""

    @abstractmethod
    def check(self, key: str, limit_per_minute: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""


class InMemorySlidingWindowLimiter(RateLimiter):
    """Thread-safe single-process sliding-window rate limiter (development/tests only)."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_keys = max_keys

    def check(self, key: str, limit_per_minute: int) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            if len(self._buckets) >= self._max_keys and key not in self._buckets:
                # Evict oldest idle bucket to bound memory growth
                self._buckets.pop(next(iter(self._buckets)))
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit_per_minute:
                retry_after = max(1, math.ceil(60.0 - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            return True, 0


def _normalized_route(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return request.url.path.split("?", 1)[0][:128]


class SecurityMiddleware(BaseHTTPMiddleware):
    """Applies validated request IDs, contextvars propagation, limits, security headers, and metrics."""

    def __init__(
        self,
        app,  # type: ignore[no-untyped-def]
        security_config: APISecurityConfig,
        rate_limiter: RateLimiter | None = None,
        *,
        enable_metrics: bool = True,
        slow_request_ms: float = 1000.0,
        metrics: OperationalMetrics | None = None,
    ) -> None:
        super().__init__(app)
        self.cfg = security_config
        self.rate_limiter = rate_limiter or InMemorySlidingWindowLimiter()
        self.enable_metrics = enable_metrics
        self.slow_request_ms = slow_request_ms
        self.metrics = metrics or METRICS

    def _client_key(self, request: Request) -> tuple[str, int]:
        user_hdr = request.headers.get("x-authenticated-user-id")
        if self.cfg.allow_dev_auth_header and user_hdr and user_hdr.strip():
            return f"user:{user_hdr.strip()[:64]}", self.cfg.rate_limit_user_per_min

        host = request.client.host if request.client else "unknown"
        if self.cfg.trust_forwarded_for:
            fwd = request.headers.get("x-forwarded-for")
            if fwd:
                host = fwd.split(",")[0].strip()
        return f"ip:{host}", self.cfg.rate_limit_public_per_min

    def _finalize_response(
        self, request: Request, response: Response, rid: str, start_ns: int
    ) -> Response:
        duration_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
        route = _normalized_route(request)
        if self.enable_metrics:
            self.metrics.record_http_request(response.status_code, duration_ms)

        hdrs: dict[str, str] = {}
        apply_security_headers(
            hdrs, rid, path=request.url.path, enable_hsts=self.cfg.enable_hsts
        )
        for k, v in hdrs.items():
            response.headers[k] = v

        # Avoid flooding logs with high-frequency liveness probes unless slow or failing
        is_slow = duration_ms >= self.slow_request_ms
        if route not in ("/live",) or is_slow or response.status_code >= 400:
            lvl = (
                "WARNING"
                if is_slow
                else ("ERROR" if response.status_code >= 500 else "INFO")
            )
            log_event(
                "http_request_completed",
                level=lvl,
                component="http",
                request_id=rid,
                method=request.method,
                route=route,
                status_code=response.status_code,
                duration_ms=duration_ms,
                slow_request=True if is_slow else None,
            )
        return response

    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        # Only honor client-supplied X-Request-ID when an explicitly trusted gateway is configured.
        # Untrusted public clients ALWAYS receive a fresh server-generated UUID hex to prevent log PII injection.
        raw_hdr = (
            request.headers.get("x-request-id")
            if self.cfg.trust_request_id_header
            else None
        )
        rid = validate_or_generate_request_id(raw_hdr)
        request.state.request_id = rid
        token = set_request_id(rid)
        start_ns = time.perf_counter_ns()
        if self.enable_metrics:
            self.metrics.inc_active_http()
        try:
            # Enforce Content-Length body size limit early
            cl = request.headers.get("content-length")
            if cl is not None:
                try:
                    if int(cl) > self.cfg.max_request_bytes:
                        resp = error_response(
                            413,
                            f"Request body exceeds maximum allowed size of {self.cfg.max_request_bytes} bytes.",
                            rid,
                            code="PAYLOAD_TOO_LARGE",
                            path=request.url.path,
                            enable_hsts=self.cfg.enable_hsts,
                        )
                        return self._finalize_response(request, resp, rid, start_ns)
                except ValueError:
                    resp = error_response(
                        400,
                        "Invalid Content-Length header.",
                        rid,
                        path=request.url.path,
                        enable_hsts=self.cfg.enable_hsts,
                    )
                    return self._finalize_response(request, resp, rid, start_ns)

            # Also guard actual body bytes for chunked/unlabeled requests
            if request.method in ("POST", "PUT", "PATCH"):
                body = await request.body()
                if len(body) > self.cfg.max_request_bytes:
                    resp = error_response(
                        413,
                        f"Request body exceeds maximum allowed size of {self.cfg.max_request_bytes} bytes.",
                        rid,
                        code="PAYLOAD_TOO_LARGE",
                        path=request.url.path,
                        enable_hsts=self.cfg.enable_hsts,
                    )
                    return self._finalize_response(request, resp, rid, start_ns)

            # Rate limiting (exempts /health, /live, /ready so orchestration probes aren't starved)
            if (
                self.cfg.rate_limit_enabled
                and request.url.path not in _EXEMPT_RATE_LIMIT_PATHS
            ):
                bucket_key, limit = self._client_key(request)
                allowed, retry_after = self.rate_limiter.check(bucket_key, limit)
                if not allowed:
                    resp = error_response(
                        429,
                        "Rate limit exceeded. Please retry later.",
                        rid,
                        code="RATE_LIMIT_EXCEEDED",
                        headers={"Retry-After": str(retry_after)},
                        path=request.url.path,
                        enable_hsts=self.cfg.enable_hsts,
                    )
                    return self._finalize_response(request, resp, rid, start_ns)

            response: Response = await call_next(request)
            return self._finalize_response(request, response, rid, start_ns)
        except Exception as exc:  # noqa: BLE001  # Top-level request boundary returns sanitized 500 envelope
            # Guard early middleware failures with sanitized envelope, request ID & security headers
            log_event(
                "middleware_exception",
                level="ERROR",
                component="http",
                request_id=rid,
                method=request.method,
                route=_normalized_route(request),
                status_code=500,
                error_code="INTERNAL_ERROR",
                reason=type(exc).__name__,
            )
            resp = error_response(
                500,
                "An unexpected internal error occurred.",
                rid,
                code="INTERNAL_ERROR",
                path=request.url.path,
                enable_hsts=self.cfg.enable_hsts,
            )
            return self._finalize_response(request, resp, rid, start_ns)
        finally:
            if self.enable_metrics:
                self.metrics.dec_active_http()
            reset_request_id(token)
