"""Environment-based security, CORS, rate-limit, and HTTP configuration for HUMAN.EXE API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes")


def _parse_csv_env(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class APISecurityConfig:
    """Centralized, fail-closed security configuration."""

    environment: str = "development"
    cors_allowed_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )
    cors_allow_credentials: bool = True
    cors_allowed_methods: tuple[str, ...] = (
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    )
    cors_allowed_headers: tuple[str, ...] = (
        "Authorization",
        "Content-Type",
        "Idempotency-Key",
        "X-Request-ID",
        "X-Authenticated-User-Id",
    )
    trusted_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "testserver")
    max_request_bytes: int = 262_144  # 256 KB
    max_outcomes_per_gamble: int = 50
    max_pagination_limit: int = 100
    default_pagination_limit: int = 50
    rate_limit_enabled: bool = True
    rate_limit_public_per_min: int = 120
    rate_limit_user_per_min: int = 60
    trust_forwarded_for: bool = False
    trust_request_id_header: bool = False
    inference_max_concurrency: int = 4
    inference_max_queue: int = 32
    inference_queue_timeout_s: float = 2.0
    docs_enabled: bool = True
    allow_dev_auth_header: bool = True
    enable_hsts: bool = False
    extra_notes: dict[str, str] = field(default_factory=dict)

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    def validate(self) -> None:
        if self.cors_allow_credentials and "*" in self.cors_allowed_origins:
            raise ValueError(
                "Insecure CORS configuration: wildcard origin '*' cannot be combined with allow_credentials=True."
            )
        if self.is_production and self.allow_dev_auth_header:
            raise ValueError(
                "Insecure auth configuration: dev auth header override MUST be disabled in production."
            )
        if self.max_request_bytes < 1024:
            raise ValueError("max_request_bytes must be >= 1024.")
        if self.rate_limit_public_per_min < 1 or self.rate_limit_user_per_min < 1:
            raise ValueError("Rate limits must be >= 1 request per minute.")
        if self.inference_max_concurrency < 1:
            raise ValueError("inference_max_concurrency must be >= 1.")
        if self.inference_max_queue < 0:
            raise ValueError("inference_max_queue must be >= 0.")
        if self.inference_queue_timeout_s <= 0:
            raise ValueError("inference_queue_timeout_s must be > 0.")


def load_security_config_from_env() -> APISecurityConfig:
    """Load security config from environment with secure production defaults."""
    env = os.getenv("HUMAN_EXE_ENV", "development").strip().lower()
    is_prod = env == "production"
    default_origins = (
        [] if is_prod else ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    origins = tuple(_parse_csv_env("HUMAN_EXE_CORS_ORIGINS", default_origins))
    hosts = tuple(
        _parse_csv_env(
            "HUMAN_EXE_TRUSTED_HOSTS", ["localhost", "127.0.0.1", "testserver"]
        )
    )

    cfg = APISecurityConfig(
        environment=env,
        cors_allowed_origins=origins,
        cors_allow_credentials=_parse_bool_env(
            "HUMAN_EXE_CORS_CREDENTIALS", bool(origins)
        ),
        trusted_hosts=hosts,
        max_request_bytes=int(os.getenv("HUMAN_EXE_MAX_REQUEST_BYTES", "262144")),
        rate_limit_enabled=_parse_bool_env("HUMAN_EXE_RATE_LIMIT_ENABLED", True),
        rate_limit_public_per_min=int(
            os.getenv("HUMAN_EXE_RATE_LIMIT_PUBLIC_PER_MIN", "120")
        ),
        rate_limit_user_per_min=int(
            os.getenv("HUMAN_EXE_RATE_LIMIT_USER_PER_MIN", "60")
        ),
        trust_forwarded_for=_parse_bool_env("HUMAN_EXE_TRUST_PROXY_HEADERS", False),
        trust_request_id_header=_parse_bool_env(
            "HUMAN_EXE_TRUST_REQUEST_ID_HEADER", False
        ),
        inference_max_concurrency=int(
            os.getenv("HUMAN_EXE_INFERENCE_MAX_CONCURRENCY", "4")
        ),
        inference_max_queue=int(os.getenv("HUMAN_EXE_INFERENCE_MAX_QUEUE", "32")),
        inference_queue_timeout_s=float(
            os.getenv("HUMAN_EXE_INFERENCE_QUEUE_TIMEOUT_S", "2.0")
        ),
        docs_enabled=_parse_bool_env("HUMAN_EXE_DOCS_ENABLED", not is_prod),
        allow_dev_auth_header=False
        if is_prod
        else _parse_bool_env("HUMAN_EXE_ALLOW_DEV_AUTH_HEADER", True),
        enable_hsts=is_prod and _parse_bool_env("HUMAN_EXE_ENABLE_HSTS", True),
    )
    cfg.validate()
    return cfg
