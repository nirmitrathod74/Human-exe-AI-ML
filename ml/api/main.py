"""Modular, security-hardened, observable FastAPI inference service for HUMAN.EXE (Issues 03 & 05).

Preserves full route, dependency-override, and schema compatibility with existing
tests while adding centralized JSON structured logging, request correlation,
bounded metrics, and safe operational lifecycle events.
"""

from collections.abc import Generator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import (
    DisconnectionError,
    InterfaceError,
    OperationalError,
)
from sqlalchemy.exc import TimeoutError as SATimeoutError
from sqlalchemy.orm import Session

from api.config import APISecurityConfig, load_security_config_from_env
from api.dependencies import AuthProvider, get_authenticated_user_id
from api.error_handlers import register_error_handlers
from api.middleware import RateLimiter, SecurityMiddleware
from api.routes.health import build_health_router
from api.routes.personal import build_personal_router
from api.routes.personality import build_personality_router
from api.routes.risk import build_risk_router
from api.schemas import (
    ConsentUpdateRequest,
    DecisionCorrectRequest,
    DecisionSubmitRequest,
    PreferencesUpdateRequest,
    RollbackRequest,
)
from src.db.persistent_engine import PersistentPersonalizationService
from src.db.session import DatabaseManager, DatabaseUnavailableError
from src.inference.predictor import RiskChoicePredictor
from src.models.registry import LocalModelRegistry
from src.observability import (
    APP_VERSION,
    METRICS,
    ObservabilityConfig,
    configure_logging,
    load_observability_config_from_env,
    log_audit_event,
    log_event,
)
from src.profiling.personality_scoring_v2 import load_verified_ipip50_spec

__all__ = [
    "ConsentUpdateRequest",
    "DecisionCorrectRequest",
    "DecisionSubmitRequest",
    "PreferencesUpdateRequest",
    "RollbackRequest",
    "app",
    "create_app",
    "get_authenticated_user_id",
]


def _db_unavailable(
    detail: str = "Persistent database is unavailable.",
) -> HTTPException:
    return HTTPException(status_code=503, detail=detail)


def create_app(
    database_url: str | None = None,
    ipip_config_path: str | None = None,
    security_config: APISecurityConfig | None = None,
    auth_provider: AuthProvider | None = None,
    rate_limiter: RateLimiter | None = None,
    observability_config: ObservabilityConfig | None = None,
) -> FastAPI:
    """Application factory owning one shared DatabaseManager, logger config, and loaded ML artifacts."""
    sec_cfg = security_config or load_security_config_from_env()
    sec_cfg.validate()

    obs_cfg = observability_config or load_observability_config_from_env(
        environment=sec_cfg.environment
    )
    obs_cfg.validate()
    configure_logging(obs_cfg)

    ipip_spec = None
    ipip_error_code: str | None = None
    try:
        ipip_spec = (
            load_verified_ipip50_spec(ipip_config_path)
            if ipip_config_path is not None
            else load_verified_ipip50_spec()
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ipip_spec = None
        # Store only safe exception class name (never raw paths or config text)
        ipip_error_code = type(exc).__name__
        log_event(
            "capability_unavailable",
            level="WARNING",
            component="personality",
            error_code="INVALID_IPIP_CONFIG",
            reason=ipip_error_code,
        )

    state: dict[str, Any] = {
        "risk_predictor": None,
        "db_manager": DatabaseManager(database_url=database_url),
        "registry": LocalModelRegistry(),
        "ipip_spec": ipip_spec,
        "ipip_error": ipip_error_code,
        "security_config": sec_cfg,
        "observability_config": obs_cfg,
        "metrics": METRICS,
        "auth_provider": auth_provider,
    }

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        try:
            state["risk_predictor"] = RiskChoicePredictor(
                max_concurrency=sec_cfg.inference_max_concurrency,
                max_queue=sec_cfg.inference_max_queue,
                queue_timeout_s=sec_cfg.inference_queue_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001  # Degrade readiness (503) without crashing API on model load failure
            # Missing or corrupted model artifact degrades readiness (503) without crashing API
            state["risk_predictor"] = None
            log_event(
                "model_load_failed",
                level="ERROR",
                component="inference",
                model_id="risk_choice_v1",
                error_code="MODEL_UNAVAILABLE",
                reason=type(exc).__name__,
            )
        log_audit_event(
            "app_startup",
            outcome="success",
            component="lifecycle",
            model_id="risk_choice_v1" if state["risk_predictor"] is not None else None,
        )
        try:
            yield
        finally:
            pred: RiskChoicePredictor | None = state.get("risk_predictor")
            if pred is not None:
                pred.release()
            state["registry"].release_cache()
            dbm: DatabaseManager = state["db_manager"]
            dbm.dispose()
            log_audit_event("app_shutdown", outcome="success", component="lifecycle")

    app_instance = FastAPI(
        title="HUMAN.EXE Local ML Inference API",
        version=APP_VERSION,
        description="Security-hardened, privacy-safe observable inference & personalization API for HUMAN.EXE.",
        lifespan=lifespan,
        docs_url="/docs" if sec_cfg.docs_enabled else None,
        redoc_url="/redoc" if sec_cfg.docs_enabled else None,
        openapi_url="/openapi.json" if sec_cfg.docs_enabled else None,
    )
    app_instance.state.ml_state = state

    # Middleware: CORS (explicit origins only) + security/rate-limit/body-limit/request-id/metrics
    if sec_cfg.cors_allowed_origins:
        app_instance.add_middleware(
            CORSMiddleware,
            allow_origins=list(sec_cfg.cors_allowed_origins),
            allow_credentials=sec_cfg.cors_allow_credentials,
            allow_methods=list(sec_cfg.cors_allowed_methods),
            allow_headers=list(sec_cfg.cors_allowed_headers),
        )
    app_instance.add_middleware(
        SecurityMiddleware,
        security_config=sec_cfg,
        rate_limiter=rate_limiter,
        enable_metrics=obs_cfg.enable_metrics,
        slow_request_ms=obs_cfg.slow_request_ms,
        metrics=METRICS,
    )
    register_error_handlers(app_instance)

    def get_db() -> Generator[Session, None, None]:
        dbm: DatabaseManager = state["db_manager"]
        try:
            yield from dbm.session_scope()
        except DatabaseUnavailableError as exc:
            raise _db_unavailable(
                "Persistent database is not configured or unavailable."
            ) from exc
        except (
            OperationalError,
            InterfaceError,
            SATimeoutError,
            DisconnectionError,
        ) as exc:
            raise _db_unavailable("Persistent database error occurred.") from exc

    def get_personalization_service(
        db: Annotated[Session, Depends(get_db)],
    ) -> PersistentPersonalizationService:
        return PersistentPersonalizationService(session=db)

    app_instance.state.get_db = get_db
    app_instance.state.get_personalization_service = get_personalization_service

    app_instance.include_router(build_health_router(state))
    app_instance.include_router(build_risk_router(state))
    app_instance.include_router(build_personality_router(state))
    app_instance.include_router(build_personal_router(get_personalization_service))
    return app_instance


app = create_app()
