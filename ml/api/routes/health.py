"""Health, liveness, readiness, and minimized model registry routes (Issue 05)."""

from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.schemas import HealthResponse
from src.db.session import DatabaseManager
from src.inference.predictor import RiskChoicePredictor
from src.models.personalized_choice import MODEL_STATUS_NO_DATA
from src.observability import APP_VERSION

# Short TTL cache prevents health/readiness probes from exhausting DB pool connections
_PROBE_CACHE_TTL_S = 2.0


def build_health_router(state: dict[str, Any]) -> APIRouter:
    router = APIRouter(tags=["health"])
    probe_lock = threading.Lock()
    probe_cache: dict[str, Any] = {
        "ts": 0.0,
        "db_ok": False,
        "db_status": "unconfigured",
        "schema_ok": False,
    }

    def _cached_db_status() -> tuple[bool, str, bool]:
        dbm: DatabaseManager = state["db_manager"]
        if not dbm.is_configured:
            return False, "unconfigured", False
        now = time.monotonic()
        with probe_lock:
            if (now - probe_cache["ts"]) < _PROBE_CACHE_TTL_S:
                return (
                    probe_cache["db_ok"],
                    probe_cache["db_status"],
                    probe_cache["schema_ok"],
                )
        db_ok, db_status = dbm.health_check()
        schema_ok = dbm.schema_ready() if db_ok else False
        safe_status = (
            "connected"
            if db_ok
            else ("unconfigured" if db_status == "unconfigured" else "unavailable")
        )
        with probe_lock:
            probe_cache["ts"] = now
            probe_cache["db_ok"] = db_ok
            probe_cache["db_status"] = safe_status
            probe_cache["schema_ok"] = schema_ok
        return db_ok, safe_status, schema_ok

    @router.get("/live")
    def liveness() -> dict[str, str]:
        """Lightweight liveness probe: NO database queries, NO ML inference, NO expensive checks."""
        return {"status": "alive", "version": APP_VERSION}

    @router.get("/ready")
    def readiness() -> JSONResponse:
        """Readiness probe distinguishing required dependencies from optional capabilities."""
        pred: RiskChoicePredictor | None = state["risk_predictor"]
        dbm: DatabaseManager = state["db_manager"]
        risk_ready = bool(pred is not None and pred.is_loaded)
        db_ok, safe_db_status, schema_ok = _cached_db_status()

        # If a DB URL is configured, require connectivity + schema readiness.
        # Optional capabilities (e.g., CPC18, GoEmotions, HBD-1) NEVER block API readiness.
        db_required_ok = True if not dbm.is_configured else (db_ok and schema_ok)
        ready = risk_ready and db_required_ok
        body = {
            "status": "ready" if ready else "degraded",
            "required": {
                "risk_choice_model_loaded": risk_ready,
                "database_status": safe_db_status,
                "database_schema_ready": schema_ok,
            },
            "optional": {
                "ipip_personality_loaded": state["ipip_spec"] is not None,
                "personalized_model_status": MODEL_STATUS_NO_DATA,
            },
            "version": APP_VERSION,
        }
        return JSONResponse(status_code=200 if ready else 503, content=body)

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Backward-compatible public health endpoint exposing safe status tokens only."""
        pred: RiskChoicePredictor | None = state["risk_predictor"]
        _, safe_db_status, schema_ok = _cached_db_status()
        return HealthResponse(
            status="ok",
            risk_choice_model_loaded=bool(pred is not None and pred.is_loaded),
            personalized_model_status=MODEL_STATUS_NO_DATA,
            database_status=safe_db_status,
            database_schema_ready=schema_ok,
            version=APP_VERSION,
        )

    @router.get("/v1/models")
    def list_models() -> dict[str, Any]:
        pred: RiskChoicePredictor | None = state["risk_predictor"]
        db_ok, safe_db_status, _ = _cached_db_status()
        return {
            "models": [
                {
                    "id": "risk-choice-aggregate-v1",
                    "scope": "aggregate_risky_choice_rate_prediction",
                    "loaded": bool(pred is not None and pred.is_loaded),
                    "model_name": pred.bundle.get("model_name")
                    if (pred and pred.bundle)
                    else None,
                    "licensing_status": pred.metadata.get("licensing_status")
                    if pred
                    else None,
                },
                {
                    "id": "personalized-choice-v1",
                    "scope": "individual_preference_modelling_compat",
                    "loaded": db_ok,
                    "database_status": safe_db_status,
                    "status": MODEL_STATUS_NO_DATA,
                },
                {
                    "id": "personalized-choice-v2",
                    "scope": "individual_preference_modelling_persistent",
                    "loaded": db_ok,
                    "database_status": safe_db_status,
                    "status": MODEL_STATUS_NO_DATA,
                },
                {
                    "id": "personality-scoring-ipip-50",
                    "scope": "deterministic_questionnaire_scoring",
                    "loaded": state["ipip_spec"] is not None,
                    "scale_id": state["ipip_spec"].scale_id
                    if state["ipip_spec"] is not None
                    else None,
                    "scale_version": state["ipip_spec"].scale_version
                    if state["ipip_spec"] is not None
                    else None,
                    "verification_status": (
                        state["ipip_spec"].verification_status
                        if state["ipip_spec"] is not None
                        else "UNAVAILABLE_INVALID_CONFIG"
                    ),
                },
            ],
            "registry_entries": state["registry"].list_full_inventory(),
        }

    return router
