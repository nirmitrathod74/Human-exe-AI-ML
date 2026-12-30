"""Aggregate risky-choice inference routes (minimized metadata & privacy-safe errors)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from src.inference.predictor import RiskChoicePredictor
from src.inference.schemas import RiskChoiceRequest, RiskChoiceResponse
from src.observability import log_event, redact_text

_SAFE_METADATA_KEYS = (
    "model_name",
    "model_version",
    "prediction_scope",
    "n_features",
    "licensing_status",
    "limitations",
)


def build_risk_router(state: dict[str, Any]) -> APIRouter:
    router = APIRouter(tags=["risk-choice"])

    @router.get("/v1/models/risk-choice/metadata")
    def risk_choice_metadata() -> dict[str, Any]:
        pred: RiskChoicePredictor | None = state["risk_predictor"]
        if pred is None or not pred.is_loaded:
            raise HTTPException(
                status_code=503, detail="Risk choice model artifact is not loaded."
            )
        raw = pred.metadata
        return {k: raw[k] for k in _SAFE_METADATA_KEYS if k in raw}

    @router.post("/v1/predict/risk-choice", response_model=RiskChoiceResponse)
    def predict_risk_choice(req: RiskChoiceRequest) -> RiskChoiceResponse:
        pred: RiskChoicePredictor | None = state["risk_predictor"]
        if pred is None or not pred.is_loaded:
            log_event(
                "model_unavailable",
                level="ERROR",
                component="inference",
                model_id="risk_choice_v1",
                error_code="MODEL_UNAVAILABLE",
            )
            raise HTTPException(
                status_code=503, detail="Risk choice model artifact is not loaded."
            )
        try:
            return RiskChoiceResponse(**pred.predict_request_bounded(req))
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=redact_text(str(exc), max_len=160)
            ) from exc

    return router
