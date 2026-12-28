"""Local FastAPI inference service for HUMAN.EXE (localhost only, no training endpoints)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from api.schemas import (
    HealthResponse,
    PersonalityProfileRequest,
    PersonalizedChoiceRequest,
    PersonalizedChoiceResponse,
)
from src.inference.predictor import RiskChoicePredictor
from src.inference.schemas import RiskChoiceRequest, RiskChoiceResponse
from src.models.personalized_choice import MODEL_STATUS_NO_DATA, PersonalizedChoiceModel
from src.profiling.personality_scoring import (
    build_default_ipip_placeholder_spec,
    score_questionnaire,
)

_STATE: dict[str, Any] = {
    "risk_predictor": None,
    "personalized_model": PersonalizedChoiceModel(),
    "ipip_spec": build_default_ipip_placeholder_spec(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained artifacts once during application startup."""
    try:
        _STATE["risk_predictor"] = RiskChoicePredictor()
    except FileNotFoundError:
        _STATE["risk_predictor"] = None
    yield


app = FastAPI(
    title="HUMAN.EXE Local ML Inference API",
    version="1.0.0",
    description=(
        "Local-only inference interface for HUMAN.EXE. "
        "Aggregate risky-choice predictions are research/internal prototypes only."
    ),
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pred: RiskChoicePredictor | None = _STATE["risk_predictor"]
    return HealthResponse(
        status="ok",
        risk_choice_model_loaded=bool(pred is not None and pred.is_loaded),
        personalized_model_status=MODEL_STATUS_NO_DATA,
        version="1.0.0",
    )


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    pred: RiskChoicePredictor | None = _STATE["risk_predictor"]
    return {
        "models": [
            {
                "id": "risk-choice-aggregate-v1",
                "scope": "aggregate_risky_choice_rate_prediction",
                "loaded": bool(pred is not None and pred.is_loaded),
                "model_name": pred.bundle.get("model_name") if (pred and pred.bundle) else None,
                "licensing_status": pred.metadata.get("licensing_status") if pred else None,
            },
            {
                "id": "personalized-choice-v1",
                "scope": "individual_preference_modelling",
                "loaded": True,
                "status": MODEL_STATUS_NO_DATA,
            },
            {
                "id": "personality-scoring-ipip-v0",
                "scope": "deterministic_questionnaire_scoring",
                "loaded": True,
                "verification_status": _STATE["ipip_spec"].verification_status,
            },
        ]
    }


@app.get("/v1/models/risk-choice/metadata")
def risk_choice_metadata() -> dict[str, Any]:
    pred: RiskChoicePredictor | None = _STATE["risk_predictor"]
    if pred is None or not pred.is_loaded:
        raise HTTPException(status_code=503, detail="Risk choice model artifact is not loaded.")
    return pred.metadata


@app.post("/v1/predict/risk-choice", response_model=RiskChoiceResponse)
def predict_risk_choice(req: RiskChoiceRequest) -> RiskChoiceResponse:
    pred: RiskChoicePredictor | None = _STATE["risk_predictor"]
    if pred is None or not pred.is_loaded:
        raise HTTPException(status_code=503, detail="Risk choice model artifact is not loaded.")
    try:
        result = pred.predict_request(req)
        return RiskChoiceResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/predict/personalized-choice", response_model=PersonalizedChoiceResponse)
def predict_personalized_choice(req: PersonalizedChoiceRequest) -> PersonalizedChoiceResponse:
    model: PersonalizedChoiceModel = _STATE["personalized_model"]
    try:
        if req.stated_questionnaire_prior:
            model.set_questionnaire_prior(req.pseudonymous_user_id, req.stated_questionnaire_prior)
        result = model.predict(
            pseudonymous_user_id=req.pseudonymous_user_id,
            option_a_features=req.option_a_features,
            option_b_features=req.option_b_features,
        )
        result["disclaimer"] = (
            "Individual personalized model is AWAITING_CONSENTED_USER_DATA. "
            "Cold-start outputs are heuristic preference scores, not calibrated probabilities."
        )
        return PersonalizedChoiceResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/profile/personality")
def profile_personality(req: PersonalityProfileRequest) -> dict[str, Any]:
    try:
        return score_questionnaire(
            responses=req.responses,
            spec=_STATE["ipip_spec"],
            corrections=req.corrections,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
