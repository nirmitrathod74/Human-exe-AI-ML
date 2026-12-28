"""Pydantic request/response schemas for the local HUMAN.EXE FastAPI service."""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field

from src.inference.schemas import RiskChoiceRequest, RiskChoiceResponse


class PersonalizedChoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pseudonymous_user_id: str = Field(..., min_length=1, max_length=128)
    option_a_features: dict[str, float | None]
    option_b_features: dict[str, float | None]
    stated_questionnaire_prior: dict[str, float] | None = None


class PersonalizedChoiceResponse(BaseModel):
    pseudonymous_user_id: str
    score_choose_b: float = Field(..., ge=0.0, le=1.0)
    score_choose_a: float = Field(..., ge=0.0, le=1.0)
    output_type: str
    status: str
    evidence_count: int
    model_version: int
    missing_dimensions: list[str]
    disclaimer: str


class PersonalityProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    responses: dict[str, int | float | None]
    corrections: dict[str, int | float] | None = None


class HealthResponse(BaseModel):
    status: str
    risk_choice_model_loaded: bool
    personalized_model_status: str
    version: str
