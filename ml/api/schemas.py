"""Hardened Pydantic request/response schemas for the HUMAN.EXE FastAPI service (Issue 03)."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from src.features.preference_features import BEHAVIOURAL_DIMENSIONS

_VALID_DIMS = frozenset(BEHAVIOURAL_DIMENSIONS)


def _validate_dimension_map(
    raw: dict[str, object],
    *,
    allow_none: bool,
    min_val: float,
    max_val: float,
    field_name: str,
) -> dict[str, float | None]:
    if len(raw) > len(_VALID_DIMS):
        raise ValueError(f"{field_name} contains too many dimensions.")
    cleaned: dict[str, float | None] = {}
    for k, v in raw.items():
        if k not in _VALID_DIMS:
            raise ValueError(f"Unsupported behavioural dimension: {k!r}")
        if v is None:
            if not allow_none:
                raise ValueError(f"{field_name}[{k!r}] cannot be null.")
            cleaned[k] = None
            continue
        if isinstance(v, bool):
            raise ValueError(f"{field_name}[{k!r}] must be numeric, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        if not isinstance(v, (int, float)):
            raise ValueError(f"{field_name}[{k!r}] must be numeric.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{field_name}[{k!r}] must be finite.")
        if fv < min_val or fv > max_val:
            raise ValueError(
                f"{field_name}[{k!r}] must lie within [{min_val}, {max_val}]."
            )
        cleaned[k] = fv
    return cleaned


def _validate_likert_map(
    raw: dict[str, object], *, allow_none: bool, field_name: str
) -> dict[str, int | float | None]:
    if len(raw) > 60:
        raise ValueError(f"{field_name} exceeds maximum item count.")
    cleaned: dict[str, int | float | None] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip() or len(k) > 32:
            raise ValueError(f"Invalid item identifier in {field_name}.")
        if v is None:
            if not allow_none:
                raise ValueError(f"{field_name} correction value cannot be null.")
            cleaned[k] = None
            continue
        if isinstance(v, bool):
            raise ValueError(f"{field_name} response cannot be boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        if isinstance(v, float):
            if not math.isfinite(v) or not v.is_integer():
                raise ValueError(
                    f"{field_name} responses must be finite integers in [1, 5]."
                )
            iv = int(v)
        elif isinstance(v, int):
            iv = v
        else:
            raise ValueError(f"{field_name} responses must be integers in [1, 5].")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        if iv < 1 or iv > 5:
            raise ValueError(f"{field_name} responses must be within [1, 5].")
        cleaned[k] = iv
    return cleaned


class PersonalizedChoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pseudonymous_user_id: str = Field(..., min_length=1, max_length=128)
    option_a_features: dict[str, float | None]
    option_b_features: dict[str, float | None]
    stated_questionnaire_prior: dict[str, float] | None = None

    @field_validator("option_a_features", "option_b_features", mode="before")
    @classmethod
    def check_option_features(cls, v: object, info) -> dict[str, float | None]:  # type: ignore[no-untyped-def]
        if not isinstance(v, dict):
            raise ValueError("Option features must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return _validate_dimension_map(
            v,
            allow_none=True,
            min_val=0.0,
            max_val=1.0,
            field_name=info.field_name or "features",
        )

    @field_validator("stated_questionnaire_prior", mode="before")
    @classmethod
    def check_prior(cls, v: object) -> dict[str, float] | None:
        if v is None:
            return None
        if not isinstance(v, dict):
            raise ValueError("stated_questionnaire_prior must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        out = _validate_dimension_map(
            v,
            allow_none=False,
            min_val=-1.0,
            max_val=1.0,
            field_name="stated_questionnaire_prior",
        )
        return {k: float(val) for k, val in out.items() if val is not None}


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

    @field_validator("responses", mode="before")
    @classmethod
    def check_responses(cls, v: object) -> dict[str, int | float | None]:
        if not isinstance(v, dict):
            raise ValueError("responses must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return _validate_likert_map(v, allow_none=True, field_name="responses")

    @field_validator("corrections", mode="before")
    @classmethod
    def check_corrections(cls, v: object) -> dict[str, int | float] | None:
        if v is None:
            return None
        if not isinstance(v, dict):
            raise ValueError("corrections must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        out = _validate_likert_map(v, allow_none=False, field_name="corrections")
        return {k: val for k, val in out.items() if val is not None}


class PreferencesUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stated_weights: dict[str, float]

    @field_validator("stated_weights", mode="before")
    @classmethod
    def check_weights(cls, v: object) -> dict[str, float]:
        if not isinstance(v, dict):
            raise ValueError("stated_weights must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        out = _validate_dimension_map(
            v, allow_none=False, min_val=-1.0, max_val=1.0, field_name="stated_weights"
        )
        return {k: float(val) for k, val in out.items() if val is not None}


class DecisionSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision_id: str = Field(..., min_length=1, max_length=128)
    scenario_id: str = Field(..., min_length=1, max_length=128)
    option_a_features: dict[str, float | None]
    option_b_features: dict[str, float | None]
    actual_choice: Literal["A", "B", "SKIPPED"]
    assistance_shown: bool = False
    personal_training_consent: bool = False
    shared_training_consent: bool = False

    @field_validator("option_a_features", "option_b_features", mode="before")
    @classmethod
    def check_option_features(cls, v: object, info) -> dict[str, float | None]:  # type: ignore[no-untyped-def]
        if not isinstance(v, dict):
            raise ValueError("Option features must be a mapping.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return _validate_dimension_map(
            v,
            allow_none=True,
            min_val=0.0,
            max_val=1.0,
            field_name=info.field_name or "features",
        )


class DecisionCorrectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actual_choice: Literal["A", "B", "SKIPPED"]
    personal_training_consent: bool = False


class ConsentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_storage: StrictBool = False
    personal_training: StrictBool = False
    shared_training: StrictBool = False
    behavioural_analysis: StrictBool = False
    consent_version: str = Field(default="1.0", min_length=1, max_length=32)


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_version: int = Field(..., ge=1, le=100_000)

    @field_validator("target_version", mode="before")
    @classmethod
    def reject_bool_version(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("target_version must be an integer, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return v


class HealthResponse(BaseModel):
    status: str
    risk_choice_model_loaded: bool
    personalized_model_status: str
    database_status: str = "unconfigured"
    database_schema_ready: bool = False
    version: str
