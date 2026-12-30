"""Hardened Pydantic schemas for local risk-choice inference validation (Issue 03)."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROB_SUM_TOL = 1e-6
MAX_ABS_PAYOFF = 1e9
ALLOWED_LOT_SHAPES = frozenset({"-", "0", "Symm", "L-skew", "R-skew", "UNKNOWN_AMB"})


def _reject_bool_and_nonfinite(v: object, field_name: str) -> float:
    if isinstance(v, bool):
        raise ValueError(f"{field_name} must be a number, not a boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
    if not isinstance(v, (int, float)):
        raise ValueError(f"{field_name} must be numeric.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{field_name} must be finite.")
    return fv


class OutcomePair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Outcome probability in [0, 1]"
    )
    payoff: float = Field(
        ..., description="Outcome payoff (may be negative for losses)"
    )

    @field_validator("probability", "payoff", mode="before")
    @classmethod
    def check_strict_finite(cls, v: object, info) -> float:  # type: ignore[no-untyped-def]
        fv = _reject_bool_and_nonfinite(v, info.field_name or "value")
        if info.field_name == "payoff" and abs(fv) > MAX_ABS_PAYOFF:
            raise ValueError(
                f"payoff magnitude exceeds supported bound ({MAX_ABS_PAYOFF:.0e})."
            )
        return fv


class GambleContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Feedback: Literal[0, 1] = Field(
        default=0, description="0 = no feedback, 1 = feedback"
    )
    Amb: Literal[0, 1] = Field(
        default=0, description="0 = non-ambiguous, 1 = ambiguous"
    )
    Block: int = Field(default=1, ge=1, le=20, description="Experimental block index")
    LotNumB: int = Field(
        default=1, ge=1, le=50, description="Number of lottery outcomes in B"
    )
    LotShapeB: str = Field(
        default="-", max_length=16, description="Lottery shape descriptor for B"
    )
    Corr: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Outcome correlation condition"
    )

    @field_validator("Feedback", "Amb", mode="before")
    @classmethod
    def reject_bool_flags(cls, v: object, info) -> object:  # type: ignore[no-untyped-def]
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be integer 0 or 1, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return v

    @field_validator("Block", "LotNumB", mode="before")
    @classmethod
    def reject_bool_ints(cls, v: object, info) -> object:  # type: ignore[no-untyped-def]
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} must be an integer, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for HTTP 422
        return v

    @field_validator("Corr", mode="before")
    @classmethod
    def check_corr(cls, v: object) -> float:
        return _reject_bool_and_nonfinite(v, "Corr")

    @field_validator("LotShapeB")
    @classmethod
    def check_lot_shape(cls, v: str) -> str:
        s = v.strip()
        if s not in ALLOWED_LOT_SHAPES:
            raise ValueError("Unsupported LotShapeB value.")
        return s


class RiskChoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gamble_a: list[OutcomePair] = Field(..., min_length=1, max_length=50)
    gamble_b: list[OutcomePair] = Field(..., min_length=1, max_length=50)
    context: GambleContext = Field(default_factory=GambleContext)

    @model_validator(mode="after")
    def validate_probability_sums(self) -> RiskChoiceRequest:
        sum_a = sum(o.probability for o in self.gamble_a)
        sum_b = sum(o.probability for o in self.gamble_b)
        if abs(sum_a - 1.0) > PROB_SUM_TOL:
            raise ValueError(
                f"gamble_a probabilities sum to {sum_a:.8f}, expected 1.0 (+/- {PROB_SUM_TOL})."
            )
        if abs(sum_b - 1.0) > PROB_SUM_TOL:
            raise ValueError(
                f"gamble_b probabilities sum to {sum_b:.8f}, expected 1.0 (+/- {PROB_SUM_TOL})."
            )
        return self


class RiskChoiceResponse(BaseModel):
    predicted_b_rate: float = Field(..., ge=0.0, le=1.0)
    predicted_a_rate: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_version: str
    prediction_scope: str
    key_features: dict[str, float]
    limitations: str
