"""Pydantic schemas for local inference validation."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OutcomePair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    probability: float = Field(..., ge=0.0, le=1.0, description="Outcome probability in [0, 1]")
    payoff: float = Field(..., description="Outcome payoff (may be negative for losses)")

    @field_validator("probability", "payoff")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Value must be finite.")
        return float(v)


class GambleContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Feedback: Literal[0, 1] = Field(default=0, description="0 = no feedback, 1 = feedback")
    Amb: Literal[0, 1] = Field(default=0, description="0 = non-ambiguous, 1 = ambiguous")
    Block: int = Field(default=1, ge=1, le=20, description="Experimental block index")
    LotNumB: int = Field(default=1, ge=1, le=50, description="Number of lottery outcomes in B")
    LotShapeB: str = Field(default="-", max_length=16, description="Lottery shape descriptor for B")
    Corr: float = Field(default=0.0, ge=-1.0, le=1.0, description="Outcome correlation condition")


class RiskChoiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gamble_a: list[OutcomePair] = Field(..., min_length=1, max_length=50)
    gamble_b: list[OutcomePair] = Field(..., min_length=1, max_length=50)
    context: GambleContext = Field(default_factory=GambleContext)

    @model_validator(mode="after")
    def validate_probability_sums(self) -> "RiskChoiceRequest":
        sum_a = sum(o.probability for o in self.gamble_a)
        sum_b = sum(o.probability for o in self.gamble_b)
        if abs(sum_a - 1.0) > 1e-2:
            raise ValueError(f"gamble_a probabilities sum to {sum_a:.6f}, expected ~1.0")
        if abs(sum_b - 1.0) > 1e-2:
            raise ValueError(f"gamble_b probabilities sum to {sum_b:.6f}, expected ~1.0")
        return self


class RiskChoiceResponse(BaseModel):
    predicted_b_rate: float = Field(..., ge=0.0, le=1.0)
    predicted_a_rate: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_version: str
    prediction_scope: str
    key_features: dict[str, float]
    limitations: str
