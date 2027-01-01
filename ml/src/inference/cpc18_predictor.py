"""Production-oriented, stateless inference engine for the CPC18 Individual Risky-Choice model.

Standalone Python interface (independent of FastAPI, PostgreSQL, Node.js, and GPU):
    - Verifies artifact integrity strictly against the tracked release manifest before
      deserialization (canonical path confinement, symlink rejection, size, SHA-256,
      TOCTOU-safe byte loading, serializer allow-list).
    - Validates ensemble structure, member class mappings, fitted feature counts,
      exact non-negative normalized weights, calibration mode, and decision threshold.
    - Enforces strict Pydantic v2 pre-decision input contracts (rejecting booleans,
      NaN/Inf, invalid probabilities/shapes, post-decision current labels/outcomes,
      naive timestamps, hidden feedback exposure, duplicate/conflicting events,
      mixed users/sessions/conditions, unsorted or future chronology, and incomplete
      history).
    - Reproduces the exact 110-feature `extended110` schema online (41 context +
      48 temporal + 4 cold-start flags + 17 behavioural adaptation features) with
      ambiguity and hidden-feedback masking identical to training.
    - Performs pure predict-before-update stateless inference with zero cross-user
      mutable state and controlled CPU thread usage.
    - Preserves backward-compatible `ParticipantHistoryState` helpers using the exact
      same 110-feature engine.

Importing this module has zero model-loading, training, database, or network side effects.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    CPC18ContextError,
    build_cpc18_gamble_distribution,
    compute_cpc18_context_row,
)
from src.features.cpc18_temporal import (
    HISTORY_WINDOWS,
    VALID_CONDITIONS,
)
from src.inference.localization import (
    DEFAULT_LOCALE,
    localize_prediction_presentation,
)
from src.models.registry import (
    ArtifactIntegrityError,
    LocalModelRegistry,
    RegistryError,
    SchemaCompatibilityError,
    _safe_load_bytes_to_model,
    validate_feature_schema_match,
    verify_artifact_file,
)
from src.utils.calibration_math import (
    DEFAULT_PLATT_EPS,
    apply_platt_logit,
    check_calibrators_consistent,
    extract_platt_params,
    validate_calibrator_object,
    validate_probabilities_strict,
)
from src.utils.config import ML_ROOT

DEFAULT_MODEL_ID = "cpc18_individual_v1_candidate"
DEFAULT_RELEASE_MANIFEST = "configs/model_release_manifest.json"
DEFAULT_SCHEMA_VERSION = "cpc18_combined_v1.0.0_extended110"
DEFAULT_MAX_HISTORY_LENGTH = 749
DEFAULT_MAX_BATCH_SIZE = 256
MAX_ABS_PAYOFF = 1e9
PROB_TOL = 1e-6
WEIGHT_SUM_TOL = 1e-6
FP_BOUND_TOL = 1e-9

VALID_LOT_SHAPES: tuple[str, ...] = ("-", "Symm", "R-skew", "L-skew")
FORBIDDEN_PREDECISION_FIELDS: frozenset[str] = frozenset(
    {
        "B",
        "Button",
        "Payoff",
        "Forgone",
        "RT",
        "Apay",
        "Bpay",
        "actual_choice",
        "selected_choice",
        "choice_b",
        "payoff",
        "forgone",
        "displayed_payoff",
        "displayed_forgone",
        "rt",
        "response_time",
        "button",
    }
)

CPC18_EXTENDED_FEATURE_COLUMNS: tuple[str, ...] = (
    "smoothed_choice_b_rate_game",
    "smoothed_choice_b_rate_subj",
    "prev_win_stay_subj",
    "prev_lose_shift_subj",
    "hist_win_stay_rate_subj",
    "hist_lose_shift_rate_subj",
    "roll10_win_stay_rate_subj",
    "roll10_lose_shift_rate_subj",
    "prev_displayed_reward_diff_subj",
    "prev_displayed_reward_diff_pos_subj",
    "hist_displayed_reward_diff_mean_subj",
    "prev_chose_riskier_subj",
    "hist_risk_choice_rate_subj",
    "hist_certainty_pref_rate_subj",
    "hist_choice_b_rate_fb1_subj",
    "hist_choice_b_rate_fb0_subj",
    "prev_fb_x_prev_pay_subj",
)

EXPECTED_PREDICTION_LIMITATIONS: tuple[str, ...] = (
    "Trained solely on experimental risky-choice trials (CPC18) with previously represented games.",
    "Do not generalize predictions to career, relationship, financial, medical, or other real-world decisions.",
    "Output probabilities are statistical estimates, not guarantees, psychological diagnoses, or personality measurements.",
    "Model remains a research candidate; commercial deployment eligibility requires separate licence and governance review.",
)

EXPECTED_ENSEMBLE_MEMBERS: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")


# ---------------------------------------------------------------------------
# Typed error hierarchy (reusing registry error semantics)
# ---------------------------------------------------------------------------


class CPC18InferenceError(RuntimeError):
    """Base error for CPC18 inference failures."""


class CPC18ValidationError(CPC18InferenceError, ValueError):
    """Base error for invalid CPC18 inference inputs."""


class CPC18InvalidScenarioError(CPC18ValidationError):
    """Raised when the current pre-decision scenario fails validation."""


class CPC18UnsupportedLotteryError(CPC18InvalidScenarioError):
    """Raised when an option lottery definition is unsupported or malformed."""


class CPC18UnsupportedConditionError(CPC18InvalidScenarioError):
    """Raised when the experimental presentation condition is unsupported."""


class CPC18InvalidHistoryError(CPC18ValidationError):
    """Raised when historical decision events violate consistency or chronology."""


class CPC18IncompleteHistoryError(CPC18InvalidHistoryError):
    """Raised when a non-initial scenario lacks required prior history events."""


class CPC18FeedbackConsistencyError(CPC18InvalidHistoryError):
    """Raised when feedback visibility and displayed outcome fields conflict."""


class CPC18ArtifactError(CPC18InferenceError):
    """Raised when the model artifact is unavailable, closed, or ineligible."""


class CPC18InvalidModelOutputError(CPC18InferenceError):
    """Raised when component or ensemble model outputs violate probability invariants."""


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for ValidationError
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")  # noqa: TRY004  # Pydantic v2 requires ValueError for ValidationError
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite.")
    return fv


def _check_strict_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not boolean.")  # noqa: TRY004  # Pydantic v2 requires ValueError for ValidationError
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")  # noqa: TRY004  # Pydantic v2 requires ValueError for ValidationError
    return value


def _check_tz_aware(value: datetime | None, name: str) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware.")
    return value


def _mean_finite(values: Sequence[float]) -> float:
    total = 0.0
    count = 0
    for v in values:
        if math.isfinite(v):
            total += v
            count += 1
    return (total / count) if count > 0 else float("nan")


# ---------------------------------------------------------------------------
# Strict Pydantic v2 input & output contracts
# ---------------------------------------------------------------------------


class CPC18OptionSpec(BaseModel):
    """Exact CPC15/CPC18 lottery specification for Option A or Option B."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    high_payoff: float = Field(..., description="Primary/high outcome payoff H")
    prob_high: float = Field(..., description="Probability pH in [0, 1]")
    low_payoff: float = Field(..., description="Alternative/low outcome payoff L")
    lot_shape: Literal["-", "Symm", "R-skew", "L-skew"] = Field(
        default="-", description="Lottery shape descriptor"
    )
    lot_num: int = Field(
        default=1, ge=1, le=50, description="Number of lottery outcomes"
    )
    display_label: str | None = Field(
        default=None,
        max_length=256,
        description="Optional localized presentation label (NEVER enters model features)",
    )

    @field_validator("high_payoff", "low_payoff", mode="before")
    @classmethod
    def _val_payoff(cls, v: object, info) -> float:  # type: ignore[no-untyped-def]
        fv = _check_finite_number(v, info.field_name or "payoff")
        if abs(fv) > MAX_ABS_PAYOFF:
            raise ValueError(
                f"{info.field_name} magnitude exceeds supported bound ({MAX_ABS_PAYOFF:.0e})."
            )
        return fv

    @field_validator("prob_high", mode="before")
    @classmethod
    def _val_prob(cls, v: object) -> float:
        fv = _check_finite_number(v, "prob_high")
        if fv < -PROB_TOL or fv > 1.0 + PROB_TOL:
            raise ValueError("prob_high must lie within [0, 1].")
        if fv < 0.0:
            return 0.0
        if fv > 1.0:
            return 1.0
        return fv

    @field_validator("lot_num", mode="before")
    @classmethod
    def _val_lot_num(cls, v: object) -> int:
        return _check_strict_int(v, "lot_num")

    @model_validator(mode="after")
    def _val_distribution(self) -> CPC18OptionSpec:
        if self.lot_shape == "-" and self.lot_num != 1:
            raise ValueError("lot_num must be 1 when lot_shape is '-'.")
        if self.lot_shape != "-" and self.lot_num < 2:
            raise ValueError(
                f"lot_num must be >= 2 when lot_shape is {self.lot_shape!r}."
            )
        # Validate exact CPC18 discrete distribution mass & finiteness
        build_cpc18_gamble_distribution(
            self.high_payoff,
            self.prob_high,
            self.low_payoff,
            self.lot_shape,
            self.lot_num,
        )
        return self

    def signature(self) -> tuple[float, float, float, str, int]:
        return (
            float(self.high_payoff),
            float(self.prob_high),
            float(self.low_payoff),
            str(self.lot_shape),
            int(self.lot_num),
        )


class CPC18Scenario(BaseModel):
    """Pre-decision input contract for a single CPC18 trial.

    Identifiers (`participant_id`, `session_id`, `game_id`) are used exclusively
    for validation, isolation, and history scoping — NEVER as predictive features.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    participant_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    game_id: int = Field(..., ge=1, le=100_000)
    condition: Literal["ByProb", "ByFB"]
    game_order: int = Field(..., ge=1, le=100)
    trial_position: int = Field(..., ge=1, le=100)
    experimental_block: int = Field(..., ge=1, le=20)
    feedback_available: Literal[0, 1]
    ambiguity: Literal[0, 1]
    correlation: float = Field(default=0.0)
    option_a: CPC18OptionSpec
    option_b: CPC18OptionSpec
    presentation_order: Literal["AB", "BA"] = Field(
        default="AB",
        description="Visual order on screen (NEVER alters canonical option A/B identity)",
    )
    timestamp: datetime | None = None

    @field_validator(
        "game_id",
        "game_order",
        "trial_position",
        "experimental_block",
        "feedback_available",
        "ambiguity",
        mode="before",
    )
    @classmethod
    def _val_int_fields(cls, v: object, info) -> int:  # type: ignore[no-untyped-def]
        return _check_strict_int(v, info.field_name or "integer_field")

    @field_validator("correlation", mode="before")
    @classmethod
    def _val_corr(cls, v: object) -> float:
        fv = _check_finite_number(v, "correlation")
        if fv < -1.0 or fv > 1.0:
            raise ValueError("correlation must lie within [-1.0, 1.0].")
        return fv

    @field_validator("timestamp")
    @classmethod
    def _val_ts(cls, v: datetime | None) -> datetime | None:
        return _check_tz_aware(v, "timestamp")

    @property
    def chrono_phase(self) -> int:
        return int(self.feedback_available) if self.condition == "ByFB" else 0

    @property
    def chrono_key(self) -> tuple[int, int, int]:
        return (self.chrono_phase, int(self.game_order), int(self.trial_position))

    def to_context_row(self) -> dict[str, Any]:
        """Convert validated scenario into the exact dict consumed by `compute_cpc18_context_row`."""
        return {
            "Ha": self.option_a.high_payoff,
            "pHa": self.option_a.prob_high,
            "La": self.option_a.low_payoff,
            "LotShapeA": self.option_a.lot_shape,
            "LotNumA": self.option_a.lot_num,
            "Hb": self.option_b.high_payoff,
            "pHb": self.option_b.prob_high,
            "Lb": self.option_b.low_payoff,
            "LotShapeB": self.option_b.lot_shape,
            "LotNumB": self.option_b.lot_num,
            "Amb": int(self.ambiguity),
            "Corr": float(self.correlation),
            "Feedback": int(self.feedback_available),
            "block": int(self.experimental_block),
        }

    def game_signature(self) -> tuple[Any, ...]:
        return (
            int(self.game_order),
            self.option_a.signature(),
            self.option_b.signature(),
            int(self.ambiguity),
            float(self.correlation),
        )


class CPC18HistoricalDecision(BaseModel):
    """Completed historical CPC18 decision strictly preceding the current trial."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(..., min_length=1, max_length=128)
    participant_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    game_id: int = Field(..., ge=1, le=100_000)
    condition: Literal["ByProb", "ByFB"]
    game_order: int = Field(..., ge=1, le=100)
    trial_position: int = Field(..., ge=1, le=100)
    experimental_block: int = Field(..., ge=1, le=20)
    feedback_available: Literal[0, 1]
    ambiguity: Literal[0, 1]
    correlation: float = Field(default=0.0)
    option_a: CPC18OptionSpec
    option_b: CPC18OptionSpec
    selected_choice: Literal["A", "B"]
    displayed_payoff: float | None = None
    displayed_forgone: float | None = None
    timestamp: datetime | None = None

    @field_validator(
        "game_id",
        "game_order",
        "trial_position",
        "experimental_block",
        "feedback_available",
        "ambiguity",
        mode="before",
    )
    @classmethod
    def _val_int_fields(cls, v: object, info) -> int:  # type: ignore[no-untyped-def]
        return _check_strict_int(v, info.field_name or "integer_field")

    @field_validator("correlation", mode="before")
    @classmethod
    def _val_corr(cls, v: object) -> float:
        fv = _check_finite_number(v, "correlation")
        if fv < -1.0 or fv > 1.0:
            raise ValueError("correlation must lie within [-1.0, 1.0].")
        return fv

    @field_validator("displayed_payoff", "displayed_forgone", mode="before")
    @classmethod
    def _val_optional_payoff(cls, v: object, info) -> float | None:  # type: ignore[no-untyped-def]
        if v is None:
            return None
        fv = _check_finite_number(v, info.field_name or "displayed_outcome")
        if abs(fv) > MAX_ABS_PAYOFF:
            raise ValueError(
                f"{info.field_name} magnitude exceeds supported bound ({MAX_ABS_PAYOFF:.0e})."
            )
        return fv

    @field_validator("timestamp")
    @classmethod
    def _val_ts(cls, v: datetime | None) -> datetime | None:
        return _check_tz_aware(v, "timestamp")

    @model_validator(mode="after")
    def _val_feedback_consistency(self) -> CPC18HistoricalDecision:
        if self.feedback_available == 0:
            if self.displayed_payoff is not None or self.displayed_forgone is not None:
                raise CPC18FeedbackConsistencyError(
                    "displayed_payoff and displayed_forgone must be None when feedback_available is 0."
                )
        elif self.displayed_payoff is None:
            raise CPC18FeedbackConsistencyError(
                "displayed_payoff is required when feedback_available is 1."
            )
        return self

    @property
    def choice_b(self) -> int:
        return 1 if self.selected_choice == "B" else 0

    @property
    def chrono_phase(self) -> int:
        return int(self.feedback_available) if self.condition == "ByFB" else 0

    @property
    def chrono_key(self) -> tuple[int, int, int]:
        return (self.chrono_phase, int(self.game_order), int(self.trial_position))

    def to_context_row(self) -> dict[str, Any]:
        return {
            "Ha": self.option_a.high_payoff,
            "pHa": self.option_a.prob_high,
            "La": self.option_a.low_payoff,
            "LotShapeA": self.option_a.lot_shape,
            "LotNumA": self.option_a.lot_num,
            "Hb": self.option_b.high_payoff,
            "pHb": self.option_b.prob_high,
            "Lb": self.option_b.low_payoff,
            "LotShapeB": self.option_b.lot_shape,
            "LotNumB": self.option_b.lot_num,
            "Amb": int(self.ambiguity),
            "Corr": float(self.correlation),
            "Feedback": int(self.feedback_available),
            "block": int(self.experimental_block),
        }

    def game_signature(self) -> tuple[Any, ...]:
        return (
            int(self.game_order),
            self.option_a.signature(),
            self.option_b.signature(),
            int(self.ambiguity),
            float(self.correlation),
        )


class CPC18PredictionResult(BaseModel):
    """Strongly typed, JSON-serializable CPC18 pre-decision prediction output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    model_version: str
    feature_schema_version: str
    probability_a: float = Field(..., ge=0.0, le=1.0)
    probability_b: float = Field(..., ge=0.0, le=1.0)
    predicted_choice: Literal["A", "B"]
    decision_threshold: float = Field(..., gt=0.0, lt=1.0)
    history_count: int = Field(..., ge=0)
    within_game_history_count: int = Field(..., ge=0)
    cold_start: bool
    prediction_scope: str = "experimental_risky_choice"
    deployment_status: str = "CANDIDATE"
    research_only: bool = True
    presentation_locale: str = DEFAULT_LOCALE
    effective_locale: str = DEFAULT_LOCALE
    locale_fallback_used: bool = False
    translation_status: str = "PRIMARY_AUTHORED"
    predicted_option_label: str = "Option A"
    summary_text: str = ""
    limitations: tuple[str, ...] = EXPECTED_PREDICTION_LIMITATIONS


# ---------------------------------------------------------------------------
# Input coercion & strict history consistency verification
# ---------------------------------------------------------------------------


def _coerce_scenario(raw: CPC18Scenario | dict[str, Any]) -> CPC18Scenario:
    if isinstance(raw, CPC18Scenario):
        # Re-validate to defeat Pydantic v2 model_copy(update=...) bypasses on root or nested fields
        payload = raw.model_dump()
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise CPC18InvalidScenarioError(
            "current_scenario must be a CPC18Scenario or mapping."
        )
    forbidden_present = sorted(set(payload.keys()) & FORBIDDEN_PREDECISION_FIELDS)
    if forbidden_present:
        raise CPC18InvalidScenarioError(
            f"Forbidden post-decision field(s) rejected in pre-decision scenario: {forbidden_present}"
        )
    try:
        return CPC18Scenario.model_validate(payload)
    except ValidationError as exc:
        msg = str(exc)
        if (
            "lot_shape" in msg
            or "lot_num" in msg
            or "prob_high" in msg
            or "Gamble" in msg
        ):
            raise CPC18UnsupportedLotteryError(
                f"Invalid lottery specification: {exc.errors()[0]['msg']}"
            ) from exc
        if "condition" in msg:
            raise CPC18UnsupportedConditionError(
                f"Unsupported condition: {exc.errors()[0]['msg']}"
            ) from exc
        raise CPC18InvalidScenarioError(
            f"Invalid CPC18 scenario: {exc.errors()[0]['msg']}"
        ) from exc


def _coerce_history_event(
    raw: CPC18HistoricalDecision | dict[str, Any], index: int
) -> CPC18HistoricalDecision:
    if isinstance(raw, CPC18HistoricalDecision):
        # Re-validate to defeat Pydantic v2 model_copy(update=...) bypasses on root or nested fields
        payload = raw.model_dump()
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise CPC18InvalidHistoryError(
            f"history[{index}] must be a CPC18HistoricalDecision or mapping."
        )
    try:
        return CPC18HistoricalDecision.model_validate(payload)
    except CPC18FeedbackConsistencyError:
        raise
    except ValidationError as exc:
        err = exc.errors()[0]
        msg = str(err.get("msg", "validation error"))
        if "feedback" in msg.lower() or "displayed_" in str(err.get("loc", "")):
            raise CPC18FeedbackConsistencyError(f"history[{index}]: {msg}") from exc
        raise CPC18InvalidHistoryError(f"history[{index}]: {msg}") from exc


def _validate_history_against_scenario(
    scenario: CPC18Scenario,
    history: Sequence[CPC18HistoricalDecision | dict[str, Any]] | None,
    *,
    max_history_length: int,
) -> list[CPC18HistoricalDecision]:
    if history is None:
        events_raw: list[CPC18HistoricalDecision | dict[str, Any]] = []
    elif isinstance(history, (str, bytes, dict)):
        raise CPC18InvalidHistoryError(
            "history must be a sequence of historical decisions or None."
        )
    else:
        events_raw = list(history)

    if len(events_raw) > max_history_length:
        raise CPC18InvalidHistoryError(
            f"history length ({len(events_raw)}) exceeds maximum supported bound ({max_history_length})."
        )

    events = [_coerce_history_event(ev, i) for i, ev in enumerate(events_raw)]

    # Genuine cold start requires being at the very first chronological trial
    if not events:
        if scenario.chrono_key != (0, 1, 1):
            raise CPC18IncompleteHistoryError(
                "Missing required prior history for non-initial chronological position "
                f"(condition={scenario.condition}, phase={scenario.chrono_phase}, "
                f"game_order={scenario.game_order}, trial_position={scenario.trial_position})."
            )
        return []

    seen_events: dict[str, CPC18HistoricalDecision] = {}
    seen_chrono: set[tuple[int, int, int]] = set()
    game_sigs: dict[int, tuple[Any, ...]] = {
        scenario.game_id: scenario.game_signature()
    }
    order_to_game: dict[int, int] = {scenario.game_order: scenario.game_id}

    prev_key: tuple[int, int, int] | None = None
    prev_ts: datetime | None = None
    cur_key = scenario.chrono_key

    # Track per-(phase, game_order) trial sets for contiguity/completeness checks
    phase_order_trials: dict[tuple[int, int], set[int]] = {}
    same_game_same_phase_trials: set[int] = set()
    same_game_phase0_trials: set[int] = set()

    for idx, ev in enumerate(events):
        # 1. Strict participant / session / condition isolation
        if ev.participant_id != scenario.participant_id:
            raise CPC18InvalidHistoryError(
                f"history[{idx}] mixes participant IDs (cross-user contamination rejected)."
            )
        if ev.session_id != scenario.session_id:
            raise CPC18InvalidHistoryError(
                f"history[{idx}] mixes session IDs (cross-session contamination rejected)."
            )
        if ev.condition != scenario.condition:
            raise CPC18InvalidHistoryError(
                f"history[{idx}] condition {ev.condition!r} conflicts with scenario condition {scenario.condition!r}."
            )

        # 2. Duplicate / conflicting event_id detection
        if ev.event_id in seen_events:
            if seen_events[ev.event_id] == ev:
                raise CPC18InvalidHistoryError(
                    f"Duplicate event_id detected in history at index {idx}."
                )
            raise CPC18InvalidHistoryError(
                f"Conflicting duplicate event_id detected in history at index {idx}."
            )
        seen_events[ev.event_id] = ev

        # 3. Game definition and order consistency
        if ev.game_id in game_sigs and game_sigs[ev.game_id] != ev.game_signature():
            raise CPC18InvalidHistoryError(
                f"history[{idx}] conflicts with lottery/order definition for game_id={ev.game_id}."
            )
        game_sigs[ev.game_id] = ev.game_signature()

        if (
            ev.game_order in order_to_game
            and order_to_game[ev.game_order] != ev.game_id
        ):
            raise CPC18InvalidHistoryError(
                f"history[{idx}] maps game_order={ev.game_order} to conflicting game_id values."
            )
        order_to_game[ev.game_order] = ev.game_id

        # 4. Strict chronological validity (no current, future, duplicate, or out-of-order events)
        ekey = ev.chrono_key
        if ekey in seen_chrono:
            raise CPC18InvalidHistoryError(
                f"Duplicate chronological position {ekey} detected in history at index {idx}."
            )
        if ekey >= cur_key:
            raise CPC18InvalidHistoryError(
                f"history[{idx}] chronological position {ekey} is not strictly before current position {cur_key}."
            )
        if prev_key is not None and ekey <= prev_key:
            raise CPC18InvalidHistoryError(
                f"history[{idx}] chronological position {ekey} is out of order after {prev_key}."
            )
        seen_chrono.add(ekey)
        prev_key = ekey

        # 5. Timestamp monotonicity (when timestamps are supplied)
        if ev.timestamp is not None:
            if prev_ts is not None and ev.timestamp < prev_ts:
                raise CPC18InvalidHistoryError(
                    f"history[{idx}] timestamp precedes an earlier chronological event."
                )
            if scenario.timestamp is not None and ev.timestamp > scenario.timestamp:
                raise CPC18InvalidHistoryError(
                    f"history[{idx}] timestamp occurs after the current scenario timestamp."
                )
            prev_ts = ev.timestamp

        # 6. Collect trial sets for completeness validation
        po_key = (ev.chrono_phase, ev.game_order)
        phase_order_trials.setdefault(po_key, set()).add(ev.trial_position)
        if ev.game_id == scenario.game_id:
            if ev.chrono_phase == scenario.chrono_phase:
                same_game_same_phase_trials.add(ev.trial_position)
            elif ev.chrono_phase == 0:
                same_game_phase0_trials.add(ev.trial_position)

    # 7. History completeness checks (do not silently accept gapped/partial histories)
    if scenario.condition == "ByProb":
        expected_orders = set(range(1, scenario.game_order))
        present_prior_orders = {
            o for (ph, o) in phase_order_trials if ph == 0 and o < scenario.game_order
        }
        if present_prior_orders != expected_orders:
            raise CPC18IncompleteHistoryError(
                f"Missing prior game(s) in ByProb history before game_order={scenario.game_order}."
            )
        for o in expected_orders:
            tset = phase_order_trials[(0, o)]
            if tset != set(range(1, max(tset) + 1)):
                raise CPC18IncompleteHistoryError(
                    f"Incomplete trial sequence for prior game_order={o} in ByProb history."
                )
        expected_cur_trials = set(range(1, scenario.trial_position))
        if same_game_same_phase_trials != expected_cur_trials:
            raise CPC18IncompleteHistoryError(
                f"Incomplete within-game history for game_id={scenario.game_id} before trial_position={scenario.trial_position}."
            )
    else:
        # ByFB: phase 0 precedes phase 1
        if scenario.chrono_phase == 0:
            expected_orders = set(range(1, scenario.game_order))
            present_prior = {
                o
                for (ph, o) in phase_order_trials
                if ph == 0 and o < scenario.game_order
            }
            if present_prior != expected_orders:
                raise CPC18IncompleteHistoryError(
                    f"Missing prior game(s) in ByFB no-feedback phase before game_order={scenario.game_order}."
                )
            for o in expected_orders:
                tset = phase_order_trials[(0, o)]
                if tset != set(range(1, max(tset) + 1)):
                    raise CPC18IncompleteHistoryError(
                        f"Incomplete no-feedback trials for game_order={o} in ByFB history."
                    )
            expected_cur_trials = set(range(1, scenario.trial_position))
            if same_game_same_phase_trials != expected_cur_trials:
                raise CPC18IncompleteHistoryError(
                    f"Incomplete within-game ByFB no-feedback history before trial_position={scenario.trial_position}."
                )
        else:
            phase0_orders = {o for (ph, o) in phase_order_trials if ph == 0}
            if not phase0_orders:
                raise CPC18IncompleteHistoryError(
                    "ByFB feedback-phase scenario requires prior no-feedback phase history."
                )
            if scenario.game_order not in phase0_orders:
                raise CPC18IncompleteHistoryError(
                    f"ByFB feedback-phase history missing no-feedback trials for game_order={scenario.game_order}."
                )
            for o in phase0_orders:
                tset = phase_order_trials[(0, o)]
                if tset != set(range(1, max(tset) + 1)):
                    raise CPC18IncompleteHistoryError(
                        f"Incomplete no-feedback trials for game_order={o} in ByFB history."
                    )
            expected_fb_orders = set(range(1, scenario.game_order))
            present_fb_prior = {
                o
                for (ph, o) in phase_order_trials
                if ph == 1 and o < scenario.game_order
            }
            if present_fb_prior != expected_fb_orders:
                raise CPC18IncompleteHistoryError(
                    f"Missing prior game(s) in ByFB feedback phase before game_order={scenario.game_order}."
                )
            for o in expected_fb_orders:
                tset = phase_order_trials[(1, o)]
                if tset != set(range(min(tset), max(tset) + 1)):
                    raise CPC18IncompleteHistoryError(
                        f"Incomplete feedback-phase trials for game_order={o} in ByFB history."
                    )
            # In ByFB phase 1, prior trials of the same game are phase0 (1..m) + phase1 (m+1..t-1)
            combined_same_game = same_game_phase0_trials | same_game_same_phase_trials
            expected_cur_trials = set(range(1, scenario.trial_position))
            if combined_same_game != expected_cur_trials:
                raise CPC18IncompleteHistoryError(
                    f"Incomplete within-game ByFB history for game_id={scenario.game_id} before trial_position={scenario.trial_position}."
                )

    return events


# ---------------------------------------------------------------------------
# Exact online 110-feature computation (bit-compatible with offline float32)
# ---------------------------------------------------------------------------


def _risk_and_certainty_flags(ctx: dict[str, float]) -> tuple[float, float, float]:
    """Derive observable risk-direction & certainty flags matching `cpc18_behavioral.py` on float32 ctx."""
    amb = float(np.float32(ctx["amb"]))
    a_std = float(np.float32(ctx["a_std"]))
    b_std = float(np.float32(ctx["b_std"]))
    a_cert = float(np.float32(ctx["a_is_certain"]))
    b_cert = float(np.float32(ctx["b_is_certain"]))

    if (
        amb == 0.0
        and math.isfinite(a_std)
        and math.isfinite(b_std)
        and abs(b_std - a_std) > 1e-9
    ):
        b_is_riskier = 1.0 if b_std > a_std else 0.0
    else:
        b_is_riskier = float("nan")

    one_cert = amb == 0.0 and ((a_cert == 1.0) ^ (b_cert == 1.0))
    return b_is_riskier, 1.0 if one_cert else 0.0, b_cert


def _compute_scope_temporal_from_arrays(
    choices: list[float],
    feedbacks: list[float],
    disp_payoffs: list[float],
    disp_forgone: list[float],
    disp_losses: list[float],
    scope: str,
) -> dict[str, float]:
    cnt = len(choices)
    # _prev_switch aligns with offline `tgrp["_prev_switch"]`: NaN for first 2 slots, then (b[i-1] != b[i-2])
    switches: list[float] = []
    if cnt >= 2:
        for i in range(1, cnt):
            switches.append(1.0 if choices[i] != choices[i - 1] else 0.0)

    out: dict[str, float] = {
        f"prior_trial_count_{scope}": float(cnt),
        f"prev_choice_b_{scope}": choices[-1] if cnt >= 1 else float("nan"),
        f"prev_feedback_{scope}": feedbacks[-1] if cnt >= 1 else float("nan"),
        f"prev_displayed_payoff_{scope}": disp_payoffs[-1]
        if cnt >= 1
        else float("nan"),
        f"prev_displayed_forgone_{scope}": disp_forgone[-1]
        if cnt >= 1
        else float("nan"),
        f"prev_displayed_loss_{scope}": disp_losses[-1] if cnt >= 1 else float("nan"),
        f"hist_choice_b_rate_{scope}": _mean_finite(choices),
        f"hist_displayed_payoff_mean_{scope}": _mean_finite(disp_payoffs),
        f"hist_choice_switch_rate_{scope}": _mean_finite(switches),
    }
    for w in HISTORY_WINDOWS:
        out[f"roll{w}_choice_b_rate_{scope}"] = _mean_finite(choices[-w:])
        out[f"roll{w}_displayed_payoff_mean_{scope}"] = _mean_finite(disp_payoffs[-w:])
        # Offline rolling window of size w covers the last (w - 1) switch slots when leading NaNs exist
        # Specifically: _prev_switch rows [0..cnt] are [NaN, NaN, sw_0, ..., sw_{cnt-2}]
        # Taking window w ending at index cnt selects sw_{max(0, cnt-w-1) .. cnt-2} -> last w items of switches!
        out[f"roll{w}_choice_switch_rate_{scope}"] = _mean_finite(switches[-w:])
    return out


def _build_online_extended110(
    scenario: CPC18Scenario,
    events: Sequence[CPC18HistoricalDecision],
) -> tuple[dict[str, float], int]:
    """Compute the exact 110-feature pre-decision dictionary matching offline training."""
    ctx_cur_raw = compute_cpc18_context_row(scenario.to_context_row())
    # Match offline float32 context rounding before feeding both feature dict & extended logic
    ctx_cur = {k: float(np.float32(v)) for k, v in ctx_cur_raw.items()}

    # Subject-level raw arrays (all strictly prior events)
    s_choices: list[float] = []
    s_fbs: list[float] = []
    s_pays: list[float] = []
    s_forgs: list[float] = []
    s_losses: list[float] = []

    # Game-level raw arrays (only strictly prior events for scenario.game_id)
    g_choices: list[float] = []
    g_fbs: list[float] = []
    g_pays: list[float] = []
    g_forgs: list[float] = []
    g_losses: list[float] = []

    # Extended behavioural shifted series (aligned with indices 0..k where index 0 is cold start NaN)
    # Using lists of length k for entries 1..k; index 0 is always NaN in offline pandas series.
    rd_s: list[float] = []
    rk_s: list[float] = []
    ct_s: list[float] = []
    b1_s: list[float] = []
    b0_s: list[float] = []
    game_risk_cache: dict[int, tuple[float, float, float]] = {}

    for ev in events:
        b_val = float(ev.choice_b)
        fb_val = float(ev.feedback_available)
        if ev.feedback_available == 1 and ev.displayed_payoff is not None:
            d_pay = float(ev.displayed_payoff)
            d_loss = 1.0 if d_pay < 0.0 else 0.0
            d_forg = (
                float(ev.displayed_forgone)
                if ev.displayed_forgone is not None
                else float("nan")
            )
        else:
            d_pay = float("nan")
            d_loss = float("nan")
            d_forg = float("nan")

        s_choices.append(b_val)
        s_fbs.append(fb_val)
        s_pays.append(d_pay)
        s_forgs.append(d_forg)
        s_losses.append(d_loss)

        if ev.game_id == scenario.game_id:
            g_choices.append(b_val)
            g_fbs.append(fb_val)
            g_pays.append(d_pay)
            g_forgs.append(d_forg)
            g_losses.append(d_loss)

        # Reward difference (payoff - forgone when visible)
        if math.isfinite(d_pay) and math.isfinite(d_forg):
            rd_s.append(d_pay - d_forg)
        else:
            rd_s.append(float("nan"))

        # Observable riskier / certainty choice flags memoized per game_id (ambiguity masked!)
        if ev.game_id not in game_risk_cache:
            ev_ctx = compute_cpc18_context_row(ev.to_context_row())
            game_risk_cache[ev.game_id] = _risk_and_certainty_flags(ev_ctx)
        b_is_riskier, one_cert, b_cert = game_risk_cache[ev.game_id]
        if math.isnan(b_is_riskier):
            rk_s.append(float("nan"))
        else:
            rk_s.append(b_val if b_is_riskier == 1.0 else (1.0 - b_val))

        if one_cert == 1.0:
            ct_s.append(b_val if b_cert == 1.0 else (1.0 - b_val))
        else:
            ct_s.append(float("nan"))

        b1_s.append(b_val if fb_val == 1.0 else float("nan"))
        b0_s.append(b_val if fb_val == 0.0 else float("nan"))

    n_subj = len(s_choices)
    n_game = len(g_choices)

    # Win-stay / lose-shift shifted series: at step j (for j in 0..n_subj), entry j uses (b_{j-1}, b_{j-2}, pay_{j-2})
    ws_series: list[float] = [float("nan")] * (n_subj + 1)
    ls_series: list[float] = [float("nan")] * (n_subj + 1)
    for j in range(2, n_subj + 1):
        same_prev = 1.0 if s_choices[j - 1] == s_choices[j - 2] else 0.0
        pay2 = s_pays[j - 2]
        if math.isfinite(pay2) and pay2 > 0.0:
            ws_series[j] = same_prev
        if math.isfinite(pay2) and pay2 < 0.0:
            ls_series[j] = 1.0 - same_prev

    # Build 48 temporal features
    temp_game = _compute_scope_temporal_from_arrays(
        g_choices, g_fbs, g_pays, g_forgs, g_losses, "game"
    )
    temp_subj = _compute_scope_temporal_from_arrays(
        s_choices, s_fbs, s_pays, s_forgs, s_losses, "subj"
    )

    out: dict[str, float] = dict(ctx_cur)
    out["trial_position"] = float(np.float32(scenario.trial_position))
    out["game_order"] = float(np.float32(scenario.game_order))
    out["experimental_block"] = float(np.float32(scenario.experimental_block))
    out["feedback_available"] = float(np.float32(scenario.feedback_available))
    out["chrono_phase"] = float(np.float32(scenario.chrono_phase))
    out["chrono_step"] = float(np.float32(n_subj + 1))

    for k, v in temp_game.items():
        out[k] = float(np.float32(v))
    for k, v in temp_subj.items():
        out[k] = float(np.float32(v))

    # 4 cold-start / prior-observation presence indicators
    out["has_prior_game_obs"] = 1.0 if n_game > 0 else 0.0
    out["has_prior_subj_obs"] = 1.0 if n_subj > 0 else 0.0
    out["has_prior_game_feedback"] = (
        1.0 if math.isfinite(out["hist_displayed_payoff_mean_game"]) else 0.0
    )
    out["has_prior_subj_feedback"] = (
        1.0 if math.isfinite(out["hist_displayed_payoff_mean_subj"]) else 0.0
    )

    # 17 extended behavioural-adaptation features (exact Beta(1, 1) smoothing & float32 cast)
    alpha, beta = 1.0, 1.0
    cum_b_g = sum(g_choices)
    cum_b_s = sum(s_choices)
    prev_rd = rd_s[-1] if n_subj >= 1 else float("nan")
    prev_rd_pos = (
        (1.0 if prev_rd > 0.0 else 0.0) if math.isfinite(prev_rd) else float("nan")
    )
    prev_fb = s_fbs[-1] if n_subj >= 1 else float("nan")
    prev_pay = s_pays[-1] if n_subj >= 1 else float("nan")
    prev_pay_zero = prev_pay if math.isfinite(prev_pay) else 0.0
    prev_fb_x_pay = prev_fb * prev_pay_zero if math.isfinite(prev_fb) else float("nan")

    ext_vals: dict[str, float] = {
        "smoothed_choice_b_rate_game": float(
            np.float32((cum_b_g + alpha) / (n_game + alpha + beta))
        ),
        "smoothed_choice_b_rate_subj": float(
            np.float32((cum_b_s + alpha) / (n_subj + alpha + beta))
        ),
        "prev_win_stay_subj": float(np.float32(ws_series[-1])),
        "prev_lose_shift_subj": float(np.float32(ls_series[-1])),
        "hist_win_stay_rate_subj": float(np.float32(_mean_finite(ws_series))),
        "hist_lose_shift_rate_subj": float(np.float32(_mean_finite(ls_series))),
        "roll10_win_stay_rate_subj": float(np.float32(_mean_finite(ws_series[-10:]))),
        "roll10_lose_shift_rate_subj": float(np.float32(_mean_finite(ls_series[-10:]))),
        "prev_displayed_reward_diff_subj": float(np.float32(prev_rd)),
        "prev_displayed_reward_diff_pos_subj": float(np.float32(prev_rd_pos)),
        "hist_displayed_reward_diff_mean_subj": float(np.float32(_mean_finite(rd_s))),
        "prev_chose_riskier_subj": float(
            np.float32(rk_s[-1] if n_subj >= 1 else float("nan"))
        ),
        "hist_risk_choice_rate_subj": float(np.float32(_mean_finite(rk_s))),
        "hist_certainty_pref_rate_subj": float(np.float32(_mean_finite(ct_s))),
        "hist_choice_b_rate_fb1_subj": float(np.float32(_mean_finite(b1_s))),
        "hist_choice_b_rate_fb0_subj": float(np.float32(_mean_finite(b0_s))),
        "prev_fb_x_prev_pay_subj": float(np.float32(prev_fb_x_pay)),
    }
    out.update(ext_vals)
    return out, n_game


# ---------------------------------------------------------------------------
# Backward-compatible mutable buffer (delegates to the exact same 110-feature core)
# ---------------------------------------------------------------------------


@dataclass
class ParticipantHistoryState:
    """Isolated per-participant sequential history buffer (backward-compatible helper)."""

    participant_id: str
    session_id: str = "default_session"
    events: list[CPC18HistoricalDecision] = field(default_factory=list)
    _seq: int = 0

    @property
    def subj_choices(self) -> list[float]:
        return [float(e.choice_b) for e in self.events]

    @property
    def chrono_step(self) -> int:
        return len(self.events)

    def build_temporal_dict(
        self,
        game_id: int,
        trial_position: int,
        game_order: int,
        experimental_block: int,
        feedback_available: int,
        chrono_phase: int = 0,
    ) -> dict[str, float]:
        dummy = CPC18Scenario(
            participant_id=self.participant_id,
            session_id=self.session_id,
            game_id=max(1, int(game_id)),
            condition="ByFB" if chrono_phase else "ByProb",
            game_order=max(1, int(game_order)),
            trial_position=max(1, int(trial_position)),
            experimental_block=max(1, int(experimental_block)),
            feedback_available=1 if int(feedback_available) == 1 else 0,
            ambiguity=0,
            correlation=0.0,
            option_a=CPC18OptionSpec(high_payoff=0.0, prob_high=1.0, low_payoff=0.0),
            option_b=CPC18OptionSpec(high_payoff=0.0, prob_high=1.0, low_payoff=0.0),
        )
        feats, _ = _build_online_extended110(dummy, self.events)
        return {
            k: v for k, v in feats.items() if k not in CPC18_CONTEXT_FEATURE_COLUMNS
        }

    def observe(
        self,
        game_id: int,
        actual_choice_b: int,
        feedback_available: int,
        payoff: float | None = None,
        forgone: float | None = None,
        *,
        context_row: dict[str, Any] | None = None,
    ) -> None:
        if actual_choice_b not in (0, 1):
            raise ValueError(f"actual_choice_b must be 0 or 1, got {actual_choice_b!r}")
        if feedback_available not in (0, 1):
            raise ValueError(
                f"feedback_available must be 0 or 1, got {feedback_available!r}"
            )
        self._seq += 1
        ctx = context_row or {}
        opt_a = CPC18OptionSpec(
            high_payoff=float(ctx.get("Ha", 0.0)),
            prob_high=float(ctx.get("pHa", 1.0)),
            low_payoff=float(ctx.get("La", 0.0)),
            lot_shape=str(ctx.get("LotShapeA", "-")),  # type: ignore[arg-type]
            lot_num=int(ctx.get("LotNumA", 1)),
        )
        opt_b = CPC18OptionSpec(
            high_payoff=float(ctx.get("Hb", 0.0)),
            prob_high=float(ctx.get("pHb", 1.0)),
            low_payoff=float(ctx.get("Lb", 0.0)),
            lot_shape=str(ctx.get("LotShapeB", "-")),  # type: ignore[arg-type]
            lot_num=int(ctx.get("LotNumB", 1)),
        )
        # Mask hidden feedback to None so strict historical contract holds
        d_pay = (
            float(payoff)
            if (
                feedback_available == 1
                and payoff is not None
                and math.isfinite(float(payoff))
            )
            else None
        )
        d_forg = (
            float(forgone)
            if (
                feedback_available == 1
                and forgone is not None
                and math.isfinite(float(forgone))
            )
            else None
        )
        if feedback_available == 1 and d_pay is None:
            d_pay = 0.0
        ev = CPC18HistoricalDecision(
            event_id=f"{self.participant_id}:{self._seq}",
            participant_id=self.participant_id,
            session_id=self.session_id,
            game_id=max(1, int(game_id)),
            condition=str(ctx.get("Condition", "ByProb")),  # type: ignore[arg-type]
            game_order=int(ctx.get("Order", 1)),
            trial_position=int(ctx.get("Trial", self._seq)),
            experimental_block=int(ctx.get("block", 1)),
            feedback_available=1 if feedback_available == 1 else 0,
            ambiguity=1 if int(ctx.get("Amb", 0)) == 1 else 0,
            correlation=float(ctx.get("Corr", 0.0)),
            option_a=opt_a,
            option_b=opt_b,
            selected_choice="B" if actual_choice_b == 1 else "A",
            displayed_payoff=d_pay,
            displayed_forgone=d_forg,
        )
        self.events.append(ev)

    def reset(self) -> None:
        self.events.clear()
        self._seq = 0


def initialize_participant_state(participant_id: str) -> ParticipantHistoryState:
    return ParticipantHistoryState(participant_id=str(participant_id))


def reset_participant_state(state: ParticipantHistoryState) -> ParticipantHistoryState:
    state.reset()
    return state


# ---------------------------------------------------------------------------
# Internal ensemble verification & safe probability validation
# ---------------------------------------------------------------------------


def _resolve_member_pos_class_idx(name: str, estimator: Any) -> int:
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        raise CPC18InvalidModelOutputError(
            f"Ensemble member '{name}' is missing classes_ mapping."
        )
    cls_list = list(classes)
    if len(cls_list) != 2 or 0 not in cls_list or 1 not in cls_list:
        raise CPC18InvalidModelOutputError(
            f"Ensemble member '{name}' has invalid binary classes_: {cls_list!r}"
        )
    return cls_list.index(1)


def _check_member_feature_count(name: str, estimator: Any, expected_n: int) -> None:
    n_in = getattr(estimator, "n_features_in_", None)
    if n_in is not None and int(n_in) > 0 and int(n_in) != expected_n:
        raise SchemaCompatibilityError(
            f"Member '{name}' expects {n_in} features, schema requires {expected_n}."
        )
    # CatBoost sometimes exposes n_features_in_==0; check feature_count_ / get_booster if present
    if callable(getattr(estimator, "get_booster", None)):
        b_nf = int(estimator.get_booster().num_features())
        if b_nf != expected_n:
            raise SchemaCompatibilityError(
                f"Member '{name}' booster expects {b_nf} features, schema requires {expected_n}."
            )


def _validate_ensemble_bundle(
    obj: Any,
    *,
    expected_n_features: int,
    max_threads: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, int]]:
    if not isinstance(obj, dict) or obj.get("type") != "weighted_ensemble":
        raise SchemaCompatibilityError(
            "CPC18 artifact must be a 'weighted_ensemble' bundle dict."
        )
    members = obj.get("members")
    weights = obj.get("weights")
    if not isinstance(members, dict) or not isinstance(weights, dict):
        raise SchemaCompatibilityError(
            "Ensemble bundle must contain 'members' and 'weights' dicts."
        )
    if not members or set(members.keys()) != set(weights.keys()):
        raise SchemaCompatibilityError(
            "Ensemble 'members' and 'weights' keys must be non-empty and match."
        )

    missing_members = set(EXPECTED_ENSEMBLE_MEMBERS) - set(members.keys())
    if missing_members:
        raise SchemaCompatibilityError(
            f"Ensemble bundle missing expected member(s): {sorted(missing_members)}"
        )

    validated_weights: dict[str, float] = {}
    pos_indices: dict[str, int] = {}
    for name in EXPECTED_ENSEMBLE_MEMBERS:
        est = members[name]
        if not callable(getattr(est, "predict_proba", None)):
            raise SchemaCompatibilityError(
                f"Ensemble member '{name}' lacks predict_proba()."
            )
        w_raw = weights[name]
        if isinstance(w_raw, bool) or not isinstance(w_raw, (int, float)):
            raise SchemaCompatibilityError(
                f"Ensemble weight for '{name}' must be numeric."
            )
        w = float(w_raw)
        if not math.isfinite(w) or w < 0.0:
            raise SchemaCompatibilityError(
                f"Ensemble weight for '{name}' must be finite and >= 0."
            )
        validated_weights[name] = w
        pos_indices[name] = _resolve_member_pos_class_idx(name, est)
        _check_member_feature_count(name, est, expected_n_features)

        # Control native CPU thread count & switch GPU-trained XGBoost to CPU for serving
        # (tree parameters remain bit-identical; eliminates CUDA/CPU DMatrix mismatch warning)
        if name == "xgboost":
            if (
                callable(getattr(est, "get_params", None))
                and callable(getattr(est, "set_params", None))
                and "n_jobs" in est.get_params()
            ):
                est.set_params(n_jobs=int(max_threads))
                if "device" in est.get_params():
                    est.set_params(device="cpu")
            if callable(getattr(est, "get_booster", None)):
                est.get_booster().set_param(
                    {"device": "cpu", "nthread": int(max_threads)}
                )

    w_sum = sum(validated_weights.values())
    if abs(w_sum - 1.0) > WEIGHT_SUM_TOL:
        raise SchemaCompatibilityError(
            f"Ensemble weights sum to {w_sum:.8f}, expected 1.0 within tolerance {WEIGHT_SUM_TOL}."
        )
    return members, validated_weights, pos_indices


def _validate_probs_strict(probs: Any, expected_len: int, label: str) -> np.ndarray:
    try:
        return validate_probabilities_strict(
            probs, expected_len=expected_len, label=label, bound_tol=FP_BOUND_TOL
        )
    except ValueError as exc:
        raise CPC18InvalidModelOutputError(str(exc)) from exc


def _resolve_manifest_entry(manifest_path: str | Path, model_id: str) -> dict[str, Any]:
    manifest = LocalModelRegistry.load_release_manifest(manifest_path)
    for entry in manifest["models"]:
        if str(entry.get("model_id")) == model_id:
            return dict(entry)
    raise CPC18ArtifactError(f"Model ID '{model_id}' not found in release manifest.")


def _default_artifact_root() -> Path:
    env_root = os.environ.get("HUMAN_EXE_ARTIFACT_ROOT")
    if env_root:
        return Path(env_root).resolve(strict=False)
    env_ml = os.environ.get("HUMAN_EXE_ML_ROOT")
    if env_ml:
        return (Path(env_ml) / "artifacts").resolve(strict=False)
    return (ML_ROOT / "artifacts").resolve(strict=False)


# ---------------------------------------------------------------------------
# Main thread-safe, stateless CPC18Predictor
# ---------------------------------------------------------------------------


class CPC18Predictor:
    """Thread-safe, stateless inference engine for the CPC18 Individual Risky-Choice ensemble."""

    def __init__(
        self,
        artifact_dir: str | Path,
        verify_checksums: bool = True,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        manifest_path: str | Path | None = None,
        trusted_calibrator_checksum: str | None = None,
        allow_research_only: bool = True,
        allowed_roots: Sequence[Path] | None = None,
        max_threads: int = 1,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        max_history_length: int = DEFAULT_MAX_HISTORY_LENGTH,
    ) -> None:
        if max_threads < 1:
            raise CPC18ValidationError("max_threads must be >= 1.")
        if max_batch_size < 1:
            raise CPC18ValidationError("max_batch_size must be >= 1.")
        if max_history_length < 0:
            raise CPC18ValidationError("max_history_length must be >= 0.")

        self._lock = threading.RLock()
        self._closed = False
        self._max_threads = int(max_threads)
        self._max_batch_size = int(max_batch_size)
        self._max_history_length = int(max_history_length)
        self._load_count = 0

        self.model_id = str(model_id)
        self.artifact_dir = Path(artifact_dir)
        roots = (
            [Path(r).resolve(strict=False) for r in allowed_roots]
            if allowed_roots is not None
            else [_default_artifact_root()]
        )

        # Load authoritative trusted release manifest entry when verifying
        manifest_entry: dict[str, Any] | None = None
        if verify_checksums:
            mpath = (
                Path(manifest_path)
                if manifest_path is not None
                else (ML_ROOT / DEFAULT_RELEASE_MANIFEST)
            )
            manifest_entry = _resolve_manifest_entry(mpath, self.model_id)
            dep_status = str(manifest_entry.get("deployment_status", "CANDIDATE"))
            if dep_status == "QUARANTINED":
                raise CPC18ArtifactError(
                    f"Refusing to load quarantined model '{self.model_id}'."
                )
            if not allow_research_only and dep_status != "ACTIVE":
                raise CPC18ArtifactError(
                    f"Model '{self.model_id}' is in status '{dep_status}' (research candidate); "
                    "set allow_research_only=True for explicit research/evaluation inference."
                )
            self.deployment_status = dep_status
            self.semantic_feature_validity = str(
                manifest_entry.get("semantic_feature_validity", "UNSPECIFIED")
            )
            self.commercial_eligible = bool(
                manifest_entry.get("commercial_eligible", False)
            )
            self.commercial_block_reason = manifest_entry.get("commercial_block_reason")
            self.feature_schema_version = str(
                manifest_entry.get("feature_schema_version", DEFAULT_SCHEMA_VERSION)
            )
            self.model_version = str(manifest_entry.get("model_version", "1.0.0"))
        else:
            self.deployment_status = "UNVERIFIED_LOCAL"
            self.semantic_feature_validity = "UNVERIFIED"
            self.commercial_eligible = False
            self.commercial_block_reason = (
                "Loaded without trusted manifest verification."
            )
            self.feature_schema_version = DEFAULT_SCHEMA_VERSION
            self.model_version = "unknown"

        # Read adjacent metadata.json for schema/threshold/calibration details (cross-checked vs manifest!)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise CPC18ArtifactError(f"CPC18 metadata not found: {meta_path.name}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise CPC18ArtifactError("CPC18 metadata.json must be a JSON object.")

        if manifest_entry is not None:
            if str(meta.get("model_version")) != self.model_version:
                raise ArtifactIntegrityError(
                    f"metadata.json version {meta.get('model_version')!r} != manifest version {self.model_version!r}."
                )
            expected_sha = str(manifest_entry["artifact_checksum"])
            expected_size = (
                int(manifest_entry["artifact_size_bytes"])
                if manifest_entry.get("artifact_size_bytes") is not None
                else None
            )
            if meta.get("model_sha256") != expected_sha:
                raise ArtifactIntegrityError(
                    "Adjacent metadata.json SHA-256 does not match trusted release manifest."
                )
        else:
            expected_sha = str(meta.get("model_sha256") or "")
            expected_size = None
            self.model_version = str(meta.get("model_version", "1.0.0"))

        self.feature_columns: tuple[str, ...] = tuple(meta["feature_columns"])
        if len(self.feature_columns) != int(
            meta.get("n_features", len(self.feature_columns))
        ):
            raise SchemaCompatibilityError(
                "metadata.json n_features does not match feature_columns length."
            )
        if len(self.feature_columns) != len(set(self.feature_columns)):
            raise SchemaCompatibilityError(
                "metadata.json feature_columns contains duplicate entries."
            )
        if len(self.feature_columns) == 110:
            # Strict positional head/tail check for canonical extended110 schema
            validate_feature_schema_match(
                self.feature_columns[: len(CPC18_CONTEXT_FEATURE_COLUMNS)],
                CPC18_CONTEXT_FEATURE_COLUMNS,
            )
            validate_feature_schema_match(
                self.feature_columns[-len(CPC18_EXTENDED_FEATURE_COLUMNS) :],
                CPC18_EXTENDED_FEATURE_COLUMNS,
            )
        elif len(self.feature_columns) in (41, 52, 93, 106):
            # Support verified CPC18 V2 ablation & deduplicated subsets (e.g., EXTENDED_DEDUP_106)
            known_vocab = (
                set(CPC18_CONTEXT_FEATURE_COLUMNS)
                | set(CPC18_EXTENDED_FEATURE_COLUMNS)
                | {
                    "trial_position",
                    "game_order",
                    "experimental_block",
                    "feedback_available",
                    "chrono_phase",
                    "chrono_step",
                    "has_prior_game_obs",
                    "has_prior_subj_obs",
                    "has_prior_game_feedback",
                    "has_prior_subj_feedback",
                }
            )
            for scope in ("game", "subj"):
                known_vocab.update(
                    {
                        f"prior_trial_count_{scope}",
                        f"prev_choice_b_{scope}",
                        f"prev_feedback_{scope}",
                        f"prev_displayed_payoff_{scope}",
                        f"prev_displayed_forgone_{scope}",
                        f"prev_displayed_loss_{scope}",
                        f"hist_choice_b_rate_{scope}",
                        f"hist_displayed_payoff_mean_{scope}",
                        f"hist_choice_switch_rate_{scope}",
                    }
                )
                for w in HISTORY_WINDOWS:
                    known_vocab.update(
                        {
                            f"roll{w}_choice_b_rate_{scope}",
                            f"roll{w}_displayed_payoff_mean_{scope}",
                            f"roll{w}_choice_switch_rate_{scope}",
                        }
                    )
            unknown = sorted(set(self.feature_columns) - known_vocab)
            if unknown:
                raise SchemaCompatibilityError(
                    f"Unknown feature column(s) in {len(self.feature_columns)}-feature schema: {unknown[:5]}"
                )
        else:
            raise SchemaCompatibilityError(
                f"Unsupported CPC18 feature schema size: {len(self.feature_columns)} "
                "(expected one of 41, 52, 93, 106, 110)."
            )

        thr = float(meta["decision_threshold"])
        if not math.isfinite(thr) or thr <= 0.0 or thr >= 1.0:
            raise SchemaCompatibilityError(f"Invalid decision_threshold: {thr!r}")
        self.threshold: float = thr

        self.calibration_method: str = str(meta.get("calibration_method", "none"))
        if self.calibration_method not in ("none", "platt", "isotonic"):
            raise SchemaCompatibilityError(
                f"Unsupported calibration_method: {self.calibration_method!r}"
            )
        self.model_family: str = str(meta.get("model_family", "Ensemble"))
        self.champion_name: str = str(meta.get("champion_name", "ensemble_slsqp_3"))
        self._artifact_sha256: str = expected_sha

        model_filename = str(meta["model_filename"])
        if Path(model_filename).name != model_filename or ".." in model_filename:
            raise ArtifactIntegrityError(
                "model_filename must not contain path separators or traversal."
            )
        model_file = self.artifact_dir / model_filename

        if verify_checksums:
            canonical_model_path = verify_artifact_file(
                model_file,
                allowed_roots=roots,
                expected_sha256=expected_sha,
                expected_size_bytes=expected_size,
                allowed_serializers=frozenset({".joblib"}),
            )
            bundle = _safe_load_bytes_to_model(canonical_model_path, expected_sha)
        else:
            bundle = joblib.load(model_file)

        members, weights, pos_idx = _validate_ensemble_bundle(
            bundle,
            expected_n_features=len(self.feature_columns),
            max_threads=self._max_threads,
        )
        self._members: dict[str, Any] = members
        self._weights: dict[str, float] = weights
        self._pos_indices: dict[str, int] = pos_idx

        # Version-aware Platt epsilon matching historical V2 training contract (1e-12)
        raw_eps = meta.get("platt_eps")
        self._platt_eps: float = (
            float(raw_eps) if raw_eps is not None else DEFAULT_PLATT_EPS
        )
        if not (0.0 < self._platt_eps < 0.5):
            raise SchemaCompatibilityError(f"Invalid platt_eps: {self._platt_eps!r}")

        # Verify & load optional calibrator BEFORE deserialization (zero unverified loads!)
        cal_file = meta.get("calibrator_filename")
        embedded_cal = bundle.get("calibrator") if isinstance(bundle, dict) else None
        cal_sha_verified: str | None = None
        if cal_file is not None:
            if self.calibration_method == "none":
                raise SchemaCompatibilityError(
                    "calibrator_filename present while calibration_method is 'none'."
                )
            cal_name = str(cal_file)
            if Path(cal_name).name != cal_name or ".." in cal_name:
                raise ArtifactIntegrityError(
                    "calibrator_filename must not contain path separators or traversal."
                )
            cal_path = self.artifact_dir / cal_name
            meta_cal_sha = meta.get("calibrator_sha256")
            manifest_cal_sha = (
                manifest_entry.get("calibrator_checksum")
                if manifest_entry is not None
                else None
            )
            # Independent trust anchor takes precedence over adjacent metadata.json!
            anchor_cal_sha = trusted_calibrator_checksum or manifest_cal_sha
            if anchor_cal_sha is not None:
                if meta_cal_sha is not None and str(meta_cal_sha) != str(
                    anchor_cal_sha
                ):
                    raise ArtifactIntegrityError(
                        "Adjacent metadata.json calibrator_sha256 disagrees with trusted checksum."
                    )
                expected_cal_sha = str(anchor_cal_sha)
            else:
                expected_cal_sha = str(meta_cal_sha) if meta_cal_sha is not None else ""
            if verify_checksums:
                expected_cal_size = (
                    int(manifest_entry["calibrator_size_bytes"])
                    if (
                        manifest_entry is not None
                        and manifest_entry.get("calibrator_size_bytes") is not None
                    )
                    else None
                )
                canonical_cal_path = verify_artifact_file(
                    cal_path,
                    allowed_roots=roots,
                    expected_sha256=expected_cal_sha,
                    expected_size_bytes=expected_cal_size,
                    max_size_bytes=16 * 1024 * 1024,  # 16 MiB calibrator ceiling
                    allowed_serializers=frozenset({".joblib"}),
                )
                loaded_cal = _safe_load_bytes_to_model(
                    canonical_cal_path, expected_cal_sha
                )
                cal_sha_verified = expected_cal_sha
            else:
                loaded_cal = joblib.load(cal_path)
                cal_sha_verified = str(meta_cal_sha) if meta_cal_sha else None
            try:
                validate_calibrator_object(self.calibration_method, loaded_cal)
                if embedded_cal is not None:
                    check_calibrators_consistent(
                        self.calibration_method, loaded_cal, embedded_cal
                    )
            except (ValueError, TypeError) as exc:
                raise SchemaCompatibilityError(str(exc)) from exc
            self._calibrator: Any = loaded_cal
        else:
            if self.calibration_method != "none":
                raise SchemaCompatibilityError(
                    f"calibration_method={self.calibration_method!r} requires calibrator_filename."
                )
            self._calibrator = None

        self._platt_coef: float | None = None
        self._platt_intercept: float | None = None
        if self.calibration_method == "platt" and self._calibrator is not None:
            self._platt_coef, self._platt_intercept = extract_platt_params(
                self._calibrator
            )

        # Verify & load optional preprocessor BEFORE deserialization
        prep_file = meta.get("preprocessor_filename")
        if prep_file is not None:
            prep_name = str(prep_file)
            if Path(prep_name).name != prep_name or ".." in prep_name:
                raise ArtifactIntegrityError(
                    "preprocessor_filename must not contain path separators or traversal."
                )
            prep_path = self.artifact_dir / prep_name
            if verify_checksums:
                prep_sha = str(
                    (
                        manifest_entry.get("preprocessor_checksum")
                        if manifest_entry is not None
                        else None
                    )
                    or meta.get("preprocessor_sha256")
                    or ""
                )
                canonical_prep_path = verify_artifact_file(
                    prep_path,
                    allowed_roots=roots,
                    expected_sha256=prep_sha,
                    allowed_serializers=frozenset({".joblib"}),
                )
                self._preprocessor: Any = _safe_load_bytes_to_model(
                    canonical_prep_path, prep_sha
                )
            else:
                self._preprocessor = joblib.load(prep_path)
        else:
            self._preprocessor = None

        self._calibrator_sha256: str | None = cal_sha_verified
        self._load_count = 1
        self._sanitized_metadata: dict[str, Any] = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "champion_name": self.champion_name,
            "model_family": self.model_family,
            "feature_schema_version": self.feature_schema_version,
            "feature_set": str(meta.get("feature_set", "extended110")),
            "n_features": len(self.feature_columns),
            "feature_columns": list(self.feature_columns),
            "ensemble_weights": dict(self._weights),
            "ensemble_members": list(EXPECTED_ENSEMBLE_MEMBERS),
            "calibration_method": self.calibration_method,
            "decision_threshold": self.threshold,
            "deployment_status": self.deployment_status,
            "semantic_feature_validity": self.semantic_feature_validity,
            "commercial_eligible": self.commercial_eligible,
            "commercial_block_reason": self.commercial_block_reason,
            "research_only": self.deployment_status != "ACTIVE",
            "prediction_scope": "experimental_risky_choice",
            "artifact_sha256": self._artifact_sha256,
            "limitations": list(EXPECTED_PREDICTION_LIMITATIONS),
        }

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path | None = None,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        manifest_path: str | Path | None = None,
        allow_research_only: bool = True,
        allowed_roots: Sequence[Path] | None = None,
        max_threads: int = 1,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        max_history_length: int = DEFAULT_MAX_HISTORY_LENGTH,
    ) -> CPC18Predictor:
        """Load the verified CPC18 ensemble strictly via the tracked release manifest."""
        mpath = (
            Path(manifest_path)
            if manifest_path is not None
            else (ML_ROOT / DEFAULT_RELEASE_MANIFEST)
        )
        if artifact_dir is None:
            entry = _resolve_manifest_entry(mpath, model_id)
            rel_art = Path(str(entry["artifact_path"]))
            base_root = (
                Path(os.environ["HUMAN_EXE_ML_ROOT"]).resolve(strict=False)
                if os.environ.get("HUMAN_EXE_ML_ROOT")
                else ML_ROOT
            )
            art_dir = (base_root / rel_art).parent
        else:
            art_dir = Path(artifact_dir)
        return cls(
            artifact_dir=art_dir,
            verify_checksums=True,
            model_id=model_id,
            manifest_path=mpath,
            allow_research_only=allow_research_only,
            allowed_roots=allowed_roots,
            max_threads=max_threads,
            max_batch_size=max_batch_size,
            max_history_length=max_history_length,
        )

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    def is_ready(self) -> bool:
        with self._lock:
            return not self._closed and bool(self._members)

    def get_metadata(self) -> dict[str, Any]:
        """Return sanitized model metadata (no internal filesystem paths or private user state)."""
        return json.loads(json.dumps(self._sanitized_metadata))

    def close(self) -> None:
        """Idempotently release loaded ensemble references."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._members.clear()
            self._calibrator = None
            self._preprocessor = None

    def _ensure_ready(self) -> None:
        if self._closed:
            raise CPC18ArtifactError(
                "CPC18Predictor has been closed and cannot serve predictions."
            )

    def _member_predict_proba_b(self, name: str, est: Any, X: np.ndarray) -> np.ndarray:
        pos_idx = self._pos_indices[name]
        if name == "lightgbm":
            try:
                raw = est.predict_proba(X, num_threads=self._max_threads)
            except TypeError:
                raw = est.predict_proba(X)
        elif name == "catboost":
            try:
                raw = est.predict_proba(X, thread_count=self._max_threads)
            except TypeError:
                raw = est.predict_proba(X)
        else:
            raw = est.predict_proba(X)

        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (X.shape[0], 2):
            raise CPC18InvalidModelOutputError(
                f"Member '{name}' predict_proba returned shape {arr.shape}, expected ({X.shape[0]}, 2)."
            )
        return _validate_probs_strict(arr[:, pos_idx], X.shape[0], f"member:{name}")

    def _apply_calibration(
        self, probs: np.ndarray, *, already_calibrated: bool = False
    ) -> np.ndarray:
        if already_calibrated:
            raise CPC18InvalidModelOutputError(
                "Double calibration rejected: probabilities are already calibrated."
            )
        p = _validate_probs_strict(probs, len(probs), "ensemble_raw")
        if self.calibration_method == "none":
            return p
        if self._calibrator is None:
            raise CPC18InvalidModelOutputError(
                f"Calibration method {self.calibration_method!r} is required but calibrator is missing."
            )
        if self.calibration_method == "platt":
            if self._platt_coef is None or self._platt_intercept is None:
                raise CPC18InvalidModelOutputError(
                    "Platt calibrator coefficients are not initialized."
                )
            try:
                return apply_platt_logit(
                    p,
                    coef=self._platt_coef,
                    intercept=self._platt_intercept,
                    eps=self._platt_eps,
                    label="calibration:platt",
                )
            except ValueError as exc:
                raise CPC18InvalidModelOutputError(str(exc)) from exc
        if self.calibration_method == "isotonic":
            p_safe = np.clip(p, self._platt_eps, 1.0 - self._platt_eps)
            cal = self._calibrator.predict(p_safe)
            return _validate_probs_strict(cal, len(p), "calibration:isotonic")
        raise CPC18InvalidModelOutputError(
            f"Unsupported calibration method: {self.calibration_method!r}"
        )

    def _predict_matrix_with_members(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns):
            raise SchemaCompatibilityError(
                f"Input feature matrix has shape {X.shape}, expected (*, {len(self.feature_columns)})."
            )
        if X.shape[0] == 0:
            raise CPC18ValidationError("Cannot predict on an empty batch.")
        if X.shape[0] > self._max_batch_size:
            raise CPC18ValidationError(
                f"Batch size ({X.shape[0]}) exceeds max_batch_size ({self._max_batch_size})."
            )
        X_in = X.astype(np.float32, copy=False)
        if self._preprocessor is not None:
            X_in = self._preprocessor.transform(X_in)

        blended = np.zeros(X_in.shape[0], dtype=np.float64)
        member_out: dict[str, np.ndarray] = {}
        for name in EXPECTED_ENSEMBLE_MEMBERS:
            p_m = self._member_predict_proba_b(name, self._members[name], X_in)
            member_out[name] = p_m
            blended += self._weights[name] * p_m
        return self._apply_calibration(blended), member_out

    def _predict_matrix(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self._predict_matrix_with_members(X)
        return probs

    def build_online_features(
        self,
        current_scenario: CPC18Scenario | dict[str, Any],
        history: Sequence[CPC18HistoricalDecision | dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Validate inputs and construct the exact ordered 110-feature dictionary without predicting."""
        scenario = _coerce_scenario(current_scenario)
        events = _validate_history_against_scenario(
            scenario, history, max_history_length=self._max_history_length
        )
        raw_feats, _ = _build_online_extended110(scenario, events)
        return {c: raw_feats[c] for c in self.feature_columns}

    def _format_result(
        self,
        p_b_val: float,
        *,
        history_count: int,
        within_game_count: int,
        presentation_locale: str | None = None,
    ) -> CPC18PredictionResult:
        p_b = float(p_b_val)
        p_a = float(1.0 - p_b)
        if p_a < 0.0 and p_a >= -FP_BOUND_TOL:
            p_a = 0.0
        if p_a > 1.0 and p_a <= 1.0 + FP_BOUND_TOL:
            p_a = 1.0
        pred_choice: Literal["A", "B"] = "B" if p_b >= self.threshold else "A"
        loc = localize_prediction_presentation(
            requested_locale=presentation_locale,
            canonical_choice=pred_choice,
            probability_b=p_b,
            cold_start=(history_count == 0),
        )
        return CPC18PredictionResult(
            model_id=self.model_id,
            model_version=self.model_version,
            feature_schema_version=self.feature_schema_version,
            probability_a=p_a,
            probability_b=p_b,
            predicted_choice=pred_choice,
            decision_threshold=self.threshold,
            history_count=int(history_count),
            within_game_history_count=int(within_game_count),
            cold_start=(history_count == 0),
            prediction_scope="experimental_risky_choice",
            deployment_status=self.deployment_status,
            research_only=(self.deployment_status != "ACTIVE"),
            presentation_locale=loc.requested_locale,
            effective_locale=loc.effective_locale,
            locale_fallback_used=loc.fallback_used,
            translation_status=loc.translation_status,
            predicted_option_label=loc.predicted_option_label,
            summary_text=loc.summary_text,
            limitations=loc.limitations,
        )

    def predict(
        self,
        current_scenario: CPC18Scenario | dict[str, Any],
        history: Sequence[CPC18HistoricalDecision | dict[str, Any]] | None = None,
        *,
        presentation_locale: str = DEFAULT_LOCALE,
    ) -> CPC18PredictionResult:
        """Pure, stateless, predict-before-update inference for one CPC18 scenario."""
        with self._lock:
            self._ensure_ready()
            scenario = _coerce_scenario(current_scenario)
            events = _validate_history_against_scenario(
                scenario, history, max_history_length=self._max_history_length
            )
            raw_feats, n_game = _build_online_extended110(scenario, events)
            row = np.array(
                [[raw_feats[c] for c in self.feature_columns]],
                dtype=np.float32,
            )
            p_b = float(self._predict_matrix(row)[0])
        return self._format_result(
            p_b,
            history_count=len(events),
            within_game_count=n_game,
            presentation_locale=presentation_locale,
        )

    def predict_with_policy(
        self,
        current_scenario: CPC18Scenario | dict[str, Any],
        history: Sequence[CPC18HistoricalDecision | dict[str, Any]] | None = None,
        *,
        policy_config: Any = None,
        domain: str = "cpc18_experimental_binary_risky_choice",
        presentation_locale: str = DEFAULT_LOCALE,
    ) -> Any:
        """Stateless opt-in policy wrapper (preserves existing `predict()` contract unchanged)."""
        from src.inference.uncertainty_policy import (
            evaluate_selective_prediction_policy,
            extract_behavioural_evidence,
            is_domain_supported,
        )

        # Domain gate runs before any inference work (never depends on user profession)
        if not is_domain_supported(domain):
            return evaluate_selective_prediction_policy(
                calibrated_probability_b=None,
                decision_threshold=self.threshold,
                evidence=None,
                config=policy_config,
                domain=domain,
                model_id=self.model_id,
                model_version=self.model_version,
                presentation_locale=presentation_locale,
            )

        try:
            scenario = _coerce_scenario(current_scenario)
            events = _validate_history_against_scenario(
                scenario, history, max_history_length=self._max_history_length
            )
        except (CPC18ValidationError, CPC18InvalidHistoryError) as exc:
            return evaluate_selective_prediction_policy(
                calibrated_probability_b=None,
                decision_threshold=self.threshold,
                evidence=None,
                config=policy_config,
                domain=domain,
                input_valid=False,
                input_error_code=type(exc).__name__,
                model_id=self.model_id,
                model_version=self.model_version,
                presentation_locale=presentation_locale,
            )

        evidence = extract_behavioural_evidence(
            validated_events=events,
            current_game_id=int(scenario.game_id),
            experimental_condition=str(scenario.condition),
            ambiguity_status=int(scenario.ambiguity),
            scenario_supported=True,
        )

        with self._lock:
            if self._closed:
                return evaluate_selective_prediction_policy(
                    calibrated_probability_b=None,
                    decision_threshold=self.threshold,
                    evidence=evidence,
                    config=policy_config,
                    domain=domain,
                    model_available=False,
                    model_id=self.model_id,
                    model_version=self.model_version,
                    presentation_locale=presentation_locale,
                )
            raw_feats, _n_game = _build_online_extended110(scenario, events)
            row = np.array(
                [[raw_feats[c] for c in self.feature_columns]],
                dtype=np.float32,
            )
            probs, member_arrs = self._predict_matrix_with_members(row)
            p_b = float(probs[0])
            member_probs = {k: float(v[0]) for k, v in member_arrs.items()}
            weights_copy = dict(self._weights)

        return evaluate_selective_prediction_policy(
            calibrated_probability_b=p_b,
            decision_threshold=self.threshold,
            evidence=evidence,
            config=policy_config,
            member_probs=member_probs,
            member_weights=weights_copy,
            domain=domain,
            model_id=self.model_id,
            model_version=self.model_version,
            presentation_locale=presentation_locale,
        )

    def predict_many(
        self,
        items: Sequence[
            tuple[
                CPC18Scenario | dict[str, Any],
                Sequence[CPC18HistoricalDecision | dict[str, Any]] | None,
            ]
        ],
        *,
        presentation_locale: str = DEFAULT_LOCALE,
    ) -> list[CPC18PredictionResult]:
        """Independent validated batch prediction over multiple (scenario, history) pairs."""
        with self._lock:
            self._ensure_ready()
            if isinstance(items, (str, bytes, dict)):
                raise CPC18ValidationError(
                    "items must be a sequence of (scenario, history) pairs."
                )
            batch = list(items)
            if not batch:
                raise CPC18ValidationError("Batch items cannot be empty.")
            if len(batch) > self._max_batch_size:
                raise CPC18ValidationError(
                    f"Batch size ({len(batch)}) exceeds max_batch_size ({self._max_batch_size})."
                )

            rows: list[list[float]] = []
            counts: list[tuple[int, int]] = []
            for scenario_raw, history_raw in batch:
                sc = _coerce_scenario(scenario_raw)
                evs = _validate_history_against_scenario(
                    sc, history_raw, max_history_length=self._max_history_length
                )
                feats, n_game = _build_online_extended110(sc, evs)
                rows.append([feats[c] for c in self.feature_columns])
                counts.append((len(evs), n_game))

            X = np.array(rows, dtype=np.float32)
            probs = self._predict_matrix(X)

        return [
            self._format_result(
                float(probs[i]),
                history_count=counts[i][0],
                within_game_count=counts[i][1],
                presentation_locale=presentation_locale,
            )
            for i in range(len(batch))
        ]

    def predict_batch(self, features_df: Any) -> np.ndarray:
        """Predict P(B|X) from a precomputed 110-feature DataFrame (backward-compatible)."""
        with self._lock:
            self._ensure_ready()
            missing = [c for c in self.feature_columns if c not in features_df.columns]
            if missing:
                raise SchemaCompatibilityError(
                    f"Missing required CPC18 feature(s): {missing[:5]}"
                )
            X = features_df[list(self.feature_columns)].to_numpy(dtype=np.float32)
            return self._predict_matrix(X)

    def predict_context_only(
        self, context_row: dict[str, Any]
    ) -> dict[str, float | int]:
        """Backward-compatible genuine cold-start prediction."""
        empty_state = initialize_participant_state("__cold_start__")
        return self.predict_next(empty_state, context_row)

    def predict_next(
        self, state: ParticipantHistoryState, context_row: dict[str, Any]
    ) -> dict[str, float | int]:
        """Backward-compatible sequential predict-before-update helper."""
        sc = CPC18Scenario(
            participant_id=state.participant_id,
            session_id=state.session_id,
            game_id=max(1, int(context_row.get("GameID", 1))),
            condition=str(context_row.get("Condition", "ByProb")),  # type: ignore[arg-type]
            game_order=int(context_row.get("Order", 1)),
            trial_position=int(context_row.get("Trial", 1)),
            experimental_block=int(context_row.get("block", 1)),
            feedback_available=1 if int(context_row.get("Feedback", 0)) == 1 else 0,
            ambiguity=1 if int(context_row.get("Amb", 0)) == 1 else 0,
            correlation=float(context_row.get("Corr", 0.0)),
            option_a=CPC18OptionSpec(
                high_payoff=float(context_row["Ha"]),
                prob_high=float(context_row["pHa"]),
                low_payoff=float(context_row["La"]),
                lot_shape=str(context_row.get("LotShapeA", "-")),  # type: ignore[arg-type]
                lot_num=int(context_row.get("LotNumA", 1)),
            ),
            option_b=CPC18OptionSpec(
                high_payoff=float(context_row["Hb"]),
                prob_high=float(context_row["pHb"]),
                low_payoff=float(context_row["Lb"]),
                lot_shape=str(context_row.get("LotShapeB", "-")),  # type: ignore[arg-type]
                lot_num=int(context_row.get("LotNumB", 1)),
            ),
        )
        res = self.predict(sc, history=state.events)
        return {
            "p_b": res.probability_b,
            "p_a": res.probability_a,
            "predicted_choice_b": 1 if res.predicted_choice == "B" else 0,
            "threshold": res.decision_threshold,
            "prior_subj_obs": res.history_count,
        }

    def update_state(
        self,
        state: ParticipantHistoryState,
        game_id: int,
        actual_choice_b: int,
        feedback_available: int,
        payoff: float | None = None,
        forgone: float | None = None,
        *,
        context_row: dict[str, Any] | None = None,
    ) -> None:
        state.observe(
            game_id=game_id,
            actual_choice_b=actual_choice_b,
            feedback_available=feedback_available,
            payoff=payoff,
            forgone=forgone,
            context_row=context_row,
        )


__all__ = [
    "CPC18_EXTENDED_FEATURE_COLUMNS",
    "DEFAULT_MODEL_ID",
    "EXPECTED_ENSEMBLE_MEMBERS",
    "EXPECTED_PREDICTION_LIMITATIONS",
    "FORBIDDEN_PREDECISION_FIELDS",
    "VALID_CONDITIONS",
    "VALID_LOT_SHAPES",
    "ArtifactIntegrityError",
    "CPC18ArtifactError",
    "CPC18ContextError",
    "CPC18FeedbackConsistencyError",
    "CPC18HistoricalDecision",
    "CPC18IncompleteHistoryError",
    "CPC18InferenceError",
    "CPC18InvalidHistoryError",
    "CPC18InvalidModelOutputError",
    "CPC18InvalidScenarioError",
    "CPC18OptionSpec",
    "CPC18PredictionResult",
    "CPC18Predictor",
    "CPC18Scenario",
    "CPC18UnsupportedConditionError",
    "CPC18UnsupportedLotteryError",
    "CPC18ValidationError",
    "ParticipantHistoryState",
    "RegistryError",
    "SchemaCompatibilityError",
    "initialize_participant_state",
    "reset_participant_state",
]
