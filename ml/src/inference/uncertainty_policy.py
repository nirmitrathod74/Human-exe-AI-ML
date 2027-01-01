"""Cold-start, uncertainty, domain-eligibility, and selective prediction policy (Phase 01.4.7).

Separate, stateless, deterministic inference-time decision policy layered on top of
the existing `CPC18Predictor` (zero duplicate models, zero training/fitting, zero
automatic production threshold activation).

Scientific honesty notes:
    - History stage buckets are descriptive operational categories, NOT statistically
      optimal or scientifically validated cutoffs.
    - Maximum probability, probability margin, and normalized binary entropy are
      mathematically equivalent monotonic transformations of `abs(p_B - 0.5)`. They
      are NEVER combined into a weighted composite confidence score.
    - Ensemble disagreement measures member spread only (NOT complete epistemic
      uncertainty) and is NEVER mixed with calibrated probabilities.
    - Model eligibility depends strictly on the supported experimental task domain,
      NEVER on user profession or background.
    - Structural schema validation is NOT statistical out-of-distribution detection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.inference.localization import (
    DEFAULT_LOCALE,
    get_localized_policy_explanation,
)
from src.utils.calibration_math import (
    FP_BOUND_TOL,
    validate_probabilities_strict,
)

POLICY_VERSION = "1.0.0"
SUPPORTED_DOMAIN = "cpc18_experimental_binary_risky_choice"
UNSUPPORTED_REAL_WORLD_DOMAINS: frozenset[str] = frozenset(
    {
        "medical",
        "relationship",
        "career",
        "financial_advice",
        "education",
        "business_strategy",
        "mental_health",
    }
)

PredictionStatus = Literal[
    "PREDICTION_AVAILABLE",
    "INSUFFICIENT_HISTORY",
    "UNCERTAIN_PREFERENCE",
    "INSUFFICIENT_EVIDENCE",
    "UNSUPPORTED_CONTEXT",
    "MODEL_UNAVAILABLE",
    "INVALID_INPUT",
]
HistoryStage = Literal[
    "NEW_USER",
    "EARLY_HISTORY",
    "DEVELOPING_HISTORY",
    "ESTABLISHING_HISTORY",
    "ESTABLISHED_HISTORY",
]
SuggestedNextAction = Literal[
    "CONTINUE_SUPPORTED_GAME",
    "COMPLETE_OPTIONAL_DECISION_EXERCISE",
    "PROVIDE_MORE_CONTEXT",
    "REVIEW_BOTH_OPTIONS",
    "RETRY_LATER",
    "NO_ACTION_REQUIRED",
]

# Deterministic precedence order (higher priority checked first)
POLICY_PRECEDENCE: tuple[PredictionStatus, ...] = (
    "INVALID_INPUT",
    "UNSUPPORTED_CONTEXT",
    "MODEL_UNAVAILABLE",
    "INSUFFICIENT_HISTORY",
    "INSUFFICIENT_EVIDENCE",
    "UNCERTAIN_PREFERENCE",
    "PREDICTION_AVAILABLE",
)


class SelectivePredictionPolicyConfig(BaseModel):
    """Explicit development-only configurable selective prediction policy.

    All abstention cutoffs default to `None` (disabled) and `production_active`
    is locked `False` by default so no threshold is silently activated in production.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = POLICY_VERSION
    min_history_count: int | None = Field(default=None, ge=0)
    min_confidence: float | None = Field(default=None, ge=0.5, le=1.0)
    max_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    max_ensemble_disagreement: float | None = Field(default=None, ge=0.0, le=0.5)
    require_feedback_for_display: bool = False
    production_active: bool = False


class BehaviouralEvidence(BaseModel):
    """Validated behavioural history evidence extracted strictly pre-decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    previous_decision_count: int = Field(ge=0)
    previous_game_decision_count: int = Field(ge=0)
    previous_other_game_decision_count: int = Field(ge=0)
    available_feedback_count: int = Field(ge=0)
    missing_feedback_count: int = Field(ge=0)
    previous_choice_a_count: int = Field(ge=0)
    previous_choice_b_count: int = Field(ge=0)
    valid_history_count: int = Field(ge=0)
    missing_history_count: int = Field(default=0, ge=0)
    experimental_condition: str | None = None
    ambiguity_status: int | None = None
    scenario_supported: bool = True
    history_stage: HistoryStage
    is_first_ever_decision: bool
    is_first_game_decision: bool
    is_existing_user_new_game: bool
    is_existing_user_in_game: bool


class UncertaintyMetrics(BaseModel):
    """Calibrated probability uncertainty metrics (NEVER combined into a double-counted score)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    probability_a: float = Field(ge=0.0, le=1.0)
    probability_b: float = Field(ge=0.0, le=1.0)
    most_probable_choice: Literal["A", "B"]
    maximum_class_probability: float = Field(ge=0.5, le=1.0)
    probability_margin: float = Field(ge=0.0, le=1.0)
    normalized_entropy: float = Field(ge=0.0, le=1.0)
    ensemble_disagreement: float | None = Field(default=None, ge=0.0, le=0.5)


class PolicyDecisionResult(BaseModel):
    """Typed, JSON-serializable internal policy output (zero paths, zero participant IDs)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str | None = None
    model_version: str | None = None
    policy_version: str = POLICY_VERSION
    supported_domain: str = SUPPORTED_DOMAIN
    prediction_status: PredictionStatus
    probability_a: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_b: float | None = Field(default=None, ge=0.0, le=1.0)
    most_probable_choice: Literal["A", "B"] | None = None
    threshold_selected_choice: Literal["A", "B"] | None = None
    selected_choice_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    decision_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    maximum_class_probability: float | None = Field(default=None, ge=0.5, le=1.0)
    probability_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    ensemble_disagreement: float | None = Field(default=None, ge=0.0, le=0.5)
    history_stage: HistoryStage | None = None
    previous_decision_count: int | None = Field(default=None, ge=0)
    previous_game_decision_count: int | None = Field(default=None, ge=0)
    cold_start: bool | None = None
    abstained: bool
    should_display_prediction: bool
    reason_codes: tuple[str, ...] = ()
    suggested_next_action: SuggestedNextAction
    explanation_locale: str = DEFAULT_LOCALE
    locale_fallback_used: bool = False
    translation_status: str = "PRIMARY_AUTHORED"
    localized_explanation: str
    distribution_shift_check: str = "NOT_EMPIRICALLY_IMPLEMENTED"

    def to_user_facing_dict(self) -> dict[str, Any]:
        """Return safe user-facing payload suppressing diagnostic probabilities when abstained."""
        show = self.should_display_prediction
        return {
            "prediction_status": self.prediction_status,
            "abstained": self.abstained,
            "should_display_prediction": show,
            "displayed_choice": self.threshold_selected_choice if show else None,
            "displayed_choice_probability": (
                self.selected_choice_probability if show else None
            ),
            "probability_a": self.probability_a if show else None,
            "probability_b": self.probability_b if show else None,
            "history_stage": self.history_stage,
            "cold_start": self.cold_start,
            "suggested_next_action": self.suggested_next_action,
            "explanation_locale": self.explanation_locale,
            "localized_explanation": self.localized_explanation,
            "translation_status": self.translation_status,
            "reason_codes": list(self.reason_codes),
        }


def classify_history_stage(previous_decision_count: int) -> HistoryStage:
    """Descriptive operational history stage bucket (NOT a statistically optimal cutoff)."""
    n = int(previous_decision_count)
    if n < 0:
        raise ValueError("previous_decision_count must be >= 0.")
    if n == 0:
        return "NEW_USER"
    if n <= 4:
        return "EARLY_HISTORY"
    if n <= 24:
        return "DEVELOPING_HISTORY"
    if n <= 99:
        return "ESTABLISHING_HISTORY"
    return "ESTABLISHED_HISTORY"


def is_domain_supported(domain: str | None) -> bool:
    """Determine task-domain eligibility ONLY (never inspects user profession/background)."""
    if domain is None:
        return True
    key = domain.strip().lower()
    if not key:
        return False
    if key in UNSUPPORTED_REAL_WORLD_DOMAINS:
        return False
    return key == SUPPORTED_DOMAIN


def extract_behavioural_evidence(
    *,
    validated_events: Sequence[Any],
    current_game_id: int,
    experimental_condition: str | None = None,
    ambiguity_status: int | None = None,
    scenario_supported: bool = True,
    missing_history_count: int = 0,
) -> BehaviouralEvidence:
    """Summarize strictly pre-validated, non-duplicate, pre-decision participant events."""
    total = len(validated_events)
    n_game = 0
    n_fb = 0
    n_nofb = 0
    n_a = 0
    n_b = 0
    for ev in validated_events:
        if int(ev.game_id) == int(current_game_id):
            n_game += 1
        if int(ev.feedback_available) == 1:
            n_fb += 1
        else:
            n_nofb += 1
        if str(ev.selected_choice) == "B":
            n_b += 1
        else:
            n_a += 1

    stage = classify_history_stage(total)
    return BehaviouralEvidence(
        previous_decision_count=total,
        previous_game_decision_count=n_game,
        previous_other_game_decision_count=total - n_game,
        available_feedback_count=n_fb,
        missing_feedback_count=n_nofb,
        previous_choice_a_count=n_a,
        previous_choice_b_count=n_b,
        valid_history_count=total,
        missing_history_count=max(0, int(missing_history_count)),
        experimental_condition=experimental_condition,
        ambiguity_status=ambiguity_status,
        scenario_supported=bool(scenario_supported),
        history_stage=stage,
        is_first_ever_decision=(total == 0),
        is_first_game_decision=(n_game == 0),
        is_existing_user_new_game=(total > 0 and n_game == 0),
        is_existing_user_in_game=(total > 0 and n_game > 0),
    )


def compute_normalized_binary_entropy(probability_b: float) -> float:
    """H(p) = -(p_A ln(p_A) + p_B ln(p_B)) / ln(2) with exact limit 0 * ln(0) = 0."""
    p_b = float(validate_probabilities_strict([probability_b], label="entropy:p_b")[0])
    p_a = 1.0 - p_b
    term_a = 0.0 if p_a <= 0.0 else p_a * math.log(p_a)
    term_b = 0.0 if p_b <= 0.0 else p_b * math.log(p_b)
    h = -(term_a + term_b) / math.log(2.0)
    # Clamp only tiny IEEE-754 boundary rounding
    if h < 0.0 and h >= -FP_BOUND_TOL:
        return 0.0
    if h > 1.0 and h <= 1.0 + FP_BOUND_TOL:
        return 1.0
    return float(max(0.0, min(1.0, h)))


def compute_weighted_ensemble_disagreement(
    member_probs: Sequence[float] | dict[str, float] | None,
    member_weights: Sequence[float] | dict[str, float] | None,
) -> float | None:
    """Weighted std dev of member P(B): sqrt(sum(w_j * (p_j - mu)^2)).

    Returns `None` when member predictions or weights are unavailable.
    Never mixes raw member probabilities with calibrated probabilities.
    """
    if member_probs is None or member_weights is None:
        return None
    if isinstance(member_probs, dict) or isinstance(member_weights, dict):
        if not (isinstance(member_probs, dict) and isinstance(member_weights, dict)):
            raise TypeError(
                "member_probs and member_weights must both be dicts or both be sequences."
            )
        if set(member_probs.keys()) != set(member_weights.keys()):
            raise ValueError("member_probs and member_weights keys must match.")
        keys = sorted(member_probs.keys())
        p_vec = [member_probs[k] for k in keys]
        w_vec = [member_weights[k] for k in keys]
    else:
        if len(member_probs) != len(member_weights):
            raise ValueError("member_probs and member_weights lengths must match.")
        p_vec = list(member_probs)
        w_vec = list(member_weights)

    if not p_vec:
        return None
    ps = validate_probabilities_strict(p_vec, label="ensemble_member_probs")
    ws = np.asarray(w_vec, dtype=np.float64)
    if ws.dtype == np.bool_ or not np.all(np.isfinite(ws)) or bool((ws < 0.0).any()):
        raise ValueError("Ensemble weights must be finite and non-negative.")
    w_sum = float(np.sum(ws))
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"Ensemble weights must sum to 1.0, got {w_sum:.8f}.")
    mu = float(np.sum(ws * ps))
    var = float(np.sum(ws * ((ps - mu) ** 2)))
    return float(math.sqrt(max(0.0, var)))


def compute_uncertainty_metrics(
    calibrated_probability_b: float,
    *,
    member_probs: Sequence[float] | dict[str, float] | None = None,
    member_weights: Sequence[float] | dict[str, float] | None = None,
) -> UncertaintyMetrics:
    """Compute exact uncertainty metrics from the verified calibrated probability."""
    p_b = float(
        validate_probabilities_strict(
            [calibrated_probability_b], label="calibrated_probability_b"
        )[0]
    )
    p_a = float(max(0.0, min(1.0, 1.0 - p_b)))
    most_prob: Literal["A", "B"] = "B" if p_b >= 0.5 else "A"
    confidence = max(p_a, p_b)
    margin = abs(p_a - p_b)
    entropy = compute_normalized_binary_entropy(p_b)
    disagreement = compute_weighted_ensemble_disagreement(member_probs, member_weights)
    return UncertaintyMetrics(
        probability_a=p_a,
        probability_b=p_b,
        most_probable_choice=most_prob,
        maximum_class_probability=confidence,
        probability_margin=margin,
        normalized_entropy=entropy,
        ensemble_disagreement=disagreement,
    )


def _build_abstained_result(
    *,
    status: PredictionStatus,
    suggested_action: SuggestedNextAction,
    reason_codes: tuple[str, ...],
    locale: str | None,
    model_id: str | None = None,
    model_version: str | None = None,
    decision_threshold: float | None = None,
    evidence: BehaviouralEvidence | None = None,
    uncertainty: UncertaintyMetrics | None = None,
    policy_version: str = POLICY_VERSION,
) -> PolicyDecisionResult:
    text, eff_loc, fb_used, tr_status = get_localized_policy_explanation(status, locale)
    thr_choice: Literal["A", "B"] | None = None
    sel_prob: float | None = None
    if uncertainty is not None and decision_threshold is not None:
        thr_choice = (
            "B" if uncertainty.probability_b >= float(decision_threshold) else "A"
        )
        sel_prob = (
            uncertainty.probability_b
            if thr_choice == "B"
            else uncertainty.probability_a
        )
    return PolicyDecisionResult(
        model_id=model_id,
        model_version=model_version,
        policy_version=policy_version,
        supported_domain=SUPPORTED_DOMAIN,
        prediction_status=status,
        probability_a=uncertainty.probability_a if uncertainty is not None else None,
        probability_b=uncertainty.probability_b if uncertainty is not None else None,
        most_probable_choice=(
            uncertainty.most_probable_choice if uncertainty is not None else None
        ),
        threshold_selected_choice=thr_choice,
        selected_choice_probability=sel_prob,
        decision_threshold=decision_threshold,
        maximum_class_probability=(
            uncertainty.maximum_class_probability if uncertainty is not None else None
        ),
        probability_margin=(
            uncertainty.probability_margin if uncertainty is not None else None
        ),
        normalized_entropy=(
            uncertainty.normalized_entropy if uncertainty is not None else None
        ),
        ensemble_disagreement=(
            uncertainty.ensemble_disagreement if uncertainty is not None else None
        ),
        history_stage=evidence.history_stage if evidence is not None else None,
        previous_decision_count=(
            evidence.previous_decision_count if evidence is not None else None
        ),
        previous_game_decision_count=(
            evidence.previous_game_decision_count if evidence is not None else None
        ),
        cold_start=(evidence.is_first_ever_decision if evidence is not None else None),
        abstained=True,
        should_display_prediction=False,
        reason_codes=reason_codes,
        suggested_next_action=suggested_action,
        explanation_locale=eff_loc,
        locale_fallback_used=fb_used,
        translation_status=tr_status,
        localized_explanation=text,
    )


def evaluate_selective_prediction_policy(
    *,
    calibrated_probability_b: float | None,
    decision_threshold: float | None,
    evidence: BehaviouralEvidence | None,
    config: SelectivePredictionPolicyConfig | None = None,
    member_probs: Sequence[float] | dict[str, float] | None = None,
    member_weights: Sequence[float] | dict[str, float] | None = None,
    domain: str | None = SUPPORTED_DOMAIN,
    input_valid: bool = True,
    input_error_code: str | None = None,
    model_available: bool = True,
    model_id: str | None = None,
    model_version: str | None = None,
    presentation_locale: str | None = DEFAULT_LOCALE,
) -> PolicyDecisionResult:
    """Deterministic selective prediction policy (never mutates inputs or model state).

    Precedence:
      1. INVALID_INPUT
      2. UNSUPPORTED_CONTEXT (task domain only; NEVER user profession)
      3. MODEL_UNAVAILABLE
      4. INSUFFICIENT_HISTORY / INSUFFICIENT_EVIDENCE
      5. UNCERTAIN_PREFERENCE
      6. PREDICTION_AVAILABLE
    """
    cfg = config or SelectivePredictionPolicyConfig()

    # 1. Invalid input
    if not input_valid:
        return _build_abstained_result(
            status="INVALID_INPUT",
            suggested_action="PROVIDE_MORE_CONTEXT",
            reason_codes=(input_error_code or "INPUT_VALIDATION_FAILED",),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=decision_threshold,
            evidence=evidence,
            policy_version=cfg.policy_version,
        )

    # 2. Unsupported domain context (strictly domain-based, NEVER profession-based!)
    if not is_domain_supported(domain) or (
        evidence is not None and not evidence.scenario_supported
    ):
        return _build_abstained_result(
            status="UNSUPPORTED_CONTEXT",
            suggested_action="REVIEW_BOTH_OPTIONS",
            reason_codes=("DOMAIN_NOT_SUPPORTED",),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=decision_threshold,
            evidence=evidence,
            policy_version=cfg.policy_version,
        )

    # 3. Model unavailable
    if (
        not model_available
        or calibrated_probability_b is None
        or decision_threshold is None
    ):
        return _build_abstained_result(
            status="MODEL_UNAVAILABLE",
            suggested_action="RETRY_LATER",
            reason_codes=("MODEL_OR_OUTPUT_UNAVAILABLE",),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            evidence=evidence,
            policy_version=cfg.policy_version,
        )

    thr = float(decision_threshold)
    if not math.isfinite(thr) or thr <= 0.0 or thr >= 1.0:
        return _build_abstained_result(
            status="INVALID_INPUT",
            suggested_action="RETRY_LATER",
            reason_codes=("INVALID_DECISION_THRESHOLD",),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            evidence=evidence,
            policy_version=cfg.policy_version,
        )

    try:
        unc = compute_uncertainty_metrics(
            calibrated_probability_b,
            member_probs=member_probs,
            member_weights=member_weights,
        )
    except (ValueError, TypeError):
        return _build_abstained_result(
            status="INVALID_INPUT",
            suggested_action="RETRY_LATER",
            reason_codes=("INVALID_MODEL_PROBABILITY",),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=thr,
            evidence=evidence,
            policy_version=cfg.policy_version,
        )

    # 4. Insufficient history / evidence
    reasons_hist: list[str] = []
    if (
        cfg.min_history_count is not None
        and evidence is not None
        and evidence.previous_decision_count < cfg.min_history_count
    ):
        reasons_hist.append("BELOW_MIN_HISTORY_COUNT")
    if reasons_hist:
        return _build_abstained_result(
            status="INSUFFICIENT_HISTORY",
            suggested_action="CONTINUE_SUPPORTED_GAME",
            reason_codes=tuple(reasons_hist),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=thr,
            evidence=evidence,
            uncertainty=unc,
            policy_version=cfg.policy_version,
        )

    reasons_ev: list[str] = []
    if (
        cfg.require_feedback_for_display
        and evidence is not None
        and evidence.available_feedback_count == 0
    ):
        reasons_ev.append("MISSING_PRIOR_FEEDBACK")
    if reasons_ev:
        return _build_abstained_result(
            status="INSUFFICIENT_EVIDENCE",
            suggested_action="COMPLETE_OPTIONAL_DECISION_EXERCISE",
            reason_codes=tuple(reasons_ev),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=thr,
            evidence=evidence,
            uncertainty=unc,
            policy_version=cfg.policy_version,
        )

    # 5. Uncertain preference
    reasons_unc: list[str] = []
    if (
        cfg.min_confidence is not None
        and unc.maximum_class_probability < cfg.min_confidence
    ):
        reasons_unc.append("BELOW_MIN_CONFIDENCE")
    if cfg.max_entropy is not None and unc.normalized_entropy > cfg.max_entropy:
        reasons_unc.append("ABOVE_MAX_ENTROPY")
    if (
        cfg.max_ensemble_disagreement is not None
        and unc.ensemble_disagreement is not None
        and unc.ensemble_disagreement > cfg.max_ensemble_disagreement
    ):
        reasons_unc.append("ABOVE_MAX_ENSEMBLE_DISAGREEMENT")
    if reasons_unc:
        return _build_abstained_result(
            status="UNCERTAIN_PREFERENCE",
            suggested_action="REVIEW_BOTH_OPTIONS",
            reason_codes=tuple(reasons_unc),
            locale=presentation_locale,
            model_id=model_id,
            model_version=model_version,
            decision_threshold=thr,
            evidence=evidence,
            uncertainty=unc,
            policy_version=cfg.policy_version,
        )

    # 6. Prediction available (distinguish threshold-selected class vs max-prob class!)
    thr_choice: Literal["A", "B"] = "B" if unc.probability_b >= thr else "A"
    sel_prob = unc.probability_b if thr_choice == "B" else unc.probability_a
    text, eff_loc, fb_used, tr_status = get_localized_policy_explanation(
        "PREDICTION_AVAILABLE", presentation_locale
    )
    ok_reasons: list[str] = []
    if thr_choice != unc.most_probable_choice:
        ok_reasons.append("THRESHOLD_DIFFERS_FROM_ARGMAX")
    return PolicyDecisionResult(
        model_id=model_id,
        model_version=model_version,
        policy_version=cfg.policy_version,
        supported_domain=SUPPORTED_DOMAIN,
        prediction_status="PREDICTION_AVAILABLE",
        probability_a=unc.probability_a,
        probability_b=unc.probability_b,
        most_probable_choice=unc.most_probable_choice,
        threshold_selected_choice=thr_choice,
        selected_choice_probability=sel_prob,
        decision_threshold=thr,
        maximum_class_probability=unc.maximum_class_probability,
        probability_margin=unc.probability_margin,
        normalized_entropy=unc.normalized_entropy,
        ensemble_disagreement=unc.ensemble_disagreement,
        history_stage=evidence.history_stage if evidence is not None else None,
        previous_decision_count=(
            evidence.previous_decision_count if evidence is not None else None
        ),
        previous_game_decision_count=(
            evidence.previous_game_decision_count if evidence is not None else None
        ),
        cold_start=(evidence.is_first_ever_decision if evidence is not None else None),
        abstained=False,
        should_display_prediction=True,
        reason_codes=tuple(ok_reasons),
        suggested_next_action="NO_ACTION_REQUIRED",
        explanation_locale=eff_loc,
        locale_fallback_used=fb_used,
        translation_status=tr_status,
        localized_explanation=text,
    )


__all__ = [
    "POLICY_PRECEDENCE",
    "POLICY_VERSION",
    "SUPPORTED_DOMAIN",
    "UNSUPPORTED_REAL_WORLD_DOMAINS",
    "BehaviouralEvidence",
    "HistoryStage",
    "PolicyDecisionResult",
    "PredictionStatus",
    "SelectivePredictionPolicyConfig",
    "SuggestedNextAction",
    "UncertaintyMetrics",
    "classify_history_stage",
    "compute_normalized_binary_entropy",
    "compute_uncertainty_metrics",
    "compute_weighted_ensemble_disagreement",
    "evaluate_selective_prediction_policy",
    "extract_behavioural_evidence",
    "is_domain_supported",
]
