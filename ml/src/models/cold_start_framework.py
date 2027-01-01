"""Phase 01.5.0.3A Cold-Start Regimes, Baseline Interfaces, Evaluation Specs & Beta Contract.

Strictly ZERO model fitting at import or construction time. Provides reusable contracts for:
    - Step 6: Mutually exclusive regimes (R0, R1, R2) & paired K=[0,1,3,5,10] budgets.
    - Step 7: Unified population baseline interfaces (B0..B8).
    - Step 11: Selective coverage, AURC, and future nested-CV evaluation config.
    - Step 12: Closed-beta real-user decision event contract (independent 4-scope consent,
      strict prediction-before-answer invariant, separated hypothetical vs real-world sources).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

ColdStartRegime = Literal[
    "R0_PURE_COLD_START",
    "R1_NEW_GAME_WITH_HISTORY",
    "R2_REPEATED_GAME",
]
ONBOARDING_BUDGETS: tuple[int, ...] = (0, 1, 3, 5, 10)
DEFAULT_CONF_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)
SUPPORTED_LOCALES: tuple[str, ...] = ("en", "hi", "gu", "hi-Latn", "gu-Latn")


def classify_cold_start_regime(ps: int, pg: int) -> ColdStartRegime:
    """Classify a decision into mutually exclusive cold-start stages R0 / R1 / R2.

    Args:
        ps: total eligible previous participant decisions (>= 0).
        pg: total eligible previous decisions in current game (>= 0, <= ps).
    """
    if ps < 0 or pg < 0:
        raise ValueError(f"Counts must be non-negative (ps={ps}, pg={pg}).")
    if pg > ps:
        raise ValueError(f"Current-game history pg={pg} cannot exceed total ps={ps}.")
    if ps == 0:
        return "R0_PURE_COLD_START"
    if pg == 0:
        return "R1_NEW_GAME_WITH_HISTORY"
    return "R2_REPEATED_GAME"


def build_paired_budget_target_ids(
    user_events: Sequence[dict[str, Any]],
    *,
    budgets: Sequence[int] = ONBOARDING_BUDGETS,
) -> dict[str, Any]:
    """Identify identical eligible target decisions shared across ALL onboarding budgets K.

    Guarantees:
        - Each target decision has at least `max(budgets)` strictly earlier distinct
          non-target, non-reversed-duplicate onboarding decisions.
        - Returns the exact same target ID list for every K so comparisons across
          K = 0, 1, 3, 5, 10 are strictly paired on identical rows.
    """
    max_k = max(int(k) for k in budgets)
    if any(int(k) < 0 for k in budgets):
        raise ValueError("All onboarding budgets must be >= 0.")

    ordered = sorted(user_events, key=lambda r: float(r["timestamp_order"]))
    shared_targets: list[str] = []
    per_budget_history: dict[int, dict[str, list[str]]] = {int(k): {} for k in budgets}

    for idx, target in enumerate(ordered):
        if target.get("deleted") or not target.get("is_active", True):
            continue
        if target.get("actual_choice") == "SKIPPED":
            continue
        t_sig = str(target["gamble_signature"])
        t_rev = str(target.get("reversed_signature") or "")
        blocked = {s for s in (t_sig, t_rev) if s}

        eligible_prior: list[str] = []
        seen_sigs: set[str] = set()
        for prev in ordered[:idx]:
            if prev.get("deleted") or not prev.get("is_active", True):
                continue
            if not prev.get("personal_training_consent", True):
                continue
            if prev.get("actual_choice") == "SKIPPED":
                continue
            psig = str(prev["gamble_signature"])
            prev_rev = str(prev.get("reversed_signature") or "")
            if psig in blocked or (prev_rev and prev_rev in blocked):
                continue
            if psig in seen_sigs:
                continue
            seen_sigs.add(psig)
            eligible_prior.append(str(prev["decision_id"]))

        if len(eligible_prior) >= max_k:
            tid = str(target["decision_id"])
            shared_targets.append(tid)
            for k in budgets:
                per_budget_history[int(k)][tid] = eligible_prior[: int(k)]

    return {
        "budgets": [int(k) for k in budgets],
        "target_decision_ids": shared_targets,
        "per_budget_history_ids": per_budget_history,
    }


# ---------------------------------------------------------------------------
# Step 7 — Unified Population Baseline Interfaces (B0..B8, zero fitting)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineModelSpec:
    """Declarative specification for future authorized baseline training runs."""

    baseline_id: str
    family: str
    requires_fitting: bool
    uses_predecision_only: bool = True
    notes: str = ""


BASELINE_CATALOG: dict[str, BaselineModelSpec] = {
    "B0_random": BaselineModelSpec(
        "B0_random", "constant_uniform", False, True, "Predicts 0.50."
    ),
    "B1_majority": BaselineModelSpec(
        "B1_majority", "training_majority", True, True, "Training-set class frequency."
    ),
    "B2_smoothed_gamble_freq": BaselineModelSpec(
        "B2_smoothed_gamble_freq",
        "beta_smoothed_table",
        True,
        True,
        "(n_B+a)/(n_A+n_B+a+b) with unseen-gamble fallback.",
    ),
    "B3_logreg": BaselineModelSpec(
        "B3_logreg",
        "regularized_logistic_regression",
        True,
        True,
        "L2-regularized context-only logistic regression.",
    ),
    "B4_catboost": BaselineModelSpec(
        "B4_catboost", "catboost_gpu", True, True, "CatBoost GPU (task_type='GPU')."
    ),
    "B5_xgboost": BaselineModelSpec(
        "B5_xgboost",
        "xgboost_cuda",
        True,
        True,
        "XGBoost CUDA (device='cuda', tree_method='hist').",
    ),
    "B6_lightgbm": BaselineModelSpec(
        "B6_lightgbm", "lightgbm_cpu", True, True, "LightGBM CPU bounded threads."
    ),
    "B7_beh_econ": BaselineModelSpec(
        "B7_beh_econ",
        "cpt_prelec_utility_model",
        True,
        True,
        "Behavioural economics CPT + Prelec baseline.",
    ),
    "B8_ensemble": BaselineModelSpec(
        "B8_ensemble",
        "existing_v2_ensemble",
        True,
        True,
        "Unpromoted CPC18 V2 reference ensemble.",
    ),
}


class B0RandomBaseline:
    """B0: Zero-parameter uniform random probability baseline (`P(B) = 0.5`)."""

    baseline_id = "B0_random"

    def predict_proba_b(self, n_rows: int) -> np.ndarray:
        if n_rows < 0:
            raise ValueError("n_rows must be >= 0.")
        return np.full(n_rows, 0.5, dtype=np.float64)


class B1MajorityBaseline:
    """B1: Training-population frequency baseline constructed from pre-computed counts."""

    baseline_id = "B1_majority"

    def __init__(self, *, train_n_a: int, train_n_b: int) -> None:
        if train_n_a < 0 or train_n_b < 0 or (train_n_a + train_n_b) == 0:
            raise ValueError("Training counts must be non-negative with total > 0.")
        self.prob_b = float(train_n_b) / float(train_n_a + train_n_b)

    def predict_proba_b(self, n_rows: int) -> np.ndarray:
        if n_rows < 0:
            raise ValueError("n_rows must be >= 0.")
        return np.full(n_rows, self.prob_b, dtype=np.float64)


class B2SmoothedGambleFrequency:
    """B2: Smoothed per-gamble frequency `(n_B + alpha) / (n_A + n_B + alpha + beta)`.

    Uses explicit smoothed fallback for unseen gamble signatures. Constructed from
    training counts directly — never fits or touches evaluation rows.
    """

    baseline_id = "B2_smoothed_gamble_freq"

    def __init__(
        self,
        counts_by_signature: dict[str, tuple[int, int]],
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        fallback_prob_b: float | None = None,
    ) -> None:
        if alpha <= 0.0 or beta <= 0.0:
            raise ValueError("Smoothing parameters alpha and beta must be > 0.")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.table: dict[str, float] = {}
        tot_a = 0
        tot_b = 0
        for sig, (na, nb) in counts_by_signature.items():
            if na < 0 or nb < 0:
                raise ValueError(f"Negative count for signature {sig!r}.")
            self.table[str(sig)] = (float(nb) + self.alpha) / (
                float(na + nb) + self.alpha + self.beta
            )
            tot_a += int(na)
            tot_b += int(nb)
        if fallback_prob_b is not None:
            if not (0.0 <= fallback_prob_b <= 1.0):
                raise ValueError("fallback_prob_b must be in [0, 1].")
            self.fallback_prob_b = float(fallback_prob_b)
        else:
            self.fallback_prob_b = (float(tot_b) + self.alpha) / (
                float(tot_a + tot_b) + self.alpha + self.beta
            )

    def predict_proba_b(self, signatures: Sequence[str]) -> np.ndarray:
        return np.array(
            [self.table.get(str(s), self.fallback_prob_b) for s in signatures],
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# Step 11 — Evaluation Helpers & Future Config (zero fitting)
# ---------------------------------------------------------------------------


def compute_binary_log_loss(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-7,
) -> float:
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(p, dtype=np.float64)
    if yv.size == 0 or yv.shape != pv.shape:
        raise ValueError("y and p must be non-empty arrays of identical shape.")
    if not np.all(np.isfinite(pv)) or bool((pv < 0.0).any()) or bool((pv > 1.0).any()):
        raise ValueError("Probabilities must be finite and in [0, 1].")
    if not np.all(np.isin(yv, [0.0, 1.0])):
        raise ValueError("Labels must be binary {0, 1}.")
    pc = np.clip(pv, float(eps), 1.0 - float(eps))
    return float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))


def compute_brier_score(
    y: Sequence[float] | np.ndarray, p: Sequence[float] | np.ndarray
) -> float:
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(p, dtype=np.float64)
    if yv.size == 0 or yv.shape != pv.shape:
        raise ValueError("y and p must be non-empty arrays of identical shape.")
    return float(np.mean((pv - yv) ** 2))


def compute_selective_curve(
    y: Sequence[float] | np.ndarray,
    p: Sequence[float] | np.ndarray,
    *,
    thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
) -> dict[str, Any]:
    """Compute accuracy-coverage curve & AURC with explicit zero-coverage handling."""
    yv = np.asarray(y, dtype=np.int8)
    pv = np.asarray(p, dtype=np.float64)
    if yv.size == 0 or yv.shape != pv.shape:
        raise ValueError("y and p must be non-empty arrays of identical shape.")
    if not np.all(np.isfinite(pv)) or bool((pv < 0.0).any()) or bool((pv > 1.0).any()):
        raise ValueError("Probabilities must be finite and in [0, 1].")
    conf = np.maximum(pv, 1.0 - pv)
    preds = (pv >= 0.5).astype(np.int8)
    points: list[dict[str, Any]] = []
    covs: list[float] = []
    risks: list[float] = []
    for thr in thresholds:
        mask = conf >= float(thr)
        accepted = int(mask.sum())
        cov = float(accepted) / float(len(yv))
        if accepted == 0:
            points.append(
                {
                    "threshold": float(thr),
                    "coverage": 0.0,
                    "accepted": 0,
                    "rejected": len(yv),
                    "correct": 0,
                    "selective_accuracy": None,
                    "selective_risk": None,
                }
            )
            continue
        correct = int((preds[mask] == yv[mask]).sum())
        sel_acc = float(correct) / float(accepted)
        points.append(
            {
                "threshold": float(thr),
                "coverage": round(cov, 6),
                "accepted": accepted,
                "rejected": len(yv) - accepted,
                "correct": correct,
                "selective_accuracy": round(sel_acc, 6),
                "selective_risk": round(1.0 - sel_acc, 6),
            }
        )
        covs.append(cov)
        risks.append(1.0 - sel_acc)

    # Sort ascending by coverage for trapezoidal AURC integration
    if len(covs) >= 2:
        order = np.argsort(covs)
        c_arr = np.array(covs)[order]
        r_arr = np.array(risks)[order]
        aurc = float(np.trapezoid(r_arr, c_arr))
    else:
        aurc = None
    return {"points": points, "aurc": round(aurc, 6) if aurc is not None else None}


def build_future_eval_config() -> dict[str, Any]:
    """Declarative future nested-CV & bootstrap configuration (does NOT run training)."""
    return {
        "outer_folds": 5,
        "inner_folds": 3,
        "seed": 42,
        "group_by_user": True,
        "group_by_canonical_gamble_signature_for_unseen_game": True,
        "bootstrap_resamples": 2000,
        "bootstrap_ci_level": 0.95,
        "onboarding_budgets": list(ONBOARDING_BUDGETS),
        "prior_var_grid": [0.001, 0.003, 0.01, 0.03, 0.1],
        "group_var_bounds": [0.0001, 0.25],
    }


# ---------------------------------------------------------------------------
# Step 12 — Closed Beta Data Collection Contract (no PostgreSQL schema changes!)
# ---------------------------------------------------------------------------


class IndependentConsentFlags(BaseModel):
    """Four independent, revocable user consent scopes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_storage: bool = False
    individual_personalization: bool = False
    shared_training: bool = False
    behavioural_analysis: bool = False


class BetaDecisionEventContract(BaseModel):
    """Strict ML-side event contract for the 10-user internal closed beta.

    Enforces:
        - Prediction recorded STRICTLY BEFORE the corresponding answer timestamp.
        - Separate source categories (never mixes hypothetical & real-world outcomes).
        - Independent consent flags (zero automatic conversation capture).
        - Safe skip, correction revision, and deletion status fields.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pseudonymous_participant_id: str = Field(min_length=4, max_length=128)
    consent_revision: int = Field(ge=1)
    consent: IndependentConsentFlags
    experiment_id: str = Field(min_length=1, max_length=128)
    onboarding_policy_id: str = Field(min_length=1, max_length=128)
    question_id: str = Field(min_length=1, max_length=128)
    question_version: str = Field(min_length=1, max_length=64)
    scenario_family: str = Field(min_length=1, max_length=128)
    source_type: Literal[
        "hypothetical_scenario",
        "observed_game_decision",
        "self_reported_real_life",
        "verified_real_world_outcome",
    ]
    locale: Literal["en", "hi", "gu", "hi-Latn", "gu-Latn"]
    canonical_option_ordering: tuple[str, str]
    displayed_option_ordering: tuple[str, str]
    evidence_budget: int = Field(ge=0)
    prediction_timestamp: datetime
    prediction_probability: float = Field(ge=0.0, le=1.0)
    population_prediction: float = Field(ge=0.0, le=1.0)
    personalized_prediction: float = Field(ge=0.0, le=1.0)
    model_version: str = Field(min_length=1, max_length=64)
    actual_choice: Literal["A", "B", "SKIPPED"]
    choice_timestamp: datetime
    skip_status: bool = False
    correction_revision: int = Field(default=0, ge=0)
    optional_feedback: str | None = Field(default=None, max_length=512)
    optional_later_outcome: str | None = Field(default=None, max_length=512)
    data_deletion_status: Literal["ACTIVE", "DELETION_REQUESTED", "DELETED"] = "ACTIVE"

    @model_validator(mode="after")
    def _validate_invariants(self) -> BetaDecisionEventContract:
        if (
            self.prediction_timestamp.tzinfo is None
            or self.choice_timestamp.tzinfo is None
        ):
            raise ValueError(
                "prediction_timestamp and choice_timestamp must be timezone-aware."
            )
        if self.prediction_timestamp >= self.choice_timestamp:
            raise ValueError(
                "prediction_timestamp must be strictly earlier than choice_timestamp."
            )
        if self.skip_status != (self.actual_choice == "SKIPPED"):
            raise ValueError("skip_status must match (actual_choice == 'SKIPPED').")
        if set(self.canonical_option_ordering) != set(self.displayed_option_ordering):
            raise ValueError(
                "displayed_option_ordering must be a permutation of canonical_option_ordering."
            )
        return self
