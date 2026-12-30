"""Regularized personalized logistic choice model for HUMAN.EXE Digital Self.

Mathematical structure:
    P(user chooses B) = sigmoid((global_weights + user_adjustment) . (features_B - features_A))

IMPORTANT:
- Completely separate from the Choices13K aggregate risky-choice model.
- Never initialized from Choices13K gamble weights.
- Production status: AWAITING_CONSENTED_USER_DATA.
- Cold-start fallback returns explicitly labelled heuristic preference scores,
  NOT calibrated probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.features.preference_features import (
    BEHAVIOURAL_DIMENSIONS,
    compute_option_diff,
)
from src.utils.reproducibility import utc_now_iso

MODEL_STATUS_NO_DATA = "AWAITING_CONSENTED_USER_DATA"


@dataclass
class DecisionObservation:
    """Single observed binary choice with explicit consent and leakage controls."""

    decision_id: str
    pseudonymous_user_id: str
    option_a_features: Mapping[str, float | None]
    option_b_features: Mapping[str, float | None]
    actual_choice: str  # "A", "B", or "SKIPPED"
    personal_training_consent: bool
    assistance_shown: bool = False
    is_correction: bool = False
    weight: float = 1.0
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class UserModelSnapshot:
    """Versioned parameter snapshot supporting rollback and auditing."""

    version: int
    user_adjustment: np.ndarray
    evidence_count: int
    created_at: str
    note: str = ""


class PersonalizedChoiceModel:
    """Hierarchical regularized logistic choice model with per-user isolation."""

    def __init__(
        self,
        global_weights: np.ndarray | None = None,
        global_l2: float = 1.0,
        base_user_l2: float = 5.0,
        min_evidence_for_calibrated: int = 10,
    ):
        n_dim = len(BEHAVIOURAL_DIMENSIONS)
        self.dimensions = BEHAVIOURAL_DIMENSIONS
        self.global_weights = (
            np.zeros(n_dim, dtype=np.float64)
            if global_weights is None
            else np.asarray(global_weights, dtype=np.float64).copy()
        )
        if self.global_weights.shape != (n_dim,):
            raise ValueError(
                f"Expected global_weights shape ({n_dim},), got {self.global_weights.shape}"
            )

        self.global_l2 = float(global_l2)
        self.base_user_l2 = float(base_user_l2)
        self.min_evidence_for_calibrated = int(min_evidence_for_calibrated)

        # Strictly isolated per-user state
        self._user_adjustments: dict[str, np.ndarray] = {}
        self._user_evidence_counts: dict[str, int] = {}
        self._user_history: dict[str, list[UserModelSnapshot]] = {}
        self._user_observations: dict[str, list[DecisionObservation]] = {}
        self._user_questionnaire_priors: dict[str, np.ndarray] = {}

    def _effective_user_l2(self, n_obs: int) -> float:
        """Stronger shrinkage toward global weights when personal evidence is limited."""
        return self.base_user_l2 * (1.0 + 5.0 / (1.0 + max(0, n_obs)))

    def set_questionnaire_prior(
        self,
        pseudonymous_user_id: str,
        stated_weights: Mapping[str, float],
    ) -> None:
        """Set cold-start questionnaire preference prior for a specific user."""
        prior = np.zeros(len(self.dimensions), dtype=np.float64)
        for i, dim in enumerate(self.dimensions):
            if dim in stated_weights and stated_weights[dim] is not None:
                val = float(stated_weights[dim])
                if not np.isfinite(val):
                    raise ValueError(f"Non-finite prior for {dim!r}: {val}")
                prior[i] = np.clip(val, -3.0, 3.0)
        self._user_questionnaire_priors[pseudonymous_user_id] = prior

    def get_user_weights(self, pseudonymous_user_id: str) -> np.ndarray:
        """Return effective weight vector (global + user_adjustment)."""
        adj = self._user_adjustments.get(
            pseudonymous_user_id, np.zeros(len(self.dimensions), dtype=np.float64)
        )
        return self.global_weights + adj

    def get_user_version(self, pseudonymous_user_id: str) -> int:
        hist = self._user_history.get(pseudonymous_user_id, [])
        return hist[-1].version if hist else 0

    def get_evidence_count(self, pseudonymous_user_id: str) -> int:
        return self._user_evidence_counts.get(pseudonymous_user_id, 0)

    def predict(
        self,
        pseudonymous_user_id: str,
        option_a_features: Mapping[str, float | None],
        option_b_features: Mapping[str, float | None],
    ) -> dict[str, Any]:
        """Predict choice preference BEFORE updating on any outcome."""
        pair = compute_option_diff(option_a_features, option_b_features)
        n_obs = self.get_evidence_count(pseudonymous_user_id)

        if n_obs == 0 and pseudonymous_user_id in self._user_questionnaire_priors:
            # Cold-start heuristic preference score (explicitly NOT a calibrated probability)
            w_prior = self._user_questionnaire_priors[pseudonymous_user_id]
            raw_logit = float(np.dot(w_prior, pair.diff_vector))
            score_b = float(expit(np.clip(raw_logit, -20.0, 20.0)))
            return {
                "pseudonymous_user_id": pseudonymous_user_id,
                "score_choose_b": round(score_b, 6),
                "score_choose_a": round(1.0 - score_b, 6),
                "output_type": "heuristic_preference_score_not_calibrated_probability",
                "status": MODEL_STATUS_NO_DATA,
                "evidence_count": 0,
                "model_version": self.get_user_version(pseudonymous_user_id),
                "missing_dimensions": list(pair.missing_dimensions),
            }

        w = self.get_user_weights(pseudonymous_user_id)
        logit = float(np.dot(w, pair.diff_vector))
        prob_b = float(expit(np.clip(logit, -20.0, 20.0)))

        if n_obs == 0:
            output_type = "cold_start_neutral_prior_not_calibrated"
            status = MODEL_STATUS_NO_DATA
        elif n_obs < self.min_evidence_for_calibrated:
            output_type = "low_evidence_regularized_estimate"
            status = "ACTIVE_LOW_EVIDENCE"
        else:
            output_type = "personalized_logistic_probability"
            status = "ACTIVE"

        return {
            "pseudonymous_user_id": pseudonymous_user_id,
            "score_choose_b": round(prob_b, 6),
            "score_choose_a": round(1.0 - prob_b, 6),
            "output_type": output_type,
            "status": status,
            "evidence_count": n_obs,
            "model_version": self.get_user_version(pseudonymous_user_id),
            "missing_dimensions": list(pair.missing_dimensions),
        }

    def record_and_update(
        self,
        obs: DecisionObservation,
        allow_assisted: bool = False,
    ) -> dict[str, Any]:
        """Record an independent choice (with consent enforcement) and update only that user's adjustment."""
        if not obs.personal_training_consent:
            return {"updated": False, "reason": "consent_not_granted"}
        if obs.actual_choice not in ("A", "B"):
            return {"updated": False, "reason": "non_binary_or_skipped_choice"}
        if obs.assistance_shown and not allow_assisted:
            return {"updated": False, "reason": "assisted_choice_excluded_by_default"}

        uid = obs.pseudonymous_user_id
        user_obs = self._user_observations.setdefault(uid, [])
        user_obs.append(obs)

        # Build design matrix strictly from this user's eligible observations
        X_list, y_list, w_list = [], [], []
        for item in user_obs:
            pair = compute_option_diff(item.option_a_features, item.option_b_features)
            X_list.append(pair.diff_vector)
            y_list.append(1.0 if item.actual_choice == "B" else 0.0)
            w_list.append(float(item.weight))

        X = np.vstack(X_list)
        y = np.asarray(y_list, dtype=np.float64)
        sample_w = np.asarray(w_list, dtype=np.float64)
        n_obs = len(user_obs)
        l2 = self._effective_user_l2(n_obs)

        # Optimize user_adjustment with L2 shrinkage toward zero
        g_w = self.global_weights

        def obj(delta: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(X @ (g_w + delta), -25.0, 25.0)
            p = expit(z)
            eps = 1e-12
            pc = np.clip(p, eps, 1.0 - eps)
            nll = -np.sum(sample_w * (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
            reg = 0.5 * l2 * float(np.dot(delta, delta))
            grad = X.T @ (sample_w * (p - y)) + l2 * delta
            return float(nll + reg), grad

        init = self._user_adjustments.get(
            uid, np.zeros(len(self.dimensions), dtype=np.float64)
        ).copy()
        res = minimize(obj, init, jac=True, method="L-BFGS-B")
        new_adj = res.x.copy()

        self._user_adjustments[uid] = new_adj
        self._user_evidence_counts[uid] = n_obs
        next_ver = self.get_user_version(uid) + 1
        snap = UserModelSnapshot(
            version=next_ver,
            user_adjustment=new_adj.copy(),
            evidence_count=n_obs,
            created_at=utc_now_iso(),
            note="correction" if obs.is_correction else "choice_update",
        )
        self._user_history.setdefault(uid, []).append(snap)

        return {
            "updated": True,
            "model_version": next_ver,
            "evidence_count": n_obs,
            "effective_l2": round(l2, 4),
            "converged": bool(res.success),
        }

    def rollback_user(self, pseudonymous_user_id: str, target_version: int) -> bool:
        """Roll back a specific user's adjustment vector to a prior version."""
        hist = self._user_history.get(pseudonymous_user_id, [])
        for snap in hist:
            if snap.version == target_version:
                self._user_adjustments[pseudonymous_user_id] = (
                    snap.user_adjustment.copy()
                )
                self._user_evidence_counts[pseudonymous_user_id] = snap.evidence_count
                return True
        return False

    def delete_user_data(self, pseudonymous_user_id: str) -> dict[str, bool]:
        """Privacy hook: permanently erase all observations, priors, and parameters for one user."""
        existed = any(
            pseudonymous_user_id in store
            for store in (
                self._user_adjustments,
                self._user_evidence_counts,
                self._user_history,
                self._user_observations,
                self._user_questionnaire_priors,
            )
        )
        self._user_adjustments.pop(pseudonymous_user_id, None)
        self._user_evidence_counts.pop(pseudonymous_user_id, None)
        self._user_history.pop(pseudonymous_user_id, None)
        self._user_observations.pop(pseudonymous_user_id, None)
        self._user_questionnaire_priors.pop(pseudonymous_user_id, None)
        return {"deleted": existed, "pseudonymous_user_id": pseudonymous_user_id}
