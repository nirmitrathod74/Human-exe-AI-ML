"""Fixed & versioned Personalized Decision Engine v2 (independent of Choices13K).

Fixes all v1 audit bugs (A6-A9):
- Strict `decision_id` idempotency (duplicate submissions never inflate evidence count)
- Revision-tracked decision corrections (supersedes prior active observation and rebuilds)
- Snapshot rollback restores BOTH parameters AND active evidence set (decoupled `active_version`)
- Separate consent categories (profile_storage, personal_training, shared_training, behavioural_analysis)
- Configurable cold-start states: NO_DATA, QUESTIONNAIRE_ONLY, LIMITED_EVIDENCE,
  PERSONALIZED_UNCALIBRATED, PERSONALIZED_VALIDATED (requires held-out evidence)
- Prediction-before-update prequential metrics (accuracy, Brier, log-loss)
- Shared global model training with user-balanced sample weights
- Optional exponential recency decay weighting (half-life in days)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.features.preference_features import BEHAVIOURAL_DIMENSIONS, compute_option_diff
from src.utils.reproducibility import utc_now_iso

COLD_START_NO_DATA = "NO_DATA"
COLD_START_QUESTIONNAIRE = "QUESTIONNAIRE_ONLY"
COLD_START_LIMITED = "LIMITED_EVIDENCE"
COLD_START_UNCALIBRATED = "PERSONALIZED_UNCALIBRATED"
COLD_START_VALIDATED = "PERSONALIZED_VALIDATED"


@dataclass(frozen=True)
class ConsentState:
    profile_storage: bool = False
    personal_training: bool = False
    shared_training: bool = False
    behavioural_analysis: bool = False
    consent_version: str = "1.0"
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass
class DecisionRecordV2:
    decision_id: str
    pseudonymous_user_id: str
    scenario_id: str
    option_a_features: Mapping[str, float | None]
    option_b_features: Mapping[str, float | None]
    actual_choice: str  # "A", "B", or "SKIPPED"
    personal_training_consent: bool
    shared_training_consent: bool = False
    assistance_shown: bool = False
    revision_number: int = 1
    is_active: bool = True
    choice_timestamp: str = field(default_factory=utc_now_iso)
    base_weight: float = 1.0


@dataclass
class UserVersionSnapshotV2:
    version: int
    user_adjustment: np.ndarray
    active_decision_ids: frozenset[str]
    evidence_count: int
    global_model_version: str
    created_at: str
    note: str = ""


def _binary_log_loss_single(p: float, y: float) -> float:
    pc = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(-(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)))


def parse_timezone_aware_iso(iso_ts: str) -> datetime:
    """Parse an ISO-8601 timestamp strictly requiring timezone awareness."""
    if not isinstance(iso_ts, str) or not iso_ts.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string.")
    dt = datetime.fromisoformat(iso_ts.strip())
    if dt.tzinfo is None:
        raise ValueError(
            f"Timestamp must be timezone-aware (UTC offset or 'Z'): {iso_ts!r}"
        )
    return dt.astimezone(UTC)


def compute_recency_weight(
    iso_ts: str,
    half_life_days: float,
    ref_dt: datetime | None = None,
) -> float:
    """Compute exponential recency weight: exp(-ln(2) * age_days / half_life_days).

    Rejects invalid half_life_days (<= 0 or non-finite), invalid/naive timestamps,
    and negative ages (timestamps in the future relative to ref_dt).
    """
    if (
        isinstance(half_life_days, bool)
        or not math.isfinite(float(half_life_days))
        or float(half_life_days) <= 0.0
    ):
        raise ValueError(
            f"half_life_days must be a finite positive number, got {half_life_days!r}"
        )
    dt = parse_timezone_aware_iso(iso_ts)
    if ref_dt is None:
        now = datetime.now(UTC)
    else:
        if ref_dt.tzinfo is None:
            raise ValueError("ref_dt must be timezone-aware.")
        now = ref_dt.astimezone(UTC)
    age_days = (now - dt).total_seconds() / 86400.0
    if age_days < -1e-6:
        raise ValueError(
            f"Negative decision age is invalid (future timestamp): age_days={age_days:.6f}"
        )
    age_days = max(0.0, age_days)
    return float(math.exp(-math.log(2.0) * age_days / float(half_life_days)))


def _age_days(iso_ts: str, ref_dt: datetime | None = None) -> float:
    dt = parse_timezone_aware_iso(iso_ts)
    if ref_dt is None:
        now = datetime.now(UTC)
    else:
        if ref_dt.tzinfo is None:
            raise ValueError("ref_dt must be timezone-aware.")
        now = ref_dt.astimezone(UTC)
    age = (now - dt).total_seconds() / 86400.0
    if age < -1e-6:
        raise ValueError(
            f"Negative decision age is invalid (future timestamp): age_days={age:.6f}"
        )
    return max(0.0, age)


class PersonalizedChoiceEngineV2:
    """Production-oriented individual logistic choice model with strict isolation and consistency."""

    def __init__(
        self,
        global_weights: np.ndarray | None = None,
        global_model_version: str = "global_v0_zero",
        global_l2: float = 1.0,
        base_user_l2: float = 5.0,
        limited_evidence_threshold: int = 5,
        personalized_threshold: int = 15,
        half_life_days: float | None = None,
        min_observed_dimensions: int = 1,
    ):
        n_dim = len(BEHAVIOURAL_DIMENSIONS)
        self.dimensions = BEHAVIOURAL_DIMENSIONS
        self.global_weights = (
            np.zeros(n_dim, dtype=np.float64)
            if global_weights is None
            else np.asarray(global_weights, dtype=np.float64).copy()
        )
        self.global_model_version = global_model_version
        self.global_l2 = float(global_l2)
        self.base_user_l2 = float(base_user_l2)
        self.limited_evidence_threshold = int(limited_evidence_threshold)
        self.personalized_threshold = int(personalized_threshold)
        self.half_life_days = half_life_days
        self.min_observed_dimensions = int(min_observed_dimensions)

        # Strictly isolated per-user state
        self._consents: dict[str, ConsentState] = {}
        self._priors: dict[str, np.ndarray] = {}
        self._decisions: dict[
            str, dict[str, DecisionRecordV2]
        ] = {}  # uid -> {decision_id: record}
        self._revisions: dict[
            str, list[DecisionRecordV2]
        ] = {}  # uid -> revision audit log
        self._adjustments: dict[str, np.ndarray] = {}
        self._active_version: dict[str, int] = {}
        self._history: dict[str, list[UserVersionSnapshotV2]] = {}
        self._prequential: dict[str, list[dict[str, float]]] = {}
        self._heldout_validated: set[str] = set()

    # ---------- Consent ----------
    def set_consent(self, uid: str, consent: ConsentState) -> None:
        self._consents[uid] = consent

    def get_consent(self, uid: str) -> ConsentState:
        return self._consents.get(uid, ConsentState())

    # ---------- Preferences (explicit profile update, never mutated by predict) ----------
    def update_questionnaire_prior(
        self, uid: str, stated_weights: Mapping[str, float]
    ) -> None:
        prior = np.zeros(len(self.dimensions), dtype=np.float64)
        for i, dim in enumerate(self.dimensions):
            val = stated_weights.get(dim)
            if val is not None:
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite preference weight for {dim!r}")
                prior[i] = np.clip(fv, -3.0, 3.0)
        self._priors[uid] = prior

    # ---------- Version & state getters ----------
    def get_active_version(self, uid: str) -> int:
        return self._active_version.get(uid, 0)

    def get_versions(self, uid: str) -> list[dict[str, Any]]:
        active_v = self.get_active_version(uid)
        return [
            {
                "version": s.version,
                "is_active": s.version == active_v,
                "evidence_count": s.evidence_count,
                "global_model_version": s.global_model_version,
                "created_at": s.created_at,
                "note": s.note,
            }
            for s in self._history.get(uid, [])
        ]

    def get_active_decisions(self, uid: str) -> list[DecisionRecordV2]:
        return [d for d in self._decisions.get(uid, {}).values() if d.is_active]

    def get_status(self, uid: str) -> dict[str, Any]:
        active = self.get_active_decisions(uid)
        n_elig = sum(
            1
            for d in active
            if d.actual_choice in ("A", "B")
            and not d.assistance_shown
            and d.personal_training_consent
        )
        if n_elig == 0:
            state = (
                COLD_START_QUESTIONNAIRE if uid in self._priors else COLD_START_NO_DATA
            )
        elif n_elig < self.limited_evidence_threshold:
            state = COLD_START_LIMITED
        elif uid in self._heldout_validated:
            state = COLD_START_VALIDATED
        else:
            state = COLD_START_UNCALIBRATED

        preq = self._prequential.get(uid, [])
        preq_summary = None
        if preq:
            acc = float(np.mean([r["correct"] for r in preq]))
            brier = float(np.mean([r["brier"] for r in preq]))
            ll = float(np.mean([r["log_loss"] for r in preq]))
            preq_summary = {
                "n_predictions": len(preq),
                "accuracy": round(acc, 4),
                "brier_score": round(brier, 4),
                "log_loss": round(ll, 4),
            }

        return {
            "pseudonymous_user_id": uid,
            "cold_start_state": state,
            "active_version": self.get_active_version(uid),
            "total_active_decisions": len(active),
            "eligible_training_evidence": n_elig,
            "global_model_version": self.global_model_version,
            "has_questionnaire_prior": uid in self._priors,
            "prequential_metrics": preq_summary,
        }

    # ---------- Prediction (PURE / SIDE-EFFECT FREE) ----------
    def predict(
        self,
        uid: str,
        option_a_features: Mapping[str, float | None],
        option_b_features: Mapping[str, float | None],
    ) -> dict[str, Any]:
        """Pure prediction — NEVER mutates user profile, priors, or model state."""
        pair = compute_option_diff(option_a_features, option_b_features)
        if int(np.sum(pair.observed_mask)) < self.min_observed_dimensions:
            raise ValueError(
                "Insufficient observed behavioural dimensions to generate a prediction."
            )

        status = self.get_status(uid)
        state = status["cold_start_state"]
        n_elig = status["eligible_training_evidence"]

        if state == COLD_START_QUESTIONNAIRE:
            w = self._priors[uid]
            output_type = "heuristic_preference_score_not_calibrated_probability"
        elif state == COLD_START_NO_DATA:
            w = self.global_weights
            output_type = "cold_start_global_or_neutral_prior"
        else:
            # No double-counting: fitted delta is anchored to (prior - global_weights) via L2 regularization,
            # so effective_weights = global_weights + delta smoothly transitions from prior -> MLE.
            delta = self._adjustments.get(
                uid, np.zeros(len(self.dimensions), dtype=np.float64)
            )
            w = self.global_weights + delta
            output_type = (
                "personalized_validated_probability"
                if state == COLD_START_VALIDATED
                else "personalized_uncalibrated_estimate"
            )

        logit = float(np.clip(np.dot(w, pair.diff_vector), -25.0, 25.0))
        prob_b = float(expit(logit))
        return {
            "pseudonymous_user_id": uid,
            "score_choose_b": round(prob_b, 6),
            "score_choose_a": round(1.0 - prob_b, 6),
            "cold_start_state": state,
            "output_type": output_type,
            "active_version": status["active_version"],
            "evidence_count": n_elig,
            "missing_dimensions": list(pair.missing_dimensions),
        }

    # ---------- Internal Refit from Active Evidence ----------
    def _refit_user_from_active(self, uid: str, note: str) -> dict[str, Any]:
        # Re-check consent before reading evidence
        user_consent = self.get_consent(uid)
        active = self.get_active_decisions(uid)
        elig = [
            d
            for d in active
            if d.actual_choice in ("A", "B")
            and not d.assistance_shown
            and d.personal_training_consent
            and (
                user_consent.personal_training
                if uid in self._consents
                else d.personal_training_consent
            )
        ]

        if not elig:
            self._adjustments[uid] = np.zeros(len(self.dimensions), dtype=np.float64)
            next_v = max([s.version for s in self._history.get(uid, [])], default=0) + 1
            snap = UserVersionSnapshotV2(
                version=next_v,
                user_adjustment=self._adjustments[uid].copy(),
                active_decision_ids=frozenset(),
                evidence_count=0,
                global_model_version=self.global_model_version,
                created_at=utc_now_iso(),
                note=note,
            )
            self._history.setdefault(uid, []).append(snap)
            self._active_version[uid] = next_v
            return {"updated": True, "active_version": next_v, "evidence_count": 0}

        X_rows, y_rows, w_rows = [], [], []
        for d in elig:
            pair = compute_option_diff(d.option_a_features, d.option_b_features)
            X_rows.append(pair.diff_vector)
            y_rows.append(1.0 if d.actual_choice == "B" else 0.0)
            wt = float(d.base_weight)
            if self.half_life_days is not None:
                wt *= compute_recency_weight(d.choice_timestamp, self.half_life_days)
            w_rows.append(wt)

        X = np.vstack(X_rows)
        y = np.asarray(y_rows, dtype=np.float64)
        sw = np.asarray(w_rows, dtype=np.float64)
        l2 = self.base_user_l2 * (1.0 + 5.0 / (1.0 + len(elig)))
        g_w = self.global_weights
        # Prior-anchored regularization: L(delta) = loss(g_w + delta) + 0.5*l2*||delta - prior_adj||^2
        # Prevents both abrupt disappearance after 1 choice AND double-counting prior + delta!
        prior_adj = (
            (self._priors[uid] - g_w)
            if uid in self._priors
            else np.zeros(len(self.dimensions), dtype=np.float64)
        )

        def obj(delta: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(X @ (g_w + delta), -30.0, 30.0)
            loss_vec = np.logaddexp(0.0, z) - y * z
            diff_prior = delta - prior_adj
            loss = float(
                np.sum(sw * loss_vec) + 0.5 * l2 * np.dot(diff_prior, diff_prior)
            )
            p = expit(z)
            grad = X.T @ (sw * (p - y)) + l2 * diff_prior
            return loss, grad

        init = self._adjustments.get(
            uid, np.zeros(len(self.dimensions), dtype=np.float64)
        ).copy()
        res = minimize(obj, init, jac=True, method="L-BFGS-B")
        if not res.success or not np.all(np.isfinite(res.x)):
            return {"updated": False, "reason": "optimizer_failed_kept_previous_model"}

        # Re-check consent immediately prior to activating new version
        if uid in self._consents and not self._consents[uid].personal_training:
            return {"updated": False, "reason": "consent_revoked_before_activation"}

        new_delta = res.x.copy()
        self._adjustments[uid] = new_delta
        next_v = max([s.version for s in self._history.get(uid, [])], default=0) + 1
        snap = UserVersionSnapshotV2(
            version=next_v,
            user_adjustment=new_delta.copy(),
            active_decision_ids=frozenset(d.decision_id for d in elig),
            evidence_count=len(elig),
            global_model_version=self.global_model_version,
            created_at=utc_now_iso(),
            note=note,
        )
        self._history.setdefault(uid, []).append(snap)
        self._active_version[uid] = next_v
        return {
            "updated": True,
            "active_version": next_v,
            "evidence_count": len(elig),
            "effective_l2": round(l2, 4),
        }

    # ---------- Decision Submission (Idempotent + Prediction-Before-Update) ----------
    def submit_decision(self, rec: DecisionRecordV2) -> dict[str, Any]:
        uid = rec.pseudonymous_user_id
        if rec.actual_choice not in ("A", "B", "SKIPPED"):
            return {
                "accepted": False,
                "duplicate": False,
                "updated": False,
                "reason": "invalid_choice",
            }
        parse_timezone_aware_iso(rec.choice_timestamp)
        user_store = self._decisions.setdefault(uid, {})

        # Strict idempotency check
        if rec.decision_id in user_store:
            return {
                "accepted": False,
                "duplicate": True,
                "reason": "duplicate_decision_id",
                "active_version": self.get_active_version(uid),
            }

        # Prediction BEFORE update (for prequential scoring)
        pre_pred = None
        if rec.actual_choice in ("A", "B"):
            try:
                pre_pred = self.predict(
                    uid, rec.option_a_features, rec.option_b_features
                )
                y_val = 1.0 if rec.actual_choice == "B" else 0.0
                p_b = float(pre_pred["score_choose_b"])
                self._prequential.setdefault(uid, []).append(
                    {
                        "correct": 1.0 if ((p_b >= 0.5) == (y_val == 1.0)) else 0.0,
                        "brier": (p_b - y_val) ** 2,
                        "log_loss": _binary_log_loss_single(p_b, y_val),
                    }
                )
            except ValueError:
                pre_pred = None

        user_store[rec.decision_id] = rec
        self._revisions.setdefault(uid, []).append(rec)

        if not rec.personal_training_consent:
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "consent_not_granted",
                "prediction_before_choice": pre_pred,
            }
        if rec.actual_choice not in ("A", "B"):
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "skipped_choice",
                "prediction_before_choice": pre_pred,
            }
        if rec.assistance_shown:
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "assisted_choice_excluded",
                "prediction_before_choice": pre_pred,
            }

        upd = self._refit_user_from_active(uid, note=f"decision:{rec.decision_id}")
        upd.update(
            {"accepted": True, "duplicate": False, "prediction_before_choice": pre_pred}
        )
        return upd

    # ---------- Decision Correction (Supersedes prior observation) ----------
    def correct_decision(
        self,
        uid: str,
        decision_id: str,
        new_choice: str,
        personal_training_consent: bool,
    ) -> dict[str, Any]:
        user_store = self._decisions.get(uid, {})
        if decision_id not in user_store:
            return {"updated": False, "reason": "decision_not_found"}
        if new_choice not in ("A", "B", "SKIPPED"):
            return {"updated": False, "reason": "invalid_choice"}

        old = user_store[decision_id]
        old.is_active = False  # Deactivate superseded record
        revised = DecisionRecordV2(
            decision_id=decision_id,
            pseudonymous_user_id=uid,
            scenario_id=old.scenario_id,
            option_a_features=old.option_a_features,
            option_b_features=old.option_b_features,
            actual_choice=new_choice,
            personal_training_consent=personal_training_consent,
            shared_training_consent=old.shared_training_consent,
            assistance_shown=False,
            revision_number=old.revision_number + 1,
            is_active=True,
            choice_timestamp=utc_now_iso(),
            base_weight=old.base_weight,
        )
        user_store[decision_id] = revised
        self._revisions.setdefault(uid, []).append(revised)
        return self._refit_user_from_active(
            uid, note=f"correction:{decision_id}:rev{revised.revision_number}"
        )

    # ---------- Consistent Rollback (Restores parameters AND active evidence set) ----------
    def rollback_user(self, uid: str, target_version: int) -> bool:
        hist = self._history.get(uid, [])
        target_snap = next((s for s in hist if s.version == target_version), None)
        if target_snap is None:
            return False

        # Restore parameters AND deactivate observations not in the target snapshot
        self._adjustments[uid] = target_snap.user_adjustment.copy()
        self._active_version[uid] = target_snap.version
        for did, rec in self._decisions.get(uid, {}).items():
            rec.is_active = did in target_snap.active_decision_ids
        return True

    # ---------- Shared Global Model Trainer (user-balanced weights, shared consent only) ----------
    @staticmethod
    def fit_shared_global_model(
        records: Sequence[DecisionRecordV2],
        global_l2: float = 1.0,
        user_balanced: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        eligible = [
            r
            for r in records
            if r.is_active
            and r.shared_training_consent
            and not r.assistance_shown
            and r.actual_choice in ("A", "B")
        ]
        if not eligible:
            return np.zeros(len(BEHAVIOURAL_DIMENSIONS), dtype=np.float64), {
                "status": "AWAITING_CONSENTED_USER_DATA",
                "eligible_records": 0,
                "unique_users": 0,
            }

        counts_by_user: dict[str, int] = {}
        for r in eligible:
            counts_by_user[r.pseudonymous_user_id] = (
                counts_by_user.get(r.pseudonymous_user_id, 0) + 1
            )

        X_rows, y_rows, w_rows = [], [], []
        for r in eligible:
            pair = compute_option_diff(r.option_a_features, r.option_b_features)
            X_rows.append(pair.diff_vector)
            y_rows.append(1.0 if r.actual_choice == "B" else 0.0)
            w = 1.0 / counts_by_user[r.pseudonymous_user_id] if user_balanced else 1.0
            w_rows.append(w * r.base_weight)

        X = np.vstack(X_rows)
        y = np.asarray(y_rows, dtype=np.float64)
        sw = np.asarray(w_rows, dtype=np.float64)

        def obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(X @ beta, -30.0, 30.0)
            loss = float(
                np.sum(sw * (np.logaddexp(0.0, z) - y * z))
                + 0.5 * global_l2 * np.dot(beta, beta)
            )
            grad = X.T @ (sw * (expit(z) - y)) + global_l2 * beta
            return loss, grad

        res = minimize(
            obj,
            np.zeros(len(BEHAVIOURAL_DIMENSIONS), dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        return res.x.copy(), {
            "status": "TRAINED",
            "eligible_records": len(eligible),
            "unique_users": len(counts_by_user),
            "converged": bool(res.success),
        }

    # ---------- Privacy Deletion Hook ----------
    def delete_user_data(self, uid: str) -> dict[str, Any]:
        existed = any(
            uid in store
            for store in (
                self._consents,
                self._priors,
                self._decisions,
                self._revisions,
                self._adjustments,
                self._active_version,
                self._history,
                self._prequential,
            )
        )
        for store in (
            self._consents,
            self._priors,
            self._decisions,
            self._revisions,
            self._adjustments,
            self._active_version,
            self._history,
            self._prequential,
        ):
            store.pop(uid, None)
        self._heldout_validated.discard(uid)
        return {"deleted": existed, "pseudonymous_user_id": uid}
