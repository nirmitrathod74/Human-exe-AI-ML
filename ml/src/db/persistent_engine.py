"""Database-backed persistent personalization service (single source of truth).

Connects FastAPI routes -> MLRepository -> PostgreSQL (or isolated SQLite for unit tests).
Never silently falls back to in-memory storage on database failure.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sqlalchemy.orm import Session

from src.db.models import (
    MLDecision,
    MLModelVersion,
    MLPersonalParameter,
    MLPreferenceVersion,
)
from src.db.repository import (
    ConcurrencyConflictError,
    ConsentChangedError,
    MLRepository,
    consent_record_allows,
)
from src.features.preference_features import BEHAVIOURAL_DIMENSIONS, compute_option_diff

FEATURE_SCHEMA_VERSION = "hbd1_v1"
GLOBAL_MODEL_VERSION = "global_v0_zero"
TRAINING_CONFIG_REF = "l2_logistic_v2"


def _build_personal_objective(
    X: np.ndarray,
    y: np.ndarray,
    global_weights: np.ndarray,
    prior_adjustment: np.ndarray,
    l2_penalty: float,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Pure prior-anchored regularized logistic objective & gradient (resolves TD-05 / B023)."""

    def _objective(delta: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X @ (global_weights + delta), -30.0, 30.0)
        diff_prior = delta - prior_adjustment
        loss = float(
            np.sum(np.logaddexp(0.0, z) - y * z)
            + 0.5 * l2_penalty * np.dot(diff_prior, diff_prior)
        )
        grad = X.T @ (expit(z) - y) + l2_penalty * diff_prior
        return loss, grad

    return _objective


class PersistentPersonalizationService:
    """Transactional DB-backed personalization service with optimistic concurrency & DB consent enforcement."""

    def __init__(
        self,
        session: Session,
        global_weights: np.ndarray | None = None,
        base_user_l2: float = 5.0,
        limited_evidence_threshold: int = 5,
        personalized_threshold: int = 15,
    ):
        self.session = session
        self.repo = MLRepository(session)
        self.dimensions = BEHAVIOURAL_DIMENSIONS
        self.global_weights = (
            np.zeros(len(self.dimensions), dtype=np.float64)
            if global_weights is None
            else np.asarray(global_weights, dtype=np.float64).copy()
        )
        self.base_user_l2 = float(base_user_l2)
        self.limited_evidence_threshold = int(limited_evidence_threshold)
        self.personalized_threshold = int(personalized_threshold)

    def _validate_weights_vector(
        self, values: list[float], feature_names: list[str] | None = None
    ) -> np.ndarray:
        if len(values) != len(self.dimensions):
            raise ValueError(
                f"Weight dimension mismatch: expected {len(self.dimensions)}, got {len(values)}"
            )
        if feature_names is not None and list(feature_names) != list(self.dimensions):
            raise ValueError(
                "Stored feature_names order is incompatible with current schema."
            )
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Stored model weights contain non-finite values.")
        return arr

    def _latest_prior(self, uid: str) -> np.ndarray | None:
        rec = (
            self.session.query(MLPreferenceVersion)
            .filter_by(pseudonymous_user_id=uid)
            .order_by(MLPreferenceVersion.version.desc())
            .first()
        )
        if rec is None:
            return None
        w = np.zeros(len(self.dimensions), dtype=np.float64)
        for i, d in enumerate(self.dimensions):
            if d in rec.stated_weights and rec.stated_weights[d] is not None:
                fv = float(rec.stated_weights[d])
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite preference weight for {d!r}")
                w[i] = float(np.clip(fv, -3.0, 3.0))
        return w

    def _active_params(self, uid: str) -> tuple[int, np.ndarray]:
        prof = self.repo.get_profile(uid)
        if prof is None or prof.active_model_version == 0:
            return 0, np.zeros(len(self.dimensions), dtype=np.float64)
        p_rec = (
            self.session.query(MLPersonalParameter)
            .filter_by(pseudonymous_user_id=uid, version=prof.active_model_version)
            .first()
        )
        if p_rec is None:
            return prof.active_model_version, np.zeros(
                len(self.dimensions), dtype=np.float64
            )
        if p_rec.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible stored feature_schema_version {p_rec.feature_schema_version!r}; expected {FEATURE_SCHEMA_VERSION!r}"
            )
        arr = self._validate_weights_vector(
            list(p_rec.delta_weights), p_rec.feature_names
        )
        return prof.active_model_version, arr

    def _compute_cold_start_state(self, n_elig: int, has_prior: bool) -> str:
        if n_elig == 0:
            return "QUESTIONNAIRE_ONLY" if has_prior else "NO_DATA"
        if n_elig < self.limited_evidence_threshold:
            return "LIMITED_EVIDENCE"
        return "PERSONALIZED_UNCALIBRATED"

    def _refit_and_persist(
        self, uid: str, note: str, max_retries: int = 6
    ) -> dict[str, Any]:
        for attempt in range(max_retries):
            # 1. Verify current DB consent before reading training evidence
            consent = self.repo.get_latest_consent(uid, populate_existing=True)
            if not consent_record_allows(consent, "personal_training"):
                return {
                    "updated": False,
                    "reason": "personal_training_consent_required",
                }
            assert consent is not None
            expected_consent_revision = int(consent.consent_revision)

            prof = self.repo.get_or_create_profile(uid)
            expected_row_version = int(prof.row_version)
            _, init_delta = self._active_params(uid)

            # 2. Load eligible active records strictly for this user
            rows = (
                self.session.query(MLDecision)
                .filter_by(
                    pseudonymous_user_id=uid,
                    is_active=True,
                    assistance_shown=False,
                    personal_training_consent=True,
                )
                .order_by(MLDecision.created_at.asc(), MLDecision.decision_id.asc())
                .all()
            )
            elig = [r for r in rows if r.actual_choice in ("A", "B")]
            has_prior = self._latest_prior(uid) is not None
            cold_state = self._compute_cold_start_state(len(elig), has_prior)

            next_v = (
                self.session.query(MLModelVersion.version)
                .filter_by(pseudonymous_user_id=uid)
                .order_by(MLModelVersion.version.desc())
                .first()
                or (0,)
            )[0] + 1

            # 3. Compute parameters WITHOUT holding DB locks during optimization
            if not elig:
                new_delta = np.zeros(len(self.dimensions), dtype=np.float64)
            else:
                X = np.vstack(
                    [
                        compute_option_diff(
                            r.option_a_features, r.option_b_features
                        ).diff_vector
                        for r in elig
                    ]
                )
                y = np.asarray(
                    [1.0 if r.actual_choice == "B" else 0.0 for r in elig],
                    dtype=np.float64,
                )
                l2 = self.base_user_l2 * (1.0 + 5.0 / (1.0 + len(elig)))
                g_w = self.global_weights
                prior_w = self._latest_prior(uid)
                prior_adj = (
                    (prior_w - g_w)
                    if prior_w is not None
                    else np.zeros(len(self.dimensions), dtype=np.float64)
                )

                obj = _build_personal_objective(X, y, g_w, prior_adj, l2)
                res = minimize(obj, init_delta, jac=True, method="L-BFGS-B")
                if not res.success or not np.all(np.isfinite(res.x)):
                    return {
                        "updated": False,
                        "reason": "optimizer_failed_kept_previous_model",
                    }
                new_delta = res.x.copy()

            # 4 & 5. Atomic consent-revision revalidation + commit under parent row lock
            try:
                self.repo.save_personal_model_version(
                    uid=uid,
                    version=next_v,
                    delta_weights=[float(v) for v in new_delta],
                    active_decision_ids=[r.decision_id for r in elig],
                    feature_names=list(self.dimensions),
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                    global_model_version=GLOBAL_MODEL_VERSION,
                    training_config_ref=TRAINING_CONFIG_REF,
                    expected_row_version=expected_row_version,
                    expected_consent_revision=expected_consent_revision,
                    require_personal_training_consent=True,
                    cold_start_state=cold_state,
                    note=note,
                )
                return {
                    "updated": True,
                    "active_version": next_v,
                    "evidence_count": len(elig),
                    "cold_start_state": cold_state,
                    "consent_revision": expected_consent_revision,
                }
            except ConsentChangedError as exc:
                return {
                    "updated": False,
                    "reason": str(exc),
                    "expected_consent_revision": expected_consent_revision,
                }
            except ConcurrencyConflictError:
                self.session.expire_all()
                if attempt + 1 >= max_retries:
                    raise

        return {"updated": False, "reason": "concurrency_conflict"}

    # ---------- Public Service Operations ----------
    def update_preferences(
        self, uid: str, stated_weights: Mapping[str, float]
    ) -> dict[str, Any]:
        cleaned: dict[str, float] = {}
        for k, v in stated_weights.items():
            if k not in self.dimensions:
                raise ValueError(f"Unknown behavioural dimension: {k!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite preference weight for {k!r}")
            cleaned[k] = float(np.clip(fv, -3.0, 3.0))
        rec = self.repo.save_preferences(
            uid, cleaned, feature_schema_version=FEATURE_SCHEMA_VERSION
        )
        return {
            "updated": True,
            "pseudonymous_user_id": uid,
            "preference_version": rec.version,
        }

    def get_consent(self, uid: str) -> dict[str, Any]:
        rec = self.repo.get_latest_consent(uid, populate_existing=True)
        if rec is None:
            return {
                "pseudonymous_user_id": uid,
                "profile_storage": False,
                "personal_training": False,
                "shared_training": False,
                "behavioural_analysis": False,
                "consent_version": "1.0",
                "consent_revision": 0,
                "requires_reconfirmation": False,
                "updated_at": None,
            }
        reconfirm = rec.requires_reconfirmation is not False
        return {
            "pseudonymous_user_id": uid,
            "profile_storage": False
            if reconfirm
            else consent_record_allows(rec, "profile_storage"),
            "personal_training": False
            if reconfirm
            else consent_record_allows(rec, "personal_training"),
            "shared_training": False
            if reconfirm
            else consent_record_allows(rec, "shared_training"),
            "behavioural_analysis": False
            if reconfirm
            else consent_record_allows(rec, "behavioural_analysis"),
            "consent_version": rec.consent_version,
            "consent_revision": int(rec.consent_revision),
            "requires_reconfirmation": reconfirm,
            "updated_at": rec.created_at.isoformat() if rec.created_at else None,
        }

    def set_consent(
        self,
        uid: str,
        profile_storage: bool,
        personal_training: bool,
        shared_training: bool,
        behavioural_analysis: bool,
        consent_version: str = "1.0",
    ) -> dict[str, Any]:
        rec = self.repo.record_consent(
            uid=uid,
            profile_storage=profile_storage,
            personal_training=personal_training,
            shared_training=shared_training,
            behavioural_analysis=behavioural_analysis,
            consent_version=consent_version,
        )
        return {
            "updated": True,
            "pseudonymous_user_id": uid,
            "profile_storage": bool(rec.profile_storage),
            "personal_training": bool(rec.personal_training),
            "shared_training": bool(rec.shared_training),
            "behavioural_analysis": bool(rec.behavioural_analysis),
            "consent_version": rec.consent_version,
            "consent_revision": int(rec.consent_revision),
            "requires_reconfirmation": bool(rec.requires_reconfirmation),
            "updated_at": rec.created_at.isoformat() if rec.created_at else None,
        }

    def predict(
        self,
        uid: str,
        option_a_features: Mapping[str, float | None],
        option_b_features: Mapping[str, float | None],
        log_prediction_event: bool = False,
        decision_id: str | None = None,
        *,
        _db_consent_granted: bool | None = None,
    ) -> dict[str, Any]:
        """Pure DB-backed prediction (never mutates profile/prior weights).

        Enforces current DB consent: if personal_training consent has been revoked,
        prior decisions and fitted personal delta weights are NOT used.
        """
        pair = compute_option_diff(option_a_features, option_b_features)
        if int(np.sum(pair.observed_mask)) < 1:
            raise ValueError(
                "Insufficient observed behavioural dimensions to generate a prediction."
            )

        # Fetch profile once; skip parameter/decision queries completely on cold-start users!
        prof = self.repo.get_profile(uid)
        if _db_consent_granted is not None:
            consent_ok = bool(_db_consent_granted)
        else:
            db_consent = (
                self.repo.get_latest_consent(uid, populate_existing=True)
                if prof is not None
                else None
            )
            consent_ok = consent_record_allows(db_consent, "personal_training")

        prior = self._latest_prior(uid) if prof is not None else None
        if prof is not None and consent_ok and prof.active_model_version > 0:
            active_v = prof.active_model_version
            p_rec = (
                self.session.query(MLPersonalParameter)
                .filter_by(pseudonymous_user_id=uid, version=active_v)
                .first()
            )
            if p_rec is None:
                delta = np.zeros(len(self.dimensions), dtype=np.float64)
            else:
                if p_rec.feature_schema_version != FEATURE_SCHEMA_VERSION:
                    raise ValueError(
                        f"Incompatible stored feature_schema_version {p_rec.feature_schema_version!r}; expected {FEATURE_SCHEMA_VERSION!r}"
                    )
                delta = self._validate_weights_vector(
                    list(p_rec.delta_weights), p_rec.feature_names
                )
            n_active = (
                self.session.query(MLDecision)
                .filter_by(
                    pseudonymous_user_id=uid,
                    is_active=True,
                    assistance_shown=False,
                    personal_training_consent=True,
                )
                .filter(MLDecision.actual_choice.in_(["A", "B"]))
                .count()
            )
        else:
            active_v = 0
            delta = np.zeros(len(self.dimensions), dtype=np.float64)
            n_active = 0

        state = self._compute_cold_start_state(n_active, prior is not None)
        if state == "QUESTIONNAIRE_ONLY" and prior is not None:
            w = prior
            output_type = "heuristic_preference_score_not_calibrated_probability"
        elif state == "NO_DATA":
            w = self.global_weights
            output_type = "cold_start_global_or_neutral_prior"
        else:
            # No double-counting: fitted delta is already anchored to (prior - global_weights)
            w = self.global_weights + delta
            output_type = "personalized_uncalibrated_estimate"

        prob_b = float(expit(np.clip(float(np.dot(w, pair.diff_vector)), -25.0, 25.0)))
        if log_prediction_event:
            self.repo.record_prediction_event(
                uid, active_v, prob_b, output_type, decision_id=decision_id
            )

        return {
            "pseudonymous_user_id": uid,
            "score_choose_b": round(prob_b, 6),
            "score_choose_a": round(1.0 - prob_b, 6),
            "cold_start_state": state,
            "output_type": output_type,
            "active_version": active_v,
            "evidence_count": n_active,
            "missing_dimensions": list(pair.missing_dimensions),
        }

    def submit_decision(
        self,
        uid: str,
        decision_id: str,
        scenario_id: str,
        option_a_features: Mapping[str, float | None],
        option_b_features: Mapping[str, float | None],
        actual_choice: str,
        personal_training_consent: bool,
        shared_training_consent: bool = False,
        assistance_shown: bool = False,
    ) -> dict[str, Any]:
        # Check current DB consent (never rely solely on request body flags!)
        db_consent = self.repo.get_latest_consent(uid, populate_existing=True)
        effective_personal_consent = bool(
            personal_training_consent
            and consent_record_allows(db_consent, "personal_training")
        )
        effective_shared_consent = bool(
            shared_training_consent
            and consent_record_allows(db_consent, "shared_training")
        )

        # Prediction BEFORE update (persisted for prequential tracking; reuses fetched DB consent)
        pre_pred = None
        if actual_choice in ("A", "B"):
            try:
                pre_pred = self.predict(
                    uid,
                    option_a_features,
                    option_b_features,
                    log_prediction_event=True,
                    decision_id=decision_id,
                    _db_consent_granted=consent_record_allows(
                        db_consent, "personal_training"
                    ),
                )
            except ValueError:
                pre_pred = None

        _, created = self.repo.save_decision_idempotent(
            uid=uid,
            decision_id=decision_id,
            scenario_id=scenario_id,
            option_a_features=option_a_features,
            option_b_features=option_b_features,
            actual_choice=actual_choice,
            personal_training_consent=effective_personal_consent,
            shared_training_consent=effective_shared_consent,
            assistance_shown=assistance_shown,
        )
        if not created:
            return {
                "accepted": False,
                "duplicate": True,
                "active_version": self.get_status(uid)["active_version"],
            }
        if not effective_personal_consent:
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "consent_not_granted",
                "prediction_before_choice": pre_pred,
            }
        if actual_choice not in ("A", "B"):
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "skipped_choice",
                "prediction_before_choice": pre_pred,
            }
        if assistance_shown:
            return {
                "accepted": True,
                "duplicate": False,
                "updated": False,
                "reason": "assisted_choice_excluded",
                "prediction_before_choice": pre_pred,
            }

        upd = self._refit_and_persist(uid, note=f"decision:{decision_id}")
        upd.update(
            {"accepted": True, "duplicate": False, "prediction_before_choice": pre_pred}
        )
        return upd

    def correct_decision(
        self,
        uid: str,
        decision_id: str,
        new_choice: str,
        personal_training_consent: bool,
    ) -> dict[str, Any]:
        db_consent = self.repo.get_latest_consent(uid, populate_existing=True)
        effective_consent = bool(
            personal_training_consent
            and consent_record_allows(db_consent, "personal_training")
        )
        row = self.repo.correct_decision(
            uid, decision_id, new_choice, personal_training_consent=effective_consent
        )
        if row is None:
            return {"updated": False, "reason": "decision_not_found"}
        return self._refit_and_persist(
            uid, note=f"correction:{decision_id}:rev{row.revision_number}"
        )

    def rollback_user(self, uid: str, target_version: int) -> bool:
        self.repo.get_or_create_profile(uid)
        prof = self.repo._lock_user_profile(uid)
        if prof is None:
            return False
        ver = (
            self.session.query(MLModelVersion)
            .filter_by(pseudonymous_user_id=uid, version=target_version)
            .first()
        )
        if ver is None:
            return False
        active_ids = set(ver.active_decision_ids or [])
        for row in (
            self.session.query(MLDecision).filter_by(pseudonymous_user_id=uid).all()
        ):
            row.is_active = row.decision_id in active_ids
        prof.active_model_version = target_version
        prof.row_version += 1
        self.session.commit()
        return True

    def get_active_decisions(self, uid: str) -> list[MLDecision]:
        return self.repo.get_active_decisions(uid)

    def get_status(self, uid: str) -> dict[str, Any]:
        prof = self.repo.get_profile(uid)
        active_v = int(prof.active_model_version) if prof is not None else 0
        active_rows = self.repo.get_active_decisions(uid)
        n_elig = sum(
            1
            for r in active_rows
            if r.actual_choice in ("A", "B")
            and not r.assistance_shown
            and r.personal_training_consent
        )
        has_prior = self._latest_prior(uid) is not None
        state = self._compute_cold_start_state(n_elig, has_prior)
        pred_events = self.repo.get_prediction_events(uid)
        return {
            "pseudonymous_user_id": uid,
            "cold_start_state": state,
            "active_version": active_v,
            "total_active_decisions": len(active_rows),
            "eligible_training_evidence": n_elig,
            "prediction_events_count": len(pred_events),
            "global_model_version": GLOBAL_MODEL_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "has_questionnaire_prior": has_prior,
            "storage_backend": self.session.bind.dialect.name
            if self.session.bind is not None
            else "unknown",
        }

    def get_versions(self, uid: str) -> list[dict[str, Any]]:
        prof = self.repo.get_profile(uid)
        active_v = int(prof.active_model_version) if prof is not None else 0
        versions = self.repo.get_model_versions(uid)
        return [
            {
                "version": v.version,
                "is_active": v.version == active_v,
                "evidence_count": v.evidence_count,
                "global_model_version": v.global_model_version,
                "feature_schema_version": v.feature_schema_version,
                "created_at": v.created_at.isoformat() if v.created_at else None,
                "note": v.note,
            }
            for v in versions
        ]

    def delete_user_data(self, uid: str) -> dict[str, Any]:
        return self.repo.delete_user_all_data(uid)
