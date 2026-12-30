"""Transactional repository layer enforcing idempotency, consent, concurrency, and user isolation."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from src.db.models import (
    MLAuditEvent,
    MLConsentRecord,
    MLDecision,
    MLDecisionRevision,
    MLFeedback,
    MLModelVersion,
    MLPersonalParameter,
    MLPredictionEvent,
    MLPreferenceVersion,
    MLUserProfile,
)


class ConcurrencyConflictError(RuntimeError):
    """Raised when an optimistic concurrency check detects a concurrent update."""


class ConsentChangedError(RuntimeError):
    """Raised when consent is revoked or superseded before an in-flight operation commits."""


def consent_record_allows(rec: MLConsentRecord | None, scope: str) -> bool:
    """Strictly fail-closed evaluation of a single consent scope."""
    if rec is None:
        return False
    if rec.requires_reconfirmation is not False:
        return False
    return getattr(rec, scope, None) is True


def _validate_bool_flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Consent flag {name!r} must be a strict boolean.")  # noqa: TRY004  # Public contract raises ValueError for invalid flag
    return value


def _is_retryable_consent_conflict(exc: Exception) -> bool:
    msg = str(exc).lower()
    if isinstance(exc, IntegrityError):
        return (
            "uq_user_consent_revision" in msg
            or "ml_consent_records.pseudonymous_user_id, ml_consent_records.consent_revision"
            in msg
        )
    if isinstance(exc, OperationalError):
        return (
            "database is locked" in msg
            or "database table is locked" in msg
            or "sqlite_busy" in msg
        )
    return False


class MLRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_profile(self, uid: str) -> MLUserProfile | None:
        return (
            self.session.query(MLUserProfile)
            .filter_by(pseudonymous_user_id=uid)
            .first()
        )

    def get_or_create_profile(self, uid: str) -> MLUserProfile:
        prof = self.get_profile(uid)
        if prof is not None:
            return prof
        prof = MLUserProfile(
            pseudonymous_user_id=uid,
            active_model_version=0,
            row_version=1,
            cold_start_state="NO_DATA",
        )
        self.session.add(prof)
        try:
            self.session.commit()
            return prof
        except IntegrityError:
            # Concurrent request created the same profile first
            self.session.rollback()
            existing = self.get_profile(uid)
            if existing is None:
                raise
            return existing

    def _lock_user_profile(self, uid: str) -> MLUserProfile | None:
        """Lock the parent user row inside the current transaction (FOR UPDATE on PostgreSQL)."""
        q = (
            self.session.query(MLUserProfile)
            .filter_by(pseudonymous_user_id=uid)
            .populate_existing()
        )
        if self.session.bind is not None and self.session.bind.dialect.name != "sqlite":
            q = q.with_for_update()
        return q.first()

    def get_latest_consent(
        self, uid: str, *, populate_existing: bool = False
    ) -> MLConsentRecord | None:
        q = self.session.query(MLConsentRecord).filter_by(pseudonymous_user_id=uid)
        if populate_existing:
            q = q.populate_existing()
        return q.order_by(MLConsentRecord.consent_revision.desc()).first()

    def record_consent(
        self,
        uid: str,
        profile_storage: bool,
        personal_training: bool,
        shared_training: bool,
        behavioural_analysis: bool,
        consent_version: str = "1.0",
        *,
        max_retries: int = 16,
    ) -> MLConsentRecord:
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("pseudonymous_user_id must be a non-empty string.")
        if (
            not isinstance(consent_version, str)
            or not consent_version.strip()
            or len(consent_version) > 32
        ):
            raise ValueError(
                "consent_version must be a non-empty string up to 32 characters."
            )
        ps = _validate_bool_flag("profile_storage", profile_storage)
        pt = _validate_bool_flag("personal_training", personal_training)
        st = _validate_bool_flag("shared_training", shared_training)
        ba = _validate_bool_flag("behavioural_analysis", behavioural_analysis)

        for attempt in range(max_retries):
            try:
                self.get_or_create_profile(uid)
                prof = self._lock_user_profile(uid)
                if prof is None:
                    self.session.rollback()
                    if attempt + 1 < max_retries:
                        continue
                    raise ConcurrencyConflictError(
                        f"User profile disappeared during consent allocation for {uid}"
                    )

                max_rev = (
                    self.session.query(func.max(MLConsentRecord.consent_revision))
                    .filter_by(pseudonymous_user_id=uid)
                    .scalar()
                )
                next_rev = int(max_rev or 0) + 1
                rec = MLConsentRecord(
                    pseudonymous_user_id=uid,
                    consent_revision=next_rev,
                    profile_storage=ps,
                    personal_training=pt,
                    shared_training=st,
                    behavioural_analysis=ba,
                    requires_reconfirmation=False,
                    consent_version=consent_version,
                )
                self.session.add(rec)
                self.session.add(
                    MLAuditEvent(
                        pseudonymous_user_id=uid,
                        event_type="consent_updated",
                        detail_json={
                            "consent_revision": next_rev,
                            "consent_version": consent_version,
                            "profile_storage": ps,
                            "personal_training": pt,
                            "shared_training": st,
                            "behavioural_analysis": ba,
                        },
                    )
                )
                self.session.commit()
                return rec
            except (IntegrityError, OperationalError) as exc:
                self.session.rollback()
                if (
                    not _is_retryable_consent_conflict(exc)
                    or attempt + 1 >= max_retries
                ):
                    raise
                time.sleep(min(0.05, 0.002 * (attempt + 1)))

        raise ConcurrencyConflictError(
            f"Exceeded retry budget allocating consent revision for {uid}"
        )

    def save_decision_idempotent(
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
    ) -> tuple[MLDecision, bool]:
        self.get_or_create_profile(uid)
        existing = (
            self.session.query(MLDecision)
            .filter_by(pseudonymous_user_id=uid, decision_id=decision_id)
            .first()
        )
        if existing is not None:
            return existing, False

        row = MLDecision(
            pseudonymous_user_id=uid,
            decision_id=decision_id,
            scenario_id=scenario_id,
            option_a_features=dict(option_a_features),
            option_b_features=dict(option_b_features),
            actual_choice=actual_choice,
            assistance_shown=bool(assistance_shown),
            personal_training_consent=bool(personal_training_consent),
            shared_training_consent=bool(shared_training_consent),
        )
        self.session.add(row)
        try:
            self.session.commit()
            return row, True
        except IntegrityError:
            self.session.rollback()
            existing = (
                self.session.query(MLDecision)
                .filter_by(pseudonymous_user_id=uid, decision_id=decision_id)
                .first()
            )
            if existing is None:
                raise
            return existing, False

    def correct_decision(
        self,
        uid: str,
        decision_id: str,
        new_choice: str,
        personal_training_consent: bool | None = None,
    ) -> MLDecision | None:
        row = (
            self.session.query(MLDecision)
            .filter_by(pseudonymous_user_id=uid, decision_id=decision_id)
            .first()
        )
        if row is None:
            return None
        prev = row.actual_choice
        row.actual_choice = new_choice
        row.is_active = True
        if personal_training_consent is not None:
            row.personal_training_consent = bool(personal_training_consent)
        row.revision_number += 1
        self.session.add(
            MLDecisionRevision(
                pseudonymous_user_id=uid,
                decision_id=decision_id,
                revision_number=row.revision_number,
                previous_choice=prev,
                new_choice=new_choice,
            )
        )
        self.session.add(
            MLAuditEvent(
                pseudonymous_user_id=uid,
                event_type="decision_corrected",
                detail_json={
                    "decision_id": decision_id,
                    "revision_number": row.revision_number,
                },
            )
        )
        self.session.commit()
        return row

    def get_active_decisions(self, uid: str) -> list[MLDecision]:
        return (
            self.session.query(MLDecision)
            .filter_by(pseudonymous_user_id=uid, is_active=True)
            .order_by(MLDecision.created_at.asc(), MLDecision.decision_id.asc())
            .all()
        )

    def record_prediction_event(
        self,
        uid: str,
        model_version: int,
        score_choose_b: float,
        output_type: str,
        decision_id: str | None = None,
    ) -> MLPredictionEvent:
        ev = MLPredictionEvent(
            pseudonymous_user_id=uid,
            decision_id=decision_id,
            model_version=int(model_version),
            score_choose_b=float(score_choose_b),
            output_type=output_type,
        )
        self.session.add(ev)
        self.session.commit()
        return ev

    def get_prediction_events(self, uid: str) -> list[MLPredictionEvent]:
        return (
            self.session.query(MLPredictionEvent)
            .filter_by(pseudonymous_user_id=uid)
            .order_by(MLPredictionEvent.created_at.asc())
            .all()
        )

    def get_model_versions(self, uid: str) -> list[MLModelVersion]:
        return (
            self.session.query(MLModelVersion)
            .filter_by(pseudonymous_user_id=uid)
            .order_by(MLModelVersion.version.asc())
            .all()
        )

    def save_personal_model_version(
        self,
        uid: str,
        version: int,
        delta_weights: list[float],
        active_decision_ids: list[str],
        feature_names: list[str] | None = None,
        feature_schema_version: str = "hbd1_v1",
        global_model_version: str = "global_v0_zero",
        training_config_ref: str = "default_l2",
        expected_row_version: int | None = None,
        expected_consent_revision: int | None = None,
        require_personal_training_consent: bool = False,
        cold_start_state: str | None = None,
        note: str = "",
    ) -> None:
        self.get_or_create_profile(uid)
        prof = self._lock_user_profile(uid)
        if prof is None:
            self.session.rollback()
            raise ConcurrencyConflictError(
                f"User profile not found while saving model version for {uid}"
            )
        if require_personal_training_consent or expected_consent_revision is not None:
            latest_consent = self.get_latest_consent(uid, populate_existing=True)
            if not consent_record_allows(latest_consent, "personal_training"):
                self.session.rollback()
                raise ConsentChangedError("consent_revoked_before_activation")
            if (
                expected_consent_revision is not None
                and latest_consent is not None
                and int(latest_consent.consent_revision)
                != int(expected_consent_revision)
            ):
                self.session.rollback()
                raise ConsentChangedError("consent_revision_changed_during_operation")
        if (
            expected_row_version is not None
            and prof.row_version != expected_row_version
        ):
            self.session.rollback()
            raise ConcurrencyConflictError(
                f"Concurrent update detected for user {uid}: expected row_version={expected_row_version}, got {prof.row_version}"
            )

        self.session.add(
            MLModelVersion(
                pseudonymous_user_id=uid,
                version=version,
                global_model_version=global_model_version,
                feature_schema_version=feature_schema_version,
                evidence_count=len(active_decision_ids),
                active_decision_ids=list(active_decision_ids),
                training_config_ref=training_config_ref,
                note=note,
            )
        )
        self.session.add(
            MLPersonalParameter(
                pseudonymous_user_id=uid,
                version=version,
                global_model_version=global_model_version,
                feature_schema_version=feature_schema_version,
                feature_names=list(feature_names)
                if feature_names is not None
                else None,
                evidence_count=len(active_decision_ids),
                delta_weights=list(delta_weights),
            )
        )
        prof.active_model_version = version
        prof.row_version += 1
        if cold_start_state is not None:
            prof.cold_start_state = cold_start_state
        self.session.add(
            MLAuditEvent(
                pseudonymous_user_id=uid,
                event_type="model_version_activated",
                detail_json={
                    "version": version,
                    "evidence_count": len(active_decision_ids),
                },
            )
        )
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ConcurrencyConflictError(
                f"Version conflict while saving model version {version} for user {uid}"
            ) from exc

    def save_preferences(
        self,
        uid: str,
        weights: Mapping[str, float],
        feature_schema_version: str = "hbd1_v1",
    ) -> MLPreferenceVersion:
        self.get_or_create_profile(uid)
        latest = (
            self.session.query(MLPreferenceVersion)
            .filter_by(pseudonymous_user_id=uid)
            .order_by(MLPreferenceVersion.version.desc())
            .first()
        )
        next_v = (latest.version + 1) if latest is not None else 1
        rec = MLPreferenceVersion(
            pseudonymous_user_id=uid,
            version=next_v,
            feature_schema_version=feature_schema_version,
            stated_weights=dict(weights),
        )
        self.session.add(rec)
        self.session.add(
            MLAuditEvent(
                pseudonymous_user_id=uid,
                event_type="preferences_updated",
                detail_json={"version": next_v},
            )
        )
        self.session.commit()
        return rec

    def delete_user_all_data(self, uid: str) -> dict[str, Any]:
        for model in (
            MLPersonalParameter,
            MLModelVersion,
            MLPredictionEvent,
            MLFeedback,
            MLDecision,
            MLPreferenceVersion,
            MLConsentRecord,
            MLDecisionRevision,
            MLAuditEvent,
        ):
            self.session.query(model).filter_by(pseudonymous_user_id=uid).delete(
                synchronize_session=False
            )
        deleted_prof = (
            self.session.query(MLUserProfile)
            .filter_by(pseudonymous_user_id=uid)
            .delete(synchronize_session=False)
        )
        self.session.commit()
        return {"deleted": deleted_prof > 0, "pseudonymous_user_id": uid}
