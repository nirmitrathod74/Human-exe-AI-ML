"""Transactional repository layer enforcing idempotency, consent, concurrency, and user isolation."""

from __future__ import annotations

from typing import Any, Mapping

from sqlalchemy.exc import IntegrityError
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


class MLRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_profile(self, uid: str) -> MLUserProfile | None:
        return self.session.query(MLUserProfile).filter_by(pseudonymous_user_id=uid).first()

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

    def get_latest_consent(self, uid: str) -> MLConsentRecord | None:
        return (
            self.session.query(MLConsentRecord)
            .filter_by(pseudonymous_user_id=uid)
            .order_by(MLConsentRecord.created_at.desc(), MLConsentRecord.id.desc())
            .first()
        )

    def record_consent(
        self,
        uid: str,
        profile_storage: bool,
        personal_training: bool,
        shared_training: bool,
        behavioural_analysis: bool,
        consent_version: str = "1.0",
    ) -> MLConsentRecord:
        self.get_or_create_profile(uid)
        rec = MLConsentRecord(
            pseudonymous_user_id=uid,
            profile_storage=bool(profile_storage),
            personal_training=bool(personal_training),
            shared_training=bool(shared_training),
            behavioural_analysis=bool(behavioural_analysis),
            consent_version=consent_version,
        )
        self.session.add(rec)
        self.session.add(
            MLAuditEvent(
                pseudonymous_user_id=uid,
                event_type="consent_updated",
                detail_json={
                    "consent_version": consent_version,
                    "profile_storage": bool(profile_storage),
                    "personal_training": bool(personal_training),
                    "shared_training": bool(shared_training),
                    "behavioural_analysis": bool(behavioural_analysis),
                },
            )
        )
        self.session.commit()
        return rec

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
                detail_json={"decision_id": decision_id, "revision_number": row.revision_number},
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
        cold_start_state: str | None = None,
        note: str = "",
    ) -> None:
        prof = self.get_or_create_profile(uid)
        if expected_row_version is not None and prof.row_version != expected_row_version:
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
                feature_names=list(feature_names) if feature_names is not None else None,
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
                detail_json={"version": version, "evidence_count": len(active_decision_ids)},
            )
        )
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ConcurrencyConflictError(f"Version conflict while saving model version {version} for user {uid}") from exc

    def save_preferences(self, uid: str, weights: Mapping[str, float], feature_schema_version: str = "hbd1_v1") -> MLPreferenceVersion:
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
            self.session.query(model).filter_by(pseudonymous_user_id=uid).delete(synchronize_session=False)
        deleted_prof = self.session.query(MLUserProfile).filter_by(pseudonymous_user_id=uid).delete(synchronize_session=False)
        self.session.commit()
        return {"deleted": deleted_prof > 0, "pseudonymous_user_id": uid}
