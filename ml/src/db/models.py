"""SQLAlchemy ORM schema for HUMAN.EXE ML persistence (PostgreSQL primary, SQLite unit-test compatible)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class MLUserProfile(Base):
    __tablename__ = "ml_user_profiles"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(String(128), unique=True, nullable=False, index=True)
    active_model_version = Column(Integer, default=0, nullable=False)
    row_version = Column(
        Integer, default=1, nullable=False
    )  # Optimistic concurrency token
    cold_start_state = Column(String(48), default="NO_DATA", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )


class MLPreferenceVersion(Base):
    __tablename__ = "ml_preference_versions"
    __table_args__ = (
        UniqueConstraint(
            "pseudonymous_user_id", "version", name="uq_user_pref_version"
        ),
    )
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(
        String(128),
        ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version = Column(Integer, nullable=False)
    feature_schema_version = Column(String(32), default="hbd1_v1", nullable=False)
    stated_weights = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLConsentRecord(Base):
    __tablename__ = "ml_consent_records"
    __table_args__ = (
        UniqueConstraint(
            "pseudonymous_user_id", "consent_revision", name="uq_user_consent_revision"
        ),
        CheckConstraint("consent_revision > 0", name="ck_consent_revision_positive"),
    )
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(
        String(128),
        ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"),
        nullable=False,
    )
    consent_revision = Column(Integer, nullable=False)
    profile_storage = Column(Boolean, default=False, nullable=False)
    personal_training = Column(Boolean, default=False, nullable=False)
    shared_training = Column(Boolean, default=False, nullable=False)
    behavioural_analysis = Column(Boolean, default=False, nullable=False)
    requires_reconfirmation = Column(Boolean, default=False, nullable=False)
    consent_version = Column(String(32), default="1.0", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLDecision(Base):
    __tablename__ = "ml_decisions"
    __table_args__ = (
        UniqueConstraint(
            "pseudonymous_user_id", "decision_id", name="uq_user_decision_id"
        ),
    )
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(
        String(128),
        ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    decision_id = Column(String(128), nullable=False, index=True)
    scenario_id = Column(String(128), nullable=False)
    option_a_features = Column(JSON, nullable=False)
    option_b_features = Column(JSON, nullable=False)
    actual_choice = Column(String(16), nullable=False)  # A, B, SKIPPED
    assistance_shown = Column(Boolean, default=False, nullable=False)
    personal_training_consent = Column(Boolean, default=False, nullable=False)
    shared_training_consent = Column(Boolean, default=False, nullable=False)
    revision_number = Column(Integer, default=1, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLDecisionRevision(Base):
    __tablename__ = "ml_decision_revisions"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(String(128), nullable=False, index=True)
    decision_id = Column(String(128), nullable=False, index=True)
    revision_number = Column(Integer, nullable=False)
    previous_choice = Column(String(16), nullable=True)
    new_choice = Column(String(16), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLPredictionEvent(Base):
    __tablename__ = "ml_prediction_events"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(String(128), nullable=False, index=True)
    decision_id = Column(String(128), nullable=True, index=True)
    model_version = Column(Integer, nullable=False)
    score_choose_b = Column(Float, nullable=False)
    output_type = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLModelVersion(Base):
    __tablename__ = "ml_model_versions"
    __table_args__ = (
        UniqueConstraint(
            "pseudonymous_user_id", "version", name="uq_user_model_version"
        ),
    )
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(
        String(128),
        ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version = Column(Integer, nullable=False)
    global_model_version = Column(String(64), nullable=False)
    feature_schema_version = Column(String(32), default="hbd1_v1", nullable=False)
    evidence_count = Column(Integer, default=0, nullable=False)
    active_decision_ids = Column(JSON, nullable=False)
    training_config_ref = Column(String(64), default="default_l2", nullable=False)
    note = Column(String(256), default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLPersonalParameter(Base):
    __tablename__ = "ml_personal_parameters"
    __table_args__ = (
        UniqueConstraint(
            "pseudonymous_user_id", "version", name="uq_user_param_version"
        ),
    )
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(
        String(128),
        ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version = Column(Integer, nullable=False)
    global_model_version = Column(String(64), default="global_v0_zero", nullable=False)
    feature_schema_version = Column(String(32), default="hbd1_v1", nullable=False)
    feature_names = Column(JSON, nullable=True)
    evidence_count = Column(Integer, default=0, nullable=False)
    delta_weights = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLTrainingRun(Base):
    __tablename__ = "ml_training_runs"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    scope = Column(String(32), nullable=False)  # personal or shared
    pseudonymous_user_id = Column(String(128), nullable=True, index=True)
    status = Column(String(32), nullable=False)
    metrics_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLTrainingEvidence(Base):
    __tablename__ = "ml_training_evidence"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    training_run_id = Column(
        String(36),
        ForeignKey("ml_training_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    decision_id = Column(String(128), nullable=False)
    weight = Column(Float, default=1.0, nullable=False)


class MLFeedback(Base):
    __tablename__ = "ml_feedback"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(String(128), nullable=False, index=True)
    decision_id = Column(String(128), nullable=False)
    satisfaction_rating = Column(Integer, nullable=True)
    regret_rating = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)


class MLAuditEvent(Base):
    __tablename__ = "ml_audit_events"
    id = Column(String(36), primary_key=True, default=_new_uuid)
    pseudonymous_user_id = Column(String(128), nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    detail_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utc_now, nullable=False)
