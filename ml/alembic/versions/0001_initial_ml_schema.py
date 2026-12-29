"""Initial HUMAN.EXE ML persistence schema (12 tables).

Revision ID: 0001_initial_ml_schema
Revises:
Create Date: 2026-12-28
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_ml_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ml_user_profiles",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=False, unique=True),
        sa.Column("active_model_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("row_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("cold_start_state", sa.String(48), nullable=False, server_default="NO_DATA"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ml_user_profiles_uid", "ml_user_profiles", ["pseudonymous_user_id"])

    op.create_table(
        "ml_preference_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), sa.ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("feature_schema_version", sa.String(32), nullable=False, server_default="hbd1_v1"),
        sa.Column("stated_weights", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("pseudonymous_user_id", "version", name="uq_user_pref_version"),
    )
    op.create_index("ix_ml_preference_versions_uid", "ml_preference_versions", ["pseudonymous_user_id"])

    op.create_table(
        "ml_consent_records",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), sa.ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("profile_storage", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("personal_training", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("shared_training", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("behavioural_analysis", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("consent_version", sa.String(32), nullable=False, server_default="1.0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ml_consent_records_uid", "ml_consent_records", ["pseudonymous_user_id"])

    op.create_table(
        "ml_decisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), sa.ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("decision_id", sa.String(128), nullable=False),
        sa.Column("scenario_id", sa.String(128), nullable=False),
        sa.Column("option_a_features", sa.JSON(), nullable=False),
        sa.Column("option_b_features", sa.JSON(), nullable=False),
        sa.Column("actual_choice", sa.String(16), nullable=False),
        sa.Column("assistance_shown", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("personal_training_consent", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("shared_training_consent", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("revision_number", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("pseudonymous_user_id", "decision_id", name="uq_user_decision_id"),
    )
    op.create_index("ix_ml_decisions_uid", "ml_decisions", ["pseudonymous_user_id"])
    op.create_index("ix_ml_decisions_did", "ml_decisions", ["decision_id"])

    op.create_table(
        "ml_decision_revisions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=False),
        sa.Column("decision_id", sa.String(128), nullable=False),
        sa.Column("revision_number", sa.Integer(), nullable=False),
        sa.Column("previous_choice", sa.String(16), nullable=True),
        sa.Column("new_choice", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ml_decision_revisions_uid", "ml_decision_revisions", ["pseudonymous_user_id"])

    op.create_table(
        "ml_prediction_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=False),
        sa.Column("decision_id", sa.String(128), nullable=True),
        sa.Column("model_version", sa.Integer(), nullable=False),
        sa.Column("score_choose_b", sa.Float(), nullable=False),
        sa.Column("output_type", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ml_prediction_events_uid", "ml_prediction_events", ["pseudonymous_user_id"])

    op.create_table(
        "ml_model_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), sa.ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("global_model_version", sa.String(64), nullable=False),
        sa.Column("feature_schema_version", sa.String(32), nullable=False, server_default="hbd1_v1"),
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("active_decision_ids", sa.JSON(), nullable=False),
        sa.Column("training_config_ref", sa.String(64), nullable=False, server_default="default_l2"),
        sa.Column("note", sa.String(256), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("pseudonymous_user_id", "version", name="uq_user_model_version"),
    )
    op.create_index("ix_ml_model_versions_uid", "ml_model_versions", ["pseudonymous_user_id"])

    op.create_table(
        "ml_personal_parameters",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), sa.ForeignKey("ml_user_profiles.pseudonymous_user_id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("global_model_version", sa.String(64), nullable=False, server_default="global_v0_zero"),
        sa.Column("feature_schema_version", sa.String(32), nullable=False, server_default="hbd1_v1"),
        sa.Column("feature_names", sa.JSON(), nullable=True),
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("delta_weights", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("pseudonymous_user_id", "version", name="uq_user_param_version"),
    )
    op.create_index("ix_ml_personal_parameters_uid", "ml_personal_parameters", ["pseudonymous_user_id"])

    op.create_table(
        "ml_training_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "ml_training_evidence",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("training_run_id", sa.String(36), sa.ForeignKey("ml_training_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("decision_id", sa.String(128), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False, server_default="1.0"),
    )

    op.create_table(
        "ml_feedback",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=False),
        sa.Column("decision_id", sa.String(128), nullable=False),
        sa.Column("satisfaction_rating", sa.Integer(), nullable=True),
        sa.Column("regret_rating", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "ml_audit_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("pseudonymous_user_id", sa.String(128), nullable=False),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("detail_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ml_audit_events_uid", "ml_audit_events", ["pseudonymous_user_id"])


def downgrade() -> None:
    for table in (
        "ml_audit_events",
        "ml_feedback",
        "ml_training_evidence",
        "ml_training_runs",
        "ml_personal_parameters",
        "ml_model_versions",
        "ml_prediction_events",
        "ml_decision_revisions",
        "ml_decisions",
        "ml_consent_records",
        "ml_preference_versions",
        "ml_user_profiles",
    ):
        op.drop_table(table)
