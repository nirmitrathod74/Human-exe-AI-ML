"""Add deterministic monotonic consent_revision and ambiguous-history fail-closed flag.

Revision ID: 0002_consent_revision
Revises: 0001_initial_ml_schema
Create Date: 2026-12-30
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from datetime import UTC, datetime

import sqlalchemy as sa

from alembic import op

revision = "0002_consent_revision"
down_revision = "0001_initial_ml_schema"
branch_labels = None
depends_on = None

_MIGRATION_SENTINEL_VERSION = "migration_reconfirm_required"
_AUDIT_EVENT_TYPE = "consent_ambiguous_history_fail_closed"


def _normalize_ts_key(val: object) -> str:
    """Normalize DB timestamp representations (datetime or ISO string) for exact tie detection."""
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=UTC).isoformat()
        return val.astimezone(UTC).isoformat()
    if isinstance(val, str):
        try:
            dt = datetime.fromisoformat(val)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=UTC).isoformat()
            return dt.astimezone(UTC).isoformat()
        except ValueError:
            return val
    return str(val)


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_cols = {c["name"] for c in inspector.get_columns("ml_consent_records")}

    # 1. Add nullable consent_revision and conservative requires_reconfirmation flag
    with op.batch_alter_table("ml_consent_records") as batch_op:
        if "consent_revision" not in existing_cols:
            batch_op.add_column(sa.Column("consent_revision", sa.Integer(), nullable=True))
        if "requires_reconfirmation" not in existing_cols:
            batch_op.add_column(
                sa.Column(
                    "requires_reconfirmation",
                    sa.Boolean(),
                    nullable=False,
                    server_default=sa.text("false"),
                )
            )

    # 2. Preserve existing records and backfill deterministic monotonic revisions per user
    rows = bind.execute(
        sa.text(
            "SELECT id, pseudonymous_user_id, profile_storage, personal_training, "
            "shared_training, behavioural_analysis, consent_version, created_at "
            "FROM ml_consent_records "
            "ORDER BY pseudonymous_user_id ASC, created_at ASC, id ASC"
        )
    ).mappings().all()

    by_user: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_user[str(row["pseudonymous_user_id"])].append(dict(row))

    now_utc = datetime.now(UTC)
    seen_pairs: set[tuple[str, int]] = set()

    for uid, urows in by_user.items():
        # Sort stably by normalized UTC timestamp, then record id for backfill slot assignment
        urows_sorted = sorted(urows, key=lambda r: (_normalize_ts_key(r["created_at"]), str(r["id"])))

        for rev, r in enumerate(urows_sorted, start=1):
            pair = (uid, rev)
            if rev <= 0 or pair in seen_pairs:
                raise RuntimeError(f"Invalid backfilled consent revision {rev} for user {uid}")
            seen_pairs.add(pair)
            bind.execute(
                sa.text(
                    "UPDATE ml_consent_records "
                    "SET consent_revision = :rev, requires_reconfirmation = :req "
                    "WHERE id = :id"
                ),
                {"rev": rev, "req": False, "id": str(r["id"])},
            )

        # Check latest timestamp group for ambiguous conflicting historical permissions
        latest_ts_key = max(_normalize_ts_key(r["created_at"]) for r in urows_sorted)
        tied_latest = [r for r in urows_sorted if _normalize_ts_key(r["created_at"]) == latest_ts_key]
        if len(tied_latest) > 1:
            distinct_perm_tuples = {
                (
                    bool(r["profile_storage"]),
                    bool(r["personal_training"]),
                    bool(r["shared_training"]),
                    bool(r["behavioural_analysis"]),
                )
                for r in tied_latest
            }
            if len(distinct_perm_tuples) > 1:
                fail_closed_rev = len(urows_sorted) + 1
                bind.execute(
                    sa.text(
                        "INSERT INTO ml_consent_records ("
                        "  id, pseudonymous_user_id, consent_revision, "
                        "  profile_storage, personal_training, shared_training, behavioural_analysis, "
                        "  requires_reconfirmation, consent_version, created_at"
                        ") VALUES ("
                        "  :id, :uid, :rev, :ps, :pt, :st, :ba, :req, :ver, :ts"
                        ")"
                    ),
                    {
                        "id": str(uuid.uuid4()),
                        "uid": uid,
                        "rev": fail_closed_rev,
                        "ps": False,
                        "pt": False,
                        "st": False,
                        "ba": False,
                        "req": True,
                        "ver": _MIGRATION_SENTINEL_VERSION,
                        "ts": now_utc,
                    },
                )
                bind.execute(
                    sa.text(
                        "INSERT INTO ml_audit_events (id, pseudonymous_user_id, event_type, detail_json, created_at) "
                        "VALUES (:id, :uid, :etype, :detail, :ts)"
                    ),
                    {
                        "id": str(uuid.uuid4()),
                        "uid": uid,
                        "etype": _AUDIT_EVENT_TYPE,
                        "detail": json.dumps(
                            {
                                "tied_row_count": len(tied_latest),
                                "backfilled_through_revision": len(urows_sorted),
                                "fail_closed_revision": fail_closed_rev,
                            }
                        ),
                        "ts": now_utc,
                    },
                )

    # 3. Validate non-null, positive, unique invariants before locking down schema
    bad_null = bind.execute(
        sa.text("SELECT COUNT(*) FROM ml_consent_records WHERE consent_revision IS NULL OR consent_revision <= 0")
    ).scalar()
    if bad_null:
        raise RuntimeError(f"Found {bad_null} invalid ml_consent_records rows after backfill.")

    dup_cnt = bind.execute(
        sa.text(
            "SELECT COUNT(*) FROM ("
            "  SELECT pseudonymous_user_id, consent_revision "
            "  FROM ml_consent_records "
            "  GROUP BY pseudonymous_user_id, consent_revision "
            "  HAVING COUNT(*) > 1"
            ") dupes"
        )
    ).scalar()
    if dup_cnt:
        raise RuntimeError(f"Found {dup_cnt} duplicate (pseudonymous_user_id, consent_revision) groups.")

    # 4. Drop redundant single-column index (covered by uq_user_consent_revision) & enforce constraints
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("ml_consent_records")}
    with op.batch_alter_table("ml_consent_records") as batch_op:
        if "ix_ml_consent_records_uid" in existing_indexes:
            batch_op.drop_index("ix_ml_consent_records_uid")
        batch_op.alter_column("consent_revision", existing_type=sa.Integer(), nullable=False)
        batch_op.create_unique_constraint(
            "uq_user_consent_revision",
            ["pseudonymous_user_id", "consent_revision"],
        )
        batch_op.create_check_constraint(
            "ck_consent_revision_positive",
            "consent_revision > 0",
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_uqs = {u["name"] for u in inspector.get_unique_constraints("ml_consent_records")}
    existing_cks = {c["name"] for c in inspector.get_check_constraints("ml_consent_records")}
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("ml_consent_records")}

    # Remove only synthetic fail-closed rows inserted by this migration
    bind.execute(
        sa.text(
            "DELETE FROM ml_consent_records "
            "WHERE requires_reconfirmation = :req AND consent_version = :ver"
        ),
        {"req": True, "ver": _MIGRATION_SENTINEL_VERSION},
    )
    bind.execute(
        sa.text("DELETE FROM ml_audit_events WHERE event_type = :etype"),
        {"etype": _AUDIT_EVENT_TYPE},
    )

    with op.batch_alter_table("ml_consent_records") as batch_op:
        if "ck_consent_revision_positive" in existing_cks:
            batch_op.drop_constraint("ck_consent_revision_positive", type_="check")
        if "uq_user_consent_revision" in existing_uqs:
            batch_op.drop_constraint("uq_user_consent_revision", type_="unique")
        batch_op.drop_column("requires_reconfirmation")
        batch_op.drop_column("consent_revision")
        if "ix_ml_consent_records_uid" not in existing_indexes:
            batch_op.create_index("ix_ml_consent_records_uid", ["pseudonymous_user_id"])
