"""Complete real-user beta workflow engine using an isolated local test store (SQLite, zero PostgreSQL).

Implements the exact end-to-end flow:
    verified consent -> scenario presented (randomized order) -> server-owned hidden
    population & personalized forecasts persisted -> acknowledgement -> answer accepted
    -> canonical choice resolved -> both forecasts scored -> eligible history updated
    -> optional user correction / later confirmed outcome / consent withdrawal / deletion.

Non-negotiable invariants:
    - ZERO `.env`, credentials, or PostgreSQL connections (explicit store path required).
    - Forecasts remain HIDDEN (`forecast_revealed=False`) until the answer is submitted
      in unbiased evaluation sessions.
    - Rejects client-supplied identity overrides, probabilities, model versions, history
      counts, or authoritative timestamps (server computes and owns all of them!).
    - Preserves original forecast identity across retries, model version changes, and
      later user corrections (original vs corrected label kept distinguishable).
    - Supports `skip`, `quick_3`, `standard_5`, `extended_10` onboarding with adaptive vs
      randomized comparison arms at equal question budgets + reserved fresh target pool.
    - Thread-safe atomic transactions; survives process restart cleanly.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from src.data.hbd1_onboarding import (
    DEFAULT_HBD1_BANK_PATH,
    PROFILE_LENGTHS,
    deterministic_display_order,
    load_hbd1_bank,
    map_displayed_choice_to_canonical,
    select_adaptive_next_scenario,
)
from src.models.cold_start_framework import (
    BetaDecisionEventContract,
    IndependentConsentFlags,
)

CLIENT_FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "prediction_probability",
        "population_prediction",
        "personalized_prediction",
        "model_version",
        "history_count",
        "prediction_timestamp",
        "choice_timestamp",
        "server_user_id",
    }
)

OnboardingArm = Literal[
    "skip_0",
    "random_3",
    "adaptive_3",
    "random_5",
    "adaptive_5",
    "adaptive_10",
]


class BetaFlowError(ValueError):
    """Domain error raised for invalid beta workflow requests or state transitions."""


class ConsentScopeError(PermissionError):
    """Raised when required consent scope is missing, stale, or withdrawn."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).isoformat(timespec="microseconds")


def _parse_iso(val: str) -> datetime:
    dt = datetime.fromisoformat(val)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


class BetaSessionStore:
    """Isolated SQLite store (WAL mode, explicit path, zero .env/PostgreSQL)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS participants (
                    pseudonymous_id TEXT PRIMARY KEY,
                    enrolled_at_utc TEXT NOT NULL,
                    human_cluster_tag TEXT NOT NULL,
                    locale TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    deleted_at_utc TEXT
                );
                CREATE TABLE IF NOT EXISTS consent_revisions (
                    pseudonymous_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    flags_json TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (pseudonymous_id, revision),
                    FOREIGN KEY (pseudonymous_id) REFERENCES participants(pseudonymous_id)
                );
                CREATE TABLE IF NOT EXISTS onboarding_sessions (
                    session_id TEXT PRIMARY KEY,
                    pseudonymous_id TEXT NOT NULL,
                    arm TEXT NOT NULL,
                    budget INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    reserved_target_ids_json TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    FOREIGN KEY (pseudonymous_id) REFERENCES participants(pseudonymous_id)
                );
                CREATE TABLE IF NOT EXISTS decision_events (
                    decision_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    session_id TEXT NOT NULL,
                    pseudonymous_id TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    scenario_version TEXT NOT NULL,
                    scenario_family TEXT NOT NULL,
                    locale TEXT NOT NULL,
                    display_order TEXT NOT NULL,
                    canonical_option_a TEXT NOT NULL,
                    canonical_option_b TEXT NOT NULL,
                    displayed_options_json TEXT NOT NULL,
                    evidence_budget INTEGER NOT NULL,
                    consent_revision_at_forecast INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    pop_prob_b REAL NOT NULL,
                    pers_prob_b REAL NOT NULL,
                    prediction_timestamp_utc TEXT NOT NULL,
                    forecast_acked INTEGER NOT NULL DEFAULT 0,
                    forecast_revealed INTEGER NOT NULL DEFAULT 0,
                    displayed_choice TEXT,
                    canonical_choice TEXT,
                    canonical_option_id TEXT,
                    choice_timestamp_utc TEXT,
                    skip_status INTEGER NOT NULL DEFAULT 0,
                    scored_pop_ll REAL,
                    scored_pers_ll REAL,
                    scored_pop_correct INTEGER,
                    scored_pers_correct INTEGER,
                    correction_revision INTEGER NOT NULL DEFAULT 0,
                    corrected_choice TEXT,
                    followup_outcome TEXT,
                    satisfaction_rating INTEGER,
                    regret_rating INTEGER,
                    eligible_for_history INTEGER NOT NULL DEFAULT 0,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (pseudonymous_id) REFERENCES participants(pseudonymous_id)
                );
                """
            )


class BetaWorkflowService:
    """Server-owned beta decision lifecycle orchestrator over `BetaSessionStore`."""

    def __init__(
        self,
        store: BetaSessionStore,
        *,
        bank: dict[str, Any] | None = None,
        forecast_fn: Callable[[str, dict[str, Any], int], tuple[float, float, str, str]]
        | None = None,
        default_model_version: str = "beta_stub_v1.0.0",
        default_schema_version: str = "hbd1_beta_v1.0.0",
    ) -> None:
        self.store = store
        self.bank = bank if bank is not None else load_hbd1_bank(DEFAULT_HBD1_BANK_PATH)
        self._scenarios_by_id = {
            str(s["scenario_id"]): s for s in self.bank.get("scenarios", [])
        }
        self._forecast_fn = forecast_fn
        self.default_model_version = default_model_version
        self.default_schema_version = default_schema_version

    def _reject_client_spoofing(self, payload: dict[str, Any] | None) -> None:
        if not payload:
            return
        bad = sorted(set(payload.keys()) & CLIENT_FORBIDDEN_FIELDS)
        if bad:
            raise BetaFlowError(
                f"Client is forbidden from supplying server-owned fields: {bad}"
            )

    def _latest_consent(
        self, conn: sqlite3.Connection, pseudonymous_id: str
    ) -> tuple[int, IndependentConsentFlags, bool]:
        p_row = conn.execute(
            "SELECT deleted FROM participants WHERE pseudonymous_id = ?",
            (pseudonymous_id,),
        ).fetchone()
        if p_row is None:
            raise BetaFlowError(f"Unknown participant: {pseudonymous_id!r}")
        if int(p_row["deleted"]) == 1:
            return 0, IndependentConsentFlags(), True
        c_row = conn.execute(
            """
            SELECT revision, flags_json FROM consent_revisions
            WHERE pseudonymous_id = ?
            ORDER BY revision DESC LIMIT 1
            """,
            (pseudonymous_id,),
        ).fetchone()
        if c_row is None:
            return 0, IndependentConsentFlags(), False
        flags = IndependentConsentFlags.model_validate(json.loads(c_row["flags_json"]))
        return int(c_row["revision"]), flags, False

    def enroll_and_set_consent(
        self,
        *,
        pseudonymous_id: str,
        flags: IndependentConsentFlags,
        locale: str = "en",
        human_cluster_tag: str | None = None,
    ) -> dict[str, Any]:
        """Enroll participant (if new) and append a monotonically versioned consent revision."""
        if not pseudonymous_id or len(pseudonymous_id) < 4:
            raise BetaFlowError("pseudonymous_id must be at least 4 characters.")
        cluster = human_cluster_tag or pseudonymous_id
        with self.store._lock, self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                p_row = conn.execute(
                    "SELECT deleted FROM participants WHERE pseudonymous_id = ?",
                    (pseudonymous_id,),
                ).fetchone()
                if p_row is None:
                    conn.execute(
                        """
                        INSERT INTO participants (pseudonymous_id, enrolled_at_utc, human_cluster_tag, locale)
                        VALUES (?, ?, ?, ?)
                        """,
                        (pseudonymous_id, _utc_iso(), cluster, locale),
                    )
                    next_rev = 1
                elif int(p_row["deleted"]) == 1:
                    raise ConsentScopeError("Participant account has been deleted.")
                else:
                    r = conn.execute(
                        "SELECT COALESCE(MAX(revision), 0) AS mr FROM consent_revisions WHERE pseudonymous_id = ?",
                        (pseudonymous_id,),
                    ).fetchone()
                    next_rev = int(r["mr"]) + 1
                conn.execute(
                    """
                    INSERT INTO consent_revisions (pseudonymous_id, revision, flags_json, recorded_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (pseudonymous_id, next_rev, flags.model_dump_json(), _utc_iso()),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {
            "pseudonymous_id": pseudonymous_id,
            "consent_revision": next_rev,
            "flags": flags.model_dump(),
        }

    def start_onboarding_session(
        self,
        *,
        pseudonymous_id: str,
        arm: OnboardingArm = "adaptive_5",
        expected_consent_revision: int | None = None,
        n_reserved_targets: int = 3,
    ) -> dict[str, Any]:
        """Start onboarding arm (`skip_0`, `random_3/5`, `adaptive_3/5/10`) with reserved fresh targets."""
        budget_map: dict[OnboardingArm, int] = {
            "skip_0": 0,
            "random_3": PROFILE_LENGTHS["quick_3"],
            "adaptive_3": PROFILE_LENGTHS["quick_3"],
            "random_5": PROFILE_LENGTHS["standard_5"],
            "adaptive_5": PROFILE_LENGTHS["standard_5"],
            "adaptive_10": PROFILE_LENGTHS["extended_10"],
        }
        if arm not in budget_map:
            raise BetaFlowError(f"Unsupported onboarding arm: {arm!r}")
        budget = budget_map[arm]
        with self.store._lock, self.store._connect() as conn:
            rev, flags, is_del = self._latest_consent(conn, pseudonymous_id)
            if is_del or not flags.profile_storage:
                raise ConsentScopeError("Active profile_storage consent is required.")
            if (
                expected_consent_revision is not None
                and rev != expected_consent_revision
            ):
                raise ConsentScopeError(
                    f"Stale consent revision: client={expected_consent_revision}, server={rev}"
                )
            # Deterministically reserve fresh target scenarios excluded from onboarding selection!
            all_ids = sorted(self._scenarios_by_id.keys())
            digest_int = int(
                hashlib.sha256(f"{pseudonymous_id}:reserve".encode()).hexdigest()[:8],
                16,
            )
            step = max(1, len(all_ids) // max(n_reserved_targets, 1))
            reserved = [
                all_ids[(digest_int + i * step) % len(all_ids)]
                for i in range(n_reserved_targets)
            ]
            sid = f"sess_{uuid.uuid4().hex[:16]}"
            status = "COMPLETED" if budget == 0 else "ACTIVE"
            conn.execute(
                """
                INSERT INTO onboarding_sessions
                (session_id, pseudonymous_id, arm, budget, status, reserved_target_ids_json, started_at_utc, completed_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    pseudonymous_id,
                    arm,
                    budget,
                    status,
                    json.dumps(reserved),
                    _utc_iso(),
                    _utc_iso() if budget == 0 else None,
                ),
            )
        return {
            "session_id": sid,
            "arm": arm,
            "budget": budget,
            "status": status,
            "reserved_target_ids": reserved,
            "consent_revision": rev,
        }

    def select_next_scenario(self, *, session_id: str) -> dict[str, Any]:
        """Select next eligible non-reserved onboarding scenario (adaptive or random arm)."""
        with self.store._lock, self.store._connect() as conn:
            s_row = conn.execute(
                "SELECT * FROM onboarding_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if s_row is None:
                raise BetaFlowError(f"Unknown session_id: {session_id!r}")
            uid = str(s_row["pseudonymous_id"])
            arm = str(s_row["arm"])
            reserved = set(json.loads(s_row["reserved_target_ids_json"]))
            done_rows = conn.execute(
                "SELECT scenario_id FROM decision_events WHERE pseudonymous_id = ? AND deleted = 0",
                (uid,),
            ).fetchall()
            answered = {str(r["scenario_id"]) for r in done_rows} | reserved
            covered: dict[str, int] = {}
            for sid in answered - reserved:
                sc = self._scenarios_by_id.get(sid)
                if sc:
                    d = str(sc.get("domain", "unknown"))
                    covered[d] = covered.get(d, 0) + 1
            if arm.startswith("random_"):
                pool = sorted(set(self._scenarios_by_id.keys()) - answered)
                if not pool:
                    raise BetaFlowError("Scenario bank exhausted.")
                h = int(
                    hashlib.sha256(f"{uid}:{len(answered)}".encode()).hexdigest()[:8],
                    16,
                )
                return self._scenarios_by_id[pool[h % len(pool)]]
            return select_adaptive_next_scenario(
                self.bank,
                answered_ids=answered,
                covered_domains=covered,
                prior_prob_b=0.5,
            )

    def present_and_persist_forecast(
        self,
        *,
        session_id: str,
        pseudonymous_id: str,
        scenario_id: str,
        idempotency_key: str,
        locale: str = "en",
        expected_consent_revision: int,
        client_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist server-owned HIDDEN population & personalized forecasts STRICTLY BEFORE answer.

        Idempotent on `idempotency_key` — retries return the exact original forecast identity!
        """
        self._reject_client_spoofing(client_extra)
        if scenario_id not in self._scenarios_by_id:
            raise BetaFlowError(f"Unknown scenario_id: {scenario_id!r}")
        scenario = self._scenarios_by_id[scenario_id]

        with self.store._lock, self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                # 1. Idempotency check (retry preserves original forecast identity & model version!)
                existing = conn.execute(
                    "SELECT * FROM decision_events WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if str(existing["pseudonymous_id"]) != pseudonymous_id:
                        raise BetaFlowError(
                            "Cross-user idempotency key collision rejected."
                        )
                    conn.execute("COMMIT")
                    return self._public_forecast_receipt(existing)

                # 2. Verify active consent revision
                rev, flags, is_del = self._latest_consent(conn, pseudonymous_id)
                if (
                    is_del
                    or not flags.profile_storage
                    or not flags.behavioural_analysis
                ):
                    raise ConsentScopeError(
                        "Active profile_storage and behavioural_analysis consents are required."
                    )
                if rev != expected_consent_revision:
                    raise ConsentScopeError(
                        f"Stale consent revision: client={expected_consent_revision}, server={rev}"
                    )

                # 3. Compute eligible prior history count (strictly non-deleted, non-skipped!)
                hist_cnt = int(
                    conn.execute(
                        """
                        SELECT COUNT(*) AS c FROM decision_events
                        WHERE pseudonymous_id = ? AND eligible_for_history = 1 AND deleted = 0
                        """,
                        (pseudonymous_id,),
                    ).fetchone()["c"]
                )

                # 4. Compute server-owned forecasts (NEVER revealed before answer!)
                if self._forecast_fn is not None:
                    p_pop, p_pers, mv, sv = self._forecast_fn(
                        pseudonymous_id, scenario, hist_cnt
                    )
                else:
                    p_pop, p_pers = 0.5, 0.5
                    mv, sv = self.default_model_version, self.default_schema_version
                if not flags.individual_personalization:
                    p_pers = p_pop

                order = deterministic_display_order(pseudonymous_id, scenario_id)
                opt_a_id = str(scenario["canonical_option_a_id"])
                opt_b_id = str(scenario["canonical_option_b_id"])
                disp_opts = (
                    (opt_a_id, opt_b_id) if order == "A_FIRST" else (opt_b_id, opt_a_id)
                )
                did = f"dec_{uuid.uuid4().hex[:16]}"
                now_s = _utc_iso()

                conn.execute(
                    """
                    INSERT INTO decision_events (
                        decision_id, idempotency_key, session_id, pseudonymous_id,
                        scenario_id, scenario_version, scenario_family, locale,
                        display_order, canonical_option_a, canonical_option_b,
                        displayed_options_json, evidence_budget, consent_revision_at_forecast,
                        model_version, schema_version, pop_prob_b, pers_prob_b,
                        prediction_timestamp_utc, forecast_acked, forecast_revealed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
                    """,
                    (
                        did,
                        idempotency_key,
                        session_id,
                        pseudonymous_id,
                        scenario_id,
                        str(scenario.get("version", "v3.1")),
                        str(scenario.get("domain", "general")),
                        locale,
                        order,
                        opt_a_id,
                        opt_b_id,
                        json.dumps(list(disp_opts)),
                        hist_cnt,
                        rev,
                        mv,
                        sv,
                        float(p_pop),
                        float(p_pers),
                        now_s,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM decision_events WHERE decision_id = ?", (did,)
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self._public_forecast_receipt(row)

    def _public_forecast_receipt(self, row: sqlite3.Row) -> dict[str, Any]:
        """Return acknowledgement receipt WITHOUT leaking hidden forecasts before answer!"""
        revealed = int(row["forecast_revealed"]) == 1
        receipt: dict[str, Any] = {
            "decision_id": str(row["decision_id"]),
            "scenario_id": str(row["scenario_id"]),
            "display_order": str(row["display_order"]),
            "displayed_options": json.loads(row["displayed_options_json"]),
            "forecast_persisted_ack": int(row["forecast_acked"]) == 1,
            "forecast_revealed": revealed,
            "evidence_budget": int(row["evidence_budget"]),
            "consent_revision_at_forecast": int(row["consent_revision_at_forecast"]),
        }
        if revealed:
            receipt["population_prob_b"] = float(row["pop_prob_b"])
            receipt["personalized_prob_b"] = float(row["pers_prob_b"])
            receipt["model_version"] = str(row["model_version"])
        return receipt

    def submit_answer(
        self,
        *,
        decision_id: str,
        pseudonymous_id: str,
        displayed_choice: Literal["FIRST", "SECOND", "SKIPPED"],
        client_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accept answer, resolve canonical choice, score hidden forecasts & update history."""
        self._reject_client_spoofing(client_extra)
        with self.store._lock, self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM decision_events WHERE decision_id = ?",
                    (decision_id,),
                ).fetchone()
                if row is None:
                    raise BetaFlowError(f"Unknown decision_id: {decision_id!r}")
                if str(row["pseudonymous_id"]) != pseudonymous_id:
                    raise BetaFlowError("Cross-user answer submission rejected.")
                if int(row["deleted"]) == 1:
                    raise ConsentScopeError("Decision has been deleted.")
                # Idempotent retry on already answered event!
                if row["choice_timestamp_utc"] is not None:
                    conn.execute("COMMIT")
                    return self._answer_summary(row)

                # Re-check live consent (catches withdrawal BETWEEN forecast and answer!)
                rev, flags, is_del = self._latest_consent(conn, pseudonymous_id)
                if is_del:
                    raise ConsentScopeError("Participant account has been deleted.")
                if not flags.profile_storage or not flags.behavioural_analysis:
                    raise ConsentScopeError(
                        "Consent withdrawn between forecast and answer; answer rejected."
                    )

                now_dt = _utc_now()
                pred_dt = _parse_iso(str(row["prediction_timestamp_utc"]))
                if now_dt <= pred_dt:
                    now_dt = pred_dt.replace(
                        microsecond=min(999999, pred_dt.microsecond + 1)
                    )

                if displayed_choice == "SKIPPED":
                    conn.execute(
                        """
                        UPDATE decision_events
                        SET displayed_choice = 'SKIPPED', canonical_choice = 'SKIPPED',
                            choice_timestamp_utc = ?, skip_status = 1,
                            eligible_for_history = 0, forecast_revealed = 1
                        WHERE decision_id = ?
                        """,
                        (_utc_iso(now_dt), decision_id),
                    )
                else:
                    sc = self._scenarios_by_id[str(row["scenario_id"])]
                    canon_side, canon_id = map_displayed_choice_to_canonical(
                        displayed_choice,
                        str(row["display_order"]),  # type: ignore[arg-type]
                        sc,
                    )
                    y = 1.0 if canon_side == "B" else 0.0
                    p_pop = min(max(float(row["pop_prob_b"]), 1e-7), 1.0 - 1e-7)
                    p_pers = min(max(float(row["pers_prob_b"]), 1e-7), 1.0 - 1e-7)
                    import math

                    ll_pop = -(y * math.log(p_pop) + (1.0 - y) * math.log(1.0 - p_pop))
                    ll_pers = -(
                        y * math.log(p_pers) + (1.0 - y) * math.log(1.0 - p_pers)
                    )
                    ok_pop = 1 if (p_pop >= 0.5) == (y == 1.0) else 0
                    ok_pers = 1 if (p_pers >= 0.5) == (y == 1.0) else 0
                    elig = 1 if flags.individual_personalization else 0

                    # Validate strict BetaDecisionEventContract before committing!
                    _ = BetaDecisionEventContract(
                        pseudonymous_participant_id=pseudonymous_id,
                        consent_revision=rev,
                        consent=flags,
                        experiment_id="beta_v1",
                        onboarding_policy_id="adaptive_5",
                        question_id=str(row["scenario_id"]),
                        question_version=str(row["scenario_version"]),
                        scenario_family=str(row["scenario_family"]),
                        source_type="hypothetical_scenario",
                        locale=str(row["locale"]),  # type: ignore[arg-type]
                        canonical_option_ordering=(
                            str(row["canonical_option_a"]),
                            str(row["canonical_option_b"]),
                        ),
                        displayed_option_ordering=tuple(
                            json.loads(row["displayed_options_json"])
                        ),  # type: ignore[arg-type]
                        evidence_budget=int(row["evidence_budget"]),
                        prediction_timestamp=pred_dt,
                        prediction_probability=p_pers,
                        population_prediction=p_pop,
                        personalized_prediction=p_pers,
                        model_version=str(row["model_version"]),
                        actual_choice=canon_side,
                        choice_timestamp=now_dt,
                        skip_status=False,
                    )

                    conn.execute(
                        """
                        UPDATE decision_events
                        SET displayed_choice = ?, canonical_choice = ?, canonical_option_id = ?,
                            choice_timestamp_utc = ?, skip_status = 0,
                            scored_pop_ll = ?, scored_pers_ll = ?,
                            scored_pop_correct = ?, scored_pers_correct = ?,
                            eligible_for_history = ?, forecast_revealed = 1
                        WHERE decision_id = ?
                        """,
                        (
                            displayed_choice,
                            canon_side,
                            canon_id,
                            _utc_iso(now_dt),
                            round(ll_pop, 6),
                            round(ll_pers, 6),
                            ok_pop,
                            ok_pers,
                            elig,
                            decision_id,
                        ),
                    )
                updated = conn.execute(
                    "SELECT * FROM decision_events WHERE decision_id = ?",
                    (decision_id,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self._answer_summary(updated)

    def _answer_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "decision_id": str(row["decision_id"]),
            "canonical_choice": str(row["canonical_choice"]),
            "corrected_choice": row["corrected_choice"],
            "correction_revision": int(row["correction_revision"]),
            "skip_status": int(row["skip_status"]) == 1,
            "population_prob_b": float(row["pop_prob_b"]),
            "personalized_prob_b": float(row["pers_prob_b"]),
            "scored_pop_ll": row["scored_pop_ll"],
            "scored_pers_ll": row["scored_pers_ll"],
            "scored_pop_correct": bool(row["scored_pop_correct"])
            if row["scored_pop_correct"] is not None
            else None,
            "scored_pers_correct": bool(row["scored_pers_correct"])
            if row["scored_pers_correct"] is not None
            else None,
            "eligible_for_history": int(row["eligible_for_history"]) == 1,
            "model_version": str(row["model_version"]),
            "forecast_revealed": int(row["forecast_revealed"]) == 1,
        }

    def apply_correction(
        self,
        *,
        decision_id: str,
        pseudonymous_id: str,
        corrected_choice: Literal["A", "B"],
    ) -> dict[str, Any]:
        """Record user correction WITHOUT overwriting the original canonical choice or original forecast score!"""
        if corrected_choice not in ("A", "B"):
            raise BetaFlowError(f"Invalid corrected_choice: {corrected_choice!r}")
        with self.store._lock, self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM decision_events WHERE decision_id = ?",
                    (decision_id,),
                ).fetchone()
                if row is None or str(row["pseudonymous_id"]) != pseudonymous_id:
                    raise BetaFlowError("Decision not found for participant.")
                if int(row["deleted"]) == 1:
                    raise ConsentScopeError("Decision has been deleted.")
                next_cr = int(row["correction_revision"]) + 1
                conn.execute(
                    """
                    UPDATE decision_events
                    SET corrected_choice = ?, correction_revision = ?
                    WHERE decision_id = ?
                    """,
                    (corrected_choice, next_cr, decision_id),
                )
                updated = conn.execute(
                    "SELECT * FROM decision_events WHERE decision_id = ?",
                    (decision_id,),
                ).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self._answer_summary(updated)

    def record_followup_outcome(
        self,
        *,
        decision_id: str,
        pseudonymous_id: str,
        outcome_text: str,
        satisfaction_rating: int | None = None,
        regret_rating: int | None = None,
    ) -> dict[str, Any]:
        """Store later user-confirmed outcome separately from predicted choice accuracy."""
        if satisfaction_rating is not None and not (1 <= satisfaction_rating <= 5):
            raise BetaFlowError("satisfaction_rating must be in [1, 5].")
        if regret_rating is not None and not (1 <= regret_rating <= 5):
            raise BetaFlowError("regret_rating must be in [1, 5].")
        with self.store._lock, self.store._connect() as conn:
            row = conn.execute(
                "SELECT pseudonymous_id, deleted FROM decision_events WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if row is None or str(row["pseudonymous_id"]) != pseudonymous_id:
                raise BetaFlowError("Decision not found for participant.")
            if int(row["deleted"]) == 1:
                raise ConsentScopeError("Decision has been deleted.")
            conn.execute(
                """
                UPDATE decision_events
                SET followup_outcome = ?, satisfaction_rating = ?, regret_rating = ?
                WHERE decision_id = ?
                """,
                (outcome_text[:512], satisfaction_rating, regret_rating, decision_id),
            )
        return {
            "decision_id": decision_id,
            "recorded": True,
            "separated_from_prediction": True,
        }

    def delete_participant_data(self, *, pseudonymous_id: str) -> dict[str, Any]:
        """Tombstone participant & purge all eligible history / exports immediately."""
        with self.store._lock, self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE participants SET deleted = 1, deleted_at_utc = ? WHERE pseudonymous_id = ?",
                    (_utc_iso(), pseudonymous_id),
                )
                if cur.rowcount == 0:
                    raise BetaFlowError(f"Unknown participant: {pseudonymous_id!r}")
                d_cur = conn.execute(
                    """
                    UPDATE decision_events
                    SET deleted = 1, eligible_for_history = 0,
                        followup_outcome = NULL, corrected_choice = NULL
                    WHERE pseudonymous_id = ?
                    """,
                    (pseudonymous_id,),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return {
            "pseudonymous_id": pseudonymous_id,
            "deleted": True,
            "decisions_tombstoned": d_cur.rowcount,
            "disclosure": "Deleted from live store & eligible history immediately. Historical offline model weights/backups require scheduled retrain/retention expiry.",
        }

    def get_eligible_history(self, *, pseudonymous_id: str) -> list[dict[str, Any]]:
        """Return strictly non-deleted, active-consent, answered decisions."""
        with self.store._lock, self.store._connect() as conn:
            _rev, flags, is_del = self._latest_consent(conn, pseudonymous_id)
            if is_del or not flags.profile_storage:
                return []
            rows = conn.execute(
                """
                SELECT decision_id, scenario_id, scenario_family, canonical_choice,
                       corrected_choice, correction_revision, pop_prob_b, pers_prob_b,
                       prediction_timestamp_utc, choice_timestamp_utc, model_version
                FROM decision_events
                WHERE pseudonymous_id = ? AND eligible_for_history = 1 AND deleted = 0
                ORDER BY choice_timestamp_utc ASC
                """,
                (pseudonymous_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def pilot_summary(self) -> dict[str, Any]:
        """Count distinct humans (clustering multi-account tags!) & completion/abandonment."""
        with self.store._lock, self.store._connect() as conn:
            n_accounts = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM participants WHERE deleted = 0"
                ).fetchone()["c"]
            )
            n_distinct_humans = int(
                conn.execute(
                    "SELECT COUNT(DISTINCT human_cluster_tag) AS c FROM participants WHERE deleted = 0"
                ).fetchone()["c"]
            )
            n_sessions = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM onboarding_sessions"
                ).fetchone()["c"]
            )
            n_completed = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM onboarding_sessions WHERE status = 'COMPLETED'"
                ).fetchone()["c"]
            )
            n_events = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM decision_events WHERE deleted = 0 AND choice_timestamp_utc IS NOT NULL"
                ).fetchone()["c"]
            )
            n_skips = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM decision_events WHERE deleted = 0 AND skip_status = 1"
                ).fetchone()["c"]
            )
        return {
            "active_accounts": n_accounts,
            "distinct_human_participants": n_distinct_humans,
            "sessions_started": n_sessions,
            "sessions_completed": n_completed,
            "decisions_submitted": n_events,
            "decisions_skipped": n_skips,
            "scientific_validation_note": "10-user engineering pilot validates workflow plumbing only; scientific validation requires 50-100+ consenting participants.",
        }
