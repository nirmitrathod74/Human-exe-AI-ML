"""Integration tests for ML BUG FIX 02: persistent DB-backed FastAPI personalization.

Tests all 20 required scenarios through actual FastAPI endpoints using isolated temp SQLite DBs.
Live PostgreSQL-specific tests are separated and skipped cleanly when HUMAN_EXE_DATABASE_URL is unset.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.db.models import MLPersonalParameter
from src.db.session import DatabaseManager, init_schema


def _new_app(db_url: str, initialize: bool = True):
    app = create_app(database_url=db_url)
    if initialize:
        init_schema(app.state.ml_state["db_manager"].engine)
    return app


def _decision_payload(
    did: str,
    choice: str = "B",
    risk_a: float = 0.1,
    risk_b: float = 0.9,
    consent: bool = True,
) -> dict:
    return {
        "decision_id": did,
        "scenario_id": f"sc_{did}",
        "option_a_features": {"risk": risk_a, "financial_security": 1.0 - risk_a},
        "option_b_features": {"risk": risk_b, "financial_security": 1.0 - risk_b},
        "actual_choice": choice,
        "personal_training_consent": consent,
        "shared_training_consent": False,
        "assistance_shown": False,
    }


@pytest.mark.real_training
def test_full_lifecycle_restart_recovery_and_prediction_consistency(tmp_path: Path):
    """Covers: 1-preference, 2-consent, 3-decision, 4-weights, 5-restart, 17-pred consistency, 18-evidence, 19-active version."""
    db_url = f"sqlite:///{(tmp_path / 'restart.db').as_posix()}"
    h_u1 = {"X-Authenticated-User-Id": "user_restart_1"}

    # Application Instance A
    app_a = _new_app(db_url, initialize=True)
    with TestClient(app_a) as ca:
        assert (
            ca.put(
                "/v1/consent",
                headers=h_u1,
                json={"profile_storage": True, "personal_training": True},
            ).status_code
            == 200
        )
        assert (
            ca.put(
                "/v1/profile/preferences",
                headers=h_u1,
                json={"stated_weights": {"risk": 0.8}},
            ).status_code
            == 200
        )
        r1 = ca.post("/v1/decisions", headers=h_u1, json=_decision_payload("d1", "B"))
        assert r1.status_code == 200 and r1.json()["active_version"] == 1
        r2 = ca.post("/v1/decisions", headers=h_u1, json=_decision_payload("d2", "B"))
        assert r2.status_code == 200 and r2.json()["active_version"] == 2

        pred_a = ca.post(
            "/v1/predict/personalized-choice",
            headers=h_u1,
            json={
                "pseudonymous_user_id": "user_restart_1",
                "option_a_features": {"risk": 0.1},
                "option_b_features": {"risk": 0.9},
            },
        ).json()
        status_a = ca.get("/v1/models/personal/status", headers=h_u1).json()
        assert status_a["active_version"] == 2
        assert status_a["eligible_training_evidence"] == 2
        assert status_a["prediction_events_count"] == 2

    # Explicitly dispose Application Instance A (simulate process restart)
    app_a.state.ml_state["db_manager"].dispose()

    # Completely independent Application Instance B pointing at the SAME DB
    app_b = _new_app(db_url, initialize=False)
    with TestClient(app_b) as cb:
        consent_b = cb.get("/v1/consent", headers=h_u1).json()
        assert (
            consent_b["personal_training"] is True
            and consent_b["profile_storage"] is True
        )

        status_b = cb.get("/v1/models/personal/status", headers=h_u1).json()
        assert status_b["active_version"] == 2
        assert status_b["eligible_training_evidence"] == 2
        assert status_b["has_questionnaire_prior"] is True

        pred_b = cb.post(
            "/v1/predict/personalized-choice",
            headers=h_u1,
            json={
                "pseudonymous_user_id": "user_restart_1",
                "option_a_features": {"risk": 0.1},
                "option_b_features": {"risk": 0.9},
            },
        ).json()
        assert math.isclose(
            pred_a["score_choose_b"], pred_b["score_choose_b"], abs_tol=1e-9
        )

        # Verify structured weights persisted in DB
        with next(app_b.state.ml_state["db_manager"].session_scope()) as s:
            w_rec = (
                s.query(MLPersonalParameter)
                .filter_by(pseudonymous_user_id="user_restart_1", version=2)
                .first()
            )
            assert w_rec is not None and len(w_rec.delta_weights) == 12
            assert all(math.isfinite(v) for v in w_rec.delta_weights)


@pytest.mark.real_training
def test_multiple_app_instances_consistent_state(tmp_path: Path):
    """Covers: 6-multiple service-instance consistency."""
    db_url = f"sqlite:///{(tmp_path / 'multi.db').as_posix()}"
    h = {"X-Authenticated-User-Id": "u_multi"}
    app1 = _new_app(db_url, initialize=True)
    app2 = _new_app(db_url, initialize=False)
    with TestClient(app1) as c1, TestClient(app2) as c2:
        c1.put(
            "/v1/consent",
            headers=h,
            json={"profile_storage": True, "personal_training": True},
        )
        c1.post("/v1/decisions", headers=h, json=_decision_payload("dm1", "B"))
        # Second worker immediately sees worker 1's committed state
        assert (
            c2.get("/v1/models/personal/status", headers=h).json()["active_version"]
            == 1
        )
        assert c2.get("/v1/decisions/history", headers=h).json()["count"] == 1
        # Duplicate submitted to worker 2 MUST return 409
        assert (
            c2.post(
                "/v1/decisions", headers=h, json=_decision_payload("dm1", "B")
            ).status_code
            == 409
        )


@pytest.mark.real_training
def test_duplicate_correction_rollback_and_deletion(tmp_path: Path):
    """Covers: 7-duplicate, 8-correction, 9-rollback, 15-deletion."""
    db_url = f"sqlite:///{(tmp_path / 'ops.db').as_posix()}"
    h = {"X-Authenticated-User-Id": "u_ops"}
    app = _new_app(db_url, initialize=True)
    with TestClient(app) as c:
        c.put(
            "/v1/consent",
            headers=h,
            json={"profile_storage": True, "personal_training": True},
        )
        assert (
            c.post(
                "/v1/decisions", headers=h, json=_decision_payload("d1", "B")
            ).status_code
            == 200
        )
        assert (
            c.post(
                "/v1/decisions", headers=h, json=_decision_payload("d1", "B")
            ).status_code
            == 409
        )
        assert (
            c.post(
                "/v1/decisions", headers=h, json=_decision_payload("d2", "A")
            ).status_code
            == 200
        )

        # Correction keeps evidence count = 2 and increments model version to 3
        rc = c.patch(
            "/v1/decisions/d2",
            headers=h,
            json={"actual_choice": "B", "personal_training_consent": True},
        )
        assert (
            rc.status_code == 200
            and rc.json()["evidence_count"] == 2
            and rc.json()["active_version"] == 3
        )

        # Rollback to version 1 restores active evidence = 1
        assert (
            c.post(
                "/v1/models/personal/rollback", headers=h, json={"target_version": 1}
            ).status_code
            == 200
        )
        st = c.get("/v1/models/personal/status", headers=h).json()
        assert st["active_version"] == 1 and st["eligible_training_evidence"] == 1
        vers = c.get("/v1/models/personal/versions", headers=h).json()["versions"]
        assert any(v["version"] == 1 and v["is_active"] for v in vers)
        assert any(v["version"] == 3 and not v["is_active"] for v in vers)

        # Delete removes all user state
        assert c.delete("/v1/models/personal/data", headers=h).json()["deleted"] is True
        st_after = c.get("/v1/models/personal/status", headers=h).json()
        assert (
            st_after["active_version"] == 0
            and st_after["eligible_training_evidence"] == 0
        )


@pytest.mark.real_training
def test_user_isolation_and_auth_enforcement(tmp_path: Path):
    """Covers: 10-user isolation, 11-unauthorized access rejection."""
    db_url = f"sqlite:///{(tmp_path / 'iso.db').as_posix()}"
    ha = {"X-Authenticated-User-Id": "user_A"}
    hb = {"X-Authenticated-User-Id": "user_B"}
    app = _new_app(db_url, initialize=True)
    with TestClient(app) as c:
        assert c.get("/v1/models/personal/status").status_code == 401
        assert (
            c.post(
                "/v1/predict/personalized-choice",
                json={
                    "pseudonymous_user_id": "user_A",
                    "option_a_features": {"risk": 0.1},
                    "option_b_features": {"risk": 0.9},
                },
            ).status_code
            == 401
        )

        c.put(
            "/v1/consent",
            headers=ha,
            json={"profile_storage": True, "personal_training": True},
        )
        c.post("/v1/decisions", headers=ha, json=_decision_payload("da1", "B"))

        # User B cannot predict for User A (403)
        assert (
            c.post(
                "/v1/predict/personalized-choice",
                headers=hb,
                json={
                    "pseudonymous_user_id": "user_A",
                    "option_a_features": {"risk": 0.1},
                    "option_b_features": {"risk": 0.9},
                },
            ).status_code
            == 403
        )
        # User B cannot correct or roll back User A's state
        assert (
            c.patch(
                "/v1/decisions/da1",
                headers=hb,
                json={"actual_choice": "A", "personal_training_consent": True},
            ).status_code
            == 404
        )
        assert c.get("/v1/decisions/history", headers=hb).json()["count"] == 0
        assert (
            c.get("/v1/models/personal/status", headers=hb).json()["active_version"]
            == 0
        )


@pytest.mark.real_training
def test_consent_revocation_prevents_training_using_db_truth(tmp_path: Path):
    """Covers: 16-consent revocation (request flag True MUST NOT override revoked DB consent)."""
    db_url = f"sqlite:///{(tmp_path / 'consent.db').as_posix()}"
    h = {"X-Authenticated-User-Id": "u_consent"}
    app = _new_app(db_url, initialize=True)
    with TestClient(app) as c:
        # Without DB consent, request body flag True MUST be ignored
        r0 = c.post(
            "/v1/decisions", headers=h, json=_decision_payload("d0", "B", consent=True)
        )
        assert r0.status_code == 200 and r0.json()["updated"] is False

        # Grant, train, then revoke
        c.put(
            "/v1/consent",
            headers=h,
            json={"profile_storage": True, "personal_training": True},
        )
        r1 = c.post(
            "/v1/decisions", headers=h, json=_decision_payload("d1", "B", consent=True)
        )
        assert r1.json()["updated"] is True and r1.json()["active_version"] == 1

        c.put(
            "/v1/consent",
            headers=h,
            json={"profile_storage": True, "personal_training": False},
        )
        r2 = c.post(
            "/v1/decisions", headers=h, json=_decision_payload("d2", "B", consent=True)
        )
        assert r2.json()["updated"] is False
        assert (
            c.get("/v1/models/personal/status", headers=h).json()["active_version"] == 1
        )


@pytest.mark.real_training
def test_concurrent_decision_submissions_no_corruption(tmp_path: Path):
    """Covers: 12-concurrent decision updates & idempotency."""
    db_url = f"sqlite:///{(tmp_path / 'conc.db').as_posix()}"
    h = {"X-Authenticated-User-Id": "u_conc"}
    app = _new_app(db_url, initialize=True)
    with TestClient(app) as c:
        c.put(
            "/v1/consent",
            headers=h,
            json={"profile_storage": True, "personal_training": True},
        )

        def _submit(i: int):
            return c.post(
                "/v1/decisions", headers=h, json=_decision_payload("same_id", "B")
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as ex:
            codes = list(ex.map(_submit, range(4)))
        assert codes.count(200) == 1
        assert codes.count(409) >= 1
        assert c.get("/v1/decisions/history", headers=h).json()["count"] == 1


def test_unconfigured_db_returns_503_and_never_falls_back_in_memory():
    """Covers: 14-DB connection failure & 20-prevention of silent in-memory fallback."""
    app = create_app(database_url="")
    h = {"X-Authenticated-User-Id": "u_nodb"}
    with TestClient(app) as c:
        assert c.get("/health").json()["database_status"] == "unconfigured"
        assert c.get("/v1/models/personal/status", headers=h).status_code == 503
        assert c.get("/v1/consent", headers=h).status_code == 503
        assert (
            c.put(
                "/v1/profile/preferences",
                headers=h,
                json={"stated_weights": {"risk": 1.0}},
            ).status_code
            == 503
        )
        assert (
            c.post(
                "/v1/decisions", headers=h, json=_decision_payload("dx", "B")
            ).status_code
            == 503
        )
        assert (
            c.post(
                "/v1/predict/personalized-choice",
                headers=h,
                json={
                    "pseudonymous_user_id": "u_nodb",
                    "option_a_features": {"risk": 0.1},
                    "option_b_features": {"risk": 0.9},
                },
            ).status_code
            == 503
        )
        # Unrelated aggregate risk inference MUST still stay healthy
        assert c.get("/v1/models").status_code == 200


def test_transaction_rollback_after_failure(tmp_path: Path):
    """Covers: 13-transaction rollback after failure."""
    db_url = f"sqlite:///{(tmp_path / 'tx.db').as_posix()}"
    dbm = DatabaseManager(database_url=db_url)
    init_schema(dbm.engine)
    with pytest.raises(RuntimeError, match="forced failure"):
        gen = dbm.session_scope()
        s = next(gen)
        s.add(
            MLPersonalParameter(
                pseudonymous_user_id="ghost", version=99, delta_weights=[0.0] * 12
            )
        )
        s.flush()
        gen.throw(RuntimeError("forced failure"))
    with next(dbm.session_scope()) as s2:
        assert (
            s2.query(MLPersonalParameter)
            .filter_by(pseudonymous_user_id="ghost")
            .first()
            is None
        )
    dbm.dispose()


@pytest.mark.live_database
@pytest.mark.skipif(
    not os.environ.get("HUMAN_EXE_DATABASE_URL", "").startswith("postgresql"),
    reason="Live PostgreSQL test skipped: HUMAN_EXE_DATABASE_URL is not configured for PostgreSQL.",
)
def test_live_postgresql_connectivity_and_health():
    dbm = DatabaseManager()
    ok, status = dbm.health_check()
    dbm.dispose()
    assert ok is True and status == "connected:postgresql"
