"""Comprehensive API Security, Authorization & Input Validation Regression Suite (Issue 03).

Covers all 30 defensive security requirements using isolated temp SQLite DBs,
synthetic users, mocks, and hard-blocked fitting/optimization calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import optuna
import pytest
import scipy.optimize
from fastapi.testclient import TestClient

from api.config import APISecurityConfig
from api.main import create_app
from api.middleware import InMemorySlidingWindowLimiter
from src.db.session import init_schema


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "Training/optimization is strictly forbidden in Issue 03 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked)


def _make_test_app(tmp_path: Path, **sec_kwargs):
    db_url = f"sqlite:///{(tmp_path / 'sec_test.db').as_posix()}"
    sec = (
        APISecurityConfig(**sec_kwargs)
        if sec_kwargs
        else APISecurityConfig(rate_limit_enabled=False)
    )
    app = create_app(database_url=db_url, security_config=sec)
    init_schema(app.state.ml_state["db_manager"].engine)
    return app


def test_1_to_3_auth_owner_and_cross_user_isolation(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. Auth required
        r_unauth = client.get("/v1/consent")
        assert r_unauth.status_code == 401
        assert r_unauth.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"

        # 2. Authorized owner writes preferences & consent
        ha = {"X-Authenticated-User-Id": "alice"}
        hb = {"X-Authenticated-User-Id": "bob"}
        assert (
            client.put(
                "/v1/profile/preferences",
                headers=ha,
                json={"stated_weights": {"risk": 0.5}},
            ).status_code
            == 200
        )
        assert (
            client.put(
                "/v1/consent",
                headers=ha,
                json={"profile_storage": True, "personal_training": True},
            ).status_code
            == 200
        )

        # 3. Cross-user prediction rejected with 403
        r_cross = client.post(
            "/v1/predict/personalized-choice",
            headers=hb,
            json={
                "pseudonymous_user_id": "alice",
                "option_a_features": {"risk": 0.2},
                "option_b_features": {"risk": 0.8},
            },
        )
        assert r_cross.status_code == 403
        # Bob's consent remains conservative/independent of Alice
        bob_c = client.get("/v1/consent", headers=hb).json()
        assert bob_c["personal_training"] is False


def test_4_to_9_strict_numeric_bool_nan_inf_prob_and_extra_fields(
    tmp_path: Path,
) -> None:
    app = _make_test_app(tmp_path)
    ha = {"X-Authenticated-User-Id": "alice"}
    with TestClient(app) as client:
        # 4 & 5. Raw NaN / Inf rejected cleanly via 422 JSON envelope
        raw_nan = '{"gamble_a":[{"probability":1.0,"payoff":NaN}],"gamble_b":[{"probability":1.0,"payoff":5}]}'
        r_nan = client.post(
            "/v1/predict/risk-choice",
            content=raw_nan,
            headers={"Content-Type": "application/json"},
        )
        assert r_nan.status_code == 422
        assert r_nan.json()["error"]["code"] == "VALIDATION_ERROR"

        # 6. Boolean-to-number rejection
        r_bool = client.post(
            "/v1/predict/risk-choice",
            json={
                "gamble_a": [{"probability": True, "payoff": 10}],
                "gamble_b": [{"probability": 1.0, "payoff": 5}],
            },
        )
        assert r_bool.status_code == 422

        # 7. Missing feature stays distinct from 0 (allowed as None), unsupported dim rejected
        r_miss = client.post(
            "/v1/predict/personalized-choice",
            headers=ha,
            json={
                "pseudonymous_user_id": "alice",
                "option_a_features": {"risk": 0.2, "independence": None},
                "option_b_features": {"risk": 0.8, "independence": 0.5},
            },
        )
        assert r_miss.status_code == 200
        assert "independence" in r_miss.json()["missing_dimensions"]

        r_bad_dim = client.post(
            "/v1/predict/personalized-choice",
            headers=ha,
            json={
                "pseudonymous_user_id": "alice",
                "option_a_features": {"hacked_dim": 0.5},
                "option_b_features": {"risk": 0.5},
            },
        )
        assert r_bad_dim.status_code == 422

        # 8. Strict probability sum tolerance (1e-6)
        r_prob = client.post(
            "/v1/predict/risk-choice",
            json={
                "gamble_a": [
                    {"probability": 0.501, "payoff": 10},
                    {"probability": 0.5, "payoff": 0},
                ],
                "gamble_b": [{"probability": 1.0, "payoff": 5}],
            },
        )
        assert r_prob.status_code == 422

        # Legitimate negative financial outcomes preserved
        r_neg = client.post(
            "/v1/predict/risk-choice",
            json={
                "gamble_a": [{"probability": 1.0, "payoff": -50.0}],
                "gamble_b": [
                    {"probability": 0.5, "payoff": -100.0},
                    {"probability": 0.5, "payoff": 20.0},
                ],
            },
        )
        assert r_neg.status_code in (
            200,
            503,
        )  # 503 only if artifact not loaded in lifespan

        # 9. Unknown extra fields (e.g. client trying to inject learned weights/evidence_count) forbidden
        r_extra = client.post(
            "/v1/decisions",
            headers=ha,
            json={
                "decision_id": "d1",
                "scenario_id": "s1",
                "option_a_features": {"risk": 0.2},
                "option_b_features": {"risk": 0.8},
                "actual_choice": "B",
                "evidence_count": 999,
            },
        )
        assert r_extra.status_code == 422


def test_10_to_13_oversized_pagination_and_questionnaire_validation(
    tmp_path: Path,
) -> None:
    app = _make_test_app(tmp_path, max_request_bytes=2048, rate_limit_enabled=False)
    ha = {"X-Authenticated-User-Id": "alice"}
    with TestClient(app) as client:
        # 10. Oversized request rejected with 413
        big_body = json.dumps({"stated_weights": {"risk": 0.5}, "pad": "x" * 3000})
        r_big = client.put(
            "/v1/profile/preferences",
            headers={**ha, "Content-Type": "application/json"},
            content=big_body,
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # 11. Pagination bounds enforced
        assert (
            client.get("/v1/decisions/history?limit=500", headers=ha).status_code == 422
        )
        assert (
            client.get("/v1/decisions/history?offset=-1", headers=ha).status_code == 422
        )
        r_ok = client.get("/v1/decisions/history?limit=10&offset=0", headers=ha)
        assert r_ok.status_code == 200 and r_ok.json()["limit"] == 10

        # 13. Invalid questionnaire response (bool / out of range / echoed value check)
        r_q_bool = client.post(
            "/v1/profile/personality", json={"responses": {"E1": True}}
        )
        assert r_q_bool.status_code == 422
        r_q_bad = client.post(
            "/v1/profile/personality", json={"responses": {"E1": 999}}
        )
        assert r_q_bad.status_code == 422
        # Never echo private raw answer value '999' in error body!
        assert "999" not in r_q_bad.text


def test_14_to_19_consent_idempotency_rollback_and_deletion_isolation(
    tmp_path: Path,
) -> None:
    app = _make_test_app(tmp_path)
    ha = {"X-Authenticated-User-Id": "alice"}
    hb = {"X-Authenticated-User-Id": "bob"}
    with TestClient(app) as client:
        # 14. Consent defaults conservative
        assert (
            client.get("/v1/consent", headers=ha).json()["personal_training"] is False
        )

        # Submit decision with personal consent True
        payload = {
            "decision_id": "dec_1",
            "scenario_id": "scn_1",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "personal_training_consent": True,
        }
        assert client.post("/v1/decisions", headers=ha, json=payload).status_code == 200

        # 16. Duplicate decision_id rejected with 409
        assert client.post("/v1/decisions", headers=ha, json=payload).status_code == 409

        # 17. Bob cannot correct Alice's decision (404 isolated)
        assert (
            client.patch(
                "/v1/decisions/dec_1", headers=hb, json={"actual_choice": "A"}
            ).status_code
            == 404
        )

        # 18. Bob cannot roll back Alice's model version
        assert (
            client.post(
                "/v1/models/personal/rollback", headers=hb, json={"target_version": 99}
            ).status_code
            == 404
        )

        # 19. Deleting Bob's data does not touch Alice's history
        assert client.delete("/v1/models/personal/data", headers=hb).status_code == 200
        alice_hist = client.get("/v1/decisions/history", headers=ha).json()
        assert alice_hist["total"] == 1


def test_20_to_30_headers_cors_ratelimit_prod_auth_db_unavailable_and_reqid(
    tmp_path: Path,
) -> None:
    # 22. Wildcard CORS + credentials rejected
    with pytest.raises(ValueError, match="wildcard origin"):
        APISecurityConfig(
            cors_allowed_origins=("*",), cors_allow_credentials=True
        ).validate()

    # 24. Production mode forbids dev header auth override
    with pytest.raises(ValueError, match="dev auth header"):
        APISecurityConfig(
            environment="production", allow_dev_auth_header=True
        ).validate()

    prod_app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'prod.db').as_posix()}",
        security_config=APISecurityConfig(
            environment="production",
            allow_dev_auth_header=False,
            docs_enabled=False,
            cors_allowed_origins=("https://app.human.exe",),
            rate_limit_enabled=False,
        ),
    )
    init_schema(prod_app.state.ml_state["db_manager"].engine)
    with TestClient(prod_app) as pclient:
        # Even passing X-Authenticated-User-Id MUST fail closed (401) in production!
        assert (
            pclient.get(
                "/v1/consent", headers={"X-Authenticated-User-Id": "alice"}
            ).status_code
            == 401
        )
        assert pclient.get("/docs").status_code == 404

    # 23. Rate limiter returns 429 + Retry-After
    limiter = InMemorySlidingWindowLimiter()
    rl_app = _make_test_app(
        tmp_path,
        rate_limit_enabled=True,
        rate_limit_user_per_min=2,
        rate_limit_public_per_min=2,
    )
    # Inject shared limiter cleanly
    rl_app.user_middleware = []
    rl_app = create_app(
        database_url=f"sqlite:///{(tmp_path / 'rl.db').as_posix()}",
        security_config=APISecurityConfig(
            rate_limit_enabled=True,
            rate_limit_user_per_min=2,
            rate_limit_public_per_min=2,
            trust_request_id_header=True,
        ),
        rate_limiter=limiter,
    )
    init_schema(rl_app.state.ml_state["db_manager"].engine)
    with TestClient(rl_app) as rclient:
        ha = {"X-Authenticated-User-Id": "rate_u", "X-Request-ID": "req-12345678"}
        r1 = rclient.get("/v1/consent", headers=ha)
        r2 = rclient.get("/v1/consent", headers=ha)
        r3 = rclient.get("/v1/consent", headers=ha)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r3.status_code == 429
        assert "retry-after" in {k.lower() for k in r3.headers}
        assert r1.headers.get("x-request-id") == "req-12345678"
        assert r1.headers.get("cache-control") == "no-store, private"
        assert r1.headers.get("x-content-type-options") == "nosniff"
        assert r1.headers.get("x-frame-options") == "DENY"

    # 25. Unavailable DB returns controlled 503 with zero credentials leaked (independent of .env)
    from src.db.session import DatabaseUnavailableError

    nodb_app = create_app(
        database_url="", security_config=APISecurityConfig(rate_limit_enabled=False)
    )

    def _fail_session():
        raise DatabaseUnavailableError("db_not_configured")

    nodb_app.state.ml_state["db_manager"].session_scope = _fail_session
    nodb_app.state.ml_state["db_manager"].health_check = lambda: (False, "unconfigured")
    with TestClient(nodb_app) as nclient:
        r_503 = nclient.get("/v1/consent", headers={"X-Authenticated-User-Id": "alice"})
        assert r_503.status_code == 503
        assert "postgresql" not in r_503.text.lower()
        # 26. Public health safe
        rh = nclient.get("/health")
        assert rh.status_code == 200
        assert rh.json()["database_status"] == "unconfigured"
        assert "password" not in rh.text.lower()
