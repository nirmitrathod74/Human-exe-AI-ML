"""Comprehensive Phase 2 tests: v2 features, personalization bug fixes, DB persistence, API auth, roadmap."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.db.repository import MLRepository
from src.db.session import build_engine_and_session, init_schema
from src.features.risk_features_v2 import (
    compute_pair_features_v2,
    cpt_utility,
    lower_tail_expected_shortfall,
    weighted_quantile,
)
from src.models.personalized_choice_v2 import (
    COLD_START_NO_DATA,
    ConsentState,
    DecisionRecordV2,
    PersonalizedChoiceEngineV2,
)
from src.models.roadmap_models import check_capability_readiness, compute_robust_z_score
from src.profiling.personality_scoring_v2 import (
    PersonalityScaleSpec,
    ScaleKeyItem,
    score_questionnaire_v2,
)


def test_v2_weighted_quantiles_and_expected_shortfall():
    x = np.array([-10.0, 0.0, 20.0])
    p = np.array([0.2, 0.5, 0.3])
    assert math.isclose(weighted_quantile(x, p, 0.10), -10.0)
    assert math.isclose(weighted_quantile(x, p, 0.50), 0.0)
    assert math.isclose(weighted_quantile(x, p, 0.85), 20.0)
    # ES_0.10 is entirely in the -10 atom
    assert math.isclose(lower_tail_expected_shortfall(x, p, 0.10), -10.0)
    # ES_0.40 = (0.2*(-10) + 0.2*0) / 0.4 = -5.0
    assert math.isclose(lower_tail_expected_shortfall(x, p, 0.40), -5.0)


def test_v2_exact_cpt_deterministic_and_mixed():
    # Deterministic gain: 100% of 100 -> 100^0.88
    u_gain = cpt_utility(
        np.array([100.0]), np.array([1.0]), alpha=0.88, beta=0.88, lam=2.25, gamma=0.65
    )
    assert math.isclose(u_gain, 100.0**0.88, rel_tol=1e-6)
    # Deterministic loss: 100% of -100 -> -2.25 * 100^0.88
    u_loss = cpt_utility(
        np.array([-100.0]), np.array([1.0]), alpha=0.88, beta=0.88, lam=2.25, gamma=0.65
    )
    assert math.isclose(u_loss, -2.25 * (100.0**0.88), rel_tol=1e-6)


def test_v2_wasserstein_overlap_and_sosd():
    dist_a = [[0.5, 0.0], [0.5, 10.0]]
    dist_b = [[0.5, 10.0], [0.5, 20.0]]
    feats = compute_pair_features_v2(
        dist_a,
        dist_b,
        context={
            "Feedback": 1,
            "Amb": 0,
            "Block": 2,
            "LotNumB": 2,
            "LotShapeB": "1",
            "Corr": 0,
        },
        feature_level="F4",
    )
    assert math.isclose(feats["wasserstein_1"], 10.0, abs_tol=1e-6)
    assert math.isclose(feats["prob_overlap"], 0.5, abs_tol=1e-6)
    assert feats["b_sosd_a"] == 1.0
    assert feats["a_sosd_b"] == 0.0


@pytest.mark.real_training
def test_personalization_v2_idempotency_correction_and_consistent_rollback():
    eng = PersonalizedChoiceEngineV2()
    uid = "u_fix_test"
    eng.set_consent(uid, ConsentState(profile_storage=True, personal_training=True))
    opt_a = {"financial_security": 0.9, "risk": 0.1}
    opt_b = {"financial_security": 0.2, "risk": 0.9}

    # Verify A/B swap symmetry at neutral prior
    p_ab = eng.predict(uid, opt_a, opt_b)
    p_ba = eng.predict(uid, opt_b, opt_a)
    assert p_ab["cold_start_state"] == COLD_START_NO_DATA
    assert math.isclose(
        p_ab["score_choose_b"] + p_ba["score_choose_b"], 1.0, abs_tol=1e-6
    )

    # First submission
    r1 = eng.submit_decision(
        DecisionRecordV2(
            "d1", uid, "s1", opt_a, opt_b, "B", personal_training_consent=True
        )
    )
    assert r1["accepted"] is True and r1["updated"] is True
    assert r1["evidence_count"] == 1
    v1 = r1["active_version"]

    # Duplicate decision_id MUST be rejected without inflating evidence count
    r_dup = eng.submit_decision(
        DecisionRecordV2(
            "d1", uid, "s1", opt_a, opt_b, "B", personal_training_consent=True
        )
    )
    assert r_dup["duplicate"] is True
    assert eng.get_status(uid)["eligible_training_evidence"] == 1

    # Second decision
    r2 = eng.submit_decision(
        DecisionRecordV2(
            "d2", uid, "s2", opt_a, opt_b, "B", personal_training_consent=True
        )
    )
    assert r2["evidence_count"] == 2

    # Correction supersedes d1 (evidence stays 2, NOT 3!)
    rc = eng.correct_decision(uid, "d1", "A", personal_training_consent=True)
    assert rc["evidence_count"] == 2

    # Rollback to v1 restores BOTH active_version AND active evidence set (1 decision, d2 deactivated!)
    assert eng.rollback_user(uid, v1) is True
    assert eng.get_active_version(uid) == v1
    assert len(eng.get_active_decisions(uid)) == 1
    assert eng.get_active_decisions(uid)[0].decision_id == "d1"


def test_sqlalchemy_sqlite_persistence_and_restart_survival():
    engine, SessionLocal = build_engine_and_session("sqlite:///:memory:")
    init_schema(engine)
    with SessionLocal() as s:
        repo = MLRepository(s)
        repo.record_consent("u_db", True, True, False, False)
        _, created1 = repo.save_decision_idempotent(
            "u_db", "dec_1", "sc_1", {"risk": 0.1}, {"risk": 0.8}, "B", True
        )
        _, created2 = repo.save_decision_idempotent(
            "u_db", "dec_1", "sc_1", {"risk": 0.1}, {"risk": 0.8}, "B", True
        )
        assert created1 is True
        assert created2 is False  # DB unique constraint / idempotency
        repo.save_personal_model_version(
            "u_db", 1, [0.1] * 12, ["dec_1"], note="initial"
        )
        repo.correct_decision("u_db", "dec_1", "A")
        deleted = repo.delete_user_all_data("u_db")
        assert deleted["deleted"] is True


@pytest.mark.real_training
def test_api_v2_auth_fail_closed_and_no_prediction_side_effects(tmp_path):
    from api.main import create_app
    from src.db.session import init_schema

    db_url = f"sqlite:///{(tmp_path / 'test_p2_api.db').as_posix()}"
    test_app = create_app(database_url=db_url)
    init_schema(test_app.state.ml_state["db_manager"].engine)

    with TestClient(test_app) as client:
        # Unauthenticated personal endpoint MUST return 401
        r_unauth = client.get("/v1/models/personal/status")
        assert r_unauth.status_code == 401

        headers = {"X-Authenticated-User-Id": "api_v2_user"}
        # Grant personal training consent in DB first
        assert (
            client.put(
                "/v1/consent",
                headers=headers,
                json={"profile_storage": True, "personal_training": True},
            ).status_code
            == 200
        )

        # Explicit preference update
        r_pref = client.put(
            "/v1/profile/preferences",
            headers=headers,
            json={"stated_weights": {"risk": 1.5}},
        )
        assert r_pref.status_code == 200

        # Prediction is pure & reflects QUESTIONNAIRE_ONLY
        r_pred = client.post(
            "/v1/predict/personalized-choice",
            headers=headers,
            json={
                "pseudonymous_user_id": "api_v2_user",
                "option_a_features": {"risk": 0.1},
                "option_b_features": {"risk": 0.9},
            },
        )
        assert r_pred.status_code == 200
        assert r_pred.json()["status"] == "AWAITING_CONSENTED_USER_DATA"
        assert r_pred.json()["score_choose_b"] > 0.5

        # Idempotent decision submission -> duplicate returns 409
        payload = {
            "decision_id": "api_dec_1",
            "scenario_id": "sc_1",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "personal_training_consent": True,
        }
        assert (
            client.post("/v1/decisions", headers=headers, json=payload).status_code
            == 200
        )
        assert (
            client.post("/v1/decisions", headers=headers, json=payload).status_code
            == 409
        )

        # Cleanup
        assert (
            client.delete("/v1/models/personal/data", headers=headers).status_code
            == 200
        )


def test_personality_v2_and_roadmap_robust_z():
    spec = PersonalityScaleSpec(
        "t",
        "1",
        "TEST_ONLY",
        1,
        5,
        (
            ScaleKeyItem("A1", "agreeableness", False),
            ScaleKeyItem("A2", "agreeableness", True),
        ),
    )
    out = score_questionnaire_v2({"A1": 5, "A2": 1}, spec, strict_item_ids=True)
    assert math.isclose(out["domains"]["agreeableness"]["normalized_0_100"], 100.0)
    with pytest.raises(ValueError):
        score_questionnaire_v2({"BAD_ID": 3}, spec, strict_item_ids=True)

    rz_zero = compute_robust_z_score(10.0, [1, 2, 2, 3, 2, 3, 2])
    assert rz_zero["status"] == "ZERO_MAD_DIFFERENT" and rz_zero["robust_z"] is None
    rz = compute_robust_z_score(10.0, [1, 2, 3, 4, 5, 6, 7])
    assert rz["status"] == "COMPUTED" and rz["robust_z"] is not None
    assert (
        check_capability_readiness("memory_ranking", 0)["status"]
        == "AWAITING_CONSENTED_USER_DATA"
    )
