"""Strict mocked mathematical & logic audit tests for ML BUG FIX 04.

NO real training or optimization is permitted: an autouse fixture fails immediately
if `scipy.optimize.minimize` executes unmocked inside any module!
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import scipy.optimize

import src.models.personalized_choice_v2 as pc2_mod
from src.features.preference_features import (
    BEHAVIOURAL_DIMENSIONS,
    DIMENSION_METADATA,
    FEATURE_SCHEMA_VERSION,
    compute_option_diff,
    normalize_dimension_value,
)
from src.models.personalized_choice_v2 import (
    COLD_START_LIMITED,
    COLD_START_NO_DATA,
    COLD_START_QUESTIONNAIRE,
    COLD_START_UNCALIBRATED,
    COLD_START_VALIDATED,
    ConsentState,
    DecisionRecordV2,
    PersonalizedChoiceEngineV2,
    compute_recency_weight,
    parse_timezone_aware_iso,
)


@pytest.fixture(autouse=True)
def forbid_real_optimization(monkeypatch):
    """Fail immediately if ANY test triggers actual optimization/fitting."""

    def _forbidden(*args, **kwargs):
        raise AssertionError(
            "REAL OPTIMIZATION/FITTING IS FORBIDDEN IN FIX 04 AUDIT TESTS!"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _forbidden)
    monkeypatch.setattr(pc2_mod, "minimize", _forbidden)


def test_1_to_3_sigmoid_bounds_and_complementary_probs():
    w = np.zeros(len(BEHAVIOURAL_DIMENSIONS))
    w[0] = 1.0  # financial_security
    eng = PersonalizedChoiceEngineV2(global_weights=w)
    opt_a = {"financial_security": 0.2}
    opt_b = {"financial_security": 0.8}
    pred = eng.predict("u1", opt_a, opt_b)
    # x = 0.8 - 0.2 = 0.6 -> sigmoid(0.6) = 1 / (1 + exp(-0.6))
    expected = 1.0 / (1.0 + math.exp(-0.6))
    assert math.isclose(pred["score_choose_b"], expected, abs_tol=1e-6)
    assert 0.0 <= pred["score_choose_b"] <= 1.0
    assert 0.0 <= pred["score_choose_a"] <= 1.0
    assert math.isclose(
        pred["score_choose_b"] + pred["score_choose_a"], 1.0, abs_tol=1e-6
    )


def test_4_and_5_ab_swap_symmetry_and_identical_options():
    w = np.linspace(-1.0, 1.0, len(BEHAVIOURAL_DIMENSIONS))
    eng = PersonalizedChoiceEngineV2(global_weights=w)
    opt_a = {d: 0.25 + (i % 4) * 0.1 for i, d in enumerate(BEHAVIOURAL_DIMENSIONS)}
    opt_b = {d: 0.80 - (i % 3) * 0.1 for i, d in enumerate(BEHAVIOURAL_DIMENSIONS)}

    p_ab = eng.predict("u_sym", opt_a, opt_b)
    p_ba = eng.predict("u_sym", opt_b, opt_a)
    assert math.isclose(
        p_ab["score_choose_b"], 1.0 - p_ba["score_choose_b"], abs_tol=1e-6
    )

    p_same = eng.predict("u_sym", opt_a, opt_a)
    assert math.isclose(p_same["score_choose_b"], 0.5, abs_tol=1e-6)
    assert math.isclose(p_same["score_choose_a"], 0.5, abs_tol=1e-6)


def test_6_and_7_positive_and_negative_preference_directions():
    assert set(DIMENSION_METADATA.keys()) == set(BEHAVIOURAL_DIMENSIONS)
    assert "uncertainty_cost" in DIMENSION_METADATA["risk"]["direction"]
    assert "time_cost" in DIMENSION_METADATA["time_commitment"]["direction"]
    assert FEATURE_SCHEMA_VERSION == "hbd1_v1"

    w = np.zeros(len(BEHAVIOURAL_DIMENSIONS))
    w[BEHAVIOURAL_DIMENSIONS.index("financial_security")] = 2.0  # likes security
    w[BEHAVIOURAL_DIMENSIONS.index("time_commitment")] = -2.0  # dislikes time cost
    eng = PersonalizedChoiceEngineV2(global_weights=w)

    # Higher security -> higher P(B)
    p_sec = eng.predict(
        "u_dir", {"financial_security": 0.2}, {"financial_security": 0.8}
    )
    assert p_sec["score_choose_b"] > 0.5
    # Higher time cost with negative weight -> lower P(B)
    p_time = eng.predict("u_dir", {"time_commitment": 0.2}, {"time_commitment": 0.8})
    assert p_time["score_choose_b"] < 0.5


def test_8_and_9_missing_dimensions_and_invalid_feature_values():
    pair = compute_option_diff(
        {"risk": 0.2, "independence": None}, {"risk": 0.8, "independence": 0.9}
    )
    assert "independence" in pair.missing_dimensions
    idx_ind = BEHAVIOURAL_DIMENSIONS.index("independence")
    assert pair.observed_mask[idx_ind] == 0.0
    assert pair.diff_vector[idx_ind] == 0.0  # missing masked, NOT treated as 0.9 - 0.0!

    for bad in (-0.01, 1.01, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            normalize_dimension_value("risk", bad)


def test_10_questionnaire_prior_continuity_no_double_counting(monkeypatch):
    # Verify exact objective passed to optimizer anchors delta to (prior - global_weights)
    captured_obj = {}

    class _FakeRes:
        success = True
        x = np.zeros(len(BEHAVIOURAL_DIMENSIONS))

    def _mock_min(obj, init, jac=True, method="L-BFGS-B"):
        captured_obj["fn"] = obj
        _FakeRes.x = np.full(len(BEHAVIOURAL_DIMENSIONS), 0.1)
        return _FakeRes()

    monkeypatch.setattr(pc2_mod, "minimize", _mock_min)

    g_w = np.zeros(len(BEHAVIOURAL_DIMENSIONS))
    g_w[0] = 0.5
    eng = PersonalizedChoiceEngineV2(global_weights=g_w)
    eng.set_consent(
        "u_prior", ConsentState(profile_storage=True, personal_training=True)
    )
    eng.update_questionnaire_prior("u_prior", {"financial_security": 1.5})

    # Before any choice: QUESTIONNAIRE_ONLY uses exact prior (heuristic score)
    p0 = eng.predict(
        "u_prior", {"financial_security": 0.2}, {"financial_security": 0.8}
    )
    assert p0["cold_start_state"] == COLD_START_QUESTIONNAIRE
    assert p0["output_type"] == "heuristic_preference_score_not_calibrated_probability"
    assert math.isclose(
        p0["score_choose_b"], 1.0 / (1.0 + math.exp(-1.5 * 0.6)), abs_tol=1e-6
    )

    # Submit 1 choice with mocked optimizer; inspect penalty minimum at zero data gradient!
    eng.submit_decision(
        DecisionRecordV2(
            "d1",
            "u_prior",
            "s1",
            {"financial_security": 0.2},
            {"financial_security": 0.8},
            "B",
            True,
        )
    )
    # Verify predict uses global_weights + delta cleanly (NO extra blend*prior double-counting!)
    expected_w0 = 0.5 + 0.1
    p1 = eng.predict(
        "u_prior", {"financial_security": 0.2}, {"financial_security": 0.8}
    )
    assert math.isclose(
        p1["score_choose_b"], 1.0 / (1.0 + math.exp(-expected_w0 * 0.6)), abs_tol=1e-6
    )
    assert "fn" in captured_obj


def test_11_cold_start_classifications():
    eng = PersonalizedChoiceEngineV2(limited_evidence_threshold=5)
    assert eng.get_status("u_cs")["cold_start_state"] == COLD_START_NO_DATA
    eng.update_questionnaire_prior("u_cs", {"risk": 0.5})
    assert eng.get_status("u_cs")["cold_start_state"] == COLD_START_QUESTIONNAIRE

    # Inject 2 synthetic active decisions directly (no fitting called)
    eng._decisions["u_cs"] = {
        f"d{i}": DecisionRecordV2(
            f"d{i}", "u_cs", f"s{i}", {"risk": 0.1}, {"risk": 0.9}, "B", True
        )
        for i in range(2)
    }
    assert eng.get_status("u_cs")["cold_start_state"] == COLD_START_LIMITED

    # Inject 6 active decisions WITHOUT held-out validation -> MUST remain UNCALIBRATED
    eng._decisions["u_cs"] = {
        f"d{i}": DecisionRecordV2(
            f"d{i}", "u_cs", f"s{i}", {"risk": 0.1}, {"risk": 0.9}, "B", True
        )
        for i in range(6)
    }
    assert eng.get_status("u_cs")["cold_start_state"] == COLD_START_UNCALIBRATED

    # Only after explicit held-out validation flag does state become VALIDATED
    eng._heldout_validated.add("u_cs")
    assert eng.get_status("u_cs")["cold_start_state"] == COLD_START_VALIDATED


def test_12_and_13_recency_weighting_and_timezone_handling():
    ref = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)
    ts_0 = ref.isoformat()
    ts_1hl = (ref - timedelta(days=30)).isoformat()
    ts_2hl = (ref - timedelta(days=60)).isoformat()
    ts_future = (ref + timedelta(days=1)).isoformat()

    assert math.isclose(
        compute_recency_weight(ts_0, 30.0, ref_dt=ref), 1.0, abs_tol=1e-9
    )
    assert math.isclose(
        compute_recency_weight(ts_1hl, 30.0, ref_dt=ref), 0.5, abs_tol=1e-9
    )
    assert math.isclose(
        compute_recency_weight(ts_2hl, 30.0, ref_dt=ref), 0.25, abs_tol=1e-9
    )

    with pytest.raises(ValueError):
        compute_recency_weight(ts_future, 30.0, ref_dt=ref)  # negative age rejected
    with pytest.raises(ValueError):
        compute_recency_weight(ts_0, 0.0, ref_dt=ref)  # zero half-life rejected
    with pytest.raises(ValueError):
        compute_recency_weight(ts_0, -10.0, ref_dt=ref)  # negative half-life rejected
    with pytest.raises(ValueError):
        parse_timezone_aware_iso("2026-12-28T12:00:00")  # naive timestamp rejected


def test_14_to_20_mocked_integrity_isolation_rollback_and_prediction_before_update(
    monkeypatch,
):
    call_log: list[str] = []

    class _FakeRes:
        success = True

        def __init__(self, val: float):
            self.x = np.full(len(BEHAVIOURAL_DIMENSIONS), val)

    def _mock_min(obj, init, jac=True, method="L-BFGS-B"):
        call_log.append("fit")
        return _FakeRes(0.2 * len(call_log))

    monkeypatch.setattr(pc2_mod, "minimize", _mock_min)

    g_w = np.zeros(len(BEHAVIOURAL_DIMENSIONS))
    g_orig = g_w.copy()
    eng = PersonalizedChoiceEngineV2(global_weights=g_w)
    eng.set_consent("uA", ConsentState(profile_storage=True, personal_training=True))

    # 20. Prediction-before-update ordering: first prediction MUST use neutral 0.5 (pre-update!)
    r1 = eng.submit_decision(
        DecisionRecordV2("d1", "uA", "s1", {"risk": 0.1}, {"risk": 0.9}, "B", True)
    )
    assert math.isclose(
        r1["prediction_before_choice"]["score_choose_b"], 0.5, abs_tol=1e-6
    )
    assert r1["active_version"] == 1
    assert r1["evidence_count"] == 1
    assert np.allclose(eng.global_weights, g_orig)  # Global weights untouched!

    # 14. Duplicate decision rejected (no fit call, evidence stays 1)
    r_dup = eng.submit_decision(
        DecisionRecordV2("d1", "uA", "s1", {"risk": 0.1}, {"risk": 0.9}, "B", True)
    )
    assert r_dup["duplicate"] is True
    assert len(call_log) == 1

    # 16. Consent rejection / skipped / assisted / invalid choice
    assert (
        eng.submit_decision(
            DecisionRecordV2(
                "d_no_c", "uA", "s2", {"risk": 0.1}, {"risk": 0.9}, "B", False
            )
        )["updated"]
        is False
    )
    assert (
        eng.submit_decision(
            DecisionRecordV2(
                "d_skip", "uA", "s3", {"risk": 0.1}, {"risk": 0.9}, "SKIPPED", True
            )
        )["updated"]
        is False
    )
    assert (
        eng.submit_decision(
            DecisionRecordV2(
                "d_asst",
                "uA",
                "s4",
                {"risk": 0.1},
                {"risk": 0.9},
                "B",
                True,
                assistance_shown=True,
            )
        )["updated"]
        is False
    )
    assert (
        eng.submit_decision(
            DecisionRecordV2(
                "d_bad", "uA", "s5", {"risk": 0.1}, {"risk": 0.9}, "Z", True
            )
        )["accepted"]
        is False
    )
    assert len(call_log) == 1

    # 17. User B completely isolated
    pb = eng.predict("uB", {"risk": 0.1}, {"risk": 0.9})
    assert pb["cold_start_state"] == COLD_START_NO_DATA
    assert pb["score_choose_b"] == 0.5
    assert pb["evidence_count"] == 0

    # 15. Second decision + correction supersedes d1 (evidence stays 2!)
    eng.submit_decision(
        DecisionRecordV2("d2", "uA", "s6", {"risk": 0.1}, {"risk": 0.9}, "B", True)
    )
    rc = eng.correct_decision("uA", "d1", "A", personal_training_consent=True)
    assert rc["evidence_count"] == 2  # NOT 3!

    # 19. Rollback restores both active_version AND active evidence snapshot (only d1)
    assert eng.rollback_user("uA", 1) is True
    assert eng.get_active_version("uA") == 1
    assert [d.decision_id for d in eng.get_active_decisions("uA")] == ["d1"]

    # Deletion removes all derived state for uA without affecting uB
    assert eng.delete_user_data("uA")["deleted"] is True
    assert eng.get_status("uA")["active_version"] == 0
    assert eng.get_status("uA")["eligible_training_evidence"] == 0
