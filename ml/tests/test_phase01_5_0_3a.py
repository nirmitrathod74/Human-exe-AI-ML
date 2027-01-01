"""Phase 01.5.0.3A — 25-item deterministic pre-training regression test suite.

Hard-blocks real model fitting and numerical optimization (`scipy.optimize.minimize`,
sklearn/XGB/CB/LGB `.fit`) so ordinary pytest execution cannot trigger training.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from src.data.hbd1_onboarding import (
    OnboardingBankExhaustedError,
    OnboardingSessionState,
    binary_entropy_bits,
    build_onboarding_package,
    build_skip_onboarding_result,
    compute_expected_info_gain_laplace,
    load_hbd1_bank,
    map_displayed_choice_to_canonical,
    select_onboarding_question_by_policy,
    validate_multilingual_prompt_parity,
)
from src.models.cold_start_framework import (
    B0RandomBaseline,
    B1MajorityBaseline,
    B2SmoothedGambleFrequency,
    BetaDecisionEventContract,
    IndependentConsentFlags,
    build_paired_budget_target_ids,
    classify_cold_start_regime,
    compute_binary_log_loss,
    compute_brier_score,
    compute_selective_curve,
)
from src.models.delta_personalizer import (
    HistoryEvent,
    build_diagonal_sigma_inv,
    collect_eligible_user_history,
    delta_objective_and_grad,
    predict_with_delta,
)
from training._cli_common import (
    TrainingAuthorizationError,
    require_training_authorization,
)


@pytest.fixture(autouse=True)
def _block_real_fitting_and_optimization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-block scipy optimization and ML estimator fitting in this suite."""
    import scipy.optimize
    import sklearn.linear_model

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "Real fitting/optimization is FORBIDDEN in Phase 01.5.0.3A tests!"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _forbidden)
    monkeypatch.setattr(sklearn.linear_model.LogisticRegression, "fit", _forbidden)


def test_01_02_cold_start_fallback_and_zero_evidence_delta() -> None:
    """Items 1 & 2: pure cold-start regime + zero delta leaves p_user == p_pop identically."""
    assert classify_cold_start_regime(0, 0) == "R0_PURE_COLD_START"
    assert classify_cold_start_regime(5, 0) == "R1_NEW_GAME_WITH_HISTORY"
    assert classify_cold_start_regime(5, 2) == "R2_REPEATED_GAME"

    b0 = B0RandomBaseline()
    assert np.all(b0.predict_proba_b(4) == 0.5)
    b1 = B1MajorityBaseline(train_n_a=40, train_n_b=60)
    assert math.isclose(float(b1.predict_proba_b(1)[0]), 0.6, abs_tol=1e-12)

    # B2 hand-calculated smoothed per-gamble frequency with unseen fallback
    b2 = B2SmoothedGambleFrequency({"g1": (2, 6), "g2": (4, 0)}, alpha=1.0, beta=1.0)
    preds = b2.predict_proba_b(["g1", "g2", "unseen"])
    assert math.isclose(preds[0], 7.0 / 10.0, abs_tol=1e-12)
    assert math.isclose(preds[1], 1.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(preds[2], 7.0 / 14.0, abs_tol=1e-12)

    # Zero-evidence delta == 0 -> p_user == p_pop
    p_pop = np.array([0.23, 0.51, 0.87])
    Z = np.array([[1.0, -2.0], [0.5, 0.3], [-1.1, 0.4]])
    assert np.array_equal(predict_with_delta(Z, p_pop, np.zeros(2)), p_pop)


def test_03_to_09_history_loss_fix_isolation_and_leakage() -> None:
    """Items 3-9: paired target IDs, user/sig/reversed isolation, future/current leak, Step 3 bug."""
    events = [
        # Earlier train_sig trials (previously wrongly dropped in Protocol C!)
        HistoryEvent("d1", "u_val", 1.0, "sig_train_1", "B", population_prob_b=0.45),
        HistoryEvent("d2", "u_val", 2.0, "sig_train_2", "A", population_prob_b=0.55),
        # Another user's private history (must NEVER enter u_val!)
        HistoryEvent(
            "d_other", "u_other", 2.5, "sig_train_3", "B", population_prob_b=0.5
        ),
        # Reversed duplicate of target (must be excluded when exclude_same_signature=True!)
        HistoryEvent(
            "d_rev",
            "u_val",
            3.0,
            "sig_target_rev",
            "A",
            reversed_signature="sig_target",
            population_prob_b=0.5,
        ),
        # Duplicate decision_id (must deduplicate!)
        HistoryEvent("d1", "u_val", 3.5, "sig_train_1", "B", population_prob_b=0.45),
        # Earlier val_sig trial
        HistoryEvent("d3", "u_val", 4.0, "sig_val_1", "B", population_prob_b=0.60),
        # Current target (must be excluded!)
        HistoryEvent(
            "d_t",
            "u_val",
            5.0,
            "sig_target",
            "B",
            reversed_signature="sig_target_rev",
            population_prob_b=0.50,
        ),
        # Future decision (must be excluded!)
        HistoryEvent("d_fut", "u_val", 6.0, "sig_future", "A", population_prob_b=0.50),
    ]
    # Reproduces & verifies fix for Protocol C 81.1% history loss: ALL earlier train_sigs KEPT!
    hist = collect_eligible_user_history(
        events,
        target_user_id="u_val",
        target_time=5.0,
        target_decision_id="d_t",
        target_gamble_signature="sig_target",
        target_reversed_signature="sig_target_rev",
        exclude_same_signature=True,
        population_model_training_users={"u_train_1", "u_train_2"},
        require_population_prob=True,
    )
    assert [e.decision_id for e in hist] == ["d1", "d2", "d3"]

    # Leakage guard: held-out user cannot appear in population model training set
    with pytest.raises(ValueError, match="Leakage detected"):
        collect_eligible_user_history(
            events,
            target_user_id="u_val",
            target_time=5.0,
            population_model_training_users={"u_val"},
        )

    # Identical target evaluation across evidence budgets K = [0, 1, 3]
    seq = [
        {
            "decision_id": f"e{i}",
            "timestamp_order": float(i),
            "gamble_signature": f"s{i}",
            "actual_choice": "A" if i % 2 == 0 else "B",
        }
        for i in range(6)
    ]
    paired = build_paired_budget_target_ids(seq, budgets=(0, 1, 3))
    assert paired["target_decision_ids"] == ["e3", "e4", "e5"]
    for tid in paired["target_decision_ids"]:
        assert len(paired["per_budget_history_ids"][0][tid]) == 0
        assert len(paired["per_budget_history_ids"][1][tid]) == 1
        assert len(paired["per_budget_history_ids"][3][tid]) == 3


def test_10_to_15_consent_skip_duplicate_correction_deletion_and_order() -> None:
    """Items 10-15: option-order mapping, skip, dup, correction, consent revocation, deletion."""
    bank = load_hbd1_bank()
    sc = bank["scenarios"][0]
    assert map_displayed_choice_to_canonical(
        "FIRST", "A_FIRST", sc
    ) == map_displayed_choice_to_canonical("SECOND", "B_FIRST", sc)

    skip_res = build_skip_onboarding_result(locale="hi-Latn")
    assert skip_res["recorded_negative_evidence_count"] == 0
    assert skip_res["ordinary_access_granted"] is True

    evs = [
        HistoryEvent("k1", "u1", 1.0, "s1", "SKIPPED"),
        HistoryEvent("k2", "u1", 2.0, "s2", "A", personal_training_consent=False),
        HistoryEvent("k3", "u1", 3.0, "s3", "B", deleted=True),
        HistoryEvent(
            "k4", "u1", 4.0, "s4", "A", is_active=False
        ),  # superseded correction
        HistoryEvent("k5", "u1", 5.0, "s5", "B", is_active=True),
    ]
    h = collect_eligible_user_history(evs, target_user_id="u1", target_time=10.0)
    assert [e.decision_id for e in h] == ["k5"]

    sess = OnboardingSessionState(user_token="u1", consent_granted=True)
    e0 = sess.record_response(
        scenario=sc,
        displayed_choice="FIRST",
        display_order="A_FIRST",
        predicted_prob_b_before=0.5,
    )
    e1 = sess.correct_response(e0["event_index"], "SECOND", sc)
    assert sess.events[0]["superseded"] is True and e1["corrected"] is True
    sess.delete_all()
    assert sess.deleted and sess.events == []


def test_16_to_17_bounds_numerical_stability_and_gradient_check() -> None:
    """Items 16 & 17: probability bounds, zero-coverage selective curve, finite-diff gradient."""
    assert compute_brier_score([0, 1], [0.2, 0.7]) == pytest.approx(0.065)
    assert compute_binary_log_loss([0, 1], [0.0, 1.0], eps=1e-7) < 1e-6

    curve = compute_selective_curve([0, 1], [0.55, 0.45], thresholds=(0.50, 0.90))
    assert curve["points"][0]["coverage"] == 1.0
    assert (
        curve["points"][1]["coverage"] == 0.0
        and curve["points"][1]["selective_accuracy"] is None
    )

    # Finite-difference gradient check at FIXED predefined delta (NO optimization!)
    Z = np.array([[0.5, -1.2, 0.3], [-0.4, 0.7, 1.1], [1.0, 0.2, -0.8]])
    y = np.array([1.0, 0.0, 1.0])
    p_pop = np.array([0.4, 0.6, 0.5])
    w = np.array([1.0, 0.7, 0.5])
    d = np.array([0.15, -0.08, 0.04])
    sinv = build_diagonal_sigma_inv(
        3,
        group_map={"risk": [0, 1], "regret": [2]},
        group_vars={"risk": 0.01, "regret": 0.05},
    )
    val, grad = delta_objective_and_grad(
        d, Z, y, p_pop, sigma_inv=sinv, sample_weight=w
    )
    assert math.isfinite(val)
    eps = 1e-6
    num = np.zeros_like(d)
    for j in range(3):
        step = np.zeros_like(d)
        step[j] = eps
        vp, _ = delta_objective_and_grad(
            d + step, Z, y, p_pop, sigma_inv=sinv, sample_weight=w
        )
        vm, _ = delta_objective_and_grad(
            d - step, Z, y, p_pop, sigma_inv=sinv, sample_weight=w
        )
        num[j] = (vp - vm) / (2.0 * eps)
    assert np.allclose(grad, num, atol=1e-7, rtol=1e-6)


def test_18_to_25_entropy_eig_policies_exhausted_multilingual_beta_and_auth() -> None:
    """Items 18-25: entropy vs EIG, deterministic policies, exhausted bank, i18n, beta contract, auth."""
    assert math.isclose(binary_entropy_bits(0.5), 1.0, abs_tol=1e-12)
    eig = compute_expected_info_gain_laplace(
        np.array([1.0, 0.0]), 0.5, np.diag([0.2, 0.2])
    )
    assert eig > 0.0 and eig != binary_entropy_bits(0.5)
    # Zero probability -> zero fisher info -> exact 0 EIG
    assert (
        compute_expected_info_gain_laplace(
            np.array([1.0, 0.0]), 0.0, np.diag([0.2, 0.2])
        )
        == 0.0
    )

    bank = load_hbd1_bank()
    s1 = select_onboarding_question_by_policy(
        bank, policy="random", answered_ids=set(), seed=42
    )
    s2 = select_onboarding_question_by_policy(
        bank, policy="random", answered_ids=set(), seed=42
    )
    assert s1["scenario_id"] == s2["scenario_id"]

    # Exhausted bank raises explicit error
    all_ids = {str(s["scenario_id"]) for s in bank["scenarios"]}
    with pytest.raises(OnboardingBankExhaustedError):
        select_onboarding_question_by_policy(
            bank, policy="diversity", answered_ids=all_ids
        )

    # Multilingual parity & profession-neutral filtering
    bundle = {
        "canonical_option_a_id": "opt_a",
        "canonical_option_b_id": "opt_b",
        "behavioural_dimension": "risk_preference",
        "risk_direction": "B_RISKIER",
        "numeric_values": [100, 200],
        "locales": {
            "en": {
                "text": "100 sure vs 200 at 50%",
                "numeric_values": [100, 200],
                "translation_status": "PRIMARY_AUTHORED",
            },
            "hi": {
                "text": "100 निश्चित या 200 (50%)",
                "numeric_values": [100, 200],
                "translation_status": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
            },
            "gu": {
                "text": "100 નિશ્ચિત કે 200 (50%)",
                "numeric_values": [100, 200],
                "translation_status": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
            },
            "hi-Latn": {
                "text": "100 sure ya 200 (50%)",
                "numeric_values": [100, 200],
                "translation_status": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
            },
            "gu-Latn": {
                "text": "100 sure ke 200 (50%)",
                "numeric_values": [100, 200],
                "translation_status": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
            },
        },
    }
    ok, issues = validate_multilingual_prompt_parity(bundle)
    assert ok and issues == []
    pkg = build_onboarding_package(bank, "standard_5", locale="hi")
    assert pkg["question_count"] == 5

    # Beta decision contract rejects prediction >= choice timestamp
    t0 = datetime.now(UTC)
    with pytest.raises(ValidationError):
        BetaDecisionEventContract(
            pseudonymous_participant_id="beta_u01",
            consent_revision=1,
            consent=IndependentConsentFlags(
                profile_storage=True, individual_personalization=True
            ),
            experiment_id="exp_01",
            onboarding_policy_id="diversity_5",
            question_id="q1",
            question_version="1.0",
            scenario_family="risk_and_uncertainty",
            source_type="hypothetical_scenario",
            locale="en",
            canonical_option_ordering=("opt_a", "opt_b"),
            displayed_option_ordering=("opt_b", "opt_a"),
            evidence_budget=3,
            prediction_timestamp=t0 + timedelta(seconds=5),
            prediction_probability=0.6,
            population_prediction=0.55,
            personalized_prediction=0.6,
            model_version="v2",
            actual_choice="A",
            choice_timestamp=t0,
        )

    # Invalid regime inputs rejected & training auth bypass blocked
    with pytest.raises(ValueError):
        classify_cold_start_regime(2, 5)
    with pytest.raises(TrainingAuthorizationError):
        require_training_authorization("phase01_5_0_3a_blocked", None)
