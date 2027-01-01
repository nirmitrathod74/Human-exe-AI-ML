"""Focused deterministic regression tests for Phase 01.4.9 modules (ZERO model training!)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data.hbd1_onboarding import (
    OnboardingSessionState,
    audit_hbd1_bank,
    binary_entropy_bits,
    build_onboarding_package,
    load_hbd1_bank,
    map_displayed_choice_to_canonical,
)
from src.features.cpc18_behavioral_econ import (
    CPTParams,
    build_cpc18_beh_econ_features,
    compute_cpt_utility,
    cpt_value_function,
    prelec_weight,
)


def test_prelec_cpt_math_and_exact_limits() -> None:
    """Verify Prelec exact 0/1 limits and rank-dependent CPT without naive normalization."""
    assert prelec_weight(0.0, 0.65) == 0.0
    assert prelec_weight(1.0, 0.65) == 1.0
    # At p = 1/e, Prelec satisfies exact fixed point w(1/e) = 1/e for ALL gamma > 0
    inv_e = 1.0 / math.e
    assert math.isclose(prelec_weight(inv_e, 0.65), inv_e, abs_tol=1e-12)
    assert math.isclose(prelec_weight(inv_e, 0.90), inv_e, abs_tol=1e-12)

    params = CPTParams(alpha=0.88, beta=0.88, loss_aversion=2.25, prelec_gamma=0.65)
    # Certain gain of 10 -> exact 10^0.88
    tot, g_b, l_b = compute_cpt_utility(np.array([10.0]), np.array([1.0]), params)
    assert math.isclose(tot, 10.0**0.88, abs_tol=1e-10)
    assert math.isclose(g_b, tot, abs_tol=1e-10)
    assert l_b == 0.0

    # Mixed 50/50 gamble (+50, -50) exhibits strict loss aversion (CPT < 0)
    tot_m, g_m, l_m = compute_cpt_utility(
        np.array([50.0, -50.0]), np.array([0.5, 0.5]), params
    )
    assert g_m > 0.0 and l_m < 0.0 and tot_m < 0.0
    # Hand-calculated rank-dependent check (NOT normalized!)
    w50 = prelec_weight(0.5, params.prelec_gamma)
    expected = w50 * (
        cpt_value_function(50.0, alpha=0.88, beta=0.88, loss_aversion=2.25)
        + cpt_value_function(-50.0, alpha=0.88, beta=0.88, loss_aversion=2.25)
    )
    assert math.isclose(tot_m, expected, abs_tol=1e-10)


def test_beh_econ_ambiguity_and_correlation_masking() -> None:
    """Amb==1 masks ALL B-prob/CPT/pairwise cols; Corr!=0 masks prob_b_gt_a."""
    rows = [
        # Independent, unambiguous
        {
            "Ha": 0,
            "pHa": 1.0,
            "La": 0,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 50,
            "pHb": 0.5,
            "Lb": -50,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 0.0,
        },
        # Ambiguous (Option B probs hidden!)
        {
            "Ha": 0,
            "pHa": 1.0,
            "La": 0,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 50,
            "pHb": 0.5,
            "Lb": -50,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 1,
            "Corr": 0.0,
        },
        # Correlated (joint dist not independent!)
        {
            "Ha": 10,
            "pHa": 0.5,
            "La": 0,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 20,
            "pHb": 0.5,
            "Lb": -10,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 1.0,
        },
    ]
    df = pd.DataFrame(rows)
    out = build_cpc18_beh_econ_features(df)
    assert len(out) == 3

    # Row 0 (Amb=0, Corr=0): independent comparison sums to 1.0
    p_sum = (
        out.loc[0, "prob_b_gt_a"]
        + out.loc[0, "prob_b_eq_a"]
        + out.loc[0, "prob_b_lt_a"]
    )
    assert math.isclose(float(p_sum), 1.0, abs_tol=1e-10)
    assert math.isclose(float(out.loc[0, "prob_b_gt_a"]), 0.5, abs_tol=1e-10)
    assert math.isfinite(float(out.loc[0, "cpt_diff"]))

    # Row 1 (Amb=1): support regret visible, ALL prob/CPT/indep cols strictly NaN
    assert math.isfinite(float(out.loc[1, "worst_case_diff"]))
    assert math.isfinite(float(out.loc[1, "minimax_regret_diff"]))
    for col in (
        "b_expected_downside",
        "b_cpt_value",
        "cpt_diff",
        "prob_b_gt_a",
        "loss_aversion_ev_interaction",
    ):
        assert math.isnan(float(out.loc[1, col])), f"Expected NaN for {col} when Amb==1"

    # Row 2 (Amb=0, Corr=1): CPT visible, prob_b_gt_a strictly NaN
    assert math.isfinite(float(out.loc[2, "cpt_diff"]))
    assert math.isnan(float(out.loc[2, "prob_b_gt_a"]))


def test_hbd1_onboarding_neutrality_consent_and_mapping() -> None:
    """Verify HBD-1 3/5/10 packages, entropy, display-order symmetry, consent & deletion."""
    assert binary_entropy_bits(0.0) == 0.0
    assert binary_entropy_bits(1.0) == 0.0
    assert math.isclose(binary_entropy_bits(0.5), 1.0, abs_tol=1e-12)

    bank = load_hbd1_bank()
    audit = audit_hbd1_bank(bank)
    assert audit["total_scenarios"] == 300
    assert audit["contains_human_labels"] is False
    assert audit["missing_canonical_option_ids"] == 0
    assert audit["flagged_role_specific_count"] > 0

    for profile, expected_n in (("quick_3", 3), ("standard_5", 5), ("extended_10", 10)):
        pkg = build_onboarding_package(
            bank, profile, user_token="u_test", locale="gu-Latn"
        )
        assert pkg["question_count"] == expected_n
        assert pkg["translation_status"] == "DEVELOPMENT_PENDING_NATIVE_REVIEW"
        assert pkg["contains_human_labels"] is False
        # Zero flagged role-specific IDs in universal onboarding
        flagged = set(audit["flagged_role_specific_sample"])
        assert all(item["scenario_id"] not in flagged for item in pkg["items"])

    # Display-order canonical mapping invariance
    sc = bank["scenarios"][0]
    side_a1, cid_a1 = map_displayed_choice_to_canonical("FIRST", "A_FIRST", sc)
    side_a2, cid_a2 = map_displayed_choice_to_canonical("SECOND", "B_FIRST", sc)
    assert side_a1 == side_a2 == "A"
    assert cid_a1 == cid_a2 == sc["canonical_option_a_id"]

    # Consent, correction, and deletion enforcement
    sess_no = OnboardingSessionState(user_token="u1", consent_granted=False)
    with pytest.raises(PermissionError):
        sess_no.record_response(
            scenario=sc,
            displayed_choice="FIRST",
            display_order="A_FIRST",
            predicted_prob_b_before=0.52,
        )

    sess = OnboardingSessionState(user_token="u1", consent_granted=True)
    ev0 = sess.record_response(
        scenario=sc,
        displayed_choice="FIRST",
        display_order="A_FIRST",
        predicted_prob_b_before=0.52,
    )
    ev1 = sess.correct_response(ev0["event_index"], "SECOND", sc)
    assert sess.events[0]["superseded"] is True
    assert ev1["corrected"] is True and ev1["canonical_choice"] == "B"
    assert ev1["predicted_prob_b_before"] == 0.52  # Original audit preserved!
    sess.delete_all()
    assert sess.deleted is True and len(sess.events) == 0
    with pytest.raises(PermissionError):
        sess.record_response(
            scenario=sc,
            displayed_choice="FIRST",
            display_order="A_FIRST",
            predicted_prob_b_before=0.5,
        )
