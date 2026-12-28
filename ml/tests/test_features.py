"""Hand-calculated mathematical tests for risky-choice feature engineering."""

from __future__ import annotations

import math

import pytest

from src.features.risk_features import (
    compute_gamble_features,
    compute_pair_features,
    consolidate_distribution,
)


def test_hand_calculated_gamble_a_and_b():
    # Prompt's exact hand-calculated example:
    # Gamble A: 50% chance of 100, 50% chance of 0 -> EV=50, Var=2500, Std=50
    # Gamble B: 100% chance of 40 -> EV=40, Var=0, Std=0
    dist_a = [[0.5, 100.0], [0.5, 0.0]]
    dist_b = [[1.0, 40.0]]

    fa = compute_gamble_features(dist_a, "A")
    fb = compute_gamble_features(dist_b, "B")

    assert math.isclose(fa["A_ev"], 50.0, abs_tol=1e-9)
    assert math.isclose(fa["A_var"], 2500.0, abs_tol=1e-9)
    assert math.isclose(fa["A_std"], 50.0, abs_tol=1e-9)
    assert fa["A_is_deterministic"] == 0.0
    assert fa["A_n_outcomes"] == 2.0
    assert math.isclose(fa["A_p_pos"], 0.5, abs_tol=1e-9)
    assert math.isclose(fa["A_p_zero"], 0.5, abs_tol=1e-9)
    assert math.isclose(fa["A_p_neg"], 0.0, abs_tol=1e-9)
    assert math.isclose(fa["A_entropy"], math.log(2.0), abs_tol=1e-9)

    assert math.isclose(fb["B_ev"], 40.0, abs_tol=1e-9)
    assert math.isclose(fb["B_var"], 0.0, abs_tol=1e-9)
    assert math.isclose(fb["B_std"], 0.0, abs_tol=1e-9)
    assert fb["B_is_deterministic"] == 1.0
    assert fb["B_moments_undefined"] == 1.0
    assert math.isclose(fb["B_entropy"], 0.0, abs_tol=1e-9)

    pair = compute_pair_features(dist_a, dist_b)
    assert math.isclose(pair["ev_diff"], -10.0, abs_tol=1e-9)
    assert math.isclose(pair["var_diff"], -2500.0, abs_tol=1e-9)
    assert math.isclose(pair["std_diff"], -50.0, abs_tol=1e-9)
    assert pair["det_vs_risky"] == -1.0  # B deterministic, A risky


def test_duplicate_payoff_consolidation():
    dist = [[0.2, 10.0], [0.3, 10.0], [0.5, 20.0]]
    x, p = consolidate_distribution(dist)
    assert len(x) == 2
    assert list(x) == [10.0, 20.0]
    assert math.isclose(p[0], 0.5, abs_tol=1e-9)
    assert math.isclose(p[1], 0.5, abs_tol=1e-9)


def test_negative_payouts_retained_and_loss_prob_correct():
    dist = [[0.4, -20.0], [0.6, 10.0]]
    f = compute_gamble_features(dist, "A")
    assert math.isclose(f["A_min"], -20.0, abs_tol=1e-9)
    assert math.isclose(f["A_max"], 10.0, abs_tol=1e-9)
    assert math.isclose(f["A_p_loss"], 0.4, abs_tol=1e-9)
    assert math.isclose(f["A_p_pos"], 0.6, abs_tol=1e-9)
    assert f["A_is_mixed"] == 1.0
    assert f["A_all_non_neg"] == 0.0
    assert math.isclose(f["A_ev"], -2.0, abs_tol=1e-9)


def test_zero_probability_outcomes_dropped_safely():
    dist = [[0.0, 999.0], [1.0, 15.0]]
    f = compute_gamble_features(dist, "B")
    assert f["B_n_outcomes"] == 1.0
    assert math.isclose(f["B_ev"], 15.0, abs_tol=1e-9)
    assert f["B_is_deterministic"] == 1.0


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        consolidate_distribution([[0.6, 10.0], [0.6, 20.0]])  # sums to 1.2
    with pytest.raises(ValueError):
        consolidate_distribution([[-0.1, 10.0], [1.1, 20.0]])  # negative probability
    with pytest.raises(ValueError):
        consolidate_distribution([])  # empty


def test_first_order_stochastic_dominance():
    # B strictly FOSD A
    dist_a = [[0.5, 0.0], [0.5, 10.0]]
    dist_b = [[0.5, 5.0], [0.5, 15.0]]
    pair = compute_pair_features(dist_a, dist_b)
    assert pair["b_fosd_a"] == 1.0
    assert pair["a_fosd_b"] == 0.0
