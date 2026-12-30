"""Deterministic tests for CPC18 participant-visible context features (Issue 07)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    PROBABILITY_MASKED_B_COLS,
    PROBABILITY_MASKED_PAIR_COLS,
    CPC18ContextError,
    build_cpc18_context_features,
    build_cpc18_gamble_distribution,
    compute_cpc18_context_row,
)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 07 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_cpc18_lottery_distributions_match_official_shapes() -> None:
    # Verified empirically against real CPC18 draws: Symm Game 173 (Ha=83, pHa=0.5, La=-33, LotNumA=7)
    xa, pa = build_cpc18_gamble_distribution(83.0, 0.5, -33.0, "Symm", 7)
    assert list(xa) == [-33.0, 80.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0]
    assert math.isclose(float(pa.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(
        float(np.sum(pa * xa)), 0.5 * 83.0 + 0.5 * (-33.0), abs_tol=1e-12
    )

    # R-skew Game 161 (Ha=0, pHa=0.9, La=-4, LotNumA=5) -> support {-4, -2, 2, 10, 26}, lottery mean = 0
    xr, pr = build_cpc18_gamble_distribution(0.0, 0.9, -4.0, "R-skew", 5)
    assert list(xr) == [-4.0, -2.0, 2.0, 10.0, 26.0]
    assert math.isclose(float(np.sum(pr * xr)), 0.9 * 0.0 + 0.1 * (-4.0), abs_tol=1e-12)

    # L-skew Game 180 (Ha=50, pHa=0.6, La=-8, LotNumA=6) -> support {-8, -7, 25, 41, 49, 53, 55}
    xl, pl = build_cpc18_gamble_distribution(50.0, 0.6, -8.0, "L-skew", 6)
    assert list(xl) == [-8.0, -7.0, 25.0, 41.0, 49.0, 53.0, 55.0]
    assert math.isclose(
        float(np.sum(pl * xl)), 0.6 * 50.0 + 0.4 * (-8.0), abs_tol=1e-12
    )


def test_context_moments_multi_outcome_a_and_dominance() -> None:
    # Option A is certain 10; Option B is 50/50 (-10, +30) -> EV_A=10, EV_B=10, A SOSD B
    row = {
        "Ha": 10.0,
        "pHa": 1.0,
        "La": 10.0,
        "LotShapeA": "-",
        "LotNumA": 1,
        "Hb": 30.0,
        "pHb": 0.5,
        "Lb": -10.0,
        "LotShapeB": "-",
        "LotNumB": 1,
        "Amb": 0,
        "Corr": 0,
        "Feedback": 1,
        "block": 2,
    }
    ctx = compute_cpc18_context_row(row)
    assert list(ctx.keys()) == list(CPC18_CONTEXT_FEATURE_COLUMNS)
    assert math.isclose(ctx["a_ev"], 10.0, abs_tol=1e-12)
    assert math.isclose(ctx["b_ev"], 10.0, abs_tol=1e-12)
    assert math.isclose(ctx["a_std"], 0.0, abs_tol=1e-12)
    assert math.isclose(ctx["b_std"], 20.0, abs_tol=1e-12)
    assert math.isclose(ctx["b_p_loss"], 0.5, abs_tol=1e-12)
    assert math.isclose(ctx["b_p_gain"], 0.5, abs_tol=1e-12)
    assert math.isclose(ctx["b_entropy"], math.log(2.0), abs_tol=1e-12)
    assert ctx["a_is_certain"] == 1.0
    assert ctx["a_guaranteed_reward"] == 10.0
    assert ctx["b_is_certain"] == 0.0
    assert np.isnan(ctx["b_guaranteed_reward"])
    assert ctx["a_sosd_b"] == 1.0
    assert ctx["b_sosd_a"] == 0.0
    assert ctx["b_probs_hidden"] == 0.0

    # Option A with LotNumA > 1 MUST NOT assume 2 outcomes
    row_multi_a = dict(row, Ha=83.0, pHa=0.5, La=-33.0, LotShapeA="Symm", LotNumA=7)
    ctx_multi = compute_cpc18_context_row(row_multi_a)
    assert ctx_multi["a_n_outcomes"] == 8.0


def test_ambiguous_option_b_masks_all_hidden_probability_features() -> None:
    df = pd.DataFrame(
        [
            {
                "Ha": 5.0,
                "pHa": 1.0,
                "La": 5.0,
                "LotShapeA": "-",
                "LotNumA": 1,
                "Hb": 20.0,
                "pHb": 0.9,
                "Lb": -5.0,
                "LotShapeB": "-",
                "LotNumB": 1,
                "Amb": 1,
                "Corr": 0,
                "Feedback": 0,
                "block": 1,
            }
        ]
    )
    res = build_cpc18_context_features(df)
    assert len(res.columns) == 41
    assert res.loc[0, "amb"] == 1.0
    assert res.loc[0, "b_probs_hidden"] == 1.0
    # Visible outcome support preserved
    assert res.loc[0, "b_payoff_min"] == -5.0
    assert res.loc[0, "b_payoff_max"] == 20.0
    assert res.loc[0, "b_payoff_range"] == 25.0
    # ALL probability-dependent Option B and pairwise features MUST be NaN
    for col in (*PROBABILITY_MASKED_B_COLS, *PROBABILITY_MASKED_PAIR_COLS):
        assert np.isnan(res.loc[0, col]), (
            f"Hidden probability feature leaked: {col}={res.loc[0, col]}"
        )


def test_invalid_lot_shape_rejected() -> None:
    with pytest.raises(CPC18ContextError, match="Unknown CPC18 LotShape"):
        build_cpc18_gamble_distribution(10.0, 0.5, 0.0, "InvalidShape", 3)
