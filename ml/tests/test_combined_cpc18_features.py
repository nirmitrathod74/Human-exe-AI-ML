"""Deterministic tests for combined CPC18 feature modes & cold-start distinction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from src.features.cpc18_combined import build_cpc18_combined_features
from src.features.cpc18_temporal import FORBIDDEN_CURRENT_TRIAL_COLS, IDENTIFIER_COLS


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 07 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def _synthetic_df() -> pd.DataFrame:
    rows = [
        # Subj 1, Game 1: cold start (trial 1 no FB, trial 2 FB=1 payoff=0.0!)
        (
            1,
            10,
            "ByProb",
            1,
            1,
            1,
            0,
            0,
            100.0,
            -50.0,
            "L",
            110.0,
            100.0,
            -50.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        (
            1,
            10,
            "ByProb",
            1,
            2,
            2,
            1,
            0,
            0.0,
            0.0,
            "L",
            115.0,
            0.0,
            0.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        (
            1,
            10,
            "ByProb",
            1,
            3,
            2,
            1,
            1,
            12.0,
            -1.0,
            "R",
            120.0,
            -1.0,
            12.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        # Subj 2, Game 1: completely isolated participant
        (
            2,
            10,
            "ByProb",
            1,
            1,
            1,
            0,
            1,
            -20.0,
            5.0,
            "R",
            130.0,
            5.0,
            -20.0,
            1,
            83.0,
            0.5,
            -33.0,
            "Symm",
            7,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            1,
            0,
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "SubjID",
            "GameID",
            "Condition",
            "Order",
            "Trial",
            "block",
            "Feedback",
            "B",
            "Payoff",
            "Forgone",
            "Button",
            "RT",
            "Apay",
            "Bpay",
            "Set",
            "Ha",
            "pHa",
            "La",
            "LotShapeA",
            "LotNumA",
            "Hb",
            "pHb",
            "Lb",
            "LotShapeB",
            "LotNumB",
            "Amb",
            "Corr",
        ],
    )


def test_feature_modes_exact_dimensions_and_no_leakage() -> None:
    df = _synthetic_df()
    r_ctx = build_cpc18_combined_features(df, mode="CONTEXT_ONLY")
    r_hist = build_cpc18_combined_features(df, mode="HISTORY_ONLY")
    r_both = build_cpc18_combined_features(df, mode="CONTEXT_PLUS_HISTORY")

    assert len(r_ctx.feature_columns) == 41
    assert len(r_hist.feature_columns) == 52
    assert len(r_both.feature_columns) == 93
    assert len(set(r_both.feature_columns)) == 93

    for res in (r_ctx, r_hist, r_both):
        cols = set(res.features.columns)
        assert not (cols & set(FORBIDDEN_CURRENT_TRIAL_COLS))
        assert not (cols & set(IDENTIFIER_COLS))


def test_cold_start_distinguishes_no_history_from_observed_zero() -> None:
    df = _synthetic_df()
    res = build_cpc18_combined_features(df, mode="CONTEXT_PLUS_HISTORY")
    f = res.features

    # Row 0 (Subj 1, Trial 1): zero prior observations
    assert f.loc[0, "has_prior_game_obs"] == 0.0
    assert f.loc[0, "has_prior_subj_obs"] == 0.0
    assert f.loc[0, "has_prior_game_feedback"] == 0.0
    assert np.isnan(f.loc[0, "hist_displayed_payoff_mean_game"])

    # Row 1 (Subj 1, Trial 2): has prior choice (0.0!) but NO visible feedback yet (Trial 1 had FB=0)
    assert f.loc[1, "has_prior_game_obs"] == 1.0
    assert f.loc[1, "prev_choice_b_game"] == 0.0
    assert f.loc[1, "has_prior_game_feedback"] == 0.0
    assert np.isnan(f.loc[1, "hist_displayed_payoff_mean_game"])

    # Row 2 (Subj 1, Trial 3): Trial 2 had FB=1 and observed payoff == 0.0 (DISTINCT from NaN!)
    assert f.loc[2, "has_prior_game_feedback"] == 1.0
    assert f.loc[2, "prev_displayed_payoff_game"] == 0.0
    assert f.loc[2, "hist_displayed_payoff_mean_game"] == 0.0

    # Row 3 (Subj 2, Trial 1): complete isolation + Amb=1 masking preserved
    assert f.loc[3, "has_prior_subj_obs"] == 0.0
    assert f.loc[3, "b_probs_hidden"] == 1.0
    assert np.isnan(f.loc[3, "b_ev"])
    assert np.isnan(f.loc[3, "ev_diff"])
