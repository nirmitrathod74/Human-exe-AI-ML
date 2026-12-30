"""Deterministic tests for CPC18 temporal feature pipeline (synthetic fixtures only, zero training)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from src.features.cpc18_temporal import (
    FORBIDDEN_CURRENT_TRIAL_COLS,
    HISTORY_WINDOWS,
    IDENTIFIER_COLS,
    TemporalPipelineError,
    assign_chronology,
    build_cpc18_temporal_features,
    filter_by_partition,
)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 06.1 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def _make_synthetic_byprob() -> pd.DataFrame:
    """Two participants, 2 games each, crafted choices and payoffs for exact hand checks."""
    rows = [
        # Subj 1, Game 1 (Order=1): trials 1..2 no FB (hidden big payoff 999/-999), trials 3..6 FB
        (1, 10, "ByProb", 1, 1, 1, 0, 1, 999.0, -999.0, "R", 120.0, -999.0, 999.0, 1),
        (1, 10, "ByProb", 1, 2, 1, 0, 0, -888.0, 888.0, "L", 130.0, -888.0, 888.0, 1),
        (1, 10, "ByProb", 1, 3, 2, 1, 1, 10.0, 2.0, "R", 110.0, 2.0, 10.0, 1),
        (1, 10, "ByProb", 1, 4, 2, 1, 0, -5.0, 4.0, "L", 115.0, -5.0, 4.0, 1),
        (1, 10, "ByProb", 1, 5, 2, 1, 0, 20.0, 0.0, "L", 105.0, 20.0, 0.0, 1),
        (1, 10, "ByProb", 1, 6, 2, 1, 1, -15.0, 5.0, "R", 140.0, 5.0, -15.0, 1),
        # Subj 1, Game 2 (Order=2): verify within-game resets while across-game continues
        (1, 20, "ByProb", 2, 1, 1, 0, 0, 777.0, 111.0, "L", 100.0, 777.0, 111.0, 1),
        (1, 20, "ByProb", 2, 2, 2, 1, 1, 8.0, -2.0, "R", 102.0, -2.0, 8.0, 1),
        # Subj 2, Game 1 (Order=1): verify complete reset at participant boundary
        (2, 10, "ByProb", 1, 1, 2, 1, 0, -50.0, 10.0, "L", 200.0, -50.0, 10.0, 1),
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
        ],
    )


def test_no_current_trial_or_identifier_leakage() -> None:
    df = _make_synthetic_byprob()
    res = build_cpc18_temporal_features(df)

    cols = set(res.features.columns)
    for forbidden in FORBIDDEN_CURRENT_TRIAL_COLS:
        assert forbidden not in cols
    for ident in IDENTIFIER_COLS:
        assert ident not in cols
    for w in HISTORY_WINDOWS:
        assert f"roll{w}_choice_b_rate_game" in cols
        assert f"roll{w}_displayed_payoff_mean_game" in cols
        assert f"roll{w}_choice_switch_rate_game" in cols
        assert f"roll{w}_choice_b_rate_subj" in cols


def test_hidden_feedback_excluded_and_exact_hand_calculated_history() -> None:
    df = _make_synthetic_byprob()
    res = build_cpc18_temporal_features(df)
    f = res.features
    a = res.audit_metadata

    # Row 0 (Subj 1, Game 1, Trial 1): zero prior history
    assert a.loc[0, "SubjID"] == 1 and a.loc[0, "Trial"] == 1
    assert f.loc[0, "prior_trial_count_game"] == 0.0
    assert np.isnan(f.loc[0, "prev_choice_b_game"])
    assert np.isnan(f.loc[0, "prev_displayed_payoff_game"])

    # Row 1 (Trial 2): prior choice B=1, but Feedback==0 on Trial 1 so payoff 999 MUST be hidden (NaN)!
    assert f.loc[1, "prev_choice_b_game"] == 1.0
    assert f.loc[1, "prev_feedback_game"] == 0.0
    assert np.isnan(f.loc[1, "prev_displayed_payoff_game"])
    assert np.isnan(f.loc[1, "prev_displayed_forgone_game"])
    assert np.isnan(f.loc[1, "prev_displayed_loss_game"])
    assert np.isnan(f.loc[1, "hist_displayed_payoff_mean_game"])
    assert np.isnan(f.loc[1, "hist_choice_switch_rate_game"])

    # Row 2 (Trial 3): prior choices [1, 0] -> rate=0.5, switch(1->0)=1.0, payoffs still hidden
    assert math.isclose(f.loc[2, "hist_choice_b_rate_game"], 0.5, abs_tol=1e-12)
    assert math.isclose(f.loc[2, "hist_choice_switch_rate_game"], 1.0, abs_tol=1e-12)
    assert np.isnan(f.loc[2, "hist_displayed_payoff_mean_game"])

    # Row 3 (Trial 4): Trial 3 had FB=1, Payoff=10.0, Forgone=2.0, B=1 -> first visible outcome!
    assert math.isclose(f.loc[3, "prev_displayed_payoff_game"], 10.0, abs_tol=1e-12)
    assert math.isclose(f.loc[3, "prev_displayed_forgone_game"], 2.0, abs_tol=1e-12)
    assert math.isclose(f.loc[3, "prev_displayed_loss_game"], 0.0, abs_tol=1e-12)
    assert math.isclose(
        f.loc[3, "hist_displayed_payoff_mean_game"], 10.0, abs_tol=1e-12
    )
    # Prior choices [1, 0, 1] -> mean 2/3, switches [1, 1] -> mean 1.0
    assert math.isclose(f.loc[3, "hist_choice_b_rate_game"], 2.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(f.loc[3, "hist_choice_switch_rate_game"], 1.0, abs_tol=1e-12)

    # Row 5 (Trial 6): prior choices [1, 0, 1, 0, 0]
    # roll3 choice B rate uses trials [3, 4, 5] = [1, 0, 0] -> 1/3
    assert math.isclose(f.loc[5, "roll3_choice_b_rate_game"], 1.0 / 3.0, abs_tol=1e-12)
    # roll5 choice B rate uses [1, 0, 1, 0, 0] -> 2/5
    assert math.isclose(f.loc[5, "roll5_choice_b_rate_game"], 2.0 / 5.0, abs_tol=1e-12)
    # Displayed payoffs before Trial 6 are [10, -5, 20] -> mean = 25/3
    assert math.isclose(
        f.loc[5, "hist_displayed_payoff_mean_game"], 25.0 / 3.0, abs_tol=1e-12
    )
    assert math.isclose(f.loc[5, "prev_displayed_payoff_game"], 20.0, abs_tol=1e-12)

    # Row 6 (Subj 1, Game 2, Trial 1): within-game resets, across-game retains Game 1 history!
    assert a.loc[6, "GameID"] == 20 and a.loc[6, "Trial"] == 1
    assert f.loc[6, "prior_trial_count_game"] == 0.0
    assert np.isnan(f.loc[6, "prev_choice_b_game"])
    assert f.loc[6, "prior_trial_count_subj"] == 6.0
    assert f.loc[6, "prev_choice_b_subj"] == 1.0
    assert math.isclose(f.loc[6, "prev_displayed_payoff_subj"], -15.0, abs_tol=1e-12)
    assert math.isclose(f.loc[6, "prev_displayed_loss_subj"], 1.0, abs_tol=1e-12)

    # Row 8 (Subj 2, Game 1, Trial 1): BOTH within-game AND across-game reset at participant boundary!
    assert a.loc[8, "SubjID"] == 2
    assert f.loc[8, "prior_trial_count_game"] == 0.0
    assert f.loc[8, "prior_trial_count_subj"] == 0.0
    assert np.isnan(f.loc[8, "prev_choice_b_subj"])
    assert np.isnan(f.loc[8, "prev_displayed_payoff_subj"])


def test_current_choice_mutation_never_changes_current_features() -> None:
    df_a = _make_synthetic_byprob()
    df_b = df_a.copy()
    # Flip current choice & payoffs on the final trial of Subj 1 Game 1 (row index 5)
    df_b.loc[5, "B"] = 0
    df_b.loc[5, "Payoff"] = 99999.0
    df_b.loc[5, "Forgone"] = -99999.0

    fa = build_cpc18_temporal_features(df_a).features
    fb = build_cpc18_temporal_features(df_b).features
    # Row 5 (and all earlier rows 0..4) must be bit-for-bit identical!
    pd.testing.assert_frame_equal(fa.iloc[:6], fb.iloc[:6], check_exact=True)


def test_byfb_chronology_places_all_nofb_before_all_fb() -> None:
    rows = [
        # Game 1 (Order=1) FB=1 Trial=6 listed FIRST in scrambled input
        (99, 1, "ByFB", 1, 6, 2, 1, 1, 50.0, 0.0),
        (99, 1, "ByFB", 1, 1, 1, 0, 0, 10.0, 0.0),
        (99, 2, "ByFB", 2, 1, 1, 0, 1, 20.0, 0.0),
        (99, 2, "ByFB", 2, 6, 2, 1, 0, -5.0, 0.0),
    ]
    df = pd.DataFrame(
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
        ],
    )
    ordered = assign_chronology(df)
    assert ordered["Feedback"].tolist() == [0, 0, 1, 1]
    assert ordered["Order"].tolist() == [1, 2, 1, 2]
    assert ordered["chrono_step"].tolist() == [1, 2, 3, 4]

    res = build_cpc18_temporal_features(df)
    # At chrono_step=2 (Game 2, Trial 1, FB=0), Game 1's FB=1 trial (payoff 50) MUST NOT have happened yet!
    assert np.isnan(res.features.loc[1, "prev_displayed_payoff_subj"])
    assert res.features.loc[1, "prev_choice_b_subj"] == 0.0
    # At chrono_step=4 (Game 2, Trial 6, FB=1), prior trial is Game 1 Trial 6 (FB=1, payoff 50)!
    assert math.isclose(
        res.features.loc[3, "prev_displayed_payoff_subj"], 50.0, abs_tol=1e-12
    )


def test_duplicate_chronology_and_partition_filter() -> None:
    df = _make_synthetic_byprob()
    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(TemporalPipelineError, match="duplicate chronology"):
        assign_chronology(dup_df)

    manifest = pd.DataFrame({"SubjID": [1, 2], "partition": ["train", "test"]})
    tr_only = filter_by_partition(
        df, "train", manifest_df=manifest, enforce_official_counts=False
    )
    assert set(tr_only["SubjID"].unique()) == {1}

    bad_manifest = pd.DataFrame({"SubjID": [1, 1], "partition": ["train", "test"]})
    with pytest.raises(TemporalPipelineError, match="Duplicate SubjID"):
        filter_by_partition(
            df, "train", manifest_df=bad_manifest, enforce_official_counts=False
        )
