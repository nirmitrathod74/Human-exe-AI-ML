"""Additional strictly shifted behavioural-adaptation features for CPC18 (Issue 08).

All features are computed EXCLUSIVELY from strictly previous participant-visible
information (`t' < t`), preserving:
    - Condition-aware chronology (`ByProb` vs `ByFB`).
    - Participant & game boundaries.
    - Hidden-feedback masking (`Feedback == 0` outcomes never revealed).
    - Ambiguity masking (`Amb == 1` risk direction never revealed).
    - Zero assumption that Gamble B is riskier (risk direction computed from `a_std` vs `b_std`).

Keeps the original 93-feature `CONTEXT_PLUS_HISTORY` configuration untouched for clean ablation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_cpc18_extended_features(
    ordered: pd.DataFrame,
    context_df: pd.DataFrame,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> pd.DataFrame:
    """Compute strictly shifted behavioural extras aligned row-for-row with `ordered`."""
    n = len(ordered)
    subj = ordered["SubjID"]
    subj_game = [ordered["SubjID"], ordered["GameID"]]

    b = ordered["B"].astype(np.float64)
    fb = ordered["Feedback"].astype(np.float64)
    payoff_vis = ordered["Payoff"].astype(np.float64).where(fb == 1.0, np.nan)
    forgone_vis = ordered["Forgone"].astype(np.float64).where(fb == 1.0, np.nan)
    rew_diff_vis = payoff_vis - forgone_vis

    # Within-subject shifted choice & outcome series
    grp_s = ordered.groupby("SubjID", sort=False)
    prev_b_s = grp_s["B"].shift(1).astype(np.float64)
    prev_b2_s = grp_s["B"].shift(2).astype(np.float64)
    prev_fb_s = grp_s["Feedback"].shift(1).astype(np.float64)
    prev_pay_s = payoff_vis.groupby(subj, sort=False).shift(1)
    prev_pay2_s = payoff_vis.groupby(subj, sort=False).shift(2)
    prev_rd_s = rew_diff_vis.groupby(subj, sort=False).shift(1)

    # Prior step (t-1 vs t-2) win-stay & lose-shift evaluated strictly on outcomes seen BEFORE t-1!
    # At trial t: outcome of trial t-2 (if FB=1) was visible before choosing on trial t-1.
    # Win-stay(t-1) = 1 if (pay_{t-2} > 0 and b_{t-1} == b_{t-2}), 0 if switched after win, NaN otherwise.
    same_prev = (prev_b_s == prev_b2_s).astype(np.float64)
    valid_pair_s = prev_b_s.notna() & prev_b2_s.notna()
    win_stay_prev_s = np.where(valid_pair_s & (prev_pay2_s > 0.0), same_prev, np.nan)
    lose_shift_prev_s = np.where(
        valid_pair_s & (prev_pay2_s < 0.0), 1.0 - same_prev, np.nan
    )

    # Smoothed historical B rate (Beta(alpha, beta) prior)
    prior_cnt_s = grp_s.cumcount().to_numpy(dtype=np.float64)
    cum_b_s = (
        prev_b_s.fillna(0.0)
        .groupby(subj, sort=False)
        .cumsum()
        .to_numpy(dtype=np.float64)
    )
    smoothed_b_s = (cum_b_s + alpha) / (prior_cnt_s + alpha + beta)

    # Within-game smoothed B rate
    grp_g = ordered.groupby(subj_game, sort=False)
    prior_cnt_g = grp_g.cumcount().to_numpy(dtype=np.float64)
    prev_b_g = grp_g["B"].shift(1).astype(np.float64)
    cum_b_g = (
        prev_b_g.fillna(0.0)
        .groupby(subj_game, sort=False)
        .cumsum()
        .to_numpy(dtype=np.float64)
    )
    smoothed_b_g = (cum_b_g + alpha) / (prior_cnt_g + alpha + beta)

    # Risk-seeking direction from observable a_std vs b_std (NaN when Amb == 1 or equal std!)
    amb = context_df["amb"].to_numpy(dtype=np.float64)
    a_std = context_df["a_std"].to_numpy(dtype=np.float64)
    b_std = context_df["b_std"].to_numpy(dtype=np.float64)
    b_is_riskier = np.where(
        (amb == 0.0)
        & np.isfinite(a_std)
        & np.isfinite(b_std)
        & (np.abs(b_std - a_std) > 1e-9),
        (b_std > a_std).astype(np.float64),
        np.nan,
    )
    chose_riskier_cur = np.where(
        np.isnan(b_is_riskier),
        np.nan,
        np.where(b_is_riskier == 1.0, b.to_numpy(), 1.0 - b.to_numpy()),
    )
    prev_chose_riskier_s = (
        pd.Series(chose_riskier_cur, index=ordered.index)
        .groupby(subj, sort=False)
        .shift(1)
    )

    # Certainty preference (only when exactly one option is known-certain and Amb == 0)
    a_cert = context_df["a_is_certain"].to_numpy(dtype=np.float64)
    b_cert = context_df["b_is_certain"].to_numpy(dtype=np.float64)
    one_cert = (amb == 0.0) & ((a_cert == 1.0) ^ (b_cert == 1.0))
    chose_cert_cur = np.where(
        one_cert,
        np.where(b_cert == 1.0, b.to_numpy(), 1.0 - b.to_numpy()),
        np.nan,
    )
    prev_chose_cert_s = (
        pd.Series(chose_cert_cur, index=ordered.index)
        .groupby(subj, sort=False)
        .shift(1)
    )

    # Feedback-conditioned historical B rate
    b_on_fb1 = (
        pd.Series(
            np.where(fb.to_numpy() == 1.0, b.to_numpy(), np.nan), index=ordered.index
        )
        .groupby(subj, sort=False)
        .shift(1)
    )
    b_on_fb0 = (
        pd.Series(
            np.where(fb.to_numpy() == 0.0, b.to_numpy(), np.nan), index=ordered.index
        )
        .groupby(subj, sort=False)
        .shift(1)
    )

    # Lagged reward sensitivity indicator (did reward_diff > 0 at t-1 match choice at t-1)
    prev_rd_pos = np.where(
        prev_rd_s.notna(), (prev_rd_s > 0.0).astype(np.float64), np.nan
    )

    # Assemble helper DataFrame for fast expanding/rolling
    aux = pd.DataFrame(
        {
            "SubjID": subj.to_numpy(),
            "ws": win_stay_prev_s,
            "ls": lose_shift_prev_s,
            "rd": prev_rd_s.to_numpy(dtype=np.float64),
            "rk": prev_chose_riskier_s.to_numpy(dtype=np.float64),
            "ct": prev_chose_cert_s.to_numpy(dtype=np.float64),
            "b1": b_on_fb1.to_numpy(dtype=np.float64),
            "b0": b_on_fb0.to_numpy(dtype=np.float64),
            "pay_prev": prev_pay_s.to_numpy(dtype=np.float64),
        }
    )
    ga = aux.groupby("SubjID", sort=False)

    def _exp_mean(col: str) -> np.ndarray:
        return (
            ga[col]
            .expanding(min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(aux.index)
            .to_numpy(dtype=np.float32)
        )

    def _roll_mean(col: str, w: int) -> np.ndarray:
        return (
            ga[col]
            .rolling(window=w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .reindex(aux.index)
            .to_numpy(dtype=np.float32)
        )

    out = pd.DataFrame(
        {
            "smoothed_choice_b_rate_game": smoothed_b_g.astype(np.float32),
            "smoothed_choice_b_rate_subj": smoothed_b_s.astype(np.float32),
            "prev_win_stay_subj": win_stay_prev_s.astype(np.float32),
            "prev_lose_shift_subj": lose_shift_prev_s.astype(np.float32),
            "hist_win_stay_rate_subj": _exp_mean("ws"),
            "hist_lose_shift_rate_subj": _exp_mean("ls"),
            "roll10_win_stay_rate_subj": _roll_mean("ws", 10),
            "roll10_lose_shift_rate_subj": _roll_mean("ls", 10),
            "prev_displayed_reward_diff_subj": prev_rd_s.to_numpy(dtype=np.float32),
            "prev_displayed_reward_diff_pos_subj": prev_rd_pos.astype(np.float32),
            "hist_displayed_reward_diff_mean_subj": _exp_mean("rd"),
            "prev_chose_riskier_subj": prev_chose_riskier_s.to_numpy(dtype=np.float32),
            "hist_risk_choice_rate_subj": _exp_mean("rk"),
            "hist_certainty_pref_rate_subj": _exp_mean("ct"),
            "hist_choice_b_rate_fb1_subj": _exp_mean("b1"),
            "hist_choice_b_rate_fb0_subj": _exp_mean("b0"),
            "prev_fb_x_prev_pay_subj": (
                prev_fb_s.to_numpy(dtype=np.float64)
                * np.nan_to_num(aux["pay_prev"].to_numpy(), nan=0.0)
            ).astype(np.float32),
        }
    )
    assert len(out) == n
    return out
