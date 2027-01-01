"""Observable behavioural-economics, regret, and Cumulative Prospect Theory features (Phase 01.4.9).

Strictly pure NumPy/Pandas, deterministic, non-training, and separate from existing
CPC18 V1/V2 schemas (`cpc18_context.py`, `cpc18_temporal.py`, `cpc18_behavioral.py`).

Design & mathematical guarantees:
    1. Respects ambiguity (`Amb == 1`): ALL Option B probability-dependent features and
       ALL pairwise probability-dependent features (including `cpt_diff`, `expected_downside`,
       `prob_b_gt_a`, etc.) are strictly masked to `NaN` when `Amb == 1`. Support-only
       features (`worst_case_diff`, `max_gain_diff`, `max_regret_*`, `minimax_regret_diff`)
       remain visible because participants observe payoff bounds even under ambiguity.
    2. Exact Cumulative Prospect Theory (CPT) with rank-dependent cumulative decision
       weights using Prelec (1998) weighting:
           w(p) = exp(-(-ln(p))^gamma),  with exact limits w(0) = 0, w(1) = 1
       Gains (x >= 0) sorted descending:  pi+_i = w(P(X >= x_i)) - w(P(X > x_i))
       Losses (x < 0) sorted ascending:   pi-_i = w(P(X <= x_i)) - w(P(X < x_i))
       Value function:
           v(x) = x^alpha              if x >= 0
           v(x) = -lambda * (-x)^beta  if x < 0
       Never independently normalizes transformed probabilities.
    3. `prob_b_gt_a` (exact discrete convolution) is computed ONLY when `Amb == 0` AND
       `Corr == 0` (statistical independence). Masked to `NaN` when `Amb == 1` or `Corr != 0`.
    4. Default Tversky & Kahneman (1992) / Prelec parameters are fixed literature priors
       (not fitted on evaluation data). Callers may supply inner-CV-selected parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.cpc18_context import build_cpc18_gamble_distribution

BEH_ECON_SCHEMA_VERSION = "cpc18_beh_econ_v1.0.0"
EPS = 1e-8


@dataclass(frozen=True)
class CPTParams:
    """Cumulative Prospect Theory + Prelec weighting parameters."""

    alpha: float = 0.88
    beta: float = 0.88
    loss_aversion: float = 2.25
    prelec_gamma: float = 0.65


OBS_SUPPORT_COLS: tuple[str, ...] = (
    "worst_case_diff",
    "max_gain_diff",
    "max_regret_a",
    "max_regret_b",
    "minimax_regret_diff",
    "regret_asymmetry",
)

OBS_MOMENT_COLS: tuple[str, ...] = (
    "a_expected_downside",
    "a_expected_upside",
    "a_p_zero",
    "a_reward_risk_ratio",
    "b_expected_downside",
    "b_expected_upside",
    "b_p_zero",
    "b_reward_risk_ratio",
    "downside_diff",
    "upside_diff",
    "p_zero_diff",
    "reward_risk_ratio_diff",
    "upside_downside_balance_diff",
    "loss_aversion_ev_interaction",
)

CPT_COLS: tuple[str, ...] = (
    "a_cpt_value",
    "b_cpt_value",
    "cpt_diff",
    "a_cpt_gain_branch",
    "a_cpt_loss_branch",
    "b_cpt_gain_branch",
    "b_cpt_loss_branch",
    "cpt_gain_diff",
    "cpt_loss_diff",
)

INDEP_PROB_COLS: tuple[str, ...] = (
    "prob_b_gt_a",
    "prob_b_eq_a",
    "prob_b_lt_a",
)

ALL_BEH_ECON_COLS: tuple[str, ...] = (
    *OBS_SUPPORT_COLS,
    *OBS_MOMENT_COLS,
    *CPT_COLS,
    *INDEP_PROB_COLS,
)


def prelec_weight(p: float, gamma: float) -> float:
    """Prelec (1998) probability weighting w(p) = exp(-(-ln(p))^gamma) with exact 0/1 limits."""
    pv = float(p)
    if pv <= 0.0:
        return 0.0
    if pv >= 1.0:
        return 1.0
    if gamma <= 0.0:
        raise ValueError(f"prelec_gamma must be > 0, got {gamma}")
    return float(math.exp(-((-math.log(pv)) ** gamma)))


def cpt_value_function(
    x: float,
    *,
    alpha: float,
    beta: float,
    loss_aversion: float,
) -> float:
    """Tversky & Kahneman (1992) asymmetric S-shaped value function."""
    xv = float(x)
    if xv == 0.0:
        return 0.0
    if xv > 0.0:
        return float(xv**alpha)
    return float(-loss_aversion * ((-xv) ** beta))


def compute_cpt_utility(
    outcomes: np.ndarray,
    probs: np.ndarray,
    params: CPTParams = CPTParams(),
) -> tuple[float, float, float]:
    """Exact rank-dependent CPT utility returning `(total, gain_branch, loss_branch)`.

    Uses cumulative decumulative weights on gains and cumulative weights on losses —
    never normalizes independently transformed probabilities.
    """
    xs = np.asarray(outcomes, dtype=np.float64)
    ps = np.asarray(probs, dtype=np.float64)
    if xs.size == 0 or xs.size != ps.size:
        raise ValueError("outcomes and probs must be non-empty arrays of equal length")

    # Gains branch (x >= 0), sorted descending
    g_mask = xs >= 0.0
    gain_total = 0.0
    if bool(g_mask.any()):
        g_order = np.argsort(-xs[g_mask])
        g_x = xs[g_mask][g_order]
        g_p = ps[g_mask][g_order]
        cum_ge = np.cumsum(g_p)
        cum_gt = cum_ge - g_p
        for xi, p_ge, p_gt in zip(g_x, cum_ge, cum_gt, strict=True):
            pi_plus = prelec_weight(float(p_ge), params.prelec_gamma) - prelec_weight(
                float(p_gt), params.prelec_gamma
            )
            gain_total += pi_plus * cpt_value_function(
                float(xi),
                alpha=params.alpha,
                beta=params.beta,
                loss_aversion=params.loss_aversion,
            )

    # Losses branch (x < 0), sorted ascending
    l_mask = xs < 0.0
    loss_total = 0.0
    if bool(l_mask.any()):
        l_order = np.argsort(xs[l_mask])
        l_x = xs[l_mask][l_order]
        l_p = ps[l_mask][l_order]
        cum_le = np.cumsum(l_p)
        cum_lt = cum_le - l_p
        for xi, p_le, p_lt in zip(l_x, cum_le, cum_lt, strict=True):
            pi_minus = prelec_weight(float(p_le), params.prelec_gamma) - prelec_weight(
                float(p_lt), params.prelec_gamma
            )
            loss_total += pi_minus * cpt_value_function(
                float(xi),
                alpha=params.alpha,
                beta=params.beta,
                loss_aversion=params.loss_aversion,
            )

    return float(gain_total + loss_total), float(gain_total), float(loss_total)


def _gamble_beh_stats(
    xs: np.ndarray,
    ps: np.ndarray,
    params: CPTParams,
) -> dict[str, float]:
    ev = float(np.sum(ps * xs))
    var = float(np.sum(ps * ((xs - ev) ** 2)))
    std = math.sqrt(max(0.0, var))
    downside = float(np.sum(ps * np.maximum(-xs, 0.0)))
    upside = float(np.sum(ps * np.maximum(xs, 0.0)))
    p_zero = float(np.sum(ps[np.abs(xs) <= 1e-9]))
    p_loss = float(np.sum(ps[xs < -1e-9]))
    rrr = ev / (std + 1.0)  # Bounded denominator handles deterministic std=0 smoothly
    cpt_val, cpt_g, cpt_l = compute_cpt_utility(xs, ps, params)
    return {
        "ev": ev,
        "std": std,
        "downside": downside,
        "upside": upside,
        "p_zero": p_zero,
        "p_loss": p_loss,
        "rrr": rrr,
        "cpt": cpt_val,
        "cpt_g": cpt_g,
        "cpt_l": cpt_l,
    }


def _independent_compare_probs(
    xs_a: np.ndarray,
    ps_a: np.ndarray,
    xs_b: np.ndarray,
    ps_b: np.ndarray,
) -> tuple[float, float, float]:
    """Exact P(B > A), P(B == A), P(B < A) under statistical independence (Corr == 0)."""
    diff = xs_b[:, None] - xs_a[None, :]
    mass = ps_b[:, None] * ps_a[None, :]
    p_gt = float(mass[diff > 1e-9].sum())
    p_eq = float(mass[np.abs(diff) <= 1e-9].sum())
    p_lt = float(mass[diff < -1e-9].sum())
    return p_gt, p_eq, p_lt


def build_cpc18_beh_econ_features(
    df: pd.DataFrame,
    *,
    params: CPTParams = CPTParams(),
) -> pd.DataFrame:
    """Compute Phase 01.4.9 behavioural-economics features vectorized over unique game defs.

    Never accesses target `B`, outcomes (`Payoff`, `Forgone`), or participant identifiers.
    """
    required = (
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
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing CPC18 columns for beh-econ features: {missing}")

    if df.empty:
        return pd.DataFrame(columns=list(ALL_BEH_ECON_COLS), index=df.index)

    def_df = df[list(required)].copy()
    uniq_defs = def_df.drop_duplicates().reset_index(drop=True)
    # Build lookup map from exact tuple -> row features
    records: list[dict[str, float]] = []
    for row in uniq_defs.itertuples(index=False):
        xs_a, ps_a = build_cpc18_gamble_distribution(
            row.Ha, row.pHa, row.La, row.LotShapeA, row.LotNumA
        )
        xs_b, ps_b = build_cpc18_gamble_distribution(
            row.Hb, row.pHb, row.Lb, row.LotShapeB, row.LotNumB
        )
        amb = int(row.Amb) == 1
        corr = float(row.Corr)

        a_min, a_max = float(xs_a.min()), float(xs_a.max())
        b_min, b_max = float(xs_b.min()), float(xs_b.max())
        max_reg_a = max(0.0, b_max - a_min)
        max_reg_b = max(0.0, a_max - b_min)
        reg_denom = max_reg_a + max_reg_b + EPS

        sa = _gamble_beh_stats(xs_a, ps_a, params)
        rec: dict[str, float] = {
            "worst_case_diff": b_min - a_min,
            "max_gain_diff": b_max - a_max,
            "max_regret_a": max_reg_a,
            "max_regret_b": max_reg_b,
            "minimax_regret_diff": max_reg_b - max_reg_a,
            "regret_asymmetry": (max_reg_a - max_reg_b) / reg_denom,
            "a_expected_downside": sa["downside"],
            "a_expected_upside": sa["upside"],
            "a_p_zero": sa["p_zero"],
            "a_reward_risk_ratio": sa["rrr"],
            "a_cpt_value": sa["cpt"],
            "a_cpt_gain_branch": sa["cpt_g"],
            "a_cpt_loss_branch": sa["cpt_l"],
        }

        if amb:
            # Strict ambiguity masking: hidden Option B probabilities never enter features
            for col in (
                "b_expected_downside",
                "b_expected_upside",
                "b_p_zero",
                "b_reward_risk_ratio",
                "downside_diff",
                "upside_diff",
                "p_zero_diff",
                "reward_risk_ratio_diff",
                "upside_downside_balance_diff",
                "loss_aversion_ev_interaction",
                "b_cpt_value",
                "cpt_diff",
                "b_cpt_gain_branch",
                "b_cpt_loss_branch",
                "cpt_gain_diff",
                "cpt_loss_diff",
                "prob_b_gt_a",
                "prob_b_eq_a",
                "prob_b_lt_a",
            ):
                rec[col] = math.nan
        else:
            sb = _gamble_beh_stats(xs_b, ps_b, params)
            bal_a = sa["upside"] - params.loss_aversion * sa["downside"]
            bal_b = sb["upside"] - params.loss_aversion * sb["downside"]
            rec.update(
                {
                    "b_expected_downside": sb["downside"],
                    "b_expected_upside": sb["upside"],
                    "b_p_zero": sb["p_zero"],
                    "b_reward_risk_ratio": sb["rrr"],
                    "downside_diff": sb["downside"] - sa["downside"],
                    "upside_diff": sb["upside"] - sa["upside"],
                    "p_zero_diff": sb["p_zero"] - sa["p_zero"],
                    "reward_risk_ratio_diff": sb["rrr"] - sa["rrr"],
                    "upside_downside_balance_diff": bal_b - bal_a,
                    "loss_aversion_ev_interaction": (sb["ev"] - sa["ev"])
                    * (sa["p_loss"] - sb["p_loss"]),
                    "b_cpt_value": sb["cpt"],
                    "cpt_diff": sb["cpt"] - sa["cpt"],
                    "b_cpt_gain_branch": sb["cpt_g"],
                    "b_cpt_loss_branch": sb["cpt_l"],
                    "cpt_gain_diff": sb["cpt_g"] - sa["cpt_g"],
                    "cpt_loss_diff": sb["cpt_l"] - sa["cpt_l"],
                }
            )
            if abs(corr) <= 1e-9:
                p_gt, p_eq, p_lt = _independent_compare_probs(xs_a, ps_a, xs_b, ps_b)
                rec["prob_b_gt_a"] = p_gt
                rec["prob_b_eq_a"] = p_eq
                rec["prob_b_lt_a"] = p_lt
            else:
                rec["prob_b_gt_a"] = math.nan
                rec["prob_b_eq_a"] = math.nan
                rec["prob_b_lt_a"] = math.nan
        records.append(rec)

    feat_lookup = pd.concat(
        [uniq_defs, pd.DataFrame(records)[list(ALL_BEH_ECON_COLS)]], axis=1
    )
    merged = def_df.merge(feat_lookup, on=list(required), how="left", sort=False)
    out = merged[list(ALL_BEH_ECON_COLS)].copy()
    out.index = df.index
    return out
