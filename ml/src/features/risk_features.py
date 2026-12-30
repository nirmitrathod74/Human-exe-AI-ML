"""Mathematically rigorous distribution and comparison features for risky choices."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

ZERO_TOL = 1e-12


def consolidate_distribution(
    dist: list[list[float]] | list[tuple[float, float]],
    decimals: int = 8,
    zero_tol: float = ZERO_TOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Consolidate identical payoff outcomes by summing their probabilities.

    Drops outcomes whose total consolidated probability is <= zero_tol (after
    verifying the total probability mass is positive).
    """
    if not dist:
        raise ValueError("Gamble distribution must be non-empty.")

    bucket: dict[float, float] = {}
    for pair in dist:
        if len(pair) != 2:
            raise ValueError(f"Expected [probability, payoff] pair, got {pair!r}")
        p = float(pair[0])
        x = float(pair[1])
        if not (math.isfinite(p) and math.isfinite(x)):
            raise ValueError(f"Non-finite value in distribution pair: {pair!r}")
        if p < -1e-6 or p > 1.0 + 1e-6:
            raise ValueError(f"Probability out of [0,1] bounds: {p}")
        p_clamped = max(0.0, p)
        key = round(x, decimals)
        bucket[key] = bucket.get(key, 0.0) + p_clamped

    # Keep only outcomes with strictly positive probability
    items = [(x, p) for x, p in bucket.items() if p > zero_tol]
    if not items:
        raise ValueError("Gamble distribution has zero total probability mass.")

    items.sort(key=lambda t: t[0])
    outcomes = np.array([t[0] for t in items], dtype=np.float64)
    probs = np.array([t[1] for t in items], dtype=np.float64)

    total_p = float(probs.sum())
    if abs(total_p - 1.0) > 1e-2:
        raise ValueError(f"Probabilities sum to {total_p:.6f}, expected ~1.0.")
    # Renormalize minor floating-point drift
    probs = probs / total_p
    return outcomes, probs


def _compute_gamble_features_from_arrays(
    x: np.ndarray,
    p: np.ndarray,
    prefix: str,
    zero_tol: float = ZERO_TOL,
) -> dict[str, float]:
    """Compute distribution-level features from already-consolidated (x, p) arrays."""
    ev = float(np.sum(p * x))
    diff = x - ev
    var = float(np.sum(p * (diff**2)))
    # Clamp tiny negative numerical artifacts to zero
    var = max(0.0, var)
    std = math.sqrt(var)

    min_x = float(np.min(x))
    max_x = float(np.max(x))
    range_x = max_x - min_x

    pos_mask = x > zero_tol
    neg_mask = x < -zero_tol
    zero_mask = np.abs(x) <= zero_tol

    p_pos = float(np.sum(p[pos_mask]))
    p_neg = float(np.sum(p[neg_mask]))
    p_zero = float(np.sum(p[zero_mask]))

    exp_pos = float(np.sum(p[pos_mask] * x[pos_mask]))
    exp_neg = float(np.sum(p[neg_mask] * x[neg_mask]))
    exp_abs = float(np.sum(p * np.abs(x)))

    n_outcomes = float(len(x))
    entropy = float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0))))

    is_deterministic = 1.0 if len(x) == 1 or std <= zero_tol else 0.0

    # Higher standardized moments (0.0 for deterministic, with explicit undefined indicator)
    if std > zero_tol:
        skewness = float(np.sum(p * ((diff / std) ** 3)))
        kurtosis = float(np.sum(p * ((diff / std) ** 4)))
        moments_undefined = 0.0
    else:
        skewness = 0.0
        kurtosis = 0.0
        moments_undefined = 1.0

    p_best = float(p[-1])  # x is sorted ascending
    p_worst = float(p[0])

    # Downside risk relative to zero: sqrt(sum(p * min(x, 0)^2)) and upside potential
    downside_semi_var = float(np.sum(p * (np.minimum(x, 0.0) ** 2)))
    downside_risk = math.sqrt(max(0.0, downside_semi_var))
    upside_semi_var = float(np.sum(p * (np.maximum(x, 0.0) ** 2)))
    upside_potential = math.sqrt(max(0.0, upside_semi_var))

    has_gain_and_loss = 1.0 if (p_pos > zero_tol and p_neg > zero_tol) else 0.0
    all_non_neg = 1.0 if min_x >= -zero_tol else 0.0
    all_non_pos = 1.0 if max_x <= zero_tol else 0.0

    return {
        f"{prefix}_ev": ev,
        f"{prefix}_var": var,
        f"{prefix}_std": std,
        f"{prefix}_min": min_x,
        f"{prefix}_max": max_x,
        f"{prefix}_range": range_x,
        f"{prefix}_p_pos": p_pos,
        f"{prefix}_p_neg": p_neg,
        f"{prefix}_p_zero": p_zero,
        f"{prefix}_exp_pos": exp_pos,
        f"{prefix}_exp_neg": exp_neg,
        f"{prefix}_n_outcomes": n_outcomes,
        f"{prefix}_entropy": entropy,
        f"{prefix}_skewness": skewness,
        f"{prefix}_kurtosis": kurtosis,
        f"{prefix}_moments_undefined": moments_undefined,
        f"{prefix}_p_best": p_best,
        f"{prefix}_p_worst": p_worst,
        f"{prefix}_downside_risk": downside_risk,
        f"{prefix}_upside_potential": upside_potential,
        f"{prefix}_p_loss": p_neg,
        f"{prefix}_exp_abs": exp_abs,
        f"{prefix}_is_deterministic": is_deterministic,
        f"{prefix}_is_mixed": has_gain_and_loss,
        f"{prefix}_all_non_neg": all_non_neg,
        f"{prefix}_all_non_pos": all_non_pos,
    }


def compute_gamble_features(
    dist: list[list[float]] | list[tuple[float, float]],
    prefix: str,
    decimals: int = 8,
    zero_tol: float = ZERO_TOL,
) -> dict[str, float]:
    """Compute all distribution-level features for a single gamble."""
    x, p = consolidate_distribution(dist, decimals=decimals, zero_tol=zero_tol)
    return _compute_gamble_features_from_arrays(x, p, prefix, zero_tol=zero_tol)


def _check_fosd(
    xa: np.ndarray,
    pa: np.ndarray,
    xb: np.ndarray,
    pb: np.ndarray,
    tol: float = 1e-9,
) -> tuple[float, float]:
    """Check first-order stochastic dominance on the exact union of outcome supports.

    Returns (b_fosd_a, a_fosd_b) as 1.0/0.0 floats.
    B FOSD A iff F_B(t) <= F_A(t) for all t, with strict inequality for at least one t.
    """
    grid = np.unique(np.concatenate([xa, xb]))
    cdf_a = np.array([float(np.sum(pa[xa <= t])) for t in grid])
    cdf_b = np.array([float(np.sum(pb[xb <= t])) for t in grid])

    b_dom_a = bool(np.all(cdf_b <= cdf_a + tol) and np.any(cdf_b < cdf_a - tol))
    a_dom_b = bool(np.all(cdf_a <= cdf_b + tol) and np.any(cdf_a < cdf_b - tol))
    return (1.0 if b_dom_a else 0.0), (1.0 if a_dom_b else 0.0)


def compute_pair_features(
    dist_a: list[list[float]] | list[tuple[float, float]],
    dist_b: list[list[float]] | list[tuple[float, float]],
    context: dict[str, Any] | None = None,
    decimals: int = 8,
    zero_tol: float = ZERO_TOL,
) -> dict[str, Any]:
    """Compute full gamble A, gamble B, comparison, dominance, and context features."""
    xa, pa = consolidate_distribution(dist_a, decimals=decimals, zero_tol=zero_tol)
    xb, pb = consolidate_distribution(dist_b, decimals=decimals, zero_tol=zero_tol)
    fa = _compute_gamble_features_from_arrays(xa, pa, "A", zero_tol=zero_tol)
    fb = _compute_gamble_features_from_arrays(xb, pb, "B", zero_tol=zero_tol)
    b_fosd_a, a_fosd_b = _check_fosd(xa, pa, xb, pb)

    ev_diff = fb["B_ev"] - fa["A_ev"]
    var_diff = fb["B_var"] - fa["A_var"]
    std_diff = fb["B_std"] - fa["A_std"]
    min_diff = fb["B_min"] - fa["A_min"]
    max_diff = fb["B_max"] - fa["A_max"]
    p_loss_diff = fb["B_p_loss"] - fa["A_p_loss"]
    p_gain_diff = fb["B_p_pos"] - fa["A_p_pos"]
    entropy_diff = fb["B_entropy"] - fa["A_entropy"]
    n_out_diff = fb["B_n_outcomes"] - fa["A_n_outcomes"]
    range_diff = fb["B_range"] - fa["A_range"]
    downside_diff = fb["B_downside_risk"] - fa["A_downside_risk"]
    abs_ev_gap = abs(ev_diff)
    abs_risk_gap = abs(std_diff)
    risk_return_ratio = ev_diff / (abs_risk_gap + 1.0)
    equal_ev = 1.0 if abs_ev_gap <= 1e-6 else 0.0

    # Safe vs risky indicator: +1 if A safe & B risky, -1 if B safe & A risky, 0 otherwise
    if fa["A_is_deterministic"] == 1.0 and fb["B_is_deterministic"] == 0.0:
        det_vs_risky = 1.0
    elif fa["A_is_deterministic"] == 0.0 and fb["B_is_deterministic"] == 1.0:
        det_vs_risky = -1.0
    else:
        det_vs_risky = 0.0

    # Relative EV difference normalized by combined outcome scale
    scale = max(abs(fa["A_ev"]), abs(fb["B_ev"]), fa["A_range"], fb["B_range"], 1.0)
    ev_diff_norm = ev_diff / scale
    # Signed log transform for heavy-tailed payoff differences
    ev_diff_symlog = math.copysign(math.log1p(abs(ev_diff)), ev_diff)
    std_diff_symlog = math.copysign(math.log1p(abs(std_diff)), std_diff)

    comp: dict[str, Any] = {
        "ev_diff": ev_diff,
        "ev_diff_norm": ev_diff_norm,
        "ev_diff_symlog": ev_diff_symlog,
        "var_diff": var_diff,
        "std_diff": std_diff,
        "std_diff_symlog": std_diff_symlog,
        "min_diff": min_diff,
        "max_diff": max_diff,
        "p_loss_diff": p_loss_diff,
        "p_gain_diff": p_gain_diff,
        "entropy_diff": entropy_diff,
        "n_outcomes_diff": n_out_diff,
        "range_diff": range_diff,
        "downside_diff": downside_diff,
        "abs_ev_gap": abs_ev_gap,
        "abs_risk_gap": abs_risk_gap,
        "risk_return_tradeoff": risk_return_ratio,
        "equal_ev": equal_ev,
        "b_fosd_a": b_fosd_a,
        "a_fosd_b": a_fosd_b,
        "det_vs_risky": det_vs_risky,
        "skew_diff": fb["B_skewness"] - fa["A_skewness"],
        "kurt_diff": fb["B_kurtosis"] - fa["A_kurtosis"],
        "p_best_diff": fb["B_p_best"] - fa["A_p_best"],
        "p_worst_diff": fb["B_p_worst"] - fa["A_p_worst"],
        "exp_pos_diff": fb["B_exp_pos"] - fa["A_exp_pos"],
        "exp_neg_diff": fb["B_exp_neg"] - fa["A_exp_neg"],
        "upside_diff": fb["B_upside_potential"] - fa["A_upside_potential"],
    }

    # Experimental context features
    ctx_feats: dict[str, Any] = {}
    if context is not None:
        feedback = float(context.get("Feedback", context.get("feedback", 0)))
        amb = float(context.get("Amb", 0))
        block = float(context.get("Block", 0))
        lot_num_b = float(context.get("LotNumB", 1))
        lot_shape_b = str(context.get("LotShapeB", "-"))
        corr = float(context.get("Corr", 0))
        ctx_feats = {
            "Feedback": feedback,
            "Amb": amb,
            "Block": block,
            "LotNumB": lot_num_b,
            "LotShapeB": lot_shape_b,
            "Corr": corr,
            # Meaningful domain interaction terms
            "ev_diff_x_feedback": ev_diff * feedback,
            "std_diff_x_feedback": std_diff * feedback,
            "p_loss_diff_x_feedback": p_loss_diff * feedback,
            "ev_diff_x_amb": ev_diff * amb,
        }

    out: dict[str, Any] = {}
    out.update(fa)
    out.update(fb)
    out.update(comp)
    out.update(ctx_feats)
    return out


def build_feature_dataframe(
    df: pd.DataFrame,
    problems_json: dict[str, Any],
    mask_ambiguous_b_probs: bool = False,
) -> pd.DataFrame:
    """Build feature DataFrame for all rows in df, preserving alignment via csv_row_index."""
    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ridx = int(rec.csv_row_index)
        entry = problems_json[str(ridx)]
        dist_a = entry["A"]
        dist_b = entry["B"]

        amb_val = float(getattr(rec, "Amb", 0))
        # Optional participant-visible variant: for ambiguous problems (Amb==1),
        # replace objective B probabilities with uniform prior (since participants do not observe B probabilities).
        if mask_ambiguous_b_probs and amb_val >= 1.0:
            outcomes_b = [pair[1] for pair in dist_b]
            u_prob = 1.0 / max(1, len(outcomes_b))
            dist_b_eff = [[u_prob, x] for x in outcomes_b]
        else:
            dist_b_eff = dist_b

        context = {
            "Feedback": getattr(rec, "Feedback", getattr(rec, "feedback", 0)),
            "Amb": amb_val,
            "Block": getattr(rec, "Block", 0),
            "LotNumB": getattr(rec, "LotNumB", 1),
            "LotShapeB": getattr(rec, "LotShapeB", "-"),
            "Corr": getattr(rec, "Corr", 0),
        }
        feat = compute_pair_features(dist_a, dist_b_eff, context=context)
        feat["csv_row_index"] = ridx
        rows.append(feat)

    feat_df = pd.DataFrame(rows)
    return feat_df
