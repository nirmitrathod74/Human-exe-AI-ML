"""Phase 2 advanced discrete-distribution, tail-risk, distance, and exact CPT feature engineering.

Extends v1 `risk_features.py` without modifying v1 or duplicating feature names.
Supports ablation groups:
    F0: Original verified v1 feature set (90 features)
    F1: F0 + weighted quantiles, tail risk (ES), excess kurtosis, H_norm, MAD, certainty avoidance
    F2: F1 + behavioural utility (exact Cumulative Prospect Theory + exponential utility)
    F3: F2 + distribution distances (Wasserstein-1, probability-mass overlap, SOSD)
    F4: F3 + domain/context interaction features
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.features.risk_features import (
    ZERO_TOL,
    compute_pair_features,
    consolidate_distribution,
)

EPS = 1e-8
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
ES_ALPHAS = (0.05, 0.10, 0.25)


def weighted_quantile(x: np.ndarray, p: np.ndarray, q: float) -> float:
    """Smallest outcome x such that cumulative probability P(X <= x) >= q (x sorted ascending)."""
    cdf = np.cumsum(p)
    idx = int(np.searchsorted(cdf, q - 1e-12, side="left"))
    idx = min(max(idx, 0), len(x) - 1)
    return float(x[idx])


def lower_tail_expected_shortfall(x: np.ndarray, p: np.ndarray, alpha: float) -> float:
    """Exact discrete lower-tail Expected Shortfall: (1/alpha) * integral_0^alpha Q(u) du.

    Handles fractional probability mass straddling the alpha cutoff cleanly.
    """
    if alpha <= 0.0:
        return float(x[0])
    remaining = float(alpha)
    weighted_sum = 0.0
    for xi, pi in zip(x, p):
        take = min(float(pi), remaining)
        weighted_sum += take * float(xi)
        remaining -= take
        if remaining <= 1e-15:
            break
    return float(weighted_sum / alpha)


def _check_sosd(
    xa: np.ndarray, pa: np.ndarray, xb: np.ndarray, pb: np.ndarray, tol: float = 1e-9
) -> tuple[float, float]:
    """Exact Second-Order Stochastic Dominance via integrated CDFs over sorted union support.

    B SOSD A iff integral_{-inf}^t F_B(s) ds <= integral_{-inf}^t F_A(s) ds for all t,
    with strict inequality at some t.
    """
    grid = np.unique(np.concatenate([xa, xb]))
    if len(grid) <= 1:
        return 0.0, 0.0
    cdf_a = np.array([float(np.sum(pa[xa <= t])) for t in grid])
    cdf_b = np.array([float(np.sum(pb[xb <= t])) for t in grid])

    # Stepwise integral of CDFs over intervals [grid[i], grid[i+1]]
    dx = np.diff(grid)
    int_a = np.cumsum(cdf_a[:-1] * dx)
    int_b = np.cumsum(cdf_b[:-1] * dx)

    b_dom_a = bool(np.all(int_b <= int_a + tol) and np.any(int_b < int_a - tol))
    a_dom_b = bool(np.all(int_a <= int_b + tol) and np.any(int_a < int_b - tol))
    return (1.0 if b_dom_a else 0.0), (1.0 if a_dom_b else 0.0)


def probability_mass_overlap(
    xa: np.ndarray, pa: np.ndarray, xb: np.ndarray, pb: np.ndarray, decimals: int = 8
) -> float:
    """Exact discrete probability mass overlap: sum_x min(P_A(x), P_B(x))."""
    map_a = {round(float(x), decimals): float(p) for x, p in zip(xa, pa)}
    map_b = {round(float(x), decimals): float(p) for x, p in zip(xb, pb)}
    common = set(map_a.keys()) & set(map_b.keys())
    return float(sum(min(map_a[k], map_b[k]) for k in common))


def prelec_tversky_weight(p: float, gamma: float) -> float:
    """Tversky-Kahneman (1992) probability weighting function w(p) = p^g / (p^g + (1-p)^g)^(1/g)."""
    pc = min(max(float(p), 0.0), 1.0)
    if pc <= 0.0:
        return 0.0
    if pc >= 1.0:
        return 1.0
    if abs(gamma - 1.0) < 1e-12:
        return pc
    pg = pc**gamma
    qg = (1.0 - pc) ** gamma
    return float(pg / ((pg + qg) ** (1.0 / gamma)))


def cpt_utility(
    x: np.ndarray,
    p: np.ndarray,
    alpha: float = 0.88,
    beta: float = 0.88,
    lam: float = 2.25,
    gamma: float = 0.65,
) -> float:
    """Mathematically exact Cumulative Prospect Theory utility (Tversky & Kahneman, 1992).

    - Gains (x >= 0): sorted ascending; decision weight is w(P(X >= x_i)) - w(P(X > x_i)).
    - Losses (x < 0): sorted ascending (most negative first); decision weight is w(P(X <= x_i)) - w(P(X < x_i)).
    """
    u = 0.0

    # Gains sorted ascending (use upper-tail cumulative probabilities)
    gain_mask = x >= 0.0
    if np.any(gain_mask):
        xg = x[gain_mask]
        pg = p[gain_mask]
        order = np.argsort(xg)
        xg, pg = xg[order], pg[order]
        # upper_ge[i] = P(X >= xg[i])
        upper_ge = np.cumsum(pg[::-1])[::-1]
        for i in range(len(xg)):
            u_ge = float(upper_ge[i])
            u_gt = float(upper_ge[i + 1]) if (i + 1) < len(xg) else 0.0
            pi_i = prelec_tversky_weight(u_ge, gamma) - prelec_tversky_weight(
                u_gt, gamma
            )
            val = (float(xg[i]) ** alpha) if xg[i] > 0.0 else 0.0
            u += pi_i * val

    # Losses sorted ascending (most negative first; use lower-tail cumulative probabilities)
    loss_mask = x < 0.0
    if np.any(loss_mask):
        xl = x[loss_mask]
        pl = p[loss_mask]
        order = np.argsort(xl)
        xl, pl = xl[order], pl[order]
        lower_le = np.cumsum(pl)
        for i in range(len(xl)):
            l_le = float(lower_le[i])
            l_lt = float(lower_le[i - 1]) if i > 0 else 0.0
            pi_i = prelec_tversky_weight(l_le, gamma) - prelec_tversky_weight(
                l_lt, gamma
            )
            val = -lam * ((-float(xl[i])) ** beta)
            u += pi_i * val

    return float(u)


def exp_utility(
    x: np.ndarray, p: np.ndarray, risk_aversion: float = 0.02, scale: float = 100.0
) -> float:
    """Numerically stable exponential (CARA) expected utility scaled by `scale`.

    U(z) = (1 - exp(-a*z)) / a for a > 0, with risk-neutral limit U(z) = z as a -> 0.
    """
    z = np.clip(x / max(scale, EPS), -50.0, 50.0)
    if abs(risk_aversion) < 1e-8:
        return float(np.sum(p * z))
    return float(np.sum(p * ((1.0 - np.exp(-risk_aversion * z)) / risk_aversion)))


def compute_gamble_v2_extras(
    x: np.ndarray, p: np.ndarray, prefix: str
) -> dict[str, float]:
    """Compute F1 (quantiles, ES, MAD, excess kurtosis, H_norm, certainty) & F2 (utility) extras."""
    ev = float(np.sum(p * x))
    diff = x - ev
    var = max(0.0, float(np.sum(p * (diff**2))))
    std = math.sqrt(var)

    mad = float(np.sum(p * np.abs(diff)))
    excess_kurt = (
        float(np.sum(p * ((diff / std) ** 4)) - 3.0) if std > ZERO_TOL else 0.0
    )
    n_pos_p = len(x)
    entropy = float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0))))
    h_norm = float(entropy / math.log(n_pos_p)) if n_pos_p > 1 else 0.0

    feats: dict[str, float] = {
        f"{prefix}_mad": mad,
        f"{prefix}_excess_kurtosis": excess_kurt,
        f"{prefix}_entropy_norm": h_norm,
        f"{prefix}_certain_gain": 1.0 if (n_pos_p == 1 and x[0] > ZERO_TOL) else 0.0,
        f"{prefix}_certain_loss": 1.0 if (n_pos_p == 1 and x[0] < -ZERO_TOL) else 0.0,
        f"{prefix}_has_zero": 1.0 if np.any(np.abs(x) <= ZERO_TOL) else 0.0,
        f"{prefix}_p_extreme_gain_50": float(np.sum(p[x >= 50.0])),
        f"{prefix}_p_extreme_loss_50": float(np.sum(p[x <= -50.0])),
        f"{prefix}_e_loss_mag": float(np.sum(p * np.maximum(-x, 0.0))),
    }

    for q in QUANTILES:
        feats[f"{prefix}_q{round(q * 100):02d}"] = weighted_quantile(x, p, q)

    for alpha in ES_ALPHAS:
        feats[f"{prefix}_es{round(alpha * 100):02d}"] = lower_tail_expected_shortfall(
            x, p, alpha
        )

    # Compact predefined behavioural utility family (F2)
    cpt_configs = [
        ("tk92", 0.88, 0.88, 2.25, 0.65),
        ("mild", 0.80, 0.80, 1.50, 0.80),
        ("strong_la", 0.88, 0.88, 3.00, 0.60),
        ("linear_pw", 1.00, 1.00, 1.00, 0.60),
    ]
    for tag, a, b, lam, g in cpt_configs:
        feats[f"{prefix}_cpt_{tag}"] = cpt_utility(
            x, p, alpha=a, beta=b, lam=lam, gamma=g
        )

    feats[f"{prefix}_cara_low"] = exp_utility(x, p, risk_aversion=0.5, scale=100.0)
    feats[f"{prefix}_cara_med"] = exp_utility(x, p, risk_aversion=1.5, scale=100.0)
    return feats


def compute_pair_features_v2(
    dist_a: list[list[float]] | list[tuple[float, float]],
    dist_b: list[list[float]] | list[tuple[float, float]],
    context: dict[str, Any] | None = None,
    feature_level: str = "F4",
) -> dict[str, Any]:
    """Compute v1 features (F0) plus optional progressive ablation groups F1..F4."""
    base = compute_pair_features(dist_a, dist_b, context=context)
    if feature_level == "F0":
        return base

    xa, pa = consolidate_distribution(dist_a)
    xb, pb = consolidate_distribution(dist_b)

    fa_ext = compute_gamble_v2_extras(xa, pa, "A")
    fb_ext = compute_gamble_v2_extras(xb, pb, "B")

    out = dict(base)
    out.update(fa_ext)
    out.update(fb_ext)

    # F1 relative differences & quantile/tail diffs
    out["relative_ev_sym"] = (base["B_ev"] - base["A_ev"]) / (
        abs(base["A_ev"]) + abs(base["B_ev"]) + EPS
    )
    out["relative_risk_sym"] = (base["B_std"] - base["A_std"]) / (
        base["A_std"] + base["B_std"] + EPS
    )
    out["median_diff"] = fb_ext["B_q50"] - fa_ext["A_q50"]
    out["iqr_a"] = fa_ext["A_q75"] - fa_ext["A_q25"]
    out["iqr_b"] = fb_ext["B_q75"] - fb_ext["B_q25"]
    out["iqr_diff"] = out["iqr_b"] - out["iqr_a"]
    out["es05_diff"] = fb_ext["B_es05"] - fa_ext["A_es05"]
    out["es10_diff"] = fb_ext["B_es10"] - fa_ext["A_es10"]
    out["es25_diff"] = fb_ext["B_es25"] - fa_ext["A_es25"]
    out["mad_diff"] = fb_ext["B_mad"] - fa_ext["A_mad"]
    out["entropy_norm_diff"] = fb_ext["B_entropy_norm"] - fa_ext["A_entropy_norm"]

    if feature_level == "F1":
        # Remove utility keys for pure F1 ablation
        for k in list(out.keys()):
            if "_cpt_" in k or "_cara_" in k:
                out.pop(k, None)
        return out

    # F2 CPT & CARA utility diffs
    for tag in ("tk92", "mild", "strong_la", "linear_pw"):
        u_diff = fb_ext[f"B_cpt_{tag}"] - fa_ext[f"A_cpt_{tag}"]
        out[f"cpt_diff_{tag}"] = u_diff
        out[f"cpt_diff_symlog_{tag}"] = math.copysign(math.log1p(abs(u_diff)), u_diff)
    out["cara_diff_low"] = fb_ext["B_cara_low"] - fa_ext["A_cara_low"]
    out["cara_diff_med"] = fb_ext["B_cara_med"] - fa_ext["A_cara_med"]

    if feature_level == "F2":
        return out

    # F3 distribution distance, overlap, and SOSD
    w1 = float(wasserstein_distance(xa, xb, u_weights=pa, v_weights=pb))
    out["wasserstein_1"] = w1
    out["wasserstein_1_log"] = math.log1p(max(0.0, w1))
    out["prob_overlap"] = probability_mass_overlap(xa, pa, xb, pb)
    b_sosd_a, a_sosd_b = _check_sosd(xa, pa, xb, pb)
    out["b_sosd_a"] = b_sosd_a
    out["a_sosd_b"] = a_sosd_b

    if feature_level == "F3":
        return out

    # F4 domain/context interactions (only inference-time inputs)
    if context is not None:
        fb = float(context.get("Feedback", context.get("feedback", 0)))
        amb = float(context.get("Amb", 0))
        blk = float(context.get("Block", 0))
        out["block_x_feedback"] = blk * fb
        out["amb_x_std_diff"] = amb * base["std_diff"]
        out["amb_x_ev_diff_norm"] = amb * base["ev_diff_norm"]
        out["certainty_x_ev_diff"] = base["det_vs_risky"] * base["ev_diff_norm"]
        out["mixed_domain_x_std_diff"] = (
            max(base["A_is_mixed"], base["B_is_mixed"]) * base["std_diff_symlog"]
        )
        out["cpt_tk92_x_feedback"] = out["cpt_diff_symlog_tk92"] * fb
        out["cpt_tk92_x_amb"] = out["cpt_diff_symlog_tk92"] * amb

    return out


def build_feature_dataframe_v2(
    df: pd.DataFrame,
    problems_json: dict[str, Any],
    feature_level: str = "F4",
    mask_ambiguous_b_probs: bool = False,
) -> pd.DataFrame:
    """Build v2 feature DataFrame aligned strictly via `csv_row_index`."""
    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ridx = int(rec.csv_row_index)
        entry = problems_json[str(ridx)]
        dist_a = entry["A"]
        dist_b = entry["B"]
        amb_val = float(getattr(rec, "Amb", 0))

        # Explicit uniform prior modelling assumption for participant-visible ambiguous view
        if mask_ambiguous_b_probs and amb_val >= 1.0:
            outcomes_b = [pair[1] for pair in dist_b]
            u_prob = 1.0 / max(1, len(outcomes_b))
            dist_b_eff = [[u_prob, x] for x in outcomes_b]
            lot_shape_eff = "UNKNOWN_AMB"
        else:
            dist_b_eff = dist_b
            lot_shape_eff = getattr(rec, "LotShapeB", "-")

        context = {
            "Feedback": getattr(rec, "Feedback", getattr(rec, "feedback", 0)),
            "Amb": amb_val,
            "Block": getattr(rec, "Block", 0),
            "LotNumB": getattr(rec, "LotNumB", 1),
            "LotShapeB": lot_shape_eff,
            "Corr": getattr(rec, "Corr", 0),
        }
        feat = compute_pair_features_v2(
            dist_a, dist_b_eff, context=context, feature_level=feature_level
        )
        feat["csv_row_index"] = ridx
        rows.append(feat)
    return pd.DataFrame(rows)
