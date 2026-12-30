"""Versioned CPC18 participant-visible decision context feature builder (Issue 07).

Reconstructs exact discrete gamble distributions for BOTH Option A and Option B using
the published Erev, Ert, Plonsky, Cohen & Cohen (2017) CPC15/CPC18 lottery specification:
    - `-` or `LotNum <= 1`:  `[(pH, H), (1 - pH, L)]`
    - `Symm` (`k = LotNum`): `p_j = C(k-1, j) * 0.5^(k-1)`, `x_j = H + (j - (k-1)/2)`
    - `R-skew` (`k = LotNum`): `p_j = 0.5^(j+1)` (last `0.5^(k-1)`), `x_j = H + (2^(j+1) - (k + 1))`
    - `L-skew` (`k = LotNum`): `p_j = 0.5^(j+1)` (last `0.5^(k-1)`), `x_j = H - (2^(j+1) - (k + 1))`
    Note: Does NOT assume Gamble A always has 2 outcomes (`LotNumA > 1` on 105,000 CPC18 rows).

Ambiguity / hidden-probability guarantee (`Amb == 1`, 104,450 rows):
    - When Option B probabilities are hidden to participants, ALL Option B
      probability-dependent features (`b_ev`, `b_var`, `b_std`, `b_p_loss`, `b_p_gain`,
      `b_entropy`, `b_guaranteed_reward`, `b_is_certain`) AND ALL pairwise
      probability-dependent features (`ev_diff`, `risk_diff`, `relative_ev_diff`,
      `p_gain_diff`, `p_loss_diff`, `dist_overlap`, `b_fosd_a`, `a_fosd_b`,
      `b_sosd_a`, `a_sosd_b`) are explicitly masked to `NaN` with
      `b_probs_hidden = 1.0`.
    - Support/structure features (`b_payoff_min`, `b_payoff_max`, `b_payoff_range`,
      `b_lot_num`, `b_lot_shape`) remain visible because participants observe outcomes
      even under ambiguity.

Does NOT touch or modify Choices13K schemas (`risk_features.py`, `risk_features_v2.py`, `schema_v4.py`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

CPC18_CONTEXT_SCHEMA_VERSION = "cpc18_context_v1.0.0"

PROBABILITY_MASKED_B_COLS: tuple[str, ...] = (
    "b_ev",
    "b_var",
    "b_std",
    "b_p_loss",
    "b_p_gain",
    "b_entropy",
    "b_guaranteed_reward",
    "b_is_certain",
)
PROBABILITY_MASKED_PAIR_COLS: tuple[str, ...] = (
    "ev_diff",
    "risk_diff",
    "relative_ev_diff",
    "p_gain_diff",
    "p_loss_diff",
    "dist_overlap",
    "b_fosd_a",
    "a_fosd_b",
    "b_sosd_a",
    "a_sosd_b",
)

EPS = 1e-8
ZERO_TOL = 1e-9

CPC18_CONTEXT_FEATURE_COLUMNS: tuple[str, ...] = (
    # Option A (always fully described to participant in CPC18)
    "a_ev",
    "a_var",
    "a_std",
    "a_p_loss",
    "a_p_gain",
    "a_entropy",
    "a_payoff_min",
    "a_payoff_max",
    "a_payoff_range",
    "a_guaranteed_reward",
    "a_is_certain",
    "a_n_outcomes",
    "a_lot_num",
    # Option B (probability-dependent entries masked to NaN when Amb == 1)
    "b_ev",
    "b_var",
    "b_std",
    "b_p_loss",
    "b_p_gain",
    "b_entropy",
    "b_payoff_min",
    "b_payoff_max",
    "b_payoff_range",
    "b_guaranteed_reward",
    "b_is_certain",
    "b_n_outcomes",
    "b_lot_num",
    # Pairwise comparisons (masked to NaN when Amb == 1)
    "ev_diff",
    "risk_diff",
    "relative_ev_diff",
    "p_gain_diff",
    "p_loss_diff",
    "dist_overlap",
    "b_fosd_a",
    "a_fosd_b",
    "b_sosd_a",
    "a_sosd_b",
    # Explicit missing-information & context indicators
    "amb",
    "b_probs_hidden",
    "corr",
    "ctx_feedback",
    "ctx_block",
)


class CPC18ContextError(ValueError):
    """Raised on invalid CPC18 gamble specification."""


def _consolidate(items: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    bucket: dict[float, float] = {}
    for prob, outcome in items:
        p = float(prob)
        x = float(outcome)
        if not (math.isfinite(p) and math.isfinite(x)):
            raise CPC18ContextError(f"Non-finite gamble entry: {(prob, outcome)!r}")
        if p < -1e-6 or p > 1.0 + 1e-6:
            raise CPC18ContextError(f"Probability out of bounds [0, 1]: {p}")
        if p <= ZERO_TOL:
            continue
        key = round(x, 8)
        bucket[key] = bucket.get(key, 0.0) + max(0.0, p)

    if not bucket:
        raise CPC18ContextError("Gamble distribution has zero total probability mass")

    xs = np.array(sorted(bucket.keys()), dtype=np.float64)
    ps = np.array([bucket[x] for x in xs], dtype=np.float64)
    total = float(ps.sum())
    if abs(total - 1.0) > 1e-2:
        raise CPC18ContextError(
            f"Gamble probabilities sum to {total:.6f}, expected ~1.0"
        )
    return xs, ps / total


def build_cpc18_gamble_distribution(
    h: float,
    p_h: float,
    l: float,
    lot_shape: str,
    lot_num: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact CPC15/CPC18 discrete (outcomes, probabilities) for Option A or B."""
    hv = float(h)
    ph = float(p_h)
    lv = float(l)
    shape = str(lot_shape).strip()
    k = int(lot_num)

    if not (math.isfinite(hv) and math.isfinite(ph) and math.isfinite(lv)):
        raise CPC18ContextError(f"Non-finite CPC18 gamble params: {(h, p_h, l)}")
    if ph < -1e-6 or ph > 1.0 + 1e-6:
        raise CPC18ContextError(f"pH out of bounds [0, 1]: {ph}")
    if k < 1:
        raise CPC18ContextError(f"LotNum must be >= 1, got {k}")

    items: list[tuple[float, float]] = []
    if ph > ZERO_TOL:
        if shape in ("-", "", "none") or k <= 1:
            items.append((ph, hv))
        elif shape == "Symm":
            denom = float(2 ** (k - 1))
            for j in range(k):
                pj = ph * (math.comb(k - 1, j) / denom)
                xj = hv + (j - 0.5 * (k - 1))
                items.append((pj, xj))
        elif shape == "R-skew":
            shift = float(k + 1)
            for j in range(k):
                pj = ph * (0.5 ** (j + 1) if j < k - 1 else 0.5 ** (k - 1))
                xj = hv + (float(2 ** (j + 1)) - shift)
                items.append((pj, xj))
        elif shape == "L-skew":
            shift = float(k + 1)
            for j in range(k):
                pj = ph * (0.5 ** (j + 1) if j < k - 1 else 0.5 ** (k - 1))
                xj = hv - (float(2 ** (j + 1)) - shift)
                items.append((pj, xj))
        else:
            raise CPC18ContextError(f"Unknown CPC18 LotShape: {shape!r}")

    p_l = max(0.0, 1.0 - ph)
    if p_l > ZERO_TOL:
        items.append((p_l, lv))

    return _consolidate(items)


def _dist_moments(xs: np.ndarray, ps: np.ndarray) -> dict[str, float]:
    ev = float(np.sum(ps * xs))
    var = max(0.0, float(np.sum(ps * ((xs - ev) ** 2))))
    std = math.sqrt(var)
    p_loss = float(np.sum(ps[xs < -ZERO_TOL]))
    p_gain = float(np.sum(ps[xs > ZERO_TOL]))
    entropy = float(-np.sum(ps * np.log(np.clip(ps, 1e-15, 1.0))))
    is_certain = 1.0 if (len(xs) == 1 or std <= ZERO_TOL) else 0.0
    return {
        "ev": ev,
        "var": var,
        "std": std,
        "p_loss": p_loss,
        "p_gain": p_gain,
        "entropy": entropy,
        "min": float(np.min(xs)),
        "max": float(np.max(xs)),
        "range": float(np.max(xs) - np.min(xs)),
        "guaranteed_reward": float(xs[0]) if is_certain == 1.0 else float("nan"),
        "is_certain": is_certain,
        "n_outcomes": float(len(xs)),
    }


def _prob_overlap(
    xa: np.ndarray, pa: np.ndarray, xb: np.ndarray, pb: np.ndarray
) -> float:
    ma = {round(float(x), 8): float(p) for x, p in zip(xa, pa)}
    mb = {round(float(x), 8): float(p) for x, p in zip(xb, pb)}
    return float(sum(min(ma[k], mb[k]) for k in set(ma) & set(mb)))


def _dominance(
    xa: np.ndarray, pa: np.ndarray, xb: np.ndarray, pb: np.ndarray
) -> tuple[float, float, float, float]:
    grid = np.unique(np.concatenate([xa, xb]))
    cdf_a = np.array([float(np.sum(pa[xa <= t])) for t in grid])
    cdf_b = np.array([float(np.sum(pb[xb <= t])) for t in grid])
    tol = 1e-9

    b_fosd_a = (
        1.0 if (np.all(cdf_b <= cdf_a + tol) and np.any(cdf_b < cdf_a - tol)) else 0.0
    )
    a_fosd_b = (
        1.0 if (np.all(cdf_a <= cdf_b + tol) and np.any(cdf_a < cdf_b - tol)) else 0.0
    )

    if len(grid) <= 1:
        return b_fosd_a, a_fosd_b, 0.0, 0.0
    dx = np.diff(grid)
    int_a = np.cumsum(cdf_a[:-1] * dx)
    int_b = np.cumsum(cdf_b[:-1] * dx)
    b_sosd_a = (
        1.0 if (np.all(int_b <= int_a + tol) and np.any(int_b < int_a - tol)) else 0.0
    )
    a_sosd_b = (
        1.0 if (np.all(int_a <= int_b + tol) and np.any(int_a < int_b - tol)) else 0.0
    )
    return b_fosd_a, a_fosd_b, b_sosd_a, a_sosd_b


def compute_cpc18_context_row(row: dict[str, Any]) -> dict[str, float]:
    """Compute participant-visible CPC18 gamble context features for one trial."""
    amb = int(row["Amb"])
    if amb not in (0, 1):
        raise CPC18ContextError(f"Amb must be 0 or 1, got {amb!r}")

    xa, pa = build_cpc18_gamble_distribution(
        row["Ha"], row["pHa"], row["La"], row["LotShapeA"], int(row["LotNumA"])
    )
    ma = _dist_moments(xa, pa)

    # Support outcomes of B are observable even under ambiguity; probabilities are hidden when Amb == 1
    xb, pb = build_cpc18_gamble_distribution(
        row["Hb"], row["pHb"], row["Lb"], row["LotShapeB"], int(row["LotNumB"])
    )
    b_min = float(np.min(xb))
    b_max = float(np.max(xb))
    b_range = b_max - b_min
    b_n_outcomes = float(len(xb))

    out: dict[str, float] = {
        "a_ev": ma["ev"],
        "a_var": ma["var"],
        "a_std": ma["std"],
        "a_p_loss": ma["p_loss"],
        "a_p_gain": ma["p_gain"],
        "a_entropy": ma["entropy"],
        "a_payoff_min": ma["min"],
        "a_payoff_max": ma["max"],
        "a_payoff_range": ma["range"],
        "a_guaranteed_reward": ma["guaranteed_reward"],
        "a_is_certain": ma["is_certain"],
        "a_n_outcomes": ma["n_outcomes"],
        "a_lot_num": float(row["LotNumA"]),
        "b_payoff_min": b_min,
        "b_payoff_max": b_max,
        "b_payoff_range": b_range,
        "b_n_outcomes": b_n_outcomes,
        "b_lot_num": float(row["LotNumB"]),
        "amb": float(amb),
        "b_probs_hidden": float(amb),
        "corr": float(row["Corr"]),
        "ctx_feedback": float(row["Feedback"]),
        "ctx_block": float(row["block"]),
    }

    if amb == 1:
        # Strictly mask ALL probability-dependent Option B and pairwise features
        for col in PROBABILITY_MASKED_B_COLS:
            out[col] = float("nan")
        for col in PROBABILITY_MASKED_PAIR_COLS:
            out[col] = float("nan")
    else:
        mb = _dist_moments(xb, pb)
        b_fosd_a, a_fosd_b, b_sosd_a, a_sosd_b = _dominance(xa, pa, xb, pb)
        out["b_ev"] = mb["ev"]
        out["b_var"] = mb["var"]
        out["b_std"] = mb["std"]
        out["b_p_loss"] = mb["p_loss"]
        out["b_p_gain"] = mb["p_gain"]
        out["b_entropy"] = mb["entropy"]
        out["b_guaranteed_reward"] = mb["guaranteed_reward"]
        out["b_is_certain"] = mb["is_certain"]
        out["ev_diff"] = mb["ev"] - ma["ev"]
        out["risk_diff"] = mb["std"] - ma["std"]
        out["relative_ev_diff"] = (mb["ev"] - ma["ev"]) / (
            abs(ma["ev"]) + abs(mb["ev"]) + EPS
        )
        out["p_gain_diff"] = mb["p_gain"] - ma["p_gain"]
        out["p_loss_diff"] = mb["p_loss"] - ma["p_loss"]
        out["dist_overlap"] = _prob_overlap(xa, pa, xb, pb)
        out["b_fosd_a"] = b_fosd_a
        out["a_fosd_b"] = a_fosd_b
        out["b_sosd_a"] = b_sosd_a
        out["a_sosd_b"] = a_sosd_b

    return {k: out[k] for k in CPC18_CONTEXT_FEATURE_COLUMNS}


def build_cpc18_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministically ordered participant-visible CPC18 context DataFrame."""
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
        "Feedback",
        "block",
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise CPC18ContextError(f"Missing required CPC18 context columns: {missing}")

    rows = [compute_cpc18_context_row(rec) for rec in df.to_dict(orient="records")]
    return pd.DataFrame(rows, columns=list(CPC18_CONTEXT_FEATURE_COLUMNS))
