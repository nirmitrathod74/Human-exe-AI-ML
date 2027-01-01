"""What-If Scenario Comparison (B12) & Parallel Future Simulation Engine (B13).

Pure-stdlib + NumPy, strictly deterministic with seeded reproducibility.
Non-negotiable design principles:
    - Profession-neutral configurable attributes (students, doctors, engineers, business
      owners, teachers, homemakers, etc.).
    - Separates preference alignment from real-world outcome forecasting (NEVER uses
      CPC18 monetary gamble models to claim career or life-decision accuracy!).
    - Explicit assumptions, units, time horizons, missing values, sensitivity drivers,
      and conditional projection disclaimers.
    - Monte Carlo sampling runs ONLY when user supplies explicit distributions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_ATTRIBUTES: tuple[str, ...] = (
    "stability",
    "learning_opportunity",
    "financial_upside",
    "flexibility",
    "time_autonomy",
    "risk_level",
)


class ScenarioOption(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    option_id: str
    label: str
    attributes: dict[str, float | None] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    units: dict[str, str] = Field(default_factory=dict)
    uncertainty_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)


def _score_option(
    opt: ScenarioOption,
    priorities: dict[str, float],
    risk_tolerance: float,
) -> tuple[float, list[str], dict[str, float]]:
    total_w = 0.0
    score = 0.0
    missing: list[str] = []
    contribs: dict[str, float] = {}
    for attr, w in priorities.items():
        if w <= 0.0:
            continue
        val = opt.attributes.get(attr)
        if val is None:
            missing.append(attr)
            continue
        # Risk level aligns positively with risk_tolerance, negatively for risk-averse users
        adj_val = float(val)
        if attr == "risk_level":
            adj_val = 1.0 - abs(adj_val - float(risk_tolerance))
        adj_val = min(max(adj_val, 0.0), 1.0)
        c = float(w) * adj_val
        contribs[attr] = round(c, 5)
        score += c
        total_w += float(w)
    norm_score = (score / total_w) if total_w > 0.0 else 0.0
    return norm_score, missing, contribs


def compare_what_if_options(
    *,
    options: Sequence[ScenarioOption],
    priorities: dict[str, float],
    risk_tolerance: float = 0.5,
    domain: str = "general_life_decision",
    time_horizon_months: int = 24,
) -> dict[str, Any]:
    """Deterministic multi-criteria What-If comparison with assumption-flip sensitivity."""
    if len(options) < 2:
        raise ValueError("Provide at least 2 options to compare.")
    if not (0.0 <= risk_tolerance <= 1.0):
        raise ValueError("risk_tolerance must be in [0, 1].")

    ranked: list[dict[str, Any]] = []
    for opt in options:
        sc, missing, contribs = _score_option(opt, priorities, risk_tolerance)
        pros = sorted(contribs.items(), key=lambda t: t[1], reverse=True)[:2]
        cons = sorted(contribs.items(), key=lambda t: t[1])[:2]
        ranked.append(
            {
                "option_id": opt.option_id,
                "label": opt.label,
                "preference_alignment_score": round(sc, 4),
                "contributions": contribs,
                "missing_attributes": missing,
                "assumptions": list(opt.assumptions),
                "top_strengths": [k for k, _ in pros],
                "main_tradeoffs": [k for k, _ in cons],
            }
        )
    ranked.sort(key=lambda r: r["preference_alignment_score"], reverse=True)
    base_winner = ranked[0]["option_id"]

    # Sensitivity analysis: which single priority weight change flips the ranking?
    flips: list[dict[str, Any]] = []
    for attr in sorted(priorities.keys()):
        if priorities[attr] <= 0.0:
            continue
        boosted = dict(priorities)
        boosted[attr] = max(priorities[attr] * 3.0, 1.0)
        b_scores = [
            (_score_option(o, boosted, risk_tolerance)[0], o.option_id) for o in options
        ]
        b_scores.sort(reverse=True)
        if b_scores[0][1] != base_winner:
            flips.append(
                {
                    "assumption_changed": f"increase_priority:{attr}",
                    "previous_top": base_winner,
                    "new_top": b_scores[0][1],
                }
            )

    return {
        "domain": domain,
        "time_horizon_months": int(time_horizon_months),
        "comparison_type": "CONDITIONAL_PREFERENCE_ALIGNMENT_NOT_OUTCOME_FORECAST",
        "risk_tolerance_input": float(risk_tolerance),
        "priorities_input": dict(priorities),
        "ranking": ranked,
        "ranking_flip_drivers": flips,
        "disclaimer": (
            "Preference-alignment scores reflect your stated priorities and assumptions only. "
            "They do NOT predict real-world career, financial, or health outcomes."
        ),
    }


def run_parallel_future_simulation(
    *,
    options: Sequence[ScenarioOption],
    priorities: dict[str, float],
    risk_tolerance: float = 0.5,
    time_horizon_months: int = 36,
    user_supplied_distributions: dict[str, dict[str, tuple[float, float]]]
    | None = None,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Parallel Future paths (e.g., stable_employment / startup / hybrid).

    Produces deterministic best/base/worst scenario ranges. Runs seeded Monte Carlo
    ONLY when `user_supplied_distributions` provides explicit `[low, high]` bounds.
    """
    if len(options) < 2:
        raise ValueError("Provide at least 2 future paths.")
    base_cmp = compare_what_if_options(
        options=options,
        priorities=priorities,
        risk_tolerance=risk_tolerance,
        domain="parallel_future_simulation",
        time_horizon_months=time_horizon_months,
    )

    path_ranges: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(seed)

    for opt in options:
        lo_attrs = dict(opt.attributes)
        hi_attrs = dict(opt.attributes)
        for k, (lo, hi) in opt.uncertainty_ranges.items():
            if lo > hi:
                raise ValueError(f"Invalid range for {opt.option_id}.{k}: ({lo}, {hi})")
            lo_attrs[k] = float(lo)
            hi_attrs[k] = float(hi)
        s_lo = _score_option(
            opt.model_copy(update={"attributes": lo_attrs}), priorities, risk_tolerance
        )[0]
        s_base = _score_option(opt, priorities, risk_tolerance)[0]
        s_hi = _score_option(
            opt.model_copy(update={"attributes": hi_attrs}), priorities, risk_tolerance
        )[0]

        entry: dict[str, Any] = {
            "label": opt.label,
            "deterministic_worst_alignment": round(min(s_lo, s_base, s_hi), 4),
            "deterministic_base_alignment": round(s_base, 4),
            "deterministic_best_alignment": round(max(s_lo, s_base, s_hi), 4),
            "monte_carlo_quantiles": None,
        }
        dists = (user_supplied_distributions or {}).get(opt.option_id)
        if dists:
            samples = np.empty(n_samples, dtype=np.float64)
            for si in range(n_samples):
                sa = dict(opt.attributes)
                for ak, (a_lo, a_hi) in dists.items():
                    if a_lo > a_hi:
                        raise ValueError(
                            f"Invalid distribution bounds ({a_lo}, {a_hi})"
                        )
                    sa[ak] = float(rng.uniform(a_lo, a_hi))
                samples[si] = _score_option(
                    opt.model_copy(update={"attributes": sa}),
                    priorities,
                    risk_tolerance,
                )[0]
            entry["monte_carlo_quantiles"] = {
                "p10": round(float(np.percentile(samples, 10)), 4),
                "p50": round(float(np.percentile(samples, 50)), 4),
                "p90": round(float(np.percentile(samples, 90)), 4),
                "n_samples": int(n_samples),
                "seed": int(seed),
            }
        path_ranges[opt.option_id] = entry

    return {
        "time_horizon_months": int(time_horizon_months),
        "seed": int(seed),
        "projection_type": "CONDITIONAL_PROJECTION_NOT_GUARANTEED_FUTURE",
        "base_comparison": base_cmp,
        "path_projections": path_ranges,
        "disclaimer": (
            "All figures are conditional projections under your supplied assumptions. "
            "Do not treat simulations as guaranteed outcomes, financial advice, or medical guidance."
        ),
    }
