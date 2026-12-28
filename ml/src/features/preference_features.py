"""Feature definitions and normalization rules for HUMAN.EXE personalized decision modelling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

# Initial 12 behavioural dimensions for the core HUMAN.EXE Digital Self
BEHAVIOURAL_DIMENSIONS: tuple[str, ...] = (
    "financial_security",
    "financial_upside",
    "risk",
    "independence",
    "career_growth",
    "learning_opportunity",
    "family_alignment",
    "work_life_balance",
    "time_commitment",
    "flexibility",
    "stability",
    "personal_interest",
)

# Explicit valid input scales: all dimensions normalized to [0.0, 1.0]
DIMENSION_SCALES: dict[str, tuple[float, float]] = {
    dim: (0.0, 1.0) for dim in BEHAVIOURAL_DIMENSIONS
}


@dataclass(frozen=True)
class EncodedOptionPair:
    """Pairwise difference vector and observed-dimension mask."""

    diff_vector: np.ndarray
    observed_mask: np.ndarray
    missing_dimensions: tuple[str, ...]


def normalize_dimension_value(dim: str, value: float | None) -> float | None:
    """Validate and clip a single dimension score into [0, 1], keeping None distinct from 0."""
    if value is None:
        return None
    if dim not in DIMENSION_SCALES:
        raise ValueError(f"Unknown behavioural dimension: {dim!r}")
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(f"Non-finite value for dimension {dim!r}: {value!r}")
    lo, hi = DIMENSION_SCALES[dim]
    if v < lo or v > hi:
        raise ValueError(f"Dimension {dim!r} value {v} outside allowed scale [{lo}, {hi}]")
    return (v - lo) / (hi - lo)


def compute_option_diff(
    option_a: Mapping[str, float | None],
    option_b: Mapping[str, float | None],
) -> EncodedOptionPair:
    """Compute (features_B - features_A) while keeping missing dimensions distinct from zero."""
    diffs = np.zeros(len(BEHAVIOURAL_DIMENSIONS), dtype=np.float64)
    mask = np.zeros(len(BEHAVIOURAL_DIMENSIONS), dtype=np.float64)
    missing: list[str] = []

    for i, dim in enumerate(BEHAVIOURAL_DIMENSIONS):
        va = normalize_dimension_value(dim, option_a.get(dim))
        vb = normalize_dimension_value(dim, option_b.get(dim))
        if va is None or vb is None:
            diffs[i] = 0.0
            mask[i] = 0.0
            missing.append(dim)
        else:
            diffs[i] = vb - va
            mask[i] = 1.0

    return EncodedOptionPair(
        diff_vector=diffs,
        observed_mask=mask,
        missing_dimensions=tuple(missing),
    )
