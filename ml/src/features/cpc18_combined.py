"""Combined CPC18 feature builder supporting CONTEXT_ONLY, HISTORY_ONLY, CONTEXT_PLUS_HISTORY.

Combines:
    A. Participant-visible decision context (`cpc18_context.py`, 41 features)
    B. Shifted temporal & behavioural history (`cpc18_temporal.py`, 48 features)
    C. Explicit cold-start / prior-observation presence indicators (`4` flags) so
       zero historical observations are NEVER confused with an observed 0.0 value.

Strictly enforces:
    - Condition-aware chronology (`ByProb` vs `ByFB`).
    - Participant and game boundaries.
    - No current-label, future-trial, or hidden-feedback leakage.
    - Zero forbidden current-trial columns (`B, Button, Payoff, Forgone, RT, Apay, Bpay`)
      and zero identifiers (`SubjID, GameID, Set`) in the predictive matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.features.cpc18_context import (
    build_cpc18_context_features,
)
from src.features.cpc18_temporal import (
    FORBIDDEN_CURRENT_TRIAL_COLS,
    HISTORY_WINDOWS,
    IDENTIFIER_COLS,
    TemporalPipelineError,
    assign_chronology,
    build_cpc18_temporal_features,
)

COMBINED_SCHEMA_VERSION = "cpc18_combined_v1.0.0"
FeatureMode = Literal["CONTEXT_ONLY", "HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"]
VALID_FEATURE_MODES: tuple[FeatureMode, ...] = (
    "CONTEXT_ONLY",
    "HISTORY_ONLY",
    "CONTEXT_PLUS_HISTORY",
)

COLD_START_INDICATOR_COLUMNS: tuple[str, ...] = (
    "has_prior_game_obs",
    "has_prior_subj_obs",
    "has_prior_game_feedback",
    "has_prior_subj_feedback",
)


@dataclass
class CPC18CombinedResult:
    mode: FeatureMode
    schema_version: str
    features: pd.DataFrame
    audit_metadata: pd.DataFrame
    feature_columns: list[str]
    context_columns: list[str]
    history_columns: list[str]
    cold_start_columns: list[str]


def build_cpc18_combined_features(
    df: pd.DataFrame,
    mode: FeatureMode = "CONTEXT_PLUS_HISTORY",
    windows: Sequence[int] = HISTORY_WINDOWS,
) -> CPC18CombinedResult:
    """Build combined CPC18 feature matrix for a given ablation mode."""
    if mode not in VALID_FEATURE_MODES:
        raise TemporalPipelineError(
            f"Invalid feature mode {mode!r}; expected one of {VALID_FEATURE_MODES}"
        )

    # Single canonical condition-aware chronological ordering shared across context & history
    ordered = assign_chronology(df)

    context_df = pd.DataFrame(index=ordered.index)
    history_df = pd.DataFrame(index=ordered.index)
    cold_df = pd.DataFrame(index=ordered.index)
    audit_df: pd.DataFrame

    if mode in ("CONTEXT_ONLY", "CONTEXT_PLUS_HISTORY"):
        context_df = build_cpc18_context_features(ordered).reset_index(drop=True)

    if mode in ("HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"):
        temp_res = build_cpc18_temporal_features(
            ordered, windows=windows, include_predecision_context=False
        )
        history_df = temp_res.features.reset_index(drop=True)
        audit_df = temp_res.audit_metadata.reset_index(drop=True)

        # Explicit presence indicators distinguishing "no prior observations" from "observed 0.0"
        cold_df = pd.DataFrame(
            {
                "has_prior_game_obs": (
                    history_df["prior_trial_count_game"] > 0.0
                ).astype(np.float64),
                "has_prior_subj_obs": (
                    history_df["prior_trial_count_subj"] > 0.0
                ).astype(np.float64),
                "has_prior_game_feedback": history_df["hist_displayed_payoff_mean_game"]
                .notna()
                .astype(np.float64),
                "has_prior_subj_feedback": history_df["hist_displayed_payoff_mean_subj"]
                .notna()
                .astype(np.float64),
            }
        )
    else:
        audit_cols = [
            c
            for c in (
                "SubjID",
                "GameID",
                "Set",
                "Condition",
                "chrono_phase",
                "chrono_step",
                "Order",
                "Trial",
                "block",
                "Feedback",
                "B",
            )
            if c in ordered.columns
        ]
        audit_df = ordered[audit_cols].reset_index(drop=True)

    parts: list[pd.DataFrame] = []
    if mode in ("CONTEXT_ONLY", "CONTEXT_PLUS_HISTORY"):
        parts.append(context_df)
    if mode in ("HISTORY_ONLY", "CONTEXT_PLUS_HISTORY"):
        parts.append(history_df)
        parts.append(cold_df)

    combined = pd.concat(parts, axis=1)

    leaked = set(combined.columns) & (
        set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)
    )
    if leaked:
        raise TemporalPipelineError(
            f"Forbidden column(s) leaked into combined matrix: {sorted(leaked)}"
        )

    return CPC18CombinedResult(
        mode=mode,
        schema_version=COMBINED_SCHEMA_VERSION,
        features=combined,
        audit_metadata=audit_df,
        feature_columns=list(combined.columns),
        context_columns=list(context_df.columns),
        history_columns=list(history_df.columns),
        cold_start_columns=list(cold_df.columns),
    )
