"""Single-source-of-truth CPC18 multi-schema registry & R0-eligible deduplication.

Reuses existing versioned feature builders without modifying V1/V2/V3 definitions:
    - `CONTEXT_41` (41 participant-visible context features)
    - `CONTEXT_PLUS_BEH_ECON_73` (41 context + 32 behavioural economics = 73)
    - `EXTENDED_DEDUP_106` (deduped 106-feature context+history schema)
    - `EXTENDED_DEDUP_138` (deduped 106 + 32 behavioural economics = 138)

For pure zero-history R0 (`ps == 0`) evaluation, strictly removes ALL history-dependent
and positional/smoothed-rate columns (`smoothed_choice_b_rate_*`, `chrono_phase`,
`chrono_step`, `game_order`, `trial_position`, etc.), computes SHA-256 fingerprints, and
DEDUPLICATES equivalent subsets (`R0(106) == CONTEXT_41`, `R0(138) == CONTEXT_PLUS_BEH_ECON_73`)
so redundant fits are never executed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.features.cpc18_behavioral_econ import (
    ALL_BEH_ECON_COLS,
    build_cpc18_beh_econ_features,
)
from src.features.cpc18_combined import (
    CPC18_DROPPED_DUP_COLS_106,
    build_cpc18_dedup_138_features,
)
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    build_cpc18_context_features,
)
from src.features.cpc18_temporal import (
    FORBIDDEN_CURRENT_TRIAL_COLS,
    IDENTIFIER_COLS,
    assign_chronology,
)
from src.features.feature_pipeline import validate_feature_schema_parity

ALL_CPC18_SCHEMAS: tuple[str, ...] = (
    "CONTEXT_41",
    "CONTEXT_PLUS_BEH_ECON_73",
    "EXTENDED_DEDUP_106",
    "EXTENDED_DEDUP_138",
)

# Columns that MUST NEVER enter pure zero-history R0 prediction!
R0_FORBIDDEN_HISTORY_OR_POSITION_EXACT: frozenset[str] = frozenset(
    {
        "smoothed_choice_b_rate_game",
        "smoothed_choice_b_rate_subj",
        "chrono_phase",
        "chrono_step",
        "game_order",
        "trial_position",
        "same_gamble_seen",
        "is_repeat_trial",
        "rt_prev",
        "rt_mean_prev",
    }
)

_R0_HISTORY_TOKENS: tuple[str, ...] = (
    "prior",
    "hist",
    "roll",
    "prev",
    "lag",
    "streak",
    "ema",
    "cum_",
    "forgone",
    "switched",
    "rt_",
    "observed_",
    "feedback_sum",
    "feedback_count",
    "mean_b",
    "rate_b",
    "win_rate",
    "loss_rate",
    "payoff_mean",
    "payoff_std",
    "smoothed_choice_b",
    "has_prior_",
)


def is_r0_eligible_column(name: str) -> bool:
    """Return True iff feature `name` requires zero prior participant/game history."""
    if name in FORBIDDEN_CURRENT_TRIAL_COLS or name in IDENTIFIER_COLS:
        return False
    if name in R0_FORBIDDEN_HISTORY_OR_POSITION_EXACT:
        return False
    if name in CPC18_CONTEXT_FEATURE_COLUMNS or name in ALL_BEH_ECON_COLS:
        return True
    ln = name.lower()
    return not any(tok in ln for tok in _R0_HISTORY_TOKENS)


def _schema_fingerprint(
    schema_name: str, ordered_cols: Sequence[str], r0_only: bool
) -> str:
    payload = json.dumps(
        {
            "ordered_cols": list(ordered_cols),
            "r0_only": bool(r0_only),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ResolvedCPC18Schema:
    name: str
    aliases: tuple[str, ...]
    feature_columns: tuple[str, ...]
    fingerprint: str
    r0_only: bool
    dropped_for_r0: tuple[str, ...]
    matrix: np.ndarray


def build_cpc18_schema_registry(
    raw_df: pd.DataFrame,
    *,
    requested_schemas: Sequence[str] = ALL_CPC18_SCHEMAS,
    r0_only: bool = False,
) -> tuple[list[ResolvedCPC18Schema], dict[str, Any]]:
    """Build ordered, parity-verified, deduplicated CPC18 feature matrices.

    When `r0_only=True`, strips all history-dependent & smoothed-rate columns and merges
    identical subsets (`R0(EXTENDED_DEDUP_106) == CONTEXT_41`,
    `R0(EXTENDED_DEDUP_138) == CONTEXT_PLUS_BEH_ECON_73`).
    """
    for s in requested_schemas:
        if s not in ALL_CPC18_SCHEMAS:
            raise ValueError(f"Unknown CPC18 schema {s!r}; valid: {ALL_CPC18_SCHEMAS}")

    ordered = assign_chronology(raw_df).reset_index(drop=True)
    r138 = build_cpc18_dedup_138_features(ordered)
    full_df = r138.features.reset_index(drop=True)
    ctx_cols = list(CPC18_CONTEXT_FEATURE_COLUMNS)
    missing_ctx = [c for c in ctx_cols if c not in full_df.columns]
    if missing_ctx:
        ctx_df = build_cpc18_context_features(ordered).reset_index(drop=True)
        for c in missing_ctx:
            full_df[c] = ctx_df[c]
    be_cols = list(ALL_BEH_ECON_COLS)
    missing_be = [c for c in be_cols if c not in full_df.columns]
    if missing_be:
        be_df = build_cpc18_beh_econ_features(ordered).reset_index(drop=True)
        for c in missing_be:
            full_df[c] = be_df[c]
    be_set = set(be_cols)
    cols_106 = [c for c in r138.feature_columns if c not in be_set]

    raw_col_map: dict[str, list[str]] = {
        "CONTEXT_41": ctx_cols,
        "CONTEXT_PLUS_BEH_ECON_73": ctx_cols + be_cols,
        "EXTENDED_DEDUP_106": cols_106,
        "EXTENDED_DEDUP_138": list(r138.feature_columns),
    }

    blacklist = set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)
    by_fp: dict[str, dict[str, Any]] = {}
    dedup_map: dict[str, str] = {}

    for sname in requested_schemas:
        base_cols = raw_col_map[sname]
        if r0_only:
            dup_drop = set(CPC18_DROPPED_DUP_COLS_106)
            kept = [
                c for c in base_cols if is_r0_eligible_column(c) and c not in dup_drop
            ]
            dropped = [c for c in base_cols if c not in kept]
        else:
            kept = list(base_cols)
            dropped = []
        sub_df = full_df[kept]
        ok, issues = validate_feature_schema_parity(
            sub_df,
            expected_features=kept,
            target_blacklist=blacklist,
            reject_unknown_columns=True,
        )
        if not ok:
            raise ValueError(f"Schema parity failure for {sname}: {issues}")
        fp = _schema_fingerprint(sname, kept, r0_only)
        if fp in by_fp:
            by_fp[fp]["aliases"].append(sname)
            dedup_map[sname] = by_fp[fp]["name"]
        else:
            by_fp[fp] = {
                "name": sname,
                "aliases": [sname],
                "cols": tuple(kept),
                "dropped": tuple(dropped),
                "matrix": sub_df.to_numpy(dtype=np.float32),
            }
            dedup_map[sname] = sname

    resolved = [
        ResolvedCPC18Schema(
            name=v["name"],
            aliases=tuple(v["aliases"]),
            feature_columns=v["cols"],
            fingerprint=fp,
            r0_only=r0_only,
            dropped_for_r0=v["dropped"],
            matrix=v["matrix"],
        )
        for fp, v in by_fp.items()
    ]
    report = {
        "r0_only": r0_only,
        "requested_schemas": list(requested_schemas),
        "unique_schemas_executed": [r.name for r in resolved],
        "dedup_alias_map": dedup_map,
        "schema_feature_counts": {r.name: len(r.feature_columns) for r in resolved},
        "schema_fingerprints": {r.name: r.fingerprint for r in resolved},
        "dropped_for_r0_counts": {r.name: len(r.dropped_for_r0) for r in resolved},
    }
    return resolved, report
