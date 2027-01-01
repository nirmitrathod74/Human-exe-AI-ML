"""Deterministic Twin-2K-500 (CC-BY-4.0) preprocessing, date parsing, and eligibility pipeline.

Strictly zero model fitting and zero raw participant ID exposure.
Key verified findings built directly into this module:
    - Wave 1 uses ISO `%Y-%m-%d %H:%M:%S` dates; Waves 2–4 use `%m/%d/%Y %H:%M`.
      Never sort mixed date strings directly!
    - 6 of 2,057 participants have `W3 RecordedDate < W2 RecordedDate` (min gap -1.79 days).
      Wave 1->2 and Wave 3->4 are 100% strictly ordered (2,057 / 2,057).
    - Randomized A/B experimental arms create structural missingness (e.g. Q156_1 vs Form A _1).
    - Pre-computed `wave_{1..3}_scores.csv` composites must be classified `COMPOSITE_DERIVED`
      and excluded when predicting constituent items.
    - 103 / 157 Wave 4 substantive fields are exact normalized-text repeats of Waves 1–3;
      54 non-verbatim fields default to `UNKNOWN_REQUIRES_REVIEW` until DOCX codebook sign-off.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

TWIN2K_PIPELINE_VERSION = "twin2k_prep_v1.0.0"

WAVE_DATE_FORMATS: dict[int, str] = {
    1: "%Y-%m-%d %H:%M:%S",
    2: "%m/%d/%Y %H:%M",
    3: "%m/%d/%Y %H:%M",
    4: "%m/%d/%Y %H:%M",
}

ResponseStatus = Literal[
    "NOT_ASKED_STRUCTURAL",
    "ASKED_MISSING_RESPONSE",
    "INVALID_RESPONSE",
    "OBSERVED_RESPONSE",
    "NOT_APPLICABLE",
]

TargetFamily = Literal[
    "NEW_QUESTION",
    "REPEATED_QUESTION",
    "REFRAMED_QUESTION",
    "COMPOSITE_DERIVED",
    "UNKNOWN_REQUIRES_REVIEW",
]

METADATA_COLS: frozenset[str] = frozenset(
    {
        "TWIN_ID",
        "StartDate",
        "EndDate",
        "Status",
        "Progress",
        "Duration (in seconds)",
        "Finished",
        "RecordedDate",
        "ResponseId",
        "DistributionChannel",
        "UserLanguage",
    }
)

# Verified Phase 01.5.0.3B: all 54 non-verbatim Wave 4 columns resolved!
W4_ARM_ASSIGNMENT_COLS: frozenset[str] = frozenset(
    {
        "base_rate",
        "outcome_bias",
        "sunk_cost",
        "Allais",
        "disease",
        "linda",
        "african",
        "redwood",
        "absolute",
        "Myside",
        "less_is_more",
        "Thaler",
        "matching",
    }
)
W4_PIPED_EMBEDDED_COLS: frozenset[str] = frozenset({"randDollarsString_test"})
W4_Q295_REPEATED_LOOP_COLS: frozenset[str] = frozenset(
    {f"{i}_Q295" for i in range(1, 41)}
)
# Verified: 103 exact repeats + 40 renamed W3 choice-loop repeats + 13 arm flags + 1 piped string = 157 (0 new questions!)
W4_VERIFIED_NEW_QUESTION_COUNT = 0


def parse_wave_dates(
    series: pd.Series, *, wave: int
) -> tuple[pd.Series, dict[str, int]]:
    """Parse wave timestamps using explicit documented format (never naive string sort)."""
    if wave not in WAVE_DATE_FORMATS:
        raise ValueError(f"Unsupported wave={wave!r}; expected 1..4.")
    fmt = WAVE_DATE_FORMATS[wave]
    parsed = pd.to_datetime(series, format=fmt, errors="coerce")
    n_invalid = int(parsed.isna().sum())
    stats = {
        "wave": wave,
        "total": len(series),
        "parsed_ok": len(series) - n_invalid,
        "invalid_or_ambiguous": n_invalid,
    }
    return parsed, stats


def check_participant_wave_chronology(
    dates_by_wave: dict[int, pd.Series],
) -> dict[str, object]:
    """Verify aggregate participant-wave monotonicity WITHOUT exposing participant IDs."""
    comb = pd.DataFrame({w: dates_by_wave[w] for w in sorted(dates_by_wave)})
    n_total = len(comb)
    w1_lt_w2 = (
        (comb[1] < comb[2])
        if (1 in comb and 2 in comb)
        else pd.Series(True, index=comb.index)
    )
    w2_lt_w3 = (
        (comb[2] < comb[3])
        if (2 in comb and 3 in comb)
        else pd.Series(True, index=comb.index)
    )
    w3_lt_w4 = (
        (comb[3] < comb[4])
        if (3 in comb and 4 in comb)
        else pd.Series(True, index=comb.index)
    )
    all_ok = w1_lt_w2 & w2_lt_w3 & w3_lt_w4 & comb.notna().all(axis=1)
    return {
        "total_participants": n_total,
        "w1_lt_w2_count": int(w1_lt_w2.sum()),
        "w2_lt_w3_count": int(w2_lt_w3.sum()),
        "w3_lt_w4_count": int(w3_lt_w4.sum()),
        "w2_w3_inversion_count": int((~w2_lt_w3).sum()),
        "all_strictly_ordered_count": int(all_ok.sum()),
        "eligible_strict_chrono_mask": all_ok.to_numpy(dtype=bool),
    }


def classify_response_status(
    value: object,
    *,
    was_asked: bool,
    applicable: bool = True,
    valid_range: tuple[float, float] | None = None,
) -> ResponseStatus:
    """Distinguish structural A/B arm missingness from unanswered or invalid responses."""
    if not applicable:
        return "NOT_APPLICABLE"
    if not was_asked:
        return "NOT_ASKED_STRUCTURAL"
    if (
        value is None
        or (isinstance(value, float) and np.isnan(value))
        or str(value).strip() == ""
    ):
        return "ASKED_MISSING_RESPONSE"
    if valid_range is not None:
        try:
            num = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "INVALID_RESPONSE"
        if not np.isfinite(num) or num < valid_range[0] or num > valid_range[1]:
            return "INVALID_RESPONSE"
    return "OBSERVED_RESPONSE"


def classify_wave4_target_families(
    w13_question_texts: Sequence[str],
    w4_col_to_text: dict[str, str],
    *,
    composite_col_names: set[str] | frozenset[str] = frozenset(),
    verified_new_cols: set[str] | frozenset[str] = frozenset(),
    verified_reframed_cols: set[str] | frozenset[str] = frozenset(),
) -> dict[str, TargetFamily]:
    """Conservatively classify Wave 4 columns for eligibility separation.

    Defaults any non-verbatim column NOT explicitly verified in the official DOCX
    codebook to `UNKNOWN_REQUIRES_REVIEW` (excluded from new-question prediction!).
    """
    norm_w13 = {
        " ".join(str(t).lower().split()) for t in w13_question_texts if str(t).strip()
    }
    result: dict[str, TargetFamily] = {}
    for col, txt in w4_col_to_text.items():
        if col in METADATA_COLS:
            continue
        if col in composite_col_names:
            result[col] = "COMPOSITE_DERIVED"
            continue
        if col in verified_new_cols:
            result[col] = "NEW_QUESTION"
            continue
        if col in verified_reframed_cols:
            result[col] = "REFRAMED_QUESTION"
            continue
        norm_t = " ".join(str(txt).lower().split())
        if norm_t and norm_t in norm_w13:
            result[col] = "REPEATED_QUESTION"
        else:
            result[col] = "UNKNOWN_REQUIRES_REVIEW"
    return result


def build_wave_eligibility_paths(
    target_families: dict[str, TargetFamily],
    *,
    arm_identifier_cols: set[str] | frozenset[str] = frozenset(),
) -> dict[str, list[str]]:
    """Return separated target column lists for the 3 valid modeling tasks.

    Excludes experimental-arm identifiers from predictive feature sets by default.
    """
    new_q = sorted(
        c
        for c, f in target_families.items()
        if f == "NEW_QUESTION" and c not in arm_identifier_cols
    )
    retest = sorted(
        c
        for c, f in target_families.items()
        if f == "REPEATED_QUESTION" and c not in arm_identifier_cols
    )
    longit = sorted(
        c
        for c, f in target_families.items()
        if f in ("NEW_QUESTION", "REPEATED_QUESTION", "REFRAMED_QUESTION")
        and c not in arm_identifier_cols
    )
    excluded = sorted(
        c
        for c, f in target_families.items()
        if f in ("COMPOSITE_DERIVED", "UNKNOWN_REQUIRES_REVIEW")
        or c in arm_identifier_cols
    )
    return {
        "new_question_prediction": new_q,
        "test_retest_prediction": retest,
        "longitudinal_behavioural_analysis": longit,
        "excluded_from_new_question": excluded,
    }


def detect_training_fold_constants(df_train: pd.DataFrame) -> list[str]:
    """Identify constant columns strictly inside a training fold (never globally)."""
    return [c for c in df_train.columns if df_train[c].nunique(dropna=True) <= 1]


W3_PIPED_EXCLUDE_COLS: frozenset[str] = frozenset({"randDollars", "randDollarsString"})


def normalize_twin_binary_choice(series: pd.Series) -> pd.Series:
    """Coerce mixed Qualtrics strings ('1'/'1.0'/'2'/'2.0') strictly to binary {0, 1}."""
    num = pd.to_numeric(series, errors="coerce")
    uniq = sorted(int(v) for v in num.dropna().unique().tolist())
    if uniq != [1, 2]:
        raise ValueError(f"Expected Twin binary choice values [1, 2], found {uniq!r}")
    return (num - 1.0).astype("Int64")


def load_twin2k_longitudinal_choice_bundle(
    data_dir: str | object,
    *,
    strict_chronology: bool = True,
) -> dict[str, object]:
    """Load strictly Wave 1–2 evidence -> Wave 3 40 binary choices (NEVER reads Wave 4!).

    Excludes:
        - `METADATA_COLS` and `TWIN_ID` from predictive features (IDs kept solely for grouping).
        - `wave_{1,2}_scores.csv` composite columns (prevents target-derived score leakage).
        - `W4_ARM_ASSIGNMENT_COLS` and `W3_PIPED_EXCLUDE_COLS`.
        - The 6 participants with `W3 < W2` timestamp ordering when `strict_chronology=True`.
    """
    from pathlib import Path

    base = Path(str(data_dir))
    waves: dict[int, pd.DataFrame] = {}
    for w in (1, 2, 3):
        df = pd.read_csv(base / f"wave_{w}_numbers_anonymized.csv", low_memory=False)
        waves[w] = df.iloc[2:].copy().reset_index(drop=True)

    # Align common participants & enforce strict W1 < W2 < W3 chronology
    merged = waves[1][["TWIN_ID", "RecordedDate"]].rename(
        columns={"RecordedDate": "w1_r"}
    )
    for w in (2, 3):
        merged = merged.merge(
            waves[w][["TWIN_ID", "RecordedDate"]].rename(
                columns={"RecordedDate": f"w{w}_r"}
            ),
            on="TWIN_ID",
            how="inner",
        )
    dates = {w: parse_wave_dates(merged[f"w{w}_r"], wave=w)[0] for w in (1, 2, 3)}
    chrono = check_participant_wave_chronology(dates)
    keep_mask = (
        chrono["eligible_strict_chrono_mask"]
        if strict_chronology
        else np.ones(len(merged), dtype=bool)
    )
    eligible_ids = merged.loc[keep_mask, "TWIN_ID"].reset_index(drop=True)

    # Exclude composite score columns from W1/W2 evidence
    composite_excluded: list[str] = []
    for w in (1, 2):
        sp = base / f"wave_{w}_scores.csv"
        if sp.exists():
            sc_cols = [c for c in pd.read_csv(sp, nrows=0).columns if c != "TWIN_ID"]
            composite_excluded.extend(f"w{w}_{c}" for c in sc_cols)

    # Build W1-W2 feature matrix (strictly excluding IDs, metadata, arm flags, piped strings)
    ban_cols = (
        set(METADATA_COLS) | set(W4_ARM_ASSIGNMENT_COLS) | set(W3_PIPED_EXCLUDE_COLS)
    )
    x_parts = []
    feature_cols: list[str] = []
    for w in (1, 2):
        wdf = waves[w].set_index("TWIN_ID").loc[eligible_ids].reset_index(drop=True)
        keep_c = [c for c in wdf.columns if c not in ban_cols]
        pref = wdf[keep_c].add_prefix(f"w{w}_")
        x_parts.append(pref)
        feature_cols.extend(list(pref.columns))
    X = pd.concat(x_parts, axis=1)

    # Build W3 40 binary choice targets (strictly NO Wave 4!)
    w3_df = waves[3].set_index("TWIN_ID").loc[eligible_ids].reset_index(drop=True)
    target_cols = sorted(
        [c for c in w3_df.columns if "choice questions" in c],
        key=lambda s: int(s.split("_")[0]),
    )
    Y = pd.DataFrame({c: normalize_twin_binary_choice(w3_df[c]) for c in target_cols})
    missing_targets = int(Y.isna().sum().sum())
    return {
        "X_evidence_w12": X,
        "Y_targets_w3": Y,
        "group_ids": eligible_ids,  # ONLY for GroupKFold; never passed into models!
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "question_families": target_cols,  # 40 distinct question stems verified
        "composites_excluded_count": len(composite_excluded),
        "n_participants_common": int(chrono["total_participants"]),
        "n_participants_eligible": len(eligible_ids),
        "n_excluded_w2_w3_inversions": int(chrono["w2_w3_inversion_count"]),
        "n_missing_target_cells": missing_targets,
        "wave4_loaded": False,
        "protocols": [
            "unseen_users_known_question_families",
            "unseen_users_unseen_question_families",
        ],
    }


def check_twin_question_attribute_sufficiency(
    question_attr_df: pd.DataFrame | None,
    *,
    min_meaningful_cols: int = 2,
) -> tuple[bool, str]:
    """Verify legitimate shared pre-decision question attributes exist for unseen-question eval.

    Explicitly blocks unseen-question generalization when only bare question IDs or
    unparsed identical `[Field-2]` Qualtrics templates are available.
    """
    if question_attr_df is None or question_attr_df.empty:
        return (
            False,
            (
                "BLOCKED: Twin-2K-500 local Wave 3 CSVs do not expose decoded per-item "
                "product category (`[Field-2]`) or per-item price attributes across the 40 "
                "grocery choice columns (all 40 column headers share 1 identical template). "
                "Unseen-question generalization is blocked to prevent using question IDs as shortcuts."
            ),
        )
    non_id_cols = [
        c
        for c in question_attr_df.columns
        if c not in ("question_id", "question_family_id", "target_col")
    ]
    informative = [
        c for c in non_id_cols if question_attr_df[c].nunique(dropna=True) > 1
    ]
    if len(informative) < min_meaningful_cols:
        return (
            False,
            (
                f"BLOCKED: Only {len(informative)} informative shared question attribute(s) "
                f"found (minimum required: {min_meaningful_cols})."
            ),
        )
    return True, f"OK: {len(informative)} informative question attributes available."


def build_twin2k_40_item_panel(
    bundle: dict[str, object],
    *,
    question_attr_df: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Build complete long-format participant x 40-question panel (zero first-item fallback!).

    Preserves pseudonymous grouping IDs (`participant_group_id`, `question_family_id`)
    STRICTLY outside predictive feature matrices. Wave 4 is never read.
    """
    X_w12 = bundle["X_evidence_w12"]
    Y_w3 = bundle["Y_targets_w3"]
    group_ids = bundle["group_ids"]
    target_cols: list[str] = list(bundle["target_cols"])  # type: ignore[arg-type]
    assert isinstance(X_w12, pd.DataFrame) and isinstance(Y_w3, pd.DataFrame)
    assert isinstance(group_ids, pd.Series)

    n_u = len(group_ids)
    n_q = len(target_cols)
    if n_q == 0:
        raise ValueError(
            "Twin-2K-500 longitudinal bundle contains zero target columns."
        )

    # Coerce W1-W2 features to numeric float32 (IDs never present!)
    x_num = X_w12.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y_mat = Y_w3[target_cols].to_numpy(dtype=np.float64)

    part_ids = np.repeat(np.arange(n_u, dtype=np.int64), n_q)
    q_ids = np.tile(np.arange(n_q, dtype=np.int64), n_u)
    y_flat = y_mat.reshape(-1)
    avail_flat = np.isfinite(y_flat)
    y_int = np.where(avail_flat, y_flat, 0.0).astype(np.int8)

    attr_ok, attr_reason = check_twin_question_attribute_sufficiency(question_attr_df)

    return {
        "n_participants": n_u,
        "n_questions": n_q,
        "n_potential_obs": n_u * n_q,
        "n_available_obs": int(avail_flat.sum()),
        "n_missing_obs": int((~avail_flat).sum()),
        "target_cols": target_cols,
        "feature_cols_w12": list(X_w12.columns),
        "X_participant_matrix": x_num,
        "participant_group_ids": part_ids,
        "question_family_ids": q_ids,
        "target_binary": y_int,
        "target_available": avail_flat,
        "unseen_question_allowed": attr_ok,
        "unseen_question_status": attr_reason,
        "wave4_loaded": bool(bundle.get("wave4_loaded", False)),
        "protocols": {
            "unseen_participant_known_question": "ELIGIBLE",
            "known_participant_unseen_question": "ELIGIBLE" if attr_ok else "BLOCKED",
            "unseen_participant_unseen_question_family": "ELIGIBLE"
            if attr_ok
            else "BLOCKED",
        },
    }
