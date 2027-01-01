"""Centralized, versioned feature contract and safe candidate loader for UCI 697 Student Success.

Strictly separates prediction horizons and blocks post-admission leakage:
    - `pre_enrollment` (`ADMISSION_STRICT_18`): 18 features verifiably available
      at or before initial enrollment. Excludes ALL 1st- and 2nd-semester curricular
      unit features, `Tuition fees up to date`, `Debtor`, and 4 timing-uncertain
      variables (`Scholarship holder`, `Unemployment rate`, `Inflation rate`, `GDP`).
    - `post_first_semester` (`SEMESTER_1_STRICT_28`): 28 features verifiably available
      after completing the 1st semester. Adds 6 1st-semester curricular unit features
      plus the 4 cohort/scholarship fields while strictly excluding ALL 2nd-semester
      features, `Tuition fees up to date`, and `Debtor`.

Intended-use notice:
    Portuguese higher-education administrative dataset (CC BY 4.0). Research /
    candidate evaluation ONLY. MUST NOT be used for automated educational
    eligibility, admission, financial-aid, or disciplinary decisions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError
from src.utils.reproducibility import sha256_file

UCI_CONTRACT_VERSION = "uci_student_contract_v1.0.0"
UCI_DATASET_ID = "uci_student_success_697"
UCI_LICENSE = "CC-BY-4.0"
UCI_TARGET_COL = "Target"
UCI_CLASSES: tuple[str, ...] = ("Dropout", "Enrolled", "Graduate")

UCIHorizon = Literal["pre_enrollment", "post_first_semester"]

UCI_CATEGORICAL_COLS: tuple[str, ...] = (
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
)

UCI_POST_ADMISSION_FORBIDDEN_COLS: tuple[str, ...] = (
    "Tuition fees up to date",
    "Debtor",
)

UCI_UNCERTAIN_AT_ADMISSION_COLS: tuple[str, ...] = (
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)

UCI_FIRST_SEMESTER_COLS: tuple[str, ...] = (
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
)

UCI_SECOND_SEMESTER_COLS: tuple[str, ...] = (
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
)

UCI_TARGET_DERIVED_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "target",
    "dropout",
    "graduate",
    "final_outcome",
    "outcome_label",
)

UCI_SENSITIVE_ATTRIBUTES: tuple[str, ...] = (
    "Gender",
    "Age at enrollment",
    "Marital status",
    "Nacionality",
    "International",
    "Displaced",
    "Educational special needs",
)

# Exact ordered allowlists (verified against UCI 697 data.csv and Phase 01.5.0.3A.2/3B/3C contracts)
UCI_ADMISSION_STRICT_18_FEATURES: tuple[str, ...] = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Gender",
    "Age at enrollment",
    "International",
)

UCI_SEMESTER_1_STRICT_28_FEATURES: tuple[str, ...] = (
    *UCI_ADMISSION_STRICT_18_FEATURES,
    "Scholarship holder",
    *UCI_FIRST_SEMESTER_COLS,
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)

UCI_HORIZON_ALLOWLISTS: dict[UCIHorizon, tuple[str, ...]] = {
    "pre_enrollment": UCI_ADMISSION_STRICT_18_FEATURES,
    "post_first_semester": UCI_SEMESTER_1_STRICT_28_FEATURES,
}

# Known historical unsafe artifacts explicitly blocked from supported loading paths
UCI_HISTORICAL_UNSAFE_SHA256: frozenset[str] = frozenset(
    {
        "b69668ed54c15f79f8366e44055142f0c0105860a45b616896f837bb6485cf95",
    }
)
UCI_HISTORICAL_UNSAFE_FILENAMES: frozenset[str] = frozenset(
    {
        "uci_student_first_sem_lgb.joblib",
    }
)

# Coarse numeric range checks covering legitimate UCI 697 domain bounds (generous safety margins)
UCI_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "Application order": (0.0, 9.0),
    "Previous qualification (grade)": (0.0, 200.0),
    "Admission grade": (0.0, 200.0),
    "Displaced": (0.0, 1.0),
    "Educational special needs": (0.0, 1.0),
    "Gender": (0.0, 1.0),
    "Scholarship holder": (0.0, 1.0),
    "Age at enrollment": (15.0, 90.0),
    "International": (0.0, 1.0),
    "Daytime/evening attendance": (0.0, 1.0),
    "Curricular units 1st sem (credited)": (0.0, 60.0),
    "Curricular units 1st sem (enrolled)": (0.0, 60.0),
    "Curricular units 1st sem (evaluations)": (0.0, 100.0),
    "Curricular units 1st sem (approved)": (0.0, 60.0),
    "Curricular units 1st sem (grade)": (0.0, 20.0),
    "Curricular units 1st sem (without evaluations)": (0.0, 60.0),
    "Unemployment rate": (-5.0, 50.0),
    "Inflation rate": (-20.0, 50.0),
    "GDP": (-30.0, 30.0),
}

UCI_LIMITATIONS: tuple[str, ...] = (
    "Portuguese higher-education administrative dataset (CC BY 4.0); NOT generalizable to Indian students, working adults, or non-academic populations without local validation.",
    "Candidate research evaluation model only; NOT approved for production or commercial use.",
    "MUST NOT be used for automated educational eligibility, admission, scholarship, or disciplinary decisions.",
    "`Enrolled` class is transient and substantially harder to separate from `Dropout`/`Graduate`.",
    "Demographic attributes (`Gender`, `Age at enrollment`, `Marital status`, `Nacionality`, `International`, `Displaced`, `Educational special needs`) carry fairness risks and require subgroup monitoring.",
)

# Complete 36-feature availability metadata (excluding Target)
UCI_FEATURE_AVAILABILITY_TABLE: tuple[dict[str, Any], ...] = (
    {
        "column": "Marital status",
        "dtype": "int64 (cat)",
        "meaning": "Coded marital status at enrollment",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Application mode",
        "dtype": "int64 (cat)",
        "meaning": "Coded admission application channel",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Application order",
        "dtype": "int64",
        "meaning": "Order of course choice (0-9)",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Course",
        "dtype": "int64 (cat)",
        "meaning": "Degree program code",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Daytime/evening attendance",
        "dtype": "int64 (bin/cat)",
        "meaning": "1=daytime, 0=evening schedule",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Previous qualification",
        "dtype": "int64 (cat)",
        "meaning": "Prior education code",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Previous qualification (grade)",
        "dtype": "float64",
        "meaning": "Prior education grade (0-200 scale)",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Nacionality",
        "dtype": "int64 (cat)",
        "meaning": "Coded nationality",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Mother's qualification",
        "dtype": "int64 (cat)",
        "meaning": "Coded mother's education",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (SES proxy)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Father's qualification",
        "dtype": "int64 (cat)",
        "meaning": "Coded father's education",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (SES proxy)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Mother's occupation",
        "dtype": "int64 (cat)",
        "meaning": "Coded mother's occupation",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (SES proxy)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Father's occupation",
        "dtype": "int64 (cat)",
        "meaning": "Coded father's occupation",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (SES proxy)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Admission grade",
        "dtype": "float64",
        "meaning": "Institution admission grade (0-200 scale)",
        "earliest_availability": "at_admission",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Displaced",
        "dtype": "int64 (bin)",
        "meaning": "Student living away from home (0/1)",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Educational special needs",
        "dtype": "int64 (bin)",
        "meaning": "Registered special needs indicator (0/1)",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Debtor",
        "dtype": "int64 (bin)",
        "meaning": "Outstanding debt flag (0/1)",
        "earliest_availability": "post_enrollment_administrative_unclear",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_POST_ADMISSION_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Tuition fees up to date",
        "dtype": "int64 (bin)",
        "meaning": "Tuition payment current flag (0/1)",
        "earliest_availability": "post_enrollment_administrative_unclear",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_POST_ADMISSION_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Gender",
        "dtype": "int64 (bin)",
        "meaning": "Binary gender code (0/1)",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Scholarship holder",
        "dtype": "int64 (bin)",
        "meaning": "Scholarship indicator (0/1)",
        "earliest_availability": "uncertain_may_be_post_enrollment",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "MEDIUM_TIMING_UNCERTAIN",
        "allowed_horizons": ["post_first_semester"],
        "decision": "EXCLUDE_PRE_ENROLLMENT_INCLUDE_SEM1",
    },
    {
        "column": "Age at enrollment",
        "dtype": "int64",
        "meaning": "Student age in years at enrollment",
        "earliest_availability": "at_enrollment",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "International",
        "dtype": "int64 (bin)",
        "meaning": "International student indicator (0/1)",
        "earliest_availability": "at_application",
        "pre_enrollment": True,
        "post_sem1": True,
        "outcome_risk": "none_direct (sensitive)",
        "allowed_horizons": ["pre_enrollment", "post_first_semester"],
        "decision": "INCLUDE_BOTH",
    },
    {
        "column": "Curricular units 1st sem (credited)",
        "dtype": "int64",
        "meaning": "1st-sem credited units",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 1st sem (enrolled)",
        "dtype": "int64",
        "meaning": "1st-sem enrolled units",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 1st sem (evaluations)",
        "dtype": "int64",
        "meaning": "1st-sem evaluations taken",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 1st sem (approved)",
        "dtype": "int64",
        "meaning": "1st-sem units passed",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 1st sem (grade)",
        "dtype": "float64",
        "meaning": "1st-sem mean grade (0-20)",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 1st sem (without evaluations)",
        "dtype": "int64",
        "meaning": "1st-sem units without evaluation",
        "earliest_availability": "after_first_semester",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "FUTURE_FOR_PRE_ENROLLMENT",
        "allowed_horizons": ["post_first_semester"],
        "decision": "SEM1_ONLY",
    },
    {
        "column": "Curricular units 2nd sem (credited)",
        "dtype": "int64",
        "meaning": "2nd-sem credited units",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Curricular units 2nd sem (enrolled)",
        "dtype": "int64",
        "meaning": "2nd-sem enrolled units",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Curricular units 2nd sem (evaluations)",
        "dtype": "int64",
        "meaning": "2nd-sem evaluations taken",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Curricular units 2nd sem (approved)",
        "dtype": "int64",
        "meaning": "2nd-sem units passed",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Curricular units 2nd sem (grade)",
        "dtype": "float64",
        "meaning": "2nd-sem mean grade (0-20)",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Curricular units 2nd sem (without evaluations)",
        "dtype": "int64",
        "meaning": "2nd-sem units without evaluation",
        "earliest_availability": "after_second_semester",
        "pre_enrollment": False,
        "post_sem1": False,
        "outcome_risk": "HIGH_FUTURE_SEMESTER_LEAKAGE",
        "allowed_horizons": [],
        "decision": "EXCLUDE_ALL_STRICT",
    },
    {
        "column": "Unemployment rate",
        "dtype": "float64",
        "meaning": "Cohort unemployment rate (%)",
        "earliest_availability": "uncertain_cohort_macro_timing",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "LOW_MEDIUM_TIMING_UNCERTAIN",
        "allowed_horizons": ["post_first_semester"],
        "decision": "EXCLUDE_PRE_ENROLLMENT_INCLUDE_SEM1",
    },
    {
        "column": "Inflation rate",
        "dtype": "float64",
        "meaning": "Cohort inflation rate (%)",
        "earliest_availability": "uncertain_cohort_macro_timing",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "LOW_MEDIUM_TIMING_UNCERTAIN",
        "allowed_horizons": ["post_first_semester"],
        "decision": "EXCLUDE_PRE_ENROLLMENT_INCLUDE_SEM1",
    },
    {
        "column": "GDP",
        "dtype": "float64",
        "meaning": "Cohort GDP growth rate (%)",
        "earliest_availability": "uncertain_cohort_macro_timing",
        "pre_enrollment": False,
        "post_sem1": True,
        "outcome_risk": "LOW_MEDIUM_TIMING_UNCERTAIN",
        "allowed_horizons": ["post_first_semester"],
        "decision": "EXCLUDE_PRE_ENROLLMENT_INCLUDE_SEM1",
    },
)


class UCILeakageError(ValueError):
    """Raised when forbidden, target-derived, or future-horizon features are supplied."""


def get_horizon_features(horizon: str) -> tuple[str, ...]:
    """Return exact ordered feature allowlist for a validated UCI horizon."""
    if horizon not in UCI_HORIZON_ALLOWLISTS:
        raise SchemaCompatibilityError(
            f"Unsupported UCI prediction horizon: {horizon!r}. "
            f"Expected one of {sorted(UCI_HORIZON_ALLOWLISTS)}."
        )
    return UCI_HORIZON_ALLOWLISTS[horizon]  # type: ignore[index]


def compute_uci_schema_checksum(horizon: str) -> str:
    """Deterministic SHA-256 checksum binding contract version, horizon, classes, and exact column order."""
    payload = {
        "contract_version": UCI_CONTRACT_VERSION,
        "dataset_id": UCI_DATASET_ID,
        "horizon": horizon,
        "classes": list(UCI_CLASSES),
        "features": list(get_horizon_features(horizon)),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_uci_input_dataframe(
    df: pd.DataFrame,
    horizon: str,
    *,
    allow_missing_values: bool = False,
) -> pd.DataFrame:
    """Validate and deterministically reorder inputs for a UCI prediction horizon.

    Fails closed on:
        - Unknown prediction horizon.
        - Target or target-derived columns.
        - Forbidden post-admission columns (`Tuition fees up to date`, `Debtor`).
        - Future-semester columns (1st/2nd sem for `pre_enrollment`; 2nd sem for `post_first_semester`).
        - Extra unexpected columns or missing required columns.
        - Non-numeric / boolean / non-finite / out-of-range values.
    """
    allowed = get_horizon_features(horizon)
    allowed_set = set(allowed)
    cols = [str(c) for c in df.columns]
    if len(cols) != len(set(cols)):
        raise SchemaCompatibilityError("Duplicate column names detected in UCI input.")

    # 1. Target / target-derived check
    for col in cols:
        low = col.strip().lower()
        if col == UCI_TARGET_COL or any(
            tok in low for tok in UCI_TARGET_DERIVED_FORBIDDEN_TOKENS
        ):
            raise UCILeakageError(f"Target or target-derived column forbidden: {col!r}")

    # 2. Forbidden post-admission columns
    bad_post = [c for c in cols if c in UCI_POST_ADMISSION_FORBIDDEN_COLS]
    if bad_post:
        raise UCILeakageError(
            f"Post-admission leaky column(s) forbidden for horizon {horizon!r}: {bad_post}"
        )

    # 3. Future-semester leakage check
    bad_sem2 = [c for c in cols if "2nd sem" in c.lower()]
    if bad_sem2:
        raise UCILeakageError(
            f"2nd-semester future column(s) forbidden for horizon {horizon!r}: {bad_sem2}"
        )
    if horizon == "pre_enrollment":
        bad_sem1 = [c for c in cols if "1st sem" in c.lower()]
        if bad_sem1:
            raise UCILeakageError(
                f"1st-semester future column(s) forbidden for horizon 'pre_enrollment': {bad_sem1}"
            )
        bad_unc = [c for c in cols if c in UCI_UNCERTAIN_AT_ADMISSION_COLS]
        if bad_unc:
            raise UCILeakageError(
                f"Timing-uncertain column(s) forbidden for horizon 'pre_enrollment': {bad_unc}"
            )

    # 4. Exact allowlist check (no extras, no missing)
    extra = sorted(set(cols) - allowed_set)
    if extra:
        raise SchemaCompatibilityError(
            f"Unexpected extra column(s) for UCI horizon {horizon!r}: {extra}"
        )
    missing = [c for c in allowed if c not in cols]
    if missing:
        raise SchemaCompatibilityError(
            f"Missing required column(s) for UCI horizon {horizon!r}: {missing}"
        )

    if df.empty:
        raise SchemaCompatibilityError(
            "UCI input DataFrame must contain at least 1 row."
        )

    # 5. Deterministic column order + type/finiteness/range checks
    ordered = df[list(allowed)].copy()
    for col in allowed:
        series = ordered[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(
            series
        ):
            raise SchemaCompatibilityError(
                f"Invalid dtype for UCI column {col!r}: expected numeric (non-bool), got {series.dtype}."
            )
        vals = series.to_numpy(dtype=np.float64)
        if bool(np.isinf(vals).any()):
            raise SchemaCompatibilityError(
                f"Non-finite (inf) value detected in UCI column {col!r}."
            )
        if not allow_missing_values and bool(np.isnan(vals).any()):
            raise SchemaCompatibilityError(
                f"Missing (NaN) value detected in UCI column {col!r}."
            )
        if col in UCI_VALUE_BOUNDS:
            lo, hi = UCI_VALUE_BOUNDS[col]
            fin = vals[np.isfinite(vals)]
            if len(fin) > 0 and (bool((fin < lo).any()) or bool((fin > hi).any())):
                raise SchemaCompatibilityError(
                    f"Value out of allowed bounds [{lo}, {hi}] in UCI column {col!r}."
                )
    return ordered


@dataclass(frozen=True)
class UCICandidatePredictor:
    """Integrity-verified, horizon-locked local inference wrapper for clean UCI candidates."""

    model_id: str
    horizon: UCIHorizon
    schema_sha256: str
    artifact_sha256: str
    features: tuple[str, ...]
    classes: tuple[str, ...]
    pipeline: Any

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Validate strict horizon schema, run deterministic inference, and verify probabilities."""
        ordered = validate_uci_input_dataframe(df, self.horizon)
        proba = np.asarray(self.pipeline.predict_proba(ordered), dtype=np.float64)
        if proba.shape != (len(ordered), len(self.classes)):
            raise RuntimeError(
                f"Unexpected probability shape {proba.shape}, expected {(len(ordered), len(self.classes))}."
            )
        if not bool(np.all(np.isfinite(proba))):
            raise RuntimeError("UCI predictor returned non-finite probabilities.")
        if bool((proba < -1e-9).any()) or bool((proba > 1.0 + 1e-9).any()):
            raise RuntimeError("UCI predictor returned probabilities outside [0, 1].")
        row_sums = proba.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-5):
            raise RuntimeError("UCI predictor class probabilities do not sum to 1.0.")
        return np.clip(proba, 0.0, 1.0)

    def predict_records(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        proba = self.predict_proba_df(df)
        out: list[dict[str, Any]] = []
        for row_p in proba:
            idx = int(np.argmax(row_p))
            out.append(
                {
                    "model_id": self.model_id,
                    "prediction_horizon": self.horizon,
                    "predicted_class": self.classes[idx],
                    "probabilities": {
                        cls: round(float(row_p[i]), 6)
                        for i, cls in enumerate(self.classes)
                    },
                    "commercial_eligible": False,
                    "automated_decision_allowed": False,
                }
            )
        return out


def _is_confined(path: Path, allowed_root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(allowed_root.resolve(strict=False))
        return True
    except ValueError:
        return False


def load_uci_candidate_artifact(
    artifact_path: Path,
    *,
    expected_horizon: str,
    expected_sha256: str,
    expected_schema_sha256: str | None = None,
    allowed_root: Path | None = None,
) -> UCICandidatePredictor:
    """Safely load a trusted local UCI candidate artifact after integrity & leakage checks.

    Never loads arbitrary uploaded files, never loads historical unsafe 30-feature artifacts,
    never silently substitutes a different prediction horizon, and verifies SHA-256 BEFORE
    calling `joblib.load()`.
    """
    allowed_features = get_horizon_features(expected_horizon)
    target_schema_sha = expected_schema_sha256 or compute_uci_schema_checksum(
        expected_horizon
    )
    if target_schema_sha != compute_uci_schema_checksum(expected_horizon):
        raise SchemaCompatibilityError(
            f"Expected schema SHA-256 does not match contract for horizon {expected_horizon!r}."
        )

    if artifact_path.name in UCI_HISTORICAL_UNSAFE_FILENAMES:
        raise UCILeakageError(
            f"Refusing to load historical unsafe UCI artifact: {artifact_path.name}"
        )
    if expected_sha256.lower() in UCI_HISTORICAL_UNSAFE_SHA256:
        raise UCILeakageError(
            "Refusing to load artifact matching historical unsafe UCI SHA-256."
        )
    if artifact_path.is_symlink():
        raise ArtifactIntegrityError(f"Symlink artifact path rejected: {artifact_path}")
    if allowed_root is not None and not _is_confined(artifact_path, allowed_root):
        raise ArtifactIntegrityError(
            f"Artifact path escapes approved root {allowed_root}: {artifact_path}"
        )
    if not artifact_path.exists() or not artifact_path.is_file():
        raise ArtifactIntegrityError(f"UCI artifact not found: {artifact_path}")
    if artifact_path.suffix.lower() != ".joblib":
        raise ArtifactIntegrityError(
            f"Unsupported UCI serializer extension: {artifact_path.suffix}"
        )
    if artifact_path.stat().st_size == 0:
        raise ArtifactIntegrityError(f"UCI artifact is empty: {artifact_path}")

    actual_sha = sha256_file(artifact_path)
    if actual_sha.lower() in UCI_HISTORICAL_UNSAFE_SHA256:
        raise UCILeakageError(
            "Refusing to deserialize historical unsafe 30-feature UCI artifact (SHA-256 blocked)."
        )
    if actual_sha.lower() != expected_sha256.lower():
        raise ArtifactIntegrityError(
            f"UCI artifact SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    bundle = joblib.load(artifact_path)
    if not isinstance(bundle, dict):
        raise ArtifactIntegrityError("UCI artifact payload must be a dict.")
    for req_key in (
        "model_id",
        "prediction_horizon",
        "schema_sha256",
        "features",
        "classes",
        "pipeline",
    ):
        if req_key not in bundle:
            raise ArtifactIntegrityError(f"UCI artifact missing key: {req_key!r}")

    if bundle["prediction_horizon"] != expected_horizon:
        raise SchemaCompatibilityError(
            f"UCI horizon mismatch: expected {expected_horizon!r}, artifact has {bundle['prediction_horizon']!r}."
        )
    art_features = tuple(str(c) for c in bundle["features"])
    for bad in UCI_POST_ADMISSION_FORBIDDEN_COLS:
        if bad in art_features:
            raise UCILeakageError(
                f"Artifact contains forbidden post-admission column: {bad!r}"
            )
    if art_features != allowed_features:
        raise SchemaCompatibilityError(
            f"UCI artifact feature list does not match contract allowlist for {expected_horizon!r}."
        )
    if bundle["schema_sha256"] != target_schema_sha:
        raise SchemaCompatibilityError(
            f"UCI artifact schema_sha256 mismatch: expected {target_schema_sha}, got {bundle['schema_sha256']}."
        )
    if tuple(bundle["classes"]) != UCI_CLASSES:
        raise SchemaCompatibilityError(
            f"UCI artifact class mapping mismatch: {bundle['classes']}"
        )

    return UCICandidatePredictor(
        model_id=str(bundle["model_id"]),
        horizon=expected_horizon,  # type: ignore[arg-type]
        schema_sha256=str(bundle["schema_sha256"]),
        artifact_sha256=actual_sha,
        features=art_features,
        classes=tuple(bundle["classes"]),
        pipeline=bundle["pipeline"],
    )
