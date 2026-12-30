"""Versioned Feature Schema V4 (169 features) — deduplicated from frozen F4 (173 features).

Does NOT modify V1 (90), V2/F4 (173), or V3 (173) schemas and is NOT activated
for any existing trained model artifact.

Removed mathematically identical pairs (Issue 06 / Issue 06.1):
    - A_p_loss            == A_p_neg             -> drop A_p_loss, retain A_p_neg
    - B_p_loss            == B_p_neg             -> drop B_p_loss, retain B_p_neg
    - A_moments_undefined == A_is_deterministic  -> drop A_moments_undefined, retain A_is_deterministic
    - B_moments_undefined == B_is_deterministic  -> drop B_moments_undefined, retain B_is_deterministic
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.risk_features_v2 import compute_pair_features_v2

ML_ROOT = Path(__file__).resolve().parent.parent.parent
PHASE2_FEATURE_COLS_PATH = (
    ML_ROOT / "experiments" / "phase2" / "feature_level_columns.json"
)

SCHEMA_VERSION_V4 = "risk_features_v4.0.0"
PARENT_SCHEMA_KEY = "F4"
CATEGORICAL_FEATURES_V4: tuple[str, ...] = ("LotShapeB",)

# (dropped_column, retained_column)
REDUNDANT_FEATURE_PAIRS_V4: tuple[tuple[str, str], ...] = (
    ("A_p_loss", "A_p_neg"),
    ("B_p_loss", "B_p_neg"),
    ("A_moments_undefined", "A_is_deterministic"),
    ("B_moments_undefined", "B_is_deterministic"),
)
DROPPED_FEATURES_V4: tuple[str, ...] = tuple(
    drop for drop, _ in REDUNDANT_FEATURE_PAIRS_V4
)


class SchemaCompatibilityError(ValueError):
    """Raised when a feature DataFrame or model artifact is incompatible with the required schema."""


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    parent_schema: str
    feature_names: tuple[str, ...]
    categorical_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    redundant_pairs: tuple[tuple[str, str], ...]
    checksum: str
    active_for_production: bool = False

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def compute_schema_checksum(
    version: str,
    feature_names: Sequence[str],
    categorical_features: Sequence[str],
    dropped_features: Sequence[str],
) -> str:
    """Deterministic SHA-256 checksum over canonical schema specification."""
    payload = {
        "version": version,
        "feature_names": list(feature_names),
        "categorical_features": list(categorical_features),
        "dropped_features": list(dropped_features),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_frozen_parent_features(feature_cols_path: Path | None = None) -> list[str]:
    """Load the frozen Phase 2 F4 (173-feature) list without modifying it."""
    path = feature_cols_path or PHASE2_FEATURE_COLS_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    f4_cols = list(data[PARENT_SCHEMA_KEY])
    if len(f4_cols) != 173:
        raise SchemaCompatibilityError(
            f"Expected 173 frozen F4 features, found {len(f4_cols)}"
        )
    return f4_cols


def get_v4_schema(feature_cols_path: Path | None = None) -> FeatureSchema:
    """Build and verify the versioned 169-feature V4 schema specification."""
    f4_cols = load_frozen_parent_features(feature_cols_path)
    drop_set = set(DROPPED_FEATURES_V4)

    for drop_col, keep_col in REDUNDANT_FEATURE_PAIRS_V4:
        if drop_col not in f4_cols:
            raise SchemaCompatibilityError(
                f"Dropped feature missing from parent F4: {drop_col}"
            )
        if keep_col not in f4_cols:
            raise SchemaCompatibilityError(
                f"Retained feature missing from parent F4: {keep_col}"
            )

    v4_cols = tuple(col for col in f4_cols if col not in drop_set)
    if len(set(v4_cols)) != len(v4_cols):
        raise SchemaCompatibilityError("Duplicate feature names detected in V4 schema")
    if len(v4_cols) != 169:
        raise SchemaCompatibilityError(
            f"Expected 169 features in V4 schema, got {len(v4_cols)}"
        )

    checksum = compute_schema_checksum(
        SCHEMA_VERSION_V4, v4_cols, CATEGORICAL_FEATURES_V4, DROPPED_FEATURES_V4
    )
    return FeatureSchema(
        version=SCHEMA_VERSION_V4,
        parent_schema=PARENT_SCHEMA_KEY,
        feature_names=v4_cols,
        categorical_features=CATEGORICAL_FEATURES_V4,
        dropped_features=DROPPED_FEATURES_V4,
        redundant_pairs=REDUNDANT_FEATURE_PAIRS_V4,
        checksum=checksum,
        active_for_production=False,
    )


def verify_schema_checksum(schema: FeatureSchema) -> bool:
    """Return True iff the schema checksum matches its canonical contents."""
    expected = compute_schema_checksum(
        schema.version,
        schema.feature_names,
        schema.categorical_features,
        schema.dropped_features,
    )
    return schema.checksum == expected


def verify_duplicate_equivalence(
    df: pd.DataFrame,
    atol: float = 1e-12,
    pairs: Sequence[tuple[str, str]] = REDUNDANT_FEATURE_PAIRS_V4,
) -> dict[str, bool]:
    """Verify exact numerical equivalence (including NaN positions) of redundant feature pairs."""
    results: dict[str, bool] = {}
    for drop_col, keep_col in pairs:
        if drop_col not in df.columns or keep_col not in df.columns:
            raise SchemaCompatibilityError(
                f"Cannot verify pair ({drop_col}, {keep_col}): column missing"
            )
        a = df[drop_col].to_numpy(dtype=np.float64)
        b = df[keep_col].to_numpy(dtype=np.float64)
        eq = bool(np.allclose(a, b, atol=atol, rtol=0.0, equal_nan=True))
        results[f"{drop_col}=={keep_col}"] = eq
    return results


def _assert_pair_equivalence_dict(
    feat_dict: dict[str, Any], atol: float = 1e-12
) -> None:
    for drop_col, keep_col in REDUNDANT_FEATURE_PAIRS_V4:
        va = float(feat_dict[drop_col])
        vb = float(feat_dict[keep_col])
        if math.isnan(va) and math.isnan(vb):
            continue
        if not (math.isfinite(va) and math.isfinite(vb) and abs(va - vb) <= atol):
            raise SchemaCompatibilityError(
                f"Equivalence violation for {drop_col}={va!r} vs {keep_col}={vb!r}"
            )


def compute_pair_features_v4(
    dist_a: list[list[float]] | list[tuple[float, float]],
    dist_b: list[list[float]] | list[tuple[float, float]],
    context: dict[str, Any] | None = None,
    schema: FeatureSchema | None = None,
) -> dict[str, Any]:
    """Compute a single row of V4 (169) features with strict deterministic ordering & validation.

    Requires full context dict (including Feedback, Amb, Block, LotNumB, LotShapeB, Corr)
    to maintain exact training/inference parity with F4.
    """
    target_schema = schema or get_v4_schema()
    if not verify_schema_checksum(target_schema):
        raise SchemaCompatibilityError("V4 schema checksum verification failed")

    raw = compute_pair_features_v2(dist_a, dist_b, context=context, feature_level="F4")
    _assert_pair_equivalence_dict(raw)

    missing = [col for col in target_schema.feature_names if col not in raw]
    if missing:
        raise SchemaCompatibilityError(
            f"Missing {len(missing)} required V4 feature(s) during computation: {missing[:5]}"
        )

    ordered: dict[str, Any] = {}
    for col in target_schema.feature_names:
        val = raw[col]
        if col not in target_schema.categorical_features:
            fval = float(val)
            if not math.isfinite(fval):
                raise SchemaCompatibilityError(
                    f"Non-finite value for numeric V4 feature '{col}': {val!r}"
                )
            ordered[col] = fval
        else:
            ordered[col] = str(val)
    return ordered


def build_feature_dataframe_v4(
    df: pd.DataFrame,
    problems_json: dict[str, Any],
    mask_ambiguous_b_probs: bool = False,
    schema: FeatureSchema | None = None,
) -> pd.DataFrame:
    """Build a deterministically ordered V4 feature DataFrame aligned by `csv_row_index`."""
    target_schema = schema or get_v4_schema()
    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ridx = int(rec.csv_row_index)
        entry = problems_json[str(ridx)]
        dist_a = entry["A"]
        dist_b = entry["B"]
        amb_val = float(getattr(rec, "Amb", 0))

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
        row = compute_pair_features_v4(
            dist_a, dist_b_eff, context=context, schema=target_schema
        )
        row["csv_row_index"] = ridx
        rows.append(row)

    out_cols = ["csv_row_index", *target_schema.feature_names]
    out_df = pd.DataFrame(rows)[out_cols]
    validate_feature_dataframe_v4(
        out_df[list(target_schema.feature_names)], schema=target_schema
    )
    return out_df


def validate_feature_dataframe_v4(
    df: pd.DataFrame,
    schema: FeatureSchema | None = None,
    strict_order: bool = True,
    allow_nan: bool = False,
) -> None:
    """Validate column names, ordering, uniqueness, types, and finiteness against V4 schema."""
    target_schema = schema or get_v4_schema()
    cols = list(df.columns)
    expected = list(target_schema.feature_names)

    if len(cols) != len(set(cols)):
        raise SchemaCompatibilityError(
            "Input DataFrame contains duplicate column names"
        )

    missing = [c for c in expected if c not in cols]
    extra = [c for c in cols if c not in expected]
    if missing or extra:
        raise SchemaCompatibilityError(
            f"Feature schema mismatch: missing={missing[:5]} (n={len(missing)}), "
            f"extra={extra[:5]} (n={len(extra)})"
        )

    if strict_order and cols != expected:
        raise SchemaCompatibilityError(
            "Feature column order does not match canonical V4 ordering"
        )

    cat_set = set(target_schema.categorical_features)
    for col in expected:
        if col in cat_set:
            if not allow_nan and df[col].isna().any():
                raise SchemaCompatibilityError(
                    f"Missing values in categorical feature '{col}'"
                )
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        if not allow_nan and np.isnan(vals).any():
            raise SchemaCompatibilityError(
                f"NaN or non-numeric values in numeric feature '{col}'"
            )
        if np.isinf(vals).any():
            raise SchemaCompatibilityError(
                f"Infinite values in numeric feature '{col}'"
            )


def check_artifact_schema_compatibility(
    artifact_schema_version: str | None,
    artifact_feature_names: Sequence[str],
    artifact_checksum: str | None = None,
    target_schema: FeatureSchema | None = None,
) -> None:
    """Explicitly reject artifacts whose schema version, features, ordering, or checksum mismatch."""
    schema = target_schema or get_v4_schema()

    if artifact_schema_version != schema.version:
        raise SchemaCompatibilityError(
            f"Incompatible artifact schema version: got {artifact_schema_version!r}, expected {schema.version!r}"
        )

    art_names = list(artifact_feature_names)
    exp_names = list(schema.feature_names)
    if len(art_names) != len(exp_names):
        raise SchemaCompatibilityError(
            f"Incompatible artifact feature count: got {len(art_names)}, expected {len(exp_names)}"
        )

    if art_names != exp_names:
        raise SchemaCompatibilityError(
            "Incompatible artifact feature names or ordering for schema "
            f"{schema.version!r}"
        )

    if artifact_checksum is not None and artifact_checksum != schema.checksum:
        raise SchemaCompatibilityError(
            f"Incompatible artifact schema checksum: got {artifact_checksum!r}, expected {schema.checksum!r}"
        )
