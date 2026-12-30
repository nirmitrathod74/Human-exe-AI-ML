"""Deterministic tests for versioned Feature Schema V4 (169 features) — zero training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from src.features.risk_features_v2 import compute_pair_features_v2
from src.features.schema_v4 import (
    DROPPED_FEATURES_V4,
    REDUNDANT_FEATURE_PAIRS_V4,
    SCHEMA_VERSION_V4,
    SchemaCompatibilityError,
    check_artifact_schema_compatibility,
    compute_pair_features_v4,
    get_v4_schema,
    validate_feature_dataframe_v4,
    verify_duplicate_equivalence,
    verify_schema_checksum,
)

ML_ROOT = Path(__file__).resolve().parent.parent
PHASE2_DIR = ML_ROOT / "experiments" / "phase2"


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 06.1 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_v4_schema_count_version_checksum_and_inactive_flag() -> None:
    schema = get_v4_schema()
    assert schema.version == SCHEMA_VERSION_V4
    assert schema.parent_schema == "F4"
    assert schema.n_features == 169
    assert len(set(schema.feature_names)) == 169
    assert schema.active_for_production is False
    assert verify_schema_checksum(schema) is True

    for drop_col, keep_col in REDUNDANT_FEATURE_PAIRS_V4:
        assert drop_col not in schema.feature_names
        assert keep_col in schema.feature_names

    # Frozen parent F0..F4 schemas must remain completely untouched
    frozen = json.loads(
        (PHASE2_DIR / "feature_level_columns.json").read_text(encoding="utf-8")
    )
    assert len(frozen["F0"]) == 90
    assert len(frozen["F1"]) == 135
    assert len(frozen["F2"]) == 157
    assert len(frozen["F3"]) == 162
    assert len(frozen["F4"]) == 173


def test_duplicate_equivalence_on_full_saved_f4_dev_dataset() -> None:
    f4_df = pd.read_parquet(PHASE2_DIR / "choices13k_features_v2_F4.parquet")
    eq_map = verify_duplicate_equivalence(f4_df, atol=1e-12)
    assert len(eq_map) == 4
    assert all(eq_map.values()), f"Non-equivalent pair(s): {eq_map}"


def test_duplicate_equivalence_edge_cases_and_v4_parity() -> None:
    edge_cases = [
        # Certain gain vs certain loss
        ([(1.0, 25.0)], [(1.0, -25.0)]),
        # Certain zero vs symmetric zero-EV mixed gamble
        ([(1.0, 0.0)], [(0.5, -10.0), (0.5, 10.0)]),
        # Duplicate outcomes consolidated into single deterministic outcome
        ([(0.4, 5.0), (0.6, 5.0)], [(0.2, -1e-12), (0.8, 0.0)]),
        # Extreme magnitude outcomes
        ([(0.5, -1e6), (0.5, 1e6)], [(1.0, 1e9)]),
        # Multi-outcome skewed distribution with near-zero probability mass
        (
            [(1e-7, -50.0), (0.3, -10.0), (0.7, 20.0)],
            [(0.25, -5.0), (0.25, 0.0), (0.5, 15.0)],
        ),
    ]
    ctx = {
        "Feedback": 1,
        "Amb": 0,
        "Block": 2,
        "LotNumB": 2,
        "LotShapeB": "Symm",
        "Corr": 0,
    }
    schema = get_v4_schema()

    for dist_a, dist_b in edge_cases:
        f4 = compute_pair_features_v2(dist_a, dist_b, context=ctx, feature_level="F4")
        f4_row = pd.DataFrame([f4])
        assert all(verify_duplicate_equivalence(f4_row).values())

        v4 = compute_pair_features_v4(dist_a, dist_b, context=ctx, schema=schema)
        assert list(v4.keys()) == list(schema.feature_names)
        for col in schema.feature_names:
            if col in schema.categorical_features:
                assert v4[col] == str(f4[col])
            else:
                assert math.isclose(v4[col], float(f4[col]), abs_tol=1e-12)


def test_invalid_inputs_rejected_and_dataframe_validation() -> None:
    ctx = {
        "Feedback": 0,
        "Amb": 0,
        "Block": 1,
        "LotNumB": 1,
        "LotShapeB": "-",
        "Corr": 0,
    }
    with pytest.raises(ValueError):
        compute_pair_features_v4([], [(1.0, 5.0)], context=ctx)
    with pytest.raises(ValueError):
        compute_pair_features_v4([(1.0, float("nan"))], [(1.0, 5.0)], context=ctx)

    schema = get_v4_schema()
    valid_row = compute_pair_features_v4(
        [(1.0, 10.0)], [(0.5, 0.0), (0.5, 30.0)], context=ctx, schema=schema
    )
    df = pd.DataFrame([valid_row])
    validate_feature_dataframe_v4(df, schema=schema, strict_order=True)

    # Wrong column order rejected
    reversed_df = df[list(reversed(df.columns))]
    with pytest.raises(SchemaCompatibilityError, match="order"):
        validate_feature_dataframe_v4(reversed_df, schema=schema, strict_order=True)

    # Extra redundant column rejected
    extra_df = df.copy()
    extra_df[DROPPED_FEATURES_V4[0]] = 0.0
    with pytest.raises(SchemaCompatibilityError, match="extra"):
        validate_feature_dataframe_v4(extra_df, schema=schema)

    # NaN rejected when allow_nan=False
    nan_df = df.copy()
    nan_df["A_ev"] = np.nan
    with pytest.raises(SchemaCompatibilityError, match="NaN"):
        validate_feature_dataframe_v4(nan_df, schema=schema, allow_nan=False)


def test_incompatible_artifact_schemas_explicitly_rejected() -> None:
    schema = get_v4_schema()
    # Matching V4 passes
    check_artifact_schema_compatibility(
        schema.version, schema.feature_names, schema.checksum, target_schema=schema
    )
    # Wrong version (e.g. V1/V2/V3) rejected
    with pytest.raises(SchemaCompatibilityError, match="version"):
        check_artifact_schema_compatibility(
            "risk_features_v2.0.0", schema.feature_names, target_schema=schema
        )
    # Wrong count (173 vs 169) rejected
    with pytest.raises(SchemaCompatibilityError, match="count"):
        check_artifact_schema_compatibility(
            schema.version,
            (*schema.feature_names, *DROPPED_FEATURES_V4),
            target_schema=schema,
        )
    # Reordered feature names rejected
    swapped = list(schema.feature_names)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(SchemaCompatibilityError, match="ordering"):
        check_artifact_schema_compatibility(
            schema.version, swapped, target_schema=schema
        )
    # Wrong checksum rejected
    with pytest.raises(SchemaCompatibilityError, match="checksum"):
        check_artifact_schema_compatibility(
            schema.version, schema.feature_names, "0" * 64, target_schema=schema
        )
