"""Regression tests for UCI 697 Student Success clean contract, leakage prevention, and candidate safety."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.uci_student_contract import (
    UCI_ADMISSION_STRICT_18_FEATURES,
    UCI_CLASSES,
    UCI_FIRST_SEMESTER_COLS,
    UCI_HISTORICAL_UNSAFE_SHA256,
    UCI_POST_ADMISSION_FORBIDDEN_COLS,
    UCI_SECOND_SEMESTER_COLS,
    UCI_SEMESTER_1_STRICT_28_FEATURES,
    UCI_UNCERTAIN_AT_ADMISSION_COLS,
    UCILeakageError,
    compute_uci_schema_checksum,
    load_uci_candidate_artifact,
    validate_uci_input_dataframe,
)
from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError
from src.utils.reproducibility import sha256_file

ML_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_MANIFEST = ML_ROOT / "configs" / "uci_student_candidates_manifest.json"
CORE_MANIFEST = ML_ROOT / "configs" / "model_release_manifest.json"


def _make_valid_df(horizon: str, n: int = 4) -> pd.DataFrame:
    cols = (
        UCI_ADMISSION_STRICT_18_FEATURES
        if horizon == "pre_enrollment"
        else UCI_SEMESTER_1_STRICT_28_FEATURES
    )
    data: dict[str, list[float]] = {}
    for c in cols:
        if c == "Application order":
            data[c] = [float((i % 5) + 1) for i in range(n)]
        elif c in ("Previous qualification (grade)", "Admission grade"):
            data[c] = [120.0 + i for i in range(n)]
        elif c == "Age at enrollment":
            data[c] = [18.0 + i for i in range(n)]
        elif c == "Curricular units 1st sem (grade)":
            data[c] = [12.0 + 0.5 * i for i in range(n)]
        elif c in ("Unemployment rate", "Inflation rate", "GDP"):
            data[c] = [1.0 + 0.1 * i for i in range(n)]
        elif c in (
            "Displaced",
            "Educational special needs",
            "Gender",
            "Scholarship holder",
            "International",
            "Daytime/evening attendance",
        ):
            data[c] = [float(i % 2) for i in range(n)]
        else:
            data[c] = [float(i + 1) for i in range(n)]
    return pd.DataFrame(data)


def test_1_forbidden_tuition_and_debtor_rejected() -> None:
    for horizon in ("pre_enrollment", "post_first_semester"):
        base = _make_valid_df(horizon)
        for bad in UCI_POST_ADMISSION_FORBIDDEN_COLS:
            bad_df = base.copy()
            bad_df[bad] = 1
            with pytest.raises(UCILeakageError, match="Post-admission leaky"):
                validate_uci_input_dataframe(bad_df, horizon)


def test_2_future_semester_and_uncertain_feature_injection_rejected() -> None:
    pre = _make_valid_df("pre_enrollment")
    for col in (*UCI_FIRST_SEMESTER_COLS, *UCI_SECOND_SEMESTER_COLS):
        bad_df = pre.copy()
        bad_df[col] = 1.0
        with pytest.raises(UCILeakageError, match="future column"):
            validate_uci_input_dataframe(bad_df, "pre_enrollment")
    for col in UCI_UNCERTAIN_AT_ADMISSION_COLS:
        bad_df = pre.copy()
        bad_df[col] = 1.0
        with pytest.raises(UCILeakageError, match="Timing-uncertain"):
            validate_uci_input_dataframe(bad_df, "pre_enrollment")

    sem1 = _make_valid_df("post_first_semester")
    for col in UCI_SECOND_SEMESTER_COLS:
        bad_df = sem1.copy()
        bad_df[col] = 1.0
        with pytest.raises(UCILeakageError, match="2nd-semester future"):
            validate_uci_input_dataframe(bad_df, "post_first_semester")


def test_3_target_and_target_derived_columns_rejected() -> None:
    base = _make_valid_df("pre_enrollment")
    for col in ("Target", "dropout_flag", "final_outcome"):
        bad_df = base.copy()
        bad_df[col] = "Dropout"
        with pytest.raises(UCILeakageError, match="Target or target-derived"):
            validate_uci_input_dataframe(bad_df, "pre_enrollment")


def test_4_5_6_missing_extra_and_invalid_dtypes_rejected() -> None:
    base = _make_valid_df("pre_enrollment")
    # Missing required feature
    with pytest.raises(SchemaCompatibilityError, match="Missing required"):
        validate_uci_input_dataframe(
            base.drop(columns=["Admission grade"]), "pre_enrollment"
        )
    # Extra unexpected feature
    extra_df = base.copy()
    extra_df["unexpected_col"] = 0.0
    with pytest.raises(SchemaCompatibilityError, match="Unexpected extra"):
        validate_uci_input_dataframe(extra_df, "pre_enrollment")
    # Invalid string dtype
    str_df = base.copy()
    str_df["Admission grade"] = ["high"] * len(str_df)
    with pytest.raises(SchemaCompatibilityError, match="Invalid dtype"):
        validate_uci_input_dataframe(str_df, "pre_enrollment")
    # Invalid bool dtype
    bool_df = base.copy()
    bool_df["Gender"] = [True, False, True, False]
    with pytest.raises(SchemaCompatibilityError, match="Invalid dtype"):
        validate_uci_input_dataframe(bool_df, "pre_enrollment")
    # NaN rejected by default, inf always rejected, out-of-range rejected
    nan_df = base.copy()
    nan_df.loc[0, "Admission grade"] = np.nan
    with pytest.raises(SchemaCompatibilityError, match="Missing \\(NaN\\)"):
        validate_uci_input_dataframe(nan_df, "pre_enrollment")
    inf_df = base.copy()
    inf_df.loc[0, "Admission grade"] = np.inf
    with pytest.raises(SchemaCompatibilityError, match="Non-finite"):
        validate_uci_input_dataframe(inf_df, "pre_enrollment")
    oob_df = base.copy()
    oob_df.loc[0, "Admission grade"] = 999.0
    with pytest.raises(SchemaCompatibilityError, match="out of allowed bounds"):
        validate_uci_input_dataframe(oob_df, "pre_enrollment")


def test_7_incorrect_feature_order_reordered_deterministically() -> None:
    base = _make_valid_df("pre_enrollment")
    reversed_df = base[list(reversed(base.columns))]
    out_orig = validate_uci_input_dataframe(base, "pre_enrollment")
    out_rev = validate_uci_input_dataframe(reversed_df, "pre_enrollment")
    assert tuple(out_orig.columns) == UCI_ADMISSION_STRICT_18_FEATURES
    assert tuple(out_rev.columns) == UCI_ADMISSION_STRICT_18_FEATURES
    pd.testing.assert_frame_equal(out_orig, out_rev)


def test_8_training_fold_only_preprocessing_has_no_val_leakage() -> None:
    # Verify scaler statistics inside Pipeline reflect ONLY training rows, not extreme val rows
    cols = list(UCI_ADMISSION_STRICT_18_FEATURES)
    X_tr = _make_valid_df("pre_enrollment", n=6)
    X_ev = _make_valid_df("pre_enrollment", n=2)
    X_ev["Admission grade"] = 199.0  # Extreme value inside bounds
    prep = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), cols)]
    )
    prep.fit(X_tr)
    expected_mean = float(X_tr["Admission grade"].mean())
    idx = cols.index("Admission grade")
    actual_mean = float(prep.named_transformers_["num"].named_steps["sc"].mean_[idx])
    assert abs(actual_mean - expected_mean) < 1e-12


def test_9_10_11_12_13_14_15_artifact_safety_and_parity(tmp_path: Path) -> None:
    # Verify safe loader against isolated synthetic bundle first (works even without real artifacts)
    horizon = "pre_enrollment"
    X = _make_valid_df(horizon, n=6)
    y = np.array([0, 1, 2, 0, 1, 2])
    pipe = Pipeline(
        [("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]
    )
    pipe.fit(X, y)
    art_path = tmp_path / "clean_synth.joblib"
    schema_sha = compute_uci_schema_checksum(horizon)
    joblib.dump(
        {
            "model_id": "synth_uci_pre",
            "prediction_horizon": horizon,
            "schema_sha256": schema_sha,
            "features": list(UCI_ADMISSION_STRICT_18_FEATURES),
            "classes": list(UCI_CLASSES),
            "pipeline": pipe,
        },
        art_path,
    )
    art_sha = sha256_file(art_path)

    # 9, 14, 15: Reload parity, determinism, valid probabilities
    pred = load_uci_candidate_artifact(
        art_path,
        expected_horizon=horizon,
        expected_sha256=art_sha,
        expected_schema_sha256=schema_sha,
        allowed_root=tmp_path,
    )
    X_shuf = X[list(reversed(X.columns))]
    p1 = pred.predict_proba_df(X)
    p2 = pred.predict_proba_df(X_shuf)
    p_orig = pipe.predict_proba(X)
    assert float(np.max(np.abs(p1 - p_orig))) < 1e-12
    assert float(np.max(np.abs(p1 - p2))) == 0.0
    assert p1.shape == (6, 3)
    assert bool(np.all(np.isfinite(p1)))
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)

    # 10: Corrupted artifact rejected BEFORE deserialization
    corrupt_path = tmp_path / "corrupt.joblib"
    shutil.copy2(art_path, corrupt_path)
    raw = bytearray(corrupt_path.read_bytes())
    raw[-1] ^= 0xFF
    corrupt_path.write_bytes(raw)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        load_uci_candidate_artifact(
            corrupt_path,
            expected_horizon=horizon,
            expected_sha256=art_sha,
            allowed_root=tmp_path,
        )

    # 11: Schema hash mismatch rejected
    with pytest.raises(SchemaCompatibilityError, match="schema SHA-256"):
        load_uci_candidate_artifact(
            art_path,
            expected_horizon=horizon,
            expected_sha256=art_sha,
            expected_schema_sha256="0" * 64,
            allowed_root=tmp_path,
        )

    # 12: Historical unsafe 30-feature artifact rejected by filename AND SHA-256
    unsafe_by_name = tmp_path / "uci_student_first_sem_lgb.joblib"
    shutil.copy2(art_path, unsafe_by_name)
    with pytest.raises(UCILeakageError, match="historical unsafe"):
        load_uci_candidate_artifact(
            unsafe_by_name,
            expected_horizon=horizon,
            expected_sha256=art_sha,
            allowed_root=tmp_path,
        )
    with pytest.raises(UCILeakageError, match="historical unsafe"):
        load_uci_candidate_artifact(
            art_path,
            expected_horizon=horizon,
            expected_sha256=next(iter(UCI_HISTORICAL_UNSAFE_SHA256)),
            allowed_root=tmp_path,
        )

    # 13: Wrong prediction horizon rejected
    with pytest.raises(SchemaCompatibilityError, match="horizon mismatch"):
        load_uci_candidate_artifact(
            art_path,
            expected_horizon="post_first_semester",
            expected_sha256=art_sha,
            allowed_root=tmp_path,
        )


def test_16_registry_and_candidate_manifest_restrictions() -> None:
    # Core release manifest remains untouched at 6 entries with risk_choice_v1 active
    core = json.loads(CORE_MANIFEST.read_text(encoding="utf-8"))
    assert len(core["models"]) == 6
    assert core["active_model_id"] == "risk_choice_v1"

    assert CANDIDATE_MANIFEST.exists()
    cm = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    assert len(cm["candidates"]) == 2
    assert len(cm["blocked_historical_artifacts"]) == 1
    assert cm["blocked_historical_artifacts"][0]["deployment_status"] == "BLOCKED"
    for cand in cm["candidates"]:
        assert cand["deployment_status"] == "CANDIDATE"
        assert cand["commercial_eligible"] is False
        assert cand["api_serving_ready"] is False
        assert cand["automated_decision_allowed"] is False
        art_p = ML_ROOT / cand["artifact_path"]
        assert art_p.exists()
        # Live reload verification of each saved clean candidate + wrong-horizon rejection
        loaded = load_uci_candidate_artifact(
            art_p,
            expected_horizon=cand["prediction_horizon"],
            expected_sha256=cand["artifact_checksum"],
            expected_schema_sha256=cand["schema_sha256"],
            allowed_root=ML_ROOT / "artifacts" / "uci_student",
        )
        sample = _make_valid_df(cand["prediction_horizon"], n=3)
        p = loaded.predict_proba_df(sample)
        assert p.shape == (3, 3)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
        other_h = (
            "post_first_semester"
            if cand["prediction_horizon"] == "pre_enrollment"
            else "pre_enrollment"
        )
        with pytest.raises(SchemaCompatibilityError, match="horizon mismatch"):
            load_uci_candidate_artifact(
                art_p,
                expected_horizon=other_h,
                expected_sha256=cand["artifact_checksum"],
                allowed_root=ML_ROOT / "artifacts" / "uci_student",
            )
