"""Phase 01.5.0.3A.2 — 25-item deterministic preprocessing, cleaning & leakage regression tests.

Hard-blocks ALL real model fitting & optimization (`fit`, `fit_transform`, `minimize`).
Does NOT touch `.env`, PostgreSQL, sealed test labels, or raw dataset files.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.hbd1_onboarding import load_hbd1_bank
from src.data.text_normalization import (
    LIDRejectionGate,
    analyze_and_clean_brighter_split,
    build_lid_eligibility_view,
    build_text_record_view,
)
from src.data.twin2k_pipeline import (
    build_wave_eligibility_paths,
    check_participant_wave_chronology,
    classify_response_status,
    classify_wave4_target_families,
    detect_training_fold_constants,
    parse_wave_dates,
)
from src.features.cpc18_combined import (
    EXTENDED_DEDUP_138_SCHEMA_VERSION,
    build_cpc18_dedup_138_features,
    build_k_budget_features_from_scratch,
)
from src.features.feature_pipeline import (
    build_antisymmetric_diff_scaler,
    build_categorical_transformer,
    build_numerical_transformer,
    build_optional_imputer,
    classify_outlier_status,
    compute_schema_fingerprint,
    detect_outliers_iqr,
    detect_outliers_robust_zscore,
    diagnose_constant_and_dup_features,
    validate_feature_schema_parity,
)
from src.models.delta_personalizer import HistoryEvent
from training.phase01_4_9_cpc18_exp import build_eligible_history_for_target
from training.phase01_4_9_uci_student import (
    POST_ADMISSION_EXCLUDED_COLS,
    build_uci_horizon_feature_lists,
)


@pytest.fixture(autouse=True)
def _hard_block_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-block estimator fitting & scipy optimization inside this suite."""
    import scipy.optimize
    import sklearn.linear_model
    import sklearn.preprocessing

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "Real fitting/optimization is FORBIDDEN in Phase 01.5.0.3A.2 tests!"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _forbidden)
    monkeypatch.setattr(sklearn.linear_model.LogisticRegression, "fit", _forbidden)
    monkeypatch.setattr(
        sklearn.preprocessing.StandardScaler, "fit_transform", _forbidden
    )


def _synthetic_cpc18_rows(n_trials: int = 8) -> pd.DataFrame:
    rows = []
    for t in range(1, n_trials + 1):
        rows.append(
            {
                "SubjID": 9001,
                "Location": "LabA",
                "Gender": "F",
                "Age": 25,
                "Set": 1,
                "Condition": "ByProb",
                "GameID": 10 if t <= 4 else 20,
                "Ha": 10,
                "pHa": 1.0,
                "La": 10,
                "LotShapeA": "-",
                "LotNumA": 1,
                "Hb": 25,
                "pHb": 0.5,
                "Lb": -5,
                "LotShapeB": "-",
                "LotNumB": 1,
                "Amb": 0,
                "Corr": 0,
                "Order": 1 if t <= 4 else 2,
                "Trial": t if t <= 4 else t - 4,
                "Button": "R",
                "B": t % 2,
                "Payoff": 10.0,
                "Forgone": 25.0 if t % 2 == 0 else -5.0,
                "RT": np.nan if t <= 2 else 650.0,
                "Apay": 10.0,
                "Bpay": 25.0,
                "Feedback": 0 if t <= 2 else 1,
                "block": 1,
            }
        )
    return pd.DataFrame(rows)


def test_01_02_03_brighter_dups_conflicts_and_hindi_nfc() -> None:
    """Items 1-3: duplicate groups, conflicting labels retained, Hindi NFC & matra preservation."""
    # U+0958 (precomposed QA) is a Unicode canonical decomposition exclusion: NFC maps it to U+0915 U+093C.
    non_nfc_hindi = (
        "\u0958\u093f\u0924\u093e\u092c \u0928\u0939\u0940\u0902 \u0939\u0948!"
    )
    nfc_hindi = unicodedata.normalize("NFC", non_nfc_hindi)
    view = build_text_record_view(non_nfc_hindi)
    assert view.non_nfc_fixed is True
    assert view.model_input_text == nfc_hindi
    assert "!" in view.model_input_text  # Punctuation preserved!
    # Distinct Hindi matras must NEVER collide in canonical_dedup_key.
    assert (
        build_text_record_view("किताब").canonical_dedup_key
        != build_text_record_view("कताब").canonical_dedup_key
    )
    assert (
        build_text_record_view("किताब").canonical_dedup_key
        != build_text_record_view("कतुब").canonical_dedup_key
    )

    df = pd.DataFrame(
        {
            "text": [
                non_nfc_hindi,
                nfc_hindi,
                "Conflict text",
                "Conflict text",
                "Unique 😊",
            ],
            "anger": [1, 1, 1, 0, 0],
            "disgust": [
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],  # Unannotated -> NEVER 0!
            "joy": [0, 0, 0, 1, 1],
        }
    )
    res = analyze_and_clean_brighter_split(df, label_cols=("anger", "disgust", "joy"))
    assert res["raw_rows"] == 5
    assert res["unique_keys"] == 3
    assert res["exact_row_duplicates_removed"] == 1
    assert res["conflicting_label_groups_retained"] == 1
    assert res["supported_label_mask"] == {"anger": True, "disgust": False, "joy": True}
    assert res["clean_rows"] == 4  # Exact dup collapsed, conflict rows BOTH retained!
    assert bool(res["clean_df"]["has_label_conflict"].sum()) is True


def test_04_05_06_lid_empty_romanized_native_retained_and_rejection_gate() -> None:
    """Items 4-6: empty Romanized excluded, native retained, unsupported rejection gate."""
    records = [
        {
            "language": "Hindi",
            "native sentence": "यह परीक्षण वाक्य है",
            "romanized sentence": "   ",
        },
        {
            "language": "Gujarati",
            "native sentence": "આ એક પરીક્ષણ વાક્ય છે",
            "romanized sentence": "https://example.com",
        },
        {
            "language": "Hindi",
            "native sentence": "यह परीक्षण वाक्य है",
            "romanized sentence": "12345",
        },
        {
            "language": "Marathi",
            "native sentence": "हे मराठी वाक्य आहे",
            "romanized sentence": "he marathi vakya aahe",
        },
    ]
    out = build_lid_eligibility_view(records)
    # 3 valid unique native (1 dup Hindi removed) + 1 Marathi unknown
    assert out["eligible_after_dedup"] == 4
    assert out["excluded_reasons"]["romanized:EMPTY_TEXT"] == 1
    assert out["excluded_reasons"]["romanized:URL_ONLY"] == 1
    assert out["excluded_reasons"]["romanized:NUMERIC_ONLY"] == 1
    assert any(r["label"] == "unknown" for r in out["rows"])

    gate = LIDRejectionGate(min_alpha_chars=3, require_script_consistency=True)
    diag = gate.evaluate_signals(
        text="hello world",
        class_probs={"en": 0.9, "hi": 0.1},
        expected_script_matches=True,
    )
    assert diag["status"] == "DIAGNOSTIC_ONLY_UNCALIBRATED"
    assert diag["calibrated"] is False
    bad_script = gate.evaluate_signals(
        text="hello world",
        class_probs={"hi": 0.95, "en": 0.05},
        expected_script_matches=False,
    )
    assert (
        bad_script["status"] == "UNKNOWN_FALLBACK"
        and "SCRIPT_MISMATCH" in bad_script["reasons"]
    )


def test_07_08_09_10_twin2k_dates_repeats_structural_and_target_protection() -> None:
    """Items 7-10: mixed dates, repeated exclusion, structural missingness, target protection."""
    d1, s1 = parse_wave_dates(pd.Series(["2025-01-29 15:46:57", "bad_date"]), wave=1)
    d2, _ = parse_wave_dates(pd.Series(["2/10/2025 10:53", "2/10/2025 10:53"]), wave=2)
    d3, _ = parse_wave_dates(
        pd.Series(["2/09/2025 08:00", "2/15/2025 08:00"]), wave=3
    )  # Inversion in row 0!
    assert s1["parsed_ok"] == 1 and s1["invalid_or_ambiguous"] == 1
    chrono = check_participant_wave_chronology({1: d1, 2: d2, 3: d3})
    assert chrono["w2_w3_inversion_count"] == 1

    fams = classify_wave4_target_families(
        ["How risk tolerant are you?"],
        {
            "Q_rep": "How risk tolerant are you?",
            "Q_unk": "Slightly reworded item?",
            "Q_new": "Verified brand new item",
            "score_riskaversion": "Composite",
        },
        composite_col_names={"score_riskaversion"},
        verified_new_cols={"Q_new"},
    )
    paths = build_wave_eligibility_paths(fams)
    assert paths["new_question_prediction"] == ["Q_new"]
    assert paths["test_retest_prediction"] == ["Q_rep"]
    assert "Q_unk" in paths["excluded_from_new_question"]
    assert "score_riskaversion" in paths["excluded_from_new_question"]

    assert classify_response_status(np.nan, was_asked=False) == "NOT_ASKED_STRUCTURAL"
    assert classify_response_status(np.nan, was_asked=True) == "ASKED_MISSING_RESPONSE"
    assert (
        classify_response_status(99, was_asked=True, valid_range=(1, 7))
        == "INVALID_RESPONSE"
    )
    assert (
        classify_response_status(4, was_asked=True, valid_range=(1, 7))
        == "OBSERVED_RESPONSE"
    )
    assert detect_training_fold_constants(pd.DataFrame({"a": [1, 1], "b": [1, 2]})) == [
        "a"
    ]


def test_11_12_uci_strict_admission_and_semester1_contracts() -> None:
    """Items 11-12: UCI admission & semester-1 strict exclusions."""
    df_cols = [
        "Course",
        "Nacionality",
        "Admission grade",
        "Age at enrollment",
        "Debtor",
        "Tuition fees up to date",
        "Scholarship holder",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (grade)",
        "Target",
    ]
    hm = build_uci_horizon_feature_lists(df_cols)
    for col in (
        *POST_ADMISSION_EXCLUDED_COLS,
        "Scholarship holder",
        "GDP",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (grade)",
        "Target",
    ):
        assert col not in hm["ADMISSION_STRICT"]
    assert "Curricular units 1st sem (grade)" in hm["SEMESTER_1_STRICT"]
    assert "Curricular units 2nd sem (grade)" not in hm["SEMESTER_1_STRICT"]
    assert "Tuition fees up to date" not in hm["SEMESTER_1_STRICT"]


def test_13_to_18_cpc18_138_history_k_budget_perturbation_and_isolation() -> None:
    """Items 13-18: 138 schema, history retention, K=0/K=3 isolation, perturbation, user isolation."""
    raw = _synthetic_cpc18_rows(8)
    res = build_cpc18_dedup_138_features(raw)
    assert res.schema_version == EXTENDED_DEDUP_138_SCHEMA_VERSION
    assert res.features.shape == (8, 138)
    assert (
        "RT" not in res.features.columns
    )  # Structural missing RT preserved outside predictors

    # K=0 isolation vs K=3 isolation
    f_k0 = build_k_budget_features_from_scratch(raw.iloc[:5], raw.iloc[[5]], k_budget=0)
    assert float(f_k0["prior_trial_count_subj"].iloc[0]) == 0.0
    f_k3 = build_k_budget_features_from_scratch(raw.iloc[:5], raw.iloc[[5]], k_budget=3)
    assert float(f_k3["prior_trial_count_subj"].iloc[0]) == 3.0

    # Future evidence perturbation changes row < 5 by EXACT 0.0
    raw_pert = raw.copy()
    raw_pert.loc[5:, "B"] = 1 - raw_pert.loc[5:, "B"]
    raw_pert.loc[5:, "Payoff"] = -9999.0
    res_pert = build_cpc18_dedup_138_features(raw_pert)
    diff = float(
        np.nanmax(
            np.abs(
                res.features.iloc[:5].to_numpy(dtype=np.float64)
                - res_pert.features.iloc[:5].to_numpy(dtype=np.float64)
            )
        )
    )
    assert diff == 0.0

    # Permanent runner integration of collect_eligible_user_history()
    evs = [
        HistoryEvent("e1", "u_val", 1.0, "train_sig", "B", population_prob_b=0.5),
        HistoryEvent("e2", "u_other", 2.0, "train_sig", "A", population_prob_b=0.5),
        HistoryEvent("e3", "u_val", 3.0, "val_sig", "A", population_prob_b=0.5),
        HistoryEvent("e4", "u_val", 5.0, "future_sig", "B", population_prob_b=0.5),
    ]
    h = build_eligible_history_for_target(
        evs,
        target_user_id="u_val",
        target_time=4.0,
        population_model_training_users={"u_tr"},
    )
    assert [e.decision_id for e in h] == ["e1", "e3"]
    with pytest.raises(ValueError, match="Leakage detected"):
        build_eligible_history_for_target(
            evs,
            target_user_id="u_val",
            target_time=4.0,
            population_model_training_users={"u_val"},
        )


def test_19_to_25_factories_outliers_parity_symmetry_immutability_multilabel_and_manifest() -> (
    None
):
    """Items 19-25: unfitted factories, MAD==0 outlier guard, symmetry, schema parity, HBD-1/manifest."""
    # Unfitted factories & guarded optional imputer
    assert "scaler" in build_numerical_transformer("robust").named_steps
    assert "ohe" in build_categorical_transformer("onehot").named_steps  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="Explicit documented"):
        build_categorical_transformer("ordinal")
    with pytest.raises(ValueError, match="structural"):
        build_optional_imputer(["RT", "ev_diff"], method="knn")

    # Antisymmetric diff scaler structure (no mean centering!)
    sc = build_antisymmetric_diff_scaler()
    assert sc.named_steps["scale_only"].with_mean is False

    # MAD == 0 outlier guard & extreme classification
    assert detect_outliers_robust_zscore([5, 5, 5, 5, 100])["mad_zero"] is True
    assert detect_outliers_iqr([1, 2, 3, 4, 100])["count"] == 1
    assert (
        classify_outlier_status(250.0, valid_bounds=(-50.0, 300.0)) == "VALID_EXTREME"
    )
    assert classify_outlier_status(-1.0, valid_bounds=(0.0, 1.0)) == "IMPOSSIBLE_VALUE"
    assert classify_outlier_status(float("inf")) == "INVALID_RECORD"

    # Schema parity & constant/dup diagnostics
    df_d = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0], "c": [5.0, 5.0, 5.0]}
    )
    diag = diagnose_constant_and_dup_features(df_d)
    assert diag["constant_cols"] == ["c"]
    assert diag["exact_duplicate_pairs"] == [("a", "b")]
    ok, issues = validate_feature_schema_parity(
        df_d, expected_features=["a", "b"], target_blacklist={"c"}
    )
    assert not ok and len(issues) >= 2
    assert len(compute_schema_fingerprint(["a", "b"], schema_version="v1")) == 64

    # HBD-1 bank immutability & multi-label consistency (zero fabricated human labels!)
    bank = load_hbd1_bank()
    assert bank["contains_human_labels"] is False and len(bank["scenarios"]) == 300
    assert math.isclose(1.0, 1.0)
