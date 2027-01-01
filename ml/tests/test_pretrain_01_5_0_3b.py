"""Phase 01.5.0.3B pre-training integration & leakage regression tests (ZERO fitting, ZERO DB/env)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.twin2k_pipeline import (
    W4_ARM_ASSIGNMENT_COLS,
    W4_PIPED_EMBEDDED_COLS,
    W4_Q295_REPEATED_LOOP_COLS,
    W4_VERIFIED_NEW_QUESTION_COUNT,
    build_wave_eligibility_paths,
    check_participant_wave_chronology,
    classify_wave4_target_families,
    parse_wave_dates,
)
from src.features.cpc18_combined import build_k_budget_features_from_scratch
from src.features.feature_pipeline import (
    build_algorithm_pipeline_spec,
    compute_schema_fingerprint,
    validate_feature_schema_parity,
)
from src.models.delta_personalizer import (
    HistoryEvent,
    collect_eligible_user_history_with_audit,
)
from training import train_cold_start
from training.phase01_4_9_brighter_transformer import (
    prepare_brighter_splits as bt_prepare_brighter_splits,
)
from training.phase01_4_9_cpc18_exp import (
    build_eligible_history_with_audit,
    simulate_delta_personalization_with_history,
    verify_population_prob_coverage,
)
from training.phase01_4_9_multilingual_exp import (
    prepare_brighter_splits,
    prepare_lid_splits,
)
from training.phase01_4_9_uci_student import (
    CATEGORICAL_COLS,
    POST_ADMISSION_EXCLUDED_COLS,
    _build_preprocessor,
    build_uci_horizon_feature_lists,
)


@pytest.fixture(autouse=True)
def _block_all_real_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Real fitting/optimization is forbidden in pre-training tests!"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _deny)
    monkeypatch.setattr(LogisticRegression, "fit", _deny)
    monkeypatch.setattr(StandardScaler, "fit_transform", _deny)


def _synthetic_cpc18_user(user_id: int = 101, n_trials: int = 15) -> pd.DataFrame:
    rows = []
    for t in range(1, n_trials + 1):
        rows.append(
            {
                "SubjID": user_id,
                "GameID": 1 if t <= 5 else (2 if t <= 10 else 3),
                "Set": 1,
                "Condition": "ByProb",
                "Ha": 10,
                "pHa": 1.0,
                "La": 10,
                "LotShapeA": "-",
                "LotNumA": 1,
                "Hb": 30,
                "pHb": 0.5,
                "Lb": -5,
                "LotShapeB": "-",
                "LotNumB": 1,
                "Amb": 0,
                "Corr": 0,
                "Order": 1 if t <= 5 else (2 if t <= 10 else 3),
                "Trial": ((t - 1) % 5) + 1,
                "Button": "R",
                "B": t % 2,
                "Payoff": 10.0,
                "Forgone": 30.0 if t % 2 == 0 else -5.0,
                "RT": np.nan if t <= 5 else 600.0,
                "Apay": 10.0,
                "Bpay": 30.0,
                "Feedback": 0 if t <= 5 else 1,
                "block": 1,
            }
        )
    return pd.DataFrame(rows)


def test_history_integration_fails_on_missing_p_pop_and_tracks_audit() -> None:
    events = [
        HistoryEvent("d1", "u_val", 1.0, "train_sig_1", "A", population_prob_b=0.45),
        HistoryEvent("d2", "u_val", 2.0, "train_sig_2", "B", population_prob_b=None),
        HistoryEvent("d3", "u_val", 3.0, "val_sig_1", "A", population_prob_b=0.55),
        HistoryEvent("d4", "u_other", 1.5, "train_sig_1", "B", population_prob_b=0.60),
        HistoryEvent("d5", "u_val", 5.0, "val_sig_2", "B", population_prob_b=0.50),
    ]
    # Strict runner default MUST raise loudly on missing population_prob_b (never silently drop or fill 0.5!)
    with pytest.raises(ValueError, match="Missing population_prob_b"):
        build_eligible_history_with_audit(
            events,
            target_user_id="u_val",
            target_time=4.0,
            target_decision_id="d_tgt",
            population_model_training_users={"u_tr1"},
        )
    # Coverage verifier also catches missing p_pop and cross-user overlap
    with pytest.raises(ValueError, match="Incomplete population probability coverage"):
        verify_population_prob_coverage(
            events,
            val_users={"u_val"},
            population_model_training_users={"u_tr1"},
        )
    with pytest.raises(ValueError, match="Cross-user contamination"):
        verify_population_prob_coverage(
            events,
            val_users={"u_val"},
            population_model_training_users={"u_val"},
        )
    # Audited non-failing mode reports exact rejection reasons
    hist, audit = collect_eligible_user_history_with_audit(
        events,
        target_user_id="u_val",
        target_time=4.0,
        target_decision_id="d_tgt",
        population_model_training_users={"u_tr1"},
        require_population_prob=True,
        fail_on_missing_population_prob=False,
    )
    assert [e.decision_id for e in hist] == ["d1", "d3"]
    assert audit["eligible_before_prob_check"] == 3
    assert audit["rejected_missing_population_prob"] == 1
    assert audit["rejected_other_user"] == 1
    assert audit["rejected_future_or_current_time"] == 1


def test_simulate_delta_runner_retains_full_train_sig_history() -> None:
    events = [
        HistoryEvent("d1", "u_val", 1.0, "train_sig_A", "A", population_prob_b=0.40),
        HistoryEvent("d2", "u_val", 2.0, "train_sig_B", "B", population_prob_b=0.65),
        HistoryEvent("d3", "u_val", 3.0, "val_sig_X", "A", population_prob_b=0.52),
        HistoryEvent("d4", "u_val", 4.0, "val_sig_Y", "B", population_prob_b=0.48),
    ]
    seen_lengths: list[int] = []

    def _mock_fit_predict(hist: list[HistoryEvent], tgt: HistoryEvent) -> float:
        seen_lengths.append(len(hist))
        assert all(e.user_id == tgt.user_id for e in hist)
        assert all(e.timestamp_order < tgt.timestamp_order for e in hist)
        return float(tgt.population_prob_b or 0.5)

    cov = verify_population_prob_coverage(
        events,
        val_users={"u_val"},
        population_model_training_users={"u_tr"},
    )
    assert cov == {
        "eligible_val_user_trials": 4,
        "with_population_prob": 4,
        "missing_population_prob": 0,
    }
    preds, totals = simulate_delta_personalization_with_history(
        events,
        [events[2], events[3]],
        population_model_training_users={"u_tr"},
        fit_predict_fn=_mock_fit_predict,
    )
    assert preds.shape == (2,)
    assert seen_lengths == [2, 3]  # Includes BOTH earlier train_sigs!
    assert totals["accepted"] == 5
    assert totals["rejected_missing_population_prob"] == 0


def test_k_budget_recomputation_and_perturbation_isolation() -> None:
    df = _synthetic_cpc18_user(n_trials=15)
    prior = df.iloc[:14].copy()
    tgt = df.iloc[[14]].copy()
    for k in (0, 1, 3, 5, 10):
        f_orig = build_k_budget_features_from_scratch(prior, tgt, k_budget=k)
        assert f_orig.shape == (1, 138)
        prior_mut = prior.copy()
        cutoff = max(0, len(prior) - k)
        if cutoff > 0:
            prior_mut.loc[: cutoff - 1, "B"] = 1 - prior_mut.loc[: cutoff - 1, "B"]
            prior_mut.loc[: cutoff - 1, "Payoff"] = -99999.0
        fb0 = prior_mut["Feedback"] == 0
        prior_mut.loc[fb0, "Payoff"] = 55555.0
        tgt_mut = tgt.copy()
        tgt_mut.loc[:, "B"] = 1 - tgt_mut["B"]
        tgt_mut.loc[:, "Payoff"] = -77777.0
        f_mut = build_k_budget_features_from_scratch(prior_mut, tgt_mut, k_budget=k)
        a = f_orig.to_numpy(dtype=np.float64)
        b = f_mut.to_numpy(dtype=np.float64)
        assert bool((np.isnan(a) == np.isnan(b)).all())
        fin = ~np.isnan(a)
        assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0


def test_twin2k_chronology_and_w4_resolution() -> None:
    assert W4_VERIFIED_NEW_QUESTION_COUNT == 0
    assert len(W4_ARM_ASSIGNMENT_COLS) == 13
    assert len(W4_PIPED_EMBEDDED_COLS) == 1
    assert len(W4_Q295_REPEATED_LOOP_COLS) == 40
    # Synthetic W3 < W2 inversion must be flagged and excluded (NOT silently reordered)
    d1, _ = parse_wave_dates(
        pd.Series(["2025-01-30 10:00:00", "2025-01-30 10:00:00"]), wave=1
    )
    d2, _ = parse_wave_dates(
        pd.Series(["02/10/2025 10:00", "02/15/2025 10:00"]), wave=2
    )
    d3, _ = parse_wave_dates(
        pd.Series(["02/12/2025 10:00", "02/14/2025 10:00"]), wave=3
    )
    d4, _ = parse_wave_dates(
        pd.Series(["02/26/2025 10:00", "02/26/2025 10:00"]), wave=4
    )
    chrono = check_participant_wave_chronology({1: d1, 2: d2, 3: d3, 4: d4})
    assert chrono["w2_w3_inversion_count"] == 1
    assert list(chrono["eligible_strict_chrono_mask"]) == [True, False]
    fams = classify_wave4_target_families(
        ["Repeated item text"],
        {
            "r1": "Repeated item text",
            "comp": "Derived score",
            "new_unk": "Novel wording",
        },
        composite_col_names={"comp"},
    )
    paths = build_wave_eligibility_paths(fams)
    assert paths["test_retest_prediction"] == ["r1"]
    assert paths["new_question_prediction"] == []
    assert set(paths["excluded_from_new_question"]) == {"comp", "new_unk"}


def test_multilingual_runners_use_cleaned_splits_and_preserve_conflicts() -> None:
    tr = pd.DataFrame(
        {
            "text": ["Hello!", "Hello!", "Conflict", "Conflict", "Unique"],
            "anger": [1, 1, 1, 0, 0],
            "disgust": [np.nan, np.nan, np.nan, np.nan, np.nan],
            "fear": [0, 0, 0, 0, 1],
            "joy": [0, 0, 0, 1, 0],
            "sadness": [0, 0, 0, 0, 0],
            "surprise": [0, 0, 0, 0, 0],
        }
    )
    dv = pd.DataFrame(
        {
            "text": ["Dev one", "Dev one", "Hello!"],
            "anger": [0, 0, 1],
            "disgust": [np.nan, np.nan, np.nan],
            "fear": [0, 0, 0],
            "joy": [1, 1, 0],
            "sadness": [0, 0, 0],
            "surprise": [0, 0, 0],
        }
    )
    te = pd.DataFrame(
        {
            "text": ["Test one", "Test one", "Unique"],
            "anger": [0, 0, 0],
            "disgust": [np.nan, np.nan, np.nan],
            "fear": [1, 1, 1],
            "joy": [0, 0, 0],
            "sadness": [0, 0, 0],
            "surprise": [0, 0, 0],
        }
    )
    tr_copy = tr.copy(deep=True)
    prep = prepare_brighter_splits(tr, dv, te)
    prep_bt = bt_prepare_brighter_splits(tr, dv, te)
    pd.testing.assert_frame_equal(tr, tr_copy)  # Raw df untouched!
    assert "disgust" in prep["unannotated_labels"]
    assert "disgust" not in prep["annotated_labels"]
    assert len(prep["train_df"]) == 4  # Exact dup collapsed, conflict rows BOTH kept!
    assert int(prep["train_df"]["has_label_conflict"].sum()) == 2
    assert len(prep["dev_df"]) == 1  # Dup removed AND train overlap excluded!
    assert len(prep["test_df"]) == 1
    assert prep["exact_train_test_text_overlap_excluded"] == 1
    assert prep["exact_train_dev_text_overlap_excluded"] == 1
    assert len(prep_bt["test_df"]) == 1

    # LID runner keeps native when Romanized is empty and separates Devanagari siblings as unknown
    ba = (
        [
            {
                "language": "Hindi",
                "native sentence": f"हिंदी वाक्य संख्या {i}",
                "romanized sentence": "",
            }
            for i in range(5)
        ]
        + [
            {
                "language": "Gujarati",
                "native sentence": f"ગુજરાતી વાક્ય નંબર {i}",
                "romanized sentence": f"gujarati vakya number {i}",
            }
            for i in range(5)
        ]
        + [
            {
                "language": "Hindi",
                "native sentence": f"किताब संख्या {i}",
                "romanized sentence": f"kitab sankhya {i}",
            }
            for i in range(5)
        ]
        + [
            {
                "language": "Marathi",
                "native sentence": "हे मराठी वाक्य आहे",
                "romanized sentence": "he marathi vakya aahe",
            }
        ]
    )
    eng = [f"English sample sentence number {i}!" for i in range(5)]
    tr_l, te_l, meta = prepare_lid_splits(ba, eng, seed=42)
    assert meta["unsupported_devanagari_reserved_for_gate"] == 2
    assert meta["rejection_gate_default_thresholds_unset"] is True
    assert "unknown" not in set(tr_l["label"]) | set(te_l["label"])


def test_uci_strict_contracts_and_preprocessor_partitioning() -> None:
    df_cols = [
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
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "Age at enrollment",
        "International",
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
        "Target",
    ]
    h = build_uci_horizon_feature_lists(df_cols)
    assert len(h["ADMISSION_STRICT"]) == 18
    assert len(h["SEMESTER_1_STRICT"]) == 28
    for col in POST_ADMISSION_EXCLUDED_COLS:
        assert col not in h["ADMISSION_STRICT"]
        assert col not in h["SEMESTER_1_STRICT"]
    assert all("2nd sem" not in c for c in h["SEMESTER_1_STRICT"])
    assert all("1st sem" not in c for c in h["ADMISSION_STRICT"])
    prep = _build_preprocessor(h["ADMISSION_STRICT"])
    cat_step = {name: tf for name, tf, _ in prep.transformers}["cat"]
    assert cat_step.named_steps["imp"].fill_value == -1
    assert cat_step.named_steps["ohe"].handle_unknown == "ignore"
    assert all(c in h["ADMISSION_STRICT"] for c in CATEGORICAL_COLS)


def test_algorithm_preprocessing_factories_independent_and_parity() -> None:
    for algo in (
        "logreg",
        "xgboost",
        "catboost",
        "lightgbm",
        "bayesian_delta",
        "tfidf",
        "transformer",
    ):
        s1 = build_algorithm_pipeline_spec(
            algo, num_cols=["x1", "x2"], cat_cols=["LotShapeB"]
        )  # type: ignore[arg-type]
        s2 = build_algorithm_pipeline_spec(
            algo, num_cols=["x1", "x2"], cat_cols=["LotShapeB"]
        )  # type: ignore[arg-type]
        assert s1["uses_global_state"] is False
        if not isinstance(s1["transformer"], str):
            assert s1["transformer"] is not s2["transformer"]
            _ = clone(s1["transformer"])
    ok, issues = validate_feature_schema_parity(
        pd.DataFrame({"x1": [1.0], "x2": [2.0]}),
        expected_features=["x1", "x2"],
        target_blacklist={"B", "Target"},
    )
    assert ok is True and issues == []
    fp1 = compute_schema_fingerprint(["x1", "x2"], schema_version="v1")
    fp2 = compute_schema_fingerprint(["x2", "x1"], schema_version="v1")
    assert fp1 != fp2


def test_cold_start_runner_auth_validation_dry_run_and_checkpoint() -> None:
    # Invalid dataset x experiment combinations rejected
    with pytest.raises(ValueError, match="Invalid"):
        train_cold_start.validate_dataset_experiment("twin2k", "mirror_augmentation")
    with pytest.raises(ValueError, match="Invalid"):
        train_cold_start.validate_dataset_experiment("cpc18", "test_retest")

    # Unauthorized --train and --resume MUST fail closed without --confirm-training
    with pytest.raises(SystemExit, match="confirm-training"):
        train_cold_start.main(
            ["--dataset", "cpc18", "--experiment", "pure_cold_start", "--train"]
        )
    with pytest.raises(SystemExit, match="confirm-training"):
        train_cold_start.main(
            ["--dataset", "cpc18", "--experiment", "pure_cold_start", "--resume"]
        )

    # Dry-run writes zero artifacts
    art_dir = Path("artifacts/experimental/phase01_5_0_3b")
    existed_before = art_dir.exists()
    rc = train_cold_start.main(
        ["--dataset", "cpc18", "--experiment", "personalization", "--dry-run"]
    )
    assert rc == 0
    assert art_dir.exists() == existed_before

    # Resource estimator stays within RTX 5050 Laptop GPU (8 GB) & 16 GB RAM budget
    cfg = train_cold_start.load_yaml_config(train_cold_start.DEFAULT_CONFIG)
    est = train_cold_start.estimate_resources(
        cfg, dataset="cpc18", experiment="pure_cold_start"
    )
    assert est["estimated_peak_vram_gb"] <= cfg["hardware"]["vram_gb"]
    assert est["estimated_peak_ram_gb"] <= cfg["hardware"]["ram_gb"]
    assert est["sequential_gpu_only"] is True

    # Checkpoint compatibility rejects mismatched schema / seed / budget
    id_a = train_cold_start.compute_checkpoint_identity(
        dataset="cpc18",
        dataset_sha256="aaa",
        feature_schema_hash="s1",
        split_fingerprint="sp1",
        algorithm_config={"C": [0.1]},
        device="cuda",
        seed=42,
        protocol="A",
        evidence_budget=5,
    )
    id_b = train_cold_start.compute_checkpoint_identity(
        dataset="cpc18",
        dataset_sha256="aaa",
        feature_schema_hash="s2",
        split_fingerprint="sp1",
        algorithm_config={"C": [0.1]},
        device="cuda",
        seed=42,
        protocol="A",
        evidence_budget=5,
    )
    ok, mismatches = train_cold_start.check_checkpoint_compatible(id_a, id_b)
    assert ok is False
    assert any("feature_schema_hash" in m for m in mismatches)
