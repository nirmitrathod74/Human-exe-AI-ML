"""Verification tests for CPC18 V2 data preparation, cache integrity & real-history parity (Phase 01.4.2).

Zero model training, zero estimator fitting, zero sealed holdout label access.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.features.cpc18_combined import TEMPORAL_IMPL_VERSION
from src.features.cpc18_temporal import (
    DEFAULT_PARTITION_MANIFEST,
    FORBIDDEN_CURRENT_TRIAL_COLS,
    IDENTIFIER_COLS,
    assign_chronology,
    build_cpc18_temporal_features,
)
from src.inference.cpc18_predictor import (
    CPC18HistoricalDecision,
    CPC18OptionSpec,
    CPC18Predictor,
    CPC18Scenario,
)
from training.prepare_cpc18_v2_data import (
    TASK_NAME,
    DataPreparationAuthorization,
    DataPreparationAuthorizationError,
    DataPreparationError,
    _atomic_write_parquet,
    _verify_shuffle_invariance,
    authorize_data_preparation,
    check_existing_v2_cache,
    prepare_cpc18_v2_caches,
    require_data_preparation_authorization,
)
from training.prepare_cpc18_v2_data import main as prep_main

ML_ROOT = Path(__file__).resolve().parents[1]
V2_CACHE_DIR = ML_ROOT / "experiments" / "cpc18_v2" / "cache"
RAW_CPC18 = ML_ROOT / "data" / "external" / "cpc18" / "all_cpc18_raw_data.csv"


def test_data_preparation_authorization_guards(tmp_path: Path) -> None:
    with pytest.raises(DataPreparationAuthorizationError):
        authorize_data_preparation(TASK_NAME, confirm=False, source="test")
    with pytest.raises(DataPreparationAuthorizationError):
        authorize_data_preparation(TASK_NAME, confirm=True, source="   ")
    with pytest.raises(DataPreparationAuthorizationError):
        require_data_preparation_authorization(TASK_NAME, None)

    forged = DataPreparationAuthorization(
        task_name=TASK_NAME, source="test", _signature="0" * 64
    )
    with pytest.raises(DataPreparationAuthorizationError):
        require_data_preparation_authorization(TASK_NAME, forged)

    # CLI without --confirm-prepare-data MUST fail closed
    with pytest.raises(DataPreparationAuthorizationError):
        prep_main(["--prepare-data"])

    # CLI dry-run (no flags) succeeds without touching filesystem
    assert prep_main([]) == 0

    # Refuses to write into protected V1 cache directory
    auth = authorize_data_preparation(TASK_NAME, confirm=True, source="test")
    v1_dir = ML_ROOT / "experiments" / "issue08" / "cache"
    with pytest.raises(DataPreparationError, match="protected V1"):
        prepare_cpc18_v2_caches(cache_dir_override=v1_dir, authorization=auth)

    # Atomic write failure cleans up temporary file and leaves target untouched
    target = tmp_path / "sample.parquet"
    target.write_bytes(b"existing_valid")
    with pytest.raises(DataPreparationError, match="validation failed"):
        _atomic_write_parquet(pd.DataFrame({"a": [1, 2, 3]}), target, expected_rows=999)
    assert target.read_bytes() == b"existing_valid"
    assert not list(tmp_path.glob("*.tmp.*"))


def test_v2_cache_exists_complete_no_test_cache_and_zero_leakage() -> None:
    meta_path = V2_CACHE_DIR / "cache_meta.json"
    tr_path = V2_CACHE_DIR / "train.parquet"
    va_path = V2_CACHE_DIR / "val.parquet"
    assert meta_path.exists(), "V2 cache_meta.json missing"
    assert tr_path.exists(), "V2 train.parquet missing"
    assert va_path.exists(), "V2 val.parquet missing"
    assert not (V2_CACHE_DIR / "test.parquet").exists(), (
        "Must NOT create V2 test.parquet"
    )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["temporal_impl_version"] == TEMPORAL_IMPL_VERSION
    assert meta["cache_version"] == "v2"
    assert meta["sealed_holdout_labels_accessed"] is False
    assert meta["test_cache_generated"] is False
    assert meta["training_executed"] is False
    assert meta["holdout_rows_skipped_before_load"] == 104_250
    assert meta["n_features"] == 110
    assert meta["n_context_features"] == 41
    assert meta["n_history_features"] == 52
    assert meta["n_extended_features"] == 17

    feat_cols = list(meta["feature_columns"])
    assert not (
        set(feat_cols) & (set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS))
    )

    # Verify cache compatibility checker accepts valid V2 cache & rejects mutated meta
    ok, reasons = check_existing_v2_cache(V2_CACHE_DIR, meta["semantic_identity"])
    assert ok and reasons == []

    bad_id = {**meta["semantic_identity"], "temporal_impl_version": "legacy_v1"}
    ok_bad, _ = check_existing_v2_cache(V2_CACHE_DIR, bad_id)
    assert not ok_bad

    # Verify row counts & zero participant overlap using parquet metadata + ID column only
    tr_meta = pq.ParquetFile(tr_path).metadata
    va_meta = pq.ParquetFile(va_path).metadata
    assert tr_meta.num_rows == 486_000
    assert va_meta.num_rows == 104_250

    tr_users = set(pd.read_parquet(tr_path, columns=["SubjID"])["SubjID"].unique())
    va_users = set(pd.read_parquet(va_path, columns=["SubjID"])["SubjID"].unique())
    assert len(tr_users) == 648
    assert len(va_users) == 139
    assert tr_users.isdisjoint(va_users)

    # Verify NO holdout participant appears in V2 caches
    man = pd.read_csv(DEFAULT_PARTITION_MANIFEST)
    holdout_users = set(man.loc[man["partition"] == "test", "SubjID"].tolist())
    assert tr_users.isdisjoint(holdout_users)
    assert va_users.isdisjoint(holdout_users)

    # Verify train quality report has zero Inf columns
    assert meta["train_feature_quality"]["non_finite_columns"] == []


def test_real_training_histories_online_offline_parity_and_shuffle_invariance() -> None:
    """Verify online CPC18Predictor features match corrected V2 train.parquet on real train users."""
    meta = json.loads((V2_CACHE_DIR / "cache_meta.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = list(meta["feature_columns"])
    man = pd.read_csv(DEFAULT_PARTITION_MANIFEST)
    tr_users_all = set(man.loc[man["partition"] == "train", "SubjID"].tolist())

    # Pick one ByProb and one ByFB participant strictly from TRAIN partition (zero holdout!)
    tr_idx = pd.read_parquet(
        V2_CACHE_DIR / "train.parquet", columns=["SubjID", "Condition"]
    )
    # Pick a non-first ByProb participant and one ByFB participant (zero holdout!)
    u_bp_candidates = tr_idx.loc[tr_idx["Condition"] == "ByProb", "SubjID"].unique()
    u_bp2 = int(u_bp_candidates[5])
    u_bf = int(tr_idx.loc[tr_idx["Condition"] == "ByFB", "SubjID"].iloc[0])
    selected = {u_bp2, u_bf}
    assert selected.issubset(tr_users_all)

    chunks = [
        c.loc[c["SubjID"].isin(selected)]
        for c in pd.read_csv(RAW_CPC18, chunksize=50_000)
    ]
    raw_sub = pd.concat(chunks, ignore_index=True)
    assert len(raw_sub) == 1500

    # Shuffle invariance check on real train users (both ByProb and ByFB!)
    assert _verify_shuffle_invariance(
        raw_sub, feat_cols, sample_users=[u_bp2, u_bf], seed=123
    )

    # Independent chronological Python reference check across ALL 1500 rows for both users
    ordered_sub = assign_chronology(raw_sub)
    temp_sub = build_cpc18_temporal_features(ordered_sub).features
    for u in (u_bp2, u_bf):
        m = (ordered_sub["SubjID"] == u).to_numpy()
        ou = ordered_sub[m].reset_index(drop=True)
        tu = temp_sub[m].reset_index(drop=True)
        gh: dict[int, list[float]] = {}
        gp: dict[int, list[float]] = {}
        for i, r in ou.iterrows():
            gid = int(r["GameID"])
            hist_b = gh.get(gid, [])
            hist_p = [x for x in gp.get(gid, []) if math.isfinite(x)]
            exp_hb = float(np.mean(hist_b)) if hist_b else float("nan")
            exp_hp = float(np.mean(hist_p)) if hist_p else float("nan")
            act_hb = float(tu.loc[i, "hist_choice_b_rate_game"])
            act_hp = float(tu.loc[i, "hist_displayed_payoff_mean_game"])
            assert (math.isnan(exp_hb) and math.isnan(act_hb)) or math.isclose(
                exp_hb, act_hb, abs_tol=1e-12
            )
            assert (math.isnan(exp_hp) and math.isnan(act_hp)) or math.isclose(
                exp_hp, act_hp, abs_tol=1e-12
            )
            gh.setdefault(gid, []).append(float(r["B"]))
            gp.setdefault(gid, []).append(
                float(r["Payoff"]) if int(r["Feedback"]) == 1 else float("nan")
            )

    # Load V2 cache rows ONLY for those 2 train users
    v2_tr = pd.read_parquet(
        V2_CACHE_DIR / "train.parquet",
        filters=[("SubjID", "in", [u_bp2, u_bf])],
    )
    pred = CPC18Predictor.load(max_threads=1)
    try:
        for uid, cond, check_steps in (
            (u_bp2, "ByProb", [0, 1, 5, 6, 24, 25, 100, 749]),
            (u_bf, "ByFB", [0, 4, 5, 149, 150, 151, 200, 749]),
        ):
            ou = ordered_sub[ordered_sub["SubjID"] == uid].reset_index(drop=True)
            cu = (
                v2_tr[v2_tr["SubjID"] == uid]
                .sort_values(["chrono_phase", "Order", "Trial"])
                .reset_index(drop=True)
            )

            # Build strict typed scenario & historical events from real train rows
            events: list[CPC18HistoricalDecision] = []
            scenarios: list[CPC18Scenario] = []
            for idx, r in ou.iterrows():
                oa = CPC18OptionSpec(
                    high_payoff=float(r["Ha"]),
                    prob_high=float(r["pHa"]),
                    low_payoff=float(r["La"]),
                    lot_shape=str(r["LotShapeA"]),  # type: ignore[arg-type]
                    lot_num=int(r["LotNumA"]),
                )
                ob = CPC18OptionSpec(
                    high_payoff=float(r["Hb"]),
                    prob_high=float(r["pHb"]),
                    low_payoff=float(r["Lb"]),
                    lot_shape=str(r["LotShapeB"]),  # type: ignore[arg-type]
                    lot_num=int(r["LotNumB"]),
                )
                fb = 1 if int(r["Feedback"]) == 1 else 0
                sc = CPC18Scenario(
                    participant_id=f"tr_{uid}",
                    session_id=f"sess_{uid}",
                    game_id=int(r["GameID"]),
                    condition=cond,  # type: ignore[arg-type]
                    game_order=int(r["Order"]),
                    trial_position=int(r["Trial"]),
                    experimental_block=int(r["block"]),
                    feedback_available=fb,  # type: ignore[arg-type]
                    ambiguity=1 if int(r["Amb"]) == 1 else 0,
                    correlation=float(r["Corr"]),
                    option_a=oa,
                    option_b=ob,
                )
                ev = CPC18HistoricalDecision(
                    event_id=f"{uid}:{idx}",
                    participant_id=f"tr_{uid}",
                    session_id=f"sess_{uid}",
                    game_id=int(r["GameID"]),
                    condition=cond,  # type: ignore[arg-type]
                    game_order=int(r["Order"]),
                    trial_position=int(r["Trial"]),
                    experimental_block=int(r["block"]),
                    feedback_available=fb,  # type: ignore[arg-type]
                    ambiguity=1 if int(r["Amb"]) == 1 else 0,
                    correlation=float(r["Corr"]),
                    option_a=oa,
                    option_b=ob,
                    selected_choice="B" if int(r["B"]) == 1 else "A",
                    displayed_payoff=float(r["Payoff"]) if fb == 1 else None,
                    displayed_forgone=float(r["Forgone"]) if fb == 1 else None,
                )
                scenarios.append(sc)
                events.append(ev)

            for step in check_steps:
                online = pred.build_online_features(scenarios[step], events[:step])
                row_v2: Any = cu.iloc[step]
                for col in feat_cols:
                    ov = float(online[col])
                    cv = float(row_v2[col])
                    if math.isnan(cv):
                        assert math.isnan(ov), (
                            f"{cond} u={uid} step={step} col={col}: v2=NaN online={ov}"
                        )
                    else:
                        assert not math.isnan(ov), (
                            f"{cond} u={uid} step={step} col={col}: v2={cv} online=NaN"
                        )
                        assert math.isclose(ov, cv, rel_tol=1e-5, abs_tol=1e-4), (
                            f"{cond} u={uid} step={step} col={col}: online={ov} v2={cv}"
                        )
    finally:
        pred.close()


# ---------------------------------------------------------------------------
# Phase 01.4.2.1 Extension — V2 training runner, math, metrics, nested CV
# & multilingual processing foundation tests (ZERO real model fitting!)
# ---------------------------------------------------------------------------


def test_v2_ablation_schemas_and_cli_dispatch_isolation() -> None:
    from training import train_cpc18
    from training.cpc18_v2_pipeline import (
        TASK_NAME_V2,
        build_catboost_params,
        build_feature_ablation_schemas,
        build_lightgbm_params,
        build_logistic_regression_pipeline,
        build_xgboost_params,
        estimate_v2_compute_plan,
        v2_study_name,
    )

    meta = json.loads((V2_CACHE_DIR / "cache_meta.json").read_text(encoding="utf-8"))
    schemas = build_feature_ablation_schemas(meta["feature_columns"])
    assert schemas["CONTEXT_ONLY"].n_features == 41
    assert schemas["HISTORY_ONLY"].n_features == 52
    assert schemas["CORE_93"].n_features == 93
    assert schemas["EXTENDED_110"].n_features == 110
    assert schemas["EXTENDED_DEDUP_106"].n_features == 106
    assert len({s.schema_fingerprint for s in schemas.values()}) == 5

    # Algorithm builders construct cleanly without fitting
    lr = build_logistic_regression_pipeline(C=0.5)
    assert list(lr.named_steps.keys()) == ["imputer", "scaler", "clf"]
    assert (
        build_lightgbm_params(
            {
                "learning_rate": 0.05,
                "num_leaves": 63,
                "max_depth": 7,
                "min_child_samples": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
            }
        )["metric"]
        == "binary_logloss"
    )
    assert (
        build_xgboost_params(
            {
                "learning_rate": 0.05,
                "max_depth": 6,
                "min_child_weight": 10.0,
                "gamma": 0.5,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
            },
            device="cuda",
        )["objective"]
        == "binary:logistic"
    )
    assert (
        build_catboost_params(
            {
                "learning_rate": 0.05,
                "depth": 6,
                "l2_leaf_reg": 3.0,
                "random_strength": 1.0,
            },
            task_type="CPU",
        )["thread_count"]
        == 10
    )
    assert "devices" in build_catboost_params(
        {"learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0, "random_strength": 1.0},
        task_type="GPU",
    )

    # V2 config routes exclusively to V2 (never V1!)
    assert train_cpc18._is_v2_config("configs/cpc18_v2.yaml") is True
    assert train_cpc18._is_v2_config("configs/cpc18_individual.yaml") is False
    dr = train_cpc18.dry_run("configs/cpc18_v2.yaml")
    assert dr["pipeline_version"] == "v2"
    assert dr["training_executed"] is False
    assert dr["fitting_calls"] == 0
    assert "experiments/cpc18_v2" in dr["planned_outputs"]["experiment_dir"]
    assert "artifacts/cpc18_individual/v2" in dr["planned_outputs"]["artifact_dir"]
    ev = train_cpc18.evaluate("configs/cpc18_v2.yaml")
    v2_meta = ML_ROOT / "artifacts" / "cpc18_individual" / "v2" / "metadata.json"
    expected_status = (
        "EVALUATED_ARTIFACT_EXISTS"
        if v2_meta.exists()
        else "NO_TRAINED_CPC18_ARTIFACT_YET"
    )
    assert ev["status"] == expected_status
    assert "v2" in ev["artifact_dir"]
    assert "v2" in v2_study_name("lgb", outer_fold=0)
    plan = estimate_v2_compute_plan("configs/cpc18_v2.yaml")
    assert plan["total_planned_fits"] == 5 * 3 * 45 + 5 * 3 + 5 * 3 + (3 + 5)
    assert plan["training_executed"] is False
    # Authorization mismatch (V1 token passed to V2 config) must fail closed!
    with pytest.raises(Exception, match="mismatch"):
        from training._cli_common import authorize_training

        v1_tok = authorize_training(train_cpc18.TASK_NAME, confirm=True, source="test")
        train_cpc18.run_training("configs/cpc18_v2.yaml", authorization=v1_tok)
    assert TASK_NAME_V2 != train_cpc18.TASK_NAME


def test_ensemble_objective_gradient_finite_diff_and_metrics_edge_cases() -> None:
    from training.cpc18_v2_pipeline import (
        compute_all_v2_metrics,
        compute_brier_score,
        compute_ece,
        compute_participant_macro_log_loss,
        ensemble_logloss_and_gradient,
        participant_paired_bootstrap_ci,
        participant_sample_weights,
        select_optimal_threshold,
    )

    # Exact central finite-difference verification of ensemble analytical gradient
    P = np.array(
        [
            [0.2, 0.4, 0.7],
            [0.8, 0.6, 0.9],
            [0.3, 0.2, 0.5],
            [0.9, 0.7, 0.4],
            [0.1, 0.3, 0.2],
        ],
        dtype=np.float64,
    )
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    u = np.array(["a", "a", "b", "b", "b"])
    a = participant_sample_weights(u)
    assert math.isclose(float(a.sum()), 1.0, abs_tol=1e-12)
    # User 'a' (2 rows) and user 'b' (3 rows) each get exact total weight 0.5
    assert math.isclose(float(a[:2].sum()), 0.5, abs_tol=1e-12)
    assert math.isclose(float(a[2:].sum()), 0.5, abs_tol=1e-12)

    w = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    loss, grad = ensemble_logloss_and_gradient(w, P, y, a)
    assert math.isfinite(loss)
    eps = 1e-6
    num_grad = np.zeros_like(w)
    for j in range(len(w)):
        dw = np.zeros_like(w)
        dw[j] = eps
        lp, _ = ensemble_logloss_and_gradient(w + dw, P, y, a)
        lm, _ = ensemble_logloss_and_gradient(w - dw, P, y, a)
        num_grad[j] = (lp - lm) / (2.0 * eps)
    assert np.allclose(grad, num_grad, atol=1e-7, rtol=1e-6)

    # Hand-calculated metrics & edge cases
    m_perf = compute_all_v2_metrics(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [1, 1, 2, 2], threshold=0.5
    )
    assert (
        m_perf["accuracy"] == 1.0
        and m_perf["specificity"] == 1.0
        and m_perf["f1"] == 1.0
    )
    assert math.isclose(
        compute_brier_score([0, 1], [0.2, 0.7]), (0.04 + 0.09) / 2.0, abs_tol=1e-12
    )
    ece, bins = compute_ece([0, 1], [0.05, 0.95], n_bins=5)
    assert math.isclose(ece, 0.05, abs_tol=1e-12)
    assert sum(1 for b in bins if b["count"] == 0) == 3  # Empty bins explicitly skipped

    # Single-class labels return None for undefined balanced_accuracy / roc_auc / pr_auc
    m_single = compute_all_v2_metrics([1, 1, 1], [0.6, 0.7, 0.8], [1, 2, 3])
    assert m_single["roc_auc"] is None and m_single["specificity"] is None

    # Invalid inputs rejected strictly
    for bad_y, bad_p in (
        ([], []),
        ([0, 1], [0.5]),
        ([0, 1], [np.nan, 0.5]),
        ([0, 1], [-0.2, 0.5]),
        ([0, 2], [0.5, 0.5]),
    ):
        with pytest.raises(ValueError):
            compute_participant_macro_log_loss(bad_y, bad_p, [1] * len(bad_y))

    # Tie-breaking selects threshold closest to 0.5
    thr, _ = select_optimal_threshold(
        [0, 1], [0.2, 0.8], metric="balanced_accuracy", grid=[0.3, 0.4, 0.5, 0.6, 0.7]
    )
    assert math.isclose(thr, 0.5, abs_tol=1e-12)

    # Participant paired bootstrap CI preserves participant clusters
    ci = participant_paired_bootstrap_ci(
        y,
        np.array([0.1, 0.9, 0.2, 0.8, 0.4]),
        np.array([0.5] * 5),
        u,
        n_resamples=200,
        seed=42,
    )
    assert ci["ci_low"] <= ci["mean_delta_log_loss"] <= ci["ci_high"]


def test_nested_cv_mock_orchestration_zero_leakage() -> None:
    from training.cpc18_v2_pipeline import (
        build_nested_cv_splits,
        run_nested_cv_orchestration,
    )

    rng = np.random.default_rng(7)
    n_users = 15
    u = np.repeat(np.arange(n_users), 10)
    X = rng.normal(size=(len(u), 4))
    y = rng.integers(0, 2, size=len(u))

    splits = build_nested_cv_splits(u, outer_folds=5, inner_folds=3)
    assert len(splits) == 5
    for sp in splits:
        assert len(sp["inner_folds"]) == 3
        assert sp["n_train_users"] + sp["n_val_users"] == n_users

    # Mock predictor (NO real estimator fit!)
    def _mock_fit_pred(Xtr, ytr, Xva, _yva):
        return np.full(len(Xva), float(np.mean(ytr)))

    res = run_nested_cv_orchestration(
        X, y, u, outer_folds=5, inner_folds=3, fit_predict_fn=_mock_fit_pred
    )
    assert res["oof_predictions"].shape == (len(y),)
    assert np.all(np.isfinite(res["oof_predictions"]))
    assert len(res["outer_macro_log_losses"]) == 5


def test_multilingual_processing_foundation_all_examples() -> None:
    from src.inference.localization import (
        analyze_multilingual_text,
        detect_scripts,
        normalize_indic_numerals,
    )

    cases = [
        ("I am worried about changing my job.", "en", ("Latin",)),
        ("मुझे नौकरी बदलने से डर लगता है।", "hi", ("Devanagari",)),
        ("મને નોકરી બદલવાથી ડર લાગે છે.", "gu", ("Gujarati",)),
        ("Mujhe job change karne se dar lagta hai.", "hi-Latn", ("Latin",)),
        ("Mane job change karvathi dar lage che.", "gu-Latn", ("Latin",)),
        ("Mane samaj nathi padti ki job change karu ke nahi.", "mul", ("Latin",)),
        ("Hu risk leva mate ready nathi.", "gu-Latn", ("Latin",)),
        ("Main abhi decision nahi lena chahta.", "hi-Latn", ("Latin",)),
        ("I don't want to leave my family.", "en", ("Latin",)),
        ("મારી પાસે ₹૫૦,૦૦૦ છે.", "gu", ("Gujarati",)),
        ("मेरे पास ₹५०,००० हैं।", "hi", ("Devanagari",)),
        ("Mare 12 LPA ni job accept karvi ke startup?", "gu-Latn", ("Latin",)),
    ]
    for txt, exp_lang, exp_scripts in cases:
        res = analyze_multilingual_text(txt, preferred_locale="en")
        assert res.original_text == txt  # Original preserved verbatim
        assert res.detected_scripts == exp_scripts, txt
        assert res.detected_language == exp_lang, (
            f"{txt!r} -> {res.detected_language!r}"
        )

    # Numerals normalized without destroying ₹ symbol or original text
    assert normalize_indic_numerals("₹૫૦,૦૦૦") == "₹50,000"
    assert normalize_indic_numerals("₹५०,०००") == "₹50,000"
    r_gu = analyze_multilingual_text("મારી પાસે ₹૫૦,૦૦૦ છે.", preferred_locale="gu")
    assert "₹50,000" in r_gu.numeric_tokens
    assert r_gu.preferred_output_locale == "gu"

    # Negation & emojis & marks preserved; empty / numeric / emoji / unknown handled honestly
    r_neg = analyze_multilingual_text(
        "I don't want to go 🙂   now", preferred_locale="hi"
    )
    assert "don't" in r_neg.normalized_text and "🙂" in r_neg.normalized_text
    assert (
        r_neg.preferred_output_locale == "hi"
    )  # Output override separate from detected input
    assert r_neg.detected_language == "en"

    for edge in ("", "   ", "12345", "🙂🔥"):
        re_ = analyze_multilingual_text(edge)
        assert re_.detected_language == "und" and re_.language_uncertain is True

    # Unsupported script does not force English
    r_jp = analyze_multilingual_text("こんにちは")
    assert r_jp.detected_language == "und" and detect_scripts("こんにちは") == (
        "Other",
    )


# ---------------------------------------------------------------------------
# Phase 01.4.2.2 — Nested CV execution path, smoke isolation, 106/110 parity,
# mock-traversed dry-run counts, GPU fallback & 10-domain multilingual checks
# ---------------------------------------------------------------------------


def test_condition_balanced_nested_cv_splits_and_single_class_guard() -> None:
    from training.cpc18_v2_pipeline import build_nested_cv_splits

    # 20 users: 14 ByProb, 6 ByFB (mirrors real CPC18 dev imbalance)
    n_u = 20
    u = np.repeat(np.arange(n_u), 10)
    cond = np.repeat(
        np.array(["ByProb"] * 14 + ["ByFB"] * 6),
        10,
    )
    y = np.tile([0, 1], n_u * 5).astype(np.int8)

    splits = build_nested_cv_splits(
        u, outer_folds=5, inner_folds=3, stratify_labels=cond, y_labels=y
    )
    assert len(splits) == 5
    seen_all: set[int] = set()
    for sp in splits:
        tr_u = set(u[sp["train_idx"]].tolist())
        va_u = set(u[sp["val_idx"]].tolist())
        assert tr_u.isdisjoint(va_u)
        assert seen_all.isdisjoint(va_u)
        seen_all |= va_u
        # Every outer validation fold must contain BOTH ByProb and ByFB participants
        vc = sp["val_strat_counts"]
        assert vc.get("ByProb", 0) > 0 and vc.get("ByFB", 0) > 0
        assert len(sp["inner_folds"]) == 3
    assert seen_all == set(range(n_u))

    # Single-class fold MUST fail closed
    y_const = np.ones_like(y)
    with pytest.raises(ValueError, match="binary"):
        build_nested_cv_splits(
            u, outer_folds=5, inner_folds=3, stratify_labels=cond, y_labels=y_const
        )


def test_mock_traversed_nested_execution_plan_exact_counts() -> None:
    from training.cpc18_v2_pipeline import dry_run_nested_execution_plan

    full_plan = dry_run_nested_execution_plan("configs/cpc18_v2.yaml", smoke=False)
    assert full_plan["traversed_production_function"] == "execute_nested_cv_pipeline"
    assert full_plan["training_executed"] is False
    assert full_plan["fitting_calls"] == 0
    fc = full_plan["counts"]
    assert fc["outer_folds"] == 5
    assert fc["inner_folds_total"] == 15
    assert fc["ablation_inner_fits"] == 5 * 5 * 3  # 5 outer x 5 schemas x 3 inner
    assert fc["tuning_trials"] == 5 * (20 + 15 + 10)  # independent per outer fold
    assert fc["tuning_inner_fits"] == 5 * 45 * 3
    assert fc["inner_oof_model_fits"] == 5 * 4 * 3  # LogReg + LGB + XGB + CB
    assert fc["ensemble_slsqp_fits"] == 5
    assert fc["calibration_ensemble_cv_fits"] == 5 * 3  # cross-fitted weights!
    assert fc["calibration_cv_fits"] == 5 * 2 * 3  # platt + isotonic across 3 inner
    assert fc["calibration_final_fits"] == 5 + 1  # 5 outer + 1 final dev
    assert fc["threshold_selections"] == 5
    assert fc["outer_refits"] == 5 * 4
    assert fc["outer_val_predictions"] == 5
    assert fc["final_dev_refits"] == 4
    assert fc["bootstrap_resamples"] == 1000

    smoke_plan = dry_run_nested_execution_plan("configs/cpc18_v2.yaml", smoke=True)
    sc = smoke_plan["counts"]
    assert sc["outer_folds"] == 2
    assert sc["inner_folds_total"] == 4
    assert sc["ablation_inner_fits"] == 2 * 5 * 2  # 2 outer x 5 schemas x 2 inner
    assert sc["tuning_trials"] == 2 * (2 + 2 + 2)
    assert sc["tuning_inner_fits"] == 2 * 6 * 2
    assert sc["calibration_ensemble_cv_fits"] == 2 * 2
    assert sc["outer_refits"] == 2 * 4
    assert sc["final_dev_refits"] == 4
    assert smoke_plan["training_executed"] is False


def test_smoke_cli_flags_auth_isolation_and_participant_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import cpc18_v2_pipeline, train_cpc18
    from training._cli_common import (
        TrainingAuthorizationError,
        authorize_training,
    )

    # Invalid smoke CLI flag combinations fail closed
    for bad in (
        ["--smoke-train", "--config", "configs/cpc18_v2.yaml"],
        ["--confirm-smoke-training", "--config", "configs/cpc18_v2.yaml"],
        [
            "--smoke-train",
            "--confirm-smoke-training",
            "--train",
            "--confirm-training",
        ],
        [
            "--smoke-train",
            "--confirm-smoke-training",
            "--dry-run",
            "--config",
            "configs/cpc18_v2.yaml",
        ],
        [
            "--smoke-train",
            "--confirm-smoke-training",
            "--config",
            "configs/cpc18_individual.yaml",
        ],
    ):
        with pytest.raises((TrainingAuthorizationError, ValueError)):
            train_cpc18.main(bad)

    # Smoke token rejected by full V2 & full V2 token rejected by smoke
    smoke_tok = authorize_training(
        cpc18_v2_pipeline.TASK_NAME_V2_SMOKE, confirm=True, source="unit_test"
    )
    full_tok = authorize_training(
        cpc18_v2_pipeline.TASK_NAME_V2, confirm=True, source="unit_test"
    )
    with pytest.raises(TrainingAuthorizationError, match="mismatch"):
        train_cpc18.run_training("configs/cpc18_v2.yaml", authorization=smoke_tok)
    with pytest.raises(TrainingAuthorizationError, match="mismatch"):
        train_cpc18.run_smoke_training("configs/cpc18_v2.yaml", authorization=full_tok)

    # Mocked CLI dispatch verifies exact routing to smoke vs full without training
    routed: list[tuple[str, str]] = []
    monkeypatch.setattr(
        cpc18_v2_pipeline,
        "run_cpc18_v2_smoke_training",
        lambda cfg_path, *, authorization=None: (
            routed.append(("smoke", cfg_path)) or {"mocked": True}
        ),
    )
    monkeypatch.setattr(
        cpc18_v2_pipeline,
        "run_cpc18_v2_training",
        lambda cfg_path, *, resume=False, authorization=None: (
            routed.append(("full", cfg_path)) or {"mocked": True}
        ),
    )
    assert (
        train_cpc18.main(
            [
                "--smoke-train",
                "--confirm-smoke-training",
                "--config",
                "configs/cpc18_v2.yaml",
            ]
        )
        == 0
    )
    assert (
        train_cpc18.main(
            ["--train", "--confirm-training", "--config", "configs/cpc18_v2.yaml"]
        )
        == 0
    )
    assert routed == [
        ("smoke", "configs/cpc18_v2.yaml"),
        ("full", "configs/cpc18_v2.yaml"),
    ]

    # Verify smoke participant selection on real train cache IDs/Conditions ONLY (no holdout!)
    tr_idx = pd.read_parquet(
        V2_CACHE_DIR / "train.parquet", columns=["SubjID", "Condition"]
    )
    sel = cpc18_v2_pipeline.select_smoke_participants(
        tr_idx, n_participants=40, seed=42
    )
    assert len(sel) == 40
    sub_conds = (
        tr_idx.loc[tr_idx["SubjID"].isin(sel), ["SubjID", "Condition"]]
        .drop_duplicates("SubjID")["Condition"]
        .value_counts()
        .to_dict()
    )
    assert sub_conds.get("ByProb", 0) > 0 and sub_conds.get("ByFB", 0) > 0
    assert int(tr_idx["SubjID"].isin(sel).sum()) == 40 * 750
    man = pd.read_csv(DEFAULT_PARTITION_MANIFEST)
    holdout_u = set(man.loc[man["partition"] == "test", "SubjID"].tolist())
    assert set(sel.tolist()).isdisjoint(holdout_u)


def test_logreg_fold_local_pipeline_params_no_fit() -> None:
    from training.cpc18_v2_pipeline import build_logistic_regression_pipeline

    pipe = build_logistic_regression_pipeline(C=0.25, max_iter=800, seed=99)
    imp = pipe.named_steps["imputer"]
    assert imp.strategy == "median"
    assert imp.add_indicator is True
    assert imp.keep_empty_features is True
    assert list(pipe.named_steps.keys()) == ["imputer", "scaler", "clf"]
    assert pipe.named_steps["clf"].C == 0.25
    assert pipe.named_steps["clf"].max_iter == 800


class _ConstProbModel:
    """Module-level picklable constant-probability dummy estimator (zero fitting)."""

    def __init__(self, p: float, n_features: int) -> None:
        self.classes_ = np.array([0, 1])
        self._p = float(p)
        self.n_features_in_ = int(n_features)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return np.column_stack([np.full(n, 1.0 - self._p), np.full(n, self._p)])


def test_cpc18_predictor_supports_110_and_106_schemas_isolated_fixtures(
    tmp_path: Path,
) -> None:
    import joblib

    from src.models.registry import SchemaCompatibilityError
    from training.cpc18_v2_pipeline import build_feature_ablation_schemas

    meta = json.loads((V2_CACHE_DIR / "cache_meta.json").read_text(encoding="utf-8"))
    schemas = build_feature_ablation_schemas(meta["feature_columns"])
    sc = CPC18Scenario(
        participant_id="u_test",
        session_id="s_test",
        game_id=101,
        condition="ByProb",
        game_order=1,
        trial_position=1,
        experimental_block=1,
        feedback_available=0,
        ambiguity=0,
        correlation=0.0,
        option_a=CPC18OptionSpec(
            high_payoff=10.0, prob_high=1.0, low_payoff=10.0, lot_shape="-", lot_num=1
        ),
        option_b=CPC18OptionSpec(
            high_payoff=20.0, prob_high=0.5, low_payoff=0.0, lot_shape="-", lot_num=1
        ),
    )

    for schema_name, expected_n in (("EXTENDED_110", 110), ("EXTENDED_DEDUP_106", 106)):
        spec = schemas[schema_name]
        art_dir = tmp_path / schema_name
        art_dir.mkdir()
        bundle = {
            "type": "weighted_ensemble",
            "members": {
                "lightgbm": _ConstProbModel(0.6, expected_n),
                "xgboost": _ConstProbModel(0.4, expected_n),
                "catboost": _ConstProbModel(0.5, expected_n),
            },
            "weights": {"lightgbm": 0.5, "xgboost": 0.25, "catboost": 0.25},
        }
        mpath = art_dir / "ensemble_model.joblib"
        joblib.dump(bundle, mpath)
        (art_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "model_id": f"test_{schema_name}",
                    "model_version": "2.0.0-test",
                    "model_filename": "ensemble_model.joblib",
                    "feature_schema_version": "cpc18_combined_v1.0.0",
                    "feature_columns": list(spec.feature_columns),
                    "n_features": expected_n,
                    "calibration_method": "none",
                    "decision_threshold": 0.5,
                }
            ),
            encoding="utf-8",
        )
        pred = CPC18Predictor(
            art_dir,
            model_id=f"test_{schema_name}",
            verify_checksums=False,
            allow_research_only=True,
        )
        feats = pred.build_online_features(sc, [])
        assert len(feats) == expected_n
        assert list(feats.keys()) == list(spec.feature_columns)
        res = pred.predict(sc, [])
        assert math.isclose(res.probability_b, 0.525, abs_tol=1e-12)
        pred.close()

    # Invalid schema length (107) MUST fail closed
    bad_dir = tmp_path / "BAD_107"
    bad_dir.mkdir()
    bad_cols = list(schemas["EXTENDED_110"].feature_columns[:107])
    joblib.dump(
        {
            "type": "weighted_ensemble",
            "members": {
                "lightgbm": _ConstProbModel(0.5, 107),
                "xgboost": _ConstProbModel(0.5, 107),
                "catboost": _ConstProbModel(0.5, 107),
            },
            "weights": {"lightgbm": 0.4, "xgboost": 0.3, "catboost": 0.3},
        },
        bad_dir / "ensemble_model.joblib",
    )
    (bad_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_id": "test_bad_107",
                "model_version": "2.0.0-test",
                "model_filename": "ensemble_model.joblib",
                "feature_schema_version": "cpc18_combined_v1.0.0",
                "feature_columns": bad_cols,
                "n_features": 107,
                "calibration_method": "none",
                "decision_threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SchemaCompatibilityError, match="Unsupported"):
        CPC18Predictor(
            bad_dir,
            model_id="test_bad_107",
            verify_checksums=False,
            allow_research_only=True,
        )


def test_real_backend_gpu_to_cpu_fallback_recording_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from training._cli_common import authorize_training
    from training.cpc18_v2_pipeline import TASK_NAME_V2, _RealNestedCVBackend

    seen_xgb_devs: list[str] = []
    seen_cb_tasks: list[str] = []

    class _FakeXGB:
        def __init__(self, **kw: Any) -> None:
            self.dev = kw["device"]
            self.best_iteration = 3

        def fit(self, X: Any, y: Any, **_kw: Any) -> None:
            seen_xgb_devs.append(self.dev)
            if self.dev == "cuda":
                raise RuntimeError("mock CUDA unavailable")

    class _FakeCB:
        def __init__(self, **kw: Any) -> None:
            self.tt = kw["task_type"]

        def fit(self, X: Any, y: Any, **_kw: Any) -> None:
            seen_cb_tasks.append(self.tt)
            if self.tt == "GPU":
                raise RuntimeError("mock GPU unavailable")

        def get_best_iteration(self) -> int:
            return 4

    monkeypatch.setitem(
        sys.modules, "xgboost", types.SimpleNamespace(XGBClassifier=_FakeXGB)
    )
    monkeypatch.setitem(
        sys.modules, "catboost", types.SimpleNamespace(CatBoostClassifier=_FakeCB)
    )

    auth = authorize_training(TASK_NAME_V2, confirm=True, source="unit_test")
    backend = _RealNestedCVBackend(
        authorization=auth,
        expected_task_name=TASK_NAME_V2,
        storage_url="sqlite:///:memory:",
        study_prefix="mock_fb",
        trials_per_model={},
        max_iterations=10,
        early_stopping_rounds=5,
        n_threads=1,
        seed=42,
        resume=False,
    )
    X_d = np.zeros((4, 2), dtype=np.float32)
    y_d = np.array([0, 1, 0, 1], dtype=np.int8)
    _m, _bi, dev_used = backend._fit_xgb(
        {
            "learning_rate": 0.05,
            "max_depth": 4,
            "min_child_weight": 5.0,
            "gamma": 0.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        },
        X_d,
        y_d,
        eval_set=None,
    )
    assert dev_used == "cpu" and seen_xgb_devs == ["cuda", "cpu"]
    assert backend._xgb_device == "cpu"

    _mc, _bic, tt_used = backend._fit_cb(
        {
            "learning_rate": 0.05,
            "depth": 4,
            "l2_leaf_reg": 3.0,
            "random_strength": 1.0,
        },
        X_d,
        y_d,
        eval_set=None,
    )
    assert tt_used == "CPU" and seen_cb_tasks == ["GPU", "CPU"]
    assert backend._cb_task_type == "CPU"


def test_multilingual_ten_diverse_domains_and_ke_marker_regression() -> None:
    from src.inference.localization import analyze_multilingual_text

    # 10 diverse human life & profession domains (medicine, MBA, commerce, engineering,
    # teaching, agriculture, employment, family, entrepreneurship, everyday decisions)
    domain_cases = [
        ("As a doctor, should I accept the rural clinic posting or stay?", "en"),
        ("Should I take a loan for my MBA or keep my current job?", "en"),
        ("क्या मुझे इस बार व्यापार में नया स्टॉक खरीदना चाहिए?", "hi"),
        ("इंजीनियरिंग नौकरी बदलने के लिए सही समय क्या है?", "hi"),
        ("એક શિક્ષક તરીકે હું નવી શાળામાં જોડાવાનું વિચારી રહ્યો છું.", "gu"),
        ("ખેતીમાં નવો પાક લેવામાં જોખમ વધારે છે પણ નફો પણ છે.", "gu"),
        ("Mujhe job ke liye time aur salary dono dekhna hai.", "hi-Latn"),
        ("Mere family ke liye yeh decision bahut zaroori hai.", "hi-Latn"),
        ("Mare navo business start karvo chhe pan thodu risk lage chhe.", "gu-Latn"),
        ("Aaje market thi saman leva mate ₹૫૦૦ jaruri chhe.", "gu-Latn"),
    ]
    for txt, exp_lang in domain_cases:
        res = analyze_multilingual_text(txt, preferred_locale="en")
        assert res.original_text == txt
        assert res.detected_language == exp_lang, (
            f"{txt!r} -> {res.detected_language!r} (expected {exp_lang!r})"
        )
    # Explicit regression: Hindi romanized with 'ke' MUST NOT trigger Gujarati/mul collision
    r_ke = analyze_multilingual_text("Mujhe is kaam ke liye sahi plan chahiye hai.")
    assert r_ke.detected_language == "hi-Latn"


def test_type_aware_hyperparameter_aggregation_and_calibration_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import cpc18_v2_pipeline
    from training._cli_common import authorize_training
    from training.cpc18_v2_pipeline import (
        TASK_NAME_V2,
        NestedExecutionCounts,
        _RealNestedCVBackend,
        aggregate_hyperparameters,
    )

    # Categorical mode, log-scale geometric mean, integer rounded median, linear median
    agg = aggregate_hyperparameters(
        [
            {
                "border_count": 128,
                "learning_rate": 0.01,
                "depth": 4,
                "subsample": 0.70,
            },
            {
                "border_count": 64,
                "learning_rate": 0.04,
                "depth": 6,
                "subsample": 0.80,
            },
            {
                "border_count": 128,
                "learning_rate": 0.16,
                "depth": 8,
                "subsample": 0.90,
            },
        ]
    )
    assert agg["border_count"] == 128  # mode, never averaged to 106.67!
    assert math.isclose(agg["learning_rate"], 0.04, rel_tol=1e-9)  # geom mean
    assert agg["depth"] == 6 and isinstance(agg["depth"], int)
    assert math.isclose(agg["subsample"], 0.80, rel_tol=1e-9)

    # Verify cross_fit_calibration fits fold ensemble weights ONLY on itr (never iva!)
    seen_sizes: list[int] = []
    cal_fit_sizes: list[int] = []
    monkeypatch.setattr(
        cpc18_v2_pipeline,
        "_fit_single_calibrator",
        lambda method, p, y: (
            cal_fit_sizes.append(len(y)) or ("mock_cal" if method != "none" else None)
        ),
    )
    monkeypatch.setattr(
        cpc18_v2_pipeline,
        "_apply_calibrator",
        lambda method, cal, p: np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0),
    )
    auth = authorize_training(TASK_NAME_V2, confirm=True, source="unit_test")
    backend = _RealNestedCVBackend(
        authorization=auth,
        expected_task_name=TASK_NAME_V2,
        storage_url="sqlite:///:memory:",
        study_prefix="unit_cal",
        trials_per_model={},
        max_iterations=10,
        early_stopping_rounds=5,
        n_threads=1,
        seed=42,
        resume=False,
    )

    def _spy_ens(
        P_sub: np.ndarray,
        y_sub: np.ndarray,
        u_sub: np.ndarray,
        members: tuple[str, ...],
    ) -> dict[str, Any]:
        seen_sizes.append(len(y_sub))
        return {
            "weights": {m: 1.0 / len(members) for m in members},
            "converged": True,
        }

    backend.fit_ensemble_weights = _spy_ens  # type: ignore[method-assign]
    P_mock = np.tile([[0.2, 0.4, 0.6], [0.8, 0.7, 0.5]], (6, 1))
    y_mock = np.tile([0, 1], 6).astype(np.int8)
    u_mock = np.repeat(np.arange(6), 2)
    splits = [
        (np.arange(0, 6), np.arange(6, 12)),
        (np.arange(6, 12), np.arange(0, 6)),
    ]
    cnt = NestedExecutionCounts()
    _m, _cal, _oof, _scores = backend.cross_fit_calibration(
        P_mock, y_mock, u_mock, ("lightgbm", "xgboost", "catboost"), splits, cnt
    )
    assert seen_sizes == [6, 6]
    assert cal_fit_sizes == [6, 6, 6, 6, 12]
    assert cnt.calibration_ensemble_cv_fits == 2
    assert cnt.calibration_cv_fits == 4


def test_v2_process_lock_run_id_and_config_mismatch_guard(tmp_path: Path) -> None:
    """Regression test for ProcessLock(..., run_id=...) and incompatible resume state."""
    from src.recovery.process_lock import ProcessLock, ProcessLockError
    from training._cli_common import authorize_training
    from training.cpc18_v2_pipeline import (
        TASK_NAME_V2_SMOKE,
        _execute_v2_authorized_run,
    )

    exp_dir = tmp_path / "smoke_exp"
    art_dir = tmp_path / "smoke_art"
    exp_dir.mkdir()
    (exp_dir / "resume_state.json").write_text(
        json.dumps(
            {
                "config_fingerprint": "0" * 64,
                "semantic_fingerprint": "0" * 64,
                "status": "RUNNING",
            }
        ),
        encoding="utf-8",
    )
    auth = authorize_training(TASK_NAME_V2_SMOKE, confirm=True, source="unit_test")
    with pytest.raises(RuntimeError, match="config fingerprint"):
        _execute_v2_authorized_run(
            "configs/cpc18_v2.yaml",
            smoke=True,
            resume=True,
            authorization=auth,
            exp_dir_override=exp_dir,
            art_dir_override=art_dir,
        )
    # Lock MUST be released after failure
    lp = exp_dir / ".v2_smoke.lock"
    assert not lp.exists()

    # Exclusive lock check with real run_id
    lock_other = ProcessLock(lp, run_id=TASK_NAME_V2_SMOKE)
    with ProcessLock(lp, run_id=TASK_NAME_V2_SMOKE), pytest.raises(ProcessLockError):
        lock_other.acquire()
    assert not lp.exists()


def test_gamble_signatures_and_protocol_abc_crossed_splits() -> None:
    """Phase 01.4.8: deterministic duplicate-gamble grouping, Protocol A/B/C isolation, and history stages."""
    from src.features.cpc18_temporal import (
        CPC18_GAMBLE_SIGNATURE_COLS,
        TemporalPipelineError,
        build_crossed_participant_game_splits,
        build_gamble_signatures,
    )
    from src.inference.uncertainty_policy import (
        classify_history_stage,
        extract_behavioural_evidence,
    )

    # Synthetic table with semantic duplicate GameID pairs mirroring CPC18 [12, 13] and [19, 20]
    base_games = [
        (12, 0, 1.0, 0, "-", 1, 50, 0.5, -50, "-", 1, 0, 0),
        (13, 0, 1, 0, " - ", 1.0, 50.0, 0.5, -50.0, "-", 1, 0, -0.0),
        (19, 9, 1.0, 9, "-", 1, 9, 1.0, 9, "R-skew", 8, 0, 0),
        (20, 9.0, 1.0, 9.0, "-", 1, 9, 1.0, 9, "R-skew", 8, 0, 0),
        (1, 3, 1.0, 3, "-", 1, 10, 0.5, -2, "-", 1, 0, 0),
        (2, 5, 0.8, 0, "-", 1, 12, 0.4, -1, "-", 1, 1, 0),
        (3, 1, 1.0, 1, "-", 1, 4, 0.5, 0, "-", 1, 0, 0.5),
        (4, 2, 0.9, -1, "-", 1, 6, 0.6, -2, "-", 1, 0, -0.5),
    ]
    rows: list[dict[str, Any]] = []
    for uid in (101, 102, 103, 104, 105, 106):
        for g in base_games:
            row = {"SubjID": uid, "GameID": g[0]}
            for col, val in zip(CPC18_GAMBLE_SIGNATURE_COLS, g[1:], strict=True):
                row[col] = val
            rows.append(row)
    df = pd.DataFrame(rows)

    sigs = build_gamble_signatures(df)
    assert df["GameID"].nunique() == 8
    assert sigs.nunique() == 6  # [12, 13] and [19, 20] each collapsed into 1 signature
    assert sigs[df["GameID"] == 12].iloc[0] == sigs[df["GameID"] == 13].iloc[0]
    assert sigs[df["GameID"] == 19].iloc[0] == sigs[df["GameID"] == 20].iloc[0]

    # Missing required definition columns must fail closed
    with pytest.raises(TemporalPipelineError, match="Missing gamble-definition"):
        build_gamble_signatures(df.drop(columns=["LotShapeB"]))

    folds1, dup_groups = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    folds2, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    assert len(folds1) == 3
    assert len(dup_groups) == 2
    assert sorted(dup_groups.values()) == [[12, 13], [19, 20]]

    # Determinism across repeated calls
    for f1, f2 in zip(folds1, folds2, strict=True):
        assert np.array_equal(f1.protocol_a_eval_idx, f2.protocol_a_eval_idx)
        assert np.array_equal(f1.protocol_b_eval_idx, f2.protocol_b_eval_idx)
        assert np.array_equal(f1.protocol_c_eval_idx, f2.protocol_c_eval_idx)

        # Zero leakage across users/signatures & duplicate GameID pairs never split
        u_arr = df["SubjID"].to_numpy()
        s_arr = sigs.to_numpy()
        g_arr = df["GameID"].to_numpy()

        # Protocol A: unseen users, all games
        assert set(u_arr[f1.protocol_a_train_idx]).isdisjoint(
            u_arr[f1.protocol_a_eval_idx]
        )
        # Protocol B: familiar users, unseen signatures
        assert set(u_arr[f1.protocol_b_eval_idx]).issubset(
            set(u_arr[f1.protocol_b_train_idx])
        )
        assert set(s_arr[f1.protocol_b_train_idx]).isdisjoint(
            s_arr[f1.protocol_b_eval_idx]
        )
        # Protocol C: unseen users AND unseen signatures (cross-terms excluded)
        assert set(u_arr[f1.protocol_c_train_idx]).isdisjoint(
            u_arr[f1.protocol_c_eval_idx]
        )
        assert set(s_arr[f1.protocol_c_train_idx]).isdisjoint(
            s_arr[f1.protocol_c_eval_idx]
        )
        for pair in ([12, 13], [19, 20]):
            in_tr = any(g in set(g_arr[f1.protocol_c_train_idx]) for g in pair)
            in_ev = any(g in set(g_arr[f1.protocol_c_eval_idx]) for g in pair)
            assert not (in_tr and in_ev)

        # Partition coverage for Protocol A and cross-term exclusion for Protocol C
        assert len(f1.protocol_a_train_idx) + len(f1.protocol_a_eval_idx) == len(df)
        assert len(f1.protocol_c_train_idx) + len(f1.protocol_c_eval_idx) < len(df)

    # Exact history stage bucket boundaries & first-decision detection
    assert classify_history_stage(0) == "NEW_USER"
    assert classify_history_stage(1) == "EARLY_HISTORY"
    assert classify_history_stage(4) == "EARLY_HISTORY"
    assert classify_history_stage(5) == "DEVELOPING_HISTORY"
    assert classify_history_stage(24) == "DEVELOPING_HISTORY"
    assert classify_history_stage(25) == "ESTABLISHING_HISTORY"
    assert classify_history_stage(99) == "ESTABLISHING_HISTORY"
    assert classify_history_stage(100) == "ESTABLISHED_HISTORY"

    ev0 = extract_behavioural_evidence(validated_events=[], current_game_id=12)
    assert ev0.is_first_ever_decision is True
    assert ev0.is_first_game_decision is True
    assert ev0.is_existing_user_new_game is False
    assert ev0.history_stage == "NEW_USER"
