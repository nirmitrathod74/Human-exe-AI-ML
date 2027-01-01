"""Phase 01.5.0.3B-Implementation end-to-end mocked verification tests (ZERO real fitting/DB/env)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.twin2k_pipeline import (
    load_twin2k_longitudinal_choice_bundle,
    normalize_twin_binary_choice,
)
from src.features.cpc18_k_protocols import (
    build_canonical_unordered_signature,
    build_k_distinct_feature_row,
    compute_k_protocol_summary,
    select_k_distinct_evidence,
    select_protocol_c_targets_and_history,
)
from src.features.cpc18_temporal import (
    CrossedFoldSplit,
    TemporalPipelineError,
    assign_chronology,
    build_crossed_participant_game_splits,
    build_gamble_signatures,
)
from training import train_cold_start
from training._cli_common import TrainingAuthorizationError, authorize_training


@pytest.fixture(autouse=True)
def _block_real_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("Real fitting/optimization is forbidden in mocked tests!")

    monkeypatch.setattr(scipy.optimize, "minimize", _deny)
    monkeypatch.setattr(LogisticRegression, "fit", _deny)
    monkeypatch.setattr(StandardScaler, "fit_transform", _deny)


def _make_cpc18_fixture_with_repeats_and_reversed() -> pd.DataFrame:
    """Create 1 user with 4 distinct games including a reversed mirror duplicate & repeated trials."""
    rows = [
        # Game 1 (first exposure) + repeat
        {
            "SubjID": 1,
            "GameID": 1,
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
            "Order": 1,
            "Trial": 1,
            "Button": "R",
            "B": 1,
            "Payoff": 30.0,
            "Forgone": 10.0,
            "RT": 500.0,
            "Apay": 10.0,
            "Bpay": 30.0,
            "Feedback": 0,
            "block": 1,
        },
        {
            "SubjID": 1,
            "GameID": 1,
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
            "Order": 1,
            "Trial": 2,
            "Button": "R",
            "B": 0,
            "Payoff": 10.0,
            "Forgone": -5.0,
            "RT": 510.0,
            "Apay": 10.0,
            "Bpay": -5.0,
            "Feedback": 1,
            "block": 1,
        },
        # Game 2 (REVERSED A<->B mirror duplicate of Game 1 -> MUST be excluded from distinct evidence!)
        {
            "SubjID": 1,
            "GameID": 2,
            "Set": 1,
            "Condition": "ByProb",
            "Ha": 30,
            "pHa": 0.5,
            "La": -5,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 10,
            "pHb": 1.0,
            "Lb": 10,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 0,
            "Order": 2,
            "Trial": 1,
            "Button": "L",
            "B": 0,
            "Payoff": -5.0,
            "Forgone": 10.0,
            "RT": 490.0,
            "Apay": -5.0,
            "Bpay": 10.0,
            "Feedback": 0,
            "block": 1,
        },
        # Game 3 (genuinely distinct) + repeat
        {
            "SubjID": 1,
            "GameID": 3,
            "Set": 1,
            "Condition": "ByProb",
            "Ha": 5,
            "pHa": 1.0,
            "La": 5,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 20,
            "pHb": 0.4,
            "Lb": 0,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 0,
            "Order": 3,
            "Trial": 1,
            "Button": "R",
            "B": 1,
            "Payoff": 20.0,
            "Forgone": 5.0,
            "RT": 520.0,
            "Apay": 5.0,
            "Bpay": 20.0,
            "Feedback": 0,
            "block": 1,
        },
        {
            "SubjID": 1,
            "GameID": 3,
            "Set": 1,
            "Condition": "ByProb",
            "Ha": 5,
            "pHa": 1.0,
            "La": 5,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 20,
            "pHb": 0.4,
            "Lb": 0,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 0,
            "Order": 3,
            "Trial": 2,
            "Button": "R",
            "B": 1,
            "Payoff": 0.0,
            "Forgone": 5.0,
            "RT": 530.0,
            "Apay": 5.0,
            "Bpay": 0.0,
            "Feedback": 1,
            "block": 1,
        },
        # Game 4 (target gamble — genuinely distinct)
        {
            "SubjID": 1,
            "GameID": 4,
            "Set": 1,
            "Condition": "ByProb",
            "Ha": 0,
            "pHa": 1.0,
            "La": 0,
            "LotShapeA": "-",
            "LotNumA": 1,
            "Hb": 40,
            "pHb": 0.25,
            "Lb": -10,
            "LotShapeB": "-",
            "LotNumB": 1,
            "Amb": 0,
            "Corr": 0,
            "Order": 4,
            "Trial": 1,
            "Button": "R",
            "B": 0,
            "Payoff": 0.0,
            "Forgone": -10.0,
            "RT": 540.0,
            "Apay": 0.0,
            "Bpay": -10.0,
            "Feedback": 0,
            "block": 1,
        },
    ]
    return pd.DataFrame(rows)


def _mock_backends(tracker: dict[str, Any]) -> train_cold_start.PipelineBackends:
    def _fit_predict(
        algo: str,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_ev: np.ndarray,
        params: dict[str, Any],
        device: str,
        seed: int,
    ) -> tuple[dict[str, Any], np.ndarray, str]:
        tracker["calls"].append(
            (algo, len(X_tr), len(X_ev), device, params.get("trial"))
        )
        # Verify GPU fallback reporting when requesting cuda
        dev_used = (
            "cpu"
            if (
                device == "cpu"
                or algo
                in (
                    "smoothed_population_baseline",
                    "logistic_regression",
                    "lightgbm_cpu",
                )
            )
            else "cuda_mock"
        )
        p_bar = float(np.clip(y_tr.mean(), 0.05, 0.95))
        return (
            {"algo": algo, "p_bar": p_bar},
            np.full(len(X_ev), p_bar, dtype=np.float64),
            dev_used,
        )

    def _pers(
        Z_h: np.ndarray,
        y_h: np.ndarray,
        p_h: np.ndarray,
        Z_t: np.ndarray,
        p_t: np.ndarray,
        pv: float,
    ) -> np.ndarray:
        return np.clip(p_t, 1e-6, 1 - 1e-6)

    def _cal(y_in: np.ndarray, p_in: np.ndarray, p_out: np.ndarray) -> np.ndarray:
        return np.clip(p_out, 1e-6, 1 - 1e-6)

    def _ens(oof_map: dict[str, np.ndarray], y: np.ndarray) -> dict[str, float]:
        keys = sorted(oof_map.keys())
        return {k: 1.0 / len(keys) for k in keys}

    return train_cold_start.PipelineBackends(
        fit_predict_fn=_fit_predict,
        personalize_fn=_pers,
        calibrate_fn=_cal,
        ensemble_weight_fn=_ens,
    )


def test_k_distinct_rejects_repeats_and_reversed_mirror_duplicates() -> None:
    df = _make_cpc18_fixture_with_repeats_and_reversed()
    # Canonical unordered signature must match Game 1 and reversed Game 2!
    cs = build_canonical_unordered_signature(df)
    assert cs.iloc[0] == cs.iloc[2]
    assert cs.iloc[0] != cs.iloc[3]

    prior = df.iloc[:5].copy()
    tgt = df.iloc[[5]].copy()
    # Only 2 genuinely distinct prior canonical gambles exist (Game 1 & Game 3)!
    sel, audit = select_k_distinct_evidence(prior, tgt, k_budget=2)
    assert len(sel) == 2
    assert set(sel["GameID"].tolist()) == {1, 3}
    assert all(sel["Trial"] == 1)  # FIRST eligible exposure ONLY!
    assert audit["excluded_repeated_evidence_gamble"] >= 2

    # Asking for K_DISTINCT=3 MUST FAIL (cannot pad with Game 1 repeat or reversed Game 2!)
    with pytest.raises(TemporalPipelineError, match="Insufficient distinct"):
        build_k_distinct_feature_row(prior, tgt, k_budget=3, require_exact_k=True)

    # K_DISTINCT=2 feature row must be invariant to mutations in repeated/unselected trials & Feedback==0 payoffs
    f1, _ = build_k_distinct_feature_row(prior, tgt, k_budget=2)
    prior_mut = prior.copy()
    prior_mut.loc[1, "B"] = 1 - prior_mut.loc[1, "B"]  # repeat of Game 1
    prior_mut.loc[2, "B"] = 1 - prior_mut.loc[2, "B"]  # reversed duplicate Game 2
    prior_mut.loc[4, "Payoff"] = -99999.0  # repeat of Game 3
    prior_mut.loc[0, "Payoff"] = 88888.0  # Feedback==0 masked payoff!
    f2, _ = build_k_distinct_feature_row(prior_mut, tgt, k_budget=2)
    a, b = f1.to_numpy(dtype=np.float64), f2.to_numpy(dtype=np.float64)
    assert bool((np.isnan(a) == np.isnan(b)).all())
    fin = ~np.isnan(a)
    assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0

    # Summary checks theoretical max bound & equivalent/reversed exclusions
    summary = compute_k_protocol_summary(df, k_values=(0, 1, 2))
    assert summary["equivalent_or_reversed_first_game_exclusions"] == 1
    assert summary["K_DISTINCT"]["within_theoretical_bound"] is True


def test_twin2k_longitudinal_choice_binary_coercion_and_isolation() -> None:
    coerced = normalize_twin_binary_choice(pd.Series(["1", "1.0", "2", "2.0"]))
    assert coerced.tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="Expected Twin binary choice"):
        normalize_twin_binary_choice(pd.Series(["1", "2", "3"]))

    data_dir = Path("data/external/phase01_5_0_3a/twin_2k_500")
    if data_dir.exists():
        bundle = load_twin2k_longitudinal_choice_bundle(
            data_dir, strict_chronology=True
        )
        assert bundle["n_participants_eligible"] == 2051
        assert bundle["n_excluded_w2_w3_inversions"] == 6
        assert len(bundle["target_cols"]) == 40  # type: ignore[arg-type]
        assert bundle["n_missing_target_cells"] == 0
        assert bundle["wave4_loaded"] is False
        assert "TWIN_ID" not in bundle["feature_cols"]  # type: ignore[operator]
        assert "w1_TWIN_ID" not in bundle["feature_cols"]  # type: ignore[operator]
        assert bundle["composites_excluded_count"] == 44


def test_end_to_end_mocked_pipeline_auth_resume_and_verification(
    tmp_path: Path,
) -> None:
    cfg = train_cold_start.load_yaml_config(train_cold_start.DEFAULT_CONFIG)
    rng = np.random.default_rng(7)
    n_users = 10
    rows_per_u = 8
    users = np.repeat(np.arange(n_users), rows_per_u)
    X = rng.normal(size=(n_users * rows_per_u, 6)).astype(np.float32)
    X[:, -1] = 1.0  # Constant column -> MUST be dropped inside each training fold!
    y = rng.integers(0, 2, size=n_users * rows_per_u).astype(np.int8)
    q_ids = np.tile(np.arange(rows_per_u), n_users)

    # 1. Unauthorized execution MUST raise TrainingAuthorizationError
    with pytest.raises(TrainingAuthorizationError):
        train_cold_start.execute_cold_start_pipeline(
            dataset="cpc18",
            experiment="pure_cold_start",
            cfg=cfg,
            X=X,
            y=y,
            users=users,
            authorization=None,
            output_dir=tmp_path / "out",
            artifact_dir=tmp_path / "art",
            backends=_mock_backends({"calls": []}),
        )

    # 2. Authorized FULL mocked execution across all 17 stages
    task_name = f"{train_cold_start.TASK_PREFIX}:cpc18:pure_cold_start"
    auth = authorize_training(task_name, confirm=True, source="mock_unit_test")
    tracker: dict[str, Any] = {"calls": []}
    out_dir = tmp_path / "out"
    art_dir = tmp_path / "art"
    summary = train_cold_start.execute_cold_start_pipeline(
        dataset="cpc18",
        experiment="pure_cold_start",
        cfg=cfg,
        X=X,
        y=y,
        users=users,
        question_ids=q_ids,
        authorization=auth,
        profile="full",
        device="cuda",
        seed=42,
        output_dir=out_dir,
        artifact_dir=art_dir,
        backends=_mock_backends(tracker),
    )
    assert summary["production_promoted"] is False
    assert summary["completed_folds"] == [0, 1, 2, 3, 4]
    assert summary["bootstrap_vs_baseline_users"]["n_boot"] == 2000
    assert summary["bootstrap_vs_baseline_questions"]["n_boot"] == 2000
    assert "f5" in summary["dropped_constant_cols_by_fold"]["fold_0"]
    assert len(summary["artifacts_verified"]) == 1
    assert Path(summary["artifacts_verified"][0]["path"]).exists()
    assert "aurc" in summary["metrics"]["calibrated_ensemble"]
    assert "selective_curve" in summary["metrics"]["calibrated_ensemble"]
    assert (
        "accepted_participants"
        in summary["metrics"]["calibrated_ensemble"]["selective_curve"][0]
    )

    # 3. Resume on compatible checkpoint skips ALL completed folds (0 new fit calls!)
    tracker_resume: dict[str, Any] = {"calls": []}
    train_cold_start.execute_cold_start_pipeline(
        dataset="cpc18",
        experiment="pure_cold_start",
        cfg=cfg,
        X=X,
        y=y,
        users=users,
        question_ids=q_ids,
        authorization=auth,
        profile="full",
        device="cuda",
        seed=42,
        output_dir=out_dir,
        artifact_dir=art_dir,
        resume=True,
        backends=_mock_backends(tracker_resume),
    )
    # Only the final refit runs when all 5 outer folds are already completed!
    assert all(c[4] == "final_refit" for c in tracker_resume["calls"])

    # 4. Resume on INCOMPATIBLE checkpoint (different seed) MUST raise ValueError!
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        train_cold_start.execute_cold_start_pipeline(
            dataset="cpc18",
            experiment="pure_cold_start",
            cfg=cfg,
            X=X,
            y=y,
            users=users,
            authorization=auth,
            profile="full",
            device="cuda",
            seed=99,
            output_dir=out_dir,
            artifact_dir=art_dir,
            resume=True,
            backends=_mock_backends({"calls": []}),
        )

    # 5. Twin-2K longitudinal_choice accepted & dry-run JSON valid
    train_cold_start.validate_dataset_experiment("twin2k", "longitudinal_choice")
    scr = train_cold_start.estimate_resources(
        cfg, dataset="cpc18", experiment="pure_cold_start", profile="screening"
    )
    ful = train_cold_start.estimate_resources(
        cfg, dataset="cpc18", experiment="pure_cold_start", profile="full"
    )
    assert scr["total_estimator_fits"] < ful["total_estimator_fits"]
    assert scr["estimated_runtime_minutes"] < ful["estimated_runtime_minutes"]
    assert scr["bootstrap_repetitions"] == 500
    assert ful["bootstrap_repetitions"] == 2000
    # Verify summary JSON written cleanly
    assert (out_dir / "summary_pure_cold_start_full.json").exists()
    loaded = json.loads(
        (out_dir / "summary_pure_cold_start_full.json").read_text(encoding="utf-8")
    )
    assert loaded["checkpoint_id"] == summary["checkpoint_id"]


def _make_protocol_c_regression_df() -> pd.DataFrame:
    """Synthetic multi-user fixture with reversed Amb==0, Amb==1 asymmetry, and dup GameIDs."""
    # Game definitions: (GameID, Ha, pHa, La, LotShapeA, LotNumA, Hb, pHb, Lb, LotShapeB, LotNumB, Amb, Corr)
    defs = [
        # Reversed Amb==0 pair where Game 10 has fwd > rev ("2|..." > "101|...")!
        (10, 2.0, 1.0, 2.0, "-", 1, 101.0, 0.01, 1.0, "-", 1, 0, 0),
        (11, 101.0, 0.01, 1.0, "-", 1, 2.0, 1.0, 2.0, "-", 1, 0, 0),
        # Duplicate GameID pair sharing exact ordered signature
        (12, 0.0, 1.0, 0.0, "-", 1, 50.0, 0.5, -50.0, "-", 1, 0, 0),
        (13, 0.0, 1.0, 0.0, "-", 1, 50.0, 0.5, -50.0, "-", 1, 0, 0),
        # Ambiguous vs non-ambiguous + reversed ambiguous (visibility asymmetry!)
        (14, 10.0, 1.0, 10.0, "-", 1, 40.0, 0.5, -10.0, "-", 1, 1, 0),
        (15, 10.0, 1.0, 10.0, "-", 1, 40.0, 0.5, -10.0, "-", 1, 0, 0),
        (16, 40.0, 0.5, -10.0, "-", 1, 10.0, 1.0, 10.0, "-", 1, 1, 0),
        # Extra distinct gambles for clean 3-fold splits
        (17, 5.0, 1.0, 5.0, "-", 1, 20.0, 0.4, 0.0, "-", 1, 0, 0),
        (18, 3.0, 1.0, 3.0, "-", 1, 15.0, 0.6, -2.0, "-", 1, 0, 0),
    ]
    rows: list[dict[str, Any]] = []
    for uid in (1, 2, 3, 4, 5, 6):
        for order_idx, g in enumerate(defs, start=1):
            rows.append(
                {
                    "SubjID": uid,
                    "GameID": g[0],
                    "Set": 1,
                    "Condition": "ByProb",
                    "Ha": g[1],
                    "pHa": g[2],
                    "La": g[3],
                    "LotShapeA": g[4],
                    "LotNumA": g[5],
                    "Hb": g[6],
                    "pHb": g[7],
                    "Lb": g[8],
                    "LotShapeB": g[9],
                    "LotNumB": g[10],
                    "Amb": g[11],
                    "Corr": g[12],
                    "Order": order_idx,
                    "Trial": 1,
                    "Button": "R",
                    "B": (uid + order_idx) % 2,
                    "Payoff": 1.0,
                    "Forgone": 0.0,
                    "RT": 400.0,
                    "Apay": 0.0,
                    "Bpay": 1.0,
                    "Feedback": 0,
                    "block": 1,
                }
            )
    return assign_chronology(pd.DataFrame(rows)).reset_index(drop=True)


def test_protocol_c_reversed_equivalent_games_and_orientation_preservation() -> None:
    df = _make_protocol_c_regression_df()
    ord_sigs = build_gamble_signatures(df)
    unord_sigs = build_canonical_unordered_signature(df)

    # Game 10 (2->101) and reversed Game 11 (101->2), both Amb==0:
    # - unordered dedup key MUST match (same gamble for split/dedup grouping)
    # - ordered displayed-B key MUST stay distinct (never assume swapping A/B preserves label B)
    g10 = df.index[df["GameID"] == 10][0]
    g11 = df.index[df["GameID"] == 11][0]
    assert unord_sigs.iloc[g10] == unord_sigs.iloc[g11]
    assert ord_sigs.iloc[g10] != ord_sigs.iloc[g11]
    assert ord_sigs.iloc[g10] != unord_sigs.iloc[g10]  # fwd > rev case!

    # Split grouping MUST keep reversed Amb==0 pair together in the SAME fold
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    ord_arr = ord_sigs.to_numpy(dtype=object)
    pg = (
        df.groupby(["SubjID", "GameID"], sort=False).cumcount().to_numpy(dtype=np.int32)
    )
    ps = df.groupby("SubjID", sort=False).cumcount().to_numpy(dtype=np.int32)
    user_idx_map = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in df.groupby("SubjID", sort=False)
    }

    total_matched = 0
    for f in folds:
        g10_in_val = ord_sigs.iloc[g10] in set(f.val_signatures)
        g11_in_val = ord_sigs.iloc[g11] in set(f.val_signatures)
        assert g10_in_val == g11_in_val

        # Using ordered keys matches EVERY eligible target with zero missing/extra
        recs, audit = select_protocol_c_targets_and_history(
            df,
            f,
            ordered_sigs=ord_arr,
            user_idx_map=user_idx_map,
            pg=pg,
            ps=ps,
        )
        assert audit["missing_targets"] == 0
        assert audit["extra_targets"] == 0
        assert audit["chrono_violations"] == 0
        total_matched += len(recs)

        # Misusing unordered keys against ordered val_signatures must fail closed on folds with fwd > rev
        if g10_in_val:
            with pytest.raises(
                TemporalPipelineError, match="Protocol C target mismatch"
            ):
                select_protocol_c_targets_and_history(
                    df,
                    f,
                    ordered_sigs=unord_sigs.to_numpy(dtype=object),
                    user_idx_map=user_idx_map,
                    pg=pg,
                    ps=ps,
                )
    assert total_matched > 0


def test_ambiguous_games_with_different_visibility_never_collapse() -> None:
    df = _make_protocol_c_regression_df()
    ord_sigs = build_gamble_signatures(df)
    unord_sigs = build_canonical_unordered_signature(df)

    g14 = df.index[df["GameID"] == 14][0]  # Amb==1 (A visible, B hidden)
    g15 = df.index[df["GameID"] == 15][0]  # Amb==0 (both visible)
    g16 = df.index[df["GameID"] == 16][0]  # Amb==1 reversed A<->B!

    # All three MUST remain distinct under BOTH ordered and canonical keys
    assert len({ord_sigs.iloc[g14], ord_sigs.iloc[g15], ord_sigs.iloc[g16]}) == 3
    assert len({unord_sigs.iloc[g14], unord_sigs.iloc[g15], unord_sigs.iloc[g16]}) == 3

    # K_DISTINCT evidence selection MUST NOT exclude Game 14 (Amb==1) when target is Game 15 (Amb==0)
    # or reversed Game 16 (Amb==1)
    sub = df[df["SubjID"] == 1].copy().reset_index(drop=True)
    prior_14 = sub[sub["GameID"] == 14].copy()
    tgt_15 = sub[sub["GameID"] == 15].copy()
    tgt_16 = sub[sub["GameID"] == 16].copy()

    sel_15, aud_15 = select_k_distinct_evidence(prior_14, tgt_15, k_budget=1)
    assert len(sel_15) == 1
    assert aud_15["excluded_target_or_equivalent_or_reversed"] == 0

    sel_16, aud_16 = select_k_distinct_evidence(prior_14, tgt_16, k_budget=1)
    assert len(sel_16) == 1
    assert aud_16["excluded_target_or_equivalent_or_reversed"] == 0


def test_protocol_c_duplicate_matches_and_audit() -> None:
    df = _make_protocol_c_regression_df()
    ord_sigs = build_gamble_signatures(df).to_numpy(dtype=object)
    pg = (
        df.groupby(["SubjID", "GameID"], sort=False).cumcount().to_numpy(dtype=np.int32)
    )
    ps = df.groupby("SubjID", sort=False).cumcount().to_numpy(dtype=np.int32)
    user_idx_map = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in df.groupby("SubjID", sort=False)
    }
    folds, dup_groups = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    assert sorted(dup_groups.values()) == [[12, 13]]

    dup_sig = ord_sigs[df.index[df["GameID"] == 12][0]]
    fold_with_dup = next(f for f in folds if dup_sig in set(f.val_signatures))

    # Default reports colliding duplicate GameID pair explicitly via ambiguous_ordered_sig_per_user
    _, audit = select_protocol_c_targets_and_history(
        df,
        fold_with_dup,
        ordered_sigs=ord_sigs,
        user_idx_map=user_idx_map,
        pg=pg,
        ps=ps,
        allow_duplicate_ordered_sig=True,
    )
    assert audit["ambiguous_ordered_sig_per_user"] == len(fold_with_dup.val_users)

    # Strict mode rejects colliding ordered signatures per user
    with pytest.raises(TemporalPipelineError, match="Duplicate ordered_sig"):
        select_protocol_c_targets_and_history(
            df,
            fold_with_dup,
            ordered_sigs=ord_sigs,
            user_idx_map=user_idx_map,
            pg=pg,
            ps=ps,
            allow_duplicate_ordered_sig=False,
        )

    # Duplicate row index inside protocol_c_eval_idx MUST fail closed
    dup_eval_idx = np.concatenate(
        [fold_with_dup.protocol_c_eval_idx, fold_with_dup.protocol_c_eval_idx[:1]]
    )
    bad_fold = CrossedFoldSplit(
        fold=fold_with_dup.fold,
        train_users=fold_with_dup.train_users,
        val_users=fold_with_dup.val_users,
        train_signatures=fold_with_dup.train_signatures,
        val_signatures=fold_with_dup.val_signatures,
        protocol_a_train_idx=fold_with_dup.protocol_a_train_idx,
        protocol_a_eval_idx=fold_with_dup.protocol_a_eval_idx,
        protocol_b_train_idx=fold_with_dup.protocol_b_train_idx,
        protocol_b_eval_idx=fold_with_dup.protocol_b_eval_idx,
        protocol_c_train_idx=fold_with_dup.protocol_c_train_idx,
        protocol_c_eval_idx=dup_eval_idx,
    )
    with pytest.raises(TemporalPipelineError, match="Duplicate row indices"):
        select_protocol_c_targets_and_history(
            df,
            bad_fold,
            ordered_sigs=ord_sigs,
            user_idx_map=user_idx_map,
            pg=pg,
            ps=ps,
        )


def test_protocol_c_future_history_exclusion_and_byfb_chronology() -> None:
    df = _make_protocol_c_regression_df()
    # Convert to ByFB with block/Feedback so chrono_step puts all FB=0 before all FB=1
    df_fb = df.copy()
    df_fb["Condition"] = "ByFB"
    fb_df = df_fb.copy()
    fb_df["Trial"] = 6
    fb_df["block"] = 2
    fb_df["Feedback"] = 1
    both = assign_chronology(pd.concat([df_fb, fb_df], ignore_index=True)).reset_index(
        drop=True
    )
    ord_sigs = build_gamble_signatures(both).to_numpy(dtype=object)
    pg = (
        both.groupby(["SubjID", "GameID"], sort=False)
        .cumcount()
        .to_numpy(dtype=np.int32)
    )
    ps = both.groupby("SubjID", sort=False).cumcount().to_numpy(dtype=np.int32)
    user_idx_map = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in both.groupby("SubjID", sort=False)
    }
    folds, _ = build_crossed_participant_game_splits(both, n_splits=3, seed=42)
    f0 = folds[0]
    recs, audit = select_protocol_c_targets_and_history(
        both, f0, ordered_sigs=ord_sigs, user_idx_map=user_idx_map, pg=pg, ps=ps
    )
    assert audit["chrono_violations"] == 0
    for _, ri, hist in recs:
        assert bool((both.loc[hist, "chrono_step"] < both.loc[ri, "chrono_step"]).all())

    # Injecting a non-chronological future row before a target MUST raise TemporalPipelineError
    corrupted = both.copy()
    _vu, target_ri, hist = next(r for r in recs if len(r[2]) > 0)
    corrupted.loc[hist[-1], "chrono_step"] = corrupted.loc[target_ri, "chrono_step"] + 1
    with pytest.raises(TemporalPipelineError, match="Future/self history row"):
        select_protocol_c_targets_and_history(
            corrupted,
            f0,
            ordered_sigs=ord_sigs,
            user_idx_map=user_idx_map,
            pg=pg,
            ps=ps,
        )


def test_protocol_c_rerun_guards_optimizer_tracking_and_dup_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from src.models import delta_personalizer as dp
    from training import phase01_5_0_3c_protocol_c_rerun as rerun

    # 1. Fails closed without explicit training authorization
    with pytest.raises(TrainingAuthorizationError):
        rerun.run_corrected_protocol_c_evaluation(
            output_dir=tmp_path / "unauth", authorization=None
        )

    # 2. Refuses to overwrite a non-empty output directory
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("historical", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        rerun._ensure_new_output_dir(existing)

    # 3. Optimizer tracking records success/failure/non-finite and restores minimize cleanly
    calls = iter(
        [
            SimpleNamespace(success=True, status=0, x=np.array([0.1, -0.2])),
            SimpleNamespace(success=False, status=2, x=np.array([np.nan, 0.0])),
        ]
    )
    monkeypatch.setattr(dp, "minimize", lambda *a, **kw: next(calls))
    stats = rerun.OptimizerStats()
    with rerun.track_optimizer(stats):
        dp.minimize(lambda x: (0.0, x), np.zeros(2))
        dp.minimize(lambda x: (0.0, x), np.zeros(2))
    assert stats.to_dict() == {
        "calls": 2,
        "converged": 1,
        "failed": 1,
        "nonfinite_outputs": 1,
        "status_counts": {"0": 1, "2": 1},
    }

    # 4. Duplicate-pair reconciliation distinguishes both-at-ps>0 vs first-at-ps==0
    df = _make_protocol_c_regression_df()
    df["ordered_gamble_sig"] = build_gamble_signatures(df)
    df["canon_unordered_sig"] = build_canonical_unordered_signature(df)
    df["prior_game_count"] = df.groupby(["SubjID", "GameID"], sort=False).cumcount()
    # Set one val user's first exposure of dup pair [12, 13] to ps==0 so its second is non-first without a within-fold dup pair
    df["prior_subj_count"] = df.groupby("SubjID", sort=False).cumcount()
    folds, dup_groups = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    dup_sig = df.loc[df["GameID"] == 12, "ordered_gamble_sig"].iloc[0]
    f_dup = next(f for f in folds if dup_sig in set(f.val_signatures))
    vu0 = int(f_dup.val_users[0])
    pair_u0 = df.index[
        (df["SubjID"] == vu0) & (df["ordered_gamble_sig"] == dup_sig)
    ].tolist()
    df.loc[pair_u0[0], "prior_subj_count"] = 0
    df.loc[pair_u0[1], "prior_subj_count"] = 1
    primary_rows = df.index[
        df["SubjID"].isin([int(u) for u in f_dup.val_users])
        & (df["ordered_gamble_sig"] == dup_sig)
        & (df["prior_subj_count"] > 0)
    ].to_numpy(dtype=np.int64)
    recon = rerun._reconcile_duplicate_pairs(df, [f_dup], dup_groups, primary_rows)
    assert recon["within_fold_duplicate_pairs_both_ps_gt_0"] == len(f_dup.val_users) - 1
    assert recon["pairs_with_first_exposure_at_ps_eq_0_and_second_at_ps_gt_0"] == 1
    assert recon["excluded_non_first_rows"] == len(f_dup.val_users)

    # 5. validate_pop_oof_cache rejects non-NaN entries on train_users
    bad_cache_path = tmp_path / "bad_cache.npz"
    bad_arr = np.full(len(df), 0.5, dtype=np.float32)
    np.savez_compressed(
        bad_cache_path,
        p_pop_a=bad_arr,
        p_pop_c_f0=bad_arr,
        p_pop_c_f1=bad_arr,
        p_pop_c_f2=bad_arr,
    )
    mini_manifest = tmp_path / "mini_manifest.json"
    mini_manifest.write_text(
        json.dumps({"git_head": "test", "source_sha256": {}, "data_sha256": {}}),
        encoding="utf-8",
    )
    pg = df["prior_game_count"].to_numpy(dtype=np.int32)
    ps = df["prior_subj_count"].to_numpy(dtype=np.int32)
    umap = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in df.groupby("SubjID", sort=False)
    }
    with pytest.raises(ValueError, match="does not equal val_users mask"):
        rerun.validate_pop_oof_cache(
            df,
            folds,
            ordered_sigs=df["ordered_gamble_sig"].to_numpy(dtype=object),
            user_idx_map=umap,
            pg=pg,
            ps=ps,
            cache_path=bad_cache_path,
            manifest_path=mini_manifest,
        )
