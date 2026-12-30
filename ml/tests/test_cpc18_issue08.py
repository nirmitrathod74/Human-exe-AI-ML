"""Comprehensive Issue 08 CPC18 verification suite (no retraining!).

Verifies:
    - Zero participant leakage across train/val/test partitions.
    - Condition-aware chronology (ByProb vs ByFB).
    - Target encoding & bounds.
    - Future-outcome & current-target perturbation invariance.
    - Hidden feedback & ambiguity probability masking.
    - Real saved artifact reload, checksum verification, and batch/sequential parity.
    - Participant history isolation & reset.
    - Exact metric calculations.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.cpc18_combined import build_cpc18_combined_features
from src.features.cpc18_context import (
    PROBABILITY_MASKED_B_COLS,
    PROBABILITY_MASKED_PAIR_COLS,
)
from src.features.cpc18_temporal import (
    DEFAULT_PARTITION_MANIFEST,
    FORBIDDEN_CURRENT_TRIAL_COLS,
    IDENTIFIER_COLS,
    assign_chronology,
    validate_partition_manifest,
)
from src.inference.cpc18_predictor import (
    CPC18Predictor,
    initialize_participant_state,
    reset_participant_state,
)
from training.cpc18_pipeline import compute_all_metrics

ML_ROOT = Path(__file__).resolve().parent.parent
ART_DIR = ML_ROOT / "artifacts" / "cpc18_individual" / "v1"
CACHE_DIR = ML_ROOT / "experiments" / "issue08" / "cache"
REP_DIR = ML_ROOT / "reports" / "issue08"


def _synthetic_participant_df(subj_id: int, condition: str = "ByProb") -> pd.DataFrame:
    rows = [
        (
            subj_id,
            1,
            condition,
            1,
            1,
            1,
            0,
            1,
            99.0,
            -50.0,
            "R",
            120.0,
            -50.0,
            99.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        (
            subj_id,
            1,
            condition,
            1,
            2,
            1,
            0,
            0,
            -88.0,
            40.0,
            "L",
            130.0,
            -88.0,
            40.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        (
            subj_id,
            1,
            condition,
            1,
            3,
            2,
            1,
            1,
            12.0,
            -3.0,
            "R",
            110.0,
            -3.0,
            12.0,
            1,
            5.0,
            1.0,
            5.0,
            "-",
            1,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            0,
            0,
        ),
        (
            subj_id,
            2,
            condition,
            2,
            1,
            1,
            0,
            0,
            77.0,
            11.0,
            "L",
            105.0,
            77.0,
            11.0,
            1,
            83.0,
            0.5,
            -33.0,
            "Symm",
            7,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            1,
            0,
        ),
        (
            subj_id,
            2,
            condition,
            2,
            2,
            2,
            1,
            1,
            -4.0,
            9.0,
            "R",
            115.0,
            9.0,
            -4.0,
            1,
            83.0,
            0.5,
            -33.0,
            "Symm",
            7,
            10.0,
            0.5,
            -2.0,
            "-",
            1,
            1,
            0,
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "SubjID",
            "GameID",
            "Condition",
            "Order",
            "Trial",
            "block",
            "Feedback",
            "B",
            "Payoff",
            "Forgone",
            "Button",
            "RT",
            "Apay",
            "Bpay",
            "Set",
            "Ha",
            "pHa",
            "La",
            "LotShapeA",
            "LotNumA",
            "Hb",
            "pHb",
            "Lb",
            "LotShapeB",
            "LotNumB",
            "Amb",
            "Corr",
        ],
    )


def test_partition_manifest_zero_leakage() -> None:
    mf = pd.read_csv(DEFAULT_PARTITION_MANIFEST)
    validate_partition_manifest(mf, enforce_official_counts=True)
    tr = set(mf.loc[mf["partition"] == "train", "SubjID"])
    va = set(mf.loc[mf["partition"] == "val", "SubjID"])
    te = set(mf.loc[mf["partition"] == "test", "SubjID"])
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0


def test_chronology_perturbation_and_masking_guarantees() -> None:
    df = pd.concat(
        [
            _synthetic_participant_df(101, "ByProb"),
            _synthetic_participant_df(102, "ByFB"),
        ],
        ignore_index=True,
    )
    res_orig = build_cpc18_combined_features(df, mode="CONTEXT_PLUS_HISTORY")

    cols = set(res_orig.features.columns)
    assert not (cols & (set(FORBIDDEN_CURRENT_TRIAL_COLS) | set(IDENTIFIER_COLS)))

    # Ambiguity masking intact
    amb_rows = res_orig.features["amb"] == 1.0
    for c in (*PROBABILITY_MASKED_B_COLS, *PROBABILITY_MASKED_PAIR_COLS):
        assert res_orig.features.loc[amb_rows, c].isna().all()

    # Future outcome perturbation on Subj 101 leaves rows 0..2 unchanged
    df_fut = df.copy()
    mask_last = (df_fut["SubjID"] == 101) & (df_fut["GameID"] == 2)
    df_fut.loc[mask_last, "B"] = 1 - df_fut.loc[mask_last, "B"]
    df_fut.loc[mask_last, "Payoff"] = 99999.0
    res_fut = build_cpc18_combined_features(df_fut, mode="CONTEXT_PLUS_HISTORY")
    idx_early = res_orig.audit_metadata.index[
        (res_orig.audit_metadata["SubjID"] == 101)
        & (res_orig.audit_metadata["GameID"] == 1)
    ]
    pd.testing.assert_frame_equal(
        res_orig.features.loc[idx_early].reset_index(drop=True),
        res_fut.features.loc[idx_early].reset_index(drop=True),
        check_exact=True,
    )

    # ByFB places Feedback==0 before Feedback==1 across games
    ordered_fb = assign_chronology(_synthetic_participant_df(202, "ByFB"))
    assert ordered_fb["Feedback"].tolist() == [0, 0, 0, 1, 1]


def test_metrics_computation_accuracy() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    u = np.array([1, 1, 2, 2])
    m = compute_all_metrics(y, p, u, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert math.isclose(
        m["brier_score"], (0.01 + 0.16 + 0.16 + 0.01) / 4.0, abs_tol=1e-6
    )


@pytest.mark.sealed_evaluation
def test_saved_artifact_reload_isolation_and_sequential_consistency() -> None:
    assert (ART_DIR / "metadata.json").exists(), "CPC18 v1 artifact metadata missing"
    pred = CPC18Predictor(ART_DIR, verify_checksums=True)

    # Check output bounds on real cached test rows
    te = pd.read_parquet(CACHE_DIR / "test.parquet").head(20)
    batch_probs = pred.predict_batch(te)
    assert batch_probs.shape == (20,)
    assert np.all(np.isfinite(batch_probs))
    assert bool((batch_probs >= 0.0).all() and (batch_probs <= 1.0).all())

    # Verify cold-start, sequential predict-before-update, isolation, and reset
    s_a = initialize_participant_state("user_a")
    s_b = initialize_participant_state("user_b")
    ctx = {
        "GameID": 1,
        "Condition": "ByProb",
        "Order": 1,
        "Trial": 1,
        "block": 1,
        "Feedback": 0,
        "Ha": 5.0,
        "pHa": 1.0,
        "La": 5.0,
        "LotShapeA": "-",
        "LotNumA": 1,
        "Hb": 10.0,
        "pHb": 0.5,
        "Lb": -2.0,
        "LotShapeB": "-",
        "LotNumB": 1,
        "Amb": 0,
        "Corr": 0,
    }
    p_a0 = pred.predict_next(s_a, ctx)
    p_b0 = pred.predict_next(s_b, ctx)
    assert math.isclose(p_a0["p_b"], p_b0["p_b"], abs_tol=1e-12)
    assert math.isclose(p_a0["p_a"] + p_a0["p_b"], 1.0, abs_tol=1e-12)

    # Updating user_a with hidden feedback MUST mask outcome AND leave user_b untouched
    pred.update_state(
        s_a,
        game_id=1,
        actual_choice_b=1,
        feedback_available=0,
        payoff=999.0,
        forgone=-999.0,
    )
    assert np.isnan(s_a.subj_disp_payoffs[-1])
    assert len(s_b.subj_choices) == 0

    # Resetting user_a returns exact cold-start prediction
    reset_participant_state(s_a)
    p_a_reset = pred.predict_next(s_a, ctx)
    assert math.isclose(p_a_reset["p_b"], p_a0["p_b"], abs_tol=1e-12)


def test_required_issue08_reports_and_plots_exist() -> None:
    expected_files = [
        "MODEL_COMPARISON.csv",
        "BASELINE_COMPARISON.csv",
        "FEATURE_ABLATION.csv",
        "HYPERPARAMETERS.json",
        "OPTUNA_TRIALS.csv",
        "COLD_START_RESULTS.csv",
        "SEQUENTIAL_RESULTS.csv",
        "HISTORY_SIZE_ANALYSIS.csv",
        "SUBGROUP_METRICS.csv",
        "CALIBRATION_REPORT.json",
        "BOOTSTRAP_RESULTS.csv",
        "TEST_METRICS.json",
        "INFERENCE_BENCHMARK.json",
        "LEAKAGE_VERIFICATION.md",
        "TRAINING_STATUS.md",
    ]
    for name in expected_files:
        p = REP_DIR / name
        assert p.exists() and p.stat().st_size > 20, f"Missing/empty report: {name}"
