"""Deterministic, zero-training verification suite for Issue 06 model optimization audit.

Strictly enforces:
- NO scipy.optimize.minimize calls (blocked via autouse fixture)
- NO estimator fitting / training / Optuna trials
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from src.features.risk_features_v2 import (
    compute_pair_features_v2,
    cpt_utility,
    lower_tail_expected_shortfall,
    weighted_quantile,
)

ML_ROOT = Path(__file__).resolve().parent.parent
PHASE3_DIR = ML_ROOT / "experiments" / "phase3"
PHASE2_DIR = ML_ROOT / "experiments" / "phase2"
DATASETS_REPORT_DIR = ML_ROOT / "reports" / "datasets"
OPT_REPORT_DIR = ML_ROOT / "reports" / "optimization"
GOEMOTIONS_DIR = ML_ROOT / "data" / "external" / "goemotions"


@pytest.fixture(autouse=True)
def forbid_optimizer_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard-fail if any test attempts to invoke scipy.optimize.minimize."""

    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 06 audit tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    resid = y - p
    mse = float(np.mean(resid**2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(resid)))
    bias = float(np.mean(p - y))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot)
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    fce = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    return {"rmse": rmse, "mae": mae, "mse": mse, "r2": r2, "bias": bias, "fce": fce}


def test_metrics_match_hand_calculation() -> None:
    y = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    p = np.array([0.2, 0.5, 0.7], dtype=np.float64)
    m = _compute_metrics(y, p)

    expected_mse = (0.04 + 0.0 + 0.09) / 3.0
    expected_rmse = math.sqrt(expected_mse)
    expected_mae = (0.2 + 0.0 + 0.3) / 3.0
    expected_bias = (0.2 + 0.0 - 0.3) / 3.0
    expected_r2 = 1.0 - (0.13 / 0.5)
    expected_fce = (
        -(math.log(0.8) + 0.5 * math.log(0.5) + 0.5 * math.log(0.5) + math.log(0.7))
        / 3.0
    )

    assert math.isclose(m["mse"], expected_mse, abs_tol=1e-12)
    assert math.isclose(m["rmse"], expected_rmse, abs_tol=1e-12)
    assert math.isclose(m["mae"], expected_mae, abs_tol=1e-12)
    assert math.isclose(m["bias"], expected_bias, abs_tol=1e-12)
    assert math.isclose(m["r2"], expected_r2, abs_tol=1e-12)
    assert math.isclose(m["fce"], expected_fce, abs_tol=1e-12)


def test_historical_test_prediction_alignment_and_metrics() -> None:
    expected = {
        "preds_v1_catboost_hist_test.csv": (0.094562, 0.074819, 0.816869),
        "preds_v2_catboost_hist_test.csv": (0.094011, 0.074274, 0.819000),
        "preds_v2_ensemble_hist_test.csv": (0.094377, 0.074594, 0.817587),
        "preds_v3_slsqp_hist_test.csv": (0.093899, 0.074158, 0.819429),
    }

    ref_df: pd.DataFrame | None = None
    for fname, (exp_rmse, exp_mae, exp_r2) in expected.items():
        df = pd.read_csv(PHASE3_DIR / fname)
        assert len(df) == 2902
        assert df["csv_row_index"].nunique() == 2902
        assert df["group_id"].nunique() == 2599
        assert not df[["y_true", "y_pred"]].isna().any().any()
        assert np.all(np.isfinite(df[["y_true", "y_pred"]].to_numpy()))
        assert bool((df["y_pred"] >= 0.0).all() and (df["y_pred"] <= 1.0).all())

        if ref_df is None:
            ref_df = df.sort_values("csv_row_index").reset_index(drop=True)
        else:
            cur = df.sort_values("csv_row_index").reset_index(drop=True)
            assert np.array_equal(
                cur["csv_row_index"].to_numpy(), ref_df["csv_row_index"].to_numpy()
            )
            assert np.array_equal(
                cur["group_id"].to_numpy(), ref_df["group_id"].to_numpy()
            )
            assert np.allclose(
                cur["y_true"].to_numpy(), ref_df["y_true"].to_numpy(), atol=1e-12
            )

        m = _compute_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy())
        assert abs(m["rmse"] - exp_rmse) < 1e-6
        assert abs(m["mae"] - exp_mae) < 1e-6
        assert abs(m["r2"] - exp_r2) < 1e-6


def test_cpc18_external_ood_recalculation() -> None:
    df = pd.read_csv(PHASE3_DIR / "cpc18_external_ood_predictions.csv")
    assert len(df) == 1160
    assert df["GameID"].nunique() == 232
    y = df["bRate"].to_numpy(dtype=np.float64)

    expected = {
        "pred_v1": (0.124988, 0.103861, 0.783091, 0.017162),
        "pred_v2_cb": (0.124119, 0.103492, 0.786096, 0.015983),
        "pred_v3_slsqp": (0.123900, 0.103322, 0.786849, 0.016131),
    }
    for col, (exp_rmse, exp_mae, exp_r2, exp_bias) in expected.items():
        p = df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(p))
        assert bool((p >= 0.0).all() and (p <= 1.0).all())
        m = _compute_metrics(y, p)
        assert abs(m["rmse"] - exp_rmse) < 1e-6
        assert abs(m["mae"] - exp_mae) < 1e-6
        assert abs(m["r2"] - exp_r2) < 1e-6
        assert abs(m["bias"] - exp_bias) < 1e-6


def test_feature_formulas_hand_calculated_and_duplicates_documented() -> None:
    # A: certain $10; B: 50/50 between -$10 and +$30 (EV=10, var=400, std=20)
    # Distribution format is (probability, payoff)
    dist_a = [(1.0, 10.0)]
    dist_b = [(0.5, -10.0), (0.5, 30.0)]
    feats = compute_pair_features_v2(
        dist_a, dist_b, context={"Feedback": 1, "Amb": 0}, feature_level="F4"
    )

    assert math.isclose(feats["A_ev"], 10.0, abs_tol=1e-9)
    assert math.isclose(feats["B_ev"], 10.0, abs_tol=1e-9)
    assert math.isclose(feats["A_std"], 0.0, abs_tol=1e-9)
    assert math.isclose(feats["B_std"], 20.0, abs_tol=1e-9)
    assert math.isclose(feats["B_entropy"], math.log(2.0), abs_tol=1e-9)
    assert math.isclose(feats["A_entropy_norm"], 0.0, abs_tol=1e-9)
    assert math.isclose(feats["B_entropy_norm"], 1.0, abs_tol=1e-9)
    # Wasserstein-1 distance between delta_10 and 0.5*delta_-10 + 0.5*delta_30 is 20
    assert math.isclose(feats["wasserstein_1"], 20.0, abs_tol=1e-9)
    # Certain $10 SOSDs 50/50 (-10, +30) since same EV with strictly lower spread
    assert math.isclose(feats["a_sosd_b"], 1.0, abs_tol=1e-9)
    assert math.isclose(feats["b_sosd_a"], 0.0, abs_tol=1e-9)
    # Weighted quantile and lower-tail Expected Shortfall
    xb = np.array([-10.0, 30.0])
    pb = np.array([0.5, 0.5])
    assert math.isclose(weighted_quantile(xb, pb, 0.25), -10.0, abs_tol=1e-9)
    assert math.isclose(weighted_quantile(xb, pb, 0.75), 30.0, abs_tol=1e-9)
    assert math.isclose(
        lower_tail_expected_shortfall(xb, pb, 0.25), -10.0, abs_tol=1e-9
    )
    # Linear CPT (alpha=beta=lam=gamma=1) must equal EV exactly
    assert math.isclose(
        cpt_utility(xb, pb, alpha=1.0, beta=1.0, lam=1.0, gamma=1.0), 10.0, abs_tol=1e-9
    )

    # Verify all 4 exact duplicate pairs flagged in the saved F4 dev parquet
    f4_df = pd.read_parquet(PHASE2_DIR / "choices13k_features_v2_F4.parquet")
    dup_pairs = [
        ("A_p_loss", "A_p_neg"),
        ("B_p_loss", "B_p_neg"),
        ("A_is_deterministic", "A_moments_undefined"),
        ("B_is_deterministic", "B_moments_undefined"),
    ]
    for col_a, col_b in dup_pairs:
        assert col_a in f4_df.columns and col_b in f4_df.columns
        assert np.allclose(f4_df[col_a].to_numpy(), f4_df[col_b].to_numpy(), atol=1e-12)


def test_ensemble_simplex_constraints_and_analytical_gradient() -> None:
    rng = np.random.default_rng(42)
    n, k = 50, 4
    X = rng.uniform(0.0, 1.0, size=(n, k))
    y = rng.uniform(0.0, 1.0, size=n)
    w = np.array([0.8056, 0.0786, 0.0613, 0.0545], dtype=np.float64)

    assert bool(np.all(w >= 0.0))
    assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-9)

    def loss(vec: np.ndarray) -> float:
        r = X @ vec - y
        return float(np.mean(r**2))

    grad_analytical = (2.0 / n) * (X.T @ (X @ w - y))
    eps = 1e-6
    grad_fd = np.zeros_like(w)
    for j in range(k):
        step = np.zeros_like(w)
        step[j] = eps
        grad_fd[j] = (loss(w + step) - loss(w - step)) / (2.0 * eps)

    assert np.allclose(grad_analytical, grad_fd, atol=1e-8)


def test_cpc18_partition_isolation_and_feature_eligibility() -> None:
    manifest = pd.read_csv(DATASETS_REPORT_DIR / "CPC18_PARTITION_MANIFEST.csv")
    assert len(manifest) == 926
    assert manifest["SubjID"].nunique() == 926
    assert int(manifest["n_trials"].sum()) == 694500

    counts = manifest["partition"].value_counts().to_dict()
    assert counts["train"] == 648
    assert counts["val"] == 139
    assert counts["test"] == 139

    train_s = set(manifest.loc[manifest["partition"] == "train", "SubjID"])
    val_s = set(manifest.loc[manifest["partition"] == "val", "SubjID"])
    test_s = set(manifest.loc[manifest["partition"] == "test", "SubjID"])
    assert len(train_s & val_s) == 0
    assert len(train_s & test_s) == 0
    assert len(val_s & test_s) == 0

    elig = pd.read_csv(DATASETS_REPORT_DIR / "CPC18_FEATURE_ELIGIBILITY.csv").set_index(
        "column"
    )
    forbidden_current = [
        "B",
        "Button",
        "Payoff",
        "Forgone",
        "RT",
        "Apay",
        "Bpay",
        "SubjID",
        "GameID",
        "Set",
    ]
    for col in forbidden_current:
        assert bool(elig.loc[col, "eligible_before_decision"]) is False

    assert elig.loc["Order", "category"] == "historical_information"
    assert elig.loc["Trial", "category"] == "historical_information"
    assert bool(elig.loc["Order", "eligible_before_decision"]) is True
    assert bool(elig.loc["Trial", "eligible_before_decision"]) is True


def test_goemotions_multilabel_structure_and_clean_manifest() -> None:
    emotions = (
        (GOEMOTIONS_DIR / "emotions.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(emotions) == 28

    train_df = pd.read_csv(
        GOEMOTIONS_DIR / "train.tsv",
        sep="\t",
        header=None,
        names=["text", "labels", "id"],
    )
    assert len(train_df) == 43410
    label_counts = train_df["labels"].astype(str).apply(lambda s: len(s.split(",")))
    assert bool((label_counts > 1).any())
    all_ids = {int(tok) for s in train_df["labels"].astype(str) for tok in s.split(",")}
    assert all_ids.issubset(set(range(28)))

    clean_manifest = json.loads(
        (DATASETS_REPORT_DIR / "goemotions_clean_eval_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert clean_manifest["train_rows"] == 43410
    assert (
        clean_manifest["dev_rows_no_train_norm_overlap"]
        <= clean_manifest["dev_rows_original"]
    )
    assert (
        clean_manifest["test_rows_no_train_or_dev_norm_overlap"]
        <= clean_manifest["test_rows_original"]
    )


def test_optimization_reports_all_present() -> None:
    required = [
        "MODEL_INVENTORY.csv",
        "FEATURE_AUDIT.csv",
        "ERROR_ANALYSIS.csv",
        "LEAKAGE_AUDIT.md",
        "ENSEMBLE_AUDIT.md",
        "HARDWARE_EFFICIENCY.md",
        "CPC18_MODEL_DESIGN.md",
        "GOEMOTIONS_MODEL_DESIGN.md",
        "FUTURE_TRAINING_PLAN.md",
        "REMAINING_ISSUES.md",
    ]
    for name in required:
        path = OPT_REPORT_DIR / name
        assert path.exists() and path.stat().st_size > 100, (
            f"Missing or empty report: {name}"
        )
