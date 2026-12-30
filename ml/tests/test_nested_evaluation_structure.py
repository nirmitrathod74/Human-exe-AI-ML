"""Deterministic tests for strict 5x3 nested GroupKFold architecture (mocks only, zero training)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.optimize

from src.training.nested_cv import (
    NestedCVAuditError,
    NestedCVConfig,
    build_nested_group_cv_plan,
    run_nested_group_cv,
)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 06.1 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_nested_group_plan_zero_overlap_and_exact_coverage() -> None:
    # 30 groups x 4 samples = 120 rows
    groups = np.repeat([f"G{i:02d}" for i in range(30)], 4)
    cfg = NestedCVConfig(outer_splits=5, inner_splits=3, random_state=42)

    plan_a = build_nested_group_cv_plan(groups, cfg)
    plan_b = build_nested_group_cv_plan(groups, cfg)
    assert len(plan_a) == 5

    all_val_indices: list[int] = []
    for pa, pb in zip(plan_a, plan_b):
        # Deterministic reproducibility with seed 42
        assert np.array_equal(pa.train_indices, pb.train_indices)
        assert np.array_equal(pa.val_indices, pb.val_indices)
        assert len(pa.train_groups & pa.val_groups) == 0
        assert len(pa.inner_folds) == 3

        inner_val_cover: list[int] = []
        for inner in pa.inner_folds:
            assert len(inner.train_groups & inner.val_groups) == 0
            assert inner.train_groups <= pa.train_groups
            assert inner.val_groups <= pa.train_groups
            assert len(inner.train_groups & pa.val_groups) == 0
            assert len(inner.val_groups & pa.val_groups) == 0
            inner_val_cover.extend(inner.val_indices.tolist())

        assert sorted(inner_val_cover) == sorted(pa.train_indices.tolist())
        all_val_indices.extend(pa.val_indices.tolist())

    assert sorted(all_val_indices) == list(range(len(groups)))


def test_global_hyperparameters_explicitly_rejected() -> None:
    y = np.linspace(0.1, 0.9, 60)
    groups = np.repeat([f"G{i:02d}" for i in range(15)], 4)

    with pytest.raises(NestedCVAuditError, match="Global pre-selected hyperparameters"):
        run_nested_group_cv(
            y=y,
            groups=groups,
            model_names=["mock_a"],
            select_preprocessor=lambda *a: "identity",
            select_features=lambda *a: ["f1"],
            select_hyperparams=lambda *a: {"depth": 4},
            predict_inner_oof=lambda m, hp, tr, yy, inn, feats, prep: np.full(
                len(inn.val_indices), 0.5
            ),
            select_ensemble_weights=lambda mat, yy, names: {n: 1.0 for n in names},
            fit_calibrator=lambda p, yy: {"shift": 0.0},
            apply_calibrator=lambda p, cal: p + cal["shift"],
            fit_and_predict_outer=lambda m, hp, tr, yy, va, feats, prep: np.full(
                len(va), 0.5
            ),
            global_hyperparams={"depth": 8},
        )


def test_strict_nested_execution_order_and_zero_outer_val_leakage() -> None:
    n_groups = 20
    groups = np.repeat([f"G{i:02d}" for i in range(n_groups)], 3)
    rng = np.random.default_rng(42)
    y = rng.uniform(0.1, 0.9, size=len(groups))

    plans = build_nested_group_cv_plan(
        groups, NestedCVConfig(outer_splits=5, inner_splits=3, random_state=42)
    )
    outer_idx_cursor = 0
    callback_events: list[str] = []

    def select_preprocessor(tr_idx: np.ndarray, y_tr: np.ndarray, inner_folds) -> str:
        nonlocal outer_idx_cursor
        current_va = set(plans[outer_idx_cursor].val_indices.tolist())
        assert len(set(tr_idx.tolist()) & current_va) == 0
        outer_idx_cursor += 1
        callback_events.append("prep")
        return "robust_scaler"

    def select_features(
        itr_idx: np.ndarray, y_itr: np.ndarray, outer_f: int, inner_f: int
    ) -> list[str]:
        callback_events.append(f"feat_{outer_f}_{inner_f}")
        # Fold-specific feature selection proves it's NOT global
        return ["A_ev", "B_ev", f"fold_feat_{outer_f}_{inner_f}"]

    def select_hyperparams(
        mname: str, tr_idx: np.ndarray, y_tr: np.ndarray, inner_folds, feats, prep: str
    ):
        callback_events.append(f"hp_{mname}")
        return {"outer_n_train": len(tr_idx), "model": mname, "prep": prep}

    def predict_inner_oof(
        mname: str, hp, tr_idx, y_all, inner, feats, prep: str
    ) -> np.ndarray:
        assert len(inner.train_groups & inner.val_groups) == 0
        offset = 0.01 if mname == "mock_a" else -0.01
        return np.clip(
            np.full(
                len(inner.val_indices),
                float(np.mean(y_all[inner.train_indices])) + offset,
            ),
            0.0,
            1.0,
        )

    def select_ensemble_weights(
        inner_oof: np.ndarray, y_tr: np.ndarray, names
    ) -> dict[str, float]:
        assert inner_oof.shape == (len(y_tr), len(names))
        callback_events.append("ens")
        return {"mock_a": 0.7, "mock_b": 0.3}

    def fit_calibrator(inner_blend: np.ndarray, y_tr: np.ndarray) -> dict[str, float]:
        assert len(inner_blend) == len(y_tr)
        callback_events.append("cal")
        return {"bias_shift": float(np.mean(y_tr - inner_blend))}

    def apply_calibrator(preds: np.ndarray, cal: dict[str, float]) -> np.ndarray:
        return np.clip(preds + cal["bias_shift"], 0.0, 1.0)

    def fit_and_predict_outer(
        mname: str, hp, tr_idx, y_tr, va_idx, feats, prep: str
    ) -> np.ndarray:
        assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0
        assert hp["outer_n_train"] == len(tr_idx)
        offset = 0.01 if mname == "mock_a" else -0.01
        return np.clip(np.full(len(va_idx), float(np.mean(y_tr)) + offset), 0.0, 1.0)

    res = run_nested_group_cv(
        y=y,
        groups=groups,
        model_names=["mock_a", "mock_b"],
        select_preprocessor=select_preprocessor,
        select_features=select_features,
        select_hyperparams=select_hyperparams,
        predict_inner_oof=predict_inner_oof,
        select_ensemble_weights=select_ensemble_weights,
        fit_calibrator=fit_calibrator,
        apply_calibrator=apply_calibrator,
        fit_and_predict_outer=fit_and_predict_outer,
    )

    assert res.fully_nested is True
    assert len(res.outer_records) == 5
    assert not np.isnan(res.outer_oof_predictions).any()
    assert bool(
        (res.outer_oof_predictions >= 0.0).all()
        and (res.outer_oof_predictions <= 1.0).all()
    )

    expected_steps = [
        "isolate_outer_validation",
        "select_preprocessor_outer_train",
        "select_features_inner_train",
        "select_hyperparams_inner_cv",
        "generate_inner_oof",
        "select_ensemble_weights_inner_oof",
        "fit_calibration_inner_oof",
        "refit_outer_train_and_predict_val",
        "store_outer_oof",
    ]
    for rec in res.outer_records:
        assert rec.outer_group_overlap == 0
        assert rec.max_inner_group_overlap == 0
        assert rec.step_order == expected_steps
        assert len(rec.selected_features_per_inner_fold) == 3
        assert math.isclose(sum(rec.ensemble_weights.values()), 1.0, abs_tol=1e-9)


def test_invalid_ensemble_weights_rejected() -> None:
    y = np.linspace(0.1, 0.9, 60)
    groups = np.repeat([f"G{i:02d}" for i in range(15)], 4)

    with pytest.raises(NestedCVAuditError, match="non-negative and sum to 1"):
        run_nested_group_cv(
            y=y,
            groups=groups,
            model_names=["mock_a", "mock_b"],
            select_preprocessor=lambda *a: "none",
            select_features=lambda *a: ["f1"],
            select_hyperparams=lambda *a: {},
            predict_inner_oof=lambda m, hp, tr, yy, inn, feats, prep: np.full(
                len(inn.val_indices), 0.5
            ),
            select_ensemble_weights=lambda mat, yy, names: {
                "mock_a": 0.9,
                "mock_b": 0.5,
            },
            fit_calibrator=lambda p, yy: {"shift": 0.0},
            apply_calibrator=lambda p, cal: p,
            fit_and_predict_outer=lambda m, hp, tr, yy, va, feats, prep: np.full(
                len(va), 0.5
            ),
        )
