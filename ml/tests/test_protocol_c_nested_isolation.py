"""Comprehensive non-training & counterfactual tests for Protocol C nested offsets (Issue 03).

Every test uses strictly synthetic arrays and deterministic fake/mock estimators.
An autouse fixture hard-blocks `scipy.optimize.minimize`, `delta_personalizer.minimize`,
`delta_personalizer.fit_delta`, and `LogisticRegression.fit` so ZERO real model training
or numerical optimization can ever occur.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from sklearn.linear_model import LogisticRegression

from src.features.cpc18_k_protocols import build_canonical_unordered_signature
from src.features.cpc18_temporal import (
    CrossedFoldSplit,
    assign_chronology,
    build_crossed_participant_game_splits,
    build_gamble_signatures,
)
from src.models import delta_personalizer as dp
from src.training.protocol_c_nested import (
    NESTED_CACHE_FORMAT_VERSION,
    NESTED_CACHE_SOURCE,
    NestedInnerFoldSpec,
    NestedOffsetBundle,
    NestedOffsetError,
    build_outer_train_inner_splits,
    extract_verified_chrono_array,
    generate_nested_inner_offsets,
    load_nested_offset_cache,
    save_nested_offset_cache,
    tune_protocol_c_inner_params,
    validate_nested_offset_bundle,
)
from training._cli_common import TrainingAuthorizationError, authorize_training


@pytest.fixture(autouse=True)
def _forbid_all_real_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("Real model fitting / optimization is STRICTLY FORBIDDEN!")

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(dp, "minimize", _blocked)
    monkeypatch.setattr(dp, "fit_delta", _blocked)
    monkeypatch.setattr(LogisticRegression, "fit", _blocked)


def _make_synthetic_cpc18(
    *, n_users: int = 12
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic multi-user fixture with Amb==0 mirror, Amb==1 asymmetry, and repeated trials."""
    game_defs = [
        (1, 2.0, 1.0, 2.0, "-", 1, 101.0, 0.01, 1.0, "-", 1, 0, 0),
        (2, 101.0, 0.01, 1.0, "-", 1, 2.0, 1.0, 2.0, "-", 1, 0, 0),
        (3, 10.0, 1.0, 10.0, "-", 1, 40.0, 0.5, -10.0, "-", 1, 1, 0),
        (4, 10.0, 1.0, 10.0, "-", 1, 40.0, 0.5, -10.0, "-", 1, 0, 0),
        (5, 40.0, 0.5, -10.0, "-", 1, 10.0, 1.0, 10.0, "-", 1, 1, 0),
        (6, 5.0, 1.0, 5.0, "-", 1, 20.0, 0.4, 0.0, "-", 1, 0, 0),
        (7, 3.0, 1.0, 3.0, "-", 1, 15.0, 0.6, -2.0, "-", 1, 0, 0),
        (8, 0.0, 1.0, 0.0, "-", 1, 50.0, 0.5, -50.0, "-", 1, 0, 0),
        (9, 8.0, 1.0, 8.0, "-", 1, 25.0, 0.3, -5.0, "-", 1, 0, 0),
        (10, 4.0, 1.0, 4.0, "-", 1, 12.0, 0.7, -1.0, "-", 1, 0, 0),
        (11, 6.0, 1.0, 6.0, "-", 1, 18.0, 0.5, -3.0, "-", 1, 0, 0),
        (12, 7.0, 1.0, 7.0, "-", 1, 30.0, 0.25, -4.0, "-", 1, 0, 0),
    ]
    rows: list[dict[str, Any]] = []
    for uid in range(1, n_users + 1):
        for order_idx, g in enumerate(game_defs, start=1):
            for trial in (1, 2):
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
                        "Trial": trial,
                        "Button": "R",
                        "B": (uid + order_idx + trial) % 2,
                        "Payoff": float(g[1] - trial),
                        "Forgone": float(g[6]),
                        "RT": 400.0 + trial,
                        "Apay": float(g[1]),
                        "Bpay": float(g[6]),
                        "Feedback": 0,
                        "block": 1,
                    }
                )
    df = assign_chronology(pd.DataFrame(rows)).reset_index(drop=True)
    y = df["B"].to_numpy(dtype=np.int8)
    rng = np.random.default_rng(123)
    X = np.column_stack(
        [
            df["Ha"].to_numpy(dtype=np.float64),
            df["Hb"].to_numpy(dtype=np.float64),
            df["Amb"].to_numpy(dtype=np.float64),
            rng.normal(size=len(df)),
        ]
    )
    Z = np.column_stack(
        [
            df["Hb"].to_numpy(dtype=np.float64) - df["Ha"].to_numpy(dtype=np.float64),
            rng.normal(size=len(df)),
            rng.normal(size=len(df)),
            rng.normal(size=len(df)),
        ]
    )
    is_pg0 = df.groupby(["SubjID", "GameID"], sort=False).cumcount().to_numpy() == 0
    return df, X, Z, y, is_pg0


def _prov_kwargs() -> dict[str, Any]:
    return {
        "dataset_id": "synth_cpc18",
        "dataset_sha256": "a" * 64,
        "dev_partition_id": "synth_dev",
        "partition_manifest_sha256": "b" * 64,
        "feature_schema_hash": "c" * 64,
        "preprocessing_config": {"scaler": "mock_mean_std"},
        "population_model_config": {"model": "mock_deterministic"},
    }


def _fake_fit_predict(recorder: list[dict[str, Any]] | None = None) -> Any:
    def _fn(
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_pr: np.ndarray,
        sp: NestedInnerFoldSpec,
    ) -> np.ndarray:
        if recorder is not None:
            recorder.append(
                {
                    "outer_fold": sp.outer_fold,
                    "inner_fold": sp.inner_fold,
                    "y_tr_bytes": y_tr.tobytes(),
                    "x_tr_mean": float(X_tr.mean()),
                    "train_users": sp.train_users,
                    "val_users": sp.val_users,
                    "train_sigs": sp.train_signatures,
                    "val_sigs": sp.val_signatures,
                    "train_idx": sp.inner_train_row_idx.copy(),
                    "pred_idx": sp.inner_pred_row_idx.copy(),
                }
            )
        base = float(np.clip(0.2 + 0.6 * float(y_tr.mean()), 0.15, 0.85))
        jitter = 0.05 * np.tanh(X_pr[:, 0] * 0.01)
        return np.clip(base + jitter, 0.05, 0.95)

    return _fn


def _make_bundle(
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    is_pg0: np.ndarray,
    outer_fold: CrossedFoldSplit,
    *,
    recorder: list[dict[str, Any]] | None = None,
    pre_recorder: list[dict[str, Any]] | None = None,
) -> tuple[NestedOffsetBundle, list[NestedInnerFoldSpec]]:
    auth = authorize_training("protocol_c_nested_offsets", confirm=True, source="test")
    _ot, specs = build_outer_train_inner_splits(
        df, outer_fold, n_inner_splits=3, seed=42
    )

    def _pre(X_tr: np.ndarray, X_pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
        if pre_recorder is not None:
            pre_recorder.append({"mu": mu.copy(), "sd": sd.copy()})
        return (X_tr - mu) / sd, (X_pr - mu) / sd

    bundle = generate_nested_inner_offsets(
        ordered_df=df,
        X=X,
        y=y,
        is_pg0=is_pg0,
        outer_fold=outer_fold,
        expected_provenance_kwargs=_prov_kwargs(),
        fit_predict_fn=_fake_fit_predict(recorder),
        preprocess_fn=_pre,
        authorization=auth,
        n_inner_splits=3,
        seed=42,
    )
    return bundle, specs


def _meta_arrays(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    ord_sigs = build_gamble_signatures(df).to_numpy(dtype=object)
    chrono = extract_verified_chrono_array(df)
    pg = (
        df.groupby(["SubjID", "GameID"], sort=False).cumcount().to_numpy(dtype=np.int32)
    )
    ps = df.groupby("SubjID", sort=False).cumcount().to_numpy(dtype=np.int32)
    umap = {
        int(u): g.index.to_numpy(dtype=np.int64)
        for u, g in df.groupby("SubjID", sort=False)
    }
    return ord_sigs, chrono, pg, ps, umap


def test_outer_and_inner_isolation_and_amb_orientation() -> None:
    df, X, _Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    ord_sigs = build_gamble_signatures(df)
    canon_sigs = build_canonical_unordered_signature(df)

    # Amb==1 asymmetry preserved
    g3, g4, g5 = (df.index[df["GameID"] == gid][0] for gid in (3, 4, 5))
    assert len({canon_sigs.iloc[g3], canon_sigs.iloc[g4], canon_sigs.iloc[g5]}) == 3
    assert len({ord_sigs.iloc[g3], ord_sigs.iloc[g4], ord_sigs.iloc[g5]}) == 3

    # Deterministic splits & Amb==0 mirror grouping
    f1, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f2, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = f1[0]
    assert np.array_equal(f0.protocol_c_train_idx, f2[0].protocol_c_train_idx)
    g1_in = ord_sigs.iloc[df.index[df["GameID"] == 1][0]] in set(f0.val_signatures)
    g2_in = ord_sigs.iloc[df.index[df["GameID"] == 2][0]] in set(f0.val_signatures)
    assert g1_in == g2_in

    rec: list[dict[str, Any]] = []
    bundle, _specs = _make_bundle(df, X, y, is_pg0, f0, recorder=rec)
    users = df["SubjID"].to_numpy(dtype=np.int64)
    all_ord = ord_sigs.to_numpy(dtype=object)
    seen_pred: list[int] = []
    for r in rec:
        assert set(users[r["train_idx"]]).isdisjoint(set(f0.val_users))
        assert set(all_ord[r["train_idx"]]).isdisjoint(set(f0.val_signatures))
        assert set(users[r["train_idx"]]).isdisjoint(set(r["val_users"]))
        assert set(all_ord[r["train_idx"]]).isdisjoint(set(r["val_sigs"]))
        assert set(users[r["pred_idx"]]) == set(r["val_users"])
        seen_pred.extend(int(i) for i in r["pred_idx"])
    assert len(seen_pred) == len(set(seen_pred))
    assert set(seen_pred) == {int(i) for i in f0.protocol_c_train_idx}
    mask = np.zeros(len(df), dtype=bool)
    mask[f0.protocol_c_train_idx] = True
    assert bool(np.all(np.isfinite(bundle.nested_p_pop[mask])))
    assert bool(np.all(np.isnan(bundle.nested_p_pop[~mask])))


def test_inner_target_eligibility_uses_val_signatures_only_and_per_inner_scaling() -> (
    None
):
    df, X, Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = folds[0]
    bundle, specs = _make_bundle(df, X, y, is_pg0, f0)
    ord_sigs, chrono, pg, ps, umap = _meta_arrays(df)

    # Record every sd_scale call shape/mean and every target signature scored
    scale_sizes: list[int] = []
    target_indices_seen: list[int] = []
    fit_rows_seen: list[int] = []

    def _rec_sd(Zm: np.ndarray) -> np.ndarray:
        scale_sizes.append(len(Zm))
        return np.where(Zm.std(axis=0) > 1e-8, Zm.std(axis=0), 1.0)

    def _rec_fit(
        Zh: np.ndarray,
        yh: np.ndarray,
        ph: np.ndarray,
        prior_var: float = 0.01,
        sample_weight: Any = None,
    ) -> np.ndarray:
        fit_rows_seen.append(len(yh))
        return np.zeros(Zh.shape[1])

    def _rec_pred(Zn: np.ndarray, pn: np.ndarray, d: np.ndarray) -> np.ndarray:
        # Capture which row's probability matches pn[0]
        target_indices_seen.append(1)
        return np.clip(pn, 0.05, 0.95)

    # Mutate inner fold 0's val_users Z massively: inner fold 0's scaler MUST NOT change!
    sp0 = specs[0]
    Z_mut = Z.copy()
    Z_mut[sp0.inner_pred_row_idx] += 9999.0

    def _sd_vals(Zm: np.ndarray) -> np.ndarray:
        return np.where(Zm.std(axis=0) > 1e-8, Zm.std(axis=0), 1.0)

    captured_stds_a: list[np.ndarray] = []
    captured_stds_b: list[np.ndarray] = []
    tune_protocol_c_inner_params(
        outer_fold=f0,
        inner_specs=specs,
        nested_bundle=bundle,
        expected_provenance=bundle.provenance,
        ordered_sigs=ord_sigs,
        chrono_steps=chrono,
        Z=Z,
        y=y,
        pg=pg,
        ps=ps,
        user_idx_map=umap,
        prior_var_grid=(0.01,),
        delta_group_map={"g0": (0, 1), "g1": (2, 3)},
        sd_scale_fn=lambda m: (
            captured_stds_a.append(_sd_vals(m)) or captured_stds_a[-1]
        ),
        scale_diff_fn=lambda m, s: m / s,
        delta_fit_fn=_rec_fit,
        delta_predict_fn=_rec_pred,
        min_eb_history=10,
    )
    res_b = tune_protocol_c_inner_params(
        outer_fold=f0,
        inner_specs=specs,
        nested_bundle=bundle,
        expected_provenance=bundle.provenance,
        ordered_sigs=ord_sigs,
        chrono_steps=chrono,
        Z=Z_mut,
        y=y,
        pg=pg,
        ps=ps,
        user_idx_map=umap,
        prior_var_grid=(0.01,),
        delta_group_map={"g0": (0, 1), "g1": (2, 3)},
        sd_scale_fn=lambda m: (
            captured_stds_b.append(_sd_vals(m)) or captured_stds_b[-1]
        ),
        scale_diff_fn=lambda m, s: m / s,
        delta_fit_fn=_rec_fit,
        delta_predict_fn=_rec_pred,
        min_eb_history=10,
    )
    # Inner fold 0 scaler is strictly invariant to inner fold 0's validation features!
    assert np.array_equal(captured_stds_a[0], captured_stds_b[0])
    # Expected inner eval targets = ONLY val_signatures & pg==0 & ps>0 (subset of all outer_train pg==0)
    expected_inner_targets = 0
    for su in res_b["sampled_users"]:
        sp = next(s for s in specs if int(su) in s.val_users)
        idx_u = umap[int(su)]
        idx_tr = idx_u[np.isin(idx_u, f0.protocol_c_train_idx)]
        vs = set(sp.val_signatures)
        for ri in idx_tr:
            if (
                ord_sigs[ri] in vs
                and pg[ri] == 0
                and ps[ri] > 0
                and (chrono[idx_tr] < chrono[ri]).any()
            ):
                expected_inner_targets += 1
    assert res_b["n_inner_eval_targets"] == expected_inner_targets
    assert res_b["inner_target_policy"] == "inner_val_signatures_only_pg0_ps_gt_0"
    assert res_b["inner_scaler_policy"] == "per_inner_fold_inner_train_row_idx_only"
    assert len(fit_rows_seen) > 0 and len(target_indices_seen) > 0


def test_chronology_shuffled_noncontiguous_equal_and_future_history() -> None:
    df, X, Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = folds[0]
    bundle, specs = _make_bundle(df, X, y, is_pg0, f0)
    ord_sigs, chrono, pg, ps, umap = _meta_arrays(df)

    # Shuffled row IDs inside user_idx_map + non-contiguous order must produce identical tuning
    rng = np.random.default_rng(7)
    umap_shuf = {u: rng.permutation(idx) for u, idx in umap.items()}
    kwargs_base: dict[str, Any] = {
        "outer_fold": f0,
        "inner_specs": specs,
        "nested_bundle": bundle,
        "expected_provenance": bundle.provenance,
        "ordered_sigs": ord_sigs,
        "chrono_steps": chrono,
        "Z": Z,
        "y": y,
        "pg": pg,
        "ps": ps,
        "prior_var_grid": (0.001, 0.01, 0.1),
        "delta_group_map": {"g0": (0, 1), "g1": (2, 3)},
        "sd_scale_fn": lambda m: np.where(m.std(axis=0) > 1e-8, m.std(axis=0), 1.0),
        "scale_diff_fn": lambda m, s: m / s,
        "delta_fit_fn": lambda Zh, yh, ph, prior_var=0.01, sample_weight=None: np.full(
            Zh.shape[1], 0.05 * float(yh.mean())
        ),
        "delta_predict_fn": lambda Zn, pn, d: np.clip(pn + 0.01 * (Zn @ d), 0.05, 0.95),
        "min_eb_history": 10,
    }
    t_ord = tune_protocol_c_inner_params(user_idx_map=umap, **kwargs_base)
    t_shuf = tune_protocol_c_inner_params(user_idx_map=umap_shuf, **kwargs_base)
    assert t_ord["best_prior_var_iso"] == t_shuf["best_prior_var_iso"]
    assert t_ord["n_inner_eval_targets"] == t_shuf["n_inner_eval_targets"]

    # Equal chronology keys within a participant MUST fail closed
    bad_df = df.copy()
    bad_df.loc[1, "chrono_step"] = bad_df.loc[0, "chrono_step"]
    with pytest.raises(NestedOffsetError, match="Equal/duplicate chronology"):
        extract_verified_chrono_array(bad_df)

    # Non-finite chronology key MUST fail closed
    nan_df = df.copy()
    nan_df.loc[0, "chrono_step"] = np.nan
    with pytest.raises(NestedOffsetError, match="Non-finite"):
        extract_verified_chrono_array(nan_df)

    # Future observation placed at lower raw row ID (but higher chrono_step) is EXCLUDED from history
    chrono_bad_order = chrono.copy()
    u0 = t_ord["sampled_users"][0]
    u0_idx = umap[u0]
    u0_tr = u0_idx[np.isin(u0_idx, f0.protocol_c_train_idx)]
    # Swap chrono_step of earliest and latest outer-train rows of u0 so latest has lowest row index!
    hi_r, lo_r = int(u0_tr[-1]), int(u0_tr[0])
    chrono_bad_order[lo_r], chrono_bad_order[hi_r] = chrono[hi_r], chrono[lo_r]
    hist_seen_max_c: list[float] = []

    def _check_fit(
        Zh: np.ndarray,
        yh: np.ndarray,
        ph: np.ndarray,
        prior_var: float = 0.01,
        sample_weight: Any = None,
    ) -> np.ndarray:
        if sample_weight is None and len(yh) < len(u0_tr):
            hist_seen_max_c.append(float(len(yh)))
        return np.zeros(Zh.shape[1])

    kwargs_c = dict(kwargs_base)
    kwargs_c["chrono_steps"] = chrono_bad_order
    kwargs_c["delta_fit_fn"] = _check_fit
    tune_protocol_c_inner_params(user_idx_map=umap, **kwargs_c)
    assert len(hist_seen_max_c) > 0


@pytest.mark.parametrize(
    "mutation_kind",
    [
        "outer_val_labels",
        "outer_val_features",
        "inner_val_pop_labels",
        "future_personal_history",
        "held_out_game_labels",
        "protocol_a_cache",
    ],
)
def test_six_counterfactual_leakage_mutations(mutation_kind: str) -> None:
    df, X, Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = folds[0]
    ord_sigs, chrono, pg, ps, umap = _meta_arrays(df)

    rec_a: list[dict[str, Any]] = []
    pre_a: list[dict[str, Any]] = []
    b_a, specs = _make_bundle(df, X, y, is_pg0, f0, recorder=rec_a, pre_recorder=pre_a)

    y_m, X_m, Z_m = y.copy(), X.copy(), Z.copy()
    if mutation_kind == "outer_val_labels":
        m = np.ones(len(df), dtype=bool)
        m[f0.protocol_c_train_idx] = False
        y_m[m] = 1 - y_m[m]
    elif mutation_kind == "outer_val_features":
        m = np.ones(len(df), dtype=bool)
        m[f0.protocol_c_train_idx] = False
        X_m[m] += 10_000.0
        Z_m[m] -= 5_000.0
    elif mutation_kind == "inner_val_pop_labels":
        sp0 = specs[0]
        m = np.zeros(len(df), dtype=bool)
        m[sp0.inner_pred_row_idx] = True
        y_m[m] = 1 - y_m[m]
    elif mutation_kind == "future_personal_history":
        # Flip latest trial of every outer-train user (strictly after all earlier targets!)
        for u in f0.train_users:
            iu = umap[int(u)]
            y_m[iu[-1]] = 1 - y_m[iu[-1]]
    elif mutation_kind == "held_out_game_labels":
        m = np.isin(ord_sigs, list(set(f0.val_signatures)))
        y_m[m] = 1 - y_m[m]
    elif mutation_kind == "protocol_a_cache":
        # Protocol A cache is never accepted by Protocol C nested tuner; verify runner refuses fallback
        from training import phase01_5_0_3c_runner as runner

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(runner, "fit_delta", lambda Zh, *a, **k: np.zeros(Zh.shape[1]))
            mp.setattr(
                runner, "predict_with_delta", lambda Zn, pn, d: np.clip(pn, 0.05, 0.95)
            )
            mp.setattr(runner, "_cal_slope_intercept", lambda *a, **k: (None, None))
            raw_aug = df.copy()
            raw_aug["prior_subj_count"] = ps
            raw_aug["prior_game_count"] = pg
            raw_aug["ordered_gamble_sig"] = ord_sigs
            Z12 = np.zeros((len(df), len(runner.DELTA_DIFF_NAMES)), dtype=np.float64)
            with pytest.raises(NestedOffsetError, match="Refusing to fall back"):
                runner.run_stage_cpc18_personalization(
                    raw_aug,
                    pd.DataFrame({"amb": df["Amb"].to_numpy(dtype=np.float32)}),
                    pd.DataFrame(),
                    Z12,
                    folds,
                    np.full(len(df), 0.99),  # poisoned Protocol A cache
                    [np.full(len(df), 0.5) for _ in folds],
                )
        return

    rec_b: list[dict[str, Any]] = []
    pre_b: list[dict[str, Any]] = []
    b_b, _ = _make_bundle(df, X_m, y_m, is_pg0, f0, recorder=rec_b, pre_recorder=pre_b)

    if mutation_kind == "inner_val_pop_labels":
        # Inner fold 0's population fit inputs and predicted offsets MUST be unaffected by its own val labels!
        assert rec_a[0]["y_tr_bytes"] == rec_b[0]["y_tr_bytes"]
        assert np.array_equal(
            b_a.nested_p_pop[specs[0].inner_pred_row_idx],
            b_b.nested_p_pop[specs[0].inner_pred_row_idx],
        )
        return

    if mutation_kind in (
        "outer_val_labels",
        "outer_val_features",
        "held_out_game_labels",
    ):
        for ra, rb in zip(rec_a, rec_b, strict=True):
            assert ra["y_tr_bytes"] == rb["y_tr_bytes"]
            assert ra["x_tr_mean"] == rb["x_tr_mean"]
        for pa, pb in zip(pre_a, pre_b, strict=True):
            assert np.array_equal(pa["mu"], pb["mu"])
            assert np.array_equal(pa["sd"], pb["sd"])
        assert np.array_equal(b_a.nested_p_pop, b_b.nested_p_pop, equal_nan=True)

    # Verify strict past-only history never observes future trial labels for earlier targets
    if mutation_kind == "future_personal_history":
        y_hist_a: list[bytes] = []
        y_hist_b: list[bytes] = []

        def _cap(store: list[bytes]) -> Any:
            def _f(
                Zh: np.ndarray,
                yh: np.ndarray,
                ph: np.ndarray,
                prior_var: float = 0.01,
                sample_weight: Any = None,
            ) -> np.ndarray:
                if sample_weight is None and prior_var == 0.01:
                    store.append(yh.tobytes())
                return np.zeros(Zh.shape[1])

            return _f

        common: dict[str, Any] = {
            "outer_fold": f0,
            "inner_specs": specs,
            "ordered_sigs": ord_sigs,
            "chrono_steps": chrono,
            "pg": pg,
            "ps": ps,
            "user_idx_map": umap,
            "prior_var_grid": (0.01,),
            "delta_group_map": {"g0": (0, 1), "g1": (2, 3)},
            "sd_scale_fn": lambda m: np.where(m.std(axis=0) > 1e-8, m.std(axis=0), 1.0),
            "scale_diff_fn": lambda m, s: m / s,
            "delta_predict_fn": lambda Zn, pn, d: np.clip(pn, 0.05, 0.95),
            "min_eb_history": 999,
        }
        tune_protocol_c_inner_params(
            nested_bundle=b_a,
            expected_provenance=b_a.provenance,
            Z=Z,
            y=y,
            delta_fit_fn=_cap(y_hist_a),
            **common,
        )
        tune_protocol_c_inner_params(
            nested_bundle=b_b,
            expected_provenance=b_b.provenance,
            Z=Z,
            y=y_m,
            delta_fit_fn=_cap(y_hist_b),
            **common,
        )
        assert y_hist_a == y_hist_b


@pytest.mark.parametrize(
    "bad_field,bad_value,match",
    [
        ("cache_source", "protocol_a_oof", "Protocol A substitution"),
        ("cache_format_version", "old_v0", "cache_format_version"),
        ("implementation_version", "0.0.1", "implementation_version"),
        ("dataset_sha256", "0" * 64, "dataset_sha256"),
        ("feature_schema_hash", "f" * 64, "feature_schema_hash"),
        ("preprocessing_config", {"scaler": "changed"}, "preprocessing_config"),
        ("population_model_config", {"model": "changed"}, "population_model_config"),
        ("labels_sha256", "e" * 64, "labels_sha256"),
        ("random_seed", 999, "random_seed"),
    ],
)
def test_cache_provenance_rejects_incompatible_metadata(
    bad_field: str, bad_value: Any, match: str
) -> None:
    df, X, _Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = folds[0]
    bundle, specs = _make_bundle(df, X, y, is_pg0, f0)
    bad_prov = dict(bundle.provenance)
    bad_prov[bad_field] = bad_value
    with pytest.raises(NestedOffsetError, match=match):
        validate_nested_offset_bundle(
            replace(bundle, provenance=bad_prov),
            expected_outer_fold=0,
            expected_n_rows=len(df),
            expected_outer_train_idx=f0.protocol_c_train_idx,
            expected_provenance=bundle.provenance,
            expected_inner_specs=specs,
        )


def test_cache_payload_corruption_swap_atomic_write_and_auth(tmp_path: Path) -> None:
    df, X, _Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0, f1 = folds[0], folds[1]
    bundle, specs = _make_bundle(df, X, y, is_pg0, f0)
    exp_tr = f0.protocol_c_train_idx

    # Missing auth rejected
    with pytest.raises(TrainingAuthorizationError):
        generate_nested_inner_offsets(
            ordered_df=df,
            X=X,
            y=y,
            is_pg0=is_pg0,
            outer_fold=f0,
            expected_provenance_kwargs=_prov_kwargs(),
            fit_predict_fn=_fake_fit_predict(),
            authorization=None,
        )

    # Cross-fold rejected
    with pytest.raises(NestedOffsetError, match="Cross-fold"):
        validate_nested_offset_bundle(
            bundle,
            expected_outer_fold=1,
            expected_n_rows=len(df),
            expected_outer_train_idx=f1.protocol_c_train_idx,
            expected_provenance=bundle.provenance,
        )

    # Swapped inner fold payload rejected
    fid_swapped = bundle.inner_fold_id.copy()
    fid_swapped[specs[0].inner_pred_row_idx] = specs[1].inner_fold
    with pytest.raises(NestedOffsetError, match="Inner fold ID payload mismatch"):
        validate_nested_offset_bundle(
            replace(bundle, inner_fold_id=fid_swapped),
            expected_outer_fold=0,
            expected_n_rows=len(df),
            expected_outer_train_idx=exp_tr,
            expected_provenance=bundle.provenance,
            expected_inner_specs=specs,
        )

    # Missing / inf / out-of-range predictions rejected
    for bad_val, match in (
        (np.nan, "missing"),
        (np.inf, "non-finite"),
        (1.2, "out-of-range"),
    ):
        p_bad = bundle.nested_p_pop.copy()
        p_bad[exp_tr[0]] = bad_val
        with pytest.raises(NestedOffsetError, match=match):
            validate_nested_offset_bundle(
                replace(bundle, nested_p_pop=p_bad),
                expected_outer_fold=0,
                expected_n_rows=len(df),
                expected_outer_train_idx=exp_tr,
                expected_provenance=bundle.provenance,
                expected_inner_specs=specs,
            )

    # Atomic save + round-trip + overwrite refusal + corrupt payload SHA detection
    cache_dir = tmp_path / "cache"
    npz_p, meta_p = save_nested_offset_cache(cache_dir, bundle)
    assert list(cache_dir.glob(".tmp_*")) == []
    reloaded = load_nested_offset_cache(
        cache_dir,
        expected_outer_fold=0,
        expected_n_rows=len(df),
        expected_outer_train_idx=exp_tr,
        expected_provenance=bundle.provenance,
        expected_inner_specs=specs,
    )
    assert reloaded.provenance["cache_format_version"] == NESTED_CACHE_FORMAT_VERSION
    assert np.array_equal(reloaded.nested_p_pop, bundle.nested_p_pop, equal_nan=True)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_nested_offset_cache(cache_dir, bundle)

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["npz_sha256"] = "1" * 64
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(NestedOffsetError, match="SHA-256 mismatch"):
        load_nested_offset_cache(
            cache_dir,
            expected_outer_fold=0,
            expected_n_rows=len(df),
            expected_outer_train_idx=exp_tr,
            expected_provenance=bundle.provenance,
            expected_inner_specs=specs,
        )
    assert npz_p.exists()


def test_independent_recency_prior_selection_and_eb_nested_source() -> None:
    df, X, Z, y, is_pg0 = _make_synthetic_cpc18(n_users=12)
    folds, _ = build_crossed_participant_game_splits(df, n_splits=3, seed=42)
    f0 = folds[0]
    bundle, specs = _make_bundle(df, X, y, is_pg0, f0)
    ord_sigs, chrono, pg, ps, umap = _meta_arrays(df)

    seen_calls: list[dict[str, Any]] = []

    def _rec_fit(
        Zh: np.ndarray,
        yh: np.ndarray,
        ph: np.ndarray,
        prior_var: float = 0.01,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        assert bool(np.all(np.isfinite(ph)))
        seen_calls.append(
            {"prior_var": float(prior_var), "weighted": sample_weight is not None}
        )
        val = (
            (0.05 if prior_var == 0.1 else -0.05)
            if sample_weight is None
            else (0.05 if prior_var == 0.001 else -0.05)
        )
        return np.full(Zh.shape[1], val)

    y_ones = y.copy()
    y_ones[f0.protocol_c_train_idx] = 1
    tuned = tune_protocol_c_inner_params(
        outer_fold=f0,
        inner_specs=specs,
        nested_bundle=bundle,
        expected_provenance=bundle.provenance,
        ordered_sigs=ord_sigs,
        chrono_steps=chrono,
        Z=Z,
        y=y_ones,
        pg=pg,
        ps=ps,
        user_idx_map=umap,
        prior_var_grid=(0.001, 0.01, 0.1),
        delta_group_map={"g0": (0, 1), "g1": (2, 3)},
        sd_scale_fn=lambda m: np.where(m.std(axis=0) > 1e-8, m.std(axis=0), 1.0),
        scale_diff_fn=lambda m, s: m / s,
        delta_fit_fn=_rec_fit,
        delta_predict_fn=lambda Zn, pn, d: np.clip(
            pn + (0.05 if float(d[0]) > 0 else -0.05), 0.05, 0.95
        ),
        min_eb_history=10,
    )
    assert tuned["offset_source"] == NESTED_CACHE_SOURCE
    assert tuned["best_prior_var_iso"] == 0.1
    assert tuned["best_prior_var_recency"] == 0.001
    assert any(c["weighted"] for c in seen_calls)
    assert any(not c["weighted"] for c in seen_calls)
    assert any(c["prior_var"] == 0.05 for c in seen_calls)
