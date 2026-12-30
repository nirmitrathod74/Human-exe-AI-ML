"""Strict Nested GroupKFold Evaluation Architecture (Issue 06.1).

Addresses Phase 3's partial nestedness disclosure by enforcing that EVERY selection
step happens strictly inside the outer training split (and inner folds):
    1. Isolate outer validation groups.
    2. Select preprocessing exclusively within outer training data.
    3. Select features exclusively within each inner training fold.
    4. Select hyperparameters exclusively via inner CV (forbids pre-tuned global dicts).
    5. Generate inner OOF predictions (strictly outer-train rows).
    6. Select ensemble weights strictly using inner OOF predictions.
    7. Fit calibration strictly using eligible inner data.
    8. Refit selected configuration on outer training data.
    9. Predict isolated outer validation groups.
   10. Store outer OOF predictions + full audit log.

Architecture only — accepts injected callbacks/mocks and executes NO model fitting
or optimization by itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold


class NestedCVAuditError(ValueError):
    """Raised on leakage, overlap, misalignment, or forbidden global hyperparameter reuse."""


@dataclass(frozen=True)
class NestedCVConfig:
    outer_splits: int = 5
    inner_splits: int = 3
    random_state: int = 42
    forbid_global_hyperparams: bool = True

    def validate(self) -> None:
        if self.outer_splits < 2:
            raise NestedCVAuditError(
                f"outer_splits must be >= 2, got {self.outer_splits}"
            )
        if self.inner_splits < 2:
            raise NestedCVAuditError(
                f"inner_splits must be >= 2, got {self.inner_splits}"
            )


@dataclass(frozen=True)
class InnerFoldPlan:
    inner_fold: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_groups: frozenset[Any]
    val_groups: frozenset[Any]


@dataclass(frozen=True)
class OuterFoldPlan:
    outer_fold: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_groups: frozenset[Any]
    val_groups: frozenset[Any]
    inner_folds: tuple[InnerFoldPlan, ...]


@dataclass
class OuterFoldAuditRecord:
    outer_fold: int
    n_train: int
    n_val: int
    outer_group_overlap: int
    max_inner_group_overlap: int
    selected_preprocessor: str
    selected_features_per_inner_fold: list[list[str]]
    selected_hyperparams: dict[str, dict[str, Any]]
    ensemble_weights: dict[str, float]
    calibration_params: dict[str, Any]
    step_order: list[str] = field(default_factory=list)


@dataclass
class NestedCVResult:
    config: NestedCVConfig
    outer_oof_predictions: np.ndarray
    outer_fold_assignments: np.ndarray
    outer_records: list[OuterFoldAuditRecord]
    n_samples: int
    n_unique_groups: int
    fully_nested: bool = True


def _assert_disjoint_groups(
    train_groups: Sequence[Any],
    val_groups: Sequence[Any],
    label: str,
) -> tuple[frozenset[Any], frozenset[Any]]:
    tr = frozenset(train_groups)
    va = frozenset(val_groups)
    overlap = tr & va
    if overlap:
        raise NestedCVAuditError(
            f"Group leakage detected in {label}: {len(overlap)} overlapping group(s)"
        )
    return tr, va


def _ordered_group_permutation(groups: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic group-preserving row permutation using `seed` so GroupKFold is reproducible."""
    unique_groups = np.array(sorted(set(groups.tolist()), key=str), dtype=object)
    rng = np.random.default_rng(seed)
    perm_groups = rng.permutation(unique_groups)
    group_to_rank = {g: i for i, g in enumerate(perm_groups)}
    # Stable sort rows by permuted group rank while preserving within-group relative order
    ranks = np.array([group_to_rank[g] for g in groups], dtype=np.int64)
    return np.argsort(ranks, kind="mergesort")


def build_nested_group_cv_plan(
    groups: Sequence[Any],
    config: NestedCVConfig | None = None,
) -> list[OuterFoldPlan]:
    """Build and verify a deterministic 5x3 nested GroupKFold plan with zero group overlap."""
    cfg = config or NestedCVConfig()
    cfg.validate()

    g = np.asarray(groups, dtype=object)
    n_samples = len(g)
    if n_samples == 0:
        raise NestedCVAuditError("Cannot build nested CV plan on empty groups")
    unique_groups = set(g.tolist())
    if len(unique_groups) < cfg.outer_splits:
        raise NestedCVAuditError(
            f"Need at least {cfg.outer_splits} unique groups for outer CV, got {len(unique_groups)}"
        )

    perm = _ordered_group_permutation(g, cfg.random_state)
    g_perm = g[perm]

    outer_gkf = GroupKFold(n_splits=cfg.outer_splits)
    plans: list[OuterFoldPlan] = []
    seen_val_indices: list[int] = []

    for outer_idx, (tr_pos, va_pos) in enumerate(
        outer_gkf.split(np.zeros(n_samples), groups=g_perm)
    ):
        tr_idx = np.sort(perm[tr_pos])
        va_idx = np.sort(perm[va_pos])
        tr_groups, va_groups = _assert_disjoint_groups(
            g[tr_idx], g[va_idx], f"outer_fold_{outer_idx}"
        )
        seen_val_indices.extend(va_idx.tolist())

        if len(tr_groups) < cfg.inner_splits:
            raise NestedCVAuditError(
                f"Outer fold {outer_idx} has only {len(tr_groups)} train groups "
                f"(< inner_splits={cfg.inner_splits})"
            )

        inner_perm = _ordered_group_permutation(
            g[tr_idx], cfg.random_state + 1000 + outer_idx
        )
        g_in_perm = g[tr_idx][inner_perm]
        inner_gkf = GroupKFold(n_splits=cfg.inner_splits)
        inner_plans: list[InnerFoldPlan] = []
        seen_inner_val: list[int] = []

        for inner_idx, (itr_pos, iva_pos) in enumerate(
            inner_gkf.split(np.zeros(len(tr_idx)), groups=g_in_perm)
        ):
            itr_idx = np.sort(tr_idx[inner_perm[itr_pos]])
            iva_idx = np.sort(tr_idx[inner_perm[iva_pos]])
            itr_groups, iva_groups = _assert_disjoint_groups(
                g[itr_idx], g[iva_idx], f"outer_{outer_idx}_inner_{inner_idx}"
            )
            if not (itr_groups <= tr_groups and iva_groups <= tr_groups):
                raise NestedCVAuditError(
                    f"Inner fold ({outer_idx}, {inner_idx}) escaped outer training groups"
                )
            if (itr_groups & va_groups) or (iva_groups & va_groups):
                raise NestedCVAuditError(
                    f"Inner fold ({outer_idx}, {inner_idx}) leaked into outer validation groups"
                )
            seen_inner_val.extend(iva_idx.tolist())
            inner_plans.append(
                InnerFoldPlan(
                    inner_fold=inner_idx,
                    train_indices=itr_idx,
                    val_indices=iva_idx,
                    train_groups=itr_groups,
                    val_groups=iva_groups,
                )
            )

        if sorted(seen_inner_val) != sorted(tr_idx.tolist()):
            raise NestedCVAuditError(
                f"Outer fold {outer_idx}: inner validation indices do not exactly cover outer train"
            )

        plans.append(
            OuterFoldPlan(
                outer_fold=outer_idx,
                train_indices=tr_idx,
                val_indices=va_idx,
                train_groups=tr_groups,
                val_groups=va_groups,
                inner_folds=tuple(inner_plans),
            )
        )

    if sorted(seen_val_indices) != list(range(n_samples)):
        raise NestedCVAuditError(
            "Outer validation indices do not partition all samples exactly once"
        )

    return plans


def run_nested_group_cv(
    *,
    y: np.ndarray,
    groups: Sequence[Any],
    model_names: Sequence[str],
    select_preprocessor: Callable[
        [np.ndarray, np.ndarray, tuple[InnerFoldPlan, ...]], str
    ],
    select_features: Callable[[np.ndarray, np.ndarray, int, int], list[str]],
    select_hyperparams: Callable[
        [str, np.ndarray, np.ndarray, tuple[InnerFoldPlan, ...], list[list[str]], str],
        dict[str, Any],
    ],
    predict_inner_oof: Callable[
        [str, dict[str, Any], np.ndarray, np.ndarray, InnerFoldPlan, list[str], str],
        np.ndarray,
    ],
    select_ensemble_weights: Callable[
        [np.ndarray, np.ndarray, Sequence[str]], dict[str, float]
    ],
    fit_calibrator: Callable[[np.ndarray, np.ndarray], dict[str, Any]],
    apply_calibrator: Callable[[np.ndarray, dict[str, Any]], np.ndarray],
    fit_and_predict_outer: Callable[
        [str, dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[str], str],
        np.ndarray,
    ],
    global_hyperparams: dict[str, Any] | None = None,
    config: NestedCVConfig | None = None,
) -> NestedCVResult:
    """Execute strict nested GroupKFold orchestration using injected callbacks (no internal fitting)."""
    cfg = config or NestedCVConfig()
    cfg.validate()

    if cfg.forbid_global_hyperparams and global_hyperparams is not None:
        raise NestedCVAuditError(
            "Global pre-selected hyperparameters are forbidden in strict nested evaluation. "
            "Select hyperparameters exclusively inside inner CV via `select_hyperparams`."
        )

    y_arr = np.asarray(y, dtype=np.float64)
    g_arr = np.asarray(groups, dtype=object)
    if len(y_arr) != len(g_arr):
        raise NestedCVAuditError(
            f"y length ({len(y_arr)}) != groups length ({len(g_arr)})"
        )
    if not model_names:
        raise NestedCVAuditError("model_names must be non-empty")

    plans = build_nested_group_cv_plan(g_arr, cfg)
    n_samples = len(y_arr)
    outer_oof = np.full(n_samples, np.nan, dtype=np.float64)
    fold_assignments = np.full(n_samples, -1, dtype=np.int64)
    records: list[OuterFoldAuditRecord] = []

    for plan in plans:
        steps: list[str] = []
        tr_idx = plan.train_indices
        va_idx = plan.val_indices
        local_pos = {int(global_i): local_i for local_i, global_i in enumerate(tr_idx)}

        # Step 1: isolate outer validation groups
        _assert_disjoint_groups(
            g_arr[tr_idx], g_arr[va_idx], f"outer_fold_{plan.outer_fold}"
        )
        steps.append("isolate_outer_validation")

        # Step 2: select preprocessing exclusively within outer training data
        chosen_prep = select_preprocessor(tr_idx, y_arr[tr_idx], plan.inner_folds)
        steps.append("select_preprocessor_outer_train")

        # Step 3: select features exclusively within each inner training fold
        inner_features: list[list[str]] = []
        max_inner_overlap = 0
        for inner in plan.inner_folds:
            ov = len(inner.train_groups & inner.val_groups)
            max_inner_overlap = max(max_inner_overlap, ov)
            feats = list(
                select_features(
                    inner.train_indices,
                    y_arr[inner.train_indices],
                    plan.outer_fold,
                    inner.inner_fold,
                )
            )
            if not feats:
                raise NestedCVAuditError(
                    f"Empty feature list returned for outer={plan.outer_fold}, inner={inner.inner_fold}"
                )
            inner_features.append(feats)
        steps.append("select_features_inner_train")

        # Step 4: select hyperparameters using inner CV only
        chosen_hps: dict[str, dict[str, Any]] = {}
        for mname in model_names:
            hp = dict(
                select_hyperparams(
                    mname,
                    tr_idx,
                    y_arr[tr_idx],
                    plan.inner_folds,
                    inner_features,
                    chosen_prep,
                )
            )
            chosen_hps[mname] = hp
        steps.append("select_hyperparams_inner_cv")

        # Step 5: generate inner OOF predictions (outer training rows ONLY)
        inner_oof_mat = np.full(
            (len(tr_idx), len(model_names)), np.nan, dtype=np.float64
        )
        for m_col, mname in enumerate(model_names):
            for inner, feats in zip(plan.inner_folds, inner_features):
                preds_iva = np.asarray(
                    predict_inner_oof(
                        mname,
                        chosen_hps[mname],
                        tr_idx,
                        y_arr,
                        inner,
                        feats,
                        chosen_prep,
                    ),
                    dtype=np.float64,
                )
                if len(preds_iva) != len(inner.val_indices):
                    raise NestedCVAuditError(
                        f"Inner OOF prediction length mismatch for model '{mname}' "
                        f"outer={plan.outer_fold} inner={inner.inner_fold}"
                    )
                if not np.all(np.isfinite(preds_iva)):
                    raise NestedCVAuditError(
                        f"Non-finite inner OOF predictions for model '{mname}'"
                    )
                for gi, pred in zip(inner.val_indices, preds_iva):
                    inner_oof_mat[local_pos[int(gi)], m_col] = pred
        if np.isnan(inner_oof_mat).any():
            raise NestedCVAuditError(
                f"Outer fold {plan.outer_fold}: incomplete inner OOF matrix"
            )
        steps.append("generate_inner_oof")

        # Step 6: select ensemble weights using inner OOF predictions only
        weights = dict(
            select_ensemble_weights(inner_oof_mat, y_arr[tr_idx], model_names)
        )
        if set(weights.keys()) != set(model_names):
            raise NestedCVAuditError(
                "Ensemble weight keys must exactly match model_names"
            )
        w_vec = np.array([float(weights[m]) for m in model_names], dtype=np.float64)
        if np.any(w_vec < -1e-12) or not np.isclose(
            float(np.sum(w_vec)), 1.0, atol=1e-6
        ):
            raise NestedCVAuditError(
                f"Ensemble weights must be non-negative and sum to 1, got {weights}"
            )
        inner_blend = inner_oof_mat @ w_vec
        steps.append("select_ensemble_weights_inner_oof")

        # Step 7: fit calibration strictly on eligible inner data
        cal_params = dict(fit_calibrator(inner_blend, y_arr[tr_idx]))
        steps.append("fit_calibration_inner_oof")

        # Deterministic union of features chosen inside inner folds for outer refit
        outer_refit_feats = sorted({f for fl in inner_features for f in fl})

        # Step 8 & 9: refit selected config on outer training, predict isolated outer validation
        outer_mat = np.full((len(va_idx), len(model_names)), np.nan, dtype=np.float64)
        for m_col, mname in enumerate(model_names):
            p_va = np.asarray(
                fit_and_predict_outer(
                    mname,
                    chosen_hps[mname],
                    tr_idx,
                    y_arr[tr_idx],
                    va_idx,
                    outer_refit_feats,
                    chosen_prep,
                ),
                dtype=np.float64,
            )
            if len(p_va) != len(va_idx) or not np.all(np.isfinite(p_va)):
                raise NestedCVAuditError(
                    f"Invalid outer predictions for model '{mname}'"
                )
            outer_mat[:, m_col] = p_va
        steps.append("refit_outer_train_and_predict_val")

        outer_blend = outer_mat @ w_vec
        outer_cal = np.asarray(
            apply_calibrator(outer_blend, cal_params), dtype=np.float64
        )
        if len(outer_cal) != len(va_idx) or not np.all(np.isfinite(outer_cal)):
            raise NestedCVAuditError(
                f"Invalid calibrated outer predictions for fold {plan.outer_fold}"
            )

        # Step 10: store outer OOF predictions
        outer_oof[va_idx] = outer_cal
        fold_assignments[va_idx] = plan.outer_fold
        steps.append("store_outer_oof")

        records.append(
            OuterFoldAuditRecord(
                outer_fold=plan.outer_fold,
                n_train=len(tr_idx),
                n_val=len(va_idx),
                outer_group_overlap=len(plan.train_groups & plan.val_groups),
                max_inner_group_overlap=max_inner_overlap,
                selected_preprocessor=chosen_prep,
                selected_features_per_inner_fold=inner_features,
                selected_hyperparams=chosen_hps,
                ensemble_weights=weights,
                calibration_params=cal_params,
                step_order=steps,
            )
        )

    if np.isnan(outer_oof).any() or np.any(fold_assignments < 0):
        raise NestedCVAuditError("Incomplete outer OOF coverage")

    return NestedCVResult(
        config=cfg,
        outer_oof_predictions=outer_oof,
        outer_fold_assignments=fold_assignments,
        outer_records=records,
        n_samples=n_samples,
        n_unique_groups=len(set(g_arr.tolist())),
        fully_nested=True,
    )
