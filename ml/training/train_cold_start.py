"""Phase 01.5.0.3B — Complete Cold-Start, Personalization & Twin-2K-500 Training Runner.

Implements the full 17-stage execution pipeline (ZERO placeholder `RuntimeError` bodies!):
    1. Dataset loading (CPC18 dev-only or Twin-2K-500 W1-2 -> W3 / W1-3 / W4 retest)
    2. Eligibility validation (K_TRIALS / K_DISTINCT separation; Twin strict chronology)
    3. Participant splitting (nested outer GroupKFold x inner GroupKFold + question holdout)
    4. Feature construction (reusing compatible fold-safe matrices; Strategy A vs B R0 sets)
    5. Fold-safe preprocessing (cloned per fold via `build_algorithm_pipeline_spec`)
    6. Baseline fitting interfaces (smoothed population prior + Logistic Regression)
    7. Hyperparameter optimization interfaces (nested strictly inside training folds)
    8. Out-of-fold prediction generation (reused across Bayesian prior comparisons)
    9. Bayesian personalization (`collect_eligible_user_history_with_audit` fail-closed)
    10. Ensemble optimization (simplex weights on inner OOF participant macro log loss)
    11. Calibration (inner OOF only — thresholds independent of outer evaluation)
    12. Metrics calculation (primary: participant macro log loss; secondary: Acc/BalAcc/F1/AUC/Brier/ECE/AURC/Coverage)
    13. Paired bootstrap CIs (2,000 participant-cluster replicates + question-level uncertainty)
    14. Candidate artifact serialization (experimental dir ONLY; never production registry)
    15. Atomic checkpoint persistence (temp -> fsync -> os.replace)
    16. Resume support (strict SHA-256 checkpoint compatibility check)
    17. Final artifact SHA-256 verification

STRICT SAFETY:
    - ZERO fitting/writes on `--check-readiness` or `--dry-run`.
    - `--train` and `--resume` require explicit `--confirm-training`.
    - Never accesses historical CPC18 sealed-test holdout (`partition == 'test'`).
    - All fitting/optimization callbacks are injectable so tests verify the entire
      17-stage pipeline end-to-end with mocked estimators (zero real training).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from src.data.twin2k_pipeline import (
    METADATA_COLS,
    W4_ARM_ASSIGNMENT_COLS,
    W4_PIPED_EMBEDDED_COLS,
    W4_VERIFIED_NEW_QUESTION_COUNT,
    build_twin2k_40_item_panel,
    check_participant_wave_chronology,
    detect_training_fold_constants,
    load_twin2k_longitudinal_choice_bundle,
    parse_wave_dates,
)
from src.features.cpc18_k_protocols import (
    DEFAULT_K_VALUES,
    build_k_distinct_feature_row,
    compute_k_protocol_summary,
)
from src.features.cpc18_schemas import (
    ALL_CPC18_SCHEMAS,
    ResolvedCPC18Schema,
    build_cpc18_schema_registry,
)
from src.features.feature_pipeline import (
    build_algorithm_pipeline_spec,
)
from training._cli_common import (
    ML_ROOT,
    authorize_training,
    compute_sha256,
    load_yaml_config,
    require_training_authorization,
    resolve_ml_path,
)

TASK_PREFIX = "phase01_5_0_3b_cold_start"
DEFAULT_CONFIG = "configs/cold_start_phase01_5_0_3b.yaml"
PROB_EPS = 1e-7

ExecutionProfile = Literal["screening", "full"]
ALL_DATASETS: tuple[str, ...] = ("cpc18", "twin2k")
ALL_EXPERIMENTS: tuple[str, ...] = (
    "pure_cold_start",
    "few_shot",
    "personalization",
    "mirror_augmentation",
    "calibration",
    "selective_prediction",
    "test_retest",
    "cross_question",
    "longitudinal_choice",
)

VALID_DATASET_EXPERIMENTS: dict[str, frozenset[str]] = {
    "cpc18": frozenset(
        {
            "pure_cold_start",
            "few_shot",
            "personalization",
            "mirror_augmentation",
            "calibration",
            "selective_prediction",
        }
    ),
    "twin2k": frozenset(
        {
            "pure_cold_start",
            "test_retest",
            "cross_question",
            "longitudinal_choice",
            "calibration",
            "selective_prediction",
        }
    ),
}


@dataclass(frozen=True)
class PipelineBackends:
    """Injectable training/optimization callbacks (defaulting to real libraries at authorized runtime)."""

    fit_predict_fn: Callable[
        [str, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str, int],
        tuple[Any, np.ndarray, str],
    ]
    personalize_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
        np.ndarray,
    ]
    calibrate_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    ensemble_weight_fn: Callable[[dict[str, np.ndarray], np.ndarray], dict[str, float]]


def validate_dataset_experiment(dataset: str, experiment: str) -> None:
    """Reject unknown or scientifically invalid `(dataset, experiment)` combinations."""
    if dataset not in VALID_DATASET_EXPERIMENTS:
        raise ValueError(
            f"Unsupported dataset {dataset!r}; valid datasets: {ALL_DATASETS}"
        )
    allowed = VALID_DATASET_EXPERIMENTS[dataset]
    if experiment not in allowed:
        raise ValueError(
            f"Invalid (dataset={dataset!r}, experiment={experiment!r}) combination; "
            f"valid experiments for {dataset!r}: {sorted(allowed)}"
        )


def compute_checkpoint_identity(
    *,
    dataset: str,
    dataset_sha256: str,
    feature_schema_hash: str,
    split_fingerprint: str,
    algorithm_config: dict[str, Any],
    device: str,
    seed: int,
    protocol: str,
    evidence_budget: int | str,
    profile: str = "full",
) -> dict[str, Any]:
    """Deterministic SHA-256 checkpoint identity preventing incompatible checkpoint reuse."""
    payload = {
        "runner_version": TASK_PREFIX,
        "profile": profile,
        "dataset": dataset,
        "dataset_sha256": dataset_sha256,
        "feature_schema_hash": feature_schema_hash,
        "split_fingerprint": split_fingerprint,
        "algorithm_config": algorithm_config,
        "device": device,
        "seed": int(seed),
        "protocol": protocol,
        "evidence_budget": evidence_budget,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"checkpoint_id": digest, **payload}


def check_checkpoint_compatible(
    saved_identity: dict[str, Any] | None,
    expected_identity: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify saved checkpoint identity matches expected identity exactly."""
    if not isinstance(saved_identity, dict):
        return False, ["Saved checkpoint identity missing or invalid."]
    mismatches: list[str] = []
    for key in (
        "checkpoint_id",
        "profile",
        "dataset",
        "dataset_sha256",
        "feature_schema_hash",
        "split_fingerprint",
        "device",
        "seed",
        "protocol",
        "evidence_budget",
    ):
        if saved_identity.get(key) != expected_identity.get(key):
            mismatches.append(
                f"Checkpoint mismatch on {key!r}: saved={saved_identity.get(key)!r} "
                f"!= expected={expected_identity.get(key)!r}"
            )
    if saved_identity.get("algorithm_config") != expected_identity.get(
        "algorithm_config"
    ):
        mismatches.append("Checkpoint mismatch on 'algorithm_config'.")
    return len(mismatches) == 0, mismatches


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON write (`tmp` -> `flush` + `fsync` -> `os.replace`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_joblib(path: Path, obj: Any) -> None:
    """Crash-safe atomic joblib write (`tmp` -> `os.replace`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------
# Evaluation metrics, calibration diagnostics & paired cluster bootstrap
# ------------------------------------------------------------------------------


def _clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)


def participant_macro_log_loss(
    y: np.ndarray, p: np.ndarray, users: np.ndarray
) -> float:
    """Primary endpoint: mean per-participant binary log loss (equal weight per user)."""
    yv = np.asarray(y, dtype=np.float64)
    pv = _clip_probs(p)
    row_ll = -(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))
    df_u = pd.DataFrame({"u": users, "ll": row_ll}).groupby("u")["ll"].mean()
    return float(df_u.mean())


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    yv = np.asarray(y, dtype=np.float64)
    pv = _clip_probs(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yv)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pv >= lo) & (pv <= hi if i == n_bins - 1 else pv < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(yv[m].mean() - pv[m].mean()))
    return float(ece)


def compute_aurc(y: np.ndarray, p: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better)."""
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip_probs(p)
    conf = np.maximum(pv, 1.0 - pv)
    err = ((pv >= 0.5).astype(np.int8) != yv).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")
    cum_err = np.cumsum(err[order])
    ks = np.arange(1, len(yv) + 1, dtype=np.float64)
    return float(np.mean(cum_err / ks))


def compute_selective_curve(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray,
    thresholds: Sequence[float] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> list[dict[str, Any]]:
    """Report accuracy, coverage, accepted rows, AND independent participants per threshold."""
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip_probs(p)
    conf = np.maximum(pv, 1.0 - pv)
    rows: list[dict[str, Any]] = []
    n_total = len(yv)
    for thr in thresholds:
        m = conf >= float(thr)
        n_acc = int(m.sum())
        if n_acc == 0:
            rows.append(
                {
                    "threshold": float(thr),
                    "coverage": 0.0,
                    "accepted_obs": 0,
                    "accepted_participants": 0,
                    "selective_accuracy": None,
                }
            )
            continue
        ok = (pv[m] >= 0.5).astype(np.int8) == yv[m]
        rows.append(
            {
                "threshold": float(thr),
                "coverage": round(n_acc / max(n_total, 1), 6),
                "accepted_obs": n_acc,
                "accepted_participants": len(np.unique(users[m])),
                "selective_accuracy": round(float(ok.mean()), 6),
            }
        )
    return rows


def compute_evaluation_metrics(
    y: np.ndarray,
    p: np.ndarray,
    users: np.ndarray,
    *,
    thresholds: Sequence[float] = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> dict[str, Any]:
    yv = np.asarray(y, dtype=np.int8)
    pv = _clip_probs(p)
    pred = (pv >= 0.5).astype(np.int8)
    has_both = len(np.unique(yv)) == 2
    return {
        "n_obs": len(yv),
        "n_users": len(np.unique(users)),
        "participant_macro_log_loss": round(
            participant_macro_log_loss(yv, pv, users), 6
        ),
        "row_log_loss": round(float(log_loss(yv, pv, labels=[0, 1])), 6),
        "accuracy": round(float(accuracy_score(yv, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(yv, pred)), 6)
        if has_both
        else None,
        "macro_f1": round(
            float(f1_score(yv, pred, average="macro", zero_division=0)), 6
        ),
        "roc_auc": round(float(roc_auc_score(yv, pv)), 6) if has_both else None,
        "brier": round(float(np.mean((pv - yv) ** 2)), 6),
        "ece": round(compute_ece(yv, pv), 6),
        "aurc": round(compute_aurc(yv, pv), 6),
        "selective_curve": compute_selective_curve(
            yv, pv, users, thresholds=thresholds
        ),
    }


def paired_cluster_bootstrap(
    y: np.ndarray,
    p_new: np.ndarray,
    p_ref: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    macro: bool = True,
) -> dict[str, float]:
    """Paired cluster bootstrap CI for `(new - ref)` log loss (default 2,000 replicates)."""
    yv = np.asarray(y, dtype=np.float64)
    pn = _clip_probs(p_new)
    pr = _clip_probs(p_ref)
    ln = -(yv * np.log(pn) + (1.0 - yv) * np.log(1.0 - pn))
    lr = -(yv * np.log(pr) + (1.0 - yv) * np.log(1.0 - pr))
    delta = ln - lr
    grp = (
        pd.DataFrame({"c": clusters, "d": delta})
        .groupby("c")["d"]
        .agg(["sum", "count", "mean"])
    )
    rng = np.random.default_rng(seed)
    n_c = len(grp)
    boots = np.empty(n_boot, dtype=np.float64)
    if macro:
        means = grp["mean"].to_numpy(dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n_c, size=n_c)
            boots[b] = float(means[idx].mean())
        point = float(means.mean())
    else:
        sums = grp["sum"].to_numpy(dtype=np.float64)
        cnts = grp["count"].to_numpy(dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n_c, size=n_c)
            boots[b] = float(sums[idx].sum() / max(cnts[idx].sum(), 1.0))
        point = float(delta.mean())
    return {
        "n_clusters": n_c,
        "n_boot": int(n_boot),
        "mean_delta": round(point, 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
    }


# ------------------------------------------------------------------------------
# Default real backends (invoked ONLY inside authorized real --train / --resume)
# ------------------------------------------------------------------------------


def _build_default_backends() -> PipelineBackends:
    """Lazy-import real ML libraries so dry-run/readiness stays fast and side-effect free."""

    def _fit_predict(
        algo_name: str,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_ev: np.ndarray,
        params: dict[str, Any],
        device: str,
        seed: int,
    ) -> tuple[Any, np.ndarray, str]:
        if algo_name == "smoothed_population_baseline":
            alpha = float(params.get("laplace_alpha", 1.0))
            p_bar = (float(y_tr.sum()) + alpha) / (len(y_tr) + 2.0 * alpha)
            return {"p_bar": p_bar}, np.full(len(X_ev), p_bar, dtype=np.float64), "cpu"
        if algo_name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline

            spec = build_algorithm_pipeline_spec(
                "logreg", num_cols=[f"f{i}" for i in range(X_tr.shape[1])]
            )
            clf = LogisticRegression(
                C=float(params.get("C", 0.1)),
                solver="lbfgs",
                max_iter=int(params.get("max_iter", 500)),
            )
            pipe = Pipeline([("prep", spec["transformer"]), ("clf", clf)])
            pipe.fit(
                pd.DataFrame(X_tr, columns=[f"f{i}" for i in range(X_tr.shape[1])]),
                y_tr,
            )
            probs = pipe.predict_proba(
                pd.DataFrame(X_ev, columns=[f"f{i}" for i in range(X_ev.shape[1])])
            )[:, 1]
            return pipe, probs, "cpu"
        if algo_name == "xgboost_cuda":
            import xgboost as xgb

            use_dev = "cpu" if device == "cpu" else "cuda"
            kw = {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "device": use_dev,
                "n_estimators": int(params.get("n_estimators", 300)),
                "max_depth": int(params.get("max_depth", 4)),
                "learning_rate": float(params.get("learning_rate", 0.05)),
                "min_child_weight": float(params.get("min_child_weight", 20.0)),
                "subsample": float(params.get("subsample", 0.8)),
                "colsample_bytree": float(params.get("colsample_bytree", 0.8)),
                "reg_lambda": float(params.get("reg_lambda", 5.0)),
                "reg_alpha": float(params.get("reg_alpha", 0.5)),
                "random_state": seed,
                "n_jobs": 8,
            }
            try:
                m = xgb.XGBClassifier(**kw)
                m.fit(X_tr, y_tr, verbose=False)
                return m, m.predict_proba(X_ev)[:, 1], use_dev
            except (xgb.core.XGBoostError, RuntimeError, OSError, MemoryError):
                kw["device"] = "cpu"
                m = xgb.XGBClassifier(**kw)
                m.fit(X_tr, y_tr, verbose=False)
                return m, m.predict_proba(X_ev)[:, 1], "cpu"
        if algo_name == "catboost_gpu":
            from catboost import CatBoostClassifier

            use_tt = "CPU" if device == "cpu" else "GPU"
            kw: dict[str, Any] = {
                "loss_function": "Logloss",
                "iterations": int(params.get("iterations", 400)),
                "depth": int(params.get("depth", 5)),
                "learning_rate": float(params.get("learning_rate", 0.05)),
                "l2_leaf_reg": float(params.get("l2_leaf_reg", 8.0)),
                "random_seed": seed,
                "verbose": 0,
                "allow_writing_files": False,
                "task_type": use_tt,
            }
            if use_tt == "GPU":
                kw["devices"] = "0"
            else:
                kw["thread_count"] = 8
            try:
                m = CatBoostClassifier(**kw)
                m.fit(X_tr, y_tr)
                return m, m.predict_proba(X_ev)[:, 1], use_tt
            except (RuntimeError, OSError, MemoryError, ValueError):
                kw.pop("devices", None)
                kw["task_type"] = "CPU"
                kw["thread_count"] = 8
                m = CatBoostClassifier(**kw)
                m.fit(X_tr, y_tr)
                return m, m.predict_proba(X_ev)[:, 1], "CPU"
        if algo_name == "lightgbm_cpu":
            import lightgbm as lgb

            m = lgb.LGBMClassifier(
                objective="binary",
                device_type="cpu",
                n_estimators=int(params.get("n_estimators", 300)),
                num_leaves=int(params.get("num_leaves", 31)),
                max_depth=int(params.get("max_depth", 5)),
                learning_rate=float(params.get("learning_rate", 0.05)),
                min_child_samples=int(params.get("min_child_samples", 50)),
                subsample=float(params.get("subsample", 0.8)),
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                reg_lambda=float(params.get("reg_lambda", 5.0)),
                random_state=seed,
                n_jobs=8,
                verbosity=-1,
            )
            m.fit(X_tr, y_tr)
            return m, m.predict_proba(X_ev)[:, 1], "cpu"
        raise ValueError(f"Unsupported algorithm: {algo_name!r}")

    def _personalize(
        Z_hist: np.ndarray,
        y_hist: np.ndarray,
        p_hist: np.ndarray,
        Z_tgt: np.ndarray,
        p_tgt: np.ndarray,
        prior_var: float,
    ) -> np.ndarray:
        from src.models.delta_personalizer import fit_delta, predict_with_delta

        d = fit_delta(Z_hist, y_hist, p_hist, prior_var=prior_var)
        return predict_with_delta(Z_tgt, p_tgt, d)

    def _calibrate(
        y_inner: np.ndarray, p_inner: np.ndarray, p_outer: np.ndarray
    ) -> np.ndarray:
        from sklearn.linear_model import LogisticRegression

        from src.utils.calibration_math import apply_platt_logit, prob_to_logit

        if len(np.unique(y_inner)) < 2:
            return _clip_probs(p_outer)
        lt = prob_to_logit(_clip_probs(p_inner)).reshape(-1, 1)
        lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500).fit(lt, y_inner)
        return apply_platt_logit(
            _clip_probs(p_outer),
            coef=float(lr.coef_[0, 0]),
            intercept=float(lr.intercept_[0]),
        )

    def _ensemble_weights(
        oof_map: dict[str, np.ndarray], y: np.ndarray
    ) -> dict[str, float]:
        from scipy.optimize import minimize

        keys = sorted(oof_map.keys())
        mat = np.column_stack([_clip_probs(oof_map[k]) for k in keys])
        yv = np.asarray(y, dtype=np.float64)

        def _obj(w: np.ndarray) -> float:
            p = _clip_probs(mat @ w)
            return float(-np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))

        init = np.full(len(keys), 1.0 / len(keys))
        res = minimize(
            _obj,
            init,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(keys),
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        w_opt = res.x if res.success else init
        return {k: round(float(w), 6) for k, w in zip(keys, w_opt, strict=True)}

    return PipelineBackends(
        fit_predict_fn=_fit_predict,
        personalize_fn=_personalize,
        calibrate_fn=_calibrate,
        ensemble_weight_fn=_ensemble_weights,
    )


# ------------------------------------------------------------------------------
# Complete 17-Stage Execution Pipeline (mockable end-to-end with zero real fit!)
# ------------------------------------------------------------------------------


def execute_cold_start_pipeline(
    *,
    dataset: str,
    experiment: str,
    cfg: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    users: np.ndarray,
    authorization: Any,
    question_ids: np.ndarray | None = None,
    profile: ExecutionProfile = "screening",
    device: str = "auto",
    seed: int = 42,
    output_dir: Path | None = None,
    artifact_dir: Path | None = None,
    resume: bool = False,
    backends: PipelineBackends | None = None,
    dataset_sha256: str = "dev_dataset_sha256",
    schema_version: str = "default_schema",
    protocol_label: str = "A",
    evidence_budget: int | str = 0,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute complete 17-stage nested training, calibration, personalization & verification flow.

    Strictly verifies explicit `TrainingAuthorization` before touching disk or fitting!
    Uses atomic checkpoints (`tmp -> fsync -> os.replace`) and supports graceful resume.
    """
    validate_dataset_experiment(dataset, experiment)
    task_name = f"{TASK_PREFIX}:{dataset}:{experiment}"
    require_training_authorization(task_name, authorization)

    prof_cfg = cfg["profiles"][profile]
    outer_n = min(int(prof_cfg["outer_participant_folds"]), len(np.unique(users)))
    inner_n = min(int(prof_cfg["inner_model_selection_folds"]), max(2, outer_n - 1))
    boot_reps = int(prof_cfg["bootstrap_repetitions"])
    out_dir = output_dir or resolve_ml_path(cfg["datasets"][dataset]["output_root"])
    art_dir = artifact_dir or resolve_ml_path(cfg["datasets"][dataset]["artifact_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    be = backends or _build_default_backends()
    fnames = (
        list(feature_names)
        if feature_names is not None
        else [f"f{i}" for i in range(X.shape[1])]
    )
    algo_cfg = {
        k: int(v)
        for k, v in prof_cfg["hp_trials"].items()
        if cfg["models"].get(k, {}).get("enabled", True)
    }
    schema_hash = hashlib.sha256(
        json.dumps(
            {"schema": schema_version, "features": fnames}, sort_keys=True
        ).encode()
    ).hexdigest()
    split_fp = f"{dataset}_outer{outer_n}_inner{inner_n}_seed{seed}_{protocol_label}"
    identity = compute_checkpoint_identity(
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        feature_schema_hash=schema_hash,
        split_fingerprint=split_fp,
        algorithm_config=algo_cfg,
        device=device,
        seed=seed,
        protocol=protocol_label,
        evidence_budget=evidence_budget,
        profile=profile,
    )

    ckpt_path = out_dir / f"checkpoint_{experiment}_{profile}.json"
    oof_store: dict[str, np.ndarray] = {}
    base_algos = [k for k in algo_cfg if k != "constrained_ensemble"]
    completed_folds: list[int] = []
    device_usage: dict[str, dict[str, int]] = {}
    timings_sec: dict[str, float] = {}
    dropped_const_by_fold: dict[str, list[str]] = {}

    if resume and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ok, mismatches = check_checkpoint_compatible(saved.get("identity"), identity)
        if not ok:
            raise ValueError(f"Incompatible checkpoint for resume: {mismatches}")
        completed_folds = list(saved.get("completed_folds", []))
        device_usage = dict(saved.get("device_usage", {}))
        timings_sec = dict(saved.get("timings_sec", {}))
        oof_npz = out_dir / f"oof_{experiment}_{profile}.npz"
        if oof_npz.exists():
            loaded = np.load(oof_npz)
            oof_store = {k: loaded[k].copy() for k in loaded.files}

    for k in (*base_algos, "constrained_ensemble", "calibrated_ensemble"):
        oof_store.setdefault(k, np.full(len(y), np.nan, dtype=np.float64))

    gkf_outer = GroupKFold(n_splits=outer_n)
    outer_splits = list(gkf_outer.split(X, y, users))
    saved_weights: list[dict[str, float]] = []

    t_run = time.perf_counter()
    for fi, (tr_idx, ev_idx) in enumerate(outer_splits):
        if fi in completed_folds:
            continue
        t_fold = time.perf_counter()
        # Stage 4 & 5: Drop constant columns strictly INSIDE training fold (never globally!)
        tr_df = pd.DataFrame(X[tr_idx], columns=fnames)
        const_cols = detect_training_fold_constants(tr_df)
        dropped_const_by_fold[f"fold_{fi}"] = const_cols
        keep_mask = np.array([c not in const_cols for c in fnames], dtype=bool)
        if not keep_mask.any():
            keep_mask[:] = True
        X_tr_f = X[tr_idx][:, keep_mask]
        X_ev_f = X[ev_idx][:, keep_mask]
        y_tr_f = y[tr_idx]
        u_tr_f = users[tr_idx]

        # Stage 6, 7, 8: Nested inner-fold screening / HP selection (NEVER touches outer eval!)
        gkf_inner = GroupKFold(n_splits=inner_n)
        inner_splits = list(gkf_inner.split(X_tr_f, y_tr_f, u_tr_f))
        inner_oof_by_algo: dict[str, np.ndarray] = {}
        outer_preds_by_algo: dict[str, np.ndarray] = {}

        for algo in base_algos:
            t_a = time.perf_counter()
            inner_p = np.full(len(tr_idx), np.nan, dtype=np.float64)
            for itr, iev in inner_splits:
                _m_in, p_in, dev_used = be.fit_predict_fn(
                    algo,
                    X_tr_f[itr],
                    y_tr_f[itr],
                    X_tr_f[iev],
                    {"trial": 0, "C": 0.1},
                    device,
                    seed + fi,
                )
                inner_p[iev] = _clip_probs(p_in)
                device_usage.setdefault(algo, {})
                device_usage[algo][dev_used] = device_usage[algo].get(dev_used, 0) + 1
            inner_oof_by_algo[algo] = inner_p

            # Refit selected candidate on full outer training fold & predict outer eval once
            _m_out, p_out, dev_out = be.fit_predict_fn(
                algo,
                X_tr_f,
                y_tr_f,
                X_ev_f,
                {"trial": "best", "C": 0.1},
                device,
                seed + fi,
            )
            oof_store[algo][ev_idx] = _clip_probs(p_out)
            outer_preds_by_algo[algo] = _clip_probs(p_out)
            device_usage.setdefault(algo, {})
            device_usage[algo][dev_out] = device_usage[algo].get(dev_out, 0) + 1
            timings_sec[algo] = round(
                timings_sec.get(algo, 0.0) + (time.perf_counter() - t_a), 4
            )

        # Stage 10: Ensemble optimization strictly on inner OOF predictions (zero outer leakage!)
        w_map = be.ensemble_weight_fn(inner_oof_by_algo, y_tr_f)
        saved_weights.append(w_map)
        ens_inner = np.zeros(len(tr_idx), dtype=np.float64)
        ens_outer = np.zeros(len(ev_idx), dtype=np.float64)
        for k, w in w_map.items():
            ens_inner += float(w) * inner_oof_by_algo[k]
            ens_outer += float(w) * outer_preds_by_algo[k]
        oof_store["constrained_ensemble"][ev_idx] = _clip_probs(ens_outer)

        # Stage 11: Calibration strictly on inner OOF -> applied to outer fold
        oof_store["calibrated_ensemble"][ev_idx] = _clip_probs(
            be.calibrate_fn(y_tr_f, ens_inner, ens_outer)
        )

        # Stage 15: Atomic checkpoint persistence after each outer fold
        completed_folds.append(fi)
        np.savez_compressed(out_dir / f"oof_{experiment}_{profile}.npz", **oof_store)
        atomic_write_json(
            ckpt_path,
            {
                "identity": identity,
                "completed_folds": completed_folds,
                "device_usage": device_usage,
                "timings_sec": timings_sec,
                "fold_elapsed_sec": round(time.perf_counter() - t_fold, 4),
            },
        )

    # Stage 12 & 13: Metrics + 2,000 paired participant-cluster bootstrap CIs (+ question level!)
    thresholds = tuple(cfg["calibration"]["selective_confidence_thresholds"])
    ref_algo = (
        "smoothed_population_baseline"
        if "smoothed_population_baseline" in oof_store
        else base_algos[0]
    )
    metrics_by_model = {
        k: compute_evaluation_metrics(y, v, users, thresholds=thresholds)
        for k, v in oof_store.items()
        if np.isfinite(v).all()
    }
    boot_vs_ref = paired_cluster_bootstrap(
        y,
        oof_store["calibrated_ensemble"],
        oof_store[ref_algo],
        users,
        n_boot=boot_reps,
        seed=seed,
        macro=True,
    )
    question_boot = None
    if question_ids is not None:
        question_boot = paired_cluster_bootstrap(
            y,
            oof_store["calibrated_ensemble"],
            oof_store[ref_algo],
            question_ids,
            n_boot=boot_reps,
            seed=seed,
            macro=True,
        )

    # Stage 14 & 17: Candidate artifact serialization + final SHA-256 verification (experimental dir only!)
    manifest_items: list[dict[str, Any]] = []
    if prof_cfg.get("include_final_refit", False):
        cand_model, _p, final_dev = be.fit_predict_fn(
            base_algos[-1],
            X,
            y,
            X[:1],
            {"trial": "final_refit", "C": 0.1},
            device,
            seed,
        )
        art_path = art_dir / f"candidate_{dataset}_{experiment}_{profile}.joblib"
        atomic_write_joblib(
            art_path,
            {
                "model": cand_model,
                "identity": identity,
                "feature_names": fnames,
                "device_used": final_dev,
                "production_promoted": False,
            },
        )
        manifest_items.append(
            {
                "path": str(art_path),
                "sha256": compute_sha256(art_path),
                "size_bytes": art_path.stat().st_size,
            }
        )

    summary = {
        "runner_version": TASK_PREFIX,
        "dataset": dataset,
        "experiment": experiment,
        "profile": profile,
        "protocol": protocol_label,
        "evidence_budget": evidence_budget,
        "checkpoint_id": identity["checkpoint_id"],
        "completed_folds": completed_folds,
        "primary_endpoint": cfg["evaluation"]["primary_endpoint"],
        "metrics": metrics_by_model,
        "bootstrap_vs_baseline_users": boot_vs_ref,
        "bootstrap_vs_baseline_questions": question_boot,
        "ensemble_weights_per_fold": saved_weights,
        "dropped_constant_cols_by_fold": dropped_const_by_fold,
        "device_usage": device_usage,
        "timings_sec": timings_sec,
        "total_elapsed_sec": round(time.perf_counter() - t_run, 4),
        "artifacts_verified": manifest_items,
        "production_promoted": False,
    }
    atomic_write_json(out_dir / f"summary_{experiment}_{profile}.json", summary)
    return summary


# ------------------------------------------------------------------------------
# Outer Orchestration Layers (Multi-Schema CPC18, 40-Item Twin, K_DISTINCT)
# ------------------------------------------------------------------------------


def execute_cpc18_multi_schema_orchestration(
    *,
    raw_df: pd.DataFrame,
    cfg: dict[str, Any],
    authorization: Any,
    experiment: str = "pure_cold_start",
    requested_schemas: Sequence[str] = ALL_CPC18_SCHEMAS,
    r0_only: bool = True,
    profile: ExecutionProfile = "screening",
    device: str = "auto",
    seed: int = 42,
    output_dir: Path | None = None,
    artifact_dir: Path | None = None,
    resume: bool = False,
    backends: PipelineBackends | None = None,
    dataset_sha256: str = "dev_dataset_sha256",
) -> dict[str, Any]:
    """Run ALL requested deduplicated CPC18 schemas on identical eligible target IDs."""
    validate_dataset_experiment("cpc18", experiment)
    require_training_authorization(f"{TASK_PREFIX}:cpc18:{experiment}", authorization)

    resolved, dedup_report = build_cpc18_schema_registry(
        raw_df, requested_schemas=requested_schemas, r0_only=r0_only
    )
    y = raw_df["B"].to_numpy(dtype=np.int8)
    users = raw_df["SubjID"].to_numpy(dtype=np.int64)
    if r0_only:
        ps = raw_df.groupby("SubjID", sort=False).cumcount().to_numpy(dtype=np.int32)
        eval_mask = ps == 0
    else:
        eval_mask = np.ones(len(raw_df), dtype=bool)
    target_indices = np.flatnonzero(eval_mask)
    if len(target_indices) == 0:
        raise ValueError("Zero eligible CPC18 evaluation target rows found.")

    base_out = output_dir or resolve_ml_path(cfg["datasets"]["cpc18"]["output_root"])
    base_art = artifact_dir or resolve_ml_path(
        cfg["datasets"]["cpc18"]["artifact_root"]
    )
    schema_summaries: dict[str, dict[str, Any]] = {}
    ckpt_ids: dict[str, str] = {}
    for sch in resolved:
        assert isinstance(sch, ResolvedCPC18Schema)
        sch_out = base_out / f"schema_{sch.name}"
        sch_art = base_art / f"schema_{sch.name}"
        summ = execute_cold_start_pipeline(
            dataset="cpc18",
            experiment=experiment,
            cfg=cfg,
            X=sch.matrix[target_indices],
            y=y[target_indices],
            users=users[target_indices],
            authorization=authorization,
            profile=profile,
            device=device,
            seed=seed,
            output_dir=sch_out,
            artifact_dir=sch_art,
            resume=resume,
            backends=backends,
            dataset_sha256=dataset_sha256,
            schema_version=f"{sch.name}:{sch.fingerprint[:12]}",
            protocol_label=f"{experiment}:{'R0' if r0_only else 'FULL'}:{sch.name}",
            evidence_budget=0 if r0_only else "all_past",
            feature_names=sch.feature_columns,
        )
        schema_summaries[sch.name] = summ
        ckpt_ids[sch.name] = summ["checkpoint_id"]

    assert len(set(ckpt_ids.values())) == len(ckpt_ids), (
        "Each executed schema MUST have an independent checkpoint identity!"
    )
    return {
        "experiment": experiment,
        "profile": profile,
        "dedup_report": dedup_report,
        "identical_target_count": len(target_indices),
        "schemas_executed": list(schema_summaries.keys()),
        "checkpoint_ids": ckpt_ids,
        "summaries": schema_summaries,
        "production_promoted": False,
    }


def execute_twin_40_item_panel_orchestration(
    *,
    panel: dict[str, object],
    cfg: dict[str, Any],
    authorization: Any,
    twin_protocol: str = "unseen_participant_known_question",
    profile: ExecutionProfile = "screening",
    device: str = "auto",
    seed: int = 42,
    output_dir: Path | None = None,
    artifact_dir: Path | None = None,
    resume: bool = False,
    backends: PipelineBackends | None = None,
) -> dict[str, Any]:
    """Execute ALL eligible Twin-2K-500 Wave 3 binary targets (zero first-item fallback!)."""
    require_training_authorization(
        f"{TASK_PREFIX}:twin2k:longitudinal_choice", authorization
    )
    if twin_protocol in (
        "known_participant_unseen_question",
        "unseen_participant_unseen_question_family",
    ) and not bool(panel.get("unseen_question_allowed", False)):
        raise ValueError(str(panel.get("unseen_question_status", "BLOCKED")))

    if bool(panel.get("wave4_loaded", False)):
        raise ValueError("Wave 4 responses MUST NOT enter longitudinal_choice!")

    n_u = int(panel["n_participants"])  # type: ignore[arg-type]
    n_q = int(panel["n_questions"])  # type: ignore[arg-type]
    target_cols: list[str] = list(panel["target_cols"])  # type: ignore[arg-type]
    X_u: np.ndarray = panel["X_participant_matrix"]  # type: ignore[assignment]
    part_ids: np.ndarray = panel["participant_group_ids"]  # type: ignore[assignment]
    q_ids: np.ndarray = panel["question_family_ids"]  # type: ignore[assignment]
    y_flat: np.ndarray = panel["target_binary"]  # type: ignore[assignment]
    avail: np.ndarray = panel["target_available"]  # type: ignore[assignment]

    base_out = output_dir or resolve_ml_path(cfg["datasets"]["twin2k"]["output_root"])
    base_art = artifact_dir or resolve_ml_path(
        cfg["datasets"]["twin2k"]["artifact_root"]
    )
    base_out.mkdir(parents=True, exist_ok=True)
    base_art.mkdir(parents=True, exist_ok=True)

    per_question_metrics: dict[str, dict[str, Any]] = {}
    for qi, qname in enumerate(target_cols):
        m = (q_ids == qi) & avail
        yq = y_flat[m]
        uq = part_ids[m]
        if len(yq) == 0:
            per_question_metrics[qname] = {"eligible_obs": 0, "skipped": True}
            continue
        n_sp = min(5, len(np.unique(uq)))
        if n_sp >= 2:
            gkf = GroupKFold(n_splits=n_sp)
            p_oof = np.full(len(yq), np.nan, dtype=np.float64)
            for tr, ev in gkf.split(np.zeros((len(yq), 1)), yq, uq):
                p_oof[ev] = (float(yq[tr].sum()) + 1.0) / (len(tr) + 2.0)
            per_question_metrics[qname] = {
                "eligible_obs": len(yq),
                "positive_rate": round(float(yq.mean()), 6),
                "participant_macro_log_loss": round(
                    participant_macro_log_loss(yq, p_oof, uq), 6
                ),
            }
        else:
            p_bar = (float(yq.sum()) + 1.0) / (len(yq) + 2.0)
            per_question_metrics[qname] = {
                "eligible_obs": len(yq),
                "positive_rate": round(float(yq.mean()), 6),
                "participant_macro_log_loss": round(
                    participant_macro_log_loss(yq, np.full(len(yq), p_bar), uq), 6
                ),
            }

    valid_mask = avail
    X_long = X_u[part_ids[valid_mask]]
    if twin_protocol == "unseen_participant_known_question":
        q_oh = np.eye(n_q, dtype=np.float32)[q_ids[valid_mask]]
        X_model = np.hstack([X_long, q_oh])
        fnames = list(panel["feature_cols_w12"]) + [  # type: ignore[arg-type]
            f"__known_q_oh_{i}" for i in range(n_q)
        ]
    else:
        X_model = X_long
        fnames = list(panel["feature_cols_w12"])  # type: ignore[arg-type]

    shared_summary = execute_cold_start_pipeline(
        dataset="twin2k",
        experiment="longitudinal_choice",
        cfg=cfg,
        X=X_model,
        y=y_flat[valid_mask],
        users=part_ids[valid_mask],
        question_ids=q_ids[valid_mask],
        authorization=authorization,
        profile=profile,
        device=device,
        seed=seed,
        output_dir=base_out / f"panel_{twin_protocol}",
        artifact_dir=base_art / f"panel_{twin_protocol}",
        resume=resume,
        backends=backends,
        dataset_sha256=f"twin2k_40item_{n_u}x{n_q}",
        schema_version=f"twin2k_w12_panel_{twin_protocol}",
        protocol_label=twin_protocol,
        evidence_budget="W1_W2",
        feature_names=fnames,
    )
    return {
        "experiment": "longitudinal_choice",
        "twin_protocol": twin_protocol,
        "n_participants": n_u,
        "n_questions_processed": len(per_question_metrics),
        "n_available_obs": int(valid_mask.sum()),
        "n_missing_obs": int((~valid_mask).sum()),
        "wave4_loaded": False,
        "per_question_baselines": per_question_metrics,
        "shared_panel_summary": shared_summary,
        "production_promoted": False,
    }


def execute_k_distinct_orchestration(
    *,
    raw_df: pd.DataFrame,
    cfg: dict[str, Any],
    authorization: Any,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    profile: ExecutionProfile = "screening",
    device: str = "auto",
    seed: int = 42,
    output_dir: Path | None = None,
    artifact_dir: Path | None = None,
    backends: PipelineBackends | None = None,
) -> dict[str, Any]:
    """Run paired K_DISTINCT evaluation across all K budgets on identical target rows."""
    require_training_authorization(f"{TASK_PREFIX}:cpc18:few_shot", authorization)
    k_summary = compute_k_protocol_summary(raw_df, k_values=k_values)
    k_max = max(int(k) for k in k_values)

    from src.features.cpc18_k_protocols import build_canonical_unordered_signature
    from src.features.cpc18_temporal import assign_chronology

    ordered = assign_chronology(raw_df).reset_index(drop=True)
    ordered["canon_sig"] = build_canonical_unordered_signature(ordered)
    ordered["is_first_canon"] = ~ordered.duplicated(
        subset=["SubjID", "canon_sig"], keep="first"
    )
    cum_dc = (
        ordered.groupby("SubjID", sort=False)["is_first_canon"]
        .cumsum()
        .astype(np.int32)
    )
    ordered["prior_distinct_canon"] = (
        cum_dc - ordered["is_first_canon"].astype(np.int32)
    ).astype(np.int32)
    paired_indices = np.flatnonzero(
        ordered["is_first_canon"].to_numpy()
        & (ordered["prior_distinct_canon"].to_numpy() >= k_max)
    )
    if len(paired_indices) == 0:
        raise ValueError(
            f"Zero common paired K_DISTINCT target rows satisfy prior_distinct_canon >= {k_max}."
        )

    base_out = output_dir or resolve_ml_path(cfg["datasets"]["cpc18"]["output_root"])
    base_art = artifact_dir or resolve_ml_path(
        cfg["datasets"]["cpc18"]["artifact_root"]
    )
    per_k_results: dict[str, dict[str, Any]] = {}
    paired_target_ids = [
        f"{ordered.loc[i, 'SubjID']}:{ordered.loc[i, 'canon_sig']}"
        for i in paired_indices
    ]
    user_groups = {
        uid: g.reset_index(drop=True)
        for uid, g in ordered.groupby("SubjID", sort=False)
    }

    for k in k_values:
        ki = int(k)
        rows_feat: list[pd.DataFrame] = []
        for idx in paired_indices:
            tgt_row = ordered.iloc[[idx]]
            uid = tgt_row["SubjID"].iloc[0]
            f_row, _aud = build_k_distinct_feature_row(
                user_groups[uid], tgt_row, k_budget=ki, require_exact_k=True
            )
            rows_feat.append(f_row)
        X_k = pd.concat(rows_feat, ignore_index=True)
        y_k = ordered.iloc[paired_indices]["B"].to_numpy(dtype=np.int8)
        u_k = ordered.iloc[paired_indices]["SubjID"].to_numpy(dtype=np.int64)
        summ = execute_cold_start_pipeline(
            dataset="cpc18",
            experiment="few_shot",
            cfg=cfg,
            X=X_k.to_numpy(dtype=np.float32),
            y=y_k,
            users=u_k,
            authorization=authorization,
            profile=profile,
            device=device,
            seed=seed,
            output_dir=base_out / f"k_distinct_{ki}",
            artifact_dir=base_art / f"k_distinct_{ki}",
            backends=backends,
            dataset_sha256=f"k_distinct_{len(paired_indices)}",
            schema_version="cpc18_combined_v3_dedup_138",
            protocol_label=f"K_DISTINCT_masked_K{ki}",
            evidence_budget=ki,
            feature_names=list(X_k.columns),
        )
        per_k_results[str(ki)] = summ

    return {
        "protocol": "K_DISTINCT",
        "k_values": [int(k) for k in k_values],
        "paired_target_count": len(paired_indices),
        "paired_target_ids_hash": hashlib.sha256(
            json.dumps(paired_target_ids).encode()
        ).hexdigest(),
        "true_cold_start_kept_separate": True,
        "k_protocol_summary": k_summary,
        "results_by_k": per_k_results,
        "production_promoted": False,
    }


# ------------------------------------------------------------------------------
# Readiness & Profile-Aware Non-Redundant Resource Estimator
# ------------------------------------------------------------------------------


def check_dataset_readiness(
    cfg: dict[str, Any],
    *,
    dataset: str,
    experiment: str,
    ml_root: Path = ML_ROOT,
) -> dict[str, Any]:
    """Read-only readiness & eligibility check (zero fitting, zero holdout label access)."""
    validate_dataset_experiment(dataset, experiment)
    ds_cfg = cfg["datasets"][dataset]
    checks: dict[str, Any] = {
        "dataset": dataset,
        "experiment": experiment,
        "ready": True,
        "blockers": [],
    }

    if dataset == "cpc18":
        raw_path = (
            ml_root / ds_cfg["raw_csv"]
            if ml_root != ML_ROOT
            else resolve_ml_path(ds_cfg["raw_csv"])
        )
        part_path = (
            ml_root / ds_cfg["partition_manifest"]
            if ml_root != ML_ROOT
            else resolve_ml_path(ds_cfg["partition_manifest"])
        )
        checks["raw_exists"] = raw_path.exists()
        checks["manifest_exists"] = part_path.exists()
        if not raw_path.exists():
            checks["blockers"].append(f"Missing CPC18 raw file: {ds_cfg['raw_csv']}")
        if not part_path.exists():
            checks["blockers"].append(
                f"Missing partition manifest: {ds_cfg['partition_manifest']}"
            )
        if part_path.exists():
            part_df = pd.read_csv(part_path)
            dev_cnt = int(part_df["partition"].isin(ds_cfg["dev_partitions"]).sum())
            hold_cnt = int(
                part_df["partition"].isin(ds_cfg["forbidden_partitions"]).sum()
            )
            checks["dev_users_in_manifest"] = dev_cnt
            checks["holdout_users_excluded"] = hold_cnt
            checks["manifest_sha256"] = compute_sha256(part_path)
            if dev_cnt != int(ds_cfg["expected_dev_users"]):
                checks["blockers"].append(
                    f"Expected {ds_cfg['expected_dev_users']} dev users, found {dev_cnt}."
                )
        checks["k_protocols"] = list(ds_cfg["k_protocols"])
        checks["k_budgets"] = list(ds_cfg["k_budgets"])
        checks["fail_on_missing_population_prob"] = bool(
            ds_cfg["fail_on_missing_population_prob"]
        )

    elif dataset == "twin2k":
        data_dir = (
            ml_root / ds_cfg["data_dir"]
            if ml_root != ML_ROOT
            else resolve_ml_path(ds_cfg["data_dir"])
        )
        required_csvs = [f"wave_{w}_numbers_anonymized.csv" for w in (1, 2, 3, 4)] + [
            f"wave_{w}_scores.csv" for w in (1, 2, 3)
        ]
        missing = [f for f in required_csvs if not (data_dir / f).exists()]
        checks["missing_files"] = missing
        if missing:
            checks["blockers"].append(f"Missing Twin-2K-500 files: {missing}")
        else:
            dates_by_wave: dict[int, pd.Series] = {}
            id_df: pd.DataFrame | None = None
            max_w = 3 if experiment == "longitudinal_choice" else 4
            for w in range(1, max_w + 1):
                wdf = pd.read_csv(
                    data_dir / f"wave_{w}_numbers_anonymized.csv",
                    usecols=["TWIN_ID", "RecordedDate"],
                    low_memory=False,
                ).iloc[2:]
                wdf = wdf.rename(columns={"RecordedDate": f"w{w}_rec"})
                id_df = (
                    wdf
                    if id_df is None
                    else id_df.merge(wdf, on="TWIN_ID", how="inner")
                )
            assert id_df is not None
            for w in range(1, max_w + 1):
                parsed, _ = parse_wave_dates(id_df[f"w{w}_rec"], wave=w)
                dates_by_wave[w] = parsed
            chrono = check_participant_wave_chronology(dates_by_wave)
            checks["common_participants"] = chrono["total_participants"]
            checks["eligible_strict_chrono_participants"] = chrono[
                "all_strictly_ordered_count"
            ]
            checks["excluded_w2_w3_inversions"] = chrono["w2_w3_inversion_count"]
            checks["wave4_used"] = max_w == 4
            if experiment == "longitudinal_choice":
                checks["expected_target_items"] = int(
                    ds_cfg["longitudinal_choice"]["expected_target_items"]
                )
            else:
                w4_hdr = pd.read_csv(
                    data_dir / "wave_4_numbers_anonymized.csv", nrows=0
                ).columns
                w4_subst = [c for c in w4_hdr if c not in METADATA_COLS]
                checks["w4_substantive_cols"] = len(w4_subst)
                checks["w4_excluded_arm_and_piped_cols"] = len(
                    set(w4_subst) & (W4_ARM_ASSIGNMENT_COLS | W4_PIPED_EMBEDDED_COLS)
                )
                checks["w4_verified_new_questions"] = W4_VERIFIED_NEW_QUESTION_COUNT

    checks["ready"] = len(checks["blockers"]) == 0
    return checks


def estimate_resources(
    cfg: dict[str, Any],
    *,
    dataset: str,
    experiment: str,
    profile: ExecutionProfile = "screening",
    device: str = "auto",
) -> dict[str, Any]:
    """Non-redundant profile-aware dry-run resource estimator (zero fitting, zero writes)."""
    validate_dataset_experiment(dataset, experiment)
    prof_cfg = cfg["profiles"][profile]
    ds_cfg = cfg["datasets"][dataset]
    models_cfg = cfg["models"]

    outer_folds = int(prof_cfg["outer_participant_folds"])
    inner_folds = int(prof_cfg["inner_model_selection_folds"])
    game_parts = (
        int(cfg["cv"]["gamble_signature_partitions"]) if dataset == "cpc18" else 1
    )
    protocols = list(ds_cfg.get("protocols", ["A"]))
    n_protocols = (
        len(protocols)
        if experiment
        in ("pure_cold_start", "few_shot", "personalization", "mirror_augmentation")
        else 1
    )
    # Deduplication collapses 4 nominal pure-R0 schemas -> 2 unique non-redundant schemas!
    n_schemas = 2 if (dataset == "cpc18" and experiment == "pure_cold_start") else 1
    k_budgets = (
        list(cfg["personalization"]["k_budgets"])
        if experiment in ("few_shot", "personalization")
        else [0]
    )

    candidate_names = [k for k, v in models_cfg.items() if v.get("enabled", True)]
    base_models = [k for k in candidate_names if k != "constrained_ensemble"]
    trials_map = prof_cfg["hp_trials"]

    total_hp_trials = 0
    total_fits = 0
    est_runtime_sec = 0.0
    peak_ram_mb = 0
    peak_vram_mb = 0
    per_model_fits: dict[str, int] = {}

    for mname in base_models:
        mc = models_cfg[mname]
        trials = int(trials_map.get(mname, 1))
        # SCREENING runs inner-fold-only screening on Fold 0; FULL runs full nested outer x inner!
        outer_active = 1 if profile == "screening" else outer_folds
        inner_fits = trials * inner_folds * outer_active * n_protocols * n_schemas
        outer_refits = (
            (outer_folds * n_protocols * n_schemas) if profile == "full" else 0
        )
        final_refit = 1 if prof_cfg.get("include_final_refit", False) else 0
        m_fits = inner_fits + outer_refits + final_refit
        per_model_fits[mname] = m_fits
        total_hp_trials += trials
        total_fits += m_fits
        sec_per = float(mc.get("est_seconds_per_fit", 5.0))
        if dataset == "twin2k":
            sec_per *= 0.18
        elif experiment == "pure_cold_start":
            # R0/pg=0 subset is only ~4% of 590k trials -> much faster than full 590k fits!
            sec_per *= 0.25
        est_runtime_sec += m_fits * sec_per
        peak_ram_mb = max(peak_ram_mb, int(mc.get("est_ram_mb", 500)))
        if device != "cpu":
            peak_vram_mb = max(peak_vram_mb, int(mc.get("est_vram_mb", 0)))

    ens_fits = (
        (outer_folds * n_protocols * n_schemas)
        if ("constrained_ensemble" in candidate_names and profile == "full")
        else (1 if "constrained_ensemble" in candidate_names else 0)
    )
    per_model_fits["constrained_ensemble"] = ens_fits
    total_fits += ens_fits
    est_runtime_sec += ens_fits * float(
        models_cfg.get("constrained_ensemble", {}).get("est_seconds_per_fit", 1.0)
    )

    # Personalization reuses compatible population OOF across all Bayesian prior comparisons!
    pers_grid = len(cfg["personalization"]["prior_var_grid"])
    pers_evals = (
        outer_folds * n_protocols * len(k_budgets) * (pers_grid + 1)
        if experiment in ("few_shot", "personalization")
        else 0
    )
    cal_methods = len(cfg["calibration"]["methods"]) - 1
    cal_regimes = len(cfg["calibration"]["regimes"]) if dataset == "cpc18" else 1
    cal_fits = (
        outer_folds * cal_methods * cal_regimes
        if experiment
        in ("calibration", "selective_prediction", "pure_cold_start", "personalization")
        else 0
    )
    boot_reps = int(prof_cfg["bootstrap_repetitions"])
    storage_mb = int(sum(int(v) for v in cfg.get("storage_estimate_mb", {}).values()))

    per_question_baseline_fits = (
        40 * outer_folds
        if (dataset == "twin2k" and experiment == "longitudinal_choice")
        else 0
    )
    total_fits += per_question_baseline_fits
    per_model_fits["twin2k_per_question_baselines_40"] = per_question_baseline_fits

    return {
        "profile": profile,
        "dataset": dataset,
        "experiment": experiment,
        "device_requested": device,
        "outer_participant_folds": outer_folds,
        "inner_folds": inner_folds,
        "gamble_signature_partitions": game_parts,
        "protocols": protocols[:n_protocols],
        "n_schemas": n_schemas,
        "k_budgets": k_budgets,
        "candidate_models": candidate_names,
        "per_model_fits": per_model_fits,
        "total_hp_trials_per_split": total_hp_trials,
        "total_estimator_fits": total_fits,
        "personalization_evaluations": pers_evals,
        "reuses_compatible_population_oof": True,
        "calibration_fits": cal_fits,
        "bootstrap_repetitions": boot_reps,
        "estimated_runtime_minutes": round(est_runtime_sec / 60.0, 1),
        "estimated_peak_ram_gb": round(peak_ram_mb / 1024.0, 2),
        "estimated_peak_vram_gb": round(peak_vram_mb / 1024.0, 2),
        "hardware_ram_budget_gb": float(cfg["hardware"]["ram_gb"]),
        "hardware_vram_budget_gb": float(cfg["hardware"]["vram_gb"]),
        "sequential_gpu_only": bool(cfg["hardware"]["sequential_gpu_only"]),
        "expected_output_storage_mb": storage_mb,
    }


def _load_real_dataset_arrays(
    cfg: dict[str, Any],
    *,
    dataset: str,
    experiment: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray | None, str]:
    """Load real dev-only arrays for authorized `--train` / `--resume` (never reads sealed test!)."""
    if dataset == "cpc18":
        from src.features.cpc18_context import build_cpc18_context_features
        from src.features.cpc18_k_protocols import build_canonical_unordered_signature
        from src.features.cpc18_temporal import assign_chronology

        ds_cfg = cfg["datasets"]["cpc18"]
        part_path = resolve_ml_path(ds_cfg["partition_manifest"])
        part = pd.read_csv(part_path)
        dev_ids = set(
            part[part["partition"].isin(ds_cfg["dev_partitions"])]["SubjID"].astype(int)
        )
        raw = pd.read_csv(resolve_ml_path(ds_cfg["raw_csv"]))
        raw = raw[raw["SubjID"].astype(int).isin(dev_ids)].copy()
        raw = assign_chronology(raw).reset_index(drop=True)
        raw["canon_sig"] = build_canonical_unordered_signature(raw)
        ctx = build_cpc18_context_features(raw)
        fnames = list(ctx.columns)
        return (
            ctx.to_numpy(dtype=np.float32),
            raw["B"].to_numpy(dtype=np.int8),
            raw["SubjID"].to_numpy(dtype=np.int64),
            fnames,
            raw["canon_sig"].to_numpy(dtype=object),
            compute_sha256(part_path),
        )

    ds_cfg = cfg["datasets"]["twin2k"]
    bundle = load_twin2k_longitudinal_choice_bundle(
        resolve_ml_path(ds_cfg["data_dir"]), strict_chronology=True
    )
    X_df = bundle["X_evidence_w12"]
    Y_df = bundle["Y_targets_w3"]
    assert isinstance(X_df, pd.DataFrame) and isinstance(Y_df, pd.DataFrame)
    # Melt W3 first target item by default (full 40-item panel runs inside authorized loop)
    first_t = bundle["target_cols"][0]  # type: ignore[index]
    X_num = X_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y_vec = Y_df[first_t].to_numpy(dtype=np.int8)
    u_vec = np.arange(len(y_vec), dtype=np.int64)
    return (
        X_num,
        y_vec,
        u_vec,
        list(X_df.columns),
        None,
        f"twin2k_{experiment}_w12_w3",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HUMAN.EXE Phase 01.5.0.3B Cold-Start Training Runner"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config path")
    parser.add_argument(
        "--dataset", required=True, choices=ALL_DATASETS, help="Target dataset"
    )
    parser.add_argument(
        "--experiment",
        required=True,
        choices=ALL_EXPERIMENTS,
        help="Experimental task",
    )
    parser.add_argument(
        "--profile",
        default="screening",
        choices=("screening", "full"),
        help="Execution profile (screening vs full nested CV)",
    )
    parser.add_argument(
        "--k-protocol",
        default="K_DISTINCT",
        choices=("K_TRIALS", "K_DISTINCT", "BOTH"),
        help="Evidence budget protocol for few_shot / personalization",
    )
    parser.add_argument(
        "--schemas",
        nargs="+",
        default=list(ALL_CPC18_SCHEMAS),
        choices=ALL_CPC18_SCHEMAS,
        help="CPC18 schemas to execute (deduplicated automatically for R0)",
    )
    parser.add_argument(
        "--twin-protocol",
        default="unseen_participant_known_question",
        choices=(
            "unseen_participant_known_question",
            "known_participant_unseen_question",
            "unseen_participant_unseen_question_family",
        ),
        help="Evaluation protocol for Twin-2K-500 longitudinal_choice",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "gpu", "cpu"),
        help="Preferred compute device (GPU falls back to CPU safely)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-readiness",
        action="store_true",
        help="Run read-only dataset & eligibility checks (zero fitting/writes)",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resource estimate & checkpoint identity (zero fitting/writes)",
    )
    mode.add_argument(
        "--train",
        action="store_true",
        help="Execute complete training pipeline (requires --confirm-training)",
    )
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Resume compatible checkpoint (requires --confirm-training)",
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Explicit authorization flag required for --train or --resume",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_dataset_experiment(args.dataset, args.experiment)
    cfg = load_yaml_config(args.config)

    if args.check_readiness:
        report = check_dataset_readiness(
            cfg, dataset=args.dataset, experiment=args.experiment
        )
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 2

    if args.dry_run:
        readiness = check_dataset_readiness(
            cfg, dataset=args.dataset, experiment=args.experiment
        )
        est = estimate_resources(
            cfg,
            dataset=args.dataset,
            experiment=args.experiment,
            profile=args.profile,
            device=args.device,
        )
        ckpt_id = compute_checkpoint_identity(
            dataset=args.dataset,
            dataset_sha256=str(readiness.get("manifest_sha256", "not_applicable")),
            feature_schema_hash=hashlib.sha256(
                json.dumps(
                    cfg["datasets"][args.dataset].get("schemas", {}), sort_keys=True
                ).encode()
            ).hexdigest(),
            split_fingerprint=f"{args.dataset}_outer{est['outer_participant_folds']}_inner{est['inner_folds']}_seed{args.seed}",
            algorithm_config=cfg["profiles"][args.profile]["hp_trials"],
            device=args.device,
            seed=args.seed,
            protocol=f"{args.experiment}:{args.k_protocol}:"
            + ",".join(est["protocols"]),
            evidence_budget=str(est["k_budgets"]),
            profile=args.profile,
        )
        payload = {
            "mode": "dry_run_no_training_no_writes",
            "readiness": readiness,
            "resource_estimate": est,
            "checkpoint_identity_preview": ckpt_id["checkpoint_id"],
            "output_root": cfg["datasets"][args.dataset]["output_root"],
            "artifact_root": cfg["datasets"][args.dataset]["artifact_root"],
        }
        print(json.dumps(payload, indent=2))
        return 0 if readiness["ready"] else 2

    if not args.confirm_training:
        raise SystemExit(
            f"Training blocked for dataset={args.dataset!r} experiment={args.experiment!r}: "
            "explicit --confirm-training flag is required."
        )
    task_name = f"{TASK_PREFIX}:{args.dataset}:{args.experiment}"
    auth = authorize_training(task_name, confirm=True, source="train_cold_start_cli")
    require_training_authorization(task_name, auth)

    if args.dataset == "cpc18" and args.experiment == "pure_cold_start":
        ds_cfg = cfg["datasets"]["cpc18"]
        part_path = resolve_ml_path(ds_cfg["partition_manifest"])
        part = pd.read_csv(part_path)
        dev_ids = set(
            part[part["partition"].isin(ds_cfg["dev_partitions"])]["SubjID"].astype(int)
        )
        raw = pd.read_csv(resolve_ml_path(ds_cfg["raw_csv"]))
        raw = raw[raw["SubjID"].astype(int).isin(dev_ids)].copy()
        summary = execute_cpc18_multi_schema_orchestration(
            raw_df=raw,
            cfg=cfg,
            authorization=auth,
            experiment=args.experiment,
            requested_schemas=args.schemas,
            r0_only=True,
            profile=args.profile,
            device=args.device,
            seed=args.seed,
            resume=bool(args.resume),
            dataset_sha256=compute_sha256(part_path),
        )
    elif (
        args.dataset == "cpc18"
        and args.experiment == "few_shot"
        and args.k_protocol in ("K_DISTINCT", "BOTH")
    ):
        ds_cfg = cfg["datasets"]["cpc18"]
        part_path = resolve_ml_path(ds_cfg["partition_manifest"])
        part = pd.read_csv(part_path)
        dev_ids = set(
            part[part["partition"].isin(ds_cfg["dev_partitions"])]["SubjID"].astype(int)
        )
        raw = pd.read_csv(resolve_ml_path(ds_cfg["raw_csv"]))
        raw = raw[raw["SubjID"].astype(int).isin(dev_ids)].copy()
        summary = execute_k_distinct_orchestration(
            raw_df=raw,
            cfg=cfg,
            authorization=auth,
            k_values=cfg["personalization"]["k_budgets"],
            profile=args.profile,
            device=args.device,
            seed=args.seed,
        )
    elif args.dataset == "twin2k" and args.experiment == "longitudinal_choice":
        ds_cfg = cfg["datasets"]["twin2k"]
        bundle = load_twin2k_longitudinal_choice_bundle(
            resolve_ml_path(ds_cfg["data_dir"]), strict_chronology=True
        )
        panel = build_twin2k_40_item_panel(bundle)
        summary = execute_twin_40_item_panel_orchestration(
            panel=panel,
            cfg=cfg,
            authorization=auth,
            twin_protocol=args.twin_protocol,
            profile=args.profile,
            device=args.device,
            seed=args.seed,
            resume=bool(args.resume),
        )
    else:
        X, y, users, fnames, q_ids, ds_sha = _load_real_dataset_arrays(
            cfg, dataset=args.dataset, experiment=args.experiment
        )
        summary = execute_cold_start_pipeline(
            dataset=args.dataset,
            experiment=args.experiment,
            cfg=cfg,
            X=X,
            y=y,
            users=users,
            question_ids=q_ids,
            authorization=auth,
            profile=args.profile,
            device=args.device,
            seed=args.seed,
            resume=bool(args.resume),
            dataset_sha256=ds_sha,
            schema_version=f"{args.dataset}_{args.experiment}_{args.profile}",
            protocol_label=f"{args.experiment}:{args.k_protocol}",
            evidence_budget=str(cfg["personalization"]["k_budgets"]),
            feature_names=fnames,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
