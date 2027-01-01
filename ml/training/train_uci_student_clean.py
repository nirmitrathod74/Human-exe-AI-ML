"""Train, evaluate, and save clean versioned UCI 697 Student Success candidate models.

Strictly leak-free horizons governed by `src.features.uci_student_contract`:
    - Candidate A (`pre_enrollment` / `ADMISSION_STRICT_18`): 18 features verifiably
      available at or before initial enrollment.
    - Candidate B (`post_first_semester` / `SEMESTER_1_STRICT_28`): 28 features verifiably
      available after completing the 1st semester.

Never reads or overwrites historical unsafe 30-feature artifacts, never promotes to
production, requires explicit `--confirm-training`, and performs CPU-only training.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ML_ROOT = Path(__file__).resolve().parent.parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.features.uci_student_contract import (
    UCI_CATEGORICAL_COLS,
    UCI_CLASSES,
    UCI_CONTRACT_VERSION,
    UCI_DATASET_ID,
    UCI_HISTORICAL_UNSAFE_SHA256,
    UCI_LICENSE,
    UCI_LIMITATIONS,
    UCI_POST_ADMISSION_FORBIDDEN_COLS,
    UCI_SECOND_SEMESTER_COLS,
    UCI_TARGET_COL,
    UCI_UNCERTAIN_AT_ADMISSION_COLS,
    compute_uci_schema_checksum,
    get_horizon_features,
    load_uci_candidate_artifact,
    validate_uci_input_dataframe,
)
from src.recovery.integrity import atomic_write_json
from src.utils.reproducibility import sha256_file
from training._cli_common import authorize_training, require_training_authorization

TASK_NAME = "uci_student_clean_candidates"
DATA_PATH = (
    ML_ROOT / "data" / "external" / "phase01_4_9" / "uci_student_success" / "data.csv"
)
EXP_DIR = ML_ROOT / "experiments" / "uci_student_clean_v2"
ART_BASE = ML_ROOT / "artifacts" / "uci_student"
CANDIDATE_MANIFEST_PATH = ML_ROOT / "configs" / "uci_student_candidates_manifest.json"
HISTORICAL_SUMMARY_PATH = (
    ML_ROOT / "experiments" / "phase01_4_9" / "uci_student" / "uci_student_summary.json"
)
HISTORICAL_ARTIFACT_PATH = (
    ML_ROOT
    / "artifacts"
    / "experimental"
    / "phase01_4_9"
    / "uci_student"
    / "uci_student_first_sem_lgb.joblib"
)

IST = timezone(timedelta(hours=5, minutes=30))
SEED = 42
N_SPLITS = 5
PROB_EPS = 1e-7
ECE_DEFINITION = (
    "Multiclass top-label Expected Calibration Error using 10 equal-width confidence bins "
    f"in [0, 1] with probabilities clipped to [{PROB_EPS:.0e}, 1.0] and row-renormalized."
)
CANDIDATE_DIRS: dict[str, tuple[str, str]] = {
    "pre_enrollment": ("uci_student_admission_strict_18_v2", "v2_admission_strict_18"),
    "post_first_semester": (
        "uci_student_semester1_strict_28_v2",
        "v2_semester1_strict_28",
    ),
}


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ML_ROOT.parent, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _build_preprocessor(cols: tuple[str, ...]) -> ColumnTransformer:
    cat_cols = [c for c in UCI_CATEGORICAL_COLS if c in cols]
    num_cols = [c for c in cols if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value=-1)),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def _build_estimator(name: str, n_classes: int = 3) -> Any:
    if name == "logreg":
        return LogisticRegression(C=0.3, max_iter=1000, solver="lbfgs")
    if name == "catboost":
        return CatBoostClassifier(
            loss_function="MultiClass",
            iterations=400,
            depth=5,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            random_seed=SEED,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
    if name == "xgboost":
        return xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cpu",
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=SEED,
            n_jobs=4,
        )
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=250,
            num_leaves=15,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=SEED,
            n_jobs=4,
            verbosity=-1,
        )
    raise ValueError(f"Unknown estimator: {name!r}")


def _multiclass_brier(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def _multiclass_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(
                float(correct[m].mean()) - float(conf[m].mean())
            )
    return float(ece)


def _compute_multiclass_metrics(
    y_true: np.ndarray, proba: np.ndarray, classes: tuple[str, ...] = UCI_CLASSES
) -> dict[str, Any]:
    pred = proba.argmax(axis=1)
    p = np.clip(np.asarray(proba, dtype=np.float64), PROB_EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, pred, labels=list(range(len(classes))), zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(classes)
    }
    auc: float | None = None
    if len(np.unique(y_true)) == len(classes):
        auc = round(
            float(roc_auc_score(y_true, p, multi_class="ovr", average="macro")), 4
        )
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "macro_f1": round(
            float(f1_score(y_true, pred, average="macro", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, pred, average="weighted", zero_division=0)), 4
        ),
        "roc_auc_ovr_macro": auc,
        "log_loss": round(
            float(log_loss(y_true, p, labels=list(range(len(classes))))), 4
        ),
        "brier_multiclass": round(_multiclass_brier(y_true, p, len(classes)), 4),
        "ece": round(_multiclass_ece(y_true, p), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, pred, labels=list(range(len(classes)))
        ).tolist(),
    }


def _subgroup_audit(
    df: pd.DataFrame, y_true: np.ndarray, proba: np.ndarray
) -> dict[str, dict[str, Any]]:
    age_band = pd.cut(
        df["Age at enrollment"],
        bins=[0, 20, 25, 120],
        labels=["<=20", "21-25", ">25"],
    ).astype(str)
    groups: dict[str, pd.Series] = {
        "Gender": df["Gender"].astype(str),
        "International": df["International"].astype(str),
        "Age_band": age_band,
        "Scholarship_holder_diagnostic": df["Scholarship holder"].astype(str),
    }
    out: dict[str, dict[str, Any]] = {}
    for gname, gseries in groups.items():
        out[gname] = {}
        for gval in sorted(gseries.unique().tolist()):
            mask = (gseries == gval).to_numpy()
            if int(mask.sum()) < 20:
                continue
            m = _compute_multiclass_metrics(y_true[mask], proba[mask])
            out[gname][gval] = {
                "n": m["n"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "log_loss": m["log_loss"],
                "brier_multiclass": m["brier_multiclass"],
                "ece": m["ece"],
            }
    return out


def _render_model_card(meta: dict[str, Any]) -> str:
    m = meta["selected_model_cv_metrics"]
    lines = [
        f"# Candidate Model Card — `{meta['model_id']}`",
        "",
        "- **Status:** `CANDIDATE` (development-only; `commercial_eligible: false`; `api_serving_ready: false`)",
        f"- **Dataset:** `{meta['dataset_id']}` (`{meta['license']}`, `n={meta['n_rows']}` rows, zero missing/duplicates)",
        f"- **Prediction Horizon:** `{meta['prediction_horizon']}` (`{meta['n_features']}` features)",
        f"- **Selected Algorithm:** `{meta['selected_algorithm']}` (`5`-fold `StratifiedKFold`, seed `{meta['seed']}`)",
        f"- **Schema SHA-256:** `{meta['schema_sha256']}`",
        f"- **Artifact SHA-256:** `{meta['artifact_sha256']}`",
        f"- **Artifact Size:** `{meta['artifact_size_bytes']}` bytes",
        f"- **Reload Parity Max |Δp|:** `{meta['reload_verification']['max_abs_diff']}`",
        "",
        "## Cross-Validated Performance",
        "",
        f"- Accuracy: **{m['accuracy']}** (fold mean±std: `{meta['cv_variability']['accuracy_mean']:.4f} ± {meta['cv_variability']['accuracy_std']:.4f}`)",
        f"- Balanced Accuracy: **{m['balanced_accuracy']}**",
        f"- Macro F1: **{m['macro_f1']}**",
        f"- Log Loss: **{m['log_loss']}** (fold mean±std: `{meta['cv_variability']['log_loss_mean']:.4f} ± {meta['cv_variability']['log_loss_std']:.4f}`)",
        f"- Multiclass Brier: **{m['brier_multiclass']}**",
        f"- ECE (10-bin top-label): **{m['ece']}**",
        "",
        "## Strict Exclusions",
        "",
        f"- Always excluded post-admission leaky columns: `{list(UCI_POST_ADMISSION_FORBIDDEN_COLS)}`",
        f"- Always excluded 2nd-semester future columns: `{list(UCI_SECOND_SEMESTER_COLS)}`",
        *(
            [
                f"- Additionally excluded for `pre_enrollment`: 1st-semester columns (6) and `{list(UCI_UNCERTAIN_AT_ADMISSION_COLS)}`"
            ]
            if meta["prediction_horizon"] == "pre_enrollment"
            else []
        ),
        "",
        "## Intended Use & Limitations",
        "",
        *[f"- {lim}" for lim in UCI_LIMITATIONS],
    ]
    return "\n".join(lines) + "\n"


def _ensure_new_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train clean versioned UCI 697 Student Success candidates (CPU-only)."
    )
    parser.add_argument("--confirm-training", action="store_true")
    args = parser.parse_args(argv)
    auth = authorize_training(
        TASK_NAME, confirm=bool(args.confirm_training), source="uci_clean_cli"
    )
    require_training_authorization(TASK_NAME, auth)

    t_start = time.perf_counter()
    start_ist = _now_ist()
    git_head = _git_head()

    _ensure_new_dir(EXP_DIR)
    for _mid, dname in CANDIDATE_DIRS.values():
        _ensure_new_dir(ART_BASE / dname)

    df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = [c.strip() for c in df.columns]
    assert len(df) == 4424
    assert int(df.isna().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0
    data_sha = sha256_file(DATA_PATH)
    cls_to_id = {c: i for i, c in enumerate(UCI_CLASSES)}
    y = df[UCI_TARGET_COL].map(cls_to_id).to_numpy(dtype=np.int64)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(df, y))
    # Verify disjoint CV folds (zero split contamination)
    seen_val: list[int] = []
    for tr, ev in splits:
        assert set(tr).isdisjoint(set(ev))
        seen_val.extend(int(i) for i in ev)
    assert len(seen_val) == len(df) and len(set(seen_val)) == len(df)

    all_summaries: dict[str, Any] = {
        "dataset_id": UCI_DATASET_ID,
        "license": UCI_LICENSE,
        "contract_version": UCI_CONTRACT_VERSION,
        "data_sha256": data_sha,
        "n_rows": len(df),
        "n_duplicates": int(df.duplicated().sum()),
        "n_missing": int(df.isna().sum().sum()),
        "classes": list(UCI_CLASSES),
        "class_distribution": {
            c: int((y == i).sum()) for i, c in enumerate(UCI_CLASSES)
        },
        "cv_policy": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
        "ece_definition": ECE_DEFINITION,
        "git_head": git_head,
        "start_ist": start_ist,
        "device": "cpu",
        "sealed_test_accessed": False,
        "production_promoted": False,
        "horizons": {},
    }
    oof_df_cols: dict[str, Any] = {"y": y}
    subgroup_report: dict[str, Any] = {}
    manifest_entries: list[dict[str, Any]] = []

    for horizon in ("pre_enrollment", "post_first_semester"):
        model_id, dir_name = CANDIDATE_DIRS[horizon]
        features = get_horizon_features(horizon)
        schema_sha = compute_uci_schema_checksum(horizon)
        X_valid = validate_uci_input_dataframe(df[list(features)], horizon)

        model_names = ("prior_baseline", "logreg", "catboost", "xgboost", "lightgbm")
        oof: dict[str, np.ndarray] = {
            m: np.zeros((len(df), len(UCI_CLASSES)), dtype=np.float64)
            for m in model_names
        }
        fold_metrics: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        fold_counts: list[dict[str, int]] = []

        for fi, (tr, ev) in enumerate(splits):
            fold_counts.append({"fold": fi, "n_train": len(tr), "n_val": len(ev)})
            priors = np.bincount(y[tr], minlength=len(UCI_CLASSES)).astype(
                np.float64
            ) / len(tr)
            oof["prior_baseline"][ev] = priors
            fold_metrics["prior_baseline"].append(
                _compute_multiclass_metrics(y[ev], oof["prior_baseline"][ev])
            )

            for mname in ("logreg", "catboost", "xgboost", "lightgbm"):
                pipe = Pipeline(
                    [
                        ("prep", _build_preprocessor(features)),
                        ("model", _build_estimator(mname, len(UCI_CLASSES))),
                    ]
                )
                pipe.fit(X_valid.iloc[tr], y[tr])
                p_ev = pipe.predict_proba(X_valid.iloc[ev])
                oof[mname][ev] = p_ev
                fold_metrics[mname].append(_compute_multiclass_metrics(y[ev], p_ev))

        # Fixed equal-weight blend diagnostic (logreg + 3 GBDTs)
        oof["blend_eq_4"] = 0.25 * (
            oof["logreg"] + oof["catboost"] + oof["xgboost"] + oof["lightgbm"]
        )
        metrics_all = {m: _compute_multiclass_metrics(y, p) for m, p in oof.items()}
        best_single = min(
            ("logreg", "catboost", "xgboost", "lightgbm"),
            key=lambda m: float(metrics_all[m]["log_loss"]),
        )
        cv_var = {
            "accuracy_mean": float(
                np.mean([fm["accuracy"] for fm in fold_metrics[best_single]])
            ),
            "accuracy_std": float(
                np.std([fm["accuracy"] for fm in fold_metrics[best_single]], ddof=1)
            ),
            "log_loss_mean": float(
                np.mean([fm["log_loss"] for fm in fold_metrics[best_single]])
            ),
            "log_loss_std": float(
                np.std([fm["log_loss"] for fm in fold_metrics[best_single]], ddof=1)
            ),
            "macro_f1_mean": float(
                np.mean([fm["macro_f1"] for fm in fold_metrics[best_single]])
            ),
            "macro_f1_std": float(
                np.std([fm["macro_f1"] for fm in fold_metrics[best_single]], ddof=1)
            ),
        }

        # Refit single best clean pipeline on full development data (strictly validated allowlist)
        final_pipe = Pipeline(
            [
                ("prep", _build_preprocessor(features)),
                ("model", _build_estimator(best_single, len(UCI_CLASSES))),
            ]
        )
        final_pipe.fit(X_valid, y)

        # Save versioned artifact + metadata + candidate model card
        art_dir = ART_BASE / dir_name
        art_path = art_dir / "model.joblib"
        bundle = {
            "model_id": model_id,
            "contract_version": UCI_CONTRACT_VERSION,
            "dataset_id": UCI_DATASET_ID,
            "prediction_horizon": horizon,
            "schema_sha256": schema_sha,
            "features": list(features),
            "classes": list(UCI_CLASSES),
            "algorithm": best_single,
            "pipeline": final_pipe,
        }
        joblib.dump(bundle, art_path)
        art_sha = sha256_file(art_path)
        art_size = art_path.stat().st_size

        # Reload verification via strict safe loader
        reloaded = load_uci_candidate_artifact(
            art_path,
            expected_horizon=horizon,
            expected_sha256=art_sha,
            expected_schema_sha256=schema_sha,
            allowed_root=ART_BASE,
        )
        sample_df = X_valid.iloc[:64].copy()
        p_orig = np.asarray(final_pipe.predict_proba(sample_df), dtype=np.float64)
        p_reloaded = reloaded.predict_proba_df(sample_df)
        max_abs_diff = float(np.max(np.abs(p_orig - p_reloaded)))
        assert max_abs_diff < 1e-12, f"Reload parity mismatch: {max_abs_diff}"

        # Latency benchmarks (single-row & batch-64)
        t1 = time.perf_counter()
        one_row = X_valid.iloc[:1]
        for _ in range(50):
            reloaded.predict_proba_df(one_row)
        lat_single_ms = (time.perf_counter() - t1) * 1000.0 / 50.0

        t2 = time.perf_counter()
        for _ in range(20):
            reloaded.predict_proba_df(sample_df)
        lat_batch64_ms = (time.perf_counter() - t2) * 1000.0 / 20.0

        subgroup_report[horizon] = _subgroup_audit(df, y, oof[best_single])
        meta: dict[str, Any] = {
            "model_id": model_id,
            "model_version": "2.0.0-candidate",
            "capability": f"uci_student_outcome_{horizon}",
            "deployment_status": "CANDIDATE",
            "commercial_eligible": False,
            "api_serving_ready": False,
            "automated_decision_allowed": False,
            "contract_version": UCI_CONTRACT_VERSION,
            "dataset_id": UCI_DATASET_ID,
            "license": UCI_LICENSE,
            "data_sha256": data_sha,
            "n_rows": len(df),
            "prediction_horizon": horizon,
            "n_features": len(features),
            "features": list(features),
            "schema_sha256": schema_sha,
            "classes": list(UCI_CLASSES),
            "selected_algorithm": best_single,
            "seed": SEED,
            "cv_policy": all_summaries["cv_policy"],
            "fold_sample_counts": fold_counts,
            "cv_variability": {k: round(v, 4) for k, v in cv_var.items()},
            "selected_model_cv_metrics": metrics_all[best_single],
            "all_model_cv_metrics": metrics_all,
            "ece_definition": ECE_DEFINITION,
            "artifact_path": str(art_path.relative_to(ML_ROOT)).replace("\\", "/"),
            "artifact_size_bytes": art_size,
            "artifact_sha256": art_sha,
            "latency_single_ms": round(lat_single_ms, 3),
            "latency_batch64_ms": round(lat_batch64_ms, 3),
            "reload_verification": {
                "passed": True,
                "n_samples": 64,
                "max_abs_diff": max_abs_diff,
            },
            "dependencies": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "xgboost": xgb.__version__,
                "lightgbm": lgb.__version__,
                "catboost": CatBoostClassifier.__module__,
            },
            "git_head": git_head,
            "created_ist": _now_ist(),
            "limitations": list(UCI_LIMITATIONS),
        }
        atomic_write_json(art_dir / "metadata.json", meta, keep_backup=False)
        (art_dir / "MODEL_CARD.md").write_text(
            _render_model_card(meta), encoding="utf-8"
        )

        all_summaries["horizons"][horizon] = {
            "model_id": model_id,
            "n_features": len(features),
            "features": list(features),
            "schema_sha256": schema_sha,
            "selected_algorithm": best_single,
            "cv_variability": meta["cv_variability"],
            "fold_sample_counts": fold_counts,
            "models": metrics_all,
            "artifact_path": meta["artifact_path"],
            "artifact_size_bytes": art_size,
            "artifact_sha256": art_sha,
            "latency_single_ms": meta["latency_single_ms"],
            "latency_batch64_ms": meta["latency_batch64_ms"],
            "reload_verification": meta["reload_verification"],
        }
        for mname, p_arr in oof.items():
            for ci in range(len(UCI_CLASSES)):
                oof_df_cols[f"{horizon}_{mname}_p{ci}"] = p_arr[:, ci].astype(
                    np.float32
                )

        manifest_entries.append(
            {
                "model_id": model_id,
                "model_version": "2.0.0-candidate",
                "prediction_horizon": horizon,
                "algorithm": best_single,
                "n_features": len(features),
                "feature_schema_version": UCI_CONTRACT_VERSION,
                "schema_sha256": schema_sha,
                "artifact_path": meta["artifact_path"],
                "artifact_checksum": art_sha,
                "artifact_size_bytes": art_size,
                "deployment_status": "CANDIDATE",
                "commercial_eligible": False,
                "api_serving_ready": False,
                "automated_decision_allowed": False,
                "licensing_status": UCI_LICENSE,
            }
        )
        print(
            f"[{_now_ist()}] UCI CLEAN {horizon}: best={best_single} "
            f"acc={metrics_all[best_single]['accuracy']} "
            f"ll={metrics_all[best_single]['log_loss']} "
            f"brier={metrics_all[best_single]['brier_multiclass']} "
            f"size={art_size}B max_diff={max_abs_diff}",
            flush=True,
        )

    elapsed = time.perf_counter() - t_start
    all_summaries["elapsed_sec"] = round(elapsed, 2)
    all_summaries["end_ist"] = _now_ist()
    atomic_write_json(EXP_DIR / "summary.json", all_summaries, keep_backup=False)
    atomic_write_json(
        EXP_DIR / "subgroup_metrics.json", subgroup_report, keep_backup=False
    )
    pd.DataFrame(oof_df_cols).to_parquet(
        EXP_DIR / "oof_predictions.parquet", index=False
    )

    candidate_manifest = {
        "manifest_version": "1.0.0",
        "contract_version": UCI_CONTRACT_VERSION,
        "dataset_id": UCI_DATASET_ID,
        "notes": (
            "Candidate-only UCI 697 manifest separate from core model_release_manifest.json "
            "to keep release-manifest active serving state untouched. No model here is "
            "approved for production, commercial use, or automated educational decisions."
        ),
        "blocked_historical_artifacts": [
            {
                "artifact_path": "artifacts/experimental/phase01_4_9/uci_student/uci_student_first_sem_lgb.joblib",
                "artifact_checksum": min(UCI_HISTORICAL_UNSAFE_SHA256),
                "deployment_status": "BLOCKED",
                "commercial_eligible": False,
                "block_reason": (
                    "Historical 30-feature artifact contains forbidden post-admission "
                    "columns ('Tuition fees up to date', 'Debtor'). Retained for audit only."
                ),
            }
        ],
        "candidates": manifest_entries,
    }
    atomic_write_json(CANDIDATE_MANIFEST_PATH, candidate_manifest, keep_backup=False)
    print(
        f"[{_now_ist()}] DONE clean UCI candidates in {elapsed:.2f}s -> {ART_BASE}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
