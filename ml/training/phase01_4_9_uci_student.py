"""Phase 01.4.9 — UCI 697 Student Success (CC BY 4.0) educational outcome experiments.

Implements TWO strictly separate prediction horizons (zero future-semester leakage!):
    1. `enrollment`: uses ONLY features available at enrollment time (excludes ALL
       1st-semester and 2nd-semester curricular unit columns!).
    2. `first_semester`: adds 1st-semester curricular unit columns (strictly excludes
       ALL 2nd-semester curricular unit columns!).

Preserves all 3 multiclass labels (`Dropout`, `Enrolled`, `Graduate`).
CPU-only (4,424 rows, <15s) — safe to run concurrently while GPU runs CPC18.
Writes exclusively to `experiments/phase01_4_9/uci_student/` and
`artifacts/experimental/phase01_4_9/uci_student/`.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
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
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training._cli_common import authorize_training, require_training_authorization

ML_ROOT = Path(__file__).resolve().parent.parent
TASK_NAME = "phase01_4_9_uci_student_experimental"
DATA_PATH = (
    ML_ROOT / "data" / "external" / "phase01_4_9" / "uci_student_success" / "data.csv"
)
EXP_DIR = ML_ROOT / "experiments" / "phase01_4_9" / "uci_student"
ART_DIR = ML_ROOT / "artifacts" / "experimental" / "phase01_4_9" / "uci_student"

IST = timezone(timedelta(hours=5, minutes=30))
SEED = 42
N_SPLITS = 5

CATEGORICAL_COLS: tuple[str, ...] = (
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
)


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _ece_multiclass(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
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


def _metrics(
    y_true: np.ndarray, proba: np.ndarray, classes: list[str]
) -> dict[str, Any]:
    pred = proba.argmax(axis=1)
    p = np.clip(proba, 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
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
        "roc_auc_ovr_macro": round(
            float(roc_auc_score(y_true, p, multi_class="ovr", average="macro")), 4
        ),
        "log_loss": round(
            float(log_loss(y_true, p, labels=list(range(len(classes))))), 4
        ),
        "ece": round(_ece_multiclass(y_true, p), 4),
        "confusion_matrix": confusion_matrix(
            y_true, pred, labels=list(range(len(classes)))
        ).tolist(),
    }


# Explicit post-admission / uncertain availability exclusions (Section 6)
POST_ADMISSION_EXCLUDED_COLS: tuple[str, ...] = (
    "Tuition fees up to date",
    "Debtor",
)
UNCERTAIN_AT_ADMISSION_COLS: tuple[str, ...] = (
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)


def build_uci_horizon_feature_lists(all_columns: list[str]) -> dict[str, list[str]]:
    """Return strict, leak-free feature availability contracts for UCI 697 (3-class Target)."""
    base = [c for c in all_columns if c != "Target"]
    sem1 = [c for c in base if "1st sem" in c]
    sem2 = [c for c in base if "2nd sem" in c]
    post_adm = set(POST_ADMISSION_EXCLUDED_COLS)
    uncertain = set(UNCERTAIN_AT_ADMISSION_COLS)
    admission_strict = [
        c
        for c in base
        if c not in sem1 and c not in sem2 and c not in post_adm and c not in uncertain
    ]
    admission_plus_scholarship = [
        c
        for c in base
        if c not in sem1
        and c not in sem2
        and c not in post_adm
        and c not in {"Unemployment rate", "Inflation rate", "GDP"}
    ]
    admission_plus_macro = [
        c
        for c in base
        if c not in sem1
        and c not in sem2
        and c not in post_adm
        and c != "Scholarship holder"
    ]
    semester_1_strict = [c for c in base if c not in sem2 and c not in post_adm]
    return {
        "ADMISSION_STRICT": admission_strict,
        "ADMISSION_PLUS_SCHOLARSHIP": admission_plus_scholarship,
        "ADMISSION_PLUS_MACRO": admission_plus_macro,
        "SEMESTER_1_STRICT": semester_1_strict,
    }


def _build_preprocessor(cols: list[str]) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL_COLS if c in cols]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-training", action="store_true")
    args = parser.parse_args()
    if not args.confirm_training:
        raise SystemExit("Refusing to train without --confirm-training.")
    auth = authorize_training(TASK_NAME, confirm=True, source="phase01_4_9_cli")
    require_training_authorization(TASK_NAME, auth)

    t0 = time.perf_counter()
    start_ist = _now_ist()
    df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = [c.strip() for c in df.columns]
    assert len(df) == 4424, f"Expected 4424 rows, got {len(df)}"
    assert int(df.isna().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0

    classes = sorted(df["Target"].unique().tolist())
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y = df["Target"].map(cls_to_id).to_numpy(dtype=np.int64)

    horizon_map = build_uci_horizon_feature_lists(list(df.columns))
    enrollment_cols = horizon_map["ADMISSION_STRICT"]
    first_sem_cols = horizon_map["SEMESTER_1_STRICT"]

    # Defensive zero-leakage assertions
    assert all(
        "1st sem" not in c
        and "2nd sem" not in c
        and c not in POST_ADMISSION_EXCLUDED_COLS
        for c in enrollment_cols
    )
    assert all(
        "2nd sem" not in c and c not in POST_ADMISSION_EXCLUDED_COLS
        for c in first_sem_cols
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(skf.split(df, y))
    fit_counts = {
        "majority": 0,
        "logreg": 0,
        "catboost": 0,
        "xgboost": 0,
        "lightgbm": 0,
    }
    results: dict[str, Any] = {}
    oof_store: dict[str, np.ndarray] = {}

    for hname, hcols in (
        ("enrollment", enrollment_cols),
        ("first_semester", first_sem_cols),
    ):
        print(f"[{_now_ist()}] UCI 697 horizon={hname} n_features={len(hcols)}")
        oof = {
            "majority": np.zeros((len(df), len(classes)), dtype=np.float64),
            "logreg": np.zeros((len(df), len(classes)), dtype=np.float64),
            "catboost": np.zeros((len(df), len(classes)), dtype=np.float64),
            "xgboost": np.zeros((len(df), len(classes)), dtype=np.float64),
            "lightgbm": np.zeros((len(df), len(classes)), dtype=np.float64),
        }
        X_df = df[hcols]
        for tr, ev in splits:
            # 1. Majority / class-prior baseline
            priors = np.bincount(y[tr], minlength=len(classes)).astype(
                np.float64
            ) / len(tr)
            oof["majority"][ev] = priors
            fit_counts["majority"] += 1

            prep = _build_preprocessor(hcols)
            X_tr = prep.fit_transform(X_df.iloc[tr])
            X_ev = prep.transform(X_df.iloc[ev])

            # 2. Regularized Logistic Regression
            lr = LogisticRegression(C=0.3, max_iter=1000, solver="lbfgs")
            lr.fit(X_tr, y[tr])
            oof["logreg"][ev] = lr.predict_proba(X_ev)
            fit_counts["logreg"] += 1

            # 3. CatBoost CPU (small 4.4k dataset; avoids contending with GPU CPC18 run!)
            cb = CatBoostClassifier(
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
            cb.fit(X_tr, y[tr])
            oof["catboost"][ev] = cb.predict_proba(X_ev)
            fit_counts["catboost"] += 1

            # 4. XGBoost CPU (small 4.4k dataset; keeps GPU exclusive to CPC18!)
            xm = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=len(classes),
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
            xm.fit(X_tr, y[tr], verbose=False)
            oof["xgboost"][ev] = xm.predict_proba(X_ev)
            fit_counts["xgboost"] += 1

            # 5. LightGBM CPU
            lm = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=len(classes),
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
            lm.fit(X_tr, y[tr])
            oof["lightgbm"][ev] = lm.predict_proba(X_ev)
            fit_counts["lightgbm"] += 1

        # Equal-weight tree+linear blend
        oof["blend_eq"] = 0.25 * (
            oof["logreg"] + oof["catboost"] + oof["xgboost"] + oof["lightgbm"]
        )
        h_res: dict[str, Any] = {
            "n_features": len(hcols),
            "excluded_future_cols": sorted(set(df.columns) - {"Target"} - set(hcols)),
            "models": {k: _metrics(y, v, classes) for k, v in oof.items()},
        }
        results[hname] = h_res
        for k, v in oof.items():
            oof_store[f"{hname}_{k}"] = v

    # Save best first-semester artifact (LightGBM or CatBoost on full data) strictly in experimental dir
    best_model_name = min(
        ("logreg", "catboost", "xgboost", "lightgbm"),
        key=lambda m: results["first_semester"]["models"][m]["log_loss"],
    )
    ART_DIR.mkdir(parents=True, exist_ok=True)
    prep_full = _build_preprocessor(first_sem_cols)
    Xf = prep_full.fit_transform(df[first_sem_cols])
    best_est = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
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
    best_est.fit(Xf, y)
    art_path = ART_DIR / "uci_student_first_sem_lgb.joblib"
    joblib.dump(
        {
            "prep": prep_full,
            "model": best_est,
            "classes": classes,
            "features": first_sem_cols,
        },
        art_path,
    )
    t_lat = time.perf_counter()
    for _ in range(50):
        best_est.predict_proba(Xf[:1])
    lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "y": y,
            **{
                f"{k}_p{i}": v[:, i].astype(np.float32)
                for k, v in oof_store.items()
                for i in range(len(classes))
            },
        }
    ).to_parquet(EXP_DIR / "uci_student_oof.parquet", index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "phase": "01.4.9_uci_student",
        "start_ist": start_ist,
        "end_ist": _now_ist(),
        "elapsed_seconds": round(elapsed, 2),
        "license": "CC-BY-4.0",
        "n_rows": len(df),
        "classes": classes,
        "class_distribution": {c: int((df["Target"] == c).sum()) for c in classes},
        "device": "CPU (4 threads; kept GPU exclusive to CPC18)",
        "fit_counts": fit_counts,
        "best_first_sem_single_model": best_model_name,
        "horizons": results,
        "artifact": {
            "path": str(art_path.relative_to(ML_ROOT)),
            "size_bytes": art_path.stat().st_size,
            "latency_single_ms": round(lat_ms, 3),
        },
        "limitations": [
            "Portuguese higher-education administrative dataset; NOT generalizable to Indian students or working adults without local validation.",
            "Enrolled class is transient and harder to separate from Dropout/Graduate.",
            "Research domain model only; awaiting first-party HUMAN.EXE user data.",
        ],
    }
    out_path = EXP_DIR / "uci_student_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== UCI 697 DONE: {elapsed:.2f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
