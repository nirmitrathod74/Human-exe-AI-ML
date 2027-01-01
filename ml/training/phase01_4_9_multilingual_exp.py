"""Phase 01.4.9 — Multilingual Language Identification & Emotion Classification Baselines.

CPU-only lightweight baselines (safe to run concurrently while GPU runs CPC18).
Uses ONLY verified local datasets:
    1. Language Identification (`en`, `hi`, `gu`, `hi-Latn`, `gu-Latn`):
       - `hi`, `gu`, `hi-Latn`, `gu-Latn`: Bhasha-Abhijnaanam (`CC0-1.0`, human-collected
         native + Romanized sentences; 5,628 Hindi & 5,801 Gujarati pairs).
       - `en`: BRIGHTER `eng` (explicitly noting cross-corpus origin for English!).
       Compares existing pure-stdlib `detect_language_conservative()` against a trained
       character n-gram TF-IDF + LogisticRegression classifier (plus low-confidence fallback).
    2. Multi-label Emotion Classification (6 human-annotated emotions: anger, disgust, fear,
       joy, sadness, surprise):
       - BRIGHTER `eng` (train=2,764 / dev=230 / test=5,528)
       - BRIGHTER `hin` (train=2,556 / dev=200 / test=2,020)
       Evaluated STRICTLY per language. Does NOT claim Gujarati emotion accuracy from
       English or Hindi benchmarks!

Writes exclusively to `experiments/phase01_4_9/multilingual/` and
`artifacts/experimental/phase01_4_9/multilingual/`.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.text_normalization import (
    LIDRejectionGate,
    analyze_and_clean_brighter_split,
    build_lid_eligibility_view,
    build_text_record_view,
    multilingual_dedup_key,
)
from src.inference.localization import (
    detect_language_conservative,
    detect_scripts,
)
from training._cli_common import authorize_training, require_training_authorization

ML_ROOT = Path(__file__).resolve().parent.parent
TASK_NAME = "phase01_4_9_multilingual_experimental"
EXP_DIR = ML_ROOT / "experiments" / "phase01_4_9" / "multilingual"
ART_DIR = ML_ROOT / "artifacts" / "experimental" / "phase01_4_9" / "multilingual"

IST = timezone(timedelta(hours=5, minutes=30))
SEED = 42
EMOTION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise",
)


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _ece_binary(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def prepare_lid_splits(
    ba_records: list[dict[str, Any]],
    eng_texts: list[str],
    *,
    seed: int = SEED,
    max_eng_samples: int = 5600,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build clean LID train/test splits via `build_lid_eligibility_view()` and `multilingual_dedup_key()`."""
    sub_ba = [
        r
        for r in ba_records
        if r.get("language") in ("Hindi", "Gujarati", "Marathi", "Nepali", "Sanskrit")
    ]
    lid_view = build_lid_eligibility_view(sub_ba)
    rows: list[dict[str, str]] = []
    unsupported_reserved = 0
    for rec in lid_view["rows"]:
        lbl = str(rec["label"])
        if lbl == "unknown":
            # Keep unsupported Devanagari siblings out of 5-class supervised fit (reserved for rejection-gate eval!)
            unsupported_reserved += 1
            continue
        if lbl not in ("hi", "gu", "hi-Latn", "gu-Latn"):
            continue
        script_group = (
            "Latin"
            if str(rec["modality"]) == "romanized"
            else ("Devanagari" if lbl == "hi" else "Gujarati")
        )
        rows.append(
            {
                "text": str(rec["text"]),
                "dedup_key": str(rec["dedup_key"]),
                "label": lbl,
                "script_group": script_group,
                "source": "bhasha_abhijnaanam",
            }
        )

    # Deduplicate English pool via multilingual_dedup_key (preserving case/punct in model_input_text!)
    eng_seen: set[str] = set()
    eng_rows: list[dict[str, str]] = []
    for t in eng_texts:
        view = build_text_record_view(t)
        if not view.canonical_dedup_key or view.canonical_dedup_key in eng_seen:
            continue
        eng_seen.add(view.canonical_dedup_key)
        eng_rows.append(
            {
                "text": view.model_input_text,
                "dedup_key": view.canonical_dedup_key,
                "label": "en",
                "script_group": "Latin",
                "source": "brighter_eng",
            }
        )
    eng_df = pd.DataFrame(eng_rows)
    if len(eng_df) > max_eng_samples:
        eng_df = eng_df.sample(n=max_eng_samples, random_state=seed)
    rows.extend(eng_df.to_dict(orient="records"))

    df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["dedup_key", "label"])
        .reset_index(drop=True)
    )
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["label"]
    )
    meta = {
        "lid_view_version": lid_view["view_version"],
        "ba_eligible_before_dedup": lid_view["eligible_before_dedup"],
        "ba_eligible_after_dedup": lid_view["eligible_after_dedup"],
        "ba_excluded_reasons": lid_view["excluded_reasons"],
        "ba_conflicting_language_keys": lid_view["conflicting_language_keys"],
        "unsupported_devanagari_reserved_for_gate": unsupported_reserved,
        "rejection_gate_default_thresholds_unset": LIDRejectionGate().min_max_prob
        is None,
    }
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), meta


def _run_lid_benchmark() -> dict[str, Any]:
    print(
        f"[{_now_ist()}] Multilingual LID: Bhasha-Abhijnaanam (hi/gu native+romanized) + BRIGHTER (en)..."
    )
    ba_raw = json.loads(
        (
            ML_ROOT
            / "data"
            / "external"
            / "bhasha_abhijnaanam"
            / "bhasha-abhijnaanam.json"
        ).read_text(encoding="utf-8")
    )["data"]
    eng_tr = pd.read_parquet(
        ML_ROOT
        / "data"
        / "external"
        / "brighter"
        / "eng"
        / "train-00000-of-00001.parquet"
    )
    eng_te = pd.read_parquet(
        ML_ROOT
        / "data"
        / "external"
        / "brighter"
        / "eng"
        / "test-00000-of-00001.parquet"
    )
    eng_texts = (
        pd.concat([eng_tr["text"], eng_te["text"]], ignore_index=True)
        .astype(str)
        .tolist()
    )
    train_df, test_df, lid_meta = prepare_lid_splits(ba_raw, eng_texts, seed=SEED)
    df = pd.concat([train_df, test_df], ignore_index=True)
    labels = ["en", "hi", "gu", "hi-Latn", "gu-Latn"]

    # 1. Existing pure-stdlib heuristic LID evaluation (zero training!)
    heur_preds: list[str] = []
    for txt in test_df["text"]:
        scripts = detect_scripts(txt)
        lang_pred, _unc, _reason = detect_language_conservative(txt, scripts=scripts)
        heur_preds.append(lang_pred)
    y_te = test_df["label"].tolist()
    heur_acc = float(accuracy_score(y_te, heur_preds))
    heur_per_cls: dict[str, Any] = {}
    for cls in labels:
        m = [yt == cls for yt in y_te]
        n_c = sum(m)
        ok_c = sum(
            1
            for yt, yp in zip(y_te, heur_preds, strict=True)
            if yt == cls and yp == cls
        )
        unc_c = sum(
            1
            for yt, yp in zip(y_te, heur_preds, strict=True)
            if yt == cls and yp in ("und", "mul")
        )
        heur_per_cls[cls] = {
            "n": n_c,
            "recall": round(ok_c / max(n_c, 1), 4),
            "abstention_rate_und_mul": round(unc_c / max(n_c, 1), 4),
        }

    # 2. Trained char n-gram TF-IDF + LogisticRegression LID baseline (fit strictly on train_df!)
    lid_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=80000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(C=3.0, max_iter=500, solver="lbfgs")),
        ]
    )
    lid_pipe.fit(train_df["text"], train_df["label"])
    proba = lid_pipe.predict_proba(test_df["text"])
    cls_order = list(lid_pipe.named_steps["clf"].classes_)
    pred_idx = proba.argmax(axis=1)
    y_pred = [cls_order[i] for i in pred_idx]
    max_p = proba.max(axis=1)

    # Evaluate native vs Romanized separately
    is_rom = test_df["label"].isin(["en", "hi-Latn", "gu-Latn"]).to_numpy()
    is_nat = test_df["label"].isin(["hi", "gu"]).to_numpy()
    per_cls: dict[str, Any] = {}
    for cls in labels:
        y_bin = [1 if yt == cls else 0 for yt in y_te]
        p_bin = [1 if yp == cls else 0 for yp in y_pred]
        per_cls[cls] = {
            "n": int(sum(y_bin)),
            "precision": round(
                float(precision_score(y_bin, p_bin, zero_division=0)), 4
            ),
            "recall": round(float(recall_score(y_bin, p_bin, zero_division=0)), 4),
            "f1": round(float(f1_score(y_bin, p_bin, zero_division=0)), 4),
        }

    # Low-confidence fallback check (conf >= 0.60)
    accepted = max_p >= 0.60
    y_te_arr = np.array(y_te)
    y_pr_arr = np.array(y_pred)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    lid_path = ART_DIR / "lid_char_tfidf_logreg.joblib"
    joblib.dump(
        {"pipeline": lid_pipe, "classes": cls_order, "labels": labels}, lid_path
    )
    t_lat = time.perf_counter()
    for _ in range(50):
        lid_pipe.predict_proba([test_df["text"].iloc[0]])
    lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    # Unsupported-language spot check (Gujarati-English / code-mixed / emoji / empty)
    fallback_checks = []
    for sample in (
        "",
        "😀🎉",
        "आज bahut happy hu!",
        "aaje office ma khub kaam hatu very tired",
        "Bonjour tout le monde",
    ):
        ps = lid_pipe.predict_proba([build_text_record_view(sample).model_input_text])[
            0
        ]
        bi = int(ps.argmax())
        fallback_checks.append(
            {
                "input": sample,
                "top_label": cls_order[bi],
                "confidence": round(float(ps[bi]), 4),
                "low_conf_fallback_lt_0_60": bool(ps[bi] < 0.60),
            }
        )

    return {
        "n_total": len(df),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "preprocessing_audit": lid_meta,
        "class_distribution": {c: int((df["label"] == c).sum()) for c in labels},
        "source_caveat": "en rows come from BRIGHTER eng while hi/gu native+romanized come from Bhasha-Abhijnaanam; cross-corpus domain cue may inflate en separability.",
        "heuristic_conservative_lid": {
            "accuracy": round(heur_acc, 4),
            "per_class": heur_per_cls,
        },
        "char_tfidf_logreg_lid": {
            "overall_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "overall_macro_f1": round(
                float(f1_score(y_te, y_pred, labels=labels, average="macro")), 4
            ),
            "native_script_accuracy": round(
                float(accuracy_score(y_te_arr[is_nat], y_pr_arr[is_nat])), 4
            ),
            "romanized_and_en_accuracy": round(
                float(accuracy_score(y_te_arr[is_rom], y_pr_arr[is_rom])), 4
            ),
            "per_class": per_cls,
            "confusion_matrix_labels": labels,
            "confusion_matrix": confusion_matrix(y_te, y_pred, labels=labels).tolist(),
            "low_conf_0_60_coverage": round(float(accepted.mean()), 4),
            "low_conf_0_60_selective_acc": round(
                float(accuracy_score(y_te_arr[accepted], y_pr_arr[accepted])), 4
            ),
            "unsupported_and_codemixed_spot_checks": fallback_checks,
        },
        "artifact": {
            "path": str(lid_path.relative_to(ML_ROOT)),
            "size_bytes": lid_path.stat().st_size,
            "latency_single_ms": round(lat_ms, 3),
        },
    }


def prepare_brighter_splits(
    tr_df: pd.DataFrame,
    dv_df: pd.DataFrame,
    te_df: pd.DataFrame,
    *,
    label_cols: tuple[str, ...] = EMOTION_LABELS,
) -> dict[str, Any]:
    """Clean BRIGHTER train/dev/test via `analyze_and_clean_brighter_split()` without mutating raw inputs.

    Guarantees:
        - Exact intra-split duplicates collapsed (removes 50% dev/test duplication!).
        - Conflicting-label duplicate annotations RETAINED and flagged `has_label_conflict=True`.
        - Unannotated all-NaN columns (e.g. English `disgust`) masked via `supported_label_mask` (NEVER 0!).
        - Clean evaluation `dev` and `test` exclude rows whose `multilingual_dedup_key` overlaps train.
        - Raw official DataFrames remain completely unmodified.
    """
    r_tr = analyze_and_clean_brighter_split(tr_df, label_cols=label_cols)
    tr_keys = set(r_tr["clean_df"]["dedup_key"])
    r_dv = analyze_and_clean_brighter_split(
        dv_df, label_cols=label_cols, train_keys=tr_keys
    )
    r_te = analyze_and_clean_brighter_split(
        te_df, label_cols=label_cols, train_keys=tr_keys
    )

    annotated_labels = [
        lbl
        for lbl in label_cols
        if r_tr["supported_label_mask"].get(lbl, False)
        and r_dv["supported_label_mask"].get(lbl, False)
        and r_te["supported_label_mask"].get(lbl, False)
    ]
    unannotated_labels = [lbl for lbl in label_cols if lbl not in annotated_labels]

    tr_c = (
        r_tr["clean_df"]
        .dropna(subset=annotated_labels)
        .rename(columns={"model_input_text": "text_norm"})
        .reset_index(drop=True)
    )
    dv_c = (
        r_dv["clean_df"]
        .loc[~r_dv["clean_df"]["in_train_overlap"]]
        .dropna(subset=annotated_labels)
        .rename(columns={"model_input_text": "text_norm"})
        .reset_index(drop=True)
    )
    te_c = (
        r_te["clean_df"]
        .loc[~r_te["clean_df"]["in_train_overlap"]]
        .dropna(subset=annotated_labels)
        .rename(columns={"model_input_text": "text_norm"})
        .reset_index(drop=True)
    )
    # Sanity check: clean eval keys have zero overlap with train keys using multilingual_dedup_key
    assert not ({multilingual_dedup_key(t) for t in te_c["text_norm"]} & tr_keys), (
        "Train/test overlap leaked into clean BRIGHTER test split!"
    )
    assert not ({multilingual_dedup_key(t) for t in dv_c["text_norm"]} & tr_keys), (
        "Train/dev overlap leaked into clean BRIGHTER dev split!"
    )
    return {
        "train_df": tr_c,
        "dev_df": dv_c,
        "test_df": te_c,
        "annotated_labels": annotated_labels,
        "unannotated_labels": unannotated_labels,
        "supported_label_mask": r_tr["supported_label_mask"],
        "audit": {
            "train": {k: v for k, v in r_tr.items() if k != "clean_df"},
            "dev": {k: v for k, v in r_dv.items() if k != "clean_df"},
            "test": {k: v for k, v in r_te.items() if k != "clean_df"},
        },
        "exact_train_test_text_overlap_excluded": int(
            r_te["clean_df"]["in_train_overlap"].sum()
        ),
        "exact_train_dev_text_overlap_excluded": int(
            r_dv["clean_df"]["in_train_overlap"].sum()
        ),
    }


def _run_brighter_emotion(lang: str) -> dict[str, Any]:
    print(f"[{_now_ist()}] BRIGHTER emotion multilabel baseline for lang={lang}...")
    base = ML_ROOT / "data" / "external" / "brighter" / lang
    tr = pd.read_parquet(base / "train-00000-of-00001.parquet")
    dv = pd.read_parquet(base / "dev-00000-of-00001.parquet")
    te = pd.read_parquet(base / "test-00000-of-00001.parquet")

    prep = prepare_brighter_splits(tr, dv, te, label_cols=EMOTION_LABELS)
    tr_c = prep["train_df"]
    dv_c = prep["dev_df"]
    te_c = prep["test_df"]
    annotated_labels = prep["annotated_labels"]
    unannotated_labels = prep["unannotated_labels"]
    dup_overlap = prep["exact_train_test_text_overlap_excluded"]

    y_tr = tr_c[annotated_labels].to_numpy(dtype=np.int8)
    y_dv = dv_c[annotated_labels].to_numpy(dtype=np.int8)
    y_te = te_c[annotated_labels].to_numpy(dtype=np.int8)

    feats = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    pipe = Pipeline(
        [
            ("tfidf", feats),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=2.0, class_weight="balanced", max_iter=500, solver="lbfgs"
                    )
                ),
            ),
        ]
    )
    pipe.fit(tr_c["text_norm"], y_tr)
    p_dv = pipe.predict_proba(dv_c["text_norm"])
    p_te = pipe.predict_proba(te_c["text_norm"])

    # Tune per-label thresholds strictly on dev split (never on test!)
    best_thrs = np.full(len(annotated_labels), 0.5, dtype=np.float64)
    for j in range(len(annotated_labels)):
        best_f1 = -1.0
        for thr in np.linspace(0.25, 0.75, 21):
            f = f1_score(
                y_dv[:, j], (p_dv[:, j] >= thr).astype(np.int8), zero_division=0
            )
            if f > best_f1:
                best_f1 = f
                best_thrs[j] = thr

    yhat_te = (p_te >= best_thrs[None, :]).astype(np.int8)
    per_label: dict[str, Any] = {}
    for j, lbl in enumerate(annotated_labels):
        per_label[lbl] = {
            "train_pos": int(y_tr[:, j].sum()),
            "test_pos": int(y_te[:, j].sum()),
            "dev_threshold": round(float(best_thrs[j]), 3),
            "precision": round(
                float(precision_score(y_te[:, j], yhat_te[:, j], zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_te[:, j], yhat_te[:, j], zero_division=0)), 4
            ),
            "f1": round(float(f1_score(y_te[:, j], yhat_te[:, j], zero_division=0)), 4),
            "ece": round(_ece_binary(y_te[:, j], p_te[:, j]), 4),
        }

    art_path = ART_DIR / f"brighter_{lang}_tfidf_ovr.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "labels": annotated_labels,
            "unannotated_labels": unannotated_labels,
            "thresholds": best_thrs.tolist(),
        },
        art_path,
    )
    t_lat = time.perf_counter()
    for _ in range(50):
        pipe.predict_proba([te_c["text_norm"].iloc[0]])
    lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    return {
        "language": lang,
        "annotated_labels": annotated_labels,
        "unannotated_labels": unannotated_labels,
        "n_train": len(tr_c),
        "n_dev": len(dv_c),
        "n_test_raw": len(te),
        "n_test_clean": len(te_c),
        "exact_train_test_text_overlap_excluded": dup_overlap,
        "macro_f1": round(
            float(f1_score(y_te, yhat_te, average="macro", zero_division=0)), 4
        ),
        "micro_f1": round(
            float(f1_score(y_te, yhat_te, average="micro", zero_division=0)), 4
        ),
        "macro_f1_at_0_50": round(
            float(
                f1_score(
                    y_te,
                    (p_te >= 0.5).astype(np.int8),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "mean_ece": round(float(np.mean([v["ece"] for v in per_label.values()])), 4),
        "per_label": per_label,
        "artifact": {
            "path": str(art_path.relative_to(ML_ROOT)),
            "size_bytes": art_path.stat().st_size,
            "latency_single_ms": round(lat_ms, 3),
        },
    }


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
    lid_res = _run_lid_benchmark()
    eng_res = _run_brighter_emotion("eng")
    hin_res = _run_brighter_emotion("hin")
    elapsed = time.perf_counter() - t0

    summary = {
        "phase": "01.4.9_multilingual",
        "start_ist": start_ist,
        "end_ist": _now_ist(),
        "elapsed_seconds": round(elapsed, 2),
        "device": "CPU (lightweight TF-IDF + LogReg baselines)",
        "lid_benchmark": lid_res,
        "emotion_baselines": {
            "eng": eng_res,
            "hin": hin_res,
            "gu": "NO_OPEN_HUMAN_LABELED_EMOTION_DATASET_VERIFIED_LOCALLY (do NOT extrapolate from eng/hin)",
            "hi-Latn": "NO_LOCAL_LABELED_EMOTION_DATASET_VERIFIED (SemEval-2024 Task 10 requires external download/license check)",
            "gu-Latn": "NO_OPEN_HUMAN_LABELED_EMOTION_DATASET_VERIFIED",
        },
        "limitations": [
            "LID English class comes from BRIGHTER eng while hi/gu come from Bhasha-Abhijnaanam.",
            "Code-mixed Hinglish/Gujlish sentences require token-level or multilingual transformer models for robust handling.",
            "BRIGHTER TF-IDF baselines serve as fast lexical lower bounds; multilingual transformer fine-tuning is queued for GPU after CPC18 completes.",
        ],
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXP_DIR / "multilingual_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== MULTILINGUAL BASELINES DONE: {elapsed:.2f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
