"""End-to-end GoEmotions Multi-Label Emotion Training & Evaluation Pipeline (P2–P4/P6).

Uses existing verified `src.data.goemotions_loader` (Unicode NFC, zero raw TSV mutation).
Preserves all 28 multi-label emotions (no collapsing, no single-label softmax).
Optimizes thresholds strictly on clean dev (`5,311` rows) and runs the sealed
clean test evaluation (`5,311` rows) EXACTLY ONCE with a persistent receipt.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from src.data.goemotions_loader import GoEmotionsDataset, load_goemotions_splits

ML_ROOT = Path(__file__).resolve().parent.parent
REP_DIR = ML_ROOT / "reports" / "goemotions"
ART_BASE = ML_ROOT / "artifacts" / "goemotions_multilabel"
BASE_ART_DIR = ART_BASE / "baseline_v1"
DISTIL_ART_DIR = ART_BASE / "distilbert_v1"
ROBERTA_ART_DIR = ART_BASE / "roberta_v1"
RECEIPT_PATH = REP_DIR / "SEALED_TEST_RECEIPT.json"

RANDOM_SEED = 42
MAX_SEQ_LEN = 80  # EDA verified train word max=33, p99=27 -> 80 tokens covers >99.9% incl. emojis/subwords


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _log(stage: str, msg: str) -> None:
    print(f"[{_utc_now()}] [goemotions:{stage}] {msg}", flush=True)


def _seed_all(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: float | np.ndarray = 0.5,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(y_prob, dtype=np.float64)
    if isinstance(thresholds, np.ndarray):
        y_pred = (p >= thresholds.reshape(1, -1)).astype(np.int32)
        thr_desc = "per_label"
    else:
        y_pred = (p >= float(thresholds)).astype(np.int32)
        thr_desc = round(float(thresholds), 3)

    # Average precision per label (only labels with >= 1 positive in slice)
    ap_vals = []
    for j in range(y.shape[1]):
        if np.any(y[:, j] == 1):
            ap_vals.append(float(average_precision_score(y[:, j], p[:, j])))
    ap_macro = float(np.mean(ap_vals)) if ap_vals else 0.0
    ap_micro = (
        float(average_precision_score(y.ravel(), p.ravel())) if np.any(y == 1) else 0.0
    )

    # BCE loss
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))

    return {
        "threshold": thr_desc,
        "micro_f1": round(
            float(f1_score(y, y_pred, average="micro", zero_division=0)), 6
        ),
        "macro_f1": round(
            float(f1_score(y, y_pred, average="macro", zero_division=0)), 6
        ),
        "weighted_f1": round(
            float(f1_score(y, y_pred, average="weighted", zero_division=0)), 6
        ),
        "micro_precision": round(
            float(precision_score(y, y_pred, average="micro", zero_division=0)), 6
        ),
        "macro_precision": round(
            float(precision_score(y, y_pred, average="macro", zero_division=0)), 6
        ),
        "micro_recall": round(
            float(recall_score(y, y_pred, average="micro", zero_division=0)), 6
        ),
        "macro_recall": round(
            float(recall_score(y, y_pred, average="macro", zero_division=0)), 6
        ),
        "hamming_loss": round(float(hamming_loss(y, y_pred)), 6),
        "subset_accuracy": round(float(accuracy_score(y, y_pred)), 6),
        "avg_precision_macro": round(ap_macro, 6),
        "avg_precision_micro": round(ap_micro, 6),
        "bce_loss": round(bce, 6),
        "avg_predicted_labels": round(float(np.mean(y_pred.sum(axis=1))), 4),
    }


def optimize_thresholds_on_dev(
    y_dev: np.ndarray,
    p_dev: np.ndarray,
    *,
    min_support: int = 25,
) -> dict[str, Any]:
    """Optimize global & bounded per-label thresholds strictly on clean dev split."""
    grid = np.linspace(0.10, 0.70, 61)
    curve = []
    best_g_thr = 0.5
    best_g_score = -1.0
    for t in grid:
        yp = (p_dev >= t).astype(np.int32)
        mi = float(f1_score(y_dev, yp, average="micro", zero_division=0))
        ma = float(f1_score(y_dev, yp, average="macro", zero_division=0))
        # Balanced selection maximizing mean(micro, macro) F1
        comb = 0.5 * mi + 0.5 * ma
        curve.append(
            {
                "threshold": round(float(t), 3),
                "micro_f1": round(mi, 5),
                "macro_f1": round(ma, 5),
            }
        )
        if comb > best_g_score:
            best_g_score = comb
            best_g_thr = float(t)

    # Per-label thresholds ONLY where dev support >= min_support (else fallback to global!)
    per_label = np.full(y_dev.shape[1], best_g_thr, dtype=np.float64)
    tuned_count = 0
    for j in range(y_dev.shape[1]):
        supp = int(np.sum(y_dev[:, j] == 1))
        if supp < min_support:
            continue
        best_lt = best_g_thr
        best_lf1 = float(
            f1_score(
                y_dev[:, j],
                (p_dev[:, j] >= best_g_thr).astype(np.int32),
                zero_division=0,
            )
        )
        for t in np.linspace(0.10, 0.80, 71):
            lf1 = float(
                f1_score(
                    y_dev[:, j], (p_dev[:, j] >= t).astype(np.int32), zero_division=0
                )
            )
            if (
                lf1 > best_lf1 + 0.005
            ):  # small margin to avoid overfitting tiny dev bumps
                best_lf1 = lf1
                best_lt = float(t)
        per_label[j] = best_lt
        tuned_count += 1

    m_05 = compute_multilabel_metrics(y_dev, p_dev, 0.5)
    m_glob = compute_multilabel_metrics(y_dev, p_dev, best_g_thr)
    m_per = compute_multilabel_metrics(y_dev, p_dev, per_label)

    # Choose best strategy by mean(micro_f1, macro_f1)
    def _sel(m: dict[str, Any]) -> float:
        return 0.5 * float(m["micro_f1"]) + 0.5 * float(m["macro_f1"])

    opts = [
        ("fixed_0.5", 0.5, m_05),
        ("global", best_g_thr, m_glob),
        ("per_label", per_label, m_per),
    ]
    chosen_mode, _chosen_thr, chosen_metrics = max(opts, key=lambda x: _sel(x[2]))
    return {
        "chosen_mode": chosen_mode,
        "global_threshold": round(best_g_thr, 3),
        "per_label_thresholds": [round(float(v), 3) for v in per_label],
        "tuned_label_count": tuned_count,
        "min_support": min_support,
        "dev_metrics_0.5": m_05,
        "dev_metrics_global": m_glob,
        "dev_metrics_per_label": m_per,
        "chosen_dev_metrics": chosen_metrics,
        "threshold_curve": curve,
    }


def _clean_slices(
    ds: GoEmotionsDataset,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray, list[str], np.ndarray]:
    tr_x = ds.train.df["text_normalized"].tolist()
    tr_y = ds.train.y_multihot.astype(np.float32)
    dv_mask = ds.dev.df["is_clean_eval"].to_numpy()
    dv_x = ds.dev.df.loc[dv_mask, "text_normalized"].tolist()
    dv_y = ds.dev.y_multihot[dv_mask].astype(np.float32)
    te_mask = ds.test.df["is_clean_eval"].to_numpy()
    te_x = ds.test.df.loc[te_mask, "text_normalized"].tolist()
    te_y = ds.test.y_multihot[te_mask].astype(np.float32)
    return tr_x, tr_y, dv_x, dv_y, te_x, te_y


def run_baselines(ds: GoEmotionsDataset) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Train Models A–D on train (`43,410`) and evaluate strictly on clean dev (`5,311`)."""
    REP_DIR.mkdir(parents=True, exist_ok=True)
    BASE_ART_DIR.mkdir(parents=True, exist_ok=True)
    tr_x, tr_y, dv_x, dv_y, _, _ = _clean_slices(ds)
    tr_y_int = tr_y.astype(np.int32)
    dv_y_int = dv_y.astype(np.int32)

    rows: list[dict[str, Any]] = []
    dev_preds: dict[str, np.ndarray] = {}

    # Model A: training-label-frequency prior baseline
    t0 = time.perf_counter()
    priors = tr_y.mean(axis=0, keepdims=True)
    p_freq = np.repeat(priors, len(dv_y), axis=0)
    m_a = compute_multilabel_metrics(dv_y_int, p_freq, 0.5)
    m_a.update(
        {
            "model": "freq_prior_baseline",
            "family": "Baseline",
            "train_sec": round(time.perf_counter() - t0, 2),
        }
    )
    rows.append(m_a)
    dev_preds["freq_prior_baseline"] = p_freq.astype(np.float32)
    _log(
        "baseline",
        f"freq_prior: micro_f1={m_a['micro_f1']:.4f} macro_f1={m_a['macro_f1']:.4f} ap_macro={m_a['avg_precision_macro']:.4f}",
    )

    # Vectorizers fit strictly on TRAIN ONLY (preserve punctuation/negation/contractions!)
    t_vec = time.perf_counter()
    vec_word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        max_features=50_000,
        token_pattern=r"(?u)\b\w+\b|[!?]+",
        lowercase=True,
    )
    Xtr_w = vec_word.fit_transform(tr_x)
    Xdv_w = vec_word.transform(dv_x)

    vec_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.98,
        sublinear_tf=True,
        max_features=60_000,
        lowercase=True,
    )
    Xtr_c = vec_char.fit_transform(tr_x)
    Xdv_c = vec_char.transform(dv_x)
    Xtr_wc = hstack([Xtr_w, Xtr_c]).tocsr()
    Xdv_wc = hstack([Xdv_w, Xdv_c]).tocsr()
    _log(
        "baseline",
        f"tfidf built in {time.perf_counter() - t_vec:.1f}s (word={Xtr_w.shape[1]}, char={Xtr_c.shape[1]})",
    )

    best_base_name = ""
    best_base_score = -1.0
    best_base_bundle: dict[str, Any] | None = None

    def _try_clf(
        name: str,
        family: str,
        clf: Any,
        Xtr: Any,
        Xdv: Any,
        vec_kind: str,
        params: dict[str, Any],
    ) -> None:
        nonlocal best_base_name, best_base_score, best_base_bundle
        t0 = time.perf_counter()
        clf.fit(Xtr, tr_y_int)
        p_dv = clf.predict_proba(Xdv).astype(np.float32)
        dur = round(time.perf_counter() - t0, 2)
        m_05 = compute_multilabel_metrics(dv_y_int, p_dv, 0.5)
        thr_info = optimize_thresholds_on_dev(dv_y_int, p_dv)
        m_opt = thr_info["chosen_dev_metrics"]
        rec = dict(m_opt)
        rec.update(
            {
                "model": name,
                "family": family,
                "micro_f1_05": m_05["micro_f1"],
                "macro_f1_05": m_05["macro_f1"],
                "opt_mode": thr_info["chosen_mode"],
                "global_thr": thr_info["global_threshold"],
                "train_sec": dur,
                "params": json.dumps(params),
            }
        )
        rows.append(rec)
        dev_preds[name] = p_dv
        score = 0.5 * float(m_opt["micro_f1"]) + 0.5 * float(m_opt["macro_f1"])
        _log(
            "baseline",
            f"{name}: micro={m_opt['micro_f1']:.4f} macro={m_opt['macro_f1']:.4f} ap_macro={m_opt['avg_precision_macro']:.4f} ({dur}s, thr={thr_info['chosen_mode']})",
        )
        if score > best_base_score:
            best_base_score = score
            best_base_name = name
            best_base_bundle = {
                "model_name": name,
                "vec_kind": vec_kind,
                "vec_word": vec_word,
                "vec_char": vec_char if vec_kind == "word_char" else None,
                "classifier": clf,
                "labels": list(ds.labels),
                "thresholds": thr_info,
            }

    # Model B: Word TF-IDF + OvR LogReg (C sweep + balanced check)
    for C in (0.5, 1.0, 2.0, 4.0):
        clf = OneVsRestClassifier(
            LogisticRegression(C=C, max_iter=500, solver="lbfgs"),
            n_jobs=min(8, max(1, (os.cpu_count() or 4) - 2)),
        )
        _try_clf(
            f"tfidf_word_ovr_lr_C{C}",
            "TFIDF_LogReg",
            clf,
            Xtr_w,
            Xdv_w,
            "word",
            {"C": C, "class_weight": None},
        )

    clf_bal = OneVsRestClassifier(
        LogisticRegression(
            C=1.0, max_iter=500, class_weight="balanced", solver="lbfgs"
        ),
        n_jobs=min(8, max(1, (os.cpu_count() or 4) - 2)),
    )
    _try_clf(
        "tfidf_word_ovr_lr_C1.0_bal",
        "TFIDF_LogReg",
        clf_bal,
        Xtr_w,
        Xdv_w,
        "word",
        {"C": 1.0, "class_weight": "balanced"},
    )

    # Model C: Word+Char TF-IDF + OvR LogReg
    for C in (2.0, 4.0):
        clf_wc = OneVsRestClassifier(
            LogisticRegression(C=C, max_iter=500, solver="lbfgs"),
            n_jobs=min(8, max(1, (os.cpu_count() or 4) - 2)),
        )
        _try_clf(
            f"tfidf_wordchar_ovr_lr_C{C}",
            "TFIDF_WordChar_LogReg",
            clf_wc,
            Xtr_wc,
            Xdv_wc,
            "word_char",
            {"C": C, "class_weight": None},
        )

    # Model D: Word+Char TF-IDF + Calibrated LinearSVC
    clf_svc = OneVsRestClassifier(
        CalibratedClassifierCV(
            LinearSVC(C=0.5, random_state=RANDOM_SEED), cv=3, method="sigmoid"
        ),
        n_jobs=min(8, max(1, (os.cpu_count() or 4) - 2)),
    )
    _try_clf(
        "tfidf_wordchar_calibrated_svc",
        "TFIDF_LinearSVC",
        clf_svc,
        Xtr_wc,
        Xdv_wc,
        "word_char",
        {"C": 0.5, "cal_cv": 3},
    )

    # Save best baseline artifact atomically
    if best_base_bundle is not None:
        tmp_p = BASE_ART_DIR / "model.joblib.tmp"
        final_p = BASE_ART_DIR / "model.joblib"
        joblib.dump(best_base_bundle, tmp_p, compress=3)
        tmp_p.replace(final_p)
        _atomic_json(
            BASE_ART_DIR / "metadata.json",
            {
                "model_name": best_base_name,
                "model_version": "1.0.0",
                "model_sha256": _sha256_file(final_p),
                "model_size_mb": round(final_p.stat().st_size / 1048576, 3),
                "labels": list(ds.labels),
                "thresholds": best_base_bundle["thresholds"],
                "created_at_utc": _utc_now(),
            },
        )
        np.save(REP_DIR / "dev_pred_best_baseline.npy", dev_preds[best_base_name])

    df_b = (
        pd.DataFrame(rows)
        .sort_values("macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    df_b.to_csv(REP_DIR / "BASELINE_COMPARISON.csv", index=False)
    _log("baseline", f"BEST={best_base_name} saved to {BASE_ART_DIR / 'model.joblib'}")
    return df_b, dev_preds


def train_transformer(
    ds: GoEmotionsDataset,
    *,
    model_name: str,
    save_dir: Path,
    run_tag: str,
    epochs: int = 4,
    lr: float = 2e-5,
    batch_size: int = 32,
    grad_accum: int = 1,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.08,
    max_length: int = MAX_SEQ_LEN,
    use_pos_weight: bool = False,
    pos_weight_cap: float = 8.0,
    patience: int = 2,
) -> dict[str, Any]:
    """Fine-tune a Hugging Face encoder on GoEmotions (28-label BCEWithLogitsLoss) with safetensors."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    _seed_all(RANDOM_SEED)
    save_dir.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = (
        torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    )
    _log(
        run_tag,
        f"model={model_name} device={device} amp={amp_dtype} epochs={epochs} lr={lr} bs={batch_size}x{grad_accum} max_len={max_length} pos_weight={use_pos_weight}",
    )

    tr_x, tr_y, dv_x, dv_y, _, _ = _clean_slices(ds)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    class _TextDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray) -> None:
            self.enc = tokenizer(
                texts, truncation=True, max_length=max_length, padding=False
            )
            self.labels = labels

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {
                "input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_l = max(len(b["input_ids"]) for b in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
        labels = torch.tensor(
            np.stack([b["labels"] for b in batch]), dtype=torch.float32
        )
        for i, b in enumerate(batch):
            ln = len(b["input_ids"])
            input_ids[i, :ln] = torch.tensor(b["input_ids"], dtype=torch.long)
            attn_mask[i, :ln] = torch.tensor(b["attention_mask"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    tr_ds = _TextDataset(tr_x, tr_y)
    dv_ds = _TextDataset(dv_x, dv_y)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    dv_loader = DataLoader(
        dv_ds,
        batch_size=min(128, batch_size * 4),
        shuffle=False,
        collate_fn=_collate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    id2label = {i: lbl for i, lbl in enumerate(ds.labels)}
    label2id = {lbl: i for i, lbl in enumerate(ds.labels)}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(ds.labels),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    pos_weight_tensor = None
    if use_pos_weight:
        pos_cnt = np.maximum(tr_y.sum(axis=0), 1.0)
        neg_cnt = len(tr_y) - pos_cnt
        pw = np.clip(np.sqrt(neg_cnt / pos_cnt), 1.0, pos_weight_cap)
        pos_weight_tensor = torch.tensor(pw, dtype=torch.float32, device=device)

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_dev_probs = None
    best_epoch = 0
    bad_epochs = 0
    t_total = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        tr_loss_sum = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tr_loader, start=1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                out = model(input_ids=ids, attention_mask=mask)
                loss = criterion(out.logits, lbls) / grad_accum

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            tr_loss_sum += float(loss.item()) * grad_accum * len(lbls)
            seen += len(lbls)

            if step % grad_accum == 0 or step == len(tr_loader):
                if use_fp16:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ep_train_s = time.perf_counter() - t_ep
        sps = seen / max(ep_train_s, 1e-6)

        # Clean dev eval
        model.eval()
        dv_probs_list = []
        dv_loss_sum = 0.0
        with torch.no_grad():
            for batch in dv_loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type == "cuda"),
                ):
                    out = model(input_ids=ids, attention_mask=mask)
                    dv_loss_sum += float(criterion(out.logits, lbls).item()) * len(lbls)
                dv_probs_list.append(torch.sigmoid(out.logits.float()).cpu().numpy())
        dv_probs = np.vstack(dv_probs_list).astype(np.float32)
        dv_loss = dv_loss_sum / len(dv_y)
        tr_loss = tr_loss_sum / len(tr_y)

        m_05 = compute_multilabel_metrics(dv_y.astype(np.int32), dv_probs, 0.5)
        comb = 0.5 * float(m_05["micro_f1"]) + 0.5 * float(m_05["macro_f1"])
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        )
        cur_lr = float(optimizer.param_groups[0]["lr"])

        ep_rec = {
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "dev_loss": round(dv_loss, 5),
            "dev_micro_f1_05": m_05["micro_f1"],
            "dev_macro_f1_05": m_05["macro_f1"],
            "dev_ap_macro": m_05["avg_precision_macro"],
            "lr": round(cur_lr, 8),
            "samples_per_sec": round(sps, 1),
            "epoch_sec": round(ep_train_s, 1),
            "peak_vram_mb": peak_vram,
        }
        history.append(ep_rec)
        rem_ep = epochs - ep
        _log(
            run_tag,
            f"ep={ep}/{epochs} tr_loss={tr_loss:.4f} dv_loss={dv_loss:.4f} "
            f"micro={m_05['micro_f1']:.4f} macro={m_05['macro_f1']:.4f} "
            f"sps={sps:.0f} vram={peak_vram}MB eta={rem_ep * (ep_train_s / 60.0):.1f}m",
        )

        if comb > best_score:
            best_score = comb
            best_epoch = ep
            best_dev_probs = dv_probs
            bad_epochs = 0
            model.save_pretrained(save_dir, safe_serialization=True)
            tokenizer.save_pretrained(save_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                _log(run_tag, f"early stopping at epoch {ep} (best_ep={best_epoch})")
                break

    total_s = round(time.perf_counter() - t_total, 2)
    assert best_dev_probs is not None
    thr_info = optimize_thresholds_on_dev(dv_y.astype(np.int32), best_dev_probs)
    np.save(REP_DIR / f"dev_pred_{run_tag}.npy", best_dev_probs)

    meta = {
        "run_tag": run_tag,
        "model_name": model_name,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "max_length": max_length,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "use_pos_weight": use_pos_weight,
        "total_train_sec": total_s,
        "peak_vram_mb": max((h["peak_vram_mb"] for h in history), default=0.0),
        "history": history,
        "thresholds": thr_info,
        "labels": list(ds.labels),
        "created_at_utc": _utc_now(),
    }
    weights_p = save_dir / "model.safetensors"
    if weights_p.exists():
        meta["weights_sha256"] = _sha256_file(weights_p)
        meta["weights_size_mb"] = round(weights_p.stat().st_size / 1048576, 2)
    _atomic_json(save_dir / "metadata.json", meta)

    del model, optimizer, scheduler, tr_loader, dv_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m_opt = thr_info["chosen_dev_metrics"]
    _log(
        run_tag,
        f"FINISHED best_ep={best_epoch} opt_mode={thr_info['chosen_mode']} micro={m_opt['micro_f1']:.4f} macro={m_opt['macro_f1']:.4f} ap_macro={m_opt['avg_precision_macro']:.4f} ({total_s}s)",
    )
    return meta


def predict_transformer_dir(
    model_dir: Path,
    texts: list[str],
    max_length: int = MAX_SEQ_LEN,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Load saved safetensors transformer and return (probs, latency_ms_total)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    mdl.eval()

    enc = tok(
        texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt"
    )
    n = len(texts)
    outs = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            ids = enc["input_ids"][start : start + batch_size].to(device)
            mask = enc["attention_mask"][start : start + batch_size].to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                logits = mdl(input_ids=ids, attention_mask=mask).logits
            outs.append(torch.sigmoid(logits.float()).cpu().numpy())
    ms = (time.perf_counter() - t0) * 1000.0
    del mdl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(outs).astype(np.float32), ms


_BASELINE_HISTORICAL_SHA256 = (
    "5ed67f9dd28cfa1ae609233f2b53724535ce7a566191ee006526f5b92bc765ad"
)


def load_verified_baseline_bundle(
    model_path: Path | None = None,
    *,
    expected_sha256: str = _BASELINE_HISTORICAL_SHA256,
    allowed_roots: tuple[Path, ...] | None = None,
) -> dict[str, Any]:
    """Verify baseline SHA-256 BEFORE calling joblib.load (never deserializes untrusted bytes)."""
    from src.models.registry import verify_artifact_file

    target = model_path or (BASE_ART_DIR / "model.joblib")
    roots = allowed_roots or (ART_BASE,)
    canonical = verify_artifact_file(
        target,
        allowed_roots=roots,
        expected_sha256=expected_sha256,
        allowed_serializers=frozenset({".joblib"}),
    )
    return joblib.load(canonical)


def evaluate_sealed_test_once(
    ds: GoEmotionsDataset,
    champion_dir: Path,
    champion_tag: str,
    model_comparison_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run the GoEmotions clean sealed test evaluation (`5,311` rows) EXACTLY ONCE."""
    if RECEIPT_PATH.exists():
        _log("sealed_test", "SKIPPED_ALREADY_EVALUATED (receipt exists)")
        return json.loads((REP_DIR / "TEST_METRICS.json").read_text(encoding="utf-8"))

    _, _, _, _, te_x, te_y = _clean_slices(ds)
    te_y_int = te_y.astype(np.int32)
    meta = json.loads((champion_dir / "metadata.json").read_text(encoding="utf-8"))
    thr_info = meta["thresholds"]
    mode = thr_info["chosen_mode"]
    thr_val: float | np.ndarray = (
        0.5
        if mode == "fixed_0.5"
        else (
            float(thr_info["global_threshold"])
            if mode == "global"
            else np.array(thr_info["per_label_thresholds"], dtype=np.float64)
        )
    )

    _log("sealed_test", f"UNSEALING_ONCE champion={champion_tag} thr_mode={mode}")
    p_te, ms_total = predict_transformer_dir(
        champion_dir, te_x, max_length=int(meta.get("max_length", MAX_SEQ_LEN))
    )
    m_test = compute_multilabel_metrics(te_y_int, p_te, thr_val)
    m_test_05 = compute_multilabel_metrics(te_y_int, p_te, 0.5)
    m_test["champion_tag"] = champion_tag
    m_test["model_name"] = meta["model_name"]
    m_test["threshold_mode"] = mode
    m_test["metrics_at_0.5"] = m_test_05
    m_test["test_rows_clean"] = len(te_y_int)
    m_test["batch_inference_ms"] = round(ms_total, 2)
    m_test["rows_per_sec"] = int(len(te_y_int) / max(ms_total / 1000.0, 1e-6))

    # Per-label metrics table
    yp_te = (
        p_te
        >= (
            thr_val.reshape(1, -1)
            if isinstance(thr_val, np.ndarray)
            else float(thr_val)
        )
    ).astype(np.int32)
    pl_rows = []
    for j, lbl in enumerate(ds.labels):
        yt_j, yp_j, pr_j = te_y_int[:, j], yp_te[:, j], p_te[:, j]
        tp = int(np.sum((yt_j == 1) & (yp_j == 1)))
        fp = int(np.sum((yt_j == 0) & (yp_j == 1)))
        fn = int(np.sum((yt_j == 1) & (yp_j == 0)))
        tn = int(np.sum((yt_j == 0) & (yp_j == 0)))
        ap_j = float(average_precision_score(yt_j, pr_j)) if np.any(yt_j == 1) else 0.0
        pl_rows.append(
            {
                "label_id": j,
                "emotion": lbl,
                "train_count": int(ds.train_label_frequencies[lbl]["count"]),
                "test_support": int(np.sum(yt_j == 1)),
                "threshold": round(
                    float(thr_val[j])
                    if isinstance(thr_val, np.ndarray)
                    else float(thr_val),
                    3,
                ),
                "precision": round(
                    float(precision_score(yt_j, yp_j, zero_division=0)), 4
                ),
                "recall": round(float(recall_score(yt_j, yp_j, zero_division=0)), 4),
                "f1": round(float(f1_score(yt_j, yp_j, zero_division=0)), 4),
                "ap": round(ap_j, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    pd.DataFrame(pl_rows).to_csv(REP_DIR / "PER_LABEL_METRICS.csv", index=False)

    # Also compute anonymized top co-occurrence/confusion matrix (28x28) for Notebook 08
    # confusion_proxy[true, pred] counts occurrences where true==1 and pred==1
    conf_mat = (te_y_int.T @ yp_te).astype(int).tolist()
    _atomic_json(
        REP_DIR / "EVAL_CURVE_DATA.json",
        {
            "note": "Aggregate GoEmotions clean-test evaluation summaries (zero raw Reddit text).",
            "labels": list(ds.labels),
            "threshold_curve_dev": thr_info.get("threshold_curve", []),
            "true_by_pred_matrix": conf_mat,
            "training_history": meta.get("history", []),
        },
    )

    # Also evaluate best traditional baseline on clean test in the same single pass for fair table!
    base_bundle = load_verified_baseline_bundle(BASE_ART_DIR / "model.joblib")
    Xte_b = base_bundle["vec_word"].transform(te_x)
    if base_bundle["vec_char"] is not None:
        Xte_b = hstack([Xte_b, base_bundle["vec_char"].transform(te_x)]).tocsr()
    p_te_base = base_bundle["classifier"].predict_proba(Xte_b)
    b_thr_info = base_bundle["thresholds"]
    b_mode = b_thr_info["chosen_mode"]
    b_thr: float | np.ndarray = (
        0.5
        if b_mode == "fixed_0.5"
        else (
            float(b_thr_info["global_threshold"])
            if b_mode == "global"
            else np.array(b_thr_info["per_label_thresholds"], dtype=np.float64)
        )
    )
    m_base_test = compute_multilabel_metrics(te_y_int, p_te_base, b_thr)
    m_test["best_baseline_name"] = base_bundle["model_name"]
    m_test["best_baseline_test_metrics"] = m_base_test

    _atomic_json(REP_DIR / "TEST_METRICS.json", m_test)
    pd.DataFrame(model_comparison_rows).to_csv(
        REP_DIR / "MODEL_COMPARISON.csv", index=False
    )
    _atomic_json(
        RECEIPT_PATH,
        {
            "completed_at_utc": _utc_now(),
            "champion_tag": champion_tag,
            "test_rows_clean": len(te_y_int),
            "sealed_eval_count": 1,
        },
    )
    _log(
        "sealed_test",
        f"COMPLETED micro_f1={m_test['micro_f1']:.4f} macro_f1={m_test['macro_f1']:.4f} ap_macro={m_test['avg_precision_macro']:.4f} hamming={m_test['hamming_loss']:.5f}",
    )
    return m_test


from training._cli_common import (
    TrainingAuthorization,
    authorize_training,
    require_training_authorization,
)


def run_full_goemotions(
    *,
    include_roberta: bool = True,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    require_training_authorization("goemotions_multilabel", authorization)
    _seed_all(RANDOM_SEED)
    ds = load_goemotions_splits()
    comp_rows: list[dict[str, Any]] = []

    # P2: Traditional baselines
    df_base, _ = run_baselines(ds)
    for r in df_base.to_dict(orient="records"):
        comp_rows.append(
            {
                "model": r["model"],
                "family": r["family"],
                "dev_micro_f1": r["micro_f1"],
                "dev_macro_f1": r["macro_f1"],
                "dev_ap_macro": r["avg_precision_macro"],
                "train_sec": r["train_sec"],
            }
        )

    # P3: DistilBERT (unweighted BCE)
    m_d1 = train_transformer(
        ds,
        model_name="distilbert/distilbert-base-uncased",
        save_dir=DISTIL_ART_DIR,
        run_tag="distilbert_unweighted",
        epochs=4,
        lr=2e-5,
        batch_size=32,
        grad_accum=1,
        use_pos_weight=False,
    )
    comp_rows.append(
        {
            "model": "distilbert_unweighted",
            "family": "DistilBERT",
            "dev_micro_f1": m_d1["thresholds"]["chosen_dev_metrics"]["micro_f1"],
            "dev_macro_f1": m_d1["thresholds"]["chosen_dev_metrics"]["macro_f1"],
            "dev_ap_macro": m_d1["thresholds"]["chosen_dev_metrics"][
                "avg_precision_macro"
            ],
            "train_sec": m_d1["total_train_sec"],
        }
    )

    # Compare unweighted vs bounded sqrt pos_weight on DistilBERT (clean dev only!)
    tmp_pw_dir = ART_BASE / "_tmp_distilbert_pw"
    m_d2 = train_transformer(
        ds,
        model_name="distilbert/distilbert-base-uncased",
        save_dir=tmp_pw_dir,
        run_tag="distilbert_posweight",
        epochs=4,
        lr=2e-5,
        batch_size=32,
        grad_accum=1,
        use_pos_weight=True,
        pos_weight_cap=8.0,
    )
    comp_rows.append(
        {
            "model": "distilbert_posweight",
            "family": "DistilBERT_PW",
            "dev_micro_f1": m_d2["thresholds"]["chosen_dev_metrics"]["micro_f1"],
            "dev_macro_f1": m_d2["thresholds"]["chosen_dev_metrics"]["macro_f1"],
            "dev_ap_macro": m_d2["thresholds"]["chosen_dev_metrics"][
                "avg_precision_macro"
            ],
            "train_sec": m_d2["total_train_sec"],
        }
    )

    def _score_meta(m: dict[str, Any]) -> float:
        cm = m["thresholds"]["chosen_dev_metrics"]
        return 0.5 * float(cm["micro_f1"]) + 0.5 * float(cm["macro_f1"])

    import shutil

    best_tag, best_dir, best_meta = "distilbert_unweighted", DISTIL_ART_DIR, m_d1
    if _score_meta(m_d2) > _score_meta(m_d1):
        shutil.rmtree(DISTIL_ART_DIR, ignore_errors=True)
        tmp_pw_dir.rename(DISTIL_ART_DIR)
        best_tag, best_dir, best_meta = "distilbert_posweight", DISTIL_ART_DIR, m_d2
    else:
        shutil.rmtree(tmp_pw_dir, ignore_errors=True)

    # P6: Optional RoBERTa-base challenger (3 epochs, GPU BF16/FP16)
    if include_roberta:
        try:
            m_rb = train_transformer(
                ds,
                model_name="FacebookAI/roberta-base",
                save_dir=ROBERTA_ART_DIR,
                run_tag="roberta_base",
                epochs=4,
                lr=2e-5,
                batch_size=32,
                grad_accum=1,
                use_pos_weight=False,
            )
            comp_rows.append(
                {
                    "model": "roberta_base",
                    "family": "RoBERTa",
                    "dev_micro_f1": m_rb["thresholds"]["chosen_dev_metrics"][
                        "micro_f1"
                    ],
                    "dev_macro_f1": m_rb["thresholds"]["chosen_dev_metrics"][
                        "macro_f1"
                    ],
                    "dev_ap_macro": m_rb["thresholds"]["chosen_dev_metrics"][
                        "avg_precision_macro"
                    ],
                    "train_sec": m_rb["total_train_sec"],
                }
            )
            if _score_meta(m_rb) > _score_meta(best_meta):
                best_tag, best_dir, best_meta = "roberta_base", ROBERTA_ART_DIR, m_rb
        except Exception as exc:  # noqa: BLE001  # Optional RoBERTa challenger defers without aborting pipeline
            _log("roberta", f"DEFERRED due to {type(exc).__name__}: {str(exc)[:160]}")

    test_metrics = evaluate_sealed_test_once(ds, best_dir, best_tag, comp_rows)
    return {
        "champion_tag": best_tag,
        "champion_dir": str(best_dir),
        "test_metrics": test_metrics,
        "comparison": comp_rows,
    }


if __name__ == "__main__":
    if "--confirm-training" not in sys.argv:
        raise SystemExit(
            "Blocked: direct GoEmotions pipeline execution requires explicit --confirm-training."
        )
    _auth = authorize_training(
        "goemotions_multilabel",
        confirm=True,
        source="cli:goemotions_pipeline",
    )
    run_full_goemotions(
        include_roberta=("--no-roberta" not in sys.argv),
        authorization=_auth,
    )
