"""Phase 01.4.9 — GPU-accelerated multilingual transformer for BRIGHTER emotion classification.

Fine-tunes `distilbert-base-multilingual-cased` (or `--model-name`, e.g. `xlm-roberta-base`)
separately for `eng` (5 annotated emotions; `disgust` is 100% unannotated NaN in official release!)
and `hin` (6 annotated emotions: anger, disgust, fear, joy, sadness, surprise).

Uses PyTorch CUDA with:
    - BF16/FP16 automatic mixed precision (RTX 5050 supports BF16 natively!)
    - Dynamic padding per batch
    - Exact tokenizer length check on training data only (`max_length` from P99)
    - `BCEWithLogitsLoss` with clipped `pos_weight`
    - Early stopping + best dev checkpoint preservation
    - Zero train/test text overlap in clean evaluation
    - Explicit `--confirm-training` authorization guard

Writes exclusively to `experiments/phase01_4_9/multilingual/` and
`artifacts/experimental/phase01_4_9/multilingual/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from training._cli_common import authorize_training, require_training_authorization
from training.phase01_4_9_multilingual_exp import prepare_brighter_splits

ML_ROOT = Path(__file__).resolve().parent.parent
TASK_NAME = "phase01_4_9_brighter_transformer"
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


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class _TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray) -> None:
        self.texts = texts
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, np.ndarray]:
        return self.texts[idx], self.labels[idx]


def _make_collate(tokenizer: Any, max_len: int):
    def _collate(batch: list[tuple[str, np.ndarray]]) -> dict[str, torch.Tensor]:
        texts = [b[0] for b in batch]
        labels = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return _collate


@torch.no_grad()
def _predict(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for batch in loader:
        inputs = {
            k: v.to(device, non_blocking=True)
            for k, v in batch.items()
            if k != "labels"
        }
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(**inputs).logits
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        chunks.append(probs)
    return np.concatenate(chunks, axis=0)


def _train_one_lang(
    lang: str,
    model_name: str,
    *,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    _set_seed(SEED)
    t0 = time.perf_counter()
    base = ML_ROOT / "data" / "external" / "brighter" / lang
    tr_raw = pd.read_parquet(base / "train-00000-of-00001.parquet")
    dv_raw = pd.read_parquet(base / "dev-00000-of-00001.parquet")
    te_raw = pd.read_parquet(base / "test-00000-of-00001.parquet")
    prep = prepare_brighter_splits(tr_raw, dv_raw, te_raw, label_cols=EMOTION_LABELS)
    tr = prep["train_df"]
    dv = prep["dev_df"]
    te_clean = prep["test_df"]
    annotated = prep["annotated_labels"]
    unannotated = prep["unannotated_labels"]
    dup_overlap = prep["exact_train_test_text_overlap_excluded"]

    y_tr = tr[annotated].to_numpy(dtype=np.float32)
    y_dv = dv[annotated].to_numpy(dtype=np.float32)
    y_te = te_clean[annotated].to_numpy(dtype=np.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Measure actual token lengths on training data ONLY!
    tok_lens = np.array(
        [
            len(tokenizer.encode(t, add_special_tokens=True, truncation=False))
            for t in tr["text_norm"].tolist()
        ]
    )
    p95, p99, tmax = (
        int(np.percentile(tok_lens, 95)),
        int(np.percentile(tok_lens, 99)),
        int(tok_lens.max()),
    )
    max_len = min(256, max(64, int(math.ceil(p99 / 16.0) * 16)))
    trunc_rate = float((tok_lens > max_len).mean())
    print(
        f"[{_now_ist()}] {lang} {model_name}: tok P95={p95} P99={p99} max={tmax} -> max_len={max_len} (trunc={trunc_rate:.4f})"
    )

    collate = _make_collate(tokenizer, max_len)
    tr_loader = DataLoader(
        _TextDataset(tr["text_norm"].tolist(), y_tr),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    dv_loader = DataLoader(
        _TextDataset(dv["text_norm"].tolist(), y_dv),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate,
    )
    te_loader = DataLoader(
        _TextDataset(te_clean["text_norm"].tolist(), y_te),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate,
    )

    # Compute pos_weight strictly from train split (sqrt damped, capped at 5.0)
    pos = y_tr.sum(axis=0)
    neg = len(y_tr) - pos
    pw = np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, 5.0)
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(annotated),
        problem_type="multi_label_classification",
    ).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(use_amp and amp_dtype == torch.float16)
    )

    best_dev_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 2
    bad_epochs = 0
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(tr_loader, start=1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp
            ):
                logits = model(**inputs).logits
                loss = criterion(logits.float(), labels) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(tr_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        p_dv = _predict(model, dv_loader, device, use_amp, amp_dtype)
        dev_f1 = float(
            f1_score(
                y_dv.astype(np.int8),
                (p_dv >= 0.5).astype(np.int8),
                average="macro",
                zero_division=0,
            )
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": round(run_loss / len(tr_loader), 4),
                "dev_macro_f1_0_50": round(dev_f1, 4),
            }
        )
        print(
            f"  ep={ep}/{epochs} loss={run_loss / len(tr_loader):.4f} dev_macro_f1={dev_f1:.4f}"
        )
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stop at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    p_dv = _predict(model, dv_loader, device, use_amp, amp_dtype)
    p_te = _predict(model, te_loader, device, use_amp, amp_dtype)

    # Tune per-label thresholds strictly on dev split (never on test!)
    thrs = np.full(len(annotated), 0.5, dtype=np.float64)
    for j in range(len(annotated)):
        bf = -1.0
        for thr in np.linspace(0.25, 0.75, 21):
            f = f1_score(
                y_dv[:, j].astype(np.int8),
                (p_dv[:, j] >= thr).astype(np.int8),
                zero_division=0,
            )
            if f > bf:
                bf = f
                thrs[j] = thr
    yhat_te = (p_te >= thrs[None, :]).astype(np.int8)
    y_te_i = y_te.astype(np.int8)

    per_label: dict[str, Any] = {}
    for j, lbl in enumerate(annotated):
        per_label[lbl] = {
            "dev_threshold": round(float(thrs[j]), 3),
            "precision": round(
                float(precision_score(y_te_i[:, j], yhat_te[:, j], zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_te_i[:, j], yhat_te[:, j], zero_division=0)), 4
            ),
            "f1": round(
                float(f1_score(y_te_i[:, j], yhat_te[:, j], zero_division=0)), 4
            ),
            "ece": round(_ece_binary(y_te_i[:, j], p_te[:, j]), 4),
        }

    # Save best model weights + tokenizer + latency check
    slug = model_name.split("/")[-1].replace("-", "_")
    save_dir = ART_DIR / f"brighter_{lang}_{slug}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)
    t_lat = time.perf_counter()
    sample_enc = tokenizer(
        [te_clean["text_norm"].iloc[0]],
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
    ).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(30):
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_amp
            ):
                model(**sample_enc)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t_lat) * 1000.0 / 30.0
    total_bytes = sum(f.stat().st_size for f in save_dir.rglob("*") if f.is_file())

    elapsed = time.perf_counter() - t0
    del model, optimizer, scheduler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "language": lang,
        "model_name": model_name,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_amp else "fp32",
        "token_stats_train": {
            "p95": p95,
            "p99": p99,
            "max": tmax,
            "selected_max_len": max_len,
            "trunc_rate": round(trunc_rate, 4),
        },
        "annotated_labels": annotated,
        "unannotated_labels": unannotated,
        "n_train": len(tr),
        "n_dev": len(dv),
        "n_test_clean": len(te_clean),
        "exact_train_test_text_overlap_excluded": dup_overlap,
        "best_epoch": best_epoch,
        "history": history,
        "macro_f1": round(
            float(f1_score(y_te_i, yhat_te, average="macro", zero_division=0)), 4
        ),
        "micro_f1": round(
            float(f1_score(y_te_i, yhat_te, average="micro", zero_division=0)), 4
        ),
        "macro_f1_at_0_50": round(
            float(
                f1_score(
                    y_te_i,
                    (p_te >= 0.5).astype(np.int8),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "mean_ece": round(float(np.mean([v["ece"] for v in per_label.values()])), 4),
        "per_label": per_label,
        "elapsed_seconds": round(elapsed, 2),
        "artifact": {
            "path": str(save_dir.relative_to(ML_ROOT)),
            "size_bytes": int(total_bytes),
            "latency_single_ms_gpu": round(lat_ms, 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-training", action="store_true")
    parser.add_argument("--model-name", default="distilbert-base-multilingual-cased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()
    if not args.confirm_training:
        raise SystemExit("Refusing to train without --confirm-training.")
    auth = authorize_training(TASK_NAME, confirm=True, source="phase01_4_9_cli")
    require_training_authorization(TASK_NAME, auth)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start_ist = _now_ist()
    t0 = time.perf_counter()
    print(
        f"=== BRIGHTER TRANSFORMER START: {start_ist} | model={args.model_name} device={device} ==="
    )
    eng = _train_one_lang(
        "eng",
        args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        device=device,
    )
    hin = _train_one_lang(
        "hin",
        args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        device=device,
    )

    out = {
        "phase": "01.4.9_brighter_transformer",
        "start_ist": start_ist,
        "end_ist": _now_ist(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "model_name": args.model_name,
        "results": {"eng": eng, "hin": hin},
        "limitations": [
            "English BRIGHTER release leaves `disgust` unannotated (5 emotions evaluated).",
            "Gujarati emotion classification is NOT evaluated (no verified open human-labeled dataset locally).",
            "Code-mixed Hinglish/Gujlish emotion data requires separate human-labeled benchmarks.",
        ],
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EXP_DIR / "brighter_transformer_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== BRIGHTER TRANSFORMER DONE: {out['elapsed_seconds']}s -> {out_path} ===")


if __name__ == "__main__":
    main()
