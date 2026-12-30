"""Deterministic multi-label GoEmotions data loader (zero fitting / zero downloads).

Preserves original official TSV splits (`train.tsv`, `dev.tsv`, `test.tsv`) untouched.
Provides:
    - Emotion label mapping validation (28 unique labels, `neutral` verified).
    - Unicode NFC normalization + deterministic lowercase duplicate-matching key.
    - Empty-text validation.
    - Strict 28-dimensional multi-hot target encoding (`int8`).
    - Cross-split normalized duplicate-text tracking matching Issue 05.1 clean-eval manifest.
    - Neutral-label co-occurrence consistency reporting (flags without mutating ground truth).
    - Training-only label frequency reporting (never aggregates dev/test targets).

Does NOT import/fit TF-IDF, tokenizers, pretrained transformers, or classifiers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.text_normalization import (
    canonical_dedup_key,
    normalize_display_text,
)

ML_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GOEMOTIONS_DIR = ML_ROOT / "data" / "external" / "goemotions"
DEFAULT_CLEAN_MANIFEST = (
    ML_ROOT / "reports" / "datasets" / "goemotions_clean_eval_manifest_v2.json"
)
EXPECTED_NUM_LABELS = 28


class GoEmotionsDataError(ValueError):
    """Raised when GoEmotions labels, splits, or text fail deterministic validation."""


@dataclass
class GoEmotionsSplit:
    name: str
    df: pd.DataFrame
    y_multihot: np.ndarray
    empty_text_count: int
    multilabel_row_count: int
    neutral_with_other_count: int
    cross_split_dup_count: int


@dataclass
class GoEmotionsDataset:
    labels: tuple[str, ...]
    label_to_id: dict[str, int]
    neutral_label_id: int
    train: GoEmotionsSplit
    dev: GoEmotionsSplit
    test: GoEmotionsSplit
    train_label_frequencies: dict[str, dict[str, float | int]]


def load_emotion_labels(path: Path) -> tuple[str, ...]:
    """Load and validate the official 28 GoEmotions emotion labels."""
    if not path.exists():
        raise GoEmotionsDataError(f"Emotions label file not found: {path}")
    labels = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(labels) != EXPECTED_NUM_LABELS:
        raise GoEmotionsDataError(
            f"Expected {EXPECTED_NUM_LABELS} labels, got {len(labels)}"
        )
    if len(set(labels)) != len(labels):
        raise GoEmotionsDataError("Duplicate emotion labels detected in emotions.txt")
    if "neutral" not in labels:
        raise GoEmotionsDataError("Required label 'neutral' missing from emotions.txt")
    return labels


def normalize_text(text: object) -> str:
    """Backward-compatible wrapper preserving emotionally meaningful punctuation."""
    return normalize_display_text(text)


def text_duplicate_key(text: object) -> str:
    """Canonical versioned key ONLY for deduplication / cross-split overlap detection."""
    return canonical_dedup_key(text)


def parse_label_ids(
    raw: object, num_labels: int = EXPECTED_NUM_LABELS
) -> tuple[int, ...]:
    """Parse a comma-separated GoEmotions label field into sorted unique valid integer IDs."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        raise GoEmotionsDataError("Missing label string in GoEmotions row")
    s = str(raw).strip()
    if not s:
        raise GoEmotionsDataError("Empty label string in GoEmotions row")

    ids: list[int] = []
    seen: set[int] = set()
    for token in s.split(","):
        tok = token.strip()
        if not tok.isdigit():
            raise GoEmotionsDataError(f"Non-integer label token {token!r} in {raw!r}")
        idx = int(tok)
        if idx < 0 or idx >= num_labels:
            raise GoEmotionsDataError(
                f"Label ID {idx} out of range [0, {num_labels - 1}]"
            )
        if idx in seen:
            raise GoEmotionsDataError(
                f"Duplicate label ID {idx} in row label field {raw!r}"
            )
        seen.add(idx)
        ids.append(idx)
    return tuple(sorted(ids))


def encode_multihot(
    label_id_lists: Sequence[Sequence[int]],
    num_labels: int = EXPECTED_NUM_LABELS,
) -> np.ndarray:
    """Encode multi-label integer ID sequences as `(N, 28)` int8 multi-hot matrix."""
    n = len(label_id_lists)
    mat = np.zeros((n, num_labels), dtype=np.int8)
    for row_idx, ids in enumerate(label_id_lists):
        if not ids:
            raise GoEmotionsDataError(f"Row {row_idx} has zero emotion labels")
        seen: set[int] = set()
        for lbl in ids:
            if not isinstance(lbl, (int, np.integer)) or isinstance(lbl, bool):
                raise GoEmotionsDataError(
                    f"Invalid label type at row {row_idx}: {lbl!r}"
                )
            idx = int(lbl)
            if idx < 0 or idx >= num_labels:
                raise GoEmotionsDataError(
                    f"Label ID {idx} out of range [0, {num_labels - 1}]"
                )
            if idx in seen:
                raise GoEmotionsDataError(f"Duplicate label ID {idx} in row {row_idx}")
            seen.add(idx)
            mat[row_idx, idx] = 1
    return mat


def compute_train_label_frequencies(
    y_train: np.ndarray,
    labels: Sequence[str],
    split_name: str = "train",
) -> dict[str, dict[str, float | int]]:
    """Compute label frequencies strictly on the training split."""
    if split_name != "train":
        raise GoEmotionsDataError(
            f"Label frequencies for vocabulary/imbalance planning must come from 'train', got {split_name!r}"
        )
    if y_train.ndim != 2 or y_train.shape[1] != len(labels):
        raise GoEmotionsDataError(
            f"Expected y_train shape (N, {len(labels)}), got {y_train.shape}"
        )
    n = len(y_train)
    if n == 0:
        raise GoEmotionsDataError(
            "Cannot compute label frequencies on empty training matrix"
        )

    stats: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(labels):
        cnt = int(np.sum(y_train[:, idx] == 1))
        stats[name] = {
            "label_id": idx,
            "count": cnt,
            "proportion": round(cnt / n, 6),
        }
    return stats


def _load_single_split_df(
    tsv_path: Path,
    num_labels: int,
    neutral_id: int,
    strict_non_empty: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, int, int, int]:
    if not tsv_path.exists():
        raise GoEmotionsDataError(f"Split file not found: {tsv_path}")

    df = pd.read_csv(
        tsv_path,
        sep="\t",
        header=None,
        names=["text", "labels_raw", "comment_id"],
        dtype={"text": str, "labels_raw": str, "comment_id": str},
        keep_default_na=False,
    )
    if df.empty:
        raise GoEmotionsDataError(f"Split file is empty: {tsv_path}")

    df["text_normalized"] = df["text"].map(normalize_text)
    df["norm_key"] = df["text_normalized"].map(text_duplicate_key)
    df["is_empty_text"] = df["text_normalized"].str.len() == 0

    empty_count = int(df["is_empty_text"].sum())
    if strict_non_empty and empty_count > 0:
        raise GoEmotionsDataError(
            f"{tsv_path.name} contains {empty_count} empty text row(s)"
        )

    parsed_ids = [
        parse_label_ids(val, num_labels=num_labels) for val in df["labels_raw"].tolist()
    ]
    df["label_ids"] = parsed_ids
    df["n_labels"] = [len(ids) for ids in parsed_ids]
    df["has_neutral_and_other"] = [
        (neutral_id in ids) and (len(ids) > 1) for ids in parsed_ids
    ]

    y_mat = encode_multihot(parsed_ids, num_labels=num_labels)
    multilabel_count = int((df["n_labels"] > 1).sum())
    neutral_conflict_count = int(df["has_neutral_and_other"].sum())
    return df, y_mat, empty_count, multilabel_count, neutral_conflict_count


def load_goemotions_splits(
    data_dir: Path | None = None,
    clean_manifest_path: Path | None = None,
    strict_non_empty: bool = False,
) -> GoEmotionsDataset:
    """Load official GoEmotions splits deterministically with duplicate & consistency flags.

    Original TSV files are preserved untouched; cross-split normalized-text overlaps are
    marked via boolean column `is_clean_eval` (True = no overlap with earlier splits).
    """
    base = data_dir or DEFAULT_GOEMOTIONS_DIR
    labels = load_emotion_labels(base / "emotions.txt")
    label_to_id = {name: i for i, name in enumerate(labels)}
    neutral_id = label_to_id["neutral"]

    tr_df, y_tr, tr_empty, tr_multi, tr_neut = _load_single_split_df(
        base / "train.tsv", len(labels), neutral_id, strict_non_empty=strict_non_empty
    )
    dv_df, y_dv, dv_empty, dv_multi, dv_neut = _load_single_split_df(
        base / "dev.tsv", len(labels), neutral_id, strict_non_empty=strict_non_empty
    )
    te_df, y_te, te_empty, te_multi, te_neut = _load_single_split_df(
        base / "test.tsv", len(labels), neutral_id, strict_non_empty=strict_non_empty
    )

    # Mark cross-split normalized-text duplicates strictly causally (train -> dev -> test)
    train_keys = set(tr_df["norm_key"].tolist())
    tr_df["is_clean_eval"] = True

    dv_df["is_clean_eval"] = ~dv_df["norm_key"].isin(train_keys)
    dv_dup_count = int((~dv_df["is_clean_eval"]).sum())

    train_or_dev_keys = train_keys | set(dv_df["norm_key"].tolist())
    te_df["is_clean_eval"] = ~te_df["norm_key"].isin(train_or_dev_keys)
    te_dup_count = int((~te_df["is_clean_eval"]).sum())

    # Cross-check against existing Issue 05.1 clean-eval manifest when default data dir is used
    manifest_file = clean_manifest_path or DEFAULT_CLEAN_MANIFEST
    if data_dir is None and manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if int(manifest.get("train_rows", -1)) != len(tr_df):
            raise GoEmotionsDataError(
                f"Train row count mismatch vs clean manifest: {len(tr_df)} != {manifest.get('train_rows')}"
            )

    train_freqs = compute_train_label_frequencies(y_tr, labels, split_name="train")

    return GoEmotionsDataset(
        labels=labels,
        label_to_id=label_to_id,
        neutral_label_id=neutral_id,
        train=GoEmotionsSplit(
            name="train",
            df=tr_df,
            y_multihot=y_tr,
            empty_text_count=tr_empty,
            multilabel_row_count=tr_multi,
            neutral_with_other_count=tr_neut,
            cross_split_dup_count=0,
        ),
        dev=GoEmotionsSplit(
            name="dev",
            df=dv_df,
            y_multihot=y_dv,
            empty_text_count=dv_empty,
            multilabel_row_count=dv_multi,
            neutral_with_other_count=dv_neut,
            cross_split_dup_count=dv_dup_count,
        ),
        test=GoEmotionsSplit(
            name="test",
            df=te_df,
            y_multihot=y_te,
            empty_text_count=te_empty,
            multilabel_row_count=te_multi,
            neutral_with_other_count=te_neut,
            cross_split_dup_count=te_dup_count,
        ),
        train_label_frequencies=train_freqs,
    )
