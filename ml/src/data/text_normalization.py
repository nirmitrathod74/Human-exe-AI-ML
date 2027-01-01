"""Canonical, versioned text normalization, BRIGHTER cleaning, and LID eligibility utilities.

Separates three representations per text item:
    1. `original_text` — preserved verbatim (never destroyed or printed in reports).
    2. `model_input_text` (`normalize_display_text`) — Unicode NFC, control-char cleanup,
       whitespace collapse; PRESERVES case, meaningful punctuation, emojis, negation,
       and script characters. Never auto-lowercases, stems, or drops stopwords.
    3. `canonical_dedup_key` — lowercase comparison key strictly for duplicate and
       cross-split overlap detection.

Phase 01.5.0.3A.2 additions:
    - `analyze_and_clean_brighter_split()`: duplicate group anatomy, conflict detection,
      clean deduplicated view (preserves conflicting groups flagged explicitly), and
      explicit supported-label mask (never converts all-NaN unannotated labels like
      English `disgust` into negative `0` labels).
    - `build_lid_eligibility_view()`: filters empty/URL-only/numeric-only/excessive-punct
      items per text field WITHOUT dropping valid native-script items from the same record.
    - `LIDRejectionGate`: unfitted rejection-gate interface (no invented optimal thresholds).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

NORMALIZATION_VERSION = "goemotions_norm_v1.0.0"
MULTILINGUAL_DEDUP_KEY_VERSION = "ml_dedup_key_v1.0.0"
BRIGHTER_CLEANER_VERSION = "brighter_clean_v1.0.0"
LID_VIEW_VERSION = "lid_view_v1.0.0"

SUPPORTED_LID_LABELS: tuple[str, ...] = (
    "en",
    "hi",
    "gu",
    "hi-Latn",
    "gu-Latn",
    "mixed",
    "unknown",
)

_WHITESPACE_RE = re.compile(r"\s+")
_APOSTROPHE_RE = re.compile(r"['\u2018\u2019`]")
_NON_WORD_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_URL_ONLY_RE = re.compile(r"^(?:https?://\S+|www\.\S+)\s*$", flags=re.IGNORECASE)
_NUMERIC_ONLY_RE = re.compile(r"^[\d\s.,+\-*/%₹$€£]+$")


@dataclass(frozen=True)
class TextRecordView:
    """Three separated representations preserving original text verbatim."""

    original_text: str
    model_input_text: str
    canonical_dedup_key: str
    non_nfc_fixed: bool


def normalize_display_text(text: object) -> str:
    """Normalize Unicode NFC & whitespace while PRESERVING case, emojis, negation, punctuation."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = "".join(
        ch for ch in s if unicodedata.category(ch) != "Cc" or ch in (" ", "\t", "\n")
    )
    return _WHITESPACE_RE.sub(" ", s).strip()


def canonical_dedup_key(text: object) -> str:
    """Frozen GoEmotions v1.0.0 lowercase key matching `clean_eval_manifest_v2`.

    Preserved unchanged so frozen GoEmotions manifests remain reproducible.
    Use `multilingual_dedup_key()` for Indic/multilingual datasets (BRIGHTER, LID).
    """
    s = normalize_display_text(text).lower()
    if not s:
        return ""
    s = _APOSTROPHE_RE.sub("", s)
    s = _NON_WORD_PUNCT_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def multilingual_dedup_key(text: object) -> str:
    """Unicode-aware lowercase dedup key that preserves Indic combining marks (Mn/Mc).

    Python's regex `\\w` omits category `M`, stripping Devanagari/Gujarati vowel signs
    (matras), anusvara, nukta, and virama. Keeping category `M` prevents false collisions
    between distinct Indic words (e.g., 'किताब' vs 'कताब' vs 'कतुब').
    """
    s = normalize_display_text(text).lower()
    if not s:
        return ""
    s = _APOSTROPHE_RE.sub("", s)
    s = "".join(
        ch
        if (ch == "_" or ch.isspace() or unicodedata.category(ch)[0] in ("L", "M", "N"))
        else " "
        for ch in s
    )
    return _WHITESPACE_RE.sub(" ", s).strip()


def build_text_record_view(text: object) -> TextRecordView:
    """Construct separated original / model-input / multilingual dedup-key views."""
    orig = (
        ""
        if (text is None or (isinstance(text, float) and math.isnan(text)))
        else str(text)
    )
    nfc = unicodedata.normalize("NFC", orig)
    return TextRecordView(
        original_text=orig,
        model_input_text=normalize_display_text(orig),
        canonical_dedup_key=multilingual_dedup_key(orig),
        non_nfc_fixed=(orig != nfc),
    )


def analyze_and_clean_brighter_split(
    df: pd.DataFrame,
    *,
    label_cols: Sequence[str],
    text_col: str = "text",
    train_keys: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Audit duplicate groups & build clean BRIGHTER split view without losing conflicts.

    Never converts all-NaN unannotated labels (e.g. English `disgust`) into `0`.
    Never prints raw text. Official input `df` is never mutated.
    """
    work = df.copy()
    raw_texts = work[text_col].fillna("").astype(str)
    views = [build_text_record_view(t) for t in raw_texts]
    work["model_input_text"] = [v.model_input_text for v in views]
    work["dedup_key"] = [v.canonical_dedup_key for v in views]
    work["non_nfc_fixed"] = [v.non_nfc_fixed for v in views]

    supported_mask: dict[str, bool] = {}
    supported_cols: list[str] = []
    unsupported_cols: list[str] = []
    for col in label_cols:
        if col not in work.columns or bool(work[col].isna().all()):
            supported_mask[col] = False
            unsupported_cols.append(col)
        else:
            supported_mask[col] = True
            supported_cols.append(col)

    # Identify exact (key + supported labels) duplicates vs conflicting-label groups
    grp_sizes = work.groupby("dedup_key", sort=False).size()
    label_nunique = (
        work.groupby("dedup_key", sort=False)[supported_cols].nunique(dropna=False)
        if supported_cols
        else pd.DataFrame(index=grp_sizes.index)
    )
    conflict_keys = (
        set(label_nunique.index[(label_nunique > 1).any(axis=1)])
        if supported_cols
        else set()
    )

    exact_row_dup_count = int(
        work.duplicated(subset=["dedup_key", *supported_cols]).sum()
    )
    cross_split_overlap_keys = (
        set(work["dedup_key"]) & set(train_keys) if train_keys else set()
    )

    # Deterministic clean view:
    #   - Drop exact (dedup_key + identical supported labels) duplicates (keep first)
    #   - RETAIN conflicting-label rows flagged with `has_label_conflict=True` (do NOT blindly drop!)
    #   - Flag `duplicate_multiplicity` & `in_train_overlap`
    clean = work.drop_duplicates(
        subset=["dedup_key", *supported_cols], keep="first"
    ).copy()
    clean["duplicate_multiplicity"] = clean["dedup_key"].map(grp_sizes).astype(int)
    clean["has_label_conflict"] = clean["dedup_key"].isin(conflict_keys)
    clean["in_train_overlap"] = clean["dedup_key"].isin(cross_split_overlap_keys)
    clean = clean.reset_index(drop=True)

    mult_dist = {
        int(k): int(v)
        for k, v in grp_sizes[grp_sizes > 1].value_counts().sort_index().items()
    }
    return {
        "cleaner_version": BRIGHTER_CLEANER_VERSION,
        "raw_rows": len(work),
        "clean_rows": len(clean),
        "unique_keys": int(work["dedup_key"].nunique()),
        "exact_row_duplicates_removed": exact_row_dup_count,
        "conflicting_label_groups_retained": len(conflict_keys),
        "duplicate_multiplicity_distribution": mult_dist,
        "non_nfc_fixed_count": int(work["non_nfc_fixed"].sum()),
        "supported_label_mask": supported_mask,
        "supported_label_cols": supported_cols,
        "unsupported_label_cols": unsupported_cols,
        "cross_split_overlap_count": len(cross_split_overlap_keys),
        "clean_df": clean,
    }


def _classify_text_eligibility(
    text: str, *, min_alpha_chars: int = 2
) -> tuple[bool, str]:
    if not text:
        return False, "EMPTY_TEXT"
    if _URL_ONLY_RE.match(text):
        return False, "URL_ONLY"
    if _NUMERIC_ONLY_RE.match(text):
        return False, "NUMERIC_ONLY"
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    if alpha_chars < min_alpha_chars:
        return False, "INSUFFICIENT_ALPHA"
    punct_chars = sum(1 for ch in text if unicodedata.category(ch).startswith("P"))
    if punct_chars > 0 and (punct_chars / max(len(text), 1)) > 0.65:
        return False, "EXCESSIVE_PUNCTUATION"
    return True, "ELIGIBLE"


def build_lid_eligibility_view(
    records: Sequence[dict[str, Any]],
    *,
    native_field: str = "native sentence",
    romanized_field: str = "romanized sentence",
    language_field: str = "language",
    lang_map: dict[str, str] | None = None,
    other_train_keys: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Build separate native & Romanized LID eligibility views.

    Filtering an empty Romanized string NEVER removes the valid native-script text
    from the same record. Flags conflicting labels & cross-split duplicates.
    """
    lmap = lang_map or {
        "Hindi": "hi",
        "Gujarati": "gu",
        "English": "en",
        "Marathi": "unknown",
        "Nepali": "unknown",
        "Sanskrit": "unknown",
    }
    eligible_rows: list[dict[str, str]] = []
    excluded_reasons: dict[str, int] = {}
    key_to_labels: dict[str, set[str]] = {}
    cross_overlap = 0

    for rec in records:
        raw_lang = str(rec.get(language_field, ""))
        base_lbl = lmap.get(raw_lang, "unknown")
        # Evaluate native and Romanized fields INDEPENDENTLY
        for mode, field_name in (
            ("native", native_field),
            ("romanized", romanized_field),
        ):
            if field_name not in rec:
                continue
            view = build_text_record_view(rec.get(field_name))
            ok, reason = _classify_text_eligibility(view.model_input_text)
            if not ok:
                rk = f"{mode}:{reason}"
                excluded_reasons[rk] = excluded_reasons.get(rk, 0) + 1
                continue
            lbl = (
                base_lbl
                if mode == "native"
                else (f"{base_lbl}-Latn" if base_lbl in ("hi", "gu") else base_lbl)
            )
            key = view.canonical_dedup_key
            key_to_labels.setdefault(key, set()).add(lbl)
            if key in other_train_keys:
                cross_overlap += 1
            eligible_rows.append(
                {
                    "text": view.model_input_text,
                    "dedup_key": key,
                    "label": lbl,
                    "modality": mode,
                    "source_language": raw_lang,
                }
            )

    conflict_keys = {k for k, lbls in key_to_labels.items() if len(lbls) > 1}
    seen_keys: set[tuple[str, str]] = set()
    dedup_rows: list[dict[str, str]] = []
    dup_count = 0
    for r in eligible_rows:
        pk = (r["dedup_key"], r["label"])
        if pk in seen_keys:
            dup_count += 1
            continue
        seen_keys.add(pk)
        dedup_rows.append(r)

    return {
        "view_version": LID_VIEW_VERSION,
        "input_records": len(records),
        "eligible_before_dedup": len(eligible_rows),
        "eligible_after_dedup": len(dedup_rows),
        "duplicate_normalized_texts_removed": dup_count,
        "conflicting_language_keys": len(conflict_keys),
        "cross_split_overlap_count": cross_overlap,
        "excluded_reasons": excluded_reasons,
        "rows": dedup_rows,
    }


@dataclass(frozen=True)
class LIDRejectionGate:
    """Unfitted rejection-gate interface for language identification (no invented thresholds).

    Thresholds default to `None` (uncalibrated) and MUST be tuned exclusively on
    development data before enabling rejection in production.
    """

    min_max_prob: float | None = None
    max_entropy: float | None = None
    min_top2_margin: float | None = None
    min_alpha_chars: int = 3
    require_script_consistency: bool = True

    def evaluate_signals(
        self,
        *,
        text: str,
        class_probs: dict[str, float],
        expected_script_matches: bool = True,
    ) -> dict[str, Any]:
        """Compute rejection diagnostics without fabricating uncalibrated decisions."""
        if not class_probs:
            return {"status": "REJECT", "reason": "EMPTY_PROBS", "calibrated": False}
        vals = np.array(list(class_probs.values()), dtype=np.float64)
        if (
            not np.all(np.isfinite(vals))
            or bool((vals < 0.0).any())
            or abs(float(vals.sum()) - 1.0) > 1e-4
        ):
            raise ValueError(
                "class_probs must be finite non-negative probabilities summing to 1.0."
            )
        sorted_items = sorted(class_probs.items(), key=lambda kv: -kv[1])
        top_lbl, top_p = sorted_items[0]
        second_p = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
        margin = float(top_p - second_p)
        ent = float(-sum(p * math.log2(p) for p in vals if p > 0.0))
        norm_text = normalize_display_text(text)
        alpha_n = sum(1 for ch in norm_text if ch.isalpha())

        reasons: list[str] = []
        if alpha_n < self.min_alpha_chars:
            reasons.append("TOO_SHORT")
        if self.require_script_consistency and not expected_script_matches:
            reasons.append("SCRIPT_MISMATCH")
        if self.min_max_prob is not None and top_p < self.min_max_prob:
            reasons.append("LOW_MAX_PROB")
        if self.max_entropy is not None and ent > self.max_entropy:
            reasons.append("HIGH_ENTROPY")
        if self.min_top2_margin is not None and margin < self.min_top2_margin:
            reasons.append("LOW_TOP2_MARGIN")

        calibrated = any(
            t is not None
            for t in (self.min_max_prob, self.max_entropy, self.min_top2_margin)
        )
        return {
            "top_label": top_lbl,
            "max_prob": round(float(top_p), 6),
            "top2_margin": round(margin, 6),
            "entropy_bits": round(ent, 6),
            "alpha_chars": alpha_n,
            "script_consistent": bool(expected_script_matches),
            "status": "UNKNOWN_FALLBACK"
            if reasons
            else ("ACCEPT" if calibrated else "DIAGNOSTIC_ONLY_UNCALIBRATED"),
            "reasons": reasons,
            "calibrated": calibrated,
        }
