"""Canonical, versioned text normalization for GoEmotions audits, loaders, and future training.

Strictly separates two distinct operations:
    1. `normalize_display_text(text)` — preserves emotionally meaningful punctuation
       (`!`, `?`, `...`, apostrophes) for model inputs. Applies Unicode NFC, removes
       non-whitespace control characters, and collapses whitespace.
    2. `canonical_dedup_key(text)` — deterministic comparison key ONLY for duplicate
       detection and cross-split clean evaluation partitioning. Applies:
         a) Unicode NFC normalization + lowercase
         b) Strips apostrophes (`'`, `\u2019`, `` ` ``) so contractions align
            (`"i'm" == "im"`, `"couldn't" == "couldnt"`, `"don't" == "dont"`)
         c) Replaces remaining non-word, non-whitespace punctuation with a single space
            (`"you...next" -> "you next"`, `"hello,world" -> "hello world"`)
         d) Collapses whitespace and strips leading/trailing spaces.
"""

from __future__ import annotations

import math
import re
import unicodedata

NORMALIZATION_VERSION = "goemotions_norm_v1.0.0"

_WHITESPACE_RE = re.compile(r"\s+")
_APOSTROPHE_RE = re.compile(r"['\u2018\u2019`]")
_NON_WORD_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_display_text(text: object) -> str:
    """Normalize Unicode & whitespace while PRESERVING emotionally meaningful punctuation."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = "".join(
        ch for ch in s if unicodedata.category(ch) != "Cc" or ch in (" ", "\t", "\n")
    )
    return _WHITESPACE_RE.sub(" ", s).strip()


def canonical_dedup_key(text: object) -> str:
    """Deterministic lowercase key ONLY for deduplication / cross-split overlap detection."""
    s = normalize_display_text(text).lower()
    if not s:
        return ""
    s = _APOSTROPHE_RE.sub("", s)
    s = _NON_WORD_PUNCT_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()
