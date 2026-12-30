"""Deterministic GoEmotions manifest consistency & canonical normalization tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import scipy.optimize

from src.data.goemotions_loader import load_goemotions_splits
from src.data.text_normalization import (
    NORMALIZATION_VERSION,
    canonical_dedup_key,
    normalize_display_text,
)

ML_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_V2 = (
    ML_ROOT / "reports" / "datasets" / "goemotions_clean_eval_manifest_v2.json"
)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 07 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_canonical_normalization_preserves_display_punctuation() -> None:
    assert normalize_display_text("I'm   so\texcited!!") == "I'm so excited!!"
    assert normalize_display_text("Cafe\u0301...") == "Caf\u00e9..."
    # Contractions & punctuation handled consistently for deduplication
    assert canonical_dedup_key("I'm excited!") == canonical_dedup_key("im excited")
    assert canonical_dedup_key("Couldn't agree more.") == canonical_dedup_key(
        "Couldnt agree more"
    )
    assert canonical_dedup_key("Thank you...next") == canonical_dedup_key(
        "Thank you next"
    )


def test_clean_eval_manifest_v2_matches_loader_with_zero_overlap() -> None:
    manifest = json.loads(MANIFEST_V2.read_text(encoding="utf-8"))
    ds = load_goemotions_splits()

    assert manifest["normalization_version"] == NORMALIZATION_VERSION
    assert manifest["zero_overlap_verified"] is True
    assert manifest["train_rows"] == len(ds.train.df) == 43410
    assert (
        manifest["dev_rows_clean_eval"] == int(ds.dev.df["is_clean_eval"].sum()) == 5311
    )
    assert (
        manifest["test_rows_clean_eval"]
        == int(ds.test.df["is_clean_eval"].sum())
        == 5311
    )
    assert manifest["dev_cross_split_dups"] == ds.dev.cross_split_dup_count == 115
    assert manifest["test_cross_split_dups"] == ds.test.cross_split_dup_count == 116

    tr_keys = set(ds.train.df["norm_key"])
    dv_keys = set(ds.dev.df.loc[ds.dev.df["is_clean_eval"], "norm_key"])
    te_keys = set(ds.test.df.loc[ds.test.df["is_clean_eval"], "norm_key"])
    assert len(tr_keys & dv_keys) == 0
    assert len(tr_keys & te_keys) == 0
    assert len(dv_keys & te_keys) == 0

    # Neutral co-occurrence counts documented without altering ground truth
    assert manifest["train_neutral_with_other"] == ds.train.neutral_with_other_count
    assert manifest["dev_neutral_with_other"] == ds.dev.neutral_with_other_count
    assert manifest["test_neutral_with_other"] == ds.test.neutral_with_other_count
