"""Deterministic tests for GoEmotions multi-label data loader (zero fitting / zero downloads)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.optimize

from src.data.goemotions_loader import (
    GoEmotionsDataError,
    compute_train_label_frequencies,
    encode_multihot,
    load_goemotions_splits,
    normalize_text,
    parse_label_ids,
    text_duplicate_key,
)


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 06.1 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_unicode_normalization_and_label_parsing() -> None:
    # Decomposed 'e' + acute accent -> NFC composed 'é'
    decomposed = "Cafe\u0301   is\tgreat!"
    assert normalize_text(decomposed) == "Caf\u00e9 is great!"
    assert text_duplicate_key("  Hello, WORLD!! ") == "hello world"
    assert normalize_text("   ") == ""

    assert parse_label_ids("27,0,5") == (0, 5, 27)
    with pytest.raises(GoEmotionsDataError, match="out of range"):
        parse_label_ids("28")
    with pytest.raises(GoEmotionsDataError, match="Duplicate"):
        parse_label_ids("3,3")
    with pytest.raises(GoEmotionsDataError, match="Non-integer"):
        parse_label_ids("joy")
    with pytest.raises(GoEmotionsDataError, match="Empty"):
        parse_label_ids("   ")


def test_multihot_encoding_exact_28_dimensions() -> None:
    mat = encode_multihot([(0, 27), (17,), (3, 10, 25)], num_labels=28)
    assert mat.shape == (3, 28)
    assert mat.dtype == np.int8
    assert mat[0].sum() == 2 and mat[0, 0] == 1 and mat[0, 27] == 1
    assert mat[1].sum() == 1 and mat[1, 17] == 1
    assert mat[2].sum() == 3 and mat[2, 3] == 1 and mat[2, 10] == 1 and mat[2, 25] == 1

    with pytest.raises(GoEmotionsDataError, match="zero emotion labels"):
        encode_multihot([()])


def test_official_goemotions_splits_loaded_and_validated() -> None:
    ds = load_goemotions_splits()
    assert len(ds.labels) == 28
    assert ds.labels[ds.neutral_label_id] == "neutral"

    # Official row counts preserved untouched
    assert len(ds.train.df) == 43410
    assert len(ds.dev.df) == 5426
    assert len(ds.test.df) == 5427
    assert ds.train.y_multihot.shape == (43410, 28)
    assert ds.dev.y_multihot.shape == (5426, 28)
    assert ds.test.y_multihot.shape == (5427, 28)

    # Multi-label rows confirmed present
    assert ds.train.multilabel_row_count > 0
    assert ds.train.empty_text_count == 0
    assert ds.dev.empty_text_count == 0
    assert ds.test.empty_text_count == 0

    # Cross-split normalized duplicates flagged cleanly without dropping official rows
    assert ds.train.cross_split_dup_count == 0
    assert ds.dev.cross_split_dup_count == int((~ds.dev.df["is_clean_eval"]).sum())
    assert ds.dev.cross_split_dup_count > 0
    assert ds.test.cross_split_dup_count == int((~ds.test.df["is_clean_eval"]).sum())
    assert ds.test.cross_split_dup_count > 0

    # Neutral co-occurrence tracked without altering ground-truth multi-hot targets
    assert ds.train.neutral_with_other_count == int(
        ds.train.df["has_neutral_and_other"].sum()
    )

    # Training-only label frequencies
    assert len(ds.train_label_frequencies) == 28
    total_pos = sum(int(v["count"]) for v in ds.train_label_frequencies.values())
    assert total_pos == int(ds.train.y_multihot.sum())
    neut_stat = ds.train_label_frequencies["neutral"]
    assert math.isclose(
        float(neut_stat["proportion"]), int(neut_stat["count"]) / 43410.0, abs_tol=1e-5
    )

    # Guard against accidentally calling train frequency helper on dev/test
    with pytest.raises(GoEmotionsDataError, match="must come from 'train'"):
        compute_train_label_frequencies(ds.dev.y_multihot, ds.labels, split_name="dev")
