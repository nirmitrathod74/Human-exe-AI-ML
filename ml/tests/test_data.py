"""Data schema, download integrity, and group leakage tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.split import compute_scenario_group_id
from src.utils.config import resolve_path


def test_raw_files_exist_and_manifest_valid():
    manifest_path = resolve_path("data/manifests/choices13k_manifest.json")
    assert manifest_path.exists(), "Dataset manifest missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest.get("commit_sha", "")) == 40
    for fname in ("c13k_selections.csv", "c13k_problems.json", "README.md"):
        assert fname in manifest["files"]
        fpath = resolve_path(f"data/raw/choices13k/{fname}")
        assert fpath.exists()
        assert fpath.stat().st_size > 100


def test_validation_report_schema_and_alignment():
    val_path = resolve_path("reports/data_quality/data_validation.json")
    assert val_path.exists()
    rep = json.loads(val_path.read_text(encoding="utf-8"))
    assert rep["schema_ok"] is True
    assert rep["rejected_rows_count"] == 0
    assert rep["num_rows"] == rep["json_num_keys"] == rep["valid_json_alignments"]
    assert rep["target_stats"]["min"] >= 0.0
    assert rep["target_stats"]["max"] <= 1.0


def test_group_fingerprint_order_invariance():
    a = [[0.5, 100.0], [0.5, 0.0]]
    b = [[1.0, 40.0]]
    g_ab = compute_scenario_group_id(a, b)
    g_ba = compute_scenario_group_id(b, a)
    assert g_ab == g_ba, "Reversed A/B pairs must share the exact same group_id"


def test_zero_group_leakage_in_saved_splits():
    split_path = resolve_path("data/splits/split_assignments.csv")
    assert split_path.exists()
    df = pd.read_csv(split_path)
    train_g = set(df.loc[df["split"] == "train", "group_id"])
    test_g = set(df.loc[df["split"] == "test", "group_id"])
    assert len(train_g & test_g) == 0, "Train/test group leakage detected!"

    folds = sorted(int(f) for f in df.loc[df["split"] == "train", "cv_fold"].unique())
    assert len(folds) >= 3
    for i, f1 in enumerate(folds):
        g1 = set(df.loc[df["cv_fold"] == f1, "group_id"])
        for f2 in folds[i + 1:]:
            g2 = set(df.loc[df["cv_fold"] == f2, "group_id"])
            assert len(g1 & g2) == 0, f"Leakage between fold {f1} and fold {f2}!"


def test_no_target_or_leakage_columns_in_features():
    proc_path = resolve_path("data/processed/choices13k_features.parquet")
    assert proc_path.exists()
    df = pd.read_parquet(proc_path)
    forbidden = {"bRate_std", "n"}
    for col in forbidden:
        assert col not in df.columns, f"Forbidden leakage column present: {col}"
