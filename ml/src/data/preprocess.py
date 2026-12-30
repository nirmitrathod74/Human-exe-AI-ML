"""Consolidation and preprocessing of raw Choices13K records into interim parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger("human_exe_ml.preprocess")


def load_validated_raw_data(
    config_path: str | Path = "configs/data.yaml",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV (preserving original csv_row_index) and JSON problems, excluding quarantined rows."""
    cfg = load_yaml(config_path)
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    rejected_path = resolve_path("reports/data_quality/rejected_rows.csv")

    df = pd.read_csv(raw_dir / "c13k_selections.csv")
    df.insert(0, "csv_row_index", df.index.astype(int))

    # Normalize column names consistently if lowercase
    rename_map = {}
    if "feedback" in df.columns and "Feedback" not in df.columns:
        rename_map["feedback"] = "Feedback"
    if "Problem" in df.columns and "problem" not in df.columns:
        rename_map["Problem"] = "problem"
    if rename_map:
        df = df.rename(columns=rename_map)

    with (raw_dir / "c13k_problems.json").open("r", encoding="utf-8") as f:
        problems_json: dict[str, Any] = json.load(f)

    if rejected_path.exists():
        rej = pd.read_csv(rejected_path)
        if len(rej) > 0 and "csv_row_index" in rej.columns:
            bad_indices = set(rej["csv_row_index"].astype(int).tolist())
            before = len(df)
            df = df[~df["csv_row_index"].isin(bad_indices)].copy()
            logger.info(
                "Excluded %d quarantined rows (kept %d/%d).",
                before - len(df),
                len(df),
                before,
            )

    # Sort safely without losing csv_row_index
    df = df.reset_index(drop=True)
    return df, problems_json


def save_sample_dataset(df: pd.DataFrame, n_rows: int = 50) -> Path:
    """Save a small representative sample for smoke inspection."""
    sample_dir = resolve_path("data/sample")
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_path = sample_dir / "choices13k_features_sample.csv"
    df.head(n_rows).to_csv(sample_path, index=False)
    return sample_path
