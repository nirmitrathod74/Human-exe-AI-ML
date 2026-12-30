"""Smoke tests for model training, missing value handling, and bounded predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.real_training

from src.features.feature_pipeline import sanitize_feature_frame, split_feature_columns
from src.models.risk_prediction import build_model_pipeline
from src.training.evaluate import clip_probabilities


def _tiny_dataset(n: int = 80):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "ev_diff": rng.normal(0, 10, size=n),
            "std_diff": rng.normal(0, 5, size=n),
            "p_loss_diff": rng.uniform(-0.5, 0.5, size=n),
            "Feedback": rng.integers(0, 2, size=n).astype(float),
            "LotShapeB": rng.choice(["0", "1", "2", "3"], size=n),
        }
    )
    # Introduce missing values to verify imputers work cleanly
    df.loc[0:4, "ev_diff"] = np.nan
    df.loc[5:7, "std_diff"] = np.inf
    y = np.clip(
        0.5
        + 0.02 * np.nan_to_num(df["ev_diff"].to_numpy())
        + rng.normal(0, 0.05, size=n),
        0.0,
        1.0,
    )
    return df, y


def test_smoke_train_all_core_families_and_bounds():
    df, y = _tiny_dataset()
    feat_cols = list(df.columns)
    X = sanitize_feature_frame(df, feat_cols)
    num_cols, cat_cols = split_feature_columns(feat_cols)

    for name in (
        "mean_baseline",
        "ev_heuristic",
        "ridge",
        "fractional_logit",
        "hist_gbr",
    ):
        pipe = build_model_pipeline(name, num_cols, cat_cols, seed=42, n_jobs=2)
        pipe.fit(X, y)
        preds = clip_probabilities(pipe.predict(X))
        assert preds.shape == (len(df),)
        assert np.all(np.isfinite(preds))
        assert np.all((preds >= 0.0) & (preds <= 1.0))
