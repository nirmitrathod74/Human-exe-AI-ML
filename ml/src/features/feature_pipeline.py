"""Reusable sklearn-compatible preprocessing pipelines for linear and tree models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

CATEGORICAL_FEATURE_COLS: list[str] = ["LotShapeB"]


def split_feature_columns(columns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Separate engineered feature columns into numeric and categorical lists."""
    cat_cols = [c for c in columns if c in CATEGORICAL_FEATURE_COLS]
    num_cols = [c for c in columns if c not in CATEGORICAL_FEATURE_COLS]
    return num_cols, cat_cols


def build_linear_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scaler: str = "robust",
) -> ColumnTransformer:
    """Build preprocessing pipeline for linear/logistic/MLP models (impute + scale + OHE)."""
    scaler_step = RobustScaler() if scaler == "robust" else StandardScaler()
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", scaler_step),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_tree_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    """Build preprocessing pipeline for tree-based models (no scaling, safe OHE, median impute)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def sanitize_feature_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Replace infinite numeric values with NaN so imputers handle them safely."""
    out = df[feature_cols].copy()
    for c in out.columns:
        if c not in CATEGORICAL_FEATURE_COLS:
            arr = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=np.float64)
            arr[~np.isfinite(arr)] = np.nan
            out[c] = arr
        else:
            out[c] = out[c].astype(str)
    return out
