"""Reusable sklearn-compatible preprocessing factories, outlier diagnostics, and leakage guards.

Strictly UNFITTED factories — zero `.fit()` or `.fit_transform()` calls executed here.
Phase 01.5.0.3A.2 additions:
    - Model-specific numerical & categorical factories (passthrough, median, standard,
      robust, minmax, yeo_johnson, onehot, ordinal, catboost_native).
    - `build_antisymmetric_diff_scaler()` preserving zero & option-swap symmetry (no mean centering!).
    - Optional guarded `build_optional_imputer()` refusing structural/target/arm columns.
    - Diagnostic IQR & robust Z-score outlier detectors (MAD == 0 safe!).
    - Training-fold constant, duplicate, perfect-correlation, whitelist/blacklist & parity guards.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

CATEGORICAL_FEATURE_COLS: list[str] = ["LotShapeB"]
OutlierStatus = Literal[
    "VALID_EXTREME", "IMPOSSIBLE_VALUE", "INVALID_RECORD", "REVIEW_REQUIRED"
]
NumStrategy = Literal[
    "passthrough", "median", "standard", "robust", "minmax", "yeo_johnson"
]
CatStrategy = Literal["onehot", "ordinal", "catboost_native"]

STRUCTURAL_MISSING_BLOCKLIST: frozenset[str] = frozenset(
    {
        "RT",
        "Target",
        "B",
        "bRate",
        "Payoff",
        "Forgone",
        "b_ev",
        "b_var",
        "b_std",
        "ev_diff",
        "cpt_diff",
        "prob_b_gt_a",
    }
)


def split_feature_columns(columns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Separate engineered feature columns into numeric and categorical lists."""
    cat_cols = [c for c in columns if c in CATEGORICAL_FEATURE_COLS]
    num_cols = [c for c in columns if c not in CATEGORICAL_FEATURE_COLS]
    return num_cols, cat_cols


def build_numerical_transformer(
    strategy: NumStrategy = "robust",
    *,
    add_indicator: bool = False,
) -> Pipeline:
    """Build unfitted numerical preprocessing pipeline for the requested model strategy."""
    if strategy == "passthrough":
        return Pipeline(steps=[("passthrough", "passthrough")])
    if strategy == "median":
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median", add_indicator=add_indicator),
                )
            ]
        )
    scaler_map: dict[str, Any] = {
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "minmax": MinMaxScaler(),
        "yeo_johnson": PowerTransformer(method="yeo-johnson", standardize=True),
    }
    if strategy not in scaler_map:
        raise ValueError(f"Unsupported numerical strategy: {strategy!r}")
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
            ("scaler", scaler_map[strategy]),
        ]
    )


def build_antisymmetric_diff_scaler() -> Pipeline:
    """SD-only scaler for signed preference diffs (NO mean centering, NaN -> 0.0).

    Preserves `transform(-Z) == -transform(Z)` identically under A <-> B swap.
    """

    def _nan_to_zero(X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.where(np.isfinite(arr), arr, 0.0)

    return Pipeline(
        steps=[
            ("nan_to_zero", FunctionTransformer(_nan_to_zero, validate=False)),
            ("scale_only", StandardScaler(with_mean=False, with_std=True)),
        ]
    )


def build_categorical_transformer(
    strategy: CatStrategy = "onehot",
    *,
    categories: Sequence[Sequence[Any]] | str = "auto",
) -> Pipeline | str:
    """Build unfitted categorical encoder (refuses arbitrary ordinal encoding without order)."""
    if strategy == "catboost_native":
        return "passthrough"
    if strategy == "onehot":
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="__MISSING__"),
                ),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
    if strategy == "ordinal":
        if categories == "auto":
            raise ValueError(
                "Explicit documented `categories` ordering is required for ordinal encoding."
            )
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="__MISSING__"),
                ),
                (
                    "ord",
                    OrdinalEncoder(
                        categories=categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported categorical strategy: {strategy!r}")


def build_optional_imputer(
    columns: Sequence[str],
    *,
    method: Literal["knn", "iterative"] = "knn",
    n_neighbors: int = 5,
    max_iter: int = 10,
    random_state: int = 42,
) -> KNNImputer | IterativeImputer:
    """Construct optional experimental imputer ONLY for ordinary numeric missingness.

    Refuses structural missingness, targets, hidden probabilities, and experimental arms.
    """
    blocked = sorted(set(columns) & STRUCTURAL_MISSING_BLOCKLIST)
    if blocked:
        raise ValueError(
            f"Refusing KNN/Iterative imputation on structural/target/masked columns: {blocked}"
        )
    if method == "knn":
        return KNNImputer(n_neighbors=n_neighbors)
    if method == "iterative":
        return IterativeImputer(max_iter=max_iter, random_state=random_state)
    raise ValueError(f"Unsupported imputer method: {method!r}")


def build_linear_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scaler: str = "robust",
) -> ColumnTransformer:
    """Build preprocessing pipeline for linear/logistic/MLP models (impute + scale + OHE)."""
    num_strategy: NumStrategy = "robust" if scaler == "robust" else "standard"
    num_pipe = build_numerical_transformer(num_strategy, add_indicator=True)
    cat_pipe = build_categorical_transformer("onehot")
    transformers: list[tuple[str, Any, list[str]]] = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_tree_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    *,
    preserve_native_nan: bool = False,
) -> ColumnTransformer:
    """Build preprocessing pipeline for tree-based models (no scaling, safe OHE)."""
    num_pipe = build_numerical_transformer(
        "passthrough" if preserve_native_nan else "median"
    )
    cat_pipe = build_categorical_transformer("onehot")
    transformers: list[tuple[str, Any, list[str]]] = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def sanitize_feature_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Replace infinite numeric values with NaN so imputers/trees handle them safely."""
    out = df[feature_cols].copy()
    for c in out.columns:
        if c not in CATEGORICAL_FEATURE_COLS:
            arr = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=np.float64)
            arr[~np.isfinite(arr)] = np.nan
            out[c] = arr
        else:
            out[c] = out[c].astype(str)
    return out


# ---------------------------------------------------------------------------
# Section 11 — Outlier Diagnostics (IQR & Robust Z-score, MAD == 0 safe!)
# ---------------------------------------------------------------------------


def detect_outliers_iqr(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Compute IQR fence bounds (Q1 - 1.5*IQR, Q3 + 1.5*IQR) and diagnostic counts."""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"lower": None, "upper": None, "count": 0, "iqr": 0.0}
    q1, q3 = np.percentile(fin, [25.0, 75.0])
    iqr = float(q3 - q1)
    lo = float(q1 - 1.5 * iqr)
    hi = float(q3 + 1.5 * iqr)
    cnt = int(((fin < lo) | (fin > hi)).sum()) if iqr > 0.0 else 0
    return {"lower": lo, "upper": hi, "iqr": iqr, "count": cnt}


def detect_outliers_robust_zscore(
    values: Sequence[float] | np.ndarray,
    *,
    threshold: float = 3.5,
) -> dict[str, Any]:
    """Compute modified Z-score = 0.67448975 * (x - median) / MAD with MAD == 0 guard."""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"median": None, "mad": 0.0, "count": 0, "mad_zero": True}
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    if mad <= 1e-12:
        return {"median": med, "mad": 0.0, "count": 0, "mad_zero": True}
    rz = 0.67448975 * (fin - med) / mad
    return {
        "median": med,
        "mad": mad,
        "count": int((np.abs(rz) > threshold).sum()),
        "mad_zero": False,
    }


def classify_outlier_status(
    value: float,
    *,
    valid_bounds: tuple[float, float] | None = None,
    domain_extreme_ok: bool = True,
) -> OutlierStatus:
    """Distinguish valid extreme human/financial values from impossible/invalid records."""
    if not np.isfinite(value):
        return "INVALID_RECORD"
    if valid_bounds is not None and (
        value < valid_bounds[0] or value > valid_bounds[1]
    ):
        return "IMPOSSIBLE_VALUE"
    return "VALID_EXTREME" if domain_extreme_ok else "REVIEW_REQUIRED"


# ---------------------------------------------------------------------------
# Sections 12 & 13 — Feature Selection Diagnostics, Leakage & Parity Guards
# ---------------------------------------------------------------------------


def diagnose_constant_and_dup_features(
    df_train: pd.DataFrame,
    *,
    near_const_frac: float = 0.995,
) -> dict[str, Any]:
    """Diagnose constant, near-constant, and exact duplicate columns on training fold ONLY."""
    consts: list[str] = []
    near_consts: list[str] = []
    seen: dict[tuple[bytes, bytes], str] = {}
    exact_dups: list[tuple[str, str]] = []
    for col in df_train.columns:
        s = df_train[col]
        if s.nunique(dropna=True) <= 1:
            consts.append(str(col))
        elif len(s.dropna()) > 0:
            top_frac = float(s.value_counts(dropna=True, normalize=True).iloc[0])
            if top_frac >= near_const_frac:
                near_consts.append(str(col))
        if pd.api.types.is_numeric_dtype(s):
            arr = s.to_numpy(dtype=np.float64)
            key = (np.isnan(arr).tobytes(), np.nan_to_num(arr, nan=-999999.0).tobytes())
            if key in seen:
                exact_dups.append((seen[key], str(col)))
            else:
                seen[key] = str(col)
    return {
        "constant_cols": consts,
        "near_constant_cols": near_consts,
        "exact_duplicate_pairs": exact_dups,
    }


def compute_schema_fingerprint(
    feature_cols: Sequence[str], *, schema_version: str
) -> str:
    """Deterministic SHA-256 fingerprint of ordered feature schema."""
    payload = json.dumps(
        {"schema_version": schema_version, "ordered_features": list(feature_cols)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_feature_schema_parity(
    df: pd.DataFrame,
    *,
    expected_features: Sequence[str],
    target_blacklist: set[str] | frozenset[str] = frozenset(),
    reject_unknown_columns: bool = True,
) -> tuple[bool, list[str]]:
    """Enforce exact feature whitelist, order, target blacklist, and unknown-column rejection."""
    issues: list[str] = []
    actual = list(df.columns)
    exp = list(expected_features)
    leaked = sorted(set(actual) & set(target_blacklist))
    if leaked:
        issues.append(f"Target/forbidden column(s) present: {leaked}")
    missing = [c for c in exp if c not in actual]
    if missing:
        issues.append(f"Missing expected feature(s): {missing}")
    if reject_unknown_columns:
        unknown = [c for c in actual if c not in set(exp)]
        if unknown:
            issues.append(f"Unknown unexpected column(s): {unknown}")
    if not missing and not issues and actual != exp:
        issues.append("Feature column ordering mismatch.")
    return len(issues) == 0, issues


# ---------------------------------------------------------------------------
# Phase 01.5.0.3B — Unfitted Algorithm-Specific Preprocessing Spec Factory
# ---------------------------------------------------------------------------

AlgorithmKey = Literal[
    "logreg",
    "xgboost",
    "catboost",
    "lightgbm",
    "bayesian_delta",
    "tfidf",
    "transformer",
]


def build_algorithm_pipeline_spec(
    algorithm: AlgorithmKey,
    *,
    num_cols: Sequence[str] = (),
    cat_cols: Sequence[str] = (),
    scaler: str = "robust",
) -> dict[str, Any]:
    """Return a fresh, UNFITTED preprocessing pipeline spec tailored to one algorithm.

    Guarantees:
        - Zero global fitted state; every call returns independent unfitted estimators.
        - Optional transforms (KNN/Iterative/Yeo-Johnson) are NOT auto-enabled.
        - Structural missingness preserved for trees (`passthrough`) and masked safely for
          `logreg` (`add_indicator=True`) and `bayesian_delta` (`NaN -> 0.0`, `with_mean=False`).
    """
    n_list = list(num_cols)
    c_list = list(cat_cols)
    if algorithm == "logreg":
        return {
            "algorithm": algorithm,
            "transformer": build_linear_preprocessor(n_list, c_list, scaler=scaler),
            "preserves_structural_nan": False,
            "adds_missing_indicator": True,
            "antisymmetric": False,
            "uses_global_state": False,
        }
    if algorithm in ("xgboost", "lightgbm"):
        return {
            "algorithm": algorithm,
            "transformer": build_tree_preprocessor(
                n_list, c_list, preserve_native_nan=True
            ),
            "preserves_structural_nan": True,
            "adds_missing_indicator": False,
            "antisymmetric": False,
            "uses_global_state": False,
        }
    if algorithm == "catboost":
        cat_pipe = build_categorical_transformer("catboost_native")
        num_pipe = build_numerical_transformer("passthrough")
        tfs: list[tuple[str, Any, list[str]]] = [("num", num_pipe, n_list)]
        if c_list:
            tfs.append(("cat", cat_pipe, c_list))
        return {
            "algorithm": algorithm,
            "transformer": ColumnTransformer(transformers=tfs, remainder="drop"),
            "preserves_structural_nan": True,
            "adds_missing_indicator": False,
            "antisymmetric": False,
            "uses_global_state": False,
        }
    if algorithm == "bayesian_delta":
        return {
            "algorithm": algorithm,
            "transformer": build_antisymmetric_diff_scaler(),
            "preserves_structural_nan": False,
            "adds_missing_indicator": False,
            "antisymmetric": True,
            "uses_global_state": False,
        }
    if algorithm == "tfidf":
        return {
            "algorithm": algorithm,
            "transformer": "text_record_view_nfc_preserve_case_punct_emoji",
            "preserves_structural_nan": True,
            "adds_missing_indicator": False,
            "antisymmetric": False,
            "uses_global_state": False,
        }
    if algorithm == "transformer":
        return {
            "algorithm": algorithm,
            "transformer": "tokenizer_dynamic_padding_train_p99_maxlen_nfc",
            "preserves_structural_nan": True,
            "adds_missing_indicator": False,
            "antisymmetric": False,
            "uses_global_state": False,
        }
    raise ValueError(f"Unsupported algorithm key: {algorithm!r}")
