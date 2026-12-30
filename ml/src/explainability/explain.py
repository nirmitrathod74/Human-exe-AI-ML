"""SHAP and permutation feature importance explainability."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.utils.config import resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write_json

logger = get_logger("human_exe_ml.explain")


def _get_transformed_feature_names(preprocessor: Any, fallback_n: int) -> list[str]:
    try:
        names = list(preprocessor.get_feature_names_out())
        return [n.replace("num__", "").replace("cat__", "") for n in names]
    except (AttributeError, NotImplementedError, ValueError):
        return [f"f_{i}" for i in range(fallback_n)]


def generate_explanations(
    pipe: Any,
    model_name: str,
    X_sample: pd.DataFrame,
    y_sample: np.ndarray,
    max_samples: int = 400,
) -> dict[str, Any]:
    """Generate global feature importance, SHAP summary plot (when supported), and local examples."""
    fig_dir = resolve_path("reports/figures")
    metrics_dir = resolve_path("reports/metrics")
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    n = min(max_samples, len(X_sample))
    X_sub = X_sample.sample(n=n, random_state=42)
    y_sub = (
        y_sample[X_sub.index.to_numpy()]
        if hasattr(X_sub.index, "to_numpy")
        else y_sample[:n]
    )
    X_sub = X_sub.reset_index(drop=True)

    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]
    X_trans = preprocessor.transform(X_sub)
    feat_names = _get_transformed_feature_names(preprocessor, X_trans.shape[1])

    method_used = "permutation"
    local_examples: list[dict[str, Any]] = []

    try:
        import shap

        if model_name in {
            "xgboost",
            "lightgbm",
            "catboost",
            "random_forest",
            "extra_trees",
            "hist_gbr",
        }:
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(X_trans)
            mean_abs = np.mean(np.abs(shap_vals), axis=0)
            method_used = "shap_tree_explainer"

            # Global SHAP bar + summary plot
            fig = plt.figure(figsize=(9, 6))
            shap.summary_plot(
                shap_vals, X_trans, feature_names=feat_names, max_display=20, show=False
            )
            plt.title(
                f"SHAP Summary Plot ({model_name}) - Statistical Contributions (Non-Causal)"
            )
            plt.tight_layout()
            plt.savefig(fig_dir / "shap_summary.png", dpi=140, bbox_inches="tight")
            plt.close(fig)

            # Local examples (first 3 rows)
            for idx in range(min(3, len(X_sub))):
                contribs = sorted(
                    zip(feat_names, shap_vals[idx]),
                    key=lambda t: abs(float(t[1])),
                    reverse=True,
                )[:8]
                local_examples.append(
                    {
                        "sample_idx": idx,
                        "predicted_bRate": float(
                            np.clip(
                                estimator.predict(X_trans[idx : idx + 1])[0], 0.0, 1.0
                            )
                        ),
                        "top_contributions": [
                            {"feature": f, "shap_value": round(float(v), 5)}
                            for f, v in contribs
                        ],
                    }
                )
        else:
            raise RuntimeError("Using permutation importance for non-tree estimator.")
    except Exception as exc:  # noqa: BLE001  # Fall back to permutation importance on any SHAP failure
        logger.warning(
            "SHAP unavailable/failed (%s); falling back to permutation importance.", exc
        )
        perm = permutation_importance(
            pipe,
            X_sub,
            y_sub,
            n_repeats=5,
            random_state=42,
            scoring="neg_root_mean_squared_error",
        )
        mean_abs = np.maximum(0.0, perm.importances_mean)
        feat_names = list(X_sub.columns)

    # Save global importance CSV & plot
    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": mean_abs})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(metrics_dir / "feature_importance.csv", index=False)

    top20 = imp_df.head(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top20["feature"], top20["importance"], color="#0d9488")
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean |SHAP value|"
        if "shap" in method_used
        else "Permutation Importance (RMSE increase)"
    )
    ax.set_title(f"Top 20 Feature Importances ({model_name})")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_importance_top20.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "method": method_used,
        "model_name": model_name,
        "n_samples_explained": n,
        "note": "Values reflect statistical model contributions on aggregate data, not causal psychological traits.",
        "top_15_features": imp_df.head(15).to_dict(orient="records"),
        "local_examples": local_examples,
    }
    atomic_write_json(metrics_dir / "explainability_summary.json", payload)
    return payload
