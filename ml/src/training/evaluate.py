"""Comprehensive evaluation metrics, subgroup checks, bootstrap CIs, and plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.utils.config import resolve_path


def clip_probabilities(
    preds: np.ndarray, lo: float = 0.0, hi: float = 1.0
) -> np.ndarray:
    """Clip continuous predictions into valid probability range [0, 1]."""
    return np.clip(np.asarray(preds, dtype=np.float64), lo, hi)


def fractional_cross_entropy(
    y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-7
) -> float:
    """Compute soft-label binary cross-entropy for continuous proportions in [0, 1]."""
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, 1.0)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Compute full suite of bounded regression / fractional response metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    mse = float(mean_squared_error(yt, yp))
    rmse = math.sqrt(mse)
    mae = float(mean_absolute_error(yt, yp))
    med_ae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 0 else 0.0
    fce = fractional_cross_entropy(yt, yp)
    bias = float(np.mean(yp - yt))

    if len(yt) > 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pr = float(pearsonr(yt, yp).statistic)
        sr = float(spearmanr(yt, yp).statistic)
    else:
        pr = 0.0
        sr = 0.0

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}rmse": rmse,
        f"{p}mae": mae,
        f"{p}mse": mse,
        f"{p}r2": r2,
        f"{p}median_ae": med_ae,
        f"{p}pearson_r": pr,
        f"{p}spearman_r": sr,
        f"{p}fractional_ce": fce,
        f"{p}mean_signed_error": bias,
    }


def compute_calibration_bins(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compare mean predicted aggregate B rate vs observed B rate across prediction bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (y_pred >= lo) & (y_pred < hi)
        else:
            mask = (y_pred >= lo) & (y_pred <= hi)
        count = int(mask.sum())
        if count > 0:
            rows.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}]",
                    "count": count,
                    "mean_predicted": float(np.mean(y_pred[mask])),
                    "mean_observed": float(np.mean(y_true[mask])),
                    "abs_gap": float(
                        abs(np.mean(y_pred[mask]) - np.mean(y_true[mask]))
                    ),
                }
            )
        else:
            rows.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}]",
                    "count": 0,
                    "mean_predicted": np.nan,
                    "mean_observed": np.nan,
                    "abs_gap": np.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_grouped_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, list[float]]:
    """Compute grouped bootstrap 95% confidence intervals for RMSE, MAE, and R2."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_to_idx: dict[Any, np.ndarray] = {}
    for g in unique_groups:
        group_to_idx[g] = np.where(groups == g)[0]

    rmses, maes, r2s = [], [], []
    n_g = len(unique_groups)
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_g, replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        yt = y_true[idx]
        yp = y_pred[idx]
        mse = float(np.mean((yt - yp) ** 2))
        rmses.append(math.sqrt(mse))
        maes.append(float(np.mean(np.abs(yt - yp))))
        r2s.append(float(r2_score(yt, yp)) if np.var(yt) > 0 else 0.0)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "rmse_ci_95": [
            float(np.percentile(rmses, lo_q)),
            float(np.percentile(rmses, hi_q)),
        ],
        "mae_ci_95": [
            float(np.percentile(maes, lo_q)),
            float(np.percentile(maes, hi_q)),
        ],
        "r2_ci_95": [float(np.percentile(r2s, lo_q)), float(np.percentile(r2s, hi_q))],
    }


def compute_subgroup_metrics(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate predictions across feedback, ambiguity, domain sign, complexity, and blocks."""
    results: list[dict[str, Any]] = []

    def _eval_mask(group_name: str, subgroup_label: str, mask: np.ndarray) -> None:
        n = int(mask.sum())
        if n < 5:
            return
        m = compute_regression_metrics(y_true[mask], y_pred[mask])
        results.append(
            {
                "dimension": group_name,
                "subgroup": str(subgroup_label),
                "n_samples": n,
                "rmse": round(m["rmse"], 6),
                "mae": round(m["mae"], 6),
                "r2": round(m["r2"], 6),
                "fractional_ce": round(m["fractional_ce"], 6),
            }
        )

    if "Feedback" in meta_df.columns:
        fb = meta_df["Feedback"].to_numpy()
        _eval_mask("feedback", "no_feedback (0)", fb == 0)
        _eval_mask("feedback", "feedback (1)", fb == 1)

    if "Amb" in meta_df.columns:
        amb = meta_df["Amb"].to_numpy()
        _eval_mask("ambiguity", "non_ambiguous (0)", amb == 0)
        _eval_mask("ambiguity", "ambiguous (1)", amb == 1)

    if "A_all_non_neg" in meta_df.columns and "B_all_non_neg" in meta_df.columns:
        all_gain = (meta_df["A_all_non_neg"].to_numpy() == 1) & (
            meta_df["B_all_non_neg"].to_numpy() == 1
        )
        all_loss = (meta_df["A_all_non_pos"].to_numpy() == 1) & (
            meta_df["B_all_non_pos"].to_numpy() == 1
        )
        mixed = ~(all_gain | all_loss)
        _eval_mask("payoff_domain", "pure_gains", all_gain)
        _eval_mask("payoff_domain", "pure_losses", all_loss)
        _eval_mask("payoff_domain", "mixed_gain_loss", mixed)

    if "B_n_outcomes" in meta_df.columns:
        nb = meta_df["B_n_outcomes"].to_numpy()
        _eval_mask("complexity", "simple (<=2 outcomes)", nb <= 2)
        _eval_mask("complexity", "complex (>2 outcomes)", nb > 2)

    if "Block" in meta_df.columns:
        for blk in sorted(meta_df["Block"].dropna().unique()):
            _eval_mask("block", f"Block {int(blk)}", meta_df["Block"].to_numpy() == blk)

    return results


def generate_eda_plots_and_report(
    train_df: pd.DataFrame,
    target_col: str = "bRate",
) -> Path:
    """Generate EDA plots strictly on training data (after holdout split) and write EDA_REPORT.md."""
    fig_dir = resolve_path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    def _save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=140, bbox_inches="tight")
        plt.close(fig)

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(
        train_df[target_col], bins=35, color="#2563eb", edgecolor="white", alpha=0.85
    )
    ax.set_title("Training Target Distribution (bRate)")
    ax.set_xlabel("Aggregate Proportion Choosing Gamble B (bRate)")
    ax.set_ylabel("Count")
    _save(fig, "eda_target_distribution.png")

    # 2. Gamble A & B EV distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(train_df["A_ev"].clip(-500, 500), bins=40, ax=axes[0], color="#0d9488")
    axes[0].set_title("Gamble A Expected Value (clipped [-500, 500])")
    sns.histplot(train_df["B_ev"].clip(-500, 500), bins=40, ax=axes[1], color="#7c3aed")
    axes[1].set_title("Gamble B Expected Value (clipped [-500, 500])")
    _save(fig, "eda_ev_distributions.png")

    # 3. Risk (std) distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(train_df["A_std"].clip(0, 500), bins=40, ax=axes[0], color="#ea580c")
    axes[0].set_title("Gamble A Std Dev (clipped [0, 500])")
    sns.histplot(train_df["B_std"].clip(0, 500), bins=40, ax=axes[1], color="#dc2626")
    axes[1].set_title("Gamble B Std Dev (clipped [0, 500])")
    _save(fig, "eda_risk_distributions.png")

    # 4. Feedback & Ambiguity vs bRate
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    sns.boxplot(x="Feedback", y=target_col, data=train_df, ax=axes[0])
    axes[0].set_title("bRate by Feedback Condition")
    sns.boxplot(x="Amb", y=target_col, data=train_df, ax=axes[1])
    axes[1].set_title("bRate by Ambiguity Condition")
    _save(fig, "eda_context_distributions.png")

    # 5. EV diff, Variance diff, Loss prob diff vs bRate (sampled for clarity)
    sample = train_df.sample(n=min(3000, len(train_df)), random_state=42)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].scatter(
        sample["ev_diff_symlog"], sample[target_col], alpha=0.25, s=10, color="#2563eb"
    )
    axes[0].set_title("Signed-Log EV Diff vs bRate")
    axes[0].set_xlabel("ev_diff_symlog")
    axes[0].set_ylabel("bRate")

    axes[1].scatter(
        sample["std_diff_symlog"], sample[target_col], alpha=0.25, s=10, color="#dc2626"
    )
    axes[1].set_title("Signed-Log Std Diff vs bRate")
    axes[1].set_xlabel("std_diff_symlog")

    axes[2].scatter(
        sample["p_loss_diff"], sample[target_col], alpha=0.25, s=10, color="#059669"
    )
    axes[2].set_title("Loss Prob Diff vs bRate")
    axes[2].set_xlabel("p_loss_diff")
    _save(fig, "eda_key_relationships.png")

    # 6. Correlation heatmap of core features
    corr_cols = [
        target_col,
        "ev_diff",
        "ev_diff_norm",
        "ev_diff_symlog",
        "std_diff",
        "std_diff_symlog",
        "p_loss_diff",
        "p_gain_diff",
        "entropy_diff",
        "b_fosd_a",
        "a_fosd_b",
        "Feedback",
        "Amb",
        "LotNumB",
    ]
    corr_cols = [c for c in corr_cols if c in train_df.columns]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        train_df[corr_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Heatmap (Training Split Only)")
    _save(fig, "eda_correlation_heatmap.png")

    # 7. Lottery complexity vs bRate
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.boxplot(
        x=train_df["B_n_outcomes"].clip(upper=9).astype(int),
        y=train_df[target_col],
        ax=ax,
    )
    ax.set_title("Gamble B Outcome Count (capped at 9+) vs bRate")
    ax.set_xlabel("Number of Distinct Outcomes in B")
    ax.set_ylabel("bRate")
    _save(fig, "eda_complexity_vs_brate.png")

    # Write EDA_REPORT.md
    ev_corr = float(train_df["ev_diff_symlog"].corr(train_df[target_col]))
    pl_corr = float(train_df["p_loss_diff"].corr(train_df[target_col]))
    std_corr = float(train_df["std_diff_symlog"].corr(train_df[target_col]))
    lines = [
        "# Exploratory Data Analysis Report (Training Split Only)",
        "",
        "All EDA statistics and plots were generated strictly from the **training split** after group-aware holdout separation.",
        "",
        "## Dataset Summary (Train)",
        f"- Rows: {len(train_df)}",
        f"- Target (`{target_col}`) mean: {train_df[target_col].mean():.4f}, std: {train_df[target_col].std():.4f}, median: {train_df[target_col].median():.4f}",
        f"- Target min / max: {train_df[target_col].min():.4f} / {train_df[target_col].max():.4f}",
        f"- Feedback=1 fraction: {train_df['Feedback'].mean():.4f}"
        if "Feedback" in train_df.columns
        else "",
        f"- Ambiguous (Amb=1) fraction: {train_df['Amb'].mean():.4f}"
        if "Amb" in train_df.columns
        else "",
        "",
        "## Key Statistical Associations (Non-Causal)",
        f"- Pearson corr(`ev_diff_symlog`, `bRate`): **{ev_corr:.4f}**",
        f"- Pearson corr(`std_diff_symlog`, `bRate`): **{std_corr:.4f}**",
        f"- Pearson corr(`p_loss_diff`, `bRate`): **{pl_corr:.4f}**",
        f"- B first-order stochastically dominates A (`b_fosd_a==1`): {int(train_df['b_fosd_a'].sum())} problems",
        f"- A first-order stochastically dominates B (`a_fosd_b==1`): {int(train_df['a_fosd_b'].sum())} problems",
        "",
        "> Note: Correlations describe statistical associations in this aggregate experimental dataset and do not imply causal mechanisms or individual psychological traits.",
        "",
        "## Generated Figures",
        "- `reports/figures/eda_target_distribution.png`",
        "- `reports/figures/eda_ev_distributions.png`",
        "- `reports/figures/eda_risk_distributions.png`",
        "- `reports/figures/eda_context_distributions.png`",
        "- `reports/figures/eda_key_relationships.png`",
        "- `reports/figures/eda_correlation_heatmap.png`",
        "- `reports/figures/eda_complexity_vs_brate.png`",
    ]
    report_path = resolve_path("EDA_REPORT.md")
    report_path.write_text(
        "\n".join(l for l in lines if l is not None) + "\n", encoding="utf-8"
    )
    return report_path


def generate_evaluation_plots(
    model_comparison_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    best_model_name: str,
) -> None:
    """Generate model comparison, actual-vs-predicted, residual, and calibration plots."""
    fig_dir = resolve_path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Model comparison bar chart (CV RMSE)
    df_sorted = model_comparison_df.sort_values("cv_rmse_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = [
        "#16a34a" if m == best_model_name else "#3b82f6"
        for m in df_sorted["model_name"]
    ]
    ax.barh(
        df_sorted["model_name"],
        df_sorted["cv_rmse_mean"],
        xerr=df_sorted["cv_rmse_std"],
        color=colors,
        alpha=0.9,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Cross-Validated RMSE (lower is better)")
    ax.set_title("Model Comparison (5-Fold GroupKFold CV RMSE ± Std)")
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison_cv_rmse.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Actual vs Predicted (Test)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.scatter(y_test, y_pred_test, alpha=0.28, s=12, color="#2563eb")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.5, label="Ideal y = x")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Observed Aggregate Choice Rate (bRate)")
    ax.set_ylabel("Predicted Aggregate Choice Rate")
    ax.set_title(f"Test Set: Actual vs Predicted ({best_model_name})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "test_actual_vs_predicted.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. Residuals
    residuals = y_test - y_pred_test
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(residuals, bins=40, kde=True, ax=axes[0], color="#7c3aed")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_title("Test Residual Distribution (y - y_hat)")
    axes[0].set_xlabel("Residual")

    axes[1].scatter(y_pred_test, residuals, alpha=0.25, s=12, color="#0d9488")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Residuals vs Predicted Values")
    axes[1].set_xlabel("Predicted bRate")
    axes[1].set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(fig_dir / "test_residuals.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 4. Calibration bins
    cal_df = compute_calibration_bins(y_test, y_pred_test, n_bins=10).dropna()
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect agreement")
    ax.plot(
        cal_df["mean_predicted"],
        cal_df["mean_observed"],
        "o-",
        color="#16a34a",
        linewidth=2,
        markersize=7,
        label=best_model_name,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted bRate (Bin)")
    ax.set_ylabel("Mean Observed bRate (Bin)")
    ax.set_title("Prediction Bin Agreement (Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "test_calibration_bins.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
