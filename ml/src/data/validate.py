"""Automated data validation and quality reporting for Choices13K."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write_json, atomic_write_text, utc_now_iso

logger = get_logger("human_exe_ml.validate")


def _validate_gamble_distribution(
    dist: Any,
    label: str,
    prob_bound_tol: float,
    prob_sum_tol: float,
) -> list[str]:
    """Validate a single gamble distribution list of [probability, payoff] pairs."""
    issues: list[str] = []
    if not isinstance(dist, list) or len(dist) == 0:
        return [f"missing_or_empty_{label}"]

    prob_sum = 0.0
    for idx, pair in enumerate(dist):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            issues.append(f"invalid_pair_shape_{label}_{idx}")
            continue
        p, x = pair[0], pair[1]
        if not isinstance(p, (int, float)) or not isinstance(x, (int, float)):
            issues.append(f"non_numeric_pair_{label}_{idx}")
            continue
        if not math.isfinite(p) or not math.isfinite(x):
            issues.append(f"non_finite_pair_{label}_{idx}")
            continue
        if p < -prob_bound_tol or p > 1.0 + prob_bound_tol:
            issues.append(f"prob_out_of_bounds_{label}_{idx}")
        prob_sum += float(p)

    if abs(prob_sum - 1.0) > prob_sum_tol:
        issues.append(f"prob_sum_invalid_{label}_{prob_sum:.6f}")
    return issues


def validate_choices13k(
    config_path: str | Path = "configs/data.yaml",
) -> dict[str, Any]:
    """Run comprehensive validation checks on raw Choices13K CSV and JSON."""
    cfg = load_yaml(config_path)
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"])
    val_cfg = cfg["validation"]
    reports_dir = resolve_path("reports/data_quality")
    reports_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / "c13k_selections.csv"
    json_path = raw_dir / "c13k_problems.json"

    if not csv_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Missing raw dataset files in {raw_dir}")

    # Load preserving original CSV row index as explicit column
    df = pd.read_csv(csv_path)
    df.insert(0, "csv_row_index", df.index.astype(int))

    with json_path.open("r", encoding="utf-8") as f:
        problems_json: dict[str, Any] = json.load(f)

    expected_cols: list[str] = val_cfg["expected_csv_columns"]
    actual_cols = [c for c in df.columns if c != "csv_row_index"]
    missing_cols = [c for c in expected_cols if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in expected_cols]

    # Normalize Problem/Feedback column lookup case-insensitively while preserving raw report names
    col_map_lower = {c.lower(): c for c in actual_cols}
    problem_col = col_map_lower.get("problem", "Problem")
    feedback_col = col_map_lower.get("feedback", "Feedback")
    target_col = val_cfg["target_col"]
    prob_bound_tol = float(val_cfg["prob_bound_tolerance"])
    prob_sum_tol = float(val_cfg["prob_sum_tolerance"])

    # Missing values table
    missing_records = []
    for col in actual_cols:
        n_miss = int(df[col].isna().sum())
        missing_records.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": n_miss,
                "missing_pct": round(100.0 * n_miss / max(1, len(df)), 4),
                "nunique": int(df[col].nunique(dropna=True)),
            }
        )
    missing_df = pd.DataFrame(missing_records)
    missing_df.to_csv(reports_dir / "missing_values.csv", index=False)

    # Duplicates
    dup_exact = df[actual_cols].duplicated(keep=False)
    dup_problem = (
        df[problem_col].duplicated(keep=False)
        if problem_col in df.columns
        else pd.Series(False, index=df.index)
    )
    dup_sel_cols = ["csv_row_index"] + [
        c for c in [problem_col, feedback_col, "bRate"] if c in df.columns
    ]
    dup_records = df.loc[dup_exact | dup_problem, dup_sel_cols].copy()
    dup_records["is_exact_row_dup"] = dup_exact.loc[dup_records.index].values
    dup_records["is_dup_problem_id"] = dup_problem.loc[dup_records.index].values
    dup_records.to_csv(reports_dir / "duplicates.csv", index=False)

    # Constant columns
    constant_cols = [c for c in actual_cols if df[c].nunique(dropna=False) <= 1]

    # Infinite values in numeric columns
    num_cols = df[actual_cols].select_dtypes(include=[np.number]).columns.tolist()
    inf_counts = {
        c: int(np.isinf(df[c].to_numpy(dtype=float, na_value=np.nan)).sum())
        for c in num_cols
    }
    inf_counts_nonzero = {k: v for k, v in inf_counts.items() if v > 0}

    # Categorical summaries
    cat_summary: dict[str, list[Any]] = {}
    for c in actual_cols:
        if df[c].dtype == "object" or c in {
            "LotShapeB",
            "Corr",
            "Amb",
            feedback_col,
            "Block",
        }:
            vals = df[c].dropna().unique().tolist()
            if len(vals) <= 30:
                cat_summary[c] = sorted(vals, key=lambda x: str(x))

    # Row-level & JSON alignment validation
    rejected_rows: list[dict[str, Any]] = []
    json_keys_set = {str(k) for k in problems_json}
    csv_indices_set = {str(int(i)) for i in df["csv_row_index"].values}
    json_keys_not_in_csv = len(json_keys_set - csv_indices_set)

    valid_json_alignments = 0
    for row in df.itertuples(index=False):
        reasons: list[str] = []
        ridx = str(int(row.csv_row_index))

        # Target checks
        brate = getattr(row, target_col, np.nan)
        if pd.isna(brate) or not math.isfinite(float(brate)):
            reasons.append("invalid_or_missing_bRate")
        elif float(brate) < -prob_bound_tol or float(brate) > 1.0 + prob_bound_tol:
            reasons.append(f"bRate_out_of_bounds_{brate}")

        # Participant count n
        n_val = getattr(row, "n", np.nan)
        if pd.isna(n_val) or not math.isfinite(float(n_val)) or float(n_val) <= 0:
            reasons.append(f"invalid_participant_count_{n_val}")

        # CSV probability columns check
        for pcol in ("pHa", "pHb"):
            if hasattr(row, pcol):
                pv = getattr(row, pcol)
                if pd.notna(pv) and (
                    not math.isfinite(float(pv))
                    or float(pv) < -prob_bound_tol
                    or float(pv) > 1.0 + prob_bound_tol
                ):
                    reasons.append(f"invalid_{pcol}_{pv}")

        # JSON alignment check (keyed by CSV row index)
        entry = problems_json.get(ridx)
        if entry is None:
            reasons.append("missing_json_entry_for_csv_row_index")
        elif not isinstance(entry, dict):
            reasons.append("json_entry_not_dict")
        else:
            a_issues = _validate_gamble_distribution(
                entry.get("A"), "A", prob_bound_tol, prob_sum_tol
            )
            b_issues = _validate_gamble_distribution(
                entry.get("B"), "B", prob_bound_tol, prob_sum_tol
            )
            reasons.extend(a_issues)
            reasons.extend(b_issues)
            if not a_issues and not b_issues:
                valid_json_alignments += 1

        if reasons:
            rejected_rows.append(
                {
                    "csv_row_index": int(row.csv_row_index),
                    "problem": getattr(row, problem_col, None),
                    "bRate": brate,
                    "n": n_val,
                    "rejection_reasons": ";".join(reasons),
                }
            )

    rejected_df = pd.DataFrame(
        rejected_rows,
        columns=["csv_row_index", "problem", "bRate", "n", "rejection_reasons"],
    )
    rejected_df.to_csv(reports_dir / "rejected_rows.csv", index=False)

    # Check if there are legitimate negative payouts (do NOT reject them)
    neg_payoff_cols = {}
    for col in ("Ha", "La", "Hb", "Lb"):
        if col in df.columns:
            neg_payoff_cols[col] = int((df[col] < 0).sum())

    validation_report: dict[str, Any] = {
        "validated_at_utc": utc_now_iso(),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "num_rows": len(df),
        "num_columns": len(actual_cols),
        "actual_columns": actual_cols,
        "missing_expected_columns": missing_cols,
        "extra_unexpected_columns": extra_cols,
        "json_num_keys": len(problems_json),
        "json_keys_not_in_csv": int(json_keys_not_in_csv),
        "valid_json_alignments": int(valid_json_alignments),
        "exact_duplicate_rows": int(dup_exact.sum()),
        "duplicate_problem_ids": int(dup_problem.sum()),
        "constant_columns": constant_cols,
        "infinite_value_columns": inf_counts_nonzero,
        "negative_payoff_counts_retained": neg_payoff_cols,
        "categorical_unique_values": cat_summary,
        "target_stats": {
            "min": float(df[target_col].min()),
            "max": float(df[target_col].max()),
            "mean": float(df[target_col].mean()),
            "std": float(df[target_col].std()),
            "median": float(df[target_col].median()),
        },
        "rejected_rows_count": len(rejected_rows),
        "valid_rows_count": len(df) - len(rejected_rows),
        "schema_ok": len(rejected_rows) == 0
        and len(missing_cols) == 0
        and valid_json_alignments == len(df),
    }

    atomic_write_json(reports_dir / "data_validation.json", validation_report)

    summary_lines = [
        "# Choices13K Data Quality Summary",
        "",
        f"- **Validated UTC**: {validation_report['validated_at_utc']}",
        f"- **Rows**: {validation_report['num_rows']}",
        f"- **Columns**: {validation_report['num_columns']}",
        f"- **JSON Entries**: {validation_report['json_num_keys']}",
        f"- **Valid CSV-JSON Alignments**: {validation_report['valid_json_alignments']}",
        f"- **Rejected Rows**: {validation_report['rejected_rows_count']}",
        f"- **Exact Duplicate Rows**: {validation_report['exact_duplicate_rows']}",
        f"- **Duplicate `problem` IDs**: {validation_report['duplicate_problem_ids']} (expected when problems appear in multiple conditions like Feedback=0 vs Feedback=1)",
        f"- **Constant Columns**: {validation_report['constant_columns']}",
        f"- **Infinite Numeric Values**: {validation_report['infinite_value_columns']}",
        f"- **Missing Expected Columns**: {validation_report['missing_expected_columns']}",
        f"- **Extra Columns**: {validation_report['extra_unexpected_columns']}",
        f"- **Negative Payoffs Retained (legitimate losses)**: {validation_report['negative_payoff_counts_retained']}",
        "",
        "## Target (`bRate`) Summary",
        f"- Min: {validation_report['target_stats']['min']:.6f}",
        f"- Max: {validation_report['target_stats']['max']:.6f}",
        f"- Mean: {validation_report['target_stats']['mean']:.6f}",
        f"- Std: {validation_report['target_stats']['std']:.6f}",
        f"- Median: {validation_report['target_stats']['median']:.6f}",
        "",
        "## Actual Columns",
        ", ".join(f"`{c}`" for c in actual_cols),
    ]
    atomic_write_text(reports_dir / "data_summary.md", "\n".join(summary_lines) + "\n")
    logger.info(
        "Validation complete: %d/%d valid rows, %d rejected, schema_ok=%s",
        validation_report["valid_rows_count"],
        validation_report["num_rows"],
        validation_report["rejected_rows_count"],
        validation_report["schema_ok"],
    )
    return validation_report


if __name__ == "__main__":
    validate_choices13k()
