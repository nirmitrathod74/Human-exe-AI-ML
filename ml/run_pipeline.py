"""End-to-end orchestrator for the HUMAN.EXE ML pipeline.

Supports:
    python run_pipeline.py --all
    python run_pipeline.py --download
    python run_pipeline.py --validate
    python run_pipeline.py --preprocess
    python run_pipeline.py --train
    python run_pipeline.py --tune
    python run_pipeline.py --evaluate
    python run_pipeline.py --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.download import download_choices13k
from src.data.preprocess import load_validated_raw_data, save_sample_dataset
from src.data.split import create_group_splits
from src.data.validate import validate_choices13k
from src.features.risk_features import build_feature_dataframe
from src.training.evaluate import generate_eda_plots_and_report
from src.training.select_model import select_and_evaluate_final_model
from src.training.train import run_model_comparison
from src.training.tune import tune_top_models
from src.utils.config import load_yaml, resolve_path
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write_json, atomic_write_text, set_global_seed, utc_now_iso

logger = get_logger("human_exe_ml.pipeline")

EXCLUDE_META_COLS = {
    "bRate",
    "bRate_std",
    "problem",
    "Problem",
    "csv_row_index",
    "n",
    "group_id",
    "split",
    "cv_fold",
}


def _update_status(stage: str, status: str, detail: str = "") -> None:
    """Append stage completion status to TRAINING_STATUS.md."""
    status_path = resolve_path("TRAINING_STATUS.md")
    ts = utc_now_iso()
    if not status_path.exists():
        header = "# HUMAN.EXE ML Pipeline Training Status\n\n| Timestamp (UTC) | Stage | Status | Details |\n|---|---|---|---|\n"
        atomic_write_text(status_path, header)
    line = f"| {ts} | `{stage}` | **{status}** | {detail} |\n"
    with status_path.open("a", encoding="utf-8") as f:
        f.write(line)


def _get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDE_META_COLS]


def stage_preprocess() -> tuple[pd.DataFrame, list[str]]:
    """Load validated raw data, build group splits, engineer objective + visible features, and run train-only EDA."""
    raw_df, problems_json = load_validated_raw_data()
    split_df, split_manifest = create_group_splits(raw_df, problems_json)

    # Objective distribution features
    feat_df = build_feature_dataframe(split_df, problems_json, mask_ambiguous_b_probs=False)
    merge_cols = ["csv_row_index", "problem", "bRate", "group_id", "split", "cv_fold"]
    full_df = pd.merge(
        split_df[[c for c in merge_cols if c in split_df.columns]],
        feat_df,
        on="csv_row_index",
        how="inner",
        validate="one_to_one",
    )

    processed_dir = resolve_path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(processed_dir / "choices13k_features.parquet", index=False)

    # Participant-visible feature variant (masks undisclosed B probabilities on Amb==1 problems)
    feat_vis_df = build_feature_dataframe(split_df, problems_json, mask_ambiguous_b_probs=True)
    full_vis_df = pd.merge(
        split_df[[c for c in merge_cols if c in split_df.columns]],
        feat_vis_df,
        on="csv_row_index",
        how="inner",
        validate="one_to_one",
    )
    full_vis_df.to_parquet(processed_dir / "choices13k_features_visible.parquet", index=False)

    save_sample_dataset(full_df, n_rows=50)

    # Generate EDA strictly on training split
    train_only = full_df[full_df["split"] == "train"].copy()
    generate_eda_plots_and_report(train_only, target_col="bRate")

    feat_cols = _get_feature_columns(full_df)
    logger.info(
        "Preprocessing complete: %d rows, %d engineered features, train=%d, test=%d.",
        len(full_df), len(feat_cols), split_manifest["train_rows"], split_manifest["test_rows"],
    )
    _update_status(
        "preprocess_features_split",
        "DONE",
        f"rows={len(full_df)}, features={len(feat_cols)}, train={split_manifest['train_rows']}, test={split_manifest['test_rows']}, overlap=0",
    )
    return full_df, feat_cols


def _load_processed() -> tuple[pd.DataFrame, list[str]]:
    path = resolve_path("data/processed/choices13k_features.parquet")
    if not path.exists():
        return stage_preprocess()
    df = pd.read_parquet(path)
    return df, _get_feature_columns(df)


def _save_stage_state(state: dict[str, Any]) -> None:
    ckpt_dir = resolve_path("artifacts/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ckpt_dir / "pipeline_state.json", state)


def main() -> int:
    parser = argparse.ArgumentParser(description="HUMAN.EXE ML Pipeline Runner")
    parser.add_argument("--all", action="store_true", help="Run full end-to-end pipeline")
    parser.add_argument("--download", action="store_true", help="Download Choices13K dataset")
    parser.add_argument("--validate", action="store_true", help="Validate raw dataset")
    parser.add_argument("--preprocess", action="store_true", help="Split, engineer features, run train EDA")
    parser.add_argument("--train", action="store_true", help="Train and compare baseline/candidate models")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning on top model families")
    parser.add_argument("--evaluate", action="store_true", help="Select final model, evaluate test once, save artifacts")
    parser.add_argument("--resume", action="store_true", help="Resume remaining incomplete stages")
    parser.add_argument("--n-trials", type=int, default=None, help="Override Optuna trials per family")
    parser.add_argument("--tune-timeout", type=int, default=None, help="Override Optuna timeout per family (seconds)")
    args = parser.parse_args()

    set_global_seed(42)
    t_start = time.perf_counter()

    do_all = args.all
    do_resume = args.resume

    if not any([do_all, do_resume, args.download, args.validate, args.preprocess, args.train, args.tune, args.evaluate]):
        parser.print_help()
        return 1

    try:
        # 1. Download
        if do_all or args.download or (do_resume and not resolve_path("data/raw/choices13k/c13k_selections.csv").exists()):
            logger.info("=== STAGE 1: DOWNLOAD ===")
            manifest = download_choices13k()
            _update_status("download", "DONE", f"commit={manifest.get('commit_sha', '')[:10]}, license={manifest.get('licensing_status')}")

        # 2. Validate
        if do_all or args.validate or (do_resume and not resolve_path("reports/data_quality/data_validation.json").exists()):
            logger.info("=== STAGE 2: VALIDATE ===")
            val_report = validate_choices13k()
            _update_status(
                "validate",
                "DONE" if val_report["schema_ok"] else "WARNING",
                f"valid={val_report['valid_rows_count']}/{val_report['num_rows']}, rejected={val_report['rejected_rows_count']}",
            )
            if val_report["valid_rows_count"] == 0:
                raise RuntimeError("Zero valid rows after validation; aborting training.")

        # 3. Preprocess + Features + Group Split + Train-only EDA
        full_df: pd.DataFrame | None = None
        feat_cols: list[str] | None = None
        if do_all or args.preprocess or (do_resume and not resolve_path("data/processed/choices13k_features.parquet").exists()):
            logger.info("=== STAGE 3: PREPROCESS, FEATURES, GROUP SPLIT, EDA ===")
            full_df, feat_cols = stage_preprocess()

        # 4. Train & Compare all models
        comp_path = resolve_path("reports/metrics/model_comparison.csv")
        comp_df: pd.DataFrame | None = None
        if do_all or args.train or (do_resume and not comp_path.exists()):
            logger.info("=== STAGE 4: BASELINE & CANDIDATE MODEL COMPARISON (5-FOLD GROUP CV) ===")
            if full_df is None or feat_cols is None:
                full_df, feat_cols = _load_processed()
            comp_df, _, _ = run_model_comparison(full_df, feat_cols, variant_name="objective")
            top = comp_df[comp_df["status"] == "ok"].iloc[0]
            _update_status("train_comparison", "DONE", f"best_default={top['model_name']}, cv_rmse={top['cv_rmse_mean']:.5f}")

            # Optional participant-visible variant comparison for top baseline check
            vis_path = resolve_path("data/processed/choices13k_features_visible.parquet")
            if vis_path.exists():
                vis_df = pd.read_parquet(vis_path)
                vis_cols = _get_feature_columns(vis_df)
                vis_comp, _, _ = run_model_comparison(vis_df, vis_cols, variant_name="visible_amb_masked")
                top_v = vis_comp[vis_comp["status"] == "ok"].iloc[0]
                _update_status("train_visible_variant", "DONE", f"best={top_v['model_name']}, cv_rmse={top_v['cv_rmse_mean']:.5f}")

        # 5. Hyperparameter Tuning (Optuna + SQLite)
        best_params_path = resolve_path("artifacts/metadata/best_params.json")
        best_params_all: dict[str, dict[str, Any]] = {}
        tuned_oof: dict[str, np.ndarray] = {}
        if do_all or args.tune or do_resume:
            logger.info("=== STAGE 5: OPTUNA HYPERPARAMETER OPTIMIZATION ===")
            if full_df is None or feat_cols is None:
                full_df, feat_cols = _load_processed()
            if comp_df is None:
                if not comp_path.exists():
                    raise FileNotFoundError("model_comparison.csv not found. Run --train first.")
                comp_df = pd.read_csv(comp_path)
            best_params_all, trials_df, tuned_oof = tune_top_models(
                full_df,
                feat_cols,
                comp_df,
                n_trials_override=args.n_trials,
                timeout_override=args.tune_timeout,
            )
            _update_status("optuna_tuning", "DONE", f"families={list(best_params_all.keys())}, total_trials={len(trials_df)}")

        # 6. Final Selection, Single Holdout Test Evaluation, Explanations, Artifact Save
        if do_all or args.evaluate or (do_resume and not resolve_path("artifacts/models/risk_choice_model_v1.joblib").exists()):
            logger.info("=== STAGE 6: MODEL SELECTION, FINAL TEST EVAL, EXPLAINABILITY & SAVE ===")
            if full_df is None or feat_cols is None:
                full_df, feat_cols = _load_processed()
            if comp_df is None:
                comp_df = pd.read_csv(comp_path)
            if not best_params_all and best_params_path.exists():
                best_params_all = json.loads(best_params_path.read_text(encoding="utf-8"))

            meta = select_and_evaluate_final_model(
                full_df=full_df,
                feature_cols=feat_cols,
                comparison_df=comp_df,
                best_params_all=best_params_all,
                tuned_oof=tuned_oof,
            )
            _update_status(
                "final_eval_and_save",
                "DONE",
                f"model={meta['model_name']}, cv_rmse={meta['cv_rmse']:.5f}, test_rmse={meta['test_metrics']['rmse']:.5f}, test_r2={meta['test_metrics']['r2']:.4f}",
            )

        total_sec = time.perf_counter() - t_start
        _save_stage_state({"last_run_status": "success", "duration_sec": round(total_sec, 2), "finished_at_utc": utc_now_iso()})
        logger.info("Pipeline completed successfully in %.1f seconds.", total_sec)
        return 0

    except Exception as exc:
        logger.exception("Pipeline FAILED: %s", exc)
        _update_status("pipeline_error", "FAILED", str(exc))
        _save_stage_state({"last_run_status": "failed", "error": str(exc), "failed_at_utc": utc_now_iso()})
        return 1


if __name__ == "__main__":
    sys.exit(main())
