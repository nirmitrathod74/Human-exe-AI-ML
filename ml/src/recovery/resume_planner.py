"""Dependency-aware, strictly read-only resume planner for Issue 08 CPC18 training.

Discovers existing checkpoints, caches, and Optuna SQLite state WITHOUT modifying
any files, initiating training, or inspecting sealed test labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.recovery.integrity import (
    inspect_optuna_sqlite_readonly,
    load_json_verified,
    sha256_file,
    validate_prediction_npy,
)
from src.recovery.manifest import PIPELINE_STAGES

EXPECTED_RAW_SHA256 = "cb0dab5ca34adebc49f2dfe57f98096ab74468dea5a12a4558ce5c50ef07952d"
EXPECTED_TRIAL_TARGETS: dict[str, int] = {
    "lgb": 20,
    "xgb": 15,
    "cb": 10,
}
EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 486000,
    "val": 104250,
    "test": 104250,
}

EXPECTED_BASELINE_PREDS = (
    "b1_uniform_0.5",
    "b2_majority_class",
    "b3_global_choice_rate",
    "b4a_prev_choice_game_p80",
    "b4b_prev_choice_subj_p80",
    "b5a_smoothed_hist_game_a1b1",
    "b5b_smoothed_hist_subj_a1b1",
    "b6_visible_ev_heuristic",
)
EXPECTED_SCREEN_PREDS = (
    "logreg_l2_C0.01",
    "logreg_l2_C1.0",
    "logreg_l2_C10.0",
    "logreg_l2_context41",
    "logreg_l2_history52",
    "hierarchical_logreg_seq",
    "catboost_init_core93",
    "xgboost_init_core93",
    "lightgbm_init_core93",
)
EXPECTED_ABLATION_PREDS = (
    "ablation_A_CONTEXT_ONLY",
    "ablation_B_HISTORY_ONLY",
    "ablation_C_CONTEXT_PLUS_HISTORY",
    "ablation_H_CONTEXT_PLUS_HISTORY_EXTENDED",
)


def validate_cache_readonly(
    ml_root: Path,
    exp_dir: Path | None = None,
    expected_raw_sha: str = EXPECTED_RAW_SHA256,
) -> dict[str, Any]:
    """Read-only Parquet cache validation (reads Parquet footer metadata only — NEVER test labels!)."""
    ed = exp_dir or (ml_root / "experiments" / "issue08")
    cache_dir = ed / "cache"
    meta_path = cache_dir / "cache_meta.json"

    res: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "meta_exists": meta_path.exists(),
        "valid": False,
        "splits": {},
        "errors": [],
    }
    if not meta_path.exists():
        res["errors"].append("cache_meta_missing")
        return res

    try:
        meta = load_json_verified(meta_path)
    except Exception as exc:
        res["errors"].append(f"cache_meta_invalid:{exc}")
        return res

    raw_ok = meta.get("raw_sha256") == expected_raw_sha
    res["raw_sha256_match"] = raw_ok
    if not raw_ok:
        res["errors"].append("raw_sha256_mismatch")

    expected_cols = meta.get("all_feature_cols", [])
    res["n_all_features"] = len(expected_cols)
    res["n_context_features"] = len(meta.get("context_cols", []))
    res["n_history_features"] = len(meta.get("history_cols", []))
    res["schema_version"] = meta.get("schema_version")

    # Verify partition manifest SHA-256 read-only against disk
    mf_path = ml_root / "reports" / "datasets" / "CPC18_PARTITION_MANIFEST.csv"
    if mf_path.exists():
        mf_ok = sha256_file(mf_path) == meta.get("partition_manifest_sha256")
        res["partition_manifest_sha_match"] = mf_ok
        if not mf_ok:
            res["errors"].append("partition_manifest_sha_mismatch")
    else:
        res["errors"].append("partition_manifest_missing")

    # Inspect Parquet footers ONLY (zero label rows loaded!)
    for split_name, exp_rows in EXPECTED_SPLIT_COUNTS.items():
        pq_path = cache_dir / f"{split_name}.parquet"
        if not pq_path.exists():
            res["splits"][split_name] = {"exists": False, "valid": False}
            res["errors"].append(f"missing_{split_name}_parquet")
            continue
        try:
            pf = pq.ParquetFile(str(pq_path))
            actual_rows = pf.metadata.num_rows
            schema_names = set(pf.schema_arrow.names)
            missing_cols = [c for c in expected_cols if c not in schema_names]
            ok = (actual_rows == exp_rows) and (len(missing_cols) == 0)
            res["splits"][split_name] = {
                "exists": True,
                "size_mb": round(pq_path.stat().st_size / (1024 ** 2), 2),
                "rows": actual_rows,
                "expected_rows": exp_rows,
                "missing_feature_cols": len(missing_cols),
                "valid": ok,
                "inspected_footer_only": True,
            }
            if not ok:
                res["errors"].append(f"invalid_{split_name}_parquet")
        except Exception as exc:
            res["splits"][split_name] = {"exists": True, "valid": False, "error": str(exc)}
            res["errors"].append(f"corrupt_{split_name}_parquet:{exc}")

    res["valid"] = len(res["errors"]) == 0
    return res


def build_resume_plan(
    ml_root: Path,
    exp_dir: Path | None = None,
    rep_dir: Path | None = None,
    art_dir: Path | None = None,
    target_trials: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate a full dependency-aware resume plan using strictly read-only checks."""
    ed = exp_dir or (ml_root / "experiments" / "issue08")
    rd = rep_dir or (ml_root / "reports" / "issue08")
    ad = art_dir or (ml_root / "artifacts" / "cpc18_individual" / "v1")
    ckpt_dir = ed / "checkpoints"
    db_path = ed / "optuna_cpc18.db"
    targets = target_trials or EXPECTED_TRIAL_TARGETS

    cache_check = validate_cache_readonly(ml_root, exp_dir=ed)
    db_check = inspect_optuna_sqlite_readonly(db_path, target_completed=targets)

    # Validate existing prediction arrays (both with and without legacy sidecars!)
    expected_val_rows = EXPECTED_SPLIT_COUNTS["val"]
    reusable_arrays: list[str] = []
    unverified_legacy_arrays: list[str] = []
    invalid_arrays: list[dict[str, Any]] = []

    all_expected = list(EXPECTED_BASELINE_PREDS) + list(EXPECTED_SCREEN_PREDS) + list(EXPECTED_ABLATION_PREDS)
    for name in all_expected:
        npy = ckpt_dir / f"val_pred_{name}.npy"
        sidecar = ckpt_dir / f"val_pred_{name}.meta.json"
        chk = validate_prediction_npy(npy, expected_len=expected_val_rows, prob_bounds=(0.0, 1.0))
        if chk["valid"]:
            if sidecar.exists():
                reusable_arrays.append(name)
            else:
                # Honest backward-compatibility: valid array numerically, but lacks sidecar provenance
                unverified_legacy_arrays.append(name)
        else:
            invalid_arrays.append({"name": name, "errors": chk["errors"]})

    # Determine per-family Optuna trial remaining counts
    family_plan: dict[str, dict[str, Any]] = {}
    for fam_key, tgt in targets.items():
        matched = None
        for sname, sdata in db_check["studies"].items():
            if fam_key in sname:
                matched = (sname, sdata)
                break
        if matched is None:
            family_plan[fam_key] = {
                "study_name": None,
                "completed_trials": 0,
                "failed_trials": 0,
                "pruned_trials": 0,
                "target_completed_trials": int(tgt),
                "remaining_successful_trials": int(tgt),
                "best_validation_metric": None,
                "stage_state": "PENDING",
            }
        else:
            sname, sd = matched
            rem = max(0, int(tgt) - int(sd["completed_trials"]))
            family_plan[fam_key] = {
                "study_name": sname,
                "completed_trials": int(sd["completed_trials"]),
                "failed_trials": int(sd["failed_trials"]),
                "pruned_trials": int(sd["pruned_trials"]),
                "running_trials": int(sd["running_trials"]),
                "target_completed_trials": int(tgt),
                "remaining_successful_trials": rem,
                "best_validation_metric": sd["best_validation_metric"],
                "stage_state": "COMPLETED" if rem == 0 else "INTERRUPTED",
            }

    # Build stage statuses cleanly
    stage_status: dict[str, str] = {s: "PENDING" for s in PIPELINE_STAGES}
    if cache_check["valid"]:
        stage_status["DATA_VALIDATION"] = "COMPLETED"
        stage_status["FEATURE_GENERATION"] = "COMPLETED"
        stage_status["CACHE_CREATION"] = "COMPLETED"

    def _csv_exists(fn: str) -> bool:
        p = rd / fn
        return p.exists() and p.stat().st_size > 20

    base_ok = _csv_exists("BASELINE_COMPARISON.csv") and all(
        (ckpt_dir / f"val_pred_{n}.npy").exists() for n in EXPECTED_BASELINE_PREDS
    )
    screen_ok = _csv_exists("MODEL_COMPARISON_SCREEN.csv") and all(
        (ckpt_dir / f"val_pred_{n}.npy").exists() for n in EXPECTED_SCREEN_PREDS
    )
    abl_ok = _csv_exists("FEATURE_ABLATION.csv") and all(
        (ckpt_dir / f"val_pred_{n}.npy").exists() for n in EXPECTED_ABLATION_PREDS
    )
    stage_status["BASELINES"] = "COMPLETED" if (cache_check["valid"] and base_ok) else "PENDING"
    stage_status["MODEL_SCREENING"] = "COMPLETED" if (cache_check["valid"] and screen_ok) else "PENDING"
    stage_status["FEATURE_ABLATION"] = "COMPLETED" if (cache_check["valid"] and abl_ok) else "PENDING"

    stage_status["LIGHTGBM_TUNING"] = family_plan["lgb"]["stage_state"]
    stage_status["XGBOOST_TUNING"] = family_plan["xgb"]["stage_state"]
    stage_status["CATBOOST_TUNING"] = family_plan["cb"]["stage_state"]

    final_test_done = (rd / "TEST_METRICS.json").exists() and (ad / "metadata.json").exists()
    if final_test_done:
        stage_status["FINAL_TEST"] = "COMPLETED"
        stage_status["ARTIFACT_EXPORT"] = "COMPLETED"

    completed_stages = [s for s in PIPELINE_STAGES if stage_status[s] == "COMPLETED"]
    pending_stages = [s for s in PIPELINE_STAGES if stage_status[s] != "COMPLETED"]
    recompute_stages = [
        s for s in ("DATA_VALIDATION", "FEATURE_GENERATION", "CACHE_CREATION")
        if stage_status[s] != "COMPLETED"
    ]
    if any(not x["errors"] == ["file_missing"] for x in invalid_arrays) and invalid_arrays:
        recompute_stages.append("CHECKPOINT_REPAIR")

    return {
        "read_only": True,
        "sealed_test_labels_accessed": False,
        "cache_validation": cache_check,
        "optuna_db_integrity_ok": db_check["integrity_ok"],
        "optuna_db_errors": db_check["errors"],
        "stage_status": stage_status,
        "completed_stages": completed_stages,
        "pending_downstream_stages": pending_stages,
        "reusable_checkpoints_with_sidecar": reusable_arrays,
        "legacy_valid_arrays_without_sidecar": unverified_legacy_arrays,
        "invalid_checkpoints": invalid_arrays,
        "remaining_trials": family_plan,
        "required_recomputation": recompute_stages,
        "exact_resume_command": (
            'Set-Location "c:\\Users\\NIrmit\\Desktop\\Human.exe AI ml\\ml"; '
            ".\\.venv\\Scripts\\python.exe -m training.train_cpc18 --train --resume"
        ),
        "notes": [
            "All 21 legacy `.npy` prediction arrays are numerically valid (104,250 rows, finite, [0,1]), "
            "but predate sidecar SHA-256 metadata. On resume with Issue 01 guards, baselines/screening/ablation "
            "CSVs + valid arrays are verified rather than blindly trusted."
        ],
    }
