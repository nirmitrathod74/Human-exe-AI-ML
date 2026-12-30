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
    except (OSError, ValueError, KeyError, TypeError) as exc:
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
                "size_mb": round(pq_path.stat().st_size / (1024**2), 2),
                "rows": actual_rows,
                "expected_rows": exp_rows,
                "missing_feature_cols": len(missing_cols),
                "valid": ok,
                "inspected_footer_only": True,
            }
            if not ok:
                res["errors"].append(f"invalid_{split_name}_parquet")
        except (OSError, ValueError, RuntimeError) as exc:
            res["splits"][split_name] = {
                "exists": True,
                "valid": False,
                "error": str(exc),
            }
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

    all_expected = (
        list(EXPECTED_BASELINE_PREDS)
        + list(EXPECTED_SCREEN_PREDS)
        + list(EXPECTED_ABLATION_PREDS)
    )
    for name in all_expected:
        npy = ckpt_dir / f"val_pred_{name}.npy"
        sidecar = ckpt_dir / f"val_pred_{name}.meta.json"
        chk = validate_prediction_npy(
            npy, expected_len=expected_val_rows, prob_bounds=(0.0, 1.0)
        )
        if chk["valid"]:
            if sidecar.exists():
                reusable_arrays.append(name)
            else:
                # Honest backward-compatibility: valid array numerically, but lacks sidecar provenance
                unverified_legacy_arrays.append(name)
        else:
            invalid_arrays.append({"name": name, "errors": chk["errors"]})

    # Determine per-family Optuna trial remaining counts across ALL compatible CPU + GPU studies
    def _aggregate_family_studies(
        studies: dict[str, dict[str, Any]],
        fam_key: str,
        tgt: int,
        *,
        expected_feature_tag: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate compatible studies for one algorithm family without double-counting.

        Matches canonical patterns `<prefix>_<fam>_<tag>` and `<prefix>_<fam>_gpu_<tag>`
        (plus legacy substring match when `expected_feature_tag` is None).
        Only COMPLETE trials count toward `target_completed_trials`.
        """
        matched: list[tuple[str, dict[str, Any]]] = []
        base_direction: str | None = None
        unexpected: list[str] = []
        for sname, sdata in studies.items():
            tokens = sname.lower().split("_")
            if fam_key not in tokens and fam_key not in sname.lower():
                continue
            if (
                expected_feature_tag
                and expected_feature_tag.lower() not in sname.lower()
            ):
                unexpected.append(sname)
                continue
            direction = sdata.get("direction")
            if base_direction is None:
                base_direction = direction
            elif direction and direction != base_direction:
                # Never merge incompatible optimization directions!
                unexpected.append(sname)
                continue
            matched.append((sname, sdata))

        if not matched:
            return {
                "study_name": None,
                "studies": [],
                "completed_trials": 0,
                "cpu_completed_trials": 0,
                "gpu_completed_trials": 0,
                "unique_completed_trials": 0,
                "duplicate_completed_trials": 0,
                "failed_trials": 0,
                "pruned_trials": 0,
                "running_trials": 0,
                "target_completed_trials": int(tgt),
                "remaining_successful_trials": int(tgt),
                "best_validation_metric": None,
                "best_study_name": None,
                "unexpected_studies": unexpected,
                "stage_state": "PENDING",
            }

        cpu_done = 0
        gpu_done = 0
        unique_total = 0
        dup_total = 0
        failed_total = 0
        pruned_total = 0
        running_total = 0
        best_val: float | None = None
        best_study: str | None = None
        minimize = (base_direction or "MINIMIZE") == "MINIMIZE"
        study_names: list[str] = []
        for sname, sd in matched:
            study_names.append(sname)
            comp = int(sd.get("completed_trials", 0))
            if "_gpu_" in sname.lower() or sname.lower().endswith("_gpu"):
                gpu_done += comp
            else:
                cpu_done += comp
            unique_total += int(sd.get("unique_completed_trials", comp))
            dup_total += int(sd.get("duplicate_completed_trials", 0))
            failed_total += int(sd.get("failed_trials", 0))
            pruned_total += int(sd.get("pruned_trials", 0))
            running_total += int(sd.get("running_trials", 0))
            sv = sd.get("best_validation_metric")
            if sv is not None:
                fsv = float(sv)
                if best_val is None or (fsv < best_val if minimize else fsv > best_val):
                    best_val = fsv
                    best_study = sname

        completed_total = cpu_done + gpu_done
        rem = max(0, int(tgt) - completed_total)
        state = "COMPLETED" if rem == 0 else "INTERRUPTED"
        return {
            "study_name": study_names[0]
            if len(study_names) == 1
            else "+".join(study_names),
            "studies": study_names,
            "completed_trials": completed_total,
            "cpu_completed_trials": cpu_done,
            "gpu_completed_trials": gpu_done,
            "unique_completed_trials": unique_total,
            "duplicate_completed_trials": dup_total,
            "failed_trials": failed_total,
            "pruned_trials": pruned_total,
            "running_trials": running_total,
            "target_completed_trials": int(tgt),
            "remaining_successful_trials": rem,
            "best_validation_metric": round(best_val, 6)
            if best_val is not None
            else None,
            "best_study_name": best_study,
            "unexpected_studies": unexpected,
            "stage_state": state,
        }

    # Determine active feature tag from cache_meta when available (prevents mixing incompatible schemas)
    feature_tag = "extended110" if cache_check.get("n_all_features") == 110 else None
    family_plan: dict[str, dict[str, Any]] = {
        fam_key: _aggregate_family_studies(
            db_check["studies"], fam_key, tgt, expected_feature_tag=feature_tag
        )
        for fam_key, tgt in targets.items()
    }
    known_studies = {sn for fp in family_plan.values() for sn in fp["studies"]}
    unexpected_studies = sorted(set(db_check["studies"].keys()) - known_studies)

    # Build stage statuses cleanly from verified evidence ONLY (never reads sealed test labels!)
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
    stage_status["BASELINES"] = (
        "COMPLETED" if (cache_check["valid"] and base_ok) else "PENDING"
    )
    stage_status["MODEL_SCREENING"] = (
        "COMPLETED" if (cache_check["valid"] and screen_ok) else "PENDING"
    )
    stage_status["FEATURE_ABLATION"] = (
        "COMPLETED" if (cache_check["valid"] and abl_ok) else "PENDING"
    )

    stage_status["LIGHTGBM_TUNING"] = family_plan["lgb"]["stage_state"]
    stage_status["XGBOOST_TUNING"] = family_plan["xgb"]["stage_state"]
    stage_status["CATBOOST_TUNING"] = family_plan["cb"]["stage_state"]

    refit_ok = all(
        (ckpt_dir / fn).exists()
        for fn in (
            "tuned_lightgbm.joblib",
            "tuned_xgboost.ubj",
            "tuned_catboost.cbm",
            "oof_tuned_lightgbm.npy",
            "oof_tuned_xgboost.npy",
            "oof_tuned_catboost.npy",
        )
    ) and _csv_exists("HYPERPARAMETERS.json")
    if refit_ok:
        stage_status["FINAL_REFIT"] = "COMPLETED"

    ens_ok = _csv_exists("MODEL_COMPARISON.csv") and (
        (ckpt_dir / "val_pred_ensemble_slsqp_3.npy").exists()
        or (ckpt_dir / "val_pred_ensemble_simple_3.npy").exists()
    )
    if ens_ok:
        stage_status["ENSEMBLE_SELECTION"] = "COMPLETED"

    if _csv_exists("CALIBRATION_REPORT.json"):
        stage_status["CALIBRATION"] = "COMPLETED"

    final_test_done = (rd / "TEST_METRICS.json").exists() and (
        ad / "metadata.json"
    ).exists()
    if final_test_done:
        stage_status["FINAL_TEST"] = "COMPLETED"

    art_ok = (ad / "metadata.json").exists() and (
        (ad / "ensemble_model.joblib").exists()
        or (ad / "model.joblib").exists()
        or (ad / "model.cbm").exists()
        or (ad / "model.ubj").exists()
    )
    if art_ok:
        stage_status["ARTIFACT_EXPORT"] = "COMPLETED"

    rep_ok = all(
        _csv_exists(fn)
        for fn in (
            "EVAL_CURVE_DATA.json",
            "BOOTSTRAP_RESULTS.csv",
            "SUBGROUP_METRICS.csv",
            "HISTORY_SIZE_ANALYSIS.csv",
            "COLD_START_RESULTS.csv",
            "INFERENCE_BENCHMARK.json",
        )
    )
    if rep_ok:
        stage_status["REPORT_GENERATION"] = "COMPLETED"

    completed_stages = [s for s in PIPELINE_STAGES if stage_status[s] == "COMPLETED"]
    pending_stages = [s for s in PIPELINE_STAGES if stage_status[s] != "COMPLETED"]
    recompute_stages = [
        s
        for s in ("DATA_VALIDATION", "FEATURE_GENERATION", "CACHE_CREATION")
        if stage_status[s] != "COMPLETED"
    ]
    if any(x["errors"] != ["file_missing"] for x in invalid_arrays) and invalid_arrays:
        recompute_stages.append("CHECKPOINT_REPAIR")

    return {
        "read_only": True,
        "sealed_test_labels_accessed": False,
        "cache_validation": cache_check,
        "optuna_db_integrity_ok": db_check["integrity_ok"],
        "optuna_db_errors": db_check["errors"],
        "unexpected_studies": unexpected_studies,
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
            "CPU and GPU Optuna studies with matching feature tag and direction are aggregated cleanly without double-counting.",
            "Only COMPLETE trials count toward trial budgets; FAILED, PRUNED, and RUNNING trials never reduce remaining trials.",
        ],
    }
