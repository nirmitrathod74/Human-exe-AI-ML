"""CPC18 Individual Risky-Choice training entry point (dry-run & readiness safe).

Import-safe: zero training, fitting, or optimization occurs on import, default execution,
`--check-readiness`, or `--dry-run`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.features.cpc18_combined import COMBINED_SCHEMA_VERSION, VALID_FEATURE_MODES
from src.features.cpc18_temporal import (
    DEFAULT_PARTITION_MANIFEST,
    validate_partition_manifest,
)
from training._cli_common import (
    TrainingAuthorization,
    authorize_training,
    build_base_parser,
    load_yaml_config,
    require_training_authorization,
    resolve_hardware_plan,
    resolve_ml_path,
    validate_cli_flags,
    verify_file_checksum,
)
from training.cpc18_v2_pipeline import (
    TASK_NAME_V2,
    TASK_NAME_V2_SMOKE,
    dry_run_nested_execution_plan,
    estimate_v2_compute_plan,
)

TASK_NAME = "cpc18_individual_risky_choice"
DEFAULT_CONFIG = "configs/cpc18_individual.yaml"


def _is_v2_config(config_path: str) -> bool:
    cfg = load_yaml_config(config_path)
    return (
        str(cfg.get("config_version", "")).startswith("2.")
        or str(cfg.get("task_name", "")) == TASK_NAME_V2
    )


def check_readiness(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    import pandas as pd

    cfg = load_yaml_config(config_path)
    if _is_v2_config(config_path):
        cache_dir = resolve_ml_path(cfg["paths"]["cache_dir"])
        ready_v2 = (
            (cache_dir / "train.parquet").exists()
            and (cache_dir / "val.parquet").exists()
            and (cache_dir / "cache_meta.json").exists()
        )
        return {
            "task": cfg["task_name"],
            "pipeline_version": "v2",
            "status": "TRAINING_PIPELINE_READY" if ready_v2 else "AWAITING_V2_CACHE",
            "ready": ready_v2,
            "cache_dir": str(cache_dir),
            "compute_plan": estimate_v2_compute_plan(config_path),
            "hardware_plan": resolve_hardware_plan(cfg),
        }

    ds = cfg["dataset"]
    raw_path = resolve_ml_path(ds["path"])
    manifest_path = resolve_ml_path(
        ds.get("partition_manifest", str(DEFAULT_PARTITION_MANIFEST))
    )
    chk = verify_file_checksum(raw_path, ds.get("sha256"))

    manifest_ok = False
    if manifest_path.exists():
        validate_partition_manifest(
            pd.read_csv(manifest_path), enforce_official_counts=True
        )
        manifest_ok = True

    schema_ok = cfg["features"]["schema_version"] == COMBINED_SCHEMA_VERSION
    modes_ok = set(cfg["features"]["modes"]).issubset(set(VALID_FEATURE_MODES))
    ready = bool(
        chk["exists"] and chk["checksum_ok"] and manifest_ok and schema_ok and modes_ok
    )

    return {
        "task": cfg["task_name"],
        "status": "TRAINING_PIPELINE_READY" if ready else "NOT_READY",
        "ready": ready,
        "dataset_check": chk,
        "partition_manifest_ok": manifest_ok,
        "feature_schema_ok": schema_ok,
        "modes_ok": modes_ok,
        "expected_dimensions": cfg["features"]["expected_dimensions"],
        "evaluation_modes": cfg["splitting"]["evaluation_modes"],
        "hardware_plan": resolve_hardware_plan(cfg),
    }


def dry_run(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    readiness = check_readiness(config_path)
    if _is_v2_config(config_path):
        return {
            "mode": "DRY_RUN_V2_NO_TRAINING",
            "pipeline_version": "v2",
            "readiness": readiness,
            "planned_models": [m["name"] for m in cfg["models"]["candidates"]],
            "planned_outputs": cfg["paths"],
            "compute_plan": estimate_v2_compute_plan(config_path),
            "mock_traversed_execution_plan": dry_run_nested_execution_plan(
                config_path, smoke=False
            ),
            "mock_traversed_smoke_plan": dry_run_nested_execution_plan(
                config_path, smoke=True
            ),
            "training_executed": False,
            "fitting_calls": 0,
        }
    return {
        "mode": "DRY_RUN_NO_TRAINING",
        "readiness": readiness,
        "planned_models": [m["name"] for m in cfg["models"]["candidates"]],
        "planned_outputs": cfg["artifacts"],
        "training_executed": False,
        "fitting_calls": 0,
    }


def run_training(
    config_path: str = DEFAULT_CONFIG,
    resume: bool = False,
    *,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    """Run the authorized CPC18 training pipeline (strictly isolates V2 from V1)."""
    if _is_v2_config(config_path):
        auth = require_training_authorization(TASK_NAME_V2, authorization)
        from training.cpc18_v2_pipeline import run_cpc18_v2_training

        return run_cpc18_v2_training(config_path, resume=resume, authorization=auth)

    auth = require_training_authorization(TASK_NAME, authorization)
    from training.cpc18_pipeline import run_full_pipeline

    return run_full_pipeline(force=not resume, authorization=auth)


def run_smoke_training(
    config_path: str = "configs/cpc18_v2.yaml",
    *,
    authorization: TrainingAuthorization | None = None,
) -> dict[str, Any]:
    """Run isolated controlled CPC18 V2 smoke training (distinct auth token & namespace)."""
    if not _is_v2_config(config_path):
        raise ValueError(
            "Controlled smoke training is supported only for CPC18 V2 configs."
        )
    auth = require_training_authorization(TASK_NAME_V2_SMOKE, authorization)
    from training.cpc18_v2_pipeline import run_cpc18_v2_smoke_training

    return run_cpc18_v2_smoke_training(config_path, authorization=auth)


def evaluate(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    if _is_v2_config(config_path):
        out_dir = resolve_ml_path(cfg["paths"]["artifact_dir"])
    else:
        out_dir = resolve_ml_path("artifacts/cpc18_individual/v1")
    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        import json as _j

        meta = _j.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "task": cfg["task_name"],
            "status": "EVALUATED_ARTIFACT_EXISTS",
            "artifact_dir": str(out_dir),
            "test_metrics": meta.get("test_metrics"),
        }
    return {
        "task": cfg["task_name"],
        "status": "NO_TRAINED_CPC18_ARTIFACT_YET",
        "artifact_dir": str(out_dir),
        "artifact_exists": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_base_parser(
        "CPC18 Individual Risky-Choice ML Entry Point", DEFAULT_CONFIG
    )
    args = parser.parse_args(argv)
    validate_cli_flags(args)

    if args.train:
        task_id = TASK_NAME_V2 if _is_v2_config(args.config) else TASK_NAME
        auth = authorize_training(task_id, confirm=True, source="cli:train_cpc18")
        run_training(args.config, resume=args.resume, authorization=auth)
        return 0
    if getattr(args, "smoke_train", False):
        if not _is_v2_config(args.config):
            raise ValueError(
                "Controlled smoke training requires a CPC18 V2 config (e.g. configs/cpc18_v2.yaml)."
            )
        auth = authorize_training(
            TASK_NAME_V2_SMOKE, confirm=True, source="cli:train_cpc18_smoke"
        )
        run_smoke_training(args.config, authorization=auth)
        return 0
    if args.evaluate:
        print(json.dumps(evaluate(args.config), indent=2))
        return 0
    if args.dry_run:
        print(json.dumps(dry_run(args.config), indent=2))
        return 0
    # Default & --check-readiness: safe readiness report only
    print(json.dumps(check_readiness(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
