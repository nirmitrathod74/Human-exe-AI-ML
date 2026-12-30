"""Aggregate Risk Prediction V4 training entry point (dry-run & readiness safe).

Does NOT modify existing V1/V2/V3 artifacts and does NOT execute training without
explicit authorization. Uses strict 5x3 nested GroupKFold (`src.training.nested_cv`)
and versioned 169-feature schema V4 (`src.features.schema_v4`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.features.schema_v4 import get_v4_schema, verify_schema_checksum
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

TASK_NAME = "aggregate_risk_v4"
DEFAULT_CONFIG = "configs/aggregate_risk_v4.yaml"


def check_readiness(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    ds = cfg["dataset"]
    schema = get_v4_schema()

    sel_chk = verify_file_checksum(
        resolve_ml_path(ds["selections_path"]), ds.get("selections_sha256")
    )
    prob_chk = verify_file_checksum(
        resolve_ml_path(ds["problems_path"]), ds.get("problems_sha256")
    )
    schema_ok = (
        verify_schema_checksum(schema)
        and schema.n_features == int(cfg["features"]["n_features"])
        and schema.checksum == cfg["features"]["schema_checksum"]
        and schema.active_for_production is False
    )
    software_ready = bool(
        sel_chk["exists"]
        and sel_chk["checksum_ok"]
        and prob_chk["exists"]
        and prob_chk["checksum_ok"]
        and schema_ok
    )

    return {
        "task": cfg["task_name"],
        "status": cfg["status"],
        "software_ready": software_ready,
        "selections_check": sel_chk,
        "problems_check": prob_chk,
        "schema_v4": {
            "version": schema.version,
            "n_features": schema.n_features,
            "checksum": schema.checksum,
            "active_for_production": schema.active_for_production,
            "ok": schema_ok,
        },
        "nested_cv": {
            "outer_splits": cfg["splitting"]["outer_splits"],
            "inner_splits": cfg["splitting"]["inner_splits"],
            "forbid_global_hyperparams": cfg["splitting"]["forbid_global_hyperparams"],
        },
        "licence_note": ds.get("license_status"),
        "hardware_plan": resolve_hardware_plan(cfg),
    }


def dry_run(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    return {
        "mode": "DRY_RUN_NO_TRAINING",
        "readiness": check_readiness(config_path),
        "planned_models": [m["name"] for m in cfg["models"]["candidates"]],
        "preserves_artifacts": cfg["artifacts"]["preserve_existing_versions"],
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
    require_training_authorization(TASK_NAME, authorization)
    raise RuntimeError(
        "Aggregate Risk V4 training is blocked pending explicit user authorization "
        "and Choices13K commercial licence verification."
    )


def evaluate(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    out_dir = resolve_ml_path(cfg["artifacts"]["output_dir"])
    return {
        "task": cfg["task_name"],
        "status": "NO_TRAINED_V4_ARTIFACT_YET",
        "artifact_dir": str(out_dir),
        "artifact_exists": out_dir.exists() and any(out_dir.glob("*.joblib")),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_base_parser(
        "Aggregate Risk Prediction V4 ML Entry Point", DEFAULT_CONFIG
    )
    args = parser.parse_args(argv)
    validate_cli_flags(args)

    if args.train:
        auth = authorize_training(TASK_NAME, confirm=True, source="cli:train_risk_v4")
        run_training(args.config, resume=args.resume, authorization=auth)
        return 0
    if args.evaluate:
        print(json.dumps(evaluate(args.config), indent=2))
        return 0
    if args.dry_run:
        print(json.dumps(dry_run(args.config), indent=2))
        return 0
    print(json.dumps(check_readiness(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
