"""Personalized HBD-1 training entry point delegating to Fix 01's `ml/train_personalized.py`.

Dry-run and readiness safe — does NOT modify Fix 01 or execute training on import.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import train_personalized as root_tp
from training._cli_common import (
    TrainingAuthorization,
    authorize_training,
    build_base_parser,
    load_yaml_config,
    require_training_authorization,
    resolve_hardware_plan,
    resolve_ml_path,
    validate_cli_flags,
)

TASK_NAME = "personalized_hbd1"
DEFAULT_CONFIG = "configs/personalized_hbd1.yaml"


def check_readiness(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    ds_path = resolve_ml_path(cfg["dataset"]["path"])
    records, stats = root_tp.load_and_validate_decisions(ds_path)
    min_obs = int(cfg["dataset"]["min_eligible_decisions"])
    min_users = int(cfg["dataset"]["min_independent_users"])
    data_ready = (len(records) >= min_obs) and (int(stats["unique_users"]) >= min_users)

    return {
        "task": cfg["task_name"],
        "status": "TRAINING_PIPELINE_READY"
        if data_ready
        else "AWAITING_CONSENTED_USER_DATA",
        "software_ready": True,
        "data_ready": data_ready,
        "dataset_stats": stats,
        "min_eligible_decisions": min_obs,
        "min_independent_users": min_users,
        "hardware_plan": resolve_hardware_plan(cfg),
    }


def dry_run(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    return {
        "mode": "DRY_RUN_NO_TRAINING",
        "readiness": check_readiness(config_path),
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
    require_training_authorization(TASK_NAME, authorization)
    raise RuntimeError(
        "HBD-1 personalized global training is blocked: AWAITING_CONSENTED_USER_DATA "
        "and explicit user authorization."
    )


def evaluate(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    ds_path = resolve_ml_path(cfg["dataset"]["path"])
    records, stats = root_tp.load_and_validate_decisions(ds_path)
    if len({r.pseudonymous_user_id for r in records}) < 2:
        return {
            "task": cfg["task_name"],
            "status": "AWAITING_REAL_DATA",
            "dataset_stats": stats,
        }
    return root_tp.evaluate_global_model(ds_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_base_parser(
        "HBD-1 Personalized Choice ML Entry Point", DEFAULT_CONFIG
    )
    args = parser.parse_args(argv)
    validate_cli_flags(args)

    if args.train:
        auth = authorize_training(
            TASK_NAME, confirm=True, source="cli:train_personalized"
        )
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
