"""Read-only recovery CLI & pause-request interface (Issue 01).

Commands:
    python -m src.recovery.cli status          (read-only)
    python -m src.recovery.cli verify          (read-only)
    python -m src.recovery.cli resume-plan     (read-only)
    python -m src.recovery.cli validate-cache  (read-only)
    python -m src.recovery.cli request-pause   (writes pause.requested flag only)

NEVER initiates or resumes model training.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.recovery.checkpoint_manager import CheckpointManager
from src.recovery.integrity import inspect_optuna_sqlite_readonly
from src.recovery.resource_monitor import run_resource_checks
from src.recovery.resume_planner import (
    EXPECTED_TRIAL_TARGETS,
    build_resume_plan,
    validate_cache_readonly,
)

ML_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EXP_DIR = ML_ROOT / "experiments" / "issue08"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HUMAN.EXE Recovery Inspection CLI (Read-Only)"
    )
    parser.add_argument(
        "command",
        choices=("status", "verify", "resume-plan", "validate-cache", "request-pause"),
        help="Recovery command to execute",
    )
    parser.add_argument(
        "--exp-dir", type=str, default=str(DEFAULT_EXP_DIR), help="Experiment directory"
    )
    args = parser.parse_args(argv)

    exp_dir = Path(args.exp_dir)
    if args.command == "status":
        db_info = inspect_optuna_sqlite_readonly(
            exp_dir / "optuna_cpc18.db", EXPECTED_TRIAL_TARGETS
        )
        plan = build_resume_plan(ML_ROOT, exp_dir=exp_dir)
        out = {
            "read_only": True,
            "completed_stages": plan["completed_stages"],
            "pending_stages": plan["pending_downstream_stages"],
            "optuna_integrity_ok": db_info["integrity_ok"],
            "studies": db_info["studies"],
            "pause_requested": (exp_dir / "pause.requested").exists(),
            "lock_present": (exp_dir / "run.lock").exists(),
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "verify":
        plan = build_resume_plan(ML_ROOT, exp_dir=exp_dir)
        resources = run_resource_checks(
            exp_dir / "checkpoints", db_path=exp_dir / "optuna_cpc18.db"
        )
        ok = (
            plan["cache_validation"]["valid"]
            and plan["optuna_db_integrity_ok"]
            and len(plan["invalid_checkpoints"]) == 0
            and resources["all_ok"]
        )
        print(
            json.dumps(
                {
                    "read_only": True,
                    "verification_passed": ok,
                    "cache_valid": plan["cache_validation"]["valid"],
                    "optuna_db_integrity_ok": plan["optuna_db_integrity_ok"],
                    "invalid_checkpoints": plan["invalid_checkpoints"],
                    "resources": resources,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    if args.command == "resume-plan":
        print(json.dumps(build_resume_plan(ML_ROOT, exp_dir=exp_dir), indent=2))
        return 0

    if args.command == "validate-cache":
        res = validate_cache_readonly(ML_ROOT, exp_dir=exp_dir)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1

    if args.command == "request-pause":
        cm = CheckpointManager(exp_dir)
        flag = cm.request_pause(reason="cli_request_pause")
        print(json.dumps({"pause_requested": True, "flag_path": str(flag)}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
