"""GoEmotions Multi-Label Emotion training entry point (dry-run & readiness safe).

Zero TF-IDF fitting, zero tokenizer training, zero pretrained weight downloads.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.data.text_normalization import NORMALIZATION_VERSION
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

TASK_NAME = "goemotions_multilabel"
DEFAULT_CONFIG = "configs/goemotions_multilabel.yaml"


def check_readiness(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    ds = cfg["dataset"]
    base = resolve_ml_path(ds["data_dir"])
    manifest_path = resolve_ml_path(ds["clean_eval_manifest"])

    checks = {
        fname: verify_file_checksum(base / fname, expected)
        for fname, expected in ds["checksums"].items()
    }
    all_files_ok = all(v["exists"] and v["checksum_ok"] for v in checks.values())
    norm_ok = ds.get("normalization_version") == NORMALIZATION_VERSION
    manifest_ok = manifest_path.exists()
    ready = bool(all_files_ok and norm_ok and manifest_ok)

    return {
        "task": cfg["task_name"],
        "status": "TRAINING_PIPELINE_READY" if ready else "NOT_READY",
        "ready": ready,
        "file_checks": checks,
        "clean_eval_manifest_exists": manifest_ok,
        "normalization_version_ok": norm_ok,
        "num_labels": cfg["target"]["num_labels"],
        "language_limitation": "English Reddit text only; NOT validated for Gujarati/Hindi/Roman Gujarati.",
        "hardware_plan": resolve_hardware_plan(cfg),
    }


def dry_run(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    return {
        "mode": "DRY_RUN_NO_TRAINING",
        "readiness": check_readiness(config_path),
        "planned_models": [m["name"] for m in cfg["models"]["candidates"]],
        "vocabulary_scope": cfg["features"]["vocabulary_fit_scope"],
        "download_weights": False,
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
    """Run the authorized GoEmotions multi-label training pipeline (baselines + DistilBERT + optional RoBERTa)."""
    auth = require_training_authorization(TASK_NAME, authorization)
    from training.goemotions_pipeline import run_full_goemotions

    return run_full_goemotions(include_roberta=True, authorization=auth)


def evaluate(config_path: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_yaml_config(config_path)
    out_dir = resolve_ml_path(cfg["artifacts"]["output_dir"])
    return {
        "task": cfg["task_name"],
        "status": "NO_TRAINED_GOEMOTIONS_ARTIFACT_YET",
        "artifact_dir": str(out_dir),
        "artifact_exists": out_dir.exists() and any(out_dir.iterdir()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_base_parser("GoEmotions Multi-Label ML Entry Point", DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    validate_cli_flags(args)

    if args.train:
        auth = authorize_training(
            TASK_NAME, confirm=True, source="cli:train_goemotions"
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
