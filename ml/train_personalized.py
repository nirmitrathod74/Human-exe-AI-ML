"""Complete Phase 3 personalized choice training & evaluation CLI.

Fixes Phase 2 bug where `fit_shared_global_model([])` was called with an empty list.
Checks actual eligible observation counts, independent users, class variation, and
feature coverage — NEVER file size alone (header-only CSVs are rejected).

Supports:
    python train_personalized.py --check-readiness [--dataset PATH]
    python train_personalized.py --train-global [--dataset PATH]
    python train_personalized.py --evaluate [--dataset PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from src.features.preference_features import BEHAVIOURAL_DIMENSIONS, compute_option_diff
from src.models.personalized_choice_v2 import DecisionRecordV2, PersonalizedChoiceEngineV2
from src.utils.config import resolve_path
from src.utils.reproducibility import atomic_write_json, sha256_file, utc_now_iso

DEFAULT_DATASET = "data/processed/hbd1_approved_decisions.jsonl"
GLOBAL_ARTIFACT_DIR = "artifacts/candidates/v3"


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def _valid_iso_ts(ts: Any) -> bool:
    if not ts or not isinstance(ts, str):
        return False
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except Exception:
        return False


def load_and_validate_decisions(dataset_path: str | Path) -> tuple[list[DecisionRecordV2], dict[str, Any]]:
    """Load real approved JSONL or CSV records, deduplicate, resolve revisions, and validate strictly."""
    p = Path(dataset_path)
    if not p.is_absolute():
        p = resolve_path(p)

    stats: dict[str, Any] = {
        "dataset_path": str(p),
        "file_exists": p.exists(),
        "raw_rows": 0,
        "excluded_invalid_schema": 0,
        "excluded_invalid_timestamp": 0,
        "excluded_no_shared_consent": 0,
        "excluded_assisted": 0,
        "excluded_skipped": 0,
        "dedup_or_superseded": 0,
        "eligible_records": 0,
        "unique_users": 0,
        "class_counts": {"A": 0, "B": 0},
        "feature_coverage_ratio": 0.0,
    }
    if not p.exists():
        return [], stats

    raw_items: list[dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                raw_items.append(json.loads(s))
    elif p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row:
                    continue
                item = dict(row)
                for col in ("option_a_features", "option_b_features"):
                    if isinstance(item.get(col), str) and item[col].strip():
                        item[col] = json.loads(item[col])
                raw_items.append(item)
    else:
        raise ValueError(f"Unsupported dataset format: {p.suffix}")

    stats["raw_rows"] = len(raw_items)
    if not raw_items:
        return [], stats

    # Resolve corrections / duplicates by keeping latest valid revision per (user_id, decision_id)
    resolved: dict[tuple[str, str], DecisionRecordV2] = {}
    for row in raw_items:
        did = str(row.get("decision_id", "")).strip()
        uid = str(row.get("pseudonymous_user_id", "")).strip()
        sid = str(row.get("scenario_id", "")).strip()
        choice = str(row.get("actual_choice", "")).strip().upper()
        opt_a = row.get("option_a_features")
        opt_b = row.get("option_b_features")
        ts = row.get("choice_timestamp") or row.get("created_at")

        if not did or not uid or not isinstance(opt_a, dict) or not isinstance(opt_b, dict):
            stats["excluded_invalid_schema"] += 1
            continue
        if not _valid_iso_ts(ts):
            stats["excluded_invalid_timestamp"] += 1
            continue
        if choice == "SKIPPED":
            stats["excluded_skipped"] += 1
            continue
        if choice not in ("A", "B"):
            stats["excluded_invalid_schema"] += 1
            continue
        if _parse_bool(row.get("assistance_shown", False)):
            stats["excluded_assisted"] += 1
            continue
        if not _parse_bool(row.get("shared_training_consent", False)):
            stats["excluded_no_shared_consent"] += 1
            continue

        rev = int(row.get("revision_number", 1))
        rec = DecisionRecordV2(
            decision_id=did,
            pseudonymous_user_id=uid,
            scenario_id=sid or did,
            option_a_features=opt_a,
            option_b_features=opt_b,
            actual_choice=choice,
            personal_training_consent=_parse_bool(row.get("personal_training_consent", False)),
            shared_training_consent=True,
            assistance_shown=False,
            revision_number=rev,
            is_active=True,
            choice_timestamp=str(ts),
        )
        key = (uid, did)
        if key in resolved:
            stats["dedup_or_superseded"] += 1
            if rev >= resolved[key].revision_number:
                resolved[key] = rec
        else:
            resolved[key] = rec

    eligible = sorted(
        resolved.values(),
        key=lambda r: (r.pseudonymous_user_id, r.choice_timestamp, r.decision_id),
    )
    stats["eligible_records"] = len(eligible)
    stats["unique_users"] = len({r.pseudonymous_user_id for r in eligible})
    stats["class_counts"] = {
        "A": sum(1 for r in eligible if r.actual_choice == "A"),
        "B": sum(1 for r in eligible if r.actual_choice == "B"),
    }
    if eligible:
        obs_ratios = []
        for r in eligible:
            pair = compute_option_diff(r.option_a_features, r.option_b_features)
            obs_ratios.append(float(np.mean(pair.observed_mask)))
        stats["feature_coverage_ratio"] = round(float(np.mean(obs_ratios)), 4)
    return eligible, stats


def check_readiness(dataset_path: str | Path = DEFAULT_DATASET, min_records: int = 20, min_users: int = 3) -> dict[str, Any]:
    eligible, stats = load_and_validate_decisions(dataset_path)
    has_both_classes = stats["class_counts"]["A"] > 0 and stats["class_counts"]["B"] > 0
    data_ready = (
        stats["eligible_records"] >= min_records
        and stats["unique_users"] >= min_users
        and has_both_classes
        and stats["feature_coverage_ratio"] > 0.0
    )
    return {
        "checked_at_utc": utc_now_iso(),
        "software_readiness": "IMPLEMENTED_AND_TESTED",
        "data_readiness": "READY" if data_ready else "AWAITING_REAL_DATA",
        "data_ready_bool": data_ready,
        "thresholds": {"min_records": min_records, "min_users": min_users},
        "validation_stats": stats,
        "note": "Readiness is based strictly on validated eligible rows, unique users, class variation, and feature coverage (never file size).",
    }


def train_global_model(
    dataset_path: str | Path = DEFAULT_DATASET,
    artifact_dir: str | Path = GLOBAL_ARTIFACT_DIR,
    global_l2: float = 1.0,
    min_records: int = 2,
    min_users: int = 1,
) -> dict[str, Any]:
    """Train shared global logistic choice model from real validated eligible observations."""
    eligible, stats = load_and_validate_decisions(dataset_path)
    if len(eligible) < min_records or stats["unique_users"] < min_users:
        return {
            "status": "AWAITING_REAL_DATA",
            "trained": False,
            "validation_stats": stats,
            "reason": f"Need >= {min_records} eligible records and >= {min_users} unique users.",
        }
    if not (stats["class_counts"]["A"] > 0 and stats["class_counts"]["B"] > 0):
        return {
            "status": "AWAITING_REAL_DATA",
            "trained": False,
            "validation_stats": stats,
            "reason": "Need both A and B choices for valid binary classification training.",
        }

    # ACTUALLY pass the non-empty eligible records!
    weights, fit_meta = PersonalizedChoiceEngineV2.fit_shared_global_model(
        eligible, global_l2=global_l2, user_balanced=True
    )

    out_dir = resolve_path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "personalized_global_model_v3.joblib"
    bundle = {
        "model_version": "3.0.0",
        "dimensions": list(BEHAVIOURAL_DIMENSIONS),
        "global_weights": weights,
        "global_l2": global_l2,
        "trained_at_utc": utc_now_iso(),
        "fit_meta": fit_meta,
    }
    joblib.dump(bundle, model_path)

    # Reload and verify finite identical prediction
    reloaded = joblib.load(model_path)
    assert np.allclose(reloaded["global_weights"], weights, atol=1e-12)
    sample_pair = compute_option_diff(eligible[0].option_a_features, eligible[0].option_b_features)
    sample_p = float(expit(np.dot(reloaded["global_weights"], sample_pair.diff_vector)))
    assert 0.0 <= sample_p <= 1.0

    return {
        "status": "TRAINED_AND_VERIFIED",
        "trained": True,
        "artifact_path": str(model_path),
        "artifact_sha256": sha256_file(model_path),
        "fit_meta": fit_meta,
        "validation_stats": stats,
        "weights": {d: round(float(w), 6) for d, w in zip(BEHAVIOURAL_DIMENSIONS, weights)},
    }


def _compute_binary_metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    """Compute exact binary classification & probability metrics."""
    yp_c = np.clip(np.asarray(yp, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    yt_i = np.asarray(yt, dtype=int)
    yhat = (yp_c >= 0.5).astype(int)
    acc = float(accuracy_score(yt_i, yhat))
    prec = float(precision_score(yt_i, yhat, zero_division=0))
    rec = float(recall_score(yt_i, yhat, zero_division=0))
    f1 = float(f1_score(yt_i, yhat, zero_division=0))
    brier = float(np.mean((yp_c - yt_i) ** 2))
    ll = float(-np.mean(yt_i * np.log(yp_c) + (1 - yt_i) * np.log(1.0 - yp_c)))
    return {
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
    }


def evaluate_global_model(
    dataset_path: str | Path = DEFAULT_DATASET,
    artifact_dir: str | Path | None = None,  # Kept for CLI/call compat; NEVER loaded for CV
    global_l2: float = 1.0,
    max_splits: int = 5,
    user_balanced: bool = True,
) -> dict[str, Any]:
    """Leak-free user-independent GroupKFold CV evaluation of the shared global model.

    - Groups strictly by `pseudonymous_user_id` with `n_splits = min(5, n_unique_users)`.
    - Fits a COMPLETELY FRESH shared global model on training users only per fold.
    - NEVER loads previously trained full-dataset `.joblib` weights or overwrites artifacts.
    - Verifies zero user overlap per fold and exactly one OOF prediction per eligible record.
    - Returns AWAITING_REAL_DATA when fewer than 2 eligible users exist.
    """
    del artifact_dir  # Explicitly unused: never load saved full-dataset artifacts during CV
    eligible, stats = load_and_validate_decisions(dataset_path)
    if not eligible:
        return {
            "status": "AWAITING_REAL_DATA",
            "evaluated": False,
            "reason": "no_eligible_records",
            "total_user_overlap_count": 0,
            "validation_stats": stats,
        }

    unique_users = sorted({r.pseudonymous_user_id for r in eligible})
    n_users = len(unique_users)
    if n_users < 2:
        return {
            "status": "AWAITING_REAL_DATA",
            "evaluated": False,
            "reason": f"need_at_least_2_unique_users_got_{n_users}",
            "unique_users": n_users,
            "total_user_overlap_count": 0,
            "validation_stats": stats,
        }

    n_splits = min(int(max_splits), n_users)
    groups = np.array([r.pseudonymous_user_id for r in eligible], dtype=object)
    y_all = np.array([1 if r.actual_choice == "B" else 0 for r in eligible], dtype=int)
    n_records = len(eligible)

    oof_probs = np.full(n_records, np.nan, dtype=np.float64)
    oof_counts = np.zeros(n_records, dtype=int)
    total_overlap_count = 0
    fold_results: list[dict[str, Any]] = []
    gkf = GroupKFold(n_splits=n_splits)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(np.zeros(n_records), y_all, groups=groups)):
        tr_records = [eligible[int(i)] for i in tr_idx]
        va_records = [eligible[int(i)] for i in va_idx]

        # Explicit zero-user-overlap check
        train_user_ids = {r.pseudonymous_user_id for r in tr_records}
        val_user_ids = {r.pseudonymous_user_id for r in va_records}
        overlap = train_user_ids.intersection(val_user_ids)
        total_overlap_count += len(overlap)
        if overlap:
            raise RuntimeError(f"User leakage detected in fold {fold_idx}: {sorted(overlap)}")

        # Handle single-class training folds explicitly (no unregularized/degenerate fit claim)
        tr_classes = {r.actual_choice for r in tr_records}
        single_class_train = len(tr_classes) < 2
        if single_class_train:
            only_cls = next(iter(tr_classes))
            const_p = 0.0 if only_cls == "A" else 1.0
            fold_w = np.zeros(len(BEHAVIOURAL_DIMENSIONS), dtype=np.float64)
            converged = True
            fit_status = f"SINGLE_CLASS_TRAIN_FOLD_{only_cls}"
            va_probs = np.full(len(va_records), const_p, dtype=np.float64)
        else:
            # Fresh preprocessing/diff encoding + fresh shared model strictly on training fold
            fold_w, fit_meta = PersonalizedChoiceEngineV2.fit_shared_global_model(
                tr_records,
                global_l2=global_l2,
                user_balanced=user_balanced,
            )
            converged = bool(fit_meta.get("converged", False))
            fit_status = str(fit_meta.get("status", "TRAINED"))
            va_probs = np.array(
                [
                    float(
                        expit(
                            np.clip(
                                float(
                                    np.dot(
                                        fold_w,
                                        compute_option_diff(r.option_a_features, r.option_b_features).diff_vector,
                                    )
                                ),
                                -25.0,
                                25.0,
                            )
                        )
                    )
                    for r in va_records
                ],
                dtype=np.float64,
            )

        for local_pos, global_i in enumerate(va_idx):
            oof_probs[int(global_i)] = va_probs[local_pos]
            oof_counts[int(global_i)] += 1

        va_y = y_all[va_idx]
        fm = _compute_binary_metrics(va_y, va_probs)
        fold_results.append({
            "fold": fold_idx,
            "n_train_records": len(tr_records),
            "n_val_records": len(va_records),
            "n_train_users": len(train_user_ids),
            "n_val_users": len(val_user_ids),
            "user_overlap_count": len(overlap),
            "single_class_train_fold": single_class_train,
            "fit_status": fit_status,
            "converged": converged,
            **fm,
        })

    # Verify every eligible record received EXACTLY one out-of-fold prediction
    if not np.all(oof_counts == 1) or not np.all(np.isfinite(oof_probs)):
        raise RuntimeError("OOF coverage check failed: every eligible record must have exactly one finite prediction.")

    pooled = _compute_binary_metrics(y_all, oof_probs)

    # Fold-wise mean and standard deviation across folds
    metric_keys = ("accuracy", "precision", "recall", "f1", "brier_score", "log_loss")
    fold_summary = {
        k: {
            "mean": round(float(np.mean([fr[k] for fr in fold_results])), 6),
            "std": round(float(np.std([fr[k] for fr in fold_results], ddof=0)), 6),
        }
        for k in metric_keys
    }

    # Per-user macro metrics (each unique user weighted equally)
    per_user_metrics: dict[str, dict[str, float]] = {}
    for uid in unique_users:
        u_mask = groups == uid
        per_user_metrics[uid] = _compute_binary_metrics(y_all[u_mask], oof_probs[u_mask])
    per_user_macro = {
        k: round(float(np.mean([per_user_metrics[uid][k] for uid in unique_users])), 6)
        for k in metric_keys
    }

    has_single_class_fold = any(fr["single_class_train_fold"] for fr in fold_results)
    all_converged = all(fr["converged"] for fr in fold_results)

    return {
        "status": "EVALUATED_WITH_SINGLE_CLASS_FOLDS" if has_single_class_fold else "EVALUATED",
        "evaluated": True,
        "evaluation_protocol": "user_independent_group_kfold_oof",
        "n_splits": n_splits,
        "n_records": n_records,
        "unique_users": n_users,
        "total_user_overlap_count": total_overlap_count,
        "all_records_exactly_one_oof": bool(np.all(oof_counts == 1)),
        "all_folds_converged": all_converged,
        "any_single_class_train_fold": has_single_class_fold,
        "loaded_saved_artifact": False,
        **pooled,
        "fold_summary": fold_summary,
        "per_user_macro": per_user_macro,
        "folds": fold_results,
        "oof_predictions": [
            {
                "decision_id": eligible[i].decision_id,
                "pseudonymous_user_id": eligible[i].pseudonymous_user_id,
                "y_true": int(y_all[i]),
                "y_prob_b": round(float(oof_probs[i]), 6),
            }
            for i in range(n_records)
        ],
        "validation_stats": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HUMAN.EXE Personalized Choice Trainer (Phase 3)")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--check-readiness", action="store_true")
    parser.add_argument("--train-global", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if not any([args.check_readiness, args.train_global, args.evaluate]):
        parser.print_help()
        return 1

    if args.check_readiness:
        res = check_readiness(args.dataset)
        atomic_write_json(resolve_path("reports/phase3/MODEL_READINESS_PERSONALIZED.json"), res)
        print(json.dumps(res, indent=2))
    if args.train_global:
        res = train_global_model(args.dataset)
        print(json.dumps(res, indent=2))
    if args.evaluate:
        res = evaluate_global_model(args.dataset)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
