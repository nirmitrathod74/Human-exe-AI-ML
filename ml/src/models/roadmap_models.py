"""Training-ready contracts, readiness checks, and descriptive baselines for roadmap ML capabilities.

None of these capabilities train on unrelated public datasets or fabricated labels.
All return `AWAITING_CONSENTED_USER_DATA` until real first-party HBD-1 labels exist.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

ROADMAP_CAPABILITIES: dict[str, dict[str, Any]] = {
    "memory_ranking": {
        "features": [
            "query_similarity",
            "recency_days",
            "importance_tag",
            "domain_match",
        ],
        "label": "relevance_feedback",
        "metrics": ["ndcg@5", "mrr"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "task_completion": {
        "features": [
            "task_type",
            "duration_estimate_min",
            "available_time_min",
            "historical_completion_rate",
            "days_to_deadline",
        ],
        "label": "completed_before_deadline",
        "metrics": ["brier_score", "roc_auc", "log_loss"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "goal_achievement": {
        "features": [
            "milestone_velocity",
            "habit_streak",
            "time_remaining_days",
            "checkin_rate",
        ],
        "label": "achieved_by_horizon",
        "metrics": ["brier_score", "log_loss"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "productivity": {
        "features": [
            "focus_block_min",
            "context_switches",
            "energy_checkin",
            "task_complexity",
        ],
        "label": "self_reported_output_score",
        "metrics": ["rmse", "mae", "spearman_r"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "recommendation": {
        "features": [
            "user_priority_alignment",
            "effort_cost",
            "novelty",
            "context_match",
        ],
        "label": "accepted_or_rating",
        "metrics": ["ctr", "ndcg@5", "satisfaction"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "decision_satisfaction": {
        "features": ["option_diff_norm", "predicted_choice_prob", "outcome_realized"],
        "label": "satisfaction_rating_ordinal",
        "metrics": ["mae", "spearman_r"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "regret_prediction": {
        "features": [
            "counterfactual_gap",
            "uncertainty",
            "irreversibility",
            "value_conflict",
        ],
        "label": "regret_rating_followup",
        "metrics": ["roc_auc", "brier_score"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "next_action_prediction": {
        "features": ["recent_event_sequence", "elapsed_min", "active_goal_id"],
        "label": "next_selected_action",
        "metrics": ["top3_hit_rate", "mrr"],
        "status": "AWAITING_CONSENTED_USER_DATA",
    },
    "behavioural_anomaly_detection": {
        "features": ["metric_value_history"],
        "label": "unsupervised_descriptive_shift",
        "metrics": ["robust_z_score"],
        "status": "READY_DESCRIPTIVE_BASELINE",
    },
}


def compute_robust_z_score(
    value: float, history: Sequence[float], min_history: int = 5
) -> dict[str, Any]:
    """Compute descriptive robust deviation from personal baseline using MAD.

    robust_z = 0.6745 * (x - median) / MAD
    Handles sparse histories and zero MAD transparently without clinical labelling.
    """
    arr = np.asarray([float(v) for v in history if np.isfinite(v)], dtype=np.float64)
    if len(arr) < min_history:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "robust_z": None,
            "n_history": len(arr),
            "disclaimer": "Descriptive baseline deviation only; not a medical or psychological diagnosis.",
        }
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-12:
        z = 0.0 if abs(value - med) <= 1e-12 else None
        status = "ZERO_MAD_EQUAL" if z == 0.0 else "ZERO_MAD_DIFFERENT"
    else:
        z = float(0.6745 * (value - med) / mad)
        status = "COMPUTED"
    return {
        "status": status,
        "robust_z": round(z, 4) if z is not None else None,
        "median": round(med, 4),
        "mad": round(mad, 4),
        "n_history": len(arr),
        "disclaimer": "Descriptive baseline deviation only; not a medical or psychological diagnosis.",
    }


def check_capability_readiness(
    capability_name: str, n_labelled_records: int = 0, min_required: int = 100
) -> dict[str, Any]:
    if capability_name not in ROADMAP_CAPABILITIES:
        raise ValueError(f"Unknown roadmap capability: {capability_name!r}")
    spec = ROADMAP_CAPABILITIES[capability_name]
    ready = (capability_name == "behavioural_anomaly_detection") or (
        n_labelled_records >= min_required
    )
    return {
        "capability": capability_name,
        "ready_for_training": ready,
        "status": spec["status"] if not ready else "READY",
        "n_labelled_records": n_labelled_records,
        "min_required": min_required,
        "required_features": spec["features"],
        "required_label": spec["label"],
        "metrics": spec["metrics"],
    }
