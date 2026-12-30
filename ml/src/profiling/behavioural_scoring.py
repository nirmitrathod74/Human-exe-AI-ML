"""Behavioural game event validation and descriptive summary utilities (non-clinical)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SUPPORTED_GAMES: tuple[str, ...] = (
    "balloon_risk",
    "resource_allocation",
    "delay_reward",
    "memory_match",
    "route_planner",
    "virtual_life",
)

REQUIRED_GAME_EVENT_FIELDS: tuple[str, ...] = (
    "game_id",
    "game_version",
    "session_id",
    "pseudonymous_user_id",
    "trial_id",
    "difficulty",
    "event_type",
    "event_timestamp",
    "available_actions",
    "selected_action",
    "outcome",
    "response_time_ms",
    "consent_status",
)


def validate_game_event(event: Mapping[str, Any]) -> list[str]:
    """Validate a single HBD-1 behavioural game event record."""
    issues: list[str] = []
    for field in REQUIRED_GAME_EVENT_FIELDS:
        if field not in event:
            issues.append(f"missing_field:{field}")
    if "game_id" in event and event["game_id"] not in SUPPORTED_GAMES:
        issues.append(f"unsupported_game_id:{event['game_id']}")
    rt = event.get("response_time_ms")
    if rt is not None and (not isinstance(rt, (int, float)) or rt < 0):
        issues.append(f"invalid_response_time_ms:{rt}")
    return issues


def summarize_session_events(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return purely descriptive behavioural game summary statistics (no clinical inference)."""
    if not events:
        return {
            "trial_count": 0,
            "mean_response_time_ms": None,
            "disclaimer": "Non-clinical summary.",
        }
    rts = [
        float(e["response_time_ms"])
        for e in events
        if isinstance(e.get("response_time_ms"), (int, float))
        and e["response_time_ms"] >= 0
    ]
    return {
        "game_id": events[0].get("game_id"),
        "trial_count": len(events),
        "mean_response_time_ms": round(sum(rts) / len(rts), 2) if rts else None,
        "disclaimer": "Descriptive gameplay telemetry only; does not infer clinical or psychological diagnoses.",
    }
