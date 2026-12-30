"""Deterministic Big Five (IPIP) questionnaire scoring framework.

Supports:
- Positive-keyed and reverse-keyed items
- Missing response handling (prorated mean scoring with min completion threshold)
- Explicit scale versioning
- Raw and documented normalized scores in [0, 1]
- Non-clinical disclaimer

NOTE ON ITEM VERIFICATION:
Exact official 50-item IPIP-FFM item keys from https://ipip.ori.org/newBigFive5broadKey.htm
must be verified directly before production deployment. This module provides the
deterministic scoring engine and a clearly marked `PENDING_KEY_VERIFICATION` status
flag on the default key template.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

BIG_FIVE_DOMAINS: tuple[str, ...] = (
    "extraversion",
    "agreeableness",
    "conscientiousness",
    "emotional_stability",
    "intellect_imagination",
)


@dataclass(frozen=True)
class ScaleKeyItem:
    item_id: str
    domain: str
    reverse_keyed: bool


@dataclass(frozen=True)
class PersonalityScaleSpec:
    scale_id: str
    scale_version: str
    verification_status: str
    min_value: int
    max_value: int
    items: tuple[ScaleKeyItem, ...]
    min_completion_ratio: float = 0.8


def score_questionnaire(
    responses: Mapping[str, int | float | None],
    spec: PersonalityScaleSpec,
    corrections: Mapping[str, int | float] | None = None,
) -> dict:
    """Deterministically score a Likert personality questionnaire without ML approximation."""
    effective = dict(responses)
    if corrections:
        for k, v in corrections.items():
            effective[k] = v

    domain_scores: dict[str, dict] = {}
    for domain in BIG_FIVE_DOMAINS:
        items = [it for it in spec.items if it.domain == domain]
        if not items:
            domain_scores[domain] = {
                "status": "NO_ITEMS_CONFIGURED",
                "raw_sum": None,
                "raw_mean": None,
                "normalized_0_1": None,
                "answered_count": 0,
                "expected_count": 0,
            }
            continue

        scored_vals: list[float] = []
        for it in items:
            val = effective.get(it.item_id)
            if val is None:
                continue
            fval = float(val)
            if fval < spec.min_value or fval > spec.max_value:
                raise ValueError(
                    f"Response for {it.item_id!r} ({fval}) outside scale [{spec.min_value}, {spec.max_value}]"
                )
            scored = (
                (spec.max_value + spec.min_value - fval) if it.reverse_keyed else fval
            )
            scored_vals.append(scored)

        completion = len(scored_vals) / len(items)
        if completion < spec.min_completion_ratio or len(scored_vals) == 0:
            domain_scores[domain] = {
                "status": "INSUFFICIENT_RESPONSES",
                "raw_sum": None,
                "raw_mean": None,
                "normalized_0_1": None,
                "answered_count": len(scored_vals),
                "expected_count": len(items),
            }
        else:
            raw_mean = sum(scored_vals) / len(scored_vals)
            raw_sum = raw_mean * len(items)  # prorated if some missing
            norm = (raw_mean - spec.min_value) / (spec.max_value - spec.min_value)
            domain_scores[domain] = {
                "status": "SCORED",
                "raw_sum": round(raw_sum, 4),
                "raw_mean": round(raw_mean, 4),
                "normalized_0_1": round(norm, 4),
                "answered_count": len(scored_vals),
                "expected_count": len(items),
            }

    return {
        "scale_id": spec.scale_id,
        "scale_version": spec.scale_version,
        "verification_status": spec.verification_status,
        "domains": domain_scores,
        "disclaimer": (
            "Self-report questionnaire summary for preference profiling only. "
            "Not a clinical, psychological, or medical diagnosis."
        ),
    }


def build_default_ipip_placeholder_spec() -> PersonalityScaleSpec:
    """Provide the structural schema marked PENDING_OFFICIAL_KEY_VERIFICATION."""
    return PersonalityScaleSpec(
        scale_id="ipip_big5_50_schema",
        scale_version="0.1.0",
        verification_status="PENDING_OFFICIAL_KEY_VERIFICATION",
        min_value=1,
        max_value=5,
        items=(),
    )
