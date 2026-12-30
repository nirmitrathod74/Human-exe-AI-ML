"""Personality scoring v2 with strict official IPIP-50 config validation and 0-100 normalization."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

from src.profiling.personality_scoring import (
    BIG_FIVE_DOMAINS,
    PersonalityScaleSpec,
    ScaleKeyItem,
    build_default_ipip_placeholder_spec,
)
from src.utils.config import resolve_path


def load_verified_ipip50_spec(
    config_path: str | Path = "configs/ipip_50_verified_key.json",
) -> PersonalityScaleSpec:
    """Load and strictly validate the officially verified 50-item IPIP Big-Five scoring key."""
    p = Path(config_path)
    if not p.is_absolute():
        p = resolve_path(p)
    if not p.exists():
        raise FileNotFoundError(f"IPIP-50 configuration file not found: {p}")

    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("IPIP-50 configuration must be a JSON object.")  # noqa: TRY004  # Config validation contract raises ValueError

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or len(raw_items) != 50:
        got = (
            len(raw_items) if isinstance(raw_items, list) else type(raw_items).__name__
        )
        raise ValueError(f"Expected exactly 50 verified IPIP items, got {got}")

    seen_ids: set[str] = set()
    domain_counts: dict[str, int] = {d: 0 for d in BIG_FIVE_DOMAINS}
    parsed_items: list[ScaleKeyItem] = []

    for idx, it in enumerate(raw_items):
        if not isinstance(it, dict):
            raise ValueError(f"Item entry at index {idx} must be an object.")  # noqa: TRY004  # Config validation contract raises ValueError
        item_id = str(it.get("item_id", "")).strip()
        domain = str(it.get("domain", "")).strip()
        rev = it.get("reverse_keyed")

        if not item_id:
            raise ValueError(f"Empty item_id at index {idx}.")
        if item_id in seen_ids:
            raise ValueError(
                f"Duplicate item_id detected in IPIP-50 config: {item_id!r}"
            )
        if domain not in domain_counts:
            raise ValueError(
                f"Unknown personality domain {domain!r} for item {item_id!r}"
            )
        if not isinstance(rev, bool):
            raise ValueError(f"reverse_keyed must be boolean for item {item_id!r}")  # noqa: TRY004  # Config validation contract raises ValueError

        seen_ids.add(item_id)
        domain_counts[domain] += 1
        parsed_items.append(
            ScaleKeyItem(item_id=item_id, domain=domain, reverse_keyed=rev)
        )

    for d, cnt in domain_counts.items():
        if cnt != 10:
            raise ValueError(f"Expected exactly 10 items for domain {d!r}, got {cnt}")

    min_v = int(raw["min_value"])
    max_v = int(raw["max_value"])
    if min_v >= max_v:
        raise ValueError(
            f"Invalid response scale bounds: min_value={min_v}, max_value={max_v}"
        )

    scale_id = str(raw.get("scale_id", "")).strip()
    scale_ver = str(raw.get("scale_version", "")).strip()
    ver_status = str(raw.get("verification_status", "")).strip()
    if not scale_id or not scale_ver or not ver_status:
        raise ValueError(
            "scale_id, scale_version, and verification_status must be non-empty."
        )

    min_comp = float(raw.get("min_completion_ratio", 0.8))
    if not (0.0 < min_comp <= 1.0):
        raise ValueError(f"min_completion_ratio must be in (0, 1], got {min_comp}")

    return PersonalityScaleSpec(
        scale_id=scale_id,
        scale_version=scale_ver,
        verification_status=ver_status,
        min_value=min_v,
        max_value=max_v,
        items=tuple(parsed_items),
        min_completion_ratio=min_comp,
    )


def score_questionnaire_v2(
    responses: Mapping[str, int | float | None],
    spec: PersonalityScaleSpec,
    corrections: Mapping[str, int | float] | None = None,
    strict_item_ids: bool = False,
) -> dict:
    """Deterministically score questionnaire with raw, mean, 0-1, and 0-100 normalized scores.

    Official IPIP 1-5 scoring rules:
        - Positive item: score = response
        - Reverse item:  score = 6 - response (general: min_value + max_value - response)
        - Mean score:    sum(scored_responses) / valid_count
        - Normalized:    ((mean_score - min_value) / (max_value - min_value)) * 100

    Missing responses are NEVER treated as zero.
    """
    valid_ids = {it.item_id for it in spec.items}
    if strict_item_ids and valid_ids:
        unknown = [k for k in responses if k not in valid_ids]
        if unknown:
            raise ValueError(f"Unknown item IDs for scale {spec.scale_id}: {unknown}")
        if corrections:
            unknown_corr = [k for k in corrections if k not in valid_ids]
            if unknown_corr:
                raise ValueError(
                    f"Unknown correction item IDs for scale {spec.scale_id}: {unknown_corr}"
                )

    effective = dict(responses)
    if corrections:
        effective.update(corrections)

    domains: dict[str, dict] = {}
    for domain in BIG_FIVE_DOMAINS:
        items = [it for it in spec.items if it.domain == domain]
        expected_count = len(items)
        if not items:
            domains[domain] = {
                "status": "NO_ITEMS_CONFIGURED",
                "raw_sum": None,
                "raw_mean": None,
                "normalized_0_1": None,
                "normalized_0_100": None,
                "answered_count": 0,
                "missing_count": 0,
                "expected_count": 0,
            }
            continue

        scored: list[float] = []
        for it in items:
            v = effective.get(it.item_id)
            if v is None:
                continue
            if isinstance(v, bool):
                raise ValueError(f"Boolean value not allowed for item {it.item_id!r}")  # noqa: TRY004  # Response validation contract raises ValueError
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite response for item {it.item_id!r}: {v!r}")
            if fv < spec.min_value or fv > spec.max_value:
                raise ValueError(
                    f"Response {it.item_id}={fv} outside [{spec.min_value}, {spec.max_value}]"
                )
            scored.append(
                (spec.max_value + spec.min_value - fv) if it.reverse_keyed else fv
            )

        answered_count = len(scored)
        missing_count = expected_count - answered_count
        completion = answered_count / expected_count

        if answered_count == 0 or completion < spec.min_completion_ratio:
            domains[domain] = {
                "status": "INSUFFICIENT_RESPONSES",
                "raw_sum": None,
                "raw_mean": None,
                "normalized_0_1": None,
                "normalized_0_100": None,
                "answered_count": answered_count,
                "missing_count": missing_count,
                "expected_count": expected_count,
            }
        else:
            raw_mean = sum(scored) / answered_count
            raw_sum = sum(
                scored
            )  # Exact sum over valid answered items (never fills missing with 0)
            norm01 = (raw_mean - spec.min_value) / (spec.max_value - spec.min_value)
            domains[domain] = {
                "status": "SCORED",
                "raw_sum": round(raw_sum, 4),
                "raw_mean": round(raw_mean, 4),
                "normalized_0_1": round(norm01, 4),
                "normalized_0_100": round(norm01 * 100.0, 2),
                "answered_count": answered_count,
                "missing_count": missing_count,
                "expected_count": expected_count,
            }

    return {
        "scale_id": spec.scale_id,
        "scale_version": spec.scale_version,
        "verification_status": spec.verification_status,
        "score_type": "normalized_scale_score_NOT_population_percentile",
        "min_completion_threshold": spec.min_completion_ratio,
        "min_completion_threshold_note": (
            "Application-defined minimum completion threshold (not part of the official IPIP scoring key). "
            "Missing responses are never treated as zero."
        ),
        "dimension_orientation_note": (
            "emotional_stability is scored positively (higher = more emotionally stable / lower neuroticism)."
        ),
        "domains": domains,
        "disclaimer": (
            "Self-report questionnaire summary for preference profiling only. "
            "Not a clinical, psychological, or medical diagnosis. "
            "Do not interpret normalized 0-100 scores as population percentiles."
        ),
    }


__all__ = [
    "PersonalityScaleSpec",
    "ScaleKeyItem",
    "build_default_ipip_placeholder_spec",
    "load_verified_ipip50_spec",
    "score_questionnaire_v2",
]
