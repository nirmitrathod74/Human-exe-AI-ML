"""Deterministic randomized display-order contract and canonical choice reconstruction for HBD-1."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

DisplayOrder = Literal["A_FIRST", "B_FIRST"]
CanonicalChoice = Literal["A", "B", "SKIPPED"]


@dataclass(frozen=True)
class DisplayAssignment:
    scenario_id: str
    display_order: DisplayOrder
    left_canonical_id: Literal["A", "B"]
    right_canonical_id: Literal["A", "B"]


def assign_display_order(
    pseudonymous_user_id: str, scenario_id: str, salt: str = "hbd1_v3_1"
) -> DisplayAssignment:
    """Deterministically assign 50/50 randomized display order per (user, scenario)."""
    digest = hashlib.sha256(
        f"{salt}:{pseudonymous_user_id}:{scenario_id}".encode()
    ).digest()
    a_first = (digest[0] % 2) == 0
    if a_first:
        return DisplayAssignment(
            scenario_id=scenario_id,
            display_order="A_FIRST",
            left_canonical_id="A",
            right_canonical_id="B",
        )
    return DisplayAssignment(
        scenario_id=scenario_id,
        display_order="B_FIRST",
        left_canonical_id="B",
        right_canonical_id="A",
    )


def map_displayed_choice_to_canonical(
    displayed_side: Literal["LEFT", "RIGHT", "SKIPPED"],
    display_order: DisplayOrder,
) -> CanonicalChoice:
    """Reconstruct canonical option ('A'/'B'/'SKIPPED') from displayed side ('LEFT'/'RIGHT')."""
    if displayed_side == "SKIPPED":
        return "SKIPPED"
    if display_order not in ("A_FIRST", "B_FIRST"):
        raise ValueError(f"Invalid display_order: {display_order!r}")
    if displayed_side == "LEFT":
        return "A" if display_order == "A_FIRST" else "B"
    if displayed_side == "RIGHT":
        return "B" if display_order == "A_FIRST" else "A"
    raise ValueError(f"Invalid displayed_side: {displayed_side!r}")
