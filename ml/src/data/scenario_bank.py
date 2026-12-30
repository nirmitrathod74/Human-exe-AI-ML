"""Original HBD-1 120-scenario decision bank generator (no fabricated human labels)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.config import resolve_path
from src.utils.reproducibility import atomic_write_json

DOMAINS = (
    "career_and_education",
    "financial_tradeoffs",
    "time_management",
    "learning_and_skills",
    "work_life_balance",
    "personal_priorities_independence",
)

DOMAIN_TEMPLATES: dict[
    str, tuple[str, str, str, str, tuple[str, str], tuple[str, str]]
] = {
    "career_and_education": (
        "Choose between a stable role or degree path and a higher-upside opportunity with more uncertainty.",
        "Stable established path with predictable progression",
        "High-growth path with steeper learning curve and higher uncertainty",
        "career_growth",
        ("financial_security", "stability"),
        ("financial_upside", "career_growth"),
    ),
    "financial_tradeoffs": (
        "Allocate discretionary savings between capital preservation and higher-variance long-term upside.",
        "Conservative low-volatility allocation protecting principal",
        "Growth-oriented allocation with higher expected return and drawdowns",
        "financial_upside",
        ("financial_security", "stability"),
        ("financial_upside", "risk"),
    ),
    "time_management": (
        "Decide how to spend a limited weekly block between structured commitments and flexible deep work.",
        "Predictable structured schedule with moderate output",
        "Flexible self-directed schedule with higher time commitment",
        "time_commitment",
        ("stability", "work_life_balance"),
        ("flexibility", "independence"),
    ),
    "learning_and_skills": (
        "Invest upcoming months in deepening an existing strength or exploring an emerging skill area.",
        "Deepen core expertise with reliable near-term payoff",
        "Explore an emerging interdisciplinary skill with uncertain payoff",
        "learning_opportunity",
        ("financial_security", "stability"),
        ("learning_opportunity", "personal_interest"),
    ),
    "work_life_balance": (
        "Weigh a demanding opportunity against protecting personal time and family commitments.",
        "Balanced role protecting evenings, health, and family time",
        "Intense role accelerating growth with heavier weekly hours",
        "work_life_balance",
        ("work_life_balance", "family_alignment"),
        ("career_growth", "financial_upside"),
    ),
    "personal_priorities_independence": (
        "Choose between collaborative security and autonomous self-directed freedom.",
        "Team-structured option with shared risk and lower autonomy",
        "Independent option with full autonomy and self-managed risk",
        "independence",
        ("family_alignment", "stability"),
        ("independence", "flexibility"),
    ),
}


def generate_scenario_bank(
    output_path: str | Path = "data/scenarios/hbd1_scenario_bank_120.json",
) -> list[dict[str, Any]]:
    """Generate 120 unlabelled, human-review-required decision scenarios across 6 domains (20 each)."""
    scenarios: list[dict[str, Any]] = []
    difficulties = ("low", "medium", "high")

    for d_idx, domain in enumerate(DOMAINS):
        base_prompt, opt_a_base, opt_b_base, primary_dim, a_dims, b_dims = (
            DOMAIN_TEMPLATES[domain]
        )
        for i in range(1, 21):
            # Deterministic trade-off variations so options remain genuinely competitive
            shift = (i % 5) * 0.06
            a_feat: dict[str, float | None] = {
                "financial_security": round(min(1.0, 0.72 + shift * 0.5), 2),
                "financial_upside": round(max(0.0, 0.35 - shift * 0.4), 2),
                "risk": round(max(0.0, 0.22 + (i % 3) * 0.05), 2),
                "independence": round(max(0.0, 0.40 + (i % 4) * 0.04), 2),
                "career_growth": round(max(0.0, 0.45 + (i % 3) * 0.05), 2),
                "learning_opportunity": round(max(0.0, 0.48 + (i % 4) * 0.04), 2),
                "family_alignment": round(min(1.0, 0.70 + (i % 3) * 0.05), 2),
                "work_life_balance": round(min(1.0, 0.72 + (i % 4) * 0.04), 2),
                "time_commitment": round(max(0.0, 0.42 + (i % 3) * 0.06), 2),
                "flexibility": round(max(0.0, 0.48 + (i % 4) * 0.05), 2),
                "stability": round(min(1.0, 0.78 + shift * 0.3), 2),
                "personal_interest": round(max(0.0, 0.50 + (i % 5) * 0.05), 2),
            }
            b_feat: dict[str, float | None] = {
                "financial_security": round(max(0.0, 0.36 - shift * 0.4), 2),
                "financial_upside": round(min(1.0, 0.76 + shift * 0.4), 2),
                "risk": round(min(1.0, 0.68 + (i % 3) * 0.06), 2),
                "independence": round(min(1.0, 0.75 + (i % 4) * 0.04), 2),
                "career_growth": round(min(1.0, 0.78 + (i % 3) * 0.05), 2),
                "learning_opportunity": round(min(1.0, 0.74 + (i % 4) * 0.05), 2),
                "family_alignment": round(max(0.0, 0.44 + (i % 3) * 0.04), 2),
                "work_life_balance": round(max(0.0, 0.40 + (i % 4) * 0.04), 2),
                "time_commitment": round(min(1.0, 0.72 + (i % 3) * 0.06), 2),
                "flexibility": round(min(1.0, 0.70 + (i % 4) * 0.05), 2),
                "stability": round(max(0.0, 0.34 - shift * 0.3), 2),
                "personal_interest": round(min(1.0, 0.72 + (i % 5) * 0.05), 2),
            }
            obs_mask = {k: 1 for k in a_feat}

            scenarios.append(
                {
                    "scenario_id": f"hbd1_{d_idx + 1}_{i:02d}",
                    "scenario_family": f"{domain}_v1_fam{(i - 1) // 4 + 1}",
                    "scenario_version": "1.0.0",
                    "domain": domain,
                    "scenario_text": f"[{domain.replace('_', ' ').title()} #{i:02d}] {base_prompt}",
                    "option_a": f"{opt_a_base} (variant {i})",
                    "option_b": f"{opt_b_base} (variant {i})",
                    "option_a_features": a_feat,
                    "option_b_features": b_feat,
                    "observed_feature_mask": obs_mask,
                    "difficulty": difficulties[i % 3],
                    "language": "en",
                    "review_status": "NEEDS_HUMAN_REVIEW",
                    "primary_tradeoff_dimension": primary_dim,
                    "a_emphasized_dimensions": list(a_dims),
                    "b_emphasized_dimensions": list(b_dims),
                    "feature_assignment_note": "Initial synthetic structured anchor scales [0,1]; NO human response labels attached.",
                }
            )

    out_path = resolve_path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        out_path,
        {
            "schema_version": "hbd1_scenario_bank_1.0",
            "count": len(scenarios),
            "scenarios": scenarios,
        },
    )
    return scenarios


if __name__ == "__main__":
    s = generate_scenario_bank()
    print(f"Generated {len(s)} unlabelled HBD-1 scenarios.")
