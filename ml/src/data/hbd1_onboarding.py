"""HBD-1 adaptive 3/5/10-question profession-neutral multilingual onboarding (Phase 01.4.9).

Pure-stdlib + NumPy module operating over the verified 300-scenario HBD-1 v3.1 bank.
Guarantees:
    - ZERO fabricated human labels (all scenarios remain `NEEDS_HUMAN_REVIEW`).
    - Strictly profession-, gender-, caste-, religion-, and language-neutral: never
      infers preferences from user demographics or presentation locale.
    - Language-independent canonical `scenario_id` and `canonical_option_id`.
    - Deterministic seeded display-order randomization (`A_FIRST` / `B_FIRST`) with
      canonical choice mapping to eliminate option-position bias.
    - Strict predict-before-update ordering plus consent, correction, and deletion
      tombstone support.
    - Non-English prompt translations explicitly tagged `DEVELOPMENT_PENDING_NATIVE_REVIEW`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.inference.localization import (
    DEFAULT_LOCALE,
    TRANSLATION_REVIEW_STATUS,
    resolve_locale,
)

ML_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HBD1_BANK_PATH = (
    ML_ROOT / "data" / "scenarios" / "hbd1_scenario_bank_300_v3_1_candidate.json"
)

OnboardingProfile = Literal["quick_3", "standard_5", "extended_10"]
DisplayOrder = Literal["A_FIRST", "B_FIRST"]
SelectionPolicy = Literal[
    "random",
    "fixed_expert",
    "diversity",
    "predictive_entropy",
    "expected_information_gain",
]

PROFILE_LENGTHS: dict[OnboardingProfile, int] = {
    "quick_3": 3,
    "standard_5": 5,
    "extended_10": 10,
}

# Explicit separation of monetary choice constructs vs HBD-1 life-preference constructs
MONETARY_CHOICE_CONSTRUCTS: tuple[str, ...] = (
    "risk_preference",
    "loss_aversion",
    "probability_sensitivity",
    "certainty_preference",
    "reward_magnitude_sensitivity",
    "variance_preference",
)
HBD1_LIFE_PREFERENCE_CONSTRUCTS: tuple[str, ...] = (
    "long_term_orientation",
    "time_preference",
    "autonomy",
    "stability",
    "learning_preference",
    "work_life_balance",
    "social_preference",
    "family_priorities",
)


class OnboardingBankExhaustedError(ValueError):
    """Raised when no eligible unanswered non-target scenarios remain."""


# Profession-neutral universal domains prioritized for first-time onboarding
UNIVERSAL_ONBOARDING_DOMAINS: tuple[str, ...] = (
    "risk_and_uncertainty",
    "financial_priorities",
    "long_term_planning",
    "time_management",
    "work_life_balance",
    "personal_independence",
    "family_priorities",
    "education_and_learning",
    "relocation",
    "personal_interests",
)

# Terms indicating potentially role-specific wording (flagged in diversity/neutrality audits)
_ROLE_SPECIFIC_KEYWORDS: tuple[str, ...] = (
    "staff engineer",
    "principal ic",
    "series a",
    "kubernetes",
    "devops",
    "product management",
    "software engineering",
    "coding",
)

# Localized framing headers (marked pending native review for non-English locales)
ONBOARDING_UI_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "instruction": "Choose the option that feels closer to your everyday preference. There are no right or wrong answers.",
        "opt_a_prefix": "Choice 1",
        "opt_b_prefix": "Choice 2",
        "skip_allowed": "You can skip or revise any answer at any time.",
    },
    "hi": {
        "instruction": "वह विकल्प चुनें जो आपकी सामान्य पसंद के अधिक करीब है। कोई सही या गलत उत्तर नहीं है।",
        "opt_a_prefix": "विकल्प 1",
        "opt_b_prefix": "विकल्प 2",
        "skip_allowed": "आप कभी भी कोई उत्तर छोड़ या बदल सकते हैं।",
    },
    "gu": {
        "instruction": "તમારી રોજિંદી પસંદગીની વધુ નજીક હોય તેવો વિકલ્પ પસંદ કરો. કોઈ સાચો કે ખોટો જવાબ નથી.",
        "opt_a_prefix": "વિકલ્પ 1",
        "opt_b_prefix": "વિકલ્પ 2",
        "skip_allowed": "તમે ગમે ત્યારે કોઈપણ જવાબ છોડી કે બદલી શકો છો.",
    },
    "hi-Latn": {
        "instruction": "Woh option chunein jo aapki roz ki pasand ke zyada kareeb hai. Koi sahi ya galat jawab nahi hai.",
        "opt_a_prefix": "Option 1",
        "opt_b_prefix": "Option 2",
        "skip_allowed": "Aap kabhi bhi koi jawab skip ya change kar sakte hain.",
    },
    "gu-Latn": {
        "instruction": "Tamari roji-roti pasandgi ni najik hoy tevo vikalp pasand karo. Koi sacho ke khoto jawab nathi.",
        "opt_a_prefix": "Vikalp 1",
        "opt_b_prefix": "Vikalp 2",
        "skip_allowed": "Tame game tyare koi pan jawab chhodi ke badli shako chho.",
    },
}


def binary_entropy_bits(p: float) -> float:
    """Shannon binary entropy H(p) = -p log2(p) - (1-p) log2(1-p) with exact 0/1 limits."""
    pv = float(p)
    if pv < 0.0 or pv > 1.0:
        raise ValueError(f"Probability must be in [0, 1], got {p}")
    if pv == 0.0 or pv == 1.0:
        return 0.0
    return float(-(pv * math.log2(pv) + (1.0 - pv) * math.log2(1.0 - pv)))


def load_hbd1_bank(path: Path = DEFAULT_HBD1_BANK_PATH) -> dict[str, Any]:
    """Load the HBD-1 v3.1 300-scenario bank and verify zero fabricated labels."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("contains_human_labels") is not False:
        raise ValueError(
            "HBD-1 bank must keep contains_human_labels=False until real user data arrives."
        )
    return data


def audit_hbd1_bank(bank: dict[str, Any]) -> dict[str, Any]:
    """Audit diversity, neutrality, position-bias protection, and schema completeness."""
    scenarios = bank.get("scenarios", [])
    domains: dict[str, int] = {}
    role_specific_ids: list[str] = []
    missing_canonical = 0
    missing_bias_policy = 0
    for sc in scenarios:
        d = str(sc.get("domain", "unknown"))
        domains[d] = domains.get(d, 0) + 1
        txt = f"{sc.get('scenario_text', '')} {sc.get('option_a', '')} {sc.get('option_b', '')}".lower()
        if any(kw in txt for kw in _ROLE_SPECIFIC_KEYWORDS):
            role_specific_ids.append(str(sc.get("scenario_id")))
        if not sc.get("canonical_option_a_id") or not sc.get("canonical_option_b_id"):
            missing_canonical += 1
        if not sc.get("display_order_policy") or not sc.get("position_bias_mitigation"):
            missing_bias_policy += 1

    neutral_count = len(scenarios) - len(role_specific_ids)
    return {
        "schema_version": bank.get("schema_version"),
        "total_scenarios": len(scenarios),
        "n_domains": len(domains),
        "domain_counts": domains,
        "contains_human_labels": bool(bank.get("contains_human_labels")),
        "missing_canonical_option_ids": missing_canonical,
        "missing_position_bias_policy": missing_bias_policy,
        "profession_neutral_scenarios": neutral_count,
        "flagged_role_specific_count": len(role_specific_ids),
        "flagged_role_specific_sample": role_specific_ids[:10],
        "universal_onboarding_eligible": neutral_count,
        "translation_review_status": dict(TRANSLATION_REVIEW_STATUS),
    }


def deterministic_display_order(user_token: str, scenario_id: str) -> DisplayOrder:
    """Stable pseudo-random display order balancing A_FIRST and B_FIRST across users."""
    digest = hashlib.sha256(f"{user_token}:{scenario_id}".encode()).digest()
    return "A_FIRST" if (digest[0] % 2 == 0) else "B_FIRST"


def map_displayed_choice_to_canonical(
    displayed_choice: Literal["FIRST", "SECOND"],
    display_order: DisplayOrder,
    scenario: dict[str, Any],
) -> tuple[Literal["A", "B"], str]:
    """Map UI position (`FIRST`/`SECOND`) back to canonical (`A`/`B`, canonical_option_id)."""
    if displayed_choice not in ("FIRST", "SECOND"):
        raise ValueError(f"Invalid displayed_choice: {displayed_choice!r}")
    if display_order == "A_FIRST":
        canon_side: Literal["A", "B"] = "A" if displayed_choice == "FIRST" else "B"
    elif display_order == "B_FIRST":
        canon_side = "B" if displayed_choice == "FIRST" else "A"
    else:
        raise ValueError(f"Invalid display_order: {display_order!r}")
    cid = str(
        scenario["canonical_option_a_id"]
        if canon_side == "A"
        else scenario["canonical_option_b_id"]
    )
    return canon_side, cid


def _is_profession_neutral(scenario: dict[str, Any]) -> bool:
    txt = f"{scenario.get('scenario_text', '')} {scenario.get('option_a', '')} {scenario.get('option_b', '')}".lower()
    return not any(kw in txt for kw in _ROLE_SPECIFIC_KEYWORDS)


def _feature_contrast_norm(scenario: dict[str, Any]) -> float:
    fa = scenario.get("option_a_features", {})
    fb = scenario.get("option_b_features", {})
    keys = sorted(set(fa.keys()) | set(fb.keys()))
    if not keys:
        return 0.0
    diffs = [float(fb.get(k, 0.0)) - float(fa.get(k, 0.0)) for k in keys]
    return float(np.linalg.norm(diffs))


def select_adaptive_next_scenario(
    bank: dict[str, Any],
    *,
    answered_ids: set[str],
    covered_domains: dict[str, int],
    prior_prob_b: float = 0.5,
    expected_info_gain_fn: Any | None = None,
) -> dict[str, Any]:
    """Select the next profession-neutral onboarding scenario maximizing uncertainty & diversity.

    Score = H(p_prior) * (1 + info_gain_proxy) * contrast_weight / (1 + domain_count).
    Never uses demographic attributes or presentation locale.
    """
    h_base = binary_entropy_bits(prior_prob_b)
    best_sc: dict[str, Any] | None = None
    best_score = -1.0
    preferred = set(UNIVERSAL_ONBOARDING_DOMAINS)

    for sc in bank.get("scenarios", []):
        sid = str(sc["scenario_id"])
        if sid in answered_ids:
            continue
        if not _is_profession_neutral(sc):
            continue
        dom = str(sc.get("domain", "unknown"))
        dom_bonus = 1.25 if dom in preferred else 0.9
        dom_penalty = 1.0 / (1.0 + covered_domains.get(dom, 0))
        contrast = _feature_contrast_norm(sc)
        ig = (
            0.0
            if expected_info_gain_fn is None
            else float(expected_info_gain_fn(sc, prior_prob_b))
        )
        score = (0.5 + h_base) * (1.0 + ig) * contrast * dom_bonus * dom_penalty
        if score > best_score:
            best_score = score
            best_sc = sc

    if best_sc is None:
        raise OnboardingBankExhaustedError(
            "No eligible remaining profession-neutral onboarding scenarios."
        )
    return best_sc


def compute_expected_info_gain_laplace(
    z: np.ndarray,
    prob_b: float,
    Sigma: np.ndarray,
) -> float:
    """Approximate Expected Information Gain IG(q) = H(theta|D) - E_y[H(theta|D,q,y)].

    Under a Gaussian/Laplace posterior with covariance `Sigma`, the differential entropy
    reduction (in bits) from observing binary outcome y in {A, B} with predictive
    probability `p = prob_b` and Fisher weight `r = p(1 - p)` is:
        IG(q) = 0.5 * log2(1 + r * z^T Sigma z)

    Explicitly DISTINCT from binary predictive entropy `H(p)`, which measures label
    uncertainty rather than parameter posterior uncertainty reduction.
    """
    pv = float(prob_b)
    if pv < 0.0 or pv > 1.0 or not math.isfinite(pv):
        raise ValueError(f"prob_b must be finite in [0, 1], got {prob_b!r}")
    zv = np.asarray(z, dtype=np.float64)
    sig = np.asarray(Sigma, dtype=np.float64)
    if sig.shape != (zv.size, zv.size):
        raise ValueError("Sigma shape must match (len(z), len(z)).")
    r = pv * (1.0 - pv)
    quad = max(0.0, float(zv @ (sig @ zv)))
    return float(0.5 * math.log2(1.0 + r * quad))


def select_onboarding_question_by_policy(
    bank: dict[str, Any],
    *,
    policy: SelectionPolicy,
    answered_ids: set[str],
    covered_domains: dict[str, int] | None = None,
    excluded_scenario_ids: set[str] | frozenset[str] = frozenset(),
    excluded_signatures: set[str] | frozenset[str] = frozenset(),
    seed: int = 42,
    fixed_sequence_ids: Sequence[str] = (),
    prior_probs_by_id: dict[str, float] | None = None,
    feature_diffs_by_id: dict[str, np.ndarray] | None = None,
    posterior_sigma: np.ndarray | None = None,
) -> dict[str, Any]:
    """Select next eligible question under one of 5 explicit policies (deterministic)."""
    covered = covered_domains if covered_domains is not None else {}
    eligible: list[dict[str, Any]] = []
    for sc in bank.get("scenarios", []):
        sid = str(sc["scenario_id"])
        if sid in answered_ids or sid in excluded_scenario_ids:
            continue
        if not _is_profession_neutral(sc):
            continue
        sig = str(sc.get("scenario_signature") or "")
        rev = str(sc.get("reversed_signature") or "")
        if excluded_signatures and (
            (sig and sig in excluded_signatures) or (rev and rev in excluded_signatures)
        ):
            continue
        eligible.append(sc)

    if not eligible:
        raise OnboardingBankExhaustedError(
            "Exhausted onboarding question bank: no eligible scenarios remain."
        )

    if policy == "random":
        rng = np.random.default_rng(seed + len(answered_ids))
        return eligible[int(rng.integers(0, len(eligible)))]

    if policy == "fixed_expert":
        by_id = {str(s["scenario_id"]): s for s in eligible}
        for fid in fixed_sequence_ids:
            if str(fid) in by_id:
                return by_id[str(fid)]
        return eligible[0]

    if policy == "diversity":
        preferred = set(UNIVERSAL_ONBOARDING_DOMAINS)
        return max(
            eligible,
            key=lambda sc: (
                (1.25 if str(sc.get("domain", "")) in preferred else 0.9)
                * _feature_contrast_norm(sc)
                / (1.0 + covered.get(str(sc.get("domain", "")), 0)),
                str(sc["scenario_id"]),
            ),
        )

    if policy == "predictive_entropy":
        if prior_probs_by_id is None:
            raise ValueError(
                "prior_probs_by_id is required for predictive_entropy policy."
            )
        return max(
            eligible,
            key=lambda sc: (
                binary_entropy_bits(
                    float(prior_probs_by_id.get(str(sc["scenario_id"]), 0.5))
                ),
                str(sc["scenario_id"]),
            ),
        )

    if policy == "expected_information_gain":
        if (
            prior_probs_by_id is None
            or feature_diffs_by_id is None
            or posterior_sigma is None
        ):
            raise ValueError(
                "prior_probs_by_id, feature_diffs_by_id, and posterior_sigma are required for expected_information_gain."
            )
        return max(
            eligible,
            key=lambda sc: (
                compute_expected_info_gain_laplace(
                    feature_diffs_by_id[str(sc["scenario_id"])],
                    float(prior_probs_by_id.get(str(sc["scenario_id"]), 0.5)),
                    posterior_sigma,
                ),
                str(sc["scenario_id"]),
            ),
        )

    raise ValueError(f"Unsupported selection policy: {policy!r}")


def build_skip_onboarding_result(*, locale: str = DEFAULT_LOCALE) -> dict[str, Any]:
    """Return safe skip outcome granting ordinary non-personalized access (zero negative evidence)."""
    eff_locale, fallback = resolve_locale(locale)
    return {
        "onboarding_status": "SKIPPED_BY_USER",
        "personalization_mode": "POPULATION_FALLBACK_NO_NEGATIVE_EVIDENCE",
        "ordinary_access_granted": True,
        "recorded_negative_evidence_count": 0,
        "effective_locale": eff_locale,
        "locale_fallback_used": fallback,
    }


def validate_multilingual_prompt_parity(
    prompt_bundle: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify semantic & numeric field parity across all 5 required locales."""
    required_locales = ("en", "hi", "gu", "hi-Latn", "gu-Latn")
    issues: list[str] = []
    if not prompt_bundle.get("canonical_option_a_id") or not prompt_bundle.get(
        "canonical_option_b_id"
    ):
        issues.append("Missing canonical_option_a_id or canonical_option_b_id.")
    if not prompt_bundle.get("behavioural_dimension"):
        issues.append("Missing behavioural_dimension.")
    if prompt_bundle.get("risk_direction") not in (
        "A_RISKIER",
        "B_RISKIER",
        "EQUAL",
        "UNKNOWN",
    ):
        issues.append(
            f"Invalid risk_direction: {prompt_bundle.get('risk_direction')!r}"
        )
    locales = prompt_bundle.get("locales", {})
    for loc in required_locales:
        entry = locales.get(loc)
        if not isinstance(entry, dict):
            issues.append(f"Missing locale entry: {loc}")
            continue
        if not str(entry.get("text", "")).strip():
            issues.append(f"Empty prompt text for locale: {loc}")
        if entry.get("numeric_values") != prompt_bundle.get("numeric_values"):
            issues.append(f"Numeric value mismatch for locale: {loc}")
        if (
            loc != "en"
            and entry.get("translation_status") != "DEVELOPMENT_PENDING_NATIVE_REVIEW"
        ):
            issues.append(
                f"Non-English locale {loc} must remain flagged DEVELOPMENT_PENDING_NATIVE_REVIEW until human review."
            )
    return len(issues) == 0, issues


def build_onboarding_package(
    bank: dict[str, Any],
    profile: OnboardingProfile,
    *,
    user_token: str = "anonymous_session",
    locale: str = DEFAULT_LOCALE,
    include_consistency_repeat: bool = True,
) -> dict[str, Any]:
    """Build a deterministic 3/5/10-question profession-neutral onboarding package."""
    if profile not in PROFILE_LENGTHS:
        raise ValueError(f"Unsupported onboarding profile: {profile!r}")
    target_n = PROFILE_LENGTHS[profile]
    eff_locale, fallback = resolve_locale(locale)

    answered: set[str] = set()
    covered: dict[str, int] = {}
    items: list[dict[str, Any]] = []
    # Reserve 1 slot in extended_10 for a reversed-order consistency check pair
    n_unique = (
        target_n - 1
        if (profile == "extended_10" and include_consistency_repeat)
        else target_n
    )

    for step in range(n_unique):
        sc = select_adaptive_next_scenario(
            bank, answered_ids=answered, covered_domains=covered
        )
        sid = str(sc["scenario_id"])
        dom = str(sc.get("domain", "unknown"))
        order = deterministic_display_order(user_token, sid)
        answered.add(sid)
        covered[dom] = covered.get(dom, 0) + 1
        items.append(
            {
                "step": step + 1,
                "scenario_id": sid,
                "domain": dom,
                "is_consistency_repeat": False,
                "display_order": order,
                "canonical_option_a_id": sc["canonical_option_a_id"],
                "canonical_option_b_id": sc["canonical_option_b_id"],
                "option_contrast_norm": round(_feature_contrast_norm(sc), 4),
                "scenario_text_en_source": sc["scenario_text"],
                "localized_text": sc["scenario_text"] if eff_locale == "en" else None,
                "translation_status": TRANSLATION_REVIEW_STATUS[eff_locale],
            }
        )

    if profile == "extended_10" and include_consistency_repeat and items:
        ref = items[0]
        rev_order: DisplayOrder = (
            "B_FIRST" if ref["display_order"] == "A_FIRST" else "A_FIRST"
        )
        items.append(
            {
                "step": target_n,
                "scenario_id": ref["scenario_id"],
                "domain": ref["domain"],
                "is_consistency_repeat": True,
                "display_order": rev_order,
                "canonical_option_a_id": ref["canonical_option_a_id"],
                "canonical_option_b_id": ref["canonical_option_b_id"],
                "option_contrast_norm": ref["option_contrast_norm"],
                "scenario_text_en_source": ref["scenario_text_en_source"],
                "localized_text": ref["localized_text"],
                "translation_status": TRANSLATION_REVIEW_STATUS[eff_locale],
            }
        )

    return {
        "profile": profile,
        "question_count": len(items),
        "unique_domains_covered": len({i["domain"] for i in items}),
        "requested_locale": locale,
        "effective_locale": eff_locale,
        "locale_fallback_used": fallback,
        "translation_status": TRANSLATION_REVIEW_STATUS[eff_locale],
        "ui_strings": ONBOARDING_UI_STRINGS[eff_locale],
        "contains_human_labels": False,
        "consent_required_before_storage": True,
        "supports_correction_and_deletion": True,
        "items": items,
    }


@dataclass
class OnboardingSessionState:
    """In-memory predict-before-update HBD-1 onboarding state with consent/correction/deletion."""

    user_token: str
    consent_granted: bool
    events: list[dict[str, Any]] = field(default_factory=list)
    deleted: bool = False

    def record_response(
        self,
        *,
        scenario: dict[str, Any],
        displayed_choice: Literal["FIRST", "SECOND"],
        display_order: DisplayOrder,
        predicted_prob_b_before: float,
    ) -> dict[str, Any]:
        """Record prediction-before-update event; refuses storage without consent or after deletion."""
        if self.deleted:
            raise PermissionError("Session has been deleted; recording blocked.")
        if not self.consent_granted:
            raise PermissionError(
                "Consent is required before storing onboarding responses."
            )
        canon_side, canon_id = map_displayed_choice_to_canonical(
            displayed_choice, display_order, scenario
        )
        ev = {
            "event_index": len(self.events),
            "scenario_id": str(scenario["scenario_id"]),
            "display_order": display_order,
            "displayed_choice": displayed_choice,
            "canonical_choice": canon_side,
            "canonical_option_id": canon_id,
            "predicted_prob_b_before": float(predicted_prob_b_before),
            "corrected": False,
            "superseded": False,
        }
        self.events.append(ev)
        return ev

    def correct_response(
        self,
        event_index: int,
        new_displayed_choice: Literal["FIRST", "SECOND"],
        scenario: dict[str, Any],
    ) -> dict[str, Any]:
        """Supersede an earlier answer without mutating historical prediction-before-update audit."""
        if self.deleted:
            raise PermissionError("Session has been deleted.")
        orig = self.events[event_index]
        orig["superseded"] = True
        canon_side, canon_id = map_displayed_choice_to_canonical(
            new_displayed_choice, orig["display_order"], scenario
        )
        new_ev = {
            "event_index": len(self.events),
            "scenario_id": orig["scenario_id"],
            "display_order": orig["display_order"],
            "displayed_choice": new_displayed_choice,
            "canonical_choice": canon_side,
            "canonical_option_id": canon_id,
            "predicted_prob_b_before": orig["predicted_prob_b_before"],
            "corrected": True,
            "replaces_event_index": event_index,
            "superseded": False,
        }
        self.events.append(new_ev)
        return new_ev

    def delete_all(self) -> None:
        """Erase all stored responses and mark session deleted (tombstone)."""
        self.events.clear()
        self.consent_granted = False
        self.deleted = True
