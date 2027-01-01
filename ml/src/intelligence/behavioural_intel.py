"""Behavioural profile, memory, evolution, contradiction, evidence sufficiency & grounded explanations.

Pure-stdlib + NumPy (zero `.env`, PostgreSQL, PyTorch, or heavy trainer imports).
Non-negotiable design principles:
    - Keeps unknown dimensions explicitly `None` (never invents personality traits).
    - Separates stated, observed, corrected, and confirmed-outcome evidence with provenance.
    - Non-clinical wording everywhere (no medical/psychological diagnoses).
    - Deleted, withdrawn, expired, or superseded memories NEVER reappear on retrieval.
    - Grounded explanation keys provide `en`, `hi`, and `gu` strings (non-English flagged
      `DEVELOPMENT_PENDING_NATIVE_REVIEW`) tracing every factor to permitted evidence.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.inference.localization import (
    DEFAULT_LOCALE,
    TRANSLATION_REVIEW_STATUS,
    resolve_locale,
)
from src.models.roadmap_models import compute_robust_z_score

MemoryType = Literal[
    "explicit_user_fact",
    "user_confirmed_preference",
    "observed_decision_evidence",
    "user_confirmed_outcome",
    "temporary_context",
    "inferred_preference",
    "corrected_evidence",
    "superseded_evidence",
]

# Stable language-neutral explanation templates (en/hi/gu with placeholder parity!)
EXPLANATION_TEMPLATES: dict[str, dict[str, str]] = {
    "EXPL_INSUFFICIENT_HISTORY": {
        "en": "We only have {n_decisions} eligible decision(s) so far. Please share a few more choices before relying on personalized patterns.",
        "hi": "हमारे पास अभी केवल {n_decisions} मान्य निर्णय हैं। व्यक्तिगत पैटर्न पर भरोसा करने से पहले कृपया कुछ और निर्णय साझा करें।",
        "gu": "અમારી પાસે હાલમાં ફક્ત {n_decisions} માન્ય નિર્ણયો છે. વ્યક્તિગત પેટર્ન પર આધાર રાખતા પહેલા કૃપા કરીને થોડા વધુ નિર્ણયો શેર કરો.",
    },
    "EXPL_UNSUPPORTED_DOMAIN": {
        "en": "This domain ({domain}) is outside the validated model scope, so we abstain from predicting probabilities.",
        "hi": "यह क्षेत्र ({domain}) सत्यापित मॉडल दायरे से बाहर है, इसलिए हम संभावना का अनुमान नहीं दे रहे हैं।",
        "gu": "આ ક્ષેત્ર ({domain}) માન્ય મોડેલ મર્યાદાની બહાર છે, તેથી અમે સંભાવનાનું અનુમાન આપતા નથી.",
    },
    "EXPL_EVIDENCE_FACTOR": {
        "en": "Based on {n_decisions} permitted decision(s), '{factor}' aligned with option {option} (statistical association, not a guaranteed cause).",
        "hi": "{n_decisions} अनुमत निर्णयों के आधार पर, '{factor}' विकल्प {option} के साथ जुड़ा रहा (सांख्यिकीय संबंध, निश्चित कारण नहीं)।",
        "gu": "{n_decisions} માન્ય નિર્ણયોના આધારે, '{factor}' વિકલ્પ {option} સાથે જોડાયેલું રહ્યું (આંકડાકીય સંબંધ, ખાતરીપૂર્વકનું કારણ નહીં).",
    },
    "EXPL_STATED_OBSERVED_DIFF": {
        "en": "Your stated preference for '{dimension}' differs from {n_observed} recent observed choice(s). Context often explains this — you can clarify or update it anytime.",
        "hi": "'{dimension}' के लिए आपकी बताई गई पसंद हाल के {n_observed} निर्णयों से अलग है। संदर्भ अक्सर इसे समझाता है — आप कभी भी इसे स्पष्ट या अपडेट कर सकते हैं।",
        "gu": "'{dimension}' માટે તમારી જણાવેલી પસંદગી તાજેતરના {n_observed} નિર્ણયો કરતાં અલગ છે. સંદર્ભ ઘણીવાર તે સમજાવે છે — તમે ગમે ત્યારે તેને સ્પષ્ટ કે અપડેટ કરી શકો છો.",
    },
}


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_type: Literal[
        "stated_preference",
        "observed_choice",
        "user_correction",
        "confirmed_outcome",
        "population_prior",
    ]
    source_id: str
    recorded_at_utc: str
    domain: str
    consent_revision: int = Field(ge=1)


class BehaviouralProfile(BaseModel):
    """Explicit, provenance-backed behavioural profile with explicit unknown dimensions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pseudonymous_user_id: str
    stated_preferences: dict[str, float | None] = Field(default_factory=dict)
    observed_preferences: dict[str, float | None] = Field(default_factory=dict)
    corrected_preferences: dict[str, float | None] = Field(default_factory=dict)
    goals: list[str] = Field(default_factory=list)
    missing_dimensions: list[str] = Field(default_factory=list)
    evidence_count: int = Field(default=0, ge=0)
    distinct_scenarios: int = Field(default=0, ge=0)
    confidence_note: str = "Descriptive evidence summary; not a clinical diagnosis."
    last_updated_utc: str | None = None
    provenance: list[ProvenanceRecord] = Field(default_factory=list)


class MemoryItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_id: str
    pseudonymous_user_id: str
    memory_type: MemoryType
    domain: str
    key: str
    value: Any
    source: str
    timestamp_utc: str
    consent_revision: int = Field(ge=1)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    valid_until_utc: str | None = None
    deletion_eligible: bool = True
    superseded_by: str | None = None
    revoked: bool = False
    deleted: bool = False


class BehaviouralMemoryStore:
    """Thread-safe, owner-isolated structured memory store supporting supersession & deletion."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, MemoryItem] = {}

    def add(
        self,
        *,
        pseudonymous_user_id: str,
        memory_type: MemoryType,
        domain: str,
        key: str,
        value: Any,
        source: str,
        consent_revision: int,
        confidence: float | None = None,
        ttl_days: int | None = None,
    ) -> MemoryItem:
        now = datetime.now(UTC)
        valid_until = (
            (now + timedelta(days=ttl_days)).isoformat(timespec="seconds")
            if ttl_days is not None
            else None
        )
        mid = f"mem_{uuid.uuid4().hex[:14]}"
        item = MemoryItem(
            memory_id=mid,
            pseudonymous_user_id=pseudonymous_user_id,
            memory_type=memory_type,
            domain=domain,
            key=key,
            value=value,
            source=source,
            timestamp_utc=now.isoformat(timespec="seconds"),
            consent_revision=consent_revision,
            confidence=confidence,
            valid_until_utc=valid_until,
        )
        with self._lock:
            self._items[mid] = item
        return item

    def supersede(self, *, old_memory_id: str, new_memory: MemoryItem) -> None:
        with self._lock:
            old = self._items.get(old_memory_id)
            if old is None:
                raise KeyError(f"Unknown memory_id: {old_memory_id!r}")
            if old.pseudonymous_user_id != new_memory.pseudonymous_user_id:
                raise PermissionError("Cross-user memory supersession rejected.")
            self._items[old_memory_id] = old.model_copy(
                update={
                    "superseded_by": new_memory.memory_id,
                    "memory_type": "superseded_evidence",
                }
            )
            self._items[new_memory.memory_id] = new_memory

    def revoke_user_consent_before(
        self, *, pseudonymous_user_id: str, active_revision: int
    ) -> int:
        count = 0
        with self._lock:
            for mid, it in list(self._items.items()):
                if (
                    it.pseudonymous_user_id == pseudonymous_user_id
                    and it.consent_revision < active_revision
                    and not it.revoked
                ):
                    self._items[mid] = it.model_copy(update={"revoked": True})
                    count += 1
        return count

    def delete_user(self, *, pseudonymous_user_id: str) -> int:
        count = 0
        with self._lock:
            for mid, it in list(self._items.items()):
                if (
                    it.pseudonymous_user_id == pseudonymous_user_id
                    and it.deletion_eligible
                ):
                    self._items[mid] = it.model_copy(
                        update={"deleted": True, "value": None}
                    )
                    count += 1
        return count

    def retrieve(
        self,
        *,
        pseudonymous_user_id: str,
        domain: str | None = None,
        memory_types: Sequence[MemoryType] | None = None,
        now_utc: datetime | None = None,
    ) -> list[MemoryItem]:
        """Return strictly active, owner-matching, non-superseded, non-revoked, non-deleted records."""
        ref_now = now_utc or datetime.now(UTC)
        type_set = set(memory_types) if memory_types else None
        out: list[MemoryItem] = []
        with self._lock:
            for it in self._items.values():
                if it.pseudonymous_user_id != pseudonymous_user_id:
                    continue
                if it.deleted or it.revoked or it.superseded_by is not None:
                    continue
                if it.memory_type == "superseded_evidence":
                    continue
                if domain is not None and it.domain != domain:
                    continue
                if type_set is not None and it.memory_type not in type_set:
                    continue
                if it.valid_until_utc is not None:
                    exp = datetime.fromisoformat(it.valid_until_utc)
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=UTC)
                    if ref_now > exp:
                        continue
                out.append(it)
        out.sort(key=lambda m: m.timestamp_utc)
        return out


def evaluate_behavioural_evolution(
    *,
    metric_name: str,
    current_value: float,
    historical_values: Sequence[float],
    min_history: int = 5,
    domain: str = "general",
) -> dict[str, Any]:
    """Robust MAD change detection reusing `src.models.roadmap_models.compute_robust_z_score`."""
    res = compute_robust_z_score(
        current_value, historical_values, min_history=min_history
    )
    z = res.get("robust_z")
    shift_label = "INSUFFICIENT_EVIDENCE"
    if res["status"] == "COMPUTED" and z is not None:
        shift_label = (
            "NOTABLE_VARIATION" if abs(float(z)) >= 2.5 else "WITHIN_TYPICAL_RANGE"
        )
    elif res["status"] == "ZERO_MAD_EQUAL":
        shift_label = "UNCHANGED"
    elif res["status"] == "ZERO_MAD_DIFFERENT":
        shift_label = "NEW_VALUE_CONSTANT_BASELINE"
    return {
        "metric_name": metric_name,
        "domain": domain,
        "current_value": current_value,
        "change_status": shift_label,
        "robust_z_score": z,
        "n_history": res["n_history"],
        "disclaimer": "Descriptive baseline variation only; normal change is not a psychological issue.",
    }


def detect_stated_observed_differences(
    *,
    stated: dict[str, float],
    observed: dict[str, float],
    observed_counts: dict[str, int],
    min_observed: int = 3,
    min_gap: float = 0.30,
    locale: str = DEFAULT_LOCALE,
) -> list[dict[str, Any]]:
    """Neutrally surface evidence-supported differences between stated & observed preferences."""
    loc, _fb = resolve_locale(locale)
    t_key = "EXPL_STATED_OBSERVED_DIFF"
    tmpl = EXPLANATION_TEMPLATES[t_key].get(loc, EXPLANATION_TEMPLATES[t_key]["en"])
    findings: list[dict[str, Any]] = []
    for dim in sorted(set(stated.keys()) & set(observed.keys())):
        n_obs = int(observed_counts.get(dim, 0))
        if n_obs < min_observed:
            continue
        gap = abs(float(stated[dim]) - float(observed[dim]))
        if gap >= min_gap:
            findings.append(
                {
                    "explanation_key": t_key,
                    "dimension": dim,
                    "stated_value": round(float(stated[dim]), 4),
                    "observed_value": round(float(observed[dim]), 4),
                    "absolute_gap": round(gap, 4),
                    "n_observed": n_obs,
                    "message": tmpl.format(dimension=dim, n_observed=n_obs),
                    "translation_review_status": TRANSLATION_REVIEW_STATUS.get(
                        loc, "DEVELOPMENT_PENDING_NATIVE_REVIEW"
                    ),
                    "allow_user_correction": True,
                }
            )
    return findings


def compute_evidence_sufficiency(
    *,
    n_decisions: int,
    n_distinct_scenarios: int,
    domains_covered: Sequence[str],
    required_dimensions: Sequence[str],
    observed_dimensions: Sequence[str],
    n_corrections: int = 0,
    n_repeated: int = 0,
    domain_supported: bool = True,
    days_since_last_event: float | None = None,
) -> dict[str, Any]:
    """Transparent operational evidence-sufficiency indicator (NOT a psychological accuracy score!)."""
    missing_dims = sorted(set(required_dimensions) - set(observed_dimensions))
    dim_cov = (
        len(set(required_dimensions) & set(observed_dimensions))
        / len(required_dimensions)
        if required_dimensions
        else 1.0
    )
    if not domain_supported:
        tier = "UNSUPPORTED_DOMAIN"
    elif n_decisions == 0:
        tier = "ZERO_HISTORY"
    elif n_distinct_scenarios < 3:
        tier = "SPARSE_EVIDENCE"
    elif n_distinct_scenarios < 10:
        tier = "DEVELOPING_EVIDENCE"
    else:
        tier = "ESTABLISHED_OPERATIONAL_EVIDENCE"
    return {
        "indicator_type": "OPERATIONAL_HEURISTIC_NOT_PSYCHOLOGICAL_ACCURACY",
        "sufficiency_tier": tier,
        "available_decisions": int(n_decisions),
        "distinct_scenarios": int(n_distinct_scenarios),
        "domains_covered": sorted(set(domains_covered)),
        "domain_diversity_count": len(set(domains_covered)),
        "dimension_coverage_ratio": round(float(dim_cov), 4),
        "missing_dimensions": missing_dims,
        "n_corrections": int(n_corrections),
        "n_repeated_scenarios": int(n_repeated),
        "domain_supported": bool(domain_supported),
        "days_since_last_event": days_since_last_event,
    }


def build_grounded_explanation(
    *,
    explanation_key: str,
    params: dict[str, Any],
    evidence_ids: Sequence[str],
    model_version: str | None = None,
    locale: str = DEFAULT_LOCALE,
) -> dict[str, Any]:
    """Format a grounded, provenance-linked explanation using stable language-neutral keys."""
    if explanation_key not in EXPLANATION_TEMPLATES:
        raise KeyError(f"Unknown explanation_key: {explanation_key!r}")
    loc, _fb = resolve_locale(locale)
    base_map = EXPLANATION_TEMPLATES[explanation_key]
    lang_code = loc if loc in base_map else "en"
    text = base_map[lang_code].format(**params)
    return {
        "explanation_key": explanation_key,
        "locale": lang_code,
        "text": text,
        "params": dict(params),
        "evidence_ids": list(evidence_ids),
        "model_version": model_version,
        "translation_review_status": TRANSLATION_REVIEW_STATUS.get(
            lang_code, "DEVELOPMENT_PENDING_NATIVE_REVIEW"
        ),
        "causal_claim": False,
    }
