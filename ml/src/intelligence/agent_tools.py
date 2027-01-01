"""Versioned FastAPI/Node.js integration contracts, agent-ready typed tools & drift monitoring.

Does NOT implement autonomous AI agents, LLM orchestration, or external MCP servers.
Prepares strictly typed, consent-checked, provenance-backed operations ready for
tomorrow's AI agent phase and the backend developer's FastAPI / Node.js services.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class AgentExecutionContext(BaseModel):
    """Server-owned identity & consent context. LLM-generated arguments CANNOT override this."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    server_authenticated_user_id: str = Field(min_length=4, max_length=128)
    consent_revision: int = Field(ge=1)
    profile_storage_consent: bool = False
    behavioural_analysis_consent: bool = False
    personal_model_consent: bool = False
    locale: Literal["en", "hi", "gu", "hi-Latn", "gu-Latn"] = "en"
    request_correlation_id: str = Field(min_length=4, max_length=64)


class AgentToolSpec(BaseModel):
    """Typed descriptor for a future LangGraph / MCP / structured-tool-calling adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    entrypoint: str
    side_effect: Literal["READ_ONLY", "STATE_CHANGING"]
    required_consents: tuple[str, ...]
    supported_domains: tuple[str, ...]
    timeout_ms: int = Field(gt=0)
    provenance_fields: tuple[str, ...]
    error_codes: tuple[str, ...]
    verification_status: Literal[
        "VERIFIED_ISOLATED_STORE",
        "VERIFIED_STATELESS_LOCAL",
        "REQUIRES_BACKEND_INTEGRATION",
        "AWAITING_REAL_USER_DATA",
    ]


AGENT_TOOL_REGISTRY: dict[str, AgentToolSpec] = {
    "get_user_behavioural_profile": AgentToolSpec(
        tool_name="get_user_behavioural_profile",
        entrypoint="src.intelligence.behavioural_intel.BehaviouralProfile",
        side_effect="READ_ONLY",
        required_consents=("profile_storage", "behavioural_analysis"),
        supported_domains=("general",),
        timeout_ms=150,
        provenance_fields=(
            "source_type",
            "source_id",
            "consent_revision",
            "recorded_at_utc",
        ),
        error_codes=("CONSENT_REQUIRED", "USER_DELETED", "NOT_FOUND"),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "get_relevant_decisions": AgentToolSpec(
        tool_name="get_relevant_decisions",
        entrypoint="src.beta.beta_flow.BetaWorkflowService.get_eligible_history",
        side_effect="READ_ONLY",
        required_consents=("profile_storage",),
        supported_domains=("hbd1_beta",),
        timeout_ms=200,
        provenance_fields=("decision_id", "model_version", "choice_timestamp_utc"),
        error_codes=("CONSENT_REQUIRED", "USER_DELETED"),
        verification_status="VERIFIED_ISOLATED_STORE",
    ),
    "get_behavioural_changes": AgentToolSpec(
        tool_name="get_behavioural_changes",
        entrypoint="src.intelligence.behavioural_intel.evaluate_behavioural_evolution",
        side_effect="READ_ONLY",
        required_consents=("behavioural_analysis",),
        supported_domains=("general",),
        timeout_ms=100,
        provenance_fields=("n_history", "robust_z_score"),
        error_codes=("INSUFFICIENT_EVIDENCE",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "get_prediction_confidence": AgentToolSpec(
        tool_name="get_prediction_confidence",
        entrypoint="src.inference.uncertainty_policy.evaluate_policy",
        side_effect="READ_ONLY",
        required_consents=("behavioural_analysis",),
        supported_domains=("cpc18_experimental_binary_risky_choice",),
        timeout_ms=100,
        provenance_fields=("model_version", "policy_version", "history_stage"),
        error_codes=("UNSUPPORTED_CONTEXT", "INVALID_INPUT", "MODEL_UNAVAILABLE"),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "compare_options": AgentToolSpec(
        tool_name="compare_options",
        entrypoint="src.intelligence.simulations.compare_what_if_options",
        side_effect="READ_ONLY",
        required_consents=(),
        supported_domains=("general_life_decision", "career", "study", "everyday"),
        timeout_ms=150,
        provenance_fields=("assumptions", "priorities_input", "ranking_flip_drivers"),
        error_codes=("INVALID_INPUT",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "simulate_scenarios": AgentToolSpec(
        tool_name="simulate_scenarios",
        entrypoint="src.intelligence.simulations.run_parallel_future_simulation",
        side_effect="READ_ONLY",
        required_consents=(),
        supported_domains=("parallel_future_simulation",),
        timeout_ms=400,
        provenance_fields=("seed", "time_horizon_months", "projection_type"),
        error_codes=("INVALID_INPUT",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "get_evidence_summary": AgentToolSpec(
        tool_name="get_evidence_summary",
        entrypoint="src.intelligence.behavioural_intel.compute_evidence_sufficiency",
        side_effect="READ_ONLY",
        required_consents=("profile_storage",),
        supported_domains=("general",),
        timeout_ms=50,
        provenance_fields=("indicator_type", "sufficiency_tier"),
        error_codes=("CONSENT_REQUIRED",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "detect_input_language": AgentToolSpec(
        tool_name="detect_input_language",
        entrypoint="src.inference.localization.analyze_multilingual_text",
        side_effect="READ_ONLY",
        required_consents=(),
        supported_domains=("en", "hi", "gu", "hi-Latn", "gu-Latn", "mul", "und"),
        timeout_ms=50,
        provenance_fields=("detected_language", "scripts", "uncertain"),
        error_codes=(),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "get_model_availability": AgentToolSpec(
        tool_name="get_model_availability",
        entrypoint="src.models.registry.LocalModelRegistry.list_models",
        side_effect="READ_ONLY",
        required_consents=(),
        supported_domains=("registry",),
        timeout_ms=100,
        provenance_fields=("model_id", "lifecycle_status", "artifact_checksum"),
        error_codes=("REGISTRY_UNAVAILABLE",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
    "record_beta_decision_answer": AgentToolSpec(
        tool_name="record_beta_decision_answer",
        entrypoint="src.beta.beta_flow.BetaWorkflowService.submit_answer",
        side_effect="STATE_CHANGING",
        required_consents=("profile_storage", "behavioural_analysis"),
        supported_domains=("hbd1_beta",),
        timeout_ms=300,
        provenance_fields=("decision_id", "canonical_choice", "model_version"),
        error_codes=("CONSENT_WITHDRAWN", "CROSS_USER_REJECTED", "UNKNOWN_DECISION"),
        verification_status="VERIFIED_ISOLATED_STORE",
    ),
    "get_user_confirmed_facts": AgentToolSpec(
        tool_name="get_user_confirmed_facts",
        entrypoint="src.intelligence.behavioural_intel.BehaviouralMemoryStore.retrieve",
        side_effect="READ_ONLY",
        required_consents=("profile_storage",),
        supported_domains=("general",),
        timeout_ms=100,
        provenance_fields=("memory_id", "source", "consent_revision"),
        error_codes=("CONSENT_REQUIRED",),
        verification_status="VERIFIED_STATELESS_LOCAL",
    ),
}


def get_backend_contract_catalog() -> dict[str, Any]:
    """Versioned FastAPI / Node.js ML integration contract catalog."""
    return {
        "contract_version": "1.0.0",
        "owner_boundary": "ML package provides typed adapters/contracts; teammate owns FastAPI auth, frontend, and Node.js games.",
        "operations": [
            {
                "op": "enroll_and_set_consent",
                "method": "POST",
                "retry_safe": False,
                "idempotency": "versioned_revision",
            },
            {
                "op": "start_onboarding_session",
                "method": "POST",
                "retry_safe": False,
                "idempotency": "request_id",
            },
            {
                "op": "get_next_onboarding_scenario",
                "method": "GET",
                "retry_safe": True,
                "idempotency": "stateless",
            },
            {
                "op": "present_and_persist_forecast",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "idempotency_key",
            },
            {
                "op": "submit_answer",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "decision_id",
            },
            {
                "op": "apply_correction",
                "method": "POST",
                "retry_safe": False,
                "idempotency": "correction_revision",
            },
            {
                "op": "record_followup_outcome",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "decision_id",
            },
            {
                "op": "delete_participant_data",
                "method": "DELETE",
                "retry_safe": True,
                "idempotency": "pseudonymous_id",
            },
            {
                "op": "compare_what_if_options",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "stateless",
            },
            {
                "op": "run_parallel_future_simulation",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "seed",
            },
            {
                "op": "detect_input_language",
                "method": "POST",
                "retry_safe": True,
                "idempotency": "stateless",
            },
            {
                "op": "get_model_availability",
                "method": "GET",
                "retry_safe": True,
                "idempotency": "stateless",
            },
        ],
        "first_agent_workflow_gate": {
            "name": "read_permitted_preferences_compare_options_explain_or_abstain",
            "tools": [
                "get_user_confirmed_facts",
                "get_evidence_summary",
                "compare_options",
                "simulate_scenarios",
                "detect_input_language",
            ],
            "llm_orchestration_implemented": False,
        },
    }


def compute_drift_report(
    *,
    feature_name: str,
    ref_values: list[float] | np.ndarray,
    cur_values: list[float] | np.ndarray,
    min_samples: int = 50,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute descriptive PSI & missingness drift without triggering automatic retraining."""
    r = np.asarray(ref_values, dtype=np.float64)
    c = np.asarray(cur_values, dtype=np.float64)
    if r.size < min_samples or c.size < min_samples:
        return {
            "feature_name": feature_name,
            "status": "INSUFFICIENT_SAMPLE_SIZE",
            "n_ref": int(r.size),
            "n_cur": int(c.size),
            "min_samples": int(min_samples),
            "auto_retrain": False,
        }
    r_miss = float(np.mean(~np.isfinite(r)))
    c_miss = float(np.mean(~np.isfinite(c)))
    rf = r[np.isfinite(r)]
    cf = c[np.isfinite(c)]
    if rf.size < min_samples or cf.size < min_samples:
        return {
            "feature_name": feature_name,
            "status": "INSUFFICIENT_FINITE_SAMPLES",
            "ref_missing_rate": round(r_miss, 4),
            "cur_missing_rate": round(c_miss, 4),
            "auto_retrain": False,
        }
    edges = np.unique(np.quantile(rf, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return {
            "feature_name": feature_name,
            "status": "CONSTANT_REFERENCE",
            "ref_missing_rate": round(r_miss, 4),
            "cur_missing_rate": round(c_miss, 4),
            "auto_retrain": False,
        }
    rh, _ = np.histogram(rf, bins=edges)
    ch, _ = np.histogram(cf, bins=edges)
    rp = np.maximum(rh / max(rh.sum(), 1), 1e-6)
    cp = np.maximum(ch / max(ch.sum(), 1), 1e-6)
    psi = float(np.sum((cp - rp) * np.log(cp / rp)))
    return {
        "feature_name": feature_name,
        "status": "COMPUTED",
        "n_ref": int(r.size),
        "n_cur": int(c.size),
        "ref_missing_rate": round(r_miss, 4),
        "cur_missing_rate": round(c_miss, 4),
        "missing_rate_delta": round(c_miss - r_miss, 4),
        "psi": round(psi, 6),
        "threshold_note": "No universal PSI threshold invented; review domain-specifically.",
        "auto_retrain": False,
    }
